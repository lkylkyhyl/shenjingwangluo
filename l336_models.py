"""
CLIP ViT-L/14@336 VQA Models with MaskCLIP 12x12 Spatial Cross-Attention:
  - D_L336: Frozen ViT-L/14@336 Global [CLS] (768-d) + Tuned Text Tower + Norm-FiLM Residual MLP
  - E_L336: Frozen ViT-L/14@336 [CLS] + 12x12 MaskCLIP Spatial Patches (144 x 768)
            + Semantic grounding using a frozen CLIP anchor and a learned temperature
            + 2-Layer Pre-LN Question-to-Image Cross-Attention (dim=768, 12 heads)
            + Global-Stream Modality Dropout
  - OnlineDeploymentModelL336: Full end-to-end raw 336x336 image + raw tokens -> logits + 12x12 attention map
"""

import copy
from download_backbones import MODEL_DIR
import time

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from l336_config import (
    CLIP_L336_NAME,
    CLIP_L336_PRETRAINED,
    EMBED_DIM_L336,
    GRID_POOLED,
    GRID_RAW,
    MAX_TEXT_LEN,
    TEXT_SPLIT_LAYER,
)
from models import ImprovedGlobalHead, init_prior_bias


def load_clip_l336_offline():
    local = MODEL_DIR / "l336.safetensors"
    model, _, _ = open_clip.create_model_and_transforms(
        CLIP_L336_NAME, pretrained=str(local) if local.is_file() else CLIP_L336_PRETRAINED)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_l336_tokenizer():
    return open_clip.get_tokenizer(CLIP_L336_NAME)


def extract_l336_visual_tokens(clip_model, pixels_336: torch.Tensor) -> torch.Tensor:
    """
    Extract exact [B, 145, 768] visual tokens from CLIP ViT-L/14@336:
      - Token 0:      Standard Layer-24 global [CLS] projected into 768-d CLIP space
      - Tokens 1..144: 12x12 (2x2 avg-pooled from 24x24) MaskCLIP value-projected patches
                       (uses the first 23 blocks for context and bypasses the final attention mixing)
    """
    vis = clip_model.visual
    B = pixels_336.shape[0]
    x = vis.conv1(pixels_336)                                    # [B, 1024, 24, 24]
    x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)            # [B, 576, 1024]
    cls = vis.class_embedding.to(x.dtype).view(1, 1, -1).expand(B, -1, -1)
    x = torch.cat([cls, x], dim=1)                               # [B, 577, 1024]
    x = x + vis.positional_embedding.to(x.dtype)
    x = vis.ln_pre(x)

    for blk in vis.transformer.resblocks[:-1]:
        x = blk(x)
    h23 = x                                                      # [B, 577, 1024]

    last_blk = vis.transformer.resblocks[-1]
    h24 = last_blk(h23)                                          # [B, 577, 1024]
    v_cls = (vis.ln_post(h24[:, :1]) @ vis.proj).float()         # [B, 1, 768]

    # MaskCLIP Value-Projection of last block
    y = last_blk.ln_1(h23[:, 1:])                                # [B, 576, 1024]
    D = y.shape[-1]
    v_proj = F.linear(y, last_blk.attn.in_proj_weight[2 * D :], last_blk.attn.in_proj_bias[2 * D :])
    v_out = F.linear(v_proj, last_blk.attn.out_proj.weight, last_blk.attn.out_proj.bias)
    f_mc_24 = (vis.ln_post(v_out) @ vis.proj).float()            # [B, 576, 768]

    # Exact 2x2 spatial average pooling: 24x24 -> 12x12 (144 tokens)
    f_mc_12 = (
        F.avg_pool2d(
            f_mc_24.view(B, GRID_RAW, GRID_RAW, EMBED_DIM_L336).permute(0, 3, 1, 2),
            kernel_size=2,
            stride=2,
        )
        .permute(0, 2, 3, 1)
        .reshape(B, GRID_POOLED * GRID_POOLED, EMBED_DIM_L336)
    )
    return torch.cat([v_cls, f_mc_12], dim=1)                    # [B, 145, 768]


class TextPrefixFrozenL336(nn.Module):
    """Frozen first 10 layers of CLIP ViT-L/14 Text Transformer (width=768, seq=32) — 0 GB disk cache!"""

    def __init__(self, clip_model):
        super().__init__()
        self.token_embedding = copy.deepcopy(clip_model.token_embedding)
        self.positional_embedding = nn.Parameter(
            clip_model.positional_embedding[:MAX_TEXT_LEN].detach().clone(), requires_grad=False
        )
        self.blocks = copy.deepcopy(clip_model.transformer.resblocks[:TEXT_SPLIT_LAYER])
        self.register_buffer("attn_mask", clip_model.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].clone())
        # Keep the original suffix to compute a fixed CLIP text anchor.
        self.frozen_suffix_blocks = copy.deepcopy(clip_model.transformer.resblocks[TEXT_SPLIT_LAYER:])
        self.frozen_ln_final = copy.deepcopy(clip_model.ln_final)
        self.frozen_text_proj = nn.Parameter(clip_model.text_projection.detach().clone(), requires_grad=False)

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, tokens_32: torch.Tensor, eos_idx: torch.Tensor):
        x = self.token_embedding(tokens_32) + self.positional_embedding.to(self.token_embedding.weight.dtype)
        mask = self.attn_mask.to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        t_h10 = x

        # Compute the frozen CLIP text anchor q_clip [B, 768]
        xf = t_h10
        for blk in self.frozen_suffix_blocks:
            xf = blk(xf, attn_mask=mask)
        xf = self.frozen_ln_final(xf)
        q_clip = xf[torch.arange(xf.size(0), device=xf.device), eos_idx] @ self.frozen_text_proj
        q_clip = F.normalize(q_clip.float(), dim=-1)
        return t_h10, q_clip


class TextSuffixL336(nn.Module):
    """Trainable last 2 blocks of CLIP ViT-L/14 Text Transformer + ln_final + text_projection (dim=768)."""

    def __init__(self, clip_model, unfreeze_blocks: int = 2, unfreeze_norm_proj: bool = True):
        super().__init__()
        self.blocks = copy.deepcopy(clip_model.transformer.resblocks[TEXT_SPLIT_LAYER:])
        self.ln_final = copy.deepcopy(clip_model.ln_final)
        self.text_projection = nn.Parameter(clip_model.text_projection.detach().clone())
        self.register_buffer("attn_mask", clip_model.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].clone())

        for p in self.parameters():
            p.requires_grad = False
        if unfreeze_blocks > 0:
            for blk in self.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
        if unfreeze_norm_proj:
            for p in self.ln_final.parameters():
                p.requires_grad = True
            self.text_projection.requires_grad = True

    def forward(self, t_h10: torch.Tensor, eos_idx: torch.Tensor, return_tokens: bool = False):
        x = t_h10
        mask = self.attn_mask.to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln_final(x)
        proj_tokens = x @ self.text_projection                   # [B, 32, 768] (stays in AMP TensorCore dtype!)
        pooled = proj_tokens[torch.arange(x.size(0), device=x.device), eos_idx]
        q_global = F.normalize(pooled.float(), dim=-1)
        if return_tokens:
            return q_global, proj_tokens
        return q_global


class CrossAttentionBlockL336(nn.Module):
    """Pre-LN Question-to-Image Multi-Head Cross-Attention + FFN (dim=768, 12 heads)."""

    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 2.0, dropout: float = 0.15):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.ln_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q_tokens: torch.Tensor, v_tokens: torch.Tensor) -> torch.Tensor:
        amp_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else q_tokens.dtype
        q_in = self.ln_q(q_tokens).to(amp_dtype)
        kv_in = self.ln_kv(v_tokens).to(amp_dtype)
        attn_out, _ = self.cross_attn(q_in, kv_in, kv_in, need_weights=False)
        x = q_tokens + self.drop1(attn_out)
        x = x + self.ffn(self.ln_ffn(x))
        return x


class MaskCLIPSpatialCrossAttnL336(nn.Module):
    """
    Dual-Path Spatial Attention over 144 MaskCLIP 12x12 Patches (strictly excluding [CLS]):
      1. Semantic grounding path (v_ground):
         A frozen CLIP text embedding queries the 144 patch vectors with a learned scale.
      2. Learned 2-Layer Pre-LN Question-to-Image Cross-Attention (dim=768, 12 heads):
         Produces a text-conditioned visual vector and a masked text summary.
    """

    def __init__(self, dim: int = 768, num_heads: int = 12, num_layers: int = 2, num_patches: int = 144, dropout: float = 0.15):
        super().__init__()
        self.spatial_pos = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        self.v_norm = nn.LayerNorm(dim)
        self.t_norm = nn.LayerNorm(dim)
        self.feat_drop = nn.Dropout(0.10)

        # Learnable log-temperature for frozen CLIP spatial grounding (init ~32.0)
        self.log_ground_temp = nn.Parameter(torch.tensor(3.4657))  # exp(3.4657) ~= 32.0

        self.layers = nn.ModuleList([
            CrossAttentionBlockL336(dim=dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.q2v_ln_q = nn.LayerNorm(dim)
        self.q2v_ln_kv = nn.LayerNorm(dim)
        self.q2v_pool = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.t_pool_score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(
        self,
        v_patches: torch.Tensor,
        t_tokens: torch.Tensor,
        q_global: torch.Tensor,
        q_clip: torch.Tensor,
        eos_idx: torch.Tensor,
        return_attn_map: bool = False,
    ):
        # v_patches: [B, 144, 768] (MaskCLIP spatial tokens ONLY, no [CLS])
        v_normed_raw = F.normalize(v_patches.float(), dim=-1)    # [B, 144, 768]

        # Path 1: CLIP cosine grounding (frozen q_clip <-> frozen MaskCLIP patches)
        if q_clip is None:
            if return_attn_map:
                raise ValueError("No grounding map exists in this ablation")
            v_ground = None
        else:
            temp = self.log_ground_temp.exp().clamp(10.0, 60.0)
            sim = torch.bmm(v_normed_raw, q_clip.float().unsqueeze(-1)).squeeze(-1)
            w_ground = torch.softmax(sim * temp, dim=-1)
            v_ground = F.normalize(torch.bmm(w_ground.unsqueeze(1), v_patches.float()).squeeze(1), dim=-1)

        # Path 2: Learned 2-layer Cross-Attention over all 144 spatial patches (AMP TensorCore native!)
        amp_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else v_patches.dtype
        v_in = (self.feat_drop(v_normed_raw) if self.training else v_normed_raw).to(amp_dtype)
        t_in = F.normalize(t_tokens.float(), dim=-1).to(amp_dtype)
        v_seq = (self.v_norm(v_in) + self.spatial_pos).to(amp_dtype)
        t_seq = self.t_norm(t_in).to(amp_dtype)

        for layer in self.layers:
            t_seq = layer(t_seq, v_seq)

        # Masked attentive pooling over valid question tokens
        seq_idx = torch.arange(t_seq.size(1), device=t_seq.device).unsqueeze(0)
        valid_mask = seq_idx <= eos_idx.unsqueeze(1)
        attn_logits = self.t_pool_score(t_seq).squeeze(-1).masked_fill(~valid_mask, -1e4)
        attn_weights = torch.softmax(attn_logits.float(), dim=-1).unsqueeze(-1)
        f_cross = F.normalize((t_seq.float() * attn_weights).sum(dim=1), dim=-1)

        # Question-conditioned learned spatial pooling
        q_query = self.q2v_ln_q(q_global).unsqueeze(1).to(amp_dtype)
        v_att_out, q2v_w = self.q2v_pool(
            q_query, self.q2v_ln_kv(v_seq).to(amp_dtype), self.q2v_ln_kv(v_seq).to(amp_dtype),
            need_weights=return_attn_map, average_attn_weights=True,
        )
        v_att = F.normalize(v_att_out.squeeze(1).float(), dim=-1)

        if return_attn_map:
            # Blend learned spatial attention & MaskCLIP grounding map for visualization [B, 12, 12]
            w_learned = q2v_w.squeeze(1).float()
            w_vis = 0.5 * w_ground + 0.5 * w_learned
            return v_att, f_cross, v_ground, {
                "ground_map": w_ground.view(-1, GRID_POOLED, GRID_POOLED),
                "learned_map": w_learned.view(-1, GRID_POOLED, GRID_POOLED),
                "combined_map": w_vis.view(-1, GRID_POOLED, GRID_POOLED),
            }
        return v_att, f_cross, v_ground


class GlobalLocalFusionHeadL336(nn.Module):
    """
    Fuses Global [CLS] + Learned Spatial Cross-Attention + MaskCLIP Grounded Stream.
    During training, the global image and its product with text share one dropout mask.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 1024,
        num_classes: int = 3000,
        dropout: float = 0.35,
        global_drop: float = 0.25,
    ):
        super().__init__()
        self.global_drop = global_drop
        # 7 streams: [v_global, q_global, g_prod, v_att, f_cross, v_ground, ground_prod]
        self.stream_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(7)])
        in_dim = embed_dim * 7
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.out_linear = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        v_global: torch.Tensor,
        q_global: torch.Tensor,
        v_att: torch.Tensor,
        f_cross: torch.Tensor,
        v_ground: torch.Tensor,
    ) -> torch.Tensor:
        g_prod = F.normalize(v_global * q_global, dim=-1)
        streams = [v_global, q_global, g_prod, v_att, f_cross]
        if v_ground is not None:
            streams.extend([v_ground, F.normalize(v_ground * q_global, dim=-1)])
        normed = [ln(s) for ln, s in zip(self.stream_norms, streams)]
        if v_ground is None:
            # Zero *after* affine normalization. Keep the input width and shared initialization fixed.
            normed.extend([torch.zeros_like(v_global), torch.zeros_like(v_global)])

        # Training-time Global-Stream Modality Dropout (drops streams 0 & 2 per sample with prob global_drop)
        if self.training:
            keep = (torch.rand((v_global.size(0), 1), device=v_global.device) >= self.global_drop).float()
            scale = 1.0 / (1.0 - self.global_drop)
            normed[0] = normed[0] * keep * scale
            normed[2] = normed[2] * keep * scale

        h = self.proj_in(torch.cat(normed, dim=-1))
        h = h * (1.0 + self.gate(h))
        h = self.act(h + self.res_block(h))
        return self.out_linear(self.drop(h))


class VQATrainingModelL336(nn.Module):
    """Trainable wrapper for D_L336 and E_L336 operating on cached [B, 145, 768] visual tokens + live frozen text prefix."""

    def __init__(self, variant_cfg: dict, clip_model):
        super().__init__()
        self.cfg = variant_cfg
        self.arch = variant_cfg["arch"]
        num_classes = variant_cfg["vocab_size"]

        self.text_suffix = TextSuffixL336(
            clip_model,
            unfreeze_blocks=variant_cfg["unfreeze_text_blocks"],
            unfreeze_norm_proj=True,
        )
        self.cross_attn = None
        if self.arch == "l336_global":
            self.head = ImprovedGlobalHead(
                embed_dim=EMBED_DIM_L336,
                hidden_dim=1024,
                num_classes=num_classes,
                dropout=0.30,
            )
        elif self.arch == "l336_spatial":
            self.cross_attn = MaskCLIPSpatialCrossAttnL336(
                dim=EMBED_DIM_L336,
                num_heads=12,
                num_layers=2,
                num_patches=GRID_POOLED * GRID_POOLED,
                dropout=0.15,
            )
            self.head = GlobalLocalFusionHeadL336(
                embed_dim=EMBED_DIM_L336,
                hidden_dim=1024,
                num_classes=num_classes,
                dropout=0.35,
                global_drop=variant_cfg.get("global_drop", 0.25),
            )
            if not variant_cfg.get("use_grounding", True):
                self.cross_attn.log_ground_temp.requires_grad_(False)
                self.head.stream_norms[5:].requires_grad_(False)
        else:
            raise ValueError(f"Unknown arch: {self.arch}")

    def forward(
        self,
        v_tokens_145: torch.Tensor,
        t_h10: torch.Tensor,
        q_clip: torch.Tensor,
        eos_idx: torch.Tensor,
        return_attn_map: bool = False,
    ):
        v_global = F.normalize(v_tokens_145[:, 0].float(), dim=-1)
        if self.arch == "l336_global":
            q_global = self.text_suffix(t_h10, eos_idx, return_tokens=False)
            return self.head(q_global, v_global)

        v_patches = v_tokens_145[:, 1:]                          # [B, 144, 768]
        if not self.cfg.get("use_grounding", True):
            q_clip = None
        q_global, t_tokens = self.text_suffix(t_h10, eos_idx, return_tokens=True)
        if return_attn_map:
            v_att, f_cross, v_ground, maps = self.cross_attn(
                v_patches, t_tokens, q_global, q_clip, eos_idx, return_attn_map=True
            )
            return self.head(v_global, q_global, v_att, f_cross, v_ground), maps

        v_att, f_cross, v_ground = self.cross_attn(
            v_patches, t_tokens, q_global, q_clip, eos_idx, return_attn_map=False
        )
        return self.head(v_global, q_global, v_att, f_cross, v_ground)


class OnlineDeploymentModelL336(nn.Module):
    """
    Full end-to-end deployment model (raw 336x336 image + raw length-32 token IDs -> logits + optional 12x12 heatmap).
    Uses the same feature extraction and precision policy as the cached model.
    """

    def __init__(self, base_clip_l336, trained_model: VQATrainingModelL336):
        super().__init__()
        self.cfg = trained_model.cfg
        self.arch = trained_model.arch
        self.use_vision = True
        self.use_spatial = self.cfg["use_spatial"]

        self.base_clip = base_clip_l336  # Shared frozen reference (eval, requires_grad=False)
        self.text_prefix = TextPrefixFrozenL336(base_clip_l336).to(dtype=torch.bfloat16)
        self.trained = copy.deepcopy(trained_model)

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.inference_mode()
    def forward(self, pixels_336: torch.Tensor, tokens_32: torch.Tensor, return_attn_map: bool = False):
        eos_idx = tokens_32.argmax(dim=-1)
        use_cuda = pixels_336.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            v_tokens_145 = extract_l336_visual_tokens(self.base_clip, pixels_336).half()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            t_h10, q_clip = self.text_prefix(tokens_32, eos_idx)
            return self.trained(v_tokens_145.to(t_h10.dtype), t_h10, q_clip, eos_idx, return_attn_map=return_attn_map)


def compute_exact_macs_l336(cfg: dict) -> int:
    """Analytical single-sample dense MACs (batch=1, 336x336 image, 32 tokens)."""
    def transformer_macs(num_layers: int, seq_len: int, width: int, mlp_width: int) -> int:
        attn = 4 * seq_len * width * width + 2 * seq_len * seq_len * width
        mlp = 2 * seq_len * width * mlp_width
        return num_layers * (attn + mlp)

    # Text tower: 12 layers, seq=32, width=768, mlp=3072 + 2 suffix passes (frozen anchor + tuned suffix)
    macs = transformer_macs(10, MAX_TEXT_LEN, 768, 3072) + 2 * (transformer_macs(2, MAX_TEXT_LEN, 768, 3072) + 768 * 768)
    # Vision tower ViT-L/14@336: conv1 (576 * 3 * 14 * 14 * 1024) + 24 layers (seq=577, width=1024, mlp=4096) + proj
    macs += 576 * 3 * 14 * 14 * 1024
    macs += transformer_macs(24, 577, 1024, 4096)
    # MaskCLIP V-proj + out_proj (576 * 2 * 1024^2) + projection 577 * 1024 * 768
    macs += 576 * 2 * 1024 * 1024 + 577 * 1024 * 768

    num_classes = cfg["vocab_size"]
    if cfg["arch"] == "l336_global":
        macs += 2 * (768 * 1024) + 2 * (1024 * 1024) + (3584 * 1024) + 2 * (1024 * 1024) + 1024 * num_classes
    else:
        # 2 CrossAttentionBlocks (Q=32, KV=144, dim=768, mlp=1536)
        for _ in range(2):
            macs += (32 + 2 * 144 + 32) * 768 * 768 + 2 * 32 * 144 * 768
            macs += 2 * 32 * 768 * 1536
        # q2v_pool (Q=1, KV=144, dim=768) + MaskCLIP grounding dot (144*768*2) + t_pool_score
        macs += (1 + 2 * 144 + 1) * 768 * 768 + 2 * 144 * 768 + 2 * 144 * 768 + 32 * (768 * 384 + 384)
        # GlobalLocalFusionHeadL336 (5376->1024, gate 1024^2, res 2x 1024^2, out 1024->C)
        macs += 5376 * 1024 + 1024 * 1024 + 2 * (1024 * 1024) + 1024 * num_classes
    return int(macs)


def measure_online_latency_l336_ms(
    online_model: OnlineDeploymentModelL336,
    sample_pixels: torch.Tensor,
    sample_tokens: torch.Tensor,
    device: torch.device,
    warmup: int = 15,
    repeats: int = 60,
) -> float:
    online_model.eval()
    px = sample_pixels.to(device)
    tk = sample_tokens.to(device)
    timings = []
    with torch.inference_mode():
        for step in range(warmup + repeats):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = online_model(px, tk)
            torch.cuda.synchronize(device)
            if step >= warmup:
                timings.append((time.perf_counter() - t0) * 1000.0)
    timings.sort()
    return float(timings[len(timings) // 2])
