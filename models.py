"""CLIP VQA models: exact baselines (A, B, C), improved global (D), and spatial cross-attention (E / E-3000)."""

import copy
import hashlib
import math
from download_backbones import MODEL_DIR
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

from config import CLIP_MODEL_NAME, CLIP_PRETRAINED, MAX_TEXT_LEN, SEED, SPLIT_LAYER


def load_clip_offline():
    local = MODEL_DIR / "b32.safetensors"
    model, _, _ = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=str(local) if local.is_file() else CLIP_PRETRAINED)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_tokenizer():
    return open_clip.get_tokenizer(CLIP_MODEL_NAME)


def head_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for p in module.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def init_prior_bias(linear: nn.Linear, train_targets_tenths: torch.Tensor):
    """Initialize output bias to log-odds of empirical soft target prior to eliminate epoch-1 shock."""
    with torch.no_grad():
        probs = (train_targets_tenths.float().mean(dim=0) / 10.0).clamp(1e-4, 0.99)
        bias = torch.log(probs / (1.0 - probs))
        linear.bias.copy_(bias.to(linear.bias.device, dtype=linear.bias.dtype))


class TextSuffix(nn.Module):
    """
    Last (12 - SPLIT_LAYER) blocks of CLIP Text Transformer + ln_final + text_projection.
    Mathematically identical to running the full CLIP text tower on length-32 tokens.
    """

    def __init__(self, clip_model, unfreeze_blocks: int = 1, unfreeze_norm_proj: bool = False):
        super().__init__()
        self.blocks = copy.deepcopy(clip_model.transformer.resblocks[SPLIT_LAYER:])
        self.ln_final = copy.deepcopy(clip_model.ln_final)
        self.text_projection = nn.Parameter(clip_model.text_projection.detach().clone())
        self.register_buffer("attn_mask", clip_model.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].clone())

        # Freeze everything first
        for p in self.parameters():
            p.requires_grad = False

        # Unfreeze requested last N blocks (0, 1, or 2)
        if unfreeze_blocks > 0:
            for blk in self.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
        if unfreeze_norm_proj:
            for p in self.ln_final.parameters():
                p.requires_grad = True
            self.text_projection.requires_grad = True

        self.unfreeze_blocks = unfreeze_blocks
        self.unfreeze_norm_proj = unfreeze_norm_proj

    def forward(self, h10: torch.Tensor, eos_idx: torch.Tensor, return_tokens: bool = False):
        # h10: [B, 32, 512]
        x = h10
        num_total = len(self.blocks)
        num_frozen = num_total - self.unfreeze_blocks
        mask = self.attn_mask
        for idx, blk in enumerate(self.blocks):
            if idx < num_frozen:
                with torch.no_grad():
                    x = blk(x, attn_mask=mask)
            else:
                x = blk(x, attn_mask=mask)
        x = self.ln_final(x)
        proj_tokens = x @ self.text_projection  # [B, 32, 512]
        pooled = proj_tokens[torch.arange(x.size(0), device=x.device), eos_idx]
        q_global = F.normalize(pooled.float(), dim=-1)
        if return_tokens:
            return q_global, proj_tokens.float()
        return q_global


class VisionSuffix(nn.Module):
    """
    Last (12 - SPLIT_LAYER) blocks of CLIP Vision Transformer + ln_post + visual.proj.
    Projects ALL 50 tokens (CLS + 7x7 spatial patches) into CLIP's aligned 512-dim space.
    """

    def __init__(self, clip_model, unfreeze_blocks: int = 2, unfreeze_norm_proj: bool = True, feat_drop: float = 0.1):
        super().__init__()
        self.blocks = copy.deepcopy(clip_model.visual.transformer.resblocks[SPLIT_LAYER:])
        self.ln_post = copy.deepcopy(clip_model.visual.ln_post)
        self.proj = nn.Parameter(clip_model.visual.proj.detach().clone())
        self.feat_drop = nn.Dropout(feat_drop)

        for p in self.parameters():
            p.requires_grad = False

        if unfreeze_blocks > 0:
            for blk in self.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
        if unfreeze_norm_proj:
            for p in self.ln_post.parameters():
                p.requires_grad = True
            self.proj.requires_grad = True

        self.unfreeze_blocks = unfreeze_blocks

    def forward(self, h10: torch.Tensor):
        # h10: [B, 50, 768]
        x = self.feat_drop(h10) if self.training else h10
        num_total = len(self.blocks)
        num_frozen = num_total - self.unfreeze_blocks
        for idx, blk in enumerate(self.blocks):
            if idx < num_frozen:
                with torch.no_grad():
                    x = blk(x)
            else:
                x = blk(x)
        x = self.ln_post(x)
        tokens_512 = (x @ self.proj).float()  # [B, 50, 512]
        v_global = F.normalize(tokens_512[:, 0], dim=-1)
        return v_global, tokens_512


class BaselineFusionHead(nn.Module):
    """Exact lkylkyhyl/shenjingwangluo fusion head: [v, q, v*q] -> Linear(1536,512) -> ReLU -> Drop(0.2) -> Linear."""

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 512, num_classes: int = 1000, dropout: float = 0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3 * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    @property
    def out_linear(self) -> nn.Linear:
        return self.network[-1]

    def forward(self, q: torch.Tensor, v: torch.Tensor | None = None) -> torch.Tensor:
        if v is None:
            zeros = torch.zeros_like(q)
            feats = torch.cat([zeros, q, zeros], dim=-1)
        else:
            feats = torch.cat([v, q, v * q], dim=-1)
        return self.network(feats)


class ImprovedGlobalHead(nn.Module):
    """
    Model D head:
    - Fixes v*q 20x magnitude shrinkage via L2-normalization of interaction terms + per-stream LayerNorm
    - Symmetric FiLM gating + Residual GELU MLP (hidden=768)
    """

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 768, num_classes: int = 1000, dropout: float = 0.3):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.q_proj = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.prod_norm = nn.LayerNorm(embed_dim)
        self.diff_norm = nn.LayerNorm(embed_dim)

        self.gate_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.gate_q = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())

        in_dim = hidden_dim * 2 + embed_dim * 2
        self.joint = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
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

    def forward(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        prod = self.prod_norm(F.normalize(v * q, dim=-1))
        diff = self.diff_norm(F.normalize(torch.abs(v - q), dim=-1))

        vh = self.v_proj(v)
        qh = self.q_proj(q)
        v_mod = vh * (1.0 + self.gate_v(qh))
        q_mod = qh * (1.0 + self.gate_q(vh))

        h = self.joint(torch.cat([v_mod, q_mod, prod, diff], dim=-1))
        h = self.act(h + self.res_block(h))
        return self.out_linear(self.drop(h))


class CrossAttentionBlock(nn.Module):
    """Pre-LN Question-to-Image Multi-Head Cross-Attention + FFN."""

    def __init__(self, dim: int = 512, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.15):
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
        attn_out, _ = self.cross_attn(self.ln_q(q_tokens), self.ln_kv(v_tokens), self.ln_kv(v_tokens), need_weights=False)
        x = q_tokens + self.drop1(attn_out)
        x = x + self.ffn(self.ln_ffn(x))
        return x


class SpatialCrossAttnModule(nn.Module):
    """
    2-layer Question-to-Image Cross-Attention over all 50 CLIP visual tokens (CLS + 7x7 patches)
    + Question-guided spatial visual pooling + Masked attentive text pooling.
    """

    def __init__(self, dim: int = 512, num_heads: int = 8, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.spatial_pos = nn.Parameter(torch.randn(1, 50, dim) * 0.02)
        self.v_norm = nn.LayerNorm(dim)
        self.t_norm = nn.LayerNorm(dim)

        self.layers = nn.ModuleList([
            CrossAttentionBlock(dim=dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Global-question guided spatial visual attention pooling
        self.q2v_ln_q = nn.LayerNorm(dim)
        self.q2v_ln_kv = nn.LayerNorm(dim)
        self.q2v_pool = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        # Learned masked attentive pooling over cross-attended question tokens
        self.t_pool_score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, v_tokens: torch.Tensor, t_tokens: torch.Tensor, q_global: torch.Tensor, eos_idx: torch.Tensor):
        # v_tokens: [B, 50, 512], t_tokens: [B, 32, 512], q_global: [B, 512], eos_idx: [B]
        v_seq = self.v_norm(F.normalize(v_tokens, dim=-1)) + self.spatial_pos
        t_seq = self.t_norm(F.normalize(t_tokens, dim=-1))

        for layer in self.layers:
            t_seq = layer(t_seq, v_seq)

        # Masked attentive pooling over valid question tokens (0 .. eos_idx inclusive)
        seq_idx = torch.arange(t_seq.size(1), device=t_seq.device).unsqueeze(0)
        valid_mask = seq_idx <= eos_idx.unsqueeze(1)  # [B, 32]
        attn_logits = self.t_pool_score(t_seq).squeeze(-1)  # [B, 32]
        attn_logits = attn_logits.masked_fill(~valid_mask, -1e4)
        attn_weights = torch.softmax(attn_logits.float(), dim=-1).unsqueeze(-1)  # [B, 32, 1]
        f_cross = F.normalize((t_seq.float() * attn_weights).sum(dim=1), dim=-1)

        # Question-conditioned visual spatial pooling
        q_query = self.q2v_ln_q(q_global).unsqueeze(1)  # [B, 1, 512]
        v_att_out, _ = self.q2v_pool(q_query, self.q2v_ln_kv(v_seq), self.q2v_ln_kv(v_seq), need_weights=False)
        v_att = F.normalize(v_att_out.squeeze(1).float(), dim=-1)

        return v_att, f_cross


class GlobalLocalFusionHead(nn.Module):
    """Fuses Global CLIP alignment stream + Localized Spatial Cross-Attention stream."""

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 768, num_classes: int = 1000, dropout: float = 0.35):
        super().__init__()
        self.stream_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(6)])
        in_dim = embed_dim * 6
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

    def forward(self, v_global: torch.Tensor, q_global: torch.Tensor, v_att: torch.Tensor, f_cross: torch.Tensor):
        g_prod = F.normalize(v_global * q_global, dim=-1)
        l_prod = F.normalize(v_att * q_global, dim=-1)
        streams = [v_global, q_global, g_prod, v_att, f_cross, l_prod]
        normed = [ln(s) for ln, s in zip(self.stream_norms, streams)]
        h = self.proj_in(torch.cat(normed, dim=-1))
        h = h * (1.0 + self.gate(h))
        h = self.act(h + self.res_block(h))
        return self.out_linear(self.drop(h))


class VQATrainingModel(nn.Module):
    """Unified trainable wrapper for A, B, C, D, E, E_v3000 operating on pre-cached layer-10 features."""

    def __init__(self, variant_cfg: dict, clip_model=None):
        super().__init__()
        self.cfg = variant_cfg
        self.arch = variant_cfg["arch"]
        num_classes = variant_cfg["vocab_size"]

        self.text_suffix = None
        self.vision_suffix = None
        self.cross_attn = None

        if self.arch in ("baseline_A", "baseline_B", "baseline_C"):
            # Identical seed for A, B, C head initialization (verified via SHA-256)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEED)
                self.head = BaselineFusionHead(512, 512, num_classes, dropout=0.2)
            if self.arch == "baseline_C":
                self.text_suffix = TextSuffix(clip_model, unfreeze_blocks=1, unfreeze_norm_proj=False)
        elif self.arch == "improved_global":
            self.text_suffix = TextSuffix(
                clip_model,
                unfreeze_blocks=variant_cfg["unfreeze_text_blocks"],
                unfreeze_norm_proj=True,
            )
            self.head = ImprovedGlobalHead(512, 768, num_classes, dropout=0.3)
        elif self.arch == "spatial_xattn":
            self.text_suffix = TextSuffix(
                clip_model,
                unfreeze_blocks=variant_cfg["unfreeze_text_blocks"],
                unfreeze_norm_proj=True,
            )
            self.vision_suffix = VisionSuffix(
                clip_model,
                unfreeze_blocks=variant_cfg["unfreeze_vision_blocks"],
                unfreeze_norm_proj=True,
                feat_drop=0.1,
            )
            self.cross_attn = SpatialCrossAttnModule(dim=512, num_heads=8, num_layers=2, dropout=0.15)
            self.head = GlobalLocalFusionHead(512, 768, num_classes, dropout=0.35)
        else:
            raise ValueError(f"Unknown arch: {self.arch}")

    def forward(self, v_in=None, t_in=None, eos_idx=None):
        if self.arch == "baseline_A":
            return self.head(t_in.float(), None)
        if self.arch == "baseline_B":
            return self.head(t_in.float(), v_in.float())
        if self.arch == "baseline_C":
            q = self.text_suffix(t_in, eos_idx, return_tokens=False)
            return self.head(q, v_in.float())
        if self.arch == "improved_global":
            q = self.text_suffix(t_in, eos_idx, return_tokens=False)
            return self.head(q, v_in.float())
        if self.arch == "spatial_xattn":
            v_global, v_tokens = self.vision_suffix(v_in)
            q_global, t_tokens = self.text_suffix(t_in, eos_idx, return_tokens=True)
            v_att, f_cross = self.cross_attn(v_tokens, t_tokens, q_global, eos_idx)
            return self.head(v_global, q_global, v_att, f_cross)
        raise ValueError(self.arch)


class OnlineDeploymentModel(nn.Module):
    """
    Full end-to-end deployment model (raw 224x224 image + raw length-32 token IDs -> logits).
    Used for:
      1. Exact parity verification against cached-prefix training predictions
      2. True deployment parameter count
      3. Real end-to-end online inference latency (batch=1)
    """

    def __init__(self, base_clip, trained_model: VQATrainingModel):
        super().__init__()
        self.cfg = trained_model.cfg
        self.arch = trained_model.arch
        self.use_vision = self.cfg["use_vision"]
        self.use_spatial = self.cfg["use_spatial"]

        # Copy text prefix (token_embedding, pos_embed[:32], blocks[:10])
        self.token_embedding = copy.deepcopy(base_clip.token_embedding)
        self.positional_embedding = nn.Parameter(
            base_clip.positional_embedding[:MAX_TEXT_LEN].detach().clone(), requires_grad=False
        )
        self.text_prefix = copy.deepcopy(base_clip.transformer.resblocks[:SPLIT_LAYER])
        self.register_buffer("attn_mask", base_clip.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].clone())

        if trained_model.text_suffix is not None:
            self.text_suffix = copy.deepcopy(trained_model.text_suffix)
        else:
            self.text_suffix = TextSuffix(base_clip, unfreeze_blocks=0, unfreeze_norm_proj=False)

        self.vision_prefix_embeds = None
        self.vision_prefix = None
        self.vision_suffix = None
        if self.use_vision:
            self.vis_conv1 = copy.deepcopy(base_clip.visual.conv1)
            self.vis_class_emb = nn.Parameter(base_clip.visual.class_embedding.detach().clone(), requires_grad=False)
            self.vis_pos_emb = nn.Parameter(base_clip.visual.positional_embedding.detach().clone(), requires_grad=False)
            self.vis_ln_pre = copy.deepcopy(base_clip.visual.ln_pre)
            self.vision_prefix = copy.deepcopy(base_clip.visual.transformer.resblocks[:SPLIT_LAYER])
            if trained_model.vision_suffix is not None:
                self.vision_suffix = copy.deepcopy(trained_model.vision_suffix)
            else:
                self.vision_suffix = VisionSuffix(base_clip, unfreeze_blocks=0, unfreeze_norm_proj=False, feat_drop=0.0)

        self.cross_attn = copy.deepcopy(trained_model.cross_attn) if trained_model.cross_attn is not None else None
        self.head = copy.deepcopy(trained_model.head)

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def encode_vision_prefix(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.vis_conv1(pixels)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.vis_class_emb.to(x.dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.vis_pos_emb.to(x.dtype)
        x = self.vis_ln_pre(x)
        for blk in self.vision_prefix:
            x = blk(x)
        return x

    def encode_text_prefix(self, tokens_32: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(tokens_32) + self.positional_embedding.to(self.token_embedding.weight.dtype)
        for blk in self.text_prefix:
            x = blk(x, attn_mask=self.attn_mask)
        return x

    @torch.inference_mode()
    def forward(self, pixels: torch.Tensor | None, tokens_32: torch.Tensor) -> torch.Tensor:
        eos_idx = tokens_32.argmax(dim=-1)
        t_h10 = self.encode_text_prefix(tokens_32)
        if not self.use_vision:
            q = self.text_suffix(t_h10, eos_idx, return_tokens=False)
            return self.head(q, None)

        v_h10 = self.encode_vision_prefix(pixels)
        v_global, v_tokens = self.vision_suffix(v_h10)
        if not self.use_spatial:
            q = self.text_suffix(t_h10, eos_idx, return_tokens=False)
            return self.head(q, v_global)

        q_global, t_tokens = self.text_suffix(t_h10, eos_idx, return_tokens=True)
        v_att, f_cross = self.cross_attn(v_tokens, t_tokens, q_global, eos_idx)
        return self.head(v_global, q_global, v_att, f_cross)


def compute_exact_macs(cfg: dict) -> int:
    """
    Analytical single-sample dense MACs (1 multiply-accumulate = 1 MAC, batch=1, 224x224 image, 32 tokens).
    Includes conv1, all Transformer QKV/Out/Attention-matmuls/MLP, projections, cross-attention, and head.
    """
    def transformer_macs(num_layers: int, seq_len: int, width: int, mlp_width: int) -> int:
        attn = 4 * seq_len * width * width + 2 * seq_len * seq_len * width
        mlp = 2 * seq_len * width * mlp_width
        return num_layers * (attn + mlp)

    # Text tower: 12 layers, seq=32, width=512, mlp=2048 + text_projection 512x512
    macs = transformer_macs(12, MAX_TEXT_LEN, 512, 2048) + 512 * 512

    if cfg["use_vision"]:
        # Vision tower: conv1 (49 patches * 3 * 32 * 32 * 768) + 12 layers (seq=50, width=768, mlp=3072)
        macs += 49 * 3 * 32 * 32 * 768
        macs += transformer_macs(12, 50, 768, 3072)
        # Visual projection: 1 token (CLS) for global, 50 tokens for spatial
        proj_tokens = 50 if cfg["use_spatial"] else 1
        macs += proj_tokens * 768 * 512

    num_classes = cfg["vocab_size"]
    arch = cfg["arch"]
    if arch in ("baseline_A", "baseline_B", "baseline_C"):
        macs += 1536 * 512 + 512 * num_classes
    elif arch == "improved_global":
        # v_proj, q_proj, gate_v, gate_q, joint(2560->768), res(2x 768->768), out(768->C)
        macs += 2 * (512 * 768) + 2 * (768 * 768) + (2560 * 768) + 2 * (768 * 768) + 768 * num_classes
    elif arch == "spatial_xattn":
        # 2 CrossAttentionBlocks (Q=32, KV=50, dim=512, mlp=1024)
        for _ in range(2):
            # Q proj (32*512*512) + K,V proj (2*50*512*512) + Out proj (32*512*512) + 2 attn matmuls (2*32*50*512)
            macs += (32 + 2 * 50 + 32) * 512 * 512 + 2 * 32 * 50 * 512
            macs += 2 * 32 * 512 * 1024
        # q2v_pool (Q=1, KV=50, dim=512)
        macs += (1 + 2 * 50 + 1) * 512 * 512 + 2 * 1 * 50 * 512
        # t_pool_score (32 * (512*256 + 256*1))
        macs += 32 * (512 * 256 + 256)
        # GlobalLocalFusionHead (3072->768, gate 768->768, res 2x 768->768, out 768->C)
        macs += 3072 * 768 + 768 * 768 + 2 * (768 * 768) + 768 * num_classes
    return int(macs)


def measure_online_latency_ms(
    online_model: OnlineDeploymentModel,
    sample_pixels: torch.Tensor,
    sample_tokens: torch.Tensor,
    device: torch.device,
    warmup: int = 20,
    repeats: int = 100,
) -> tuple[float, list[float]]:
    online_model.eval()
    px = sample_pixels.to(device) if online_model.use_vision else None
    tk = sample_tokens.to(device)
    timings = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for step in range(warmup + repeats):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = online_model(px, tk)
            torch.cuda.synchronize(device)
            if step >= warmup:
                timings.append((time.perf_counter() - t0) * 1000.0)
    timings_sorted = sorted(timings)
    p50 = timings_sorted[len(timings_sorted) // 2]
    return float(p50), timings
