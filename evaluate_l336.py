"""Score D-L336 and E-L336 on public val2014 and export per-question answers."""

import json
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from evaluate_full import compute_fast_metrics, export_predictions, write_csv
from l336_config import (
    BASE_CACHE_DIR,
    FULL_DOWNLOADS_DIR,
    L336_EXPERIMENTS,
    L336_RESULTS_DIR,
    L336_RUNS_DIR,
    L336_VARIANT_ORDER,
)
from l336_models import (
    OnlineDeploymentModelL336,
    TextPrefixFrozenL336,
    VQATrainingModelL336,
    compute_exact_macs_l336,
    load_clip_l336_offline,
    measure_online_latency_l336_ms,
)
from prepare_l336_cache import decode_full_resize_336, pixels_from_uint8
from train_full import score_batch_preds
from train_l336 import L336SplitStore
from vqa_scoring import normalize_vqa_answer, paired_image_bootstrap


@torch.inference_mode()
def predict_full_test_l336(
    model: VQATrainingModelL336,
    text_prefix: TextPrefixFrozenL336,
    store: L336SplitStore,
    batch_size: int = 256,
):
    model.eval()
    device = store.device
    n = len(store)
    preds = np.zeros(n, dtype=np.int32)
    confs = np.zeros(n, dtype=np.float32)
    scores_tenths = np.zeros(n, dtype=np.int16)
    logits_first16 = np.zeros((16, store.vocab_size), dtype=np.float32)

    if store.use_spatial:
        for _, c_start, _, c_path, q_pos_np in store.chunks:
            vis_chunk = torch.as_tensor(np.load(c_path), device=device, dtype=torch.bfloat16)
            q_pos_gpu = torch.as_tensor(q_pos_np, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(q_pos_gpu), batch_size):
                    idx_g = q_pos_gpu[start : start + batch_size]
                    idx_np = q_pos_np[start : start + batch_size]
                    v_in = vis_chunk[store.img_slots[idx_g] - c_start]
                    t_h10, q_clip = text_prefix(store.tokens_32[idx_g], store.eos_idx[idx_g])
                    logits = model(v_in, t_h10, q_clip, store.eos_idx[idx_g]).float()
                    vals, cls = logits.max(dim=-1)
                    sc = score_batch_preds(cls, store.target_idx[idx_g], store.target_val[idx_g])
                    preds[idx_np] = cls.cpu().numpy()
                    confs[idx_np] = vals.sigmoid().cpu().numpy()
                    scores_tenths[idx_np] = sc.cpu().numpy()
                    mask16 = idx_np < 16
                    if mask16.any():
                        logits_first16[idx_np[mask16]] = logits.cpu().numpy()[mask16]
            del vis_chunk
    else:
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx_g = all_idx[start:end]
                v_in = store.vis_cls_all[store.img_slots[idx_g]]
                t_h10, q_clip = text_prefix(store.tokens_32[idx_g], store.eos_idx[idx_g])
                logits = model(v_in, t_h10, q_clip, store.eos_idx[idx_g]).float()
                if start == 0:
                    logits_first16[:] = logits[:16].cpu().numpy()
                vals, cls = logits.max(dim=-1)
                sc = score_batch_preds(cls, store.target_idx[idx_g], store.target_val[idx_g])
                preds[start:end] = cls.cpu().numpy()
                confs[start:end] = vals.sigmoid().cpu().numpy()
                scores_tenths[start:end] = sc.cpu().numpy()

    return preds, confs, scores_tenths, torch.from_numpy(logits_first16)


def main():
    L336_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    df_test = pd.read_parquet(BASE_CACHE_DIR / "test_records.parquet")
    image_ids = df_test["image_id"].to_numpy(dtype=np.int64)
    answer_types = df_test["answer_type"].astype(str).str.lower().to_numpy()
    q_low = df_test["question"].astype(str).str.strip().str.lower().tolist()
    qbuckets = np.empty(len(q_low), dtype=object)
    for i, q in enumerate(q_low):
        if q.startswith(("what color", "what colour")):
            qbuckets[i] = "what_color"
        elif q.startswith("how many"):
            qbuckets[i] = "how_many"
        elif q.startswith(("what is", "what are", "what kind", "what type", "which")):
            qbuckets[i] = "object_attr"
        elif q.startswith(("where", "who")):
            qbuckets[i] = "where_who"
        else:
            qbuckets[i] = "other_q"

    ref_norm_list = [normalize_vqa_answer(r) for r in df_test["reference"].tolist()]
    official_pairs = np.array(json.loads((BASE_CACHE_DIR / "official_val_pairs.json").read_text(encoding="utf-8")), dtype=np.int64)
    small_slice_mask = np.load(BASE_CACHE_DIR / "small_test_slice_mask.npy")
    vocab = json.loads((BASE_CACHE_DIR / "vocab_3000.json").read_text(encoding="utf-8"))
    ans2idx = {a: i for i, a in enumerate(vocab)}
    ref_norm_idx = np.array([ans2idx.get(a, -1) for a in ref_norm_list], dtype=np.int32)

    # 16 raw val2014 images at 336x336 for exact online parity + batch=1 latency
    with zipfile.ZipFile(FULL_DOWNLOADS_DIR / "val2014.zip", "r") as zf:
        imgs_16 = [decode_full_resize_336(zf.read(f"val2014/COCO_val2014_{int(i):012d}.jpg")) for i in image_ids[:16]]
    pixels_16 = pixels_from_uint8(np.stack(imgs_16, axis=0), device)
    tokens_16 = torch.from_numpy(np.load(BASE_CACHE_DIR / "txt_tokens_test.npy")[:16].astype(np.int64)).to(device)

    base_clip = load_clip_l336_offline().to(device).eval()
    text_prefix = TextPrefixFrozenL336(base_clip).to(device, dtype=torch.bfloat16).eval()

    metrics_map, scores_map = {}, {}
    summary_rows, eff_rows = [], []

    for v in L336_VARIANT_ORDER:
        t0 = time.perf_counter()
        cfg = L336_EXPERIMENTS[v]
        run_dir = L336_RUNS_DIR / v
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        hist = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))

        model = VQATrainingModelL336(cfg, clip_model=base_clip).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])

        test_store = L336SplitStore("test", cfg, device)
        preds, confs, scores_tenths, logits_16 = predict_full_test_l336(model, text_prefix, test_store, batch_size=256)
        m = compute_fast_metrics(preds, scores_tenths, vocab, answer_types, qbuckets, ref_norm_idx, official_pairs, small_slice_mask)
        m["best_epoch"] = int(ckpt["epoch"])
        m["dev_vqa_accuracy"] = float(ckpt["dev_vqa_accuracy"])

        online = OnlineDeploymentModelL336(base_clip, model).to(device).eval()
        online.text_prefix = online.text_prefix.to(device, dtype=torch.bfloat16)
        with torch.inference_mode():
            online_logits = online(pixels_16, tokens_16).float().cpu()
        parity_diff = float((online_logits - logits_16).abs().max().item())
        latency_ms = measure_online_latency_l336_ms(online, pixels_16[:1], tokens_16[:1], device)
        macs_g = compute_exact_macs_l336(cfg) / 1e9
        deploy_params = sum(p.numel() for p in online.parameters())
        train_params = int(ckpt["trainable_params"])

        m["online_parity_max_diff"] = parity_diff
        m["online_latency_ms"] = latency_ms
        m["macs_g"] = macs_g
        m["deploy_params_m"] = deploy_params / 1e6
        m["trainable_params_m"] = train_params / 1e6
        m["peak_train_vram_gib"] = float(ckpt["peak_vram_gib"])
        metrics_map[v] = m
        scores_map[v] = scores_tenths

        summary_rows.append({
            "variant": v,
            "name": cfg["name"],
            "val2014_vqa_acc": round(m["vqa_accuracy"], 2),
            "yes_no": round(m["by_answer_type"]["yes/no"]["vqa_accuracy"], 2),
            "number": round(m["by_answer_type"]["number"]["vqa_accuracy"], 2),
            "other": round(m["by_answer_type"]["other"]["vqa_accuracy"], 2),
            "what_color": round(m["by_question_bucket"]["what_color"]["vqa_accuracy"], 2),
            "how_many": round(m["by_question_bucket"]["how_many"]["vqa_accuracy"], 2),
            "object_attr": round(m["by_question_bucket"]["object_attr"]["vqa_accuracy"], 2),
            "where_who": round(m["by_question_bucket"]["where_who"]["vqa_accuracy"], 2),
            "pairs_both_pct": round(m["pairs_both_correct_pct"], 2),
            "pairs_both_cnt": m["pairs_both_correct"],
            "small_4504_acc": round(m["small_slice_4504_vqa_accuracy"], 2),
            "dev_vqa_acc": round(m["dev_vqa_accuracy"], 2),
            "best_epoch": m["best_epoch"],
        })
        eff_rows.append({
            "variant": v,
            "deploy_params_m": round(m["deploy_params_m"], 2),
            "trainable_params_m": round(m["trainable_params_m"], 2),
            "macs_g": round(m["macs_g"], 2),
            "online_latency_ms": round(m["online_latency_ms"], 2),
            "peak_train_vram_gib": round(m["peak_train_vram_gib"], 2),
            "online_parity_max_diff": round(parity_diff, 5),
        })

        print(
            f"[{v}] Official val2014 (214,354 QA) = {m['vqa_accuracy']:.2f}% | "
            f"Y/N={m['by_answer_type']['yes/no']['vqa_accuracy']:.2f}%, "
            f"Num={m['by_answer_type']['number']['vqa_accuracy']:.2f}%, "
            f"Other={m['by_answer_type']['other']['vqa_accuracy']:.2f}% | "
            f"Color={m['by_question_bucket']['what_color']['vqa_accuracy']:.2f}% | "
            f"Pairs={m['pairs_both_correct']:,}/{m['pairs_total']:,} ({m['pairs_both_correct_pct']:.2f}%) | "
            f"4504-slice={m['small_slice_4504_vqa_accuracy']:.2f}% | "
            f"Lat={latency_ms:.1f}ms | Parity={parity_diff:.2e} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        export_predictions(L336_RESULTS_DIR, v, df_test, preds, scores_tenths, vocab)
        del model, online, test_store
        torch.cuda.empty_cache()

    # Paired image-cluster bootstrap CI: E_L336 vs D_L336 (scores in tenths, computes B - A)
    ci_e_vs_d = paired_image_bootstrap(image_ids, scores_map["D_L336"], scores_map["E_L336"], trials=2000)
    print(
        f"\n[Bootstrap 95% CI] E_L336 - D_L336 = {ci_e_vs_d['difference_pp']:+.2f} pp "
        f"[{ci_e_vs_d['ci95_low_pp']:+.2f}, {ci_e_vs_d['ci95_high_pp']:+.2f}]",
        flush=True,
    )

    meta = json.loads((BASE_CACHE_DIR / "cache_meta.json").read_text(encoding="utf-8"))
    out_json = {"evaluation": meta.get("evaluation", "legacy_all_normalized"), "variants": metrics_map, "bootstrap_E_L336_minus_D_L336": ci_e_vs_d}
    (L336_RESULTS_DIR / "metrics_l336.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    write_csv(L336_RESULTS_DIR / "comparison_l336.csv", summary_rows)
    write_csv(L336_RESULTS_DIR / "efficiency_l336.csv", eff_rows)
    print(f"\n[Saved] All L336 evaluation artifacts written to {L336_RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
