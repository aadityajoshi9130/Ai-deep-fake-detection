"""DeepGuard AI - Statistical Analysis of Video Diagnostics.
Calculates distributions (min, max, mean, median, std) for REAL vs FAKE videos,
analyzes distribution overlap, tests stream ablation (Spatial only, Temporal only, Frequency only, and combinations),
evaluates decision thresholds, and generates confusion matrices.
"""

import json
import numpy as np
from pathlib import Path


def compute_stats(arr):
    if not arr:
        return {"min": None, "max": None, "mean": None, "median": None, "std": None}
    a = np.array(arr)
    return {
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
        "mean": round(float(np.mean(a)), 4),
        "median": round(float(np.median(a)), 4),
        "std": round(float(np.std(a)), 4),
    }


def main():
    report_path = Path("scratch/video_diagnostics_report.json")
    if not report_path.exists():
        print(f"Error: {report_path} not found.")
        return

    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    real_entries = [d for d in data if d["ground_truth"] == "REAL" and d.get("fake_score") is not None]
    fake_entries = [d for d in data if d["ground_truth"] == "FAKE" and d.get("fake_score") is not None]

    print(f"Loaded {len(real_entries)} REAL entries, {len(fake_entries)} FAKE entries.\n")

    # 1. Statistical distributions of Fake Score (Composite)
    real_scores = [d["fake_score"] for d in real_entries]
    fake_scores = [d["fake_score"] for d in fake_entries]

    real_spatial = [d["spatial"] for d in real_entries if d["spatial"] is not None]
    fake_spatial = [d["spatial"] for d in fake_entries if d["spatial"] is not None]

    real_temporal = [d["temporal"] for d in real_entries if d["temporal"] is not None]
    fake_temporal = [d["temporal"] for d in fake_entries if d["temporal"] is not None]

    real_freq = [d["frequency"] for d in real_entries if d["frequency"] is not None]
    fake_freq = [d["frequency"] for d in fake_entries if d["frequency"] is not None]

    print("=================================================================")
    print("SECTION 2: SCORE DISTRIBUTIONS ACROSS FORENSIC STREAMS")
    print("=================================================================")

    streams = [
        ("Composite (Fake Score)", real_scores, fake_scores),
        ("Spatial Stream", real_spatial, fake_spatial),
        ("Temporal Stream", real_temporal, fake_temporal),
        ("Frequency Stream", real_freq, fake_freq),
    ]

    for s_name, r_vals, f_vals in streams:
        r_stats = compute_stats(r_vals)
        f_stats = compute_stats(f_vals)
        overlap = not (r_stats["max"] < f_stats["min"] or f_stats["max"] < r_stats["min"])
        print(f"\n--- {s_name} ---")
        print(f"  REAL: min={r_stats['min']:.4f}, max={r_stats['max']:.4f}, mean={r_stats['mean']:.4f}, median={r_stats['median']:.4f}, std={r_stats['std']:.4f}")
        print(f"  FAKE: min={f_stats['min']:.4f}, max={f_stats['max']:.4f}, mean={f_stats['mean']:.4f}, median={f_stats['median']:.4f}, std={f_stats['std']:.4f}")
        print(f"  Overlap: {overlap} (REAL range: [{r_stats['min']}, {r_stats['max']}] vs FAKE range: [{f_stats['min']}, {f_stats['max']}])")

    # 2. Confusion breakdown with current production pipeline
    print("\n=================================================================")
    print("CURRENT PRODUCTION PREDICTIONS BREAKDOWN")
    print("=================================================================")
    real_preds = {}
    for d in real_entries:
        p = d["prediction"]
        real_preds[p] = real_preds.get(p, 0) + 1
    print(f"REAL videos ({len(real_entries)} total): {real_preds}")

    fake_preds = {}
    for d in fake_entries:
        p = d["prediction"]
        fake_preds[p] = fake_preds.get(p, 0) + 1
    print(f"FAKE videos ({len(fake_entries)} total): {fake_preds}")

    # 3. Stream Ablation Analysis
    print("\n=================================================================")
    print("SECTION 13: STREAM ABLATION & SEPARATION ANALYSIS")
    print("=================================================================")
    # For binary classification (Real=0, Fake=1)
    # We evaluate ROC-AUC or optimal accuracy for each stream independently
    from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support

    y_true = [0] * len(real_entries) + [1] * len(fake_entries)

    model_configs = {
        "Spatial Only": [d["spatial"] for d in real_entries] + [d["spatial"] for d in fake_entries],
        "Temporal Only": [d["temporal"] for d in real_entries] + [d["temporal"] for d in fake_entries],
        "Frequency Only": [d["frequency"] for d in real_entries] + [d["frequency"] for d in fake_entries],
        "Spatial + Temporal (50/50)": [0.5 * d["spatial"] + 0.5 * d["temporal"] for d in real_entries] + [0.5 * d["spatial"] + 0.5 * d["temporal"] for d in fake_entries],
        "Spatial + Frequency (60/40)": [0.6 * d["spatial"] + 0.4 * d["frequency"] for d in real_entries] + [0.6 * d["spatial"] + 0.4 * d["frequency"] for d in fake_entries],
        "Temporal + Frequency (60/40)": [0.6 * d["temporal"] + 0.4 * d["frequency"] for d in real_entries] + [0.6 * d["temporal"] + 0.4 * d["frequency"] for d in fake_entries],
        "Tri-View Linear (40/35/25)": [0.4 * d["spatial"] + 0.35 * d["temporal"] + 0.25 * d["frequency"] for d in real_entries] + [0.4 * d["spatial"] + 0.35 * d["temporal"] + 0.25 * d["frequency"] for d in fake_entries],
        "Current Production Score": [d["fake_score"] for d in real_entries] + [d["fake_score"] for d in fake_entries],
    }

    print(f"{'Stream Combination':<30} | {'ROC-AUC':<8} | {'Best Thresh':<11} | {'Acc':<6} | {'Prec':<6} | {'Rec':<6} | {'F1':<6}")
    print("-" * 85)

    for name, scores in model_configs.items():
        try:
            auc = roc_auc_score(y_true, scores)
        except Exception:
            auc = 0.0

        # Sweep thresholds to find optimal F1/Accuracy
        best_acc, best_thresh, best_p, best_r, best_f1 = 0, 0.5, 0, 0, 0
        for th in np.linspace(0.20, 0.80, 61):
            y_pred = [1 if s >= th else 0 for s in scores]
            acc = accuracy_score(y_true, y_pred)
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
            if acc > best_acc or (acc == best_acc and f1 > best_f1):
                best_acc = acc
                best_thresh = th
                best_p, best_r, best_f1 = p, r, f1

        print(f"{name:<30} | {auc:.4f}   | {best_thresh:.2f}        | {best_acc:.4f} | {best_p:.4f} | {best_r:.4f} | {best_f1:.4f}")

    # 4. Threshold Sweep on Production Score
    print("\n=================================================================")
    print("SECTION 14: THRESHOLD CALIBRATION SWEEP (Production Score)")
    print("=================================================================")
    prod_scores = model_configs["Current Production Score"]
    print(f"{'Threshold':<10} | {'Acc':<6} | {'Prec':<6} | {'Recall':<6} | {'F1':<6} | {'FPR':<6} | {'FNR':<6}")
    print("-" * 65)
    for th in [0.30, 0.35, 0.38, 0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65, 0.70]:
        y_pred = [1 if s >= th else 0 for s in prod_scores]
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        # FPR = FP / (FP + TN)
        fp = sum(1 for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 1)
        tn = sum(1 for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 0)
        fn = sum(1 for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 0)
        tp = sum(1 for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 1)
        fpr = fp / max(1, fp + tn)
        fnr = fn / max(1, fn + tp)
        print(f"{th:<10.2f} | {acc:.4f} | {p:.4f} | {r:.4f} | {f1:.4f} | {fpr:.4f} | {fnr:.4f}")


if __name__ == "__main__":
    main()
