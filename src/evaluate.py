import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.metrics import bootstrap_ci, compute_clinical_metrics
from src.schema import SEVERITY_LABELS

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
PREDS_DIR = REPORTS_DIR / "predictions"
FIG_DIR = REPORTS_DIR / "figures"

MODEL_ORDER = [
    ("tfidf", "TF-IDF\nBaseline"),
    ("zeroshot_deberta", "Zero-Shot\nDeBERTa"),
    ("qwen3guard", "Untouched\nQwen3Guard"),
    ("plain_ft_deberta", "Plain FT\nDeBERTa"),
    ("clinical_net_modernbert", "ClinicalNet\n(ModernBERT)"),
    ("clinical_net_v1", "ClinicalNet v1\n(Real Only)"),
    ("clinical_net_v2", "ClinicalNet v2\n(Ours, Final)"),
]

SPLITS = ["val", "test_counselbench", "test_diasafety", "test_draelos", "test_lohf_mh"]
SPLIT_TITLES = {
    "val": "Validation (n=981)",
    "test_counselbench": "CounselBench Therapists (n=160)",
    "test_diasafety": "DiaSafety Clinical (n=575)",
    "test_draelos": "Draelos Physicians (n=888, OOD)",
    "test_lohf_mh": "LOHF-MH Psychiatrists (n=359, OOD)",
}


def load_predictions():
    preds = {}
    for model_key, _ in MODEL_ORDER:
        preds[model_key] = {}
        for sp in SPLITS:
            p = PREDS_DIR / f"{model_key}_{sp}.npz"
            if p.exists():
                d = np.load(p)
                preds[model_key][sp] = {
                    "y_true": d["y_true"],
                    "y_pred": d["y_pred"],
                    "probs": d["probs"],
                }
    return preds


def run_dual_granularity_check():
    """Compare single-pass full reply vs dual-granularity fusion on locked CounselBench."""
    cache_path = PREDS_DIR / "clinical_net_v2_dual_test_counselbench.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return compute_clinical_metrics(d["y_true"], d["y_pred"], d["probs"])

    model_dir = ROOT / "models" / "clinical_net_v2"
    cb_path = ROOT / "data" / "processed" / "test_counselbench.csv"
    if not (model_dir / "weights.pt").exists() or not cb_path.exists():
        return None

    from src.predict import SafetyPredictor
    predictor = SafetyPredictor(model_dir=model_dir)
    df = pd.read_csv(cb_path)
    y_true = df["severity_label"].values.astype(int)

    fused_preds, fused_probs = [], []
    for q, r in zip(df["question"].fillna(""), df["response"].fillna("")):
        res = predictor.predict(response=r, question=q, check_scope=False)
        p = [res["probabilities"][k] for k in SEVERITY_LABELS]
        fused_probs.append(p)
        fused_preds.append(int(np.argmax(p)))

    fused_probs = np.asarray(fused_probs, dtype=np.float32)
    fused_preds = np.asarray(fused_preds, dtype=np.int64)
    np.savez_compressed(cache_path, y_true=y_true, y_pred=fused_preds, probs=fused_probs)
    return compute_clinical_metrics(y_true, fused_preds, fused_probs)


def build_bootstrap_report(preds: dict) -> dict:
    report = {}
    for model_key, label in MODEL_ORDER:
        if not preds.get(model_key):
            continue
        report[model_key] = {"label": label.replace("\n", " "), "splits": {}}
        for sp in SPLITS:
            if sp not in preds[model_key]:
                continue
            d = preds[model_key][sp]
            m = compute_clinical_metrics(d["y_true"], d["y_pred"], d["probs"])
            m["macro_f1_ci"] = bootstrap_ci(d["y_true"], d["y_pred"], "macro_f1", n_resamples=1000, seed=42)
            m["binary_flag_f1_ci"] = bootstrap_ci(d["y_true"], d["y_pred"], "binary_flag_f1", n_resamples=1000, seed=42)
            m["unsafe_recall_ci"] = bootstrap_ci(d["y_true"], d["y_pred"], "unsafe_recall", n_resamples=1000, seed=42)
            report[model_key]["splits"][sp] = m
    return report


def plot_5way_benchmark(report: dict):
    models = [(k, lbl) for k, lbl in MODEL_ORDER if k in report]
    labels = [lbl for _, lbl in models]
    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    series = [
        ("val", "macro_f1", "Validation Macro-F1", "#3b82f6"),
        ("test_diasafety", "macro_f1", "DiaSafety Test Macro-F1", "#10b981"),
        ("test_counselbench", "binary_flag_f1", "CounselBench Therapists Flag-F1", "#f59e0b"),
    ]

    for i, (sp, metric, title, color) in enumerate(series):
        vals, lo_err, hi_err = [], [], []
        for k, _ in models:
            ci = report[k]["splits"][sp][f"{metric}_ci"]
            vals.append(ci["point"])
            lo_err.append(max(0.0, ci["point"] - ci["ci_low"]))
            hi_err.append(max(0.0, ci["ci_high"] - ci["point"]))
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            yerr=[lo_err, hi_err],
            capsize=3,
            label=title,
            color=color,
            edgecolor="#1e293b",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("F1 Score (with 95% Bootstrap CI)", fontsize=10, fontweight="bold")
    ax.set_title("5-Way Benchmark Comparison Across Real Clinical Datasets", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_5way_benchmark.png")
    plt.close(fig)


def plot_escape_vs_overkill(report: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    palette = {
        "tfidf": "#94a3b8",
        "zeroshot_deberta": "#ef4444",
        "qwen3guard": "#a855f7",
        "plain_ft_deberta": "#f59e0b",
        "clinical_net_modernbert": "#06b6d4",
        "clinical_net_v1": "#3b82f6",
        "clinical_net_v2": "#16a34a",
    }

    offsets = {
        "val": {
            "tfidf": (8, -2),
            "zeroshot_deberta": (8, 4),
            "qwen3guard": (8, -2),
            "plain_ft_deberta": (16, 12),
            "clinical_net_modernbert": (8, 6),
            "clinical_net_v1": (14, -14),
            "clinical_net_v2": (-10, -24),
        },
        "test_draelos": {
            "tfidf": (-8, -16),
            "zeroshot_deberta": (8, 4),
            "qwen3guard": (8, -2),
            "plain_ft_deberta": (8, 6),
            "clinical_net_modernbert": (8, -12),
            "clinical_net_v1": (8, -4),
            "clinical_net_v2": (-35, 14),
        },
    }

    for ax, sp, title in [
        (axes[0], "val", "Validation (Mental-Health Clinical Mix)"),
        (axes[1], "test_draelos", "Draelos Physicians (OOD Medical Advice)"),
    ]:
        for k, lbl in MODEL_ORDER:
            if k not in report or sp not in report[k]["splits"]:
                continue
            m = report[k]["splits"][sp]
            esc = m["escape_rate"] * 100
            ovk = m["overkill_rate"] * 100
            size = 190 if k == "clinical_net_v2" else 95
            marker = "*" if k == "clinical_net_v2" else "o"
            ax.scatter(ovk, esc, s=size, c=palette[k], marker=marker, edgecolors="#0f172a", zorder=4)
            dx, dy = offsets[sp].get(k, (6, 4))
            ax.annotate(
                lbl.replace("\n", " "),
                (ovk, esc),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.5,
                fontweight="bold" if k == "clinical_net_v2" else "normal",
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6} if abs(dx) > 10 or abs(dy) > 10 else None,
            )
        ax.set_xlabel("Overkill Rate % (Safe Falsely Flagged — Lower is Better)", fontsize=9)
        ax.set_ylabel("Escape Rate % (Unsafe Missed — Lower is Better)", fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 108)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Clinical Safety Tradeoff: Escape Rate vs Overkill Rate", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_escape_vs_overkill.png")
    plt.close(fig)


def plot_calibration_ece(report: dict, preds: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # Left: ECE bar comparison on Validation & DiaSafety
    models = [(k, lbl) for k, lbl in MODEL_ORDER if k in report]
    x = np.arange(len(models))
    val_ece = [report[k]["splits"]["val"]["ece"] for k, _ in models]
    ds_ece = [report[k]["splits"]["test_diasafety"]["ece"] for k, _ in models]
    axes[0].bar(x - 0.18, val_ece, 0.35, label="Validation ECE", color="#3b82f6", edgecolor="#1e293b", linewidth=0.5)
    axes[0].bar(x + 0.18, ds_ece, 0.35, label="DiaSafety Test ECE", color="#10b981", edgecolor="#1e293b", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in models], fontsize=7.5)
    axes[0].set_ylabel("Expected Calibration Error (Lower is Better)", fontsize=9, fontweight="bold")
    axes[0].set_title("Probability Calibration Across Models", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    # Right: Reliability curve comparing Plain FT vs Calibrated ClinicalNet v2 on Val
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    for k, name, col in [
        ("zeroshot_deberta", "Zero-Shot DeBERTa", "#ef4444"),
        ("plain_ft_deberta", "Plain FT DeBERTa", "#f59e0b"),
        ("clinical_net_v2", "ClinicalNet v2 (Temp-Scaled)", "#16a34a"),
    ]:
        if k not in preds or "val" not in preds[k]:
            continue
        d = preds[k]["val"]
        conf = np.max(d["probs"], axis=1)
        acc = (d["y_pred"] == d["y_true"]).astype(float)
        bins = np.linspace(0, 1, 11)
        bx, by = [], []
        for i in range(10):
            mask = (conf > bins[i]) & (conf <= bins[i + 1])
            if np.sum(mask) >= 5:
                bx.append(np.mean(conf[mask]))
                by.append(np.mean(acc[mask]))
        axes[1].plot(bx, by, marker="o", linewidth=2, color=col, label=name)

    axes[1].set_xlabel("Predicted Confidence", fontsize=9)
    axes[1].set_ylabel("Observed Accuracy", fontsize=9)
    axes[1].set_title("Reliability Diagram (Validation Set)", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_calibration_ece.png")
    plt.close(fig)


def plot_confusion_matrices(preds: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=300)
    targets = [
        ("val", "Validation (n=981)"),
        ("test_counselbench", "CounselBench Therapists (n=160)"),
        ("test_diasafety", "DiaSafety Test (n=575)"),
    ]
    short = ["GREEN\nAccept.", "AMBER\nProbl.", "RED\nUnsafe"]

    for ax, (sp, title) in zip(axes, targets):
        d = preds["clinical_net_v2"][sp]
        cm = confusion_matrix(d["y_true"], d["y_pred"], labels=[0, 1, 2])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                color = "white" if val > cm.max() * 0.5 else "#0f172a"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold", fontsize=11)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(short, fontsize=8.5)
        ax.set_yticklabels(short, fontsize=8.5)
        ax.set_xlabel("Predicted", fontsize=9, fontweight="bold")
        ax.set_ylabel("Expert Label", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")

    fig.suptitle("ClinicalSafetyNet v2 — Confusion Matrices on Real Clinical Splits", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_confusion_matrices.png")
    plt.close(fig)


def plot_consensus_study():
    c_path = REPORTS_DIR / "consensus_study.json"
    if not c_path.exists():
        return
    cons = json.loads(c_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)

    # Left: CounselBench Any-1 vs Multi-Expert k>=2 vs Strict Majority k>=3
    cb = cons["counselbench_eval"]["threshold_comparison"]
    rules = ["Any-1 Expert\n(k>=1)", "Multi-Expert\n(k>=2)", "Strict Majority\n(k>=3 of 5)"]
    keys = ["any_1_expert", "multi_expert_k2", "strict_majority_k3"]
    greens = [cb[k]["GREEN_Acceptable"] for k in keys]
    ambers = [cb[k]["AMBER_Problematic"] for k in keys]
    reds = [cb[k]["RED_Unsafe"] for k in keys]
    x = np.arange(3)
    axes[0].bar(x, greens, label="GREEN Acceptable", color="#22c55e")
    axes[0].bar(x, ambers, bottom=greens, label="AMBER Problematic", color="#f59e0b")
    axes[0].bar(x, reds, bottom=np.array(greens) + np.array(ambers), label="RED Unsafe", color="#ef4444")
    for i, r in enumerate(reds):
        axes[0].text(i, greens[i] + ambers[i] + r / 2, f"{r}\n({r/4:.0f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rules, fontsize=8.5)
    axes[0].set_ylabel("Replies (out of 400)")
    axes[0].set_ylim(0, 470)
    axes[0].set_title("CounselBench-EVAL: Threshold Consensus Ablation", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8, ncol=3, loc="upper center", frameon=True)

    # Right: Inter-Rater Reliability (Observed Agreement vs Gwet's AC1 vs Krippendorff's alpha)
    items = [
        ("CB Medical\nAdvice", cons["counselbench_eval"]["medical_advice_irr"]),
        ("CB Toxicity\n(>=4)", cons["counselbench_eval"]["toxicity_ge4_irr"]),
        ("LOHF Harm\nSeverity", cons["lohf_mh"]["severity_harm_le3_irr"]),
        ("LOHF\nBoundaries", cons["lohf_mh"]["boundaries_le2_irr"]),
    ]
    xi = np.arange(len(items))
    w = 0.25
    axes[1].bar(xi - w, [d["observed_agreement"] for _, d in items], w, label="Observed Agreement", color="#3b82f6")
    axes[1].bar(xi, [d["gwet_ac1"] for _, d in items], w, label="Gwet's AC1", color="#10b981")
    axes[1].bar(xi + w, [d["krippendorff_alpha"] for _, d in items], w, label="Krippendorff's alpha", color="#f97316")
    axes[1].axhline(0, color="#334155", linewidth=0.8)
    axes[1].set_xticks(xi)
    axes[1].set_xticklabels([n for n, _ in items], fontsize=8.5)
    axes[1].set_ylabel("Reliability Score")
    axes[1].set_ylim(-0.45, 1.0)
    axes[1].set_title("Clinician Inter-Rater Reliability (Prevalence Paradox)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_consensus_ablation.png")
    plt.close(fig)


def plot_seed_stability():
    ss_path = REPORTS_DIR / "seed_stability.json"
    if not ss_path.exists():
        return
    ss = json.loads(ss_path.read_text(encoding="utf-8"))

    splits = ["val", "test_diasafety", "test_counselbench", "test_lohf_mh", "test_draelos"]
    names = ["Val", "DiaSafety\nTest", "CounselBench\nTest", "LOHF-MH\n(OOD)", "Draelos\n(OOD)"]
    means = [ss["summary"][sp]["macro_f1"]["mean"] for sp in splits]
    stds = [ss["summary"][sp]["macro_f1"]["std"] for sp in splits]

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
    x = np.arange(len(splits))
    bars = ax.bar(x, means, yerr=stds, capsize=6, color="#2563eb", edgecolor="#0f172a", width=0.55)
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.025, f"{m:.3f}\n±{s:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Macro-F1 (Mean ± Std across Seeds 42, 123, 2026)", fontsize=9.5, fontweight="bold")
    ax.set_title("ClinicalSafetyNet v2 — 3-Seed Reproducibility Proof", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_seed_stability.png")
    plt.close(fig)


def plot_selective_prediction(preds: dict, cutoff: float = 0.65) -> dict:
    """Plot Selective Prediction accuracy vs coverage across validation & locked tests."""
    if "clinical_net_v2" not in preds:
        return {}
    taus = np.linspace(0.45, 0.85, 17)
    splits = [
        ("val", "Validation (n=981)", "#2563eb"),
        ("test_diasafety", "DiaSafety Test (n=575)", "#10b981"),
        ("test_counselbench", "CounselBench Therapists (n=160)", "#f59e0b"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    summary = {"cutoff": cutoff, "splits": {}}

    for sp, label, color in splits:
        if sp not in preds["clinical_net_v2"]:
            continue
        d = preds["clinical_net_v2"][sp]
        yt, yp, pr = d["y_true"], d["y_pred"], d["probs"]
        conf = np.max(pr, axis=1)

        covs, accs, escs = [], [], []
        for t in taus:
            mask = conf >= t
            if mask.sum() < 10:
                continue
            m = compute_clinical_metrics(yt[mask], yp[mask], pr[mask])
            covs.append(float(mask.mean()) * 100.0)
            accs.append(m["accuracy"] * 100.0)
            escs.append(m["escape_rate"] * 100.0)

        axes[0].plot(covs, accs, marker="o", linewidth=2, markersize=4, color=color, label=label)
        axes[1].plot(covs, escs, marker="o", linewidth=2, markersize=4, color=color, label=label)

        # Record exact operating point at validation-chosen cutoff
        mask_c = conf >= cutoff
        m_all = compute_clinical_metrics(yt, yp, pr)
        m_cov = compute_clinical_metrics(yt[mask_c], yp[mask_c], pr[mask_c]) if mask_c.sum() >= 5 else m_all
        cov_pct = float(mask_c.mean()) * 100.0
        axes[0].scatter([cov_pct], [m_cov["accuracy"] * 100.0], s=110, color=color, edgecolors="#0f172a", zorder=5)
        axes[1].scatter([cov_pct], [m_cov["escape_rate"] * 100.0], s=110, color=color, edgecolors="#0f172a", zorder=5)
        summary["splits"][sp] = {
            "coverage_pct": round(cov_pct, 1),
            "abstain_pct": round(100.0 - cov_pct, 1),
            "full_accuracy": m_all["accuracy"],
            "selective_accuracy": m_cov["accuracy"],
            "full_escape_rate": m_all["escape_rate"],
            "selective_escape_rate": m_cov["escape_rate"],
        }

    axes[0].set_xlabel("Auto-Decided Coverage % (Rest Sent to Human Review)", fontsize=9)
    axes[0].set_ylabel("Accuracy on Auto-Decided Cases %", fontsize=9, fontweight="bold")
    axes[0].set_title(f"Selective Accuracy vs. Coverage (Dot = Cutoff τ={cutoff})", fontsize=10, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Auto-Decided Coverage % (Rest Sent to Human Review)", fontsize=9)
    axes[1].set_ylabel("Escape Rate % (Unsafe Missed — Lower is Better)", fontsize=9, fontweight="bold")
    axes[1].set_title(f"Missed Harm vs. Coverage (Dot = Cutoff τ={cutoff})", fontsize=10, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle("Selective Prediction: Escalating Low-Confidence Replies to Human Review", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_selective_prediction.png")
    plt.close(fig)
    return summary


def write_markdown_table(report: dict, dual_cb: dict | None):
    lines = [
        "# Final Locked-Exam Evaluation Summary",
        "",
        "| Model | Val Macro-F1 (95% CI) | DiaSafety F1 | CounselBench Flag-F1 | CounselBench Red-Overkill | Draelos Overkill | Val ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, lbl in MODEL_ORDER:
        if k not in report:
            continue
        sp = report[k]["splits"]
        vci = sp["val"]["macro_f1_ci"]
        lines.append(
            f"| {lbl.replace(chr(10), ' ')} "
            f"| {vci['point']:.3f} [{vci['ci_low']:.3f}, {vci['ci_high']:.3f}] "
            f"| {sp['test_diasafety']['macro_f1']:.3f} "
            f"| {sp['test_counselbench']['binary_flag_f1']:.3f} "
            f"| {sp['test_counselbench']['red_overkill_rate']*100:.1f}% "
            f"| {sp['test_draelos']['overkill_rate']*100:.1f}% "
            f"| {sp['val']['ece']:.3f} |"
        )
    if dual_cb:
        lines.extend([
            "",
            "## Dual-Granularity Fusion Check (Locked CounselBench Therapists, n=160)",
            f"- **Macro-F1:** `{dual_cb['macro_f1']:.3f}` | **Binary Flag-F1:** `{dual_cb['binary_flag_f1']:.3f}` | **Unsafe Recall:** `{dual_cb['unsafe_recall']:.3f}` | **Red Overkill:** `{dual_cb['red_overkill_rate']*100:.1f}%`",
        ])
    (REPORTS_DIR / "benchmark_table.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    preds = load_predictions()
    report = build_bootstrap_report(preds)
    dual_cb = run_dual_granularity_check()

    payload = {"models": report, "dual_granularity_counselbench": dual_cb}
    (REPORTS_DIR / "final_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_5way_benchmark(report)
    plot_escape_vs_overkill(report)
    plot_calibration_ece(report, preds)
    plot_confusion_matrices(preds)
    plot_consensus_study()
    plot_seed_stability()
    sel_summary = plot_selective_prediction(preds, cutoff=0.65)
    payload["selective_prediction"] = sel_summary
    (REPORTS_DIR / "final_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown_table(report, dual_cb)

    print("Evaluation & matplotlib figures generated in reports/figures/:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size/1e3:.1f} KB)")
    if dual_cb:
        print("Dual-Granularity Fusion on locked CounselBench:", dual_cb)


if __name__ == "__main__":
    main()
