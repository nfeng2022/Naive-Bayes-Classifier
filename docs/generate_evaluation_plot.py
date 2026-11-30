"""Generate publication-grade evaluation figure for Naive-Bayes-Classifier README."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from naive_bayes import naive_bayes


def roc_curve_points(y_true, y_prob):
    thresholds = sorted(set(y_prob), reverse=True) + [0.0]
    P = sum(y_true)
    N = len(y_true) - P
    fprs, tprs = [0.0], [0.0]
    for th in thresholds:
        tp = sum(1 for yt, yp in zip(y_true, y_prob) if yt == 1 and yp >= th)
        fp = sum(1 for yt, yp in zip(y_true, y_prob) if yt == 0 and yp >= th)
        tprs.append(tp / P)
        fprs.append(fp / N)
    return np.array(fprs), np.array(tprs)


def main() -> None:
    configs = [
        ("Gaussian PDF", "gaussian", 1000, "#1D4ED8"),
        ("Discretized (10 bins)", "discretize", 10, "#0F766E"),
        ("Discretized (500 bins)", "discretize", 500, "#D97706"),
    ]
    results = {}
    for label, mode, bins, color in configs:
        nb = naive_bayes()
        nb.continuousProcessing = mode
        nb.numBins = bins
        nb.load_dataset(
            str(REPO_ROOT / "heart_name.txt"),
            str(REPO_ROOT / "heart_training_data.txt"),
            str(REPO_ROOT / "heart_testing_data.txt"),
            delimiter=" ",
        )
        results[label] = (nb.evaluate(), color)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=220, facecolor="white")
    fig.suptitle(
        "Statlog Heart Disease Test Benchmark (N = 54) — From-Scratch Naive Bayes Classifier",
        fontsize=12.6, fontweight="bold", color="#0F172A", y=0.98,
    )

    # Panel 1: ROC Curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Random (AUC = 0.50)")
    for label, (m, col) in results.items():
        fpr, tpr = roc_curve_points(m["y_true"], m["y_prob"])
        ax.plot(fpr, tpr, lw=2.1, color=col, label=f"{label} (AUC = {m['auc']:.3f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, ls=":", alpha=0.55)
    ax.set_xlabel("False Positive Rate", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=9.8, fontweight="bold")
    ax.set_title("ROC Curves", fontsize=10.8, fontweight="bold", color="#1E3A5F", pad=8)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel 2: Confusion Matrix (Gaussian PDF — best mode)
    ax = axes[1]
    mg = results["Gaussian PDF"][0]
    cm = np.array([[mg["tn"], mg["fp"]], [mg["fn"], mg["tp"]]])
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: No Disease", "Pred: Disease"], fontsize=9.0, fontweight="bold")
    ax.set_yticklabels(["True: No Disease", "True: Disease"], fontsize=9.0, fontweight="bold")
    ax.set_title(f"Confusion Matrix (Gaussian, Acc = {100*mg['accuracy']:.1f}%)", fontsize=10.5, fontweight="bold", color="#1E3A5F", pad=8)
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            txt_col = "white" if val > 0.55 * cm.max() else "#0F172A"
            ax.text(c, r, f"{val}\n({100*val/cm.sum():.1f}%)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=txt_col)

    # Panel 3: Predicted Posterior Probability Separation (Gaussian PDF)
    ax = axes[2]
    p_neg = [p for yt, p in zip(mg["y_true"], mg["y_prob"]) if yt == 0]
    p_pos = [p for yt, p in zip(mg["y_true"], mg["y_prob"]) if yt == 1]
    bins_h = np.linspace(0.0, 1.0, 13)
    ax.hist(p_neg, bins=bins_h, alpha=0.72, color="#2563EB", edgecolor="white", label="True: No Disease")
    ax.hist(p_pos, bins=bins_h, alpha=0.72, color="#DC2626", edgecolor="white", label="True: Heart Disease")
    ax.axvline(0.5, color="#0F172A", ls="--", lw=1.4, label="Threshold = 0.5")
    ax.grid(True, ls=":", alpha=0.55)
    ax.set_xlabel(r"Predicted Posterior $P(Y = \mathrm{Disease}\mid \mathbf{x})$", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Number of Test Cases", fontsize=9.6, fontweight="bold")
    ax.set_title("Posterior Probability Separation", fontsize=10.8, fontweight="bold", color="#1E3A5F", pad=8)
    ax.legend(loc="upper center", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = REPO_ROOT / "docs" / "naive_bayes_evaluation.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
