import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS_DIR = Path("/content/drive/MyDrive/metopen_projek/artifacts")
FILES = ["tfidf_lr.json", "tfidf_svm.json", "transformer.json"]

MODEL_META = {
    "TF-IDF + LogisticRegression": {
        "short": "TF-IDF + LogReg\n(Char n-gram 3-5)",
        "color": "#4C78A8",
    },
    "TF-IDF + LinearSVC": {
        "short": "TF-IDF + LinearSVC\n(Calibrated)",
        "color": "#72B7B2",
    },
    "Transformer (distilbert-base-uncased)": {
        "short": "DistilBERT\n(fp16, bs=64, len=96)",
        "color": "#E45756",
    },
}


def main() -> None:
    results = []
    for fname in FILES:
        path = ARTIFACTS_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {path}")
        results.append(json.loads(path.read_text(encoding="utf-8")))

    labels = [
        MODEL_META.get(r["model"], {}).get("short", r["model"])
        for r in results
    ]
    colors = [
        MODEL_META.get(r["model"], {}).get("color", "#54A24B")
        for r in results
    ]

    metrics = ["precision", "recall", "f1", "pr_auc"]
    metric_titles = ["Precision", "Recall", "F1-Score", "PR-AUC"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle(
        "Perbandingan Hasil & Trade-Off Model Deteksi URL Phishing",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Kiri atas: Perbandingan Skor Metrik Utama
    ax = axes[0, 0]
    x = np.arange(len(metrics))
    width = 0.25
    for idx, r in enumerate(results):
        vals = [r[m] for m in metrics]
        bars = ax.bar(
            x + (idx - 1) * width,
            vals,
            width,
            label=labels[idx].replace("\n", " "),
            color=colors[idx],
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0012,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )
    ax.set_title("Perbandingan Metrik Evaluasi", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_titles)
    ax.set_ylim(0.94, 1.015)
    ax.set_ylabel("Skor")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # 2. Kanan atas: Fokus F1-Score & PR-AUC
    ax = axes[0, 1]
    x2 = np.arange(len(results))
    f1_vals = [r["f1"] for r in results]
    auc_vals = [r["pr_auc"] for r in results]
    w2 = 0.35
    b1 = ax.bar(x2 - w2 / 2, f1_vals, w2, label="F1-Score", color="#54A24B")
    b2 = ax.bar(x2 + w2 / 2, auc_vals, w2, label="PR-AUC", color="#F58518")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.0008,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title("Fokus F1-Score vs PR-AUC", fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.95, 1.005)
    ax.set_ylabel("Skor")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # 3. Kiri bawah: Latency per Item (ms) - Kecepatan Inferensi
    ax = axes[1, 0]
    lat_item = [r["latency_ms_item"] for r in results]
    bars_lat = ax.bar(x2, lat_item, width=0.5, color=colors)
    for b in bars_lat:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.02,
            f"{h:.4f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Kecepatan Inferensi per URL (Lebih Kecil = Lebih Cepat)", fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Latency (ms / item)")
    ax.set_ylim(0, max(lat_item) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 4. Kanan bawah: Perbandingan F1 vs Latency (Trade-off Akurasi vs Waktu)
    ax = axes[1, 1]
    for idx, r in enumerate(results):
        ax.scatter(
            r["latency_ms_item"],
            r["f1"],
            s=180,
            color=colors[idx],
            edgecolors="black",
            zorder=3,
            label=labels[idx].replace("\n", " "),
        )
        ax.annotate(
            f"F1={r['f1']:.4f}\n({r['latency_ms_item']:.4f} ms)",
            (r["latency_ms_item"], r["f1"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Trade-Off: F1-Score vs Latency per Item", fontweight="bold")
    ax.set_xlabel("Latency per Item (ms)")
    ax.set_ylabel("F1-Score")
    ax.set_xlim(-0.05, max(lat_item) * 1.25)
    ax.set_ylim(0.955, 0.992)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = ARTIFACTS_DIR / "comparison_dashboard.png"
    plt.savefig(out_img, bbox_inches="tight")
    plt.show()
    print(f"Dashboard grafik tersimpan di: {out_img}")


if __name__ == "__main__":
    main()
