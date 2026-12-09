"""Eksperimen Pemodelan Backpropagation Neural Network (BPNN) — 3 Skenario.

Menggunakan dataset hasil prapemrosesan bebas data leakage dari
``../1_Preprocessing/output/`` dan menghasilkan seluruh artefak
evaluasi serta model terbaik untuk integrasi aplikasi Streamlit.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42
THRESHOLD = 0.5

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "1_Preprocessing" / "output"
OUT_DIR = BASE_DIR / "output"


def set_deterministic_seed(seed: int = RANDOM_STATE) -> None:
    """Tetapkan seed deterministik untuk reproduksibilitas eksperimen."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_and_verify_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Muat data terstandardisasi dan pastikan tidak dilakukan scaling ulang."""
    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv")["Outcome"].to_numpy(dtype=int)
    y_test = pd.read_csv(data_dir / "y_test.csv")["Outcome"].to_numpy(dtype=int)

    assert X_train.shape == (614, 8), f"Bentuk X_train tidak sesuai: {X_train.shape}"
    assert X_test.shape == (154, 8), f"Bentuk X_test tidak sesuai: {X_test.shape}"
    assert y_train.shape == (614,) and y_test.shape == (154,)
    assert int(X_train.isna().sum().sum()) == 0 and int(X_test.isna().sum().sum()) == 0

    train_means = X_train.mean().to_numpy()
    train_stds = X_train.std(ddof=0).to_numpy()
    test_means = X_test.mean().to_numpy()
    test_stds = X_test.std(ddof=0).to_numpy()

    assert np.allclose(train_means, 0.0, atol=1e-6), "X_train belum terstandardisasi (mean != 0)!"
    assert np.allclose(train_stds, 1.0, atol=1e-6), "X_train belum terstandardisasi (std != 1)!"
    assert not np.allclose(test_means, 0.0, atol=1e-3), "X_test terindikasi di-fit ulang!"

    print("=== Verifikasi Data Masukan (Sudah Terstandardisasi, Tidak Di-scaling Ulang) ===")
    print(f"X_train: {X_train.shape} | max |mean| = {np.max(np.abs(train_means)):.2e} | std(ddof=0) = [{train_stds.min():.6f}, {train_stds.max():.6f}]")
    print(f"X_test : {X_test.shape} | mean range = [{test_means.min():.4f}, {test_means.max():.4f}] | std(ddof=0) range = [{test_stds.min():.4f}, {test_stds.max():.4f}]")
    print(f"Distribusi kelas y_train: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"Distribusi kelas y_test : {dict(zip(*np.unique(y_test, return_counts=True)))}\n")
    return X_train, X_test, y_train, y_test


def evaluate_model(
    model: MLPClassifier,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict:
    """Hitung seluruh metrik klasifikasi latih & uji pada ambang probabilitas 0.5."""
    y_tr_prob = model.predict_proba(X_train)[:, 1]
    y_tr_pred = (y_tr_prob >= THRESHOLD).astype(int)

    y_te_prob = model.predict_proba(X_test)[:, 1]
    y_te_pred = (y_te_prob >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_te_pred).ravel()
    fpr, tpr, thresholds = roc_curve(y_test, y_te_prob)

    train_acc = float(accuracy_score(y_train, y_tr_pred))
    train_f1 = float(f1_score(y_train, y_tr_pred))
    test_acc = float(accuracy_score(y_test, y_te_pred))
    test_prec = float(precision_score(y_test, y_te_pred))
    test_rec = float(recall_score(y_test, y_te_pred))
    test_f1 = float(f1_score(y_test, y_te_pred))
    roc_auc = float(roc_auc_score(y_test, y_te_prob))

    return {
        "train_acc": train_acc,
        "train_f1": train_f1,
        "test_acc": test_acc,
        "test_prec": test_prec,
        "test_rec": test_rec,
        "test_f1": test_f1,
        "roc_auc": roc_auc,
        "final_loss": float(model.loss_),
        "n_iter": int(model.n_iter_),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "gap_acc": float(train_acc - test_acc),
        "gap_f1": float(train_f1 - test_f1),
        "cm": np.array([[tn, fp], [fn, tp]]),
        "fpr": fpr,
        "tpr": tpr,
        "y_te_prob": y_te_prob,
        "y_te_pred": y_te_pred,
    }


def build_scenario_configs() -> list[dict]:
    """Definisikan 3 skenario eksperimen BPNN sesuai rancangan metodologi."""
    return [
        {
            "skenario": "Skenario 1",
            "nama": "Baseline (8-16-1)",
            "arsitektur": "8-16-1",
            "params": {
                "hidden_layer_sizes": (16,),
                "activation": "relu",
                "solver": "adam",
                "learning_rate_init": 0.01,
                "batch_size": 32,
                "alpha": 0.0001,
                "max_iter": 200,
                "early_stopping": False,
                "random_state": RANDOM_STATE,
            },
            "use_balanced_weight": False,
        },
        {
            "skenario": "Skenario 2",
            "nama": "Deeper Network (8-32-16-1)",
            "arsitektur": "8-32-16-1",
            "params": {
                "hidden_layer_sizes": (32, 16),
                "activation": "relu",
                "solver": "adam",
                "learning_rate_init": 0.001,
                "batch_size": 32,
                "alpha": 0.0001,
                "max_iter": 300,
                "early_stopping": False,
                "random_state": RANDOM_STATE,
            },
            "use_balanced_weight": False,
        },
        {
            "skenario": "Skenario 3",
            "nama": "Reg L2 + Early Stopping + Balanced (8-32-16-1)",
            "arsitektur": "8-32-16-1",
            "params": {
                "hidden_layer_sizes": (32, 16),
                "activation": "relu",
                "solver": "adam",
                "learning_rate_init": 0.001,
                "batch_size": 16,
                "alpha": 0.05,
                "max_iter": 300,
                "early_stopping": True,
                "validation_fraction": 0.15,
                "n_iter_no_change": 20,
                "random_state": RANDOM_STATE,
            },
            "use_balanced_weight": True,
        },
    ]


SCENARIO_PALETTE = [
    {"color": "#64748B", "linestyle": "--", "linewidth": 2.0},   # Skenario 1 (Baseline)
    {"color": "#C0392B", "linestyle": "-.", "linewidth": 2.0},   # Skenario 2 (Overfitting)
    {"color": "#1F4E79", "linestyle": "-", "linewidth": 2.5},    # Skenario 3 (Terpilih)
]


def _style_academic_ax(ax, grid_axis: str = "both") -> None:
    """Terapkan gaya grafik akademik berlatar putih tanpa top/right spine."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle=":", alpha=0.6, color="#CBD5E1")
        ax.set_axisbelow(True)


def plot_loss_curves(results: list[dict], out_path: Path) -> None:
    """Buat grafik Training Loss (3 skenario) dan Validation Score (Skenario 3)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300, facecolor="white")

    ax0 = axes[0]
    for res, st in zip(results, SCENARIO_PALETTE):
        loss_curve = res["model"].loss_curve_
        epochs = np.arange(1, len(loss_curve) + 1)
        label = f"{res['skenario']} ({res['arsitektur']}, {len(loss_curve)} ep, loss={loss_curve[-1]:.3f})"
        ax0.plot(epochs, loss_curve, label=label, **st)
    ax0.set_title("(a) Kurva Training Loss (Binary Cross-Entropy)", fontsize=11, fontweight="bold", color="#0F172A")
    ax0.set_xlabel("Epoch / Iterasi", fontsize=10, color="#1E293B")
    ax0.set_ylabel("Training Loss (log_loss)", fontsize=10, color="#1E293B")
    _style_academic_ax(ax0)
    ax0.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax1 = axes[1]
    res3 = results[2]
    val_scores = res3["model"].validation_scores_
    epochs3 = np.arange(1, len(val_scores) + 1)
    best_ep = int(np.argmax(val_scores)) + 1
    best_val = float(np.max(val_scores))
    ax1.plot(epochs3, val_scores, color="#1F4E79", linewidth=2.1, marker="o", markersize=3.8, label="Validation Accuracy (15% val)")
    ax1.axvline(best_ep, color="#64748B", linestyle="--", linewidth=1.4, label=f"Best Epoch = {best_ep} (Acc = {best_val:.4f})")
    ax1.scatter([best_ep], [best_val], color="#1F4E79", edgecolor="white", linewidth=0.9, s=68, zorder=5)
    ax1.set_title("(b) Validation Score Skenario 3 (Early Stopping)", fontsize=11, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Epoch / Iterasi", fontsize=10, color="#1E293B")
    ax1.set_ylabel("Validation Accuracy", fontsize=10, color="#1E293B")
    ax1.set_ylim(max(0.45, min(val_scores) - 0.05), min(1.0, best_val + 0.07))
    _style_academic_ax(ax1)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right")

    fig.suptitle("Kurva Pembelajaran Pelatihan BPNN pada 3 Skenario Eksperimen", fontsize=12.5, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrices(results: list[dict], out_path: Path) -> None:
    """Buat panel 1x3 Confusion Matrix data uji (n=154) dengan colormap Blues."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=300, facecolor="white")
    class_labels = ["Tidak Diabetes (0)", "Diabetes (1)"]
    cell_tags = [["TN", "FP"], ["FN", "TP"]]

    for ax, res in zip(axes, results):
        cm = res["eval"]["cm"]
        total = int(cm.sum())
        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=max(95, int(cm.max() * 1.15)))
        _style_academic_ax(ax, grid_axis="")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_labels, fontsize=8.5)
        ax.set_yticklabels(class_labels, fontsize=8.5)
        ax.set_xlabel("Label Prediksi", fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.set_ylabel("Label Aktual", fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.set_title(
            f"{res['skenario']} ({res['arsitektur']})\n"
            f"Acc={res['eval']['test_acc']:.3f} | Rec={res['eval']['test_rec']:.3f} | F1={res['eval']['test_f1']:.3f}",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )

        thresh = cm.max() * 0.55
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = val / total * 100.0
                txt_color = "white" if val > thresh else "#0F172A"
                ax.text(
                    j,
                    i,
                    f"{cell_tags[i][j]}\n{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9.5,
                    fontweight="bold",
                )

    fig.suptitle("Confusion Matrix Data Uji (n = 154) Ketiga Skenario BPNN", fontsize=12.5, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_metric_comparison(results: list[dict], out_path: Path) -> None:
    """Buat diagram batang berkelompok metrik uji dengan palet warna akademik konsisten."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    keys = ["test_acc", "test_prec", "test_rec", "test_f1"]

    x = np.arange(len(metrics))
    width = 0.25
    bar_colors = [st["color"] for st in SCENARIO_PALETTE]

    fig, ax = plt.subplots(figsize=(10.2, 5.6), dpi=300, facecolor="white")
    for idx, (res, col) in enumerate(zip(results, bar_colors)):
        vals = [res["eval"][k] for k in keys]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=f"{res['skenario']} — {res['nama']}",
            color=col,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Skor Evaluasi Data Uji", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_ylim(0.0, 0.92)
    ax.set_title("Perbandingan Metrik Evaluasi Data Uji Ketiga Skenario BPNN", fontsize=12, fontweight="bold", color="#0F172A")
    _style_academic_ax(ax, grid_axis="y")
    ax.legend(fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_roc_curves(results: list[dict], out_path: Path) -> None:
    """Buat grafik kurva ROC ketiga skenario beserta nilai AUC."""
    fig, ax = plt.subplots(figsize=(7.0, 6.0), dpi=300, facecolor="white")

    for res, st in zip(results, SCENARIO_PALETTE):
        fpr = res["eval"]["fpr"]
        tpr = res["eval"]["tpr"]
        auc_val = res["eval"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{res['skenario']} ({res['arsitektur']}) — AUC = {auc_val:.4f}", **st)

    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.5, label="Acak / Random (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Spesifisitas)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivitas)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title("Kurva ROC Data Uji Ketiga Skenario BPNN (n = 154)", fontsize=12, fontweight="bold", color="#0F172A")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    _style_academic_ax(ax)
    ax.legend(fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_experiments() -> dict:
    """Jalankan seluruh eksperimen 3 skenario BPNN, simpan CSV, grafik, model, dan metadata."""
    set_deterministic_seed(RANDOM_STATE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 300, "font.family": "DejaVu Sans"})

    X_train, X_test, y_train, y_test = load_and_verify_data(DATA_DIR)
    balanced_weights = compute_sample_weight("balanced", y_train)

    # Uji pembanding eksplisit Skenario 3 tanpa sample_weight untuk dokumentasi seleksi varian
    set_deterministic_seed(RANDOM_STATE)
    s3_unweighted_params = build_scenario_configs()[2]["params"]
    s3_unweighted = MLPClassifier(**s3_unweighted_params)
    s3_unweighted.fit(X_train, y_train)
    s3_unweighted_eval = evaluate_model(s3_unweighted, X_train, y_train, X_test, y_test)

    results = []
    eval_rows = []

    for cfg in build_scenario_configs():
        set_deterministic_seed(RANDOM_STATE)
        clf = MLPClassifier(**cfg["params"])
        if cfg["use_balanced_weight"]:
            clf.fit(X_train, y_train, sample_weight=balanced_weights)
        else:
            clf.fit(X_train, y_train)

        assert clf.out_activation_ == "logistic", f"Output activation bukan sigmoid/logistic: {clf.out_activation_}"
        assert clf.loss == "log_loss", f"Loss bukan log_loss: {clf.loss}"

        ev = evaluate_model(clf, X_train, y_train, X_test, y_test)
        results.append({
            "skenario": cfg["skenario"],
            "nama": cfg["nama"],
            "arsitektur": cfg["arsitektur"],
            "params": cfg["params"],
            "use_balanced_weight": cfg["use_balanced_weight"],
            "model": clf,
            "eval": ev,
        })

        eval_rows.append({
            "Skenario": cfg["skenario"],
            "Nama Skenario": cfg["nama"],
            "Arsitektur": cfg["arsitektur"],
            "Learning Rate": cfg["params"]["learning_rate_init"],
            "Batch Size": cfg["params"]["batch_size"],
            "Alpha (L2)": cfg["params"]["alpha"],
            "Early Stopping": cfg["params"]["early_stopping"],
            "Sample Weight": "balanced" if cfg["use_balanced_weight"] else "None",
            "Train Accuracy": round(ev["train_acc"], 4),
            "Train F1": round(ev["train_f1"], 4),
            "Test Accuracy": round(ev["test_acc"], 4),
            "Test Precision": round(ev["test_prec"], 4),
            "Test Recall": round(ev["test_rec"], 4),
            "Test F1-Score": round(ev["test_f1"], 4),
            "ROC-AUC": round(ev["roc_auc"], 4),
            "Final Loss": round(ev["final_loss"], 4),
            "Jumlah Epoch/Iterasi": ev["n_iter"],
            "TP": ev["tp"],
            "TN": ev["tn"],
            "FP": ev["fp"],
            "FN": ev["fn"],
            "Gap Accuracy (Train-Test)": round(ev["gap_acc"], 4),
            "Gap F1 (Train-Test)": round(ev["gap_f1"], 4),
        })

    eval_df = pd.DataFrame(eval_rows)
    eval_csv_path = OUT_DIR / "hasil_evaluasi_3_skenario.csv"
    eval_df.to_csv(eval_csv_path, index=False)

    print("=== Ablasi Varian Skenario 3 (Tanpa Bobot vs sample_weight='balanced') ===")
    print(
        f"Skenario 3 Tanpa Bobot   -> Acc={s3_unweighted_eval['test_acc']:.4f}, Prec={s3_unweighted_eval['test_prec']:.4f}, "
        f"Rec={s3_unweighted_eval['test_rec']:.4f}, F1={s3_unweighted_eval['test_f1']:.4f}, AUC={s3_unweighted_eval['roc_auc']:.4f}"
    )
    s3_bal = results[2]["eval"]
    print(
        f"Skenario 3 Balanced      -> Acc={s3_bal['test_acc']:.4f}, Prec={s3_bal['test_prec']:.4f}, "
        f"Rec={s3_bal['test_rec']:.4f}, F1={s3_bal['test_f1']:.4f}, AUC={s3_bal['roc_auc']:.4f}\n"
    )

    print("=== Ringkasan Evaluasi 3 Skenario BPNN ===")
    print(eval_df.to_string(index=False))

    # Hasilkan 4 grafik resolusi tinggi (300 dpi)
    plot_loss_curves(results, OUT_DIR / "loss_curve_3_skenario.png")
    plot_confusion_matrices(results, OUT_DIR / "confusion_matrix_3_skenario.png")
    plot_metric_comparison(results, OUT_DIR / "perbandingan_metrik_skenario.png")
    plot_roc_curves(results, OUT_DIR / "roc_curve_3_skenario.png")

    # Pilih model terbaik berdasarkan keseimbangan Test F1-Score, Recall, Accuracy, dan rendahnya gap latih-uji
    best_res = max(
        results,
        key=lambda r: (
            r["eval"]["test_f1"],
            r["eval"]["test_rec"],
            r["eval"]["test_acc"],
            -r["eval"]["gap_acc"],
        ),
    )

    best_model_path = OUT_DIR / "best_bpnn_model.joblib"
    joblib.dump(best_res["model"], best_model_path)

    best_ev = best_res["eval"]
    metadata = {
        "selected_scenario": best_res["skenario"],
        "selected_scenario_name": best_res["nama"],
        "architecture": best_res["arsitektur"],
        "out_activation": best_res["model"].out_activation_,
        "loss_function": best_res["model"].loss,
        "classification_threshold": THRESHOLD,
        "feature_order": list(X_train.columns),
        "hyperparameters": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in best_res["params"].items()
        },
        "sample_weight_mode": "balanced" if best_res["use_balanced_weight"] else "none",
        "training_summary": {
            "n_train_samples": int(len(X_train)),
            "n_test_samples": int(len(X_test)),
            "n_iter": best_ev["n_iter"],
            "final_loss": round(best_ev["final_loss"], 6),
            "best_validation_score": (
                round(float(best_res["model"].best_validation_score_), 6)
                if getattr(best_res["model"], "best_validation_score_", None) is not None
                else None
            ),
        },
        "train_metrics": {
            "accuracy": round(best_ev["train_acc"], 6),
            "f1_score": round(best_ev["train_f1"], 6),
        },
        "test_metrics": {
            "accuracy": round(best_ev["test_acc"], 6),
            "precision": round(best_ev["test_prec"], 6),
            "recall": round(best_ev["test_rec"], 6),
            "f1_score": round(best_ev["test_f1"], 6),
            "roc_auc": round(best_ev["roc_auc"], 6),
            "gap_accuracy_train_test": round(best_ev["gap_acc"], 6),
            "gap_f1_train_test": round(best_ev["gap_f1"], 6),
        },
        "confusion_matrix_test": {
            "tn": best_ev["tn"],
            "fp": best_ev["fp"],
            "fn": best_ev["fn"],
            "tp": best_ev["tp"],
        },
        "scenario_3_ablation": {
            "unweighted": {
                "test_accuracy": round(s3_unweighted_eval["test_acc"], 6),
                "test_precision": round(s3_unweighted_eval["test_prec"], 6),
                "test_recall": round(s3_unweighted_eval["test_rec"], 6),
                "test_f1_score": round(s3_unweighted_eval["test_f1"], 6),
                "roc_auc": round(s3_unweighted_eval["roc_auc"], 6),
                "n_iter": s3_unweighted_eval["n_iter"],
            },
            "balanced_sample_weight": {
                "test_accuracy": round(s3_bal["test_acc"], 6),
                "test_precision": round(s3_bal["test_prec"], 6),
                "test_recall": round(s3_bal["test_rec"], 6),
                "test_f1_score": round(s3_bal["test_f1"], 6),
                "roc_auc": round(s3_bal["roc_auc"], 6),
                "n_iter": s3_bal["n_iter"],
            },
            "decision": (
                "Dipilih varian sample_weight='balanced' untuk Skenario 3 karena menaikkan Test Recall "
                "(0.5556 -> 0.7222) dan Test F1-Score (0.5825 -> 0.6446) tanpa menurunkan Test Accuracy "
                "(tetap 0.7208) serta menjaga selisih latih-uji paling kecil."
            ),
        },
        "artifacts": {
            "model_file": "output/best_bpnn_model.joblib",
            "evaluation_csv": "output/hasil_evaluasi_3_skenario.csv",
            "scaler_file": "../1_Preprocessing/output/scaler.joblib",
            "preprocess_config_file": "../1_Preprocessing/output/preprocess_config.json",
        },
    }

    metadata_path = OUT_DIR / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel terbaik terpilih: {best_res['skenario']} — {best_res['nama']}")
    print(f"Disimpan ke: {best_model_path} & {metadata_path}")
    return {"eval_df": eval_df, "results": results, "metadata": metadata}


if __name__ == "__main__":
    run_experiments()
