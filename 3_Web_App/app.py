"""Aplikasi Web Purwarupa Skrining Awal Risiko Diabetes Melitus (BPNN).

Menggunakan artefak preprocessing bebas data leakage dan model BPNN terbaik
yang dibundel mandiri pada subfolder ``artifacts/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PREPROCESS_CONFIG_PATH = ARTIFACTS_DIR / "preprocess_config.json"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
MODEL_PATH = ARTIFACTS_DIR / "best_bpnn_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

LOW_RISK_PRESET: dict[str, float | int] = {
    "Pregnancies": 1,
    "Glucose": 95.0,
    "BloodPressure": 68.0,
    "SkinThickness": 22.0,
    "Insulin": 85.0,
    "BMI": 23.5,
    "DiabetesPedigreeFunction": 0.250,
    "Age": 25,
}

HIGH_RISK_PRESET: dict[str, float | int] = {
    "Pregnancies": 6,
    "Glucose": 168.0,
    "BloodPressure": 88.0,
    "SkinThickness": 35.0,
    "Insulin": 210.0,
    "BMI": 36.2,
    "DiabetesPedigreeFunction": 0.850,
    "Age": 52,
}

FEATURE_META: dict[str, dict[str, Any]] = {
    "Pregnancies": {
        "label": "Jumlah Kehamilan (`Pregnancies`)",
        "unit": "kali",
        "is_int": True,
        "min": 0,
        "max": 20,
        "step": 1,
        "help": "Frekuensi kehamilan yang pernah dialami (0 valid bagi yang belum pernah hamil).",
        "ref_text": "0–17 kali (paritas > 5 meningkatkan risiko DMT2)",
    },
    "Glucose": {
        "label": "Glukosa Plasma 2 Jam Pasca-TTGO (`Glucose`)",
        "unit": "mg/dL",
        "is_int": False,
        "min": 0.0,
        "max": 300.0,
        "step": 1.0,
        "format": "%.1f",
        "help": "Kadar glukosa plasma 2 jam pasca-TTGO 75 g. Isi 0 jika tidak ada data (diimputasi median latih).",
        "ref_text": "< 140 Normal | 140–199 Pradiabetes | >= 200 Ambang DM",
    },
    "BloodPressure": {
        "label": "Tekanan Darah Diastolik (`BloodPressure`)",
        "unit": "mmHg",
        "is_int": False,
        "min": 0.0,
        "max": 180.0,
        "step": 1.0,
        "format": "%.1f",
        "help": "Tekanan darah diastolik (mmHg). Isi 0 jika tidak ada data (diimputasi median latih).",
        "ref_text": "< 80 Normal | >= 80 Waspada (ADA) | >= 90 Hipertensi (PERKENI)",
    },
    "SkinThickness": {
        "label": "Ketebalan Lipatan Kulit Trisep (`SkinThickness`)",
        "unit": "mm",
        "is_int": False,
        "min": 0.0,
        "max": 120.0,
        "step": 1.0,
        "format": "%.1f",
        "help": "Ketebalan lipatan kulit otot trisep (mm). Isi 0 jika tidak ada data (diimputasi median latih).",
        "ref_text": "Rentang valid latih: 7–58,5 mm (lemak subkutan perifer)",
    },
    "Insulin": {
        "label": "Insulin Serum 2 Jam (`Insulin`)",
        "unit": "μU/mL",
        "is_int": False,
        "min": 0.0,
        "max": 900.0,
        "step": 1.0,
        "format": "%.1f",
        "help": "Kadar insulin serum 2 jam pasca-TTGO (μU/mL). Isi 0 jika tidak ada data (diimputasi median latih).",
        "ref_text": "Rentang valid latih: 14–344,75 μU/mL (pasca-TTGO)",
    },
    "BMI": {
        "label": "Indeks Massa Tubuh / BMI (`BMI`)",
        "unit": "kg/m²",
        "is_int": False,
        "min": 0.0,
        "max": 80.0,
        "step": 0.1,
        "format": "%.1f",
        "help": "Berat (kg) / Tinggi (m)². Isi 0 jika tidak ada data (diimputasi median latih).",
        "ref_text": "< 23,0 Normal Asia | 23,0–24,9 Berlebih | >= 25,0 Ambang Umum/Obesitas Asia",
    },
    "DiabetesPedigreeFunction": {
        "label": "Fungsi Silsilah Diabetes (`DiabetesPedigreeFunction`)",
        "unit": "skor",
        "is_int": False,
        "min": 0.05,
        "max": 3.00,
        "step": 0.01,
        "format": "%.3f",
        "help": "Indeks beban riwayat genetik diabetes keluarga (rentang dataset: 0,078–2,420).",
        "ref_text": "0,078–1,231 (skor lebih tinggi = riwayat genetik keluarga lebih kuat)",
    },
    "Age": {
        "label": "Usia (`Age`)",
        "unit": "tahun",
        "is_int": True,
        "min": 18,
        "max": 120,
        "step": 1,
        "help": "Usia subjek dalam tahun (rentang data latih Pima Indians: 21–81 tahun).",
        "ref_text": "< 35 Muda | >= 35 Skrining ADA | > 40 Skrining PERKENI",
    },
}


def load_artifacts() -> dict[str, Any]:
    """Muat konfigurasi prapemrosesan, scaler, model BPNN terbaik, dan metadata."""
    with open(PREPROCESS_CONFIG_PATH, "r", encoding="utf-8") as f:
        preprocess_config = json.load(f)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        model_metadata = json.load(f)
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    return {
        "preprocess_config": preprocess_config,
        "model_metadata": model_metadata,
        "scaler": scaler,
        "model": model,
    }


@st.cache_resource
def get_cached_artifacts() -> dict[str, Any]:
    """Cache artefak model dan prapemrosesan untuk sesi Streamlit."""
    return load_artifacts()


def preprocess_single_input(
    raw_values: dict[str, float | int], preprocess_config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Terapkan imputasi median (nilai 0 di 5 kolom medis) dan IQR capping."""
    feature_order: list[str] = preprocess_config["feature_order"]
    medical_cols: set[str] = set(preprocess_config["medical_cols"])
    train_medians: dict[str, float] = preprocess_config["train_medians"]
    iqr_bounds: dict[str, dict[str, float]] = preprocess_config["iqr_bounds"]

    ordered_row = {col: float(raw_values[col]) for col in feature_order}
    raw_df = pd.DataFrame([ordered_row], columns=feature_order)
    clean_df = raw_df.copy()

    imputed_info: list[dict[str, Any]] = []
    for col in feature_order:
        if col in medical_cols and clean_df.at[0, col] == 0.0:
            med_val = float(train_medians[col])
            clean_df.at[0, col] = med_val
            imputed_info.append(
                {
                    "feature": col,
                    "original": 0.0,
                    "imputed_value": med_val,
                }
            )

    capped_info: list[dict[str, Any]] = []
    for col in feature_order:
        low = float(iqr_bounds[col]["lower"])
        up = float(iqr_bounds[col]["upper"])
        val_before = float(clean_df.at[0, col])
        if val_before < low:
            clean_df.at[0, col] = low
            capped_info.append(
                {
                    "feature": col,
                    "before_cap": val_before,
                    "after_cap": low,
                    "bound_type": "lower",
                }
            )
        elif val_before > up:
            clean_df.at[0, col] = up
            capped_info.append(
                {
                    "feature": col,
                    "before_cap": val_before,
                    "after_cap": up,
                    "bound_type": "upper",
                }
            )

    return raw_df, clean_df, imputed_info, capped_info


def _classify_clinical_note(col: str, val: float) -> str:
    """Berikan interpretasi ringkas terhadap ambang klinis umum dari BAB II."""
    if col == "Glucose":
        if val >= 200:
            return "Mencapai ambang DM (>=200 mg/dL)"
        if val >= 140:
            return "Rentang pradiabetes / TGT (140–199 mg/dL)"
        return "Normal (<140 mg/dL)"
    if col == "BloodPressure":
        if val >= 90:
            return "Tinggi (>=90 mmHg, ambang hipertensi PERKENI)"
        if val >= 80:
            return "Waspada (>=80 mmHg, ambang skrining ADA)"
        return "Normal (<80 mmHg)"
    if col == "BMI":
        if val >= 25.0:
            return "Obesitas Asia / Overweight Umum (>=25 kg/m²)"
        if val >= 23.0:
            return "Berat berlebih referensi Asia (23–24,9 kg/m²)"
        return "Normal (<23 kg/m²)"
    if col == "Age":
        if val > 40:
            return "Usia sasaran skrining PERKENI (>40 thn)"
        if val >= 35:
            return "Usia sasaran skrining ADA (>=35 thn)"
        return "Usia dewasa muda (<35 thn)"
    if col == "Pregnancies":
        return "Paritas tinggi (>5)" if val > 5 else "Paritas 0–5"
    if col == "Insulin":
        return "Cenderung tinggi (>183,5 μU/mL)" if val > 183.5 else "Dalam rentang kuartil wajar"
    if col == "SkinThickness":
        return "Tebal (>36 mm)" if val > 36 else "Dalam rentang kuartil wajar"
    if col == "DiabetesPedigreeFunction":
        return "Risiko genetik keluarga tinggi (>0,639)" if val > 0.639 else "Dalam rentang kuartil wajar"
    return "-"


def build_clinical_comparison_table(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    imputed_info: list[dict[str, Any]],
    capped_info: list[dict[str, Any]],
    feature_order: list[str],
) -> pd.DataFrame:
    """Bangun tabel perbandingan nilai input pengguna vs ambang referensi klinis."""
    imputed_cols = {item["feature"] for item in imputed_info}
    capped_cols = {item["feature"] for item in capped_info}

    rows = []
    for col in feature_order:
        meta = FEATURE_META[col]
        raw_val = float(raw_df.at[0, col])
        proc_val = float(clean_df.at[0, col])

        statuses = []
        if col in imputed_cols:
            statuses.append("Imputasi Median")
        if col in capped_cols:
            statuses.append("IQR Capping")
        status_str = " + ".join(statuses) if statuses else "Nilai Asli"

        fmt = "{:.0f}" if meta["is_int"] else ("{:.3f}" if col == "DiabetesPedigreeFunction" else "{:.1f}")
        if col == "DiabetesPedigreeFunction":
            proc_str = f"{proc_val:.3f}"
        elif proc_val.is_integer():
            proc_str = f"{proc_val:.0f}"
        else:
            proc_str = f"{round(proc_val, 3):.3f}".rstrip("0").rstrip(".")

        rows.append(
            {
                "Parameter": meta["label"].replace("`", ""),
                "Satuan": meta["unit"],
                "Input Pengguna": fmt.format(raw_val),
                "Nilai Diproses": proc_str,
                "Ambang Referensi Klinis": meta["ref_text"],
                "Interpretasi Klinis": _classify_clinical_note(col, proc_val),
                "Status Prapemrosesan": status_str,
            }
        )
    return pd.DataFrame(rows)


def predict_risk(
    raw_values: dict[str, float | int], artifacts: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Jalankan pipeline inferensi lengkap dari input mentah hingga probabilitas risiko."""
    if artifacts is None:
        artifacts = load_artifacts()

    preprocess_config = artifacts["preprocess_config"]
    model_metadata = artifacts["model_metadata"]
    scaler = artifacts["scaler"]
    model = artifacts["model"]

    feature_order: list[str] = preprocess_config["feature_order"]
    threshold = float(model_metadata.get("classification_threshold", 0.5))

    raw_df, clean_df, imputed_info, capped_info = preprocess_single_input(
        raw_values, preprocess_config
    )
    scaled_array = scaler.transform(clean_df)
    scaled_df = pd.DataFrame(scaled_array, columns=feature_order)

    prob = float(model.predict_proba(scaled_df)[0, 1])
    pred = int(prob >= threshold)
    label = (
        "Berisiko Diabetes (Outcome = 1)"
        if pred == 1
        else "Tidak Berisiko / Risiko Rendah (Outcome = 0)"
    )

    comparison_df = build_clinical_comparison_table(
        raw_df=raw_df,
        clean_df=clean_df,
        imputed_info=imputed_info,
        capped_info=capped_info,
        feature_order=feature_order,
    )

    return {
        "probability": prob,
        "probability_pct": round(prob * 100.0, 2),
        "prediction": pred,
        "label": label,
        "threshold": threshold,
        "raw_df": raw_df,
        "clean_df": clean_df,
        "scaled_df": scaled_df,
        "imputed_info": imputed_info,
        "capped_info": capped_info,
        "comparison_df": comparison_df,
    }


def _apply_preset(preset: dict[str, float | int], preset_name: str) -> None:
    """Isi st.session_state input formulir dengan profil preset."""
    for col, val in preset.items():
        st.session_state[f"input_{col}"] = val
    st.session_state["preset_notice"] = preset_name


def _init_session_state(feature_order: list[str]) -> None:
    """Inisialisasi nilai awal input formulir di st.session_state."""
    for col in feature_order:
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = LOW_RISK_PRESET[col]


def main() -> None:
    st.set_page_config(
        page_title="Skrining Awal Risiko Diabetes Melitus (BPNN)",
        page_icon="🩺",
        layout="wide",
    )

    artifacts = get_cached_artifacts()
    prep_cfg = artifacts["preprocess_config"]
    meta = artifacts["model_metadata"]
    feature_order: list[str] = prep_cfg["feature_order"]
    _init_session_state(feature_order)

    # Sidebar: Tim Penyusun & Ringkasan Model
    with st.sidebar:
        st.header("Informasi Proyek & Tim")
        st.markdown(
            "**Tim Penyusun (Project 3 Data Science):**\n"
            "- Nisrina Retnosari (`2401020060`)\n"
            "- Dhiya Zarifa (`2401020075`)\n"
            "- Adib Haryadi (`2401020076`)\n"
            "- Muhammad Ghiffary Zakka Wali Andry (`2401020088`)"
        )
        st.divider()
        st.subheader("Spesifikasi Model BPNN")
        test_m = meta["test_metrics"]
        st.markdown(
            f"- **Skenario Terpilih:** {meta['selected_scenario']}\n"
            f"- **Arsitektur:** `{meta['architecture']}` (ReLU → Sigmoid)\n"
            f"- **Test Recall:** `{test_m['recall'] * 100:.2f}%`\n"
            f"- **Test F1-Score:** `{test_m['f1_score']:.4f}`\n"
            f"- **Test Accuracy:** `{test_m['accuracy'] * 100:.2f}%`\n"
            f"- **ROC-AUC:** `{test_m['roc_auc']:.4f}`\n"
            f"- **Ambang Keputusan:** `{meta['classification_threshold']:.2f}`"
        )
        st.divider()
        st.warning(
            "**Disclaimer Medis:** Aplikasi ini adalah purwarupa edukasi untuk "
            "skrining awal berbasis data, **bukan alat diagnosis medis resmi** "
            "serta bukan pengganti pemeriksaan laboratorium klinis maupun konsultasi dokter."
        )

    # Header Utama
    st.title("Sistem Skrining Awal Risiko Diabetes Melitus (BPNN)")
    test_m = meta["test_metrics"]
    st.caption(
        f"Model Terbaik: **{meta['selected_scenario_name']}** | Arsitektur `{meta['architecture']}` | "
        f"Recall Uji `{test_m['recall'] * 100:.2f}%` | F1-Score `{test_m['f1_score']:.4f}` | "
        f"ROC-AUC `{test_m['roc_auc']:.4f}`"
    )
    st.info(
        "**Catatan Penting:** Hasil skrining ini bersifat indikatif awal berbasis jaringan saraf tiruan (*BPNN*) "
        "pada dataset *Pima Indians Diabetes* dan **bukan pengganti diagnosis dokter maupun uji laboratorium** "
        "(GDP, TTGO 75 g, atau HbA1c). Jika terindikasi berisiko, segera lakukan konfirmasi medis."
    )

    # Tombol Contoh Cepat (Preset)
    st.subheader("Contoh Cepat Profil Pasien")
    p_col1, p_col2, _ = st.columns([1.2, 1.2, 2.0])
    with p_col1:
        st.button(
            "Isi Contoh Profil Risiko Rendah",
            on_click=_apply_preset,
            args=(LOW_RISK_PRESET, "Profil Risiko Rendah"),
            use_container_width=True,
        )
    with p_col2:
        st.button(
            "Isi Contoh Profil Risiko Tinggi",
            on_click=_apply_preset,
            args=(HIGH_RISK_PRESET, "Profil Risiko Tinggi"),
            use_container_width=True,
        )

    if "preset_notice" in st.session_state:
        st.success(
            f"Nilai formulir telah diisi dengan **{st.session_state.pop('preset_notice')}**. "
            "Klik **Analisis Risiko Diabetes** di bawah untuk melihat hasil prediksi."
        )

    # Formulir Input 8 Parameter Klinis (2 Kolom Rapi)
    st.subheader("Formulir Input 8 Parameter Klinis")
    with st.form("screening_form"):
        col_left, col_right = st.columns(2)
        user_inputs: dict[str, float | int] = {}
        left_cols = feature_order[:4]
        right_cols = feature_order[4:]

        for container, cols_subset in ((col_left, left_cols), (col_right, right_cols)):
            with container:
                for col in cols_subset:
                    fmeta = FEATURE_META[col]
                    label = f"{fmeta['label']} ({fmeta['unit']})"
                    if fmeta["is_int"]:
                        user_inputs[col] = st.number_input(
                            label,
                            min_value=int(fmeta["min"]),
                            max_value=int(fmeta["max"]),
                            step=int(fmeta["step"]),
                            key=f"input_{col}",
                            help=fmeta["help"],
                        )
                    else:
                        user_inputs[col] = st.number_input(
                            label,
                            min_value=float(fmeta["min"]),
                            max_value=float(fmeta["max"]),
                            step=float(fmeta["step"]),
                            format=fmeta["format"],
                            key=f"input_{col}",
                            help=fmeta["help"],
                        )

        submitted = st.form_submit_button(
            "Analisis Risiko Diabetes", type="primary", use_container_width=True
        )

    if submitted or "last_result" in st.session_state:
        if submitted:
            st.session_state["last_result"] = predict_risk(user_inputs, artifacts)
        result = st.session_state["last_result"]

        st.divider()
        st.subheader("Hasil Skrining Risiko Diabetes")

        prob = result["probability"]
        prob_pct = result["probability_pct"]
        pred = result["prediction"]

        res_col1, res_col2 = st.columns([2.2, 1.0])
        with res_col1:
            if pred == 1:
                st.error(
                    f"### ⚠️ {result['label']}\n"
                    f"Model memprediksi adanya **indikasi risiko diabetes melitus** dengan probabilitas **{prob_pct:.2f}%** "
                    f"(ambang keputusan `{result['threshold']:.2f}`). Disarankan melakukan pemeriksaan glukosa darah konfirmasi di fasilitas kesehatan."
                )
            else:
                st.success(
                    f"### ✅ {result['label']}\n"
                    f"Model memprediksi **risiko rendah diabetes melitus** dengan probabilitas **{prob_pct:.2f}%** "
                    f"(ambang keputusan `{result['threshold']:.2f}`). Tetap pertahankan pola hidup sehat dan pemeriksaan berkala."
                )
        with res_col2:
            st.metric(
                label="Probabilitas Risiko Diabetes",
                value=f"{prob_pct:.2f}%",
                delta=f"Outcome = {pred}",
                delta_color="inverse" if pred == 1 else "normal",
            )
            st.progress(min(max(prob, 0.0), 1.0))

        # Catatan informatif imputasi & IQR capping
        if result["imputed_info"]:
            imp_str = ", ".join(
                f"`{item['feature']}` (0 → median latih `{item['imputed_value']}`)"
                for item in result["imputed_info"]
            )
            st.warning(
                "**Imputasi Otomatis Nilai `0`:** Nilai `0` pada kolom medis yang tidak tersedia "
                f"diimputasi menggunakan median data latih: {imp_str}."
            )

        if result["capped_info"]:
            cap_str = ", ".join(
                f"`{item['feature']}` (`{item['before_cap']:.3f}` → batas {item['bound_type']} `{item['after_cap']:.3f}`)"
                for item in result["capped_info"]
            )
            st.info(
                "**Penyesuaian *IQR Capping*:** Nilai di luar rentang kuartil data latih disesuaikan ke batas IQR: "
                f"{cap_str}."
            )

        st.subheader("Perbandingan Nilai Input terhadap Referensi Klinis & Status Prapemrosesan")
        st.dataframe(result["comparison_df"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
