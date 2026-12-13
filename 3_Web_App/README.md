# Aplikasi Web Skrining Awal Risiko Diabetes Melitus (BPNN)

Purwarupa aplikasi web berbasis **Streamlit** (*standalone*) untuk skrining awal risiko diabetes melitus menggunakan model *Backpropagation Neural Network* (BPNN) terbaik (`Skenario 3 — Reg L2 + Early Stopping + Balanced`, arsitektur `8-32-16-1`) dan parameter prapemrosesan bebas *data leakage*.

## Tim Penyusun
1. **Nisrina Retnosari** (`2401020060`)
2. **Dhiya Zarifa** (`2401020075`)
3. **Adib Haryadi** (`2401020076`)
4. **Muhammad Ghiffary Zakka Wali Andry** (`2401020088`)

## Struktur Berkas Mandiri
- `app.py`: Antarmuka Streamlit dan *pipeline* inferensi tunggal yang konsisten dengan alur *split-first*.
- `requirements.txt`: Daftar pustaka Python yang diperlukan.
- `artifacts/`: Salinan artefak yang dibutuhkan untuk inferensi mandiri:
  - `artifacts/preprocess_config.json`
  - `artifacts/scaler.joblib`
  - `artifacts/best_bpnn_model.joblib`
  - `artifacts/model_metadata.json`
- `screenshots/`: Tangkapan layar aplikasi (`ui_input.png` dan `ui_hasil.png`).

## Tautan Aplikasi Live
- **Streamlit Community Cloud:** https://skrining-diabetes-bpnn.streamlit.app/

## Cara Menjalankan Aplikasi Lokal

1. Pastikan dependensi terpasang:
   ```bash
   pip install -r requirements.txt
   ```

2. Jalankan aplikasi dari folder root `PROJECT AKHIR/`:
   ```bash
   python -m streamlit run 3_Web_App/app.py
   ```
   Atau langsung dari dalam folder `3_Web_App/`:
   ```bash
   streamlit run app.py
   ```

3. Buka tautan lokal yang muncul di terminal (umumnya `http://localhost:8501`).

> **Disclaimer:** Aplikasi ini merupakan purwarupa edukasi berbasis data untuk skrining awal dan **bukan** pengganti diagnosis medis resmi maupun pemeriksaan laboratorium klinis.
