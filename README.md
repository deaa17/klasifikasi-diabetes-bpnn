# Klasifikasi Risiko Penyakit Diabetes Melitus Menggunakan Metode *Backpropagation Neural Network* (BPNN) pada Dataset *Pima Indians Diabetes*

Proyek **Project 3 Data Science** yang membangun alur prapemrosesan data klinis **bebas *data leakage* (*split-first*)**, komparasi **3 skenario eksperimen *Backpropagation Neural Network* (BPNN)**, laporan akademik lengkap (**BAB I–V**), serta aplikasi web purwarupa skrining awal berbasis **Streamlit** (*standalone*).

## Tim Penyusun
1. **Nisrina Retnosari** (`2401020060`)
2. **Dhiya Zarifa** (`2401020075`)
3. **Adib Haryadi** (`2401020076`)
4. **Muhammad Ghiffary Zakka Wali Andry** (`2401020088`)

## Struktur Direktori

```text
PROJECT AKHIR/
├── 1_Preprocessing/            # Dataset mentah, notebook pembersihan (split-first), scaler, & statistik
│   ├── diabetes.csv
│   ├── Preprocessing_Diabetes.ipynb
│   └── output/
├── 2_Modeling_BPNN/            # Skrip & notebook pelatihan 3 skenario BPNN + grafik 300 dpi
│   ├── train_bpnn.py
│   ├── Modeling_BPNN.ipynb
│   └── output/
├── 3_Web_App/                  # Aplikasi web Streamlit mandiri (siap dijalankan / di-deploy terpisah)
│   ├── app.py
│   ├── requirements.txt
│   ├── README.md
│   ├── artifacts/              # Salinan scaler.joblib, preprocess_config.json, best_bpnn_model.joblib, model_metadata.json
│   └── screenshots/            # Tangkapan layar antarmuka (ui_input.png, ui_hasil.png)
├── 4_Laporan/                  # Laporan lengkap BAB I–V (Markdown & Word) + skrip konversi OMML
│   ├── laporan_lengkap.md
│   ├── Laporan_Project3_DataScience_Lengkap.docx
│   ├── convert_to_docx.py
│   └── convert_lengkap_to_docx.py
├── 5_Jurnal_Referensi/         # 12 PDF literatur rujukan ilmiah [1]–[12]
├── 5_Dokumentasi_Pengujian/    # Dokumentasi Black-Box Testing aplikasi live (DOCX & PDF)
├── .gitignore
└── README.md
```

## Ringkasan Performa Model Terbaik

Model terbaik yang terpilih adalah **Skenario 3 (`Reg L2 + Early Stopping + Balanced`, arsitektur `8-32-16-1`)** dengan aktivasi *hidden* `relu`, keluaran `logistic` (Sigmoid), fungsi kerugian `log_loss` (*Binary Cross-Entropy*), dan `sample_weight='balanced'`:

| Metrik Evaluasi Data Uji ($n = 154$) | Nilai |
| :--- | :---: |
| **Test Recall** | **72,22%** (`39 / 54` kasus diabetes terdeteksi) |
| **Test F1-Score** | **0,6446** |
| **ROC-AUC** | **0,8094** |
| **Test Accuracy** | **72,08%** |
| **Generalization Gap (Train - Test)** | **6,42%** (*Accuracy*) / **7,09%** (*F1*) |

## Akses Aplikasi Live & Cara Menjalankan Lokal

Aplikasi skrining telah di-*deploy* dan dapat diakses langsung secara daring melalui tautan berikut:
- **Aplikasi Web Live (Streamlit Cloud):** https://skrining-diabetes-bpnn.streamlit.app/

Untuk menjalankan aplikasi secara lokal:

1. Pasang dependensi aplikasi web:
   ```bash
   pip install -r 3_Web_App/requirements.txt
   ```
2. Jalankan aplikasi dari folder `PROJECT AKHIR/`:
   ```bash
   python -m streamlit run 3_Web_App/app.py
   ```
3. Buka tautan lokal yang tampil di terminal (`http://localhost:8501`).

> **Disclaimer Medis:** Aplikasi web dalam proyek ini merupakan purwarupa edukasi untuk skrining awal berbasis data dan **bukan** pengganti diagnosis medis resmi maupun pemeriksaan laboratorium klinis.
