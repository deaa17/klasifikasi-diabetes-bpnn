# LAPORAN PROJECT 3 DATA SCIENCE

**Judul Proyek:** Klasifikasi Risiko Penyakit Diabetes Melitus Menggunakan Metode *Backpropagation Neural Network* (BPNN) pada Dataset *Pima Indians Diabetes*

**Anggota Kelompok:**
1. Nisrina Retnosari (2401020060)
2. Dhiya Zarifa (2401020075)
3. Adib Haryadi (2401020076)

---

## BAB I
## PENDAHULUAN

### 1.1 Latar Belakang

Diabetes melitus (DM) merupakan penyakit metabolik kronis dengan beban epidemiologi dan ekonomi yang terus meningkat secara global. Data *IDF Diabetes Atlas* Edisi ke-11 melaporkan bahwa pada tahun 2024 terdapat sekitar 589 juta orang dewasa berusia 20–79 tahun (1 dari 9 orang dewasa) di seluruh dunia yang hidup dengan diabetes, dan jumlah tersebut diproyeksikan naik sebesar 45% menjadi 853 juta jiwa (1 dari 8 orang dewasa) pada tahun 2050 [1]. Pada tahun 2024, diabetes berkaitan dengan 3,4 juta kematian di dunia atau setara satu kematian setiap enam detik serta menimbulkan beban pengeluaran kesehatan global sebesar USD 1,015 triliun, dengan proporsi 81% penyandang berada di negara berpenghasilan rendah dan menengah [1]. Selain angka prevalensi DM yang telah terdiagnosis, kelompok berisiko tinggi juga sangat besar, ditunjukkan oleh 635 juta orang dewasa yang mengalami toleransi glukosa terganggu dan 488 juta orang yang mengalami glukosa darah puasa terganggu secara global [1].

Kondisi epidemiologi serupa juga terjadi di Indonesia dengan laju peningkatan kasus yang memerlukan penanganan berbasis pencegahan dan deteksi dini. Berdasarkan *IDF Diabetes Atlas* Edisi ke-11, jumlah penyandang diabetes dewasa berusia 20–79 tahun di Indonesia pada tahun 2024 mencapai 20.426.400 jiwa dengan prevalensi terstandardisasi usia sebesar 11,3% dan angka kematian terkait diabetes sebanyak 131.644 kasus [1]. Temuan tersebut sejalan dengan laporan Perkumpulan Endokrinologi Indonesia (PERKENI) tahun 2024 yang mengutip hasil Survei Kesehatan Indonesia (SKI) 2023, yakni prevalensi DM berdasarkan pemeriksaan kadar gula darah pada penduduk berusia $\ge 15$ tahun mencapai 11,7%, meningkat dibandingkan hasil Riset Kesehatan Dasar (RISKESDAS) 2018 sebesar 10,9% [2]. Sebelumnya, data IDF tahun 2021 yang dirujuk dalam pedoman PERKENI juga menempatkan Indonesia pada peringkat kelima dunia dengan 19,5 juta penyandang diabetes dewasa dan diproyeksikan meningkat menjadi 28,6 juta jiwa pada tahun 2045 [2].

Tingginya beban kesakitan dan pembiayaan kesehatan tersebut diperparah oleh besarnya proporsi penyandang diabetes yang belum terdiagnosis. Secara global, sekitar 43% orang dewasa dengan diabetes atau setara 252 juta jiwa tidak menyadari kondisi penyakitnya, dan hampir 90% di antaranya tinggal di negara berpenghasilan rendah dan menengah [1]. Di Indonesia, proporsi kasus diabetes yang belum terdiagnosis mencapai 73,2% menurut estimasi *IDF Diabetes Atlas* Edisi ke-11 [1], sedangkan pedoman PERKENI 2024 memperkirakan sekitar 70% penyandang diabetes belum terdiagnosis, dengan hanya dua pertiga dari kelompok terdiagnosis yang menjalani pengobatan serta sepertiganya yang mencapai kendali glikemik memadai [2]. Menurut *American Diabetes Association* (ADA), diabetes melitus tipe 2 (DMT2) yang mencakup 90–95% dari seluruh kasus diabetes sering berkembang secara bertahap tanpa gejala klasik pada fase awal sehingga banyak individu terpapar hiperglikemia tak tertangani selama bertahun-tahun sebelum terdiagnosis [3]. Keterlambatan diagnosis memicu kerusakan jangka panjang berupa komplikasi makrovaskular pada pembuluh darah jantung dan otak serta komplikasi mikrovaskular seperti retinopati, nefropati, dan neuropati [2], [3].

Untuk memperluas jangkauan skrining risiko secara efisien sebelum munculnya komplikasi kronis, pemodelan prediktif berbasis *Machine Learning* menjadi pendekatan yang relevan dalam mengolah rekam parameter klinis. Metode statistika konvensional seperti analisis diskriminan dan regresi linear sederhana sering mengalami keterbatasan ketika menghadapi ukuran sampel yang terbatas, bentuk hubungan fungsional yang tidak diketahui secara eksplisit, serta interaksi dan interkorelasi kompleks antarvariabel medis [4]. Dalam konteks tersebut, jaringan saraf tiruan dengan mekanisme pembelajaran terawasi, khususnya *Backpropagation Neural Network* (BPNN), mampu memetakan pola hubungan nonlinear melalui pembaruan bobot berbasis propagasi balik gradien galat [5], [6]. Penerapan BPNN pada data klinis terstruktur terbukti mampu menangkap keterkaitan tersembunyi antarindikator metabolik dan antropometrik sehingga berpotensi menghasilkan klasifikasi risiko yang akurat dan konsisten [5], [6].

Berdasarkan permasalahan tersebut, proyek ini berfokus pada klasifikasi risiko penyakit diabetes melitus menggunakan metode BPNN pada dataset *Pima Indians Diabetes* yang memuat 768 baris observasi, 8 fitur input numerik klinis-demografis, dan 1 label target biner (`Outcome`) [4], [7], [8]. Alur kerja proyek mencakup tahap *data understanding*, konversi *hidden missing value* berupa angka `0` menjadi `NaN` pada lima kolom medis tanpa menghapus baris data, pembagian data latih dan uji sebesar 80:20 secara terstratifikasi (*stratified split*), lalu diikuti imputasi median, penanganan *outlier* menggunakan metode *Interquartile Range* (IQR) *capping* dengan batas eksak, serta standardisasi fitur menggunakan `StandardScaler` yang seluruh parameternya dihitung dan di-*fit* hanya pada data latih guna mencegah *data leakage*. Selanjutnya, model BPNN dilatih dan diuji dalam minimal tiga skenario variasi arsitektur dan *hyperparameter*, dievaluasi dengan metrik *Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *Confusion Matrix*, lalu model terbaik diintegrasikan ke dalam aplikasi web sederhana berbasis Streamlit sebagai purwarupa skrining awal risiko diabetes melitus.

### 1.2 Rumusan Masalah

Berdasarkan uraian latar belakang, rumusan masalah dalam proyek ini ditetapkan sebagai berikut:

1. Bagaimana merancang tahapan prapemrosesan data klinis pada dataset *Pima Indians Diabetes*—meliputi penanganan *hidden missing value*, *outlier*, ketidakseimbangan proporsi pembagian data, dan perbedaan skala fitur tanpa *data leakage*—agar menghasilkan data yang layak bagi pelatihan model BPNN?
2. Bagaimana pengaruh variasi konfigurasi arsitektur dan *hyperparameter* pada metode *Backpropagation Neural Network* (BPNN) terhadap kinerja klasifikasi risiko diabetes melitus berdasarkan metrik *Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *Confusion Matrix*?
3. Bagaimana mengintegrasikan model BPNN terbaik hasil eksperimen ke dalam aplikasi web interaktif sederhana berbasis Streamlit sebagai purwarupa sistem skrining awal risiko diabetes melitus?

### 1.3 Tujuan Proyek

Sejalan dengan rumusan masalah yang telah ditetapkan, tujuan dari proyek ini adalah sebagai berikut:

1. Menerapkan dan memverifikasi alur prapemrosesan data klinis pada dataset *Pima Indians Diabetes* yang mencakup penanganan *hidden missing value*, *outlier*, ketidakseimbangan pembagian data latih dan uji, serta penyamaan skala fitur secara bebas *data leakage*.
2. Menguji minimal tiga skenario konfigurasi arsitektur dan *hyperparameter* model *Backpropagation Neural Network* (BPNN) serta menentukan konfigurasi terbaik menggunakan evaluasi *Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *Confusion Matrix*.
3. Mengimplementasikan model BPNN dengan performa terbaik ke dalam aplikasi web berbasis Streamlit yang mampu menerima masukan parameter klinis dan menampilkan estimasi klasifikasi risiko diabetes melitus secara langsung.

### 1.4 Batasan Masalah

Agar pembahasan dan eksperimen tetap terfokus pada sasaran proyek, ruang lingkup pekerjaan dibatasi pada ketentuan berikut:

1. Dataset yang digunakan adalah *Pima Indians Diabetes Database* dengan total 768 baris data subjek perempuan berusia $\ge 21$ tahun yang terdiri atas 8 fitur input numerik (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, dan `Age`) serta 1 variabel target biner `Outcome` (`0` = Tidak Diabetes, `1` = Diabetes).
2. Pemodelan klasifikasi berfokus pada metode *Backpropagation Neural Network* (BPNN) dengan sekurang-kurangnya tiga skenario eksperimen variasi arsitektur atau *hyperparameter*, dengan alur prapemrosesan bebas *data leakage* berupa konversi nilai `0` tidak valid pada lima kolom medis menjadi `NaN`, pembagian data 80:20 secara terstratifikasi (*stratified split*), lalu diikuti imputasi median, IQR *capping* dengan batas eksak untuk *outlier*, dan `StandardScaler` yang seluruh parameternya dihitung dan di-*fit* hanya pada data latih.
3. Aplikasi web Streamlit yang dihasilkan merupakan purwarupa skrining awal berbasis data untuk kebutuhan pembelajaran dan demonstrasi sistem cerdas, bukan alat diagnosis medis resmi serta bukan pengganti pemeriksaan laboratorium klinis maupun konsultasi dokter.

### 1.5 Manfaat Proyek

Secara akademik, proyek ini memberikan kontribusi praktis dalam mendemonstrasikan penerapan siklus kerja *Data Science* secara utuh pada data medis tabular, terutama terkait disiplin pencegahan *data leakage* saat melakukan imputasi nilai hilang tersembunyi, penanganan pencilan, serta standardisasi fitur sebelum pelatihan jaringan saraf tiruan. Eksperimen komparatif antararsitektur BPNN beserta analisis metrik sensitivitas terhadap kelas positif juga memperkaya pemahaman metodologis mengenai kompromi antara *Precision* dan *Recall* pada kasus ketidakseimbangan kelas klinis.

Secara praktis, hasil akhir proyek berupa model BPNN terkalibrasi yang terhubung dengan antarmuka web Streamlit dapat berfungsi sebagai purwarupa alat bantu skrining awal yang mudah digunakan. Sistem purwarupa tersebut memperlihatkan bagaimana delapan parameter pemeriksaan dasar dapat diolah menjadi indikasi risiko dini sehingga mendorong individu yang terindikasi berisiko untuk segera melakukan pemeriksaan konfirmasi medis di fasilitas layanan kesehatan.

---

## BAB II
## TINJAUAN PUSTAKA

### 2.1 *Data Science*

*Data Science* merupakan disiplin ilmu interdisipliner yang memadukan teori statistika, algoritma komputasi, pemrograman, dan pengetahuan domain spesifik untuk mengekstraksi informasi serta pengetahuan yang dapat ditindaklanjuti dari himpunan data. Pada domain layanan kesehatan, *Data Science* berperan mengolah catatan klinis dan parameter biologis pasien yang bersifat kompleks menjadi model analitik untuk mendukung pengambilan keputusan prediktif [6], [7]. Kualitas keluaran sebuah model sangat bergantung pada ketepatan pemahaman konteks data di tahap awal, karena data medis dunia nyata kerap memuat pencatatan tidak lengkap, variasi skala antarfitur, serta nilai ekstrem yang dapat mendistorsi proses pembelajaran algoritmik [6], [7].

Secara sistematis, siklus kerja *Data Science* berlangsung melalui tahapan yang berurutan dan iteratif mulai dari perumusan masalah domain, pemahaman data (*data understanding*), persiapan dan pembersihan data (*data preparation*), pemodelan (*modeling*), evaluasi kinerja model (*evaluation*), hingga implementasi (*deployment*) menjadi perangkat analitik yang dapat diakses pengguna. Tahap *data understanding* memetakan struktur variabel, tipe data, distribusi kelas, dan anomali pencatatan sebelum masuk ke tahap *data preparation* yang mencakup penanganan nilai hilang, pembatasan *outlier*, pemisahan data latih dan data uji, serta transformasi skala fitur [7]. Pada tahap pemodelan dan evaluasi, algoritma dilatih pada data latih dan diuji pada data uji yang terpisah untuk mengukur kemampuan generalisasi terhadap data baru sebelum akhirnya model terbaik diintegrasikan ke dalam aplikasi antarmuka pengguna [6], [7].

### 2.2 *Machine Learning* dan Klasifikasi

*Machine Learning* merupakan subbidang kecerdasan buatan yang memungkinkan sistem komputer mempelajari pola dan hubungan antarvariabel secara otomatis dari sekumpulan data empiris tanpa diprogram melalui aturan eksplisit [6]. Dalam paradigma *supervised learning* (pembelajaran terawasi), algoritma dilatih menggunakan himpunan data berpasangan $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, di mana $\mathbf{x}_i \in \mathbb{R}^d$ merepresentasikan vektor fitur masukan berdimensi $d$ dan $y_i$ merupakan label keluaran aktual yang telah diketahui [5], [7]. Tujuan utama pelatihan adalah mengoptimalkan fungsi pemetaan $f(\mathbf{x}; \theta)$ berparameter $\theta$ sehingga mampu mengestimasi nilai target secara akurat pada observasi baru di luar data latih [5], [8].

Pada persoalan prediksi risiko diabetes melitus berdasarkan dataset *Pima Indians Diabetes*, tugas pemodelan dirumuskan sebagai klasifikasi biner karena variabel target `Outcome` hanya memiliki dua kategori diskrit, yakni $y_i \in \{0, 1\}$, dengan $0$ menyatakan status tidak menderita diabetes dan $1$ menyatakan status menderita diabetes [7], [8]. Setiap observasi direpresentasikan oleh delapan fitur numerik ($d = 8$) sehingga model klasifikasi bertugas memetakan vektor $\mathbf{x}_i \in \mathbb{R}^8$ ke nilai probabilitas kondisional $\hat{y}_i = P(y_i = 1 \mid \mathbf{x}_i) \in (0, 1)$ sebelum dikonversi menjadi kelas biner melalui ambang keputusan (*threshold*) [5], [8]. Kinerja klasifikasi biner dievaluasi melalui *Confusion Matrix* yang memetakan prediksi terhadap label aktual ke dalam empat komponen: *True Positive* ($TP$), *True Negative* ($TN$), *False Positive* ($FP$), dan *False Negative* ($FN$) [6], [7]. Dari keempat komponen tersebut dihitung metrik *Accuracy* sebagai proporsi total prediksi benar, *Precision* sebagai ketepatan prediksi positif, *Recall* (*Sensitivity*) sebagai proporsi kasus diabetes aktual yang berhasil terdeteksi, serta *F1-Score* sebagai rata-rata harmonik antara *Precision* dan *Recall* [6], [7]:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \qquad \text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Recall} = \frac{TP}{TP + FN}, \qquad \text{F1-Score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Pada skrining penyakit kronis seperti diabetes melitus, pemantauan *Recall* dan *F1-Score* di samping *Accuracy* menjadi keharusan karena kesalahan *False Negative* berarti individu yang sebenarnya berisiko tinggi tidak terdeteksi oleh sistem sehingga kehilangan peluang intervensi medis lebih awal [6], [7].

### 2.3 *Backpropagation Neural Network* (BPNN)

*Backpropagation Neural Network* (BPNN) adalah arsitektur jaringan saraf tiruan umpan-maju (*multilayer perceptron*) yang melatih bobot koneksi antarlapisan secara terawasi melalui algoritma propagasi balik gradien galat [5], [6]. Struktur dasar BPNN tersusun atas tiga komponen utama: *input layer* yang menerima vektor fitur mentah atau terstandardisasi (8 neuron untuk delapan atribut masukan), satu atau lebih *hidden layer* (lapisan tersembunyi) yang mengekstraksi fitur representasional tingkat tinggi untuk menangkap pola nonlinear, serta *output layer* yang menghasilkan prediksi akhir berupa satu neuron probabilitas untuk klasifikasi biner [5], [6]. Setiap neuron pada suatu lapisan terhubung ke seluruh neuron pada lapisan sebelumnya melalui parameter bobot sinaptik $w_{ji}^{(l)}$ dan bias $b_j^{(l)}$, di mana $l$ menandakan indeks lapisan [5].

Pada fase *forward propagation* (propagasi maju), sinyal masukan dialirkan berurutan dari *input layer* ($l = 0$, dengan $a_i^{(0)} = x_i$) menuju *output layer* ($l = L$). Setiap neuron $j$ pada lapisan $l$ pertama-tama menghitung kombinasi linear dari keluaran lapisan sebelumnya beserta bias, kemudian menerapkan fungsi aktivasi nonlinear $g^{(l)}(\cdot)$ untuk menghasilkan aktivasi $a_j^{(l)}$ [5]:

$$z_j^{(l)} = \sum_{i=1}^{n_{l-1}} w_{ji}^{(l)} a_i^{(l-1)} + b_j^{(l)}, \qquad a_j^{(l)} = g^{(l)}\!\left(z_j^{(l)}\right)$$

Pemilihan fungsi aktivasi menentukan kapasitas representasi nonlinear dan kestabilan gradien jaringan. Pada *hidden layer*, fungsi aktivasi *Rectified Linear Unit* (ReLU) atau *Rectifier* banyak digunakan pada jaringan saraf modern karena kesederhanaan komputasinya dan kemampuannya mereduksi masalah pelenyapan gradien (*vanishing gradient*) pada nilai positif [6]. Fungsi ReLU beserta turunannya dirumuskan sebagai:

$$g_{\text{ReLU}}(z) = \max(0, z), \qquad g'_{\text{ReLU}}(z) = \begin{cases} 1, & z > 0 \\ 0, & z \le 0 \end{cases}$$

Sementara itu, pada *output layer* untuk klasifikasi biner, fungsi aktivasi Sigmoid memetakan keluaran linear $z^{(L)}$ ke rentang probabilitas kontinu $(0, 1)$ sehingga dapat ditafsirkan langsung sebagai peluang kelas positif $\hat{y} = a^{(L)}$ [5], [8]. Fungsi aktivasi Sigmoid dan turunannya dinyatakan dalam persamaan berikut [5], [8]:

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\left(1 - \sigma(z)\right)$$

Untuk mengukur selisih antara probabilitas prediksi $\hat{y}_n$ dan label target biner $y_n \in \{0, 1\}$ pada $N$ sampel latih, pemodelan klasifikasi biner menggunakan fungsi kerugian *Binary Cross-Entropy* (BCE) yang memberikan penalti logaritmik besar terhadap prediksi yakin yang keliru:

$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \left[ y_n \log(\hat{y}_n) + (1 - y_n) \log(1 - \hat{y}_n) \right]$$

Fase *backpropagation* (propagasi balik) bertujuan menghitung turunan parsial fungsi kerugian $\mathcal{L}$ terhadap setiap bobot dan bias menggunakan aturan rantai kalkulus (*chain rule*) mulai dari lapisan keluaran ke lapisan masukan [5]. Dengan mendefinisikan suku galat lokal pada neuron $j$ di lapisan $l$ sebagai $\delta_j^{(l)} = \frac{\partial \mathcal{L}}{\partial z_j^{(l)}}$, penerapan aturan rantai pada fungsi kerugian *Binary Cross-Entropy* yang dipasangkan dengan aktivasi Sigmoid menghasilkan penyederhanaan gradien pada lapisan keluaran ($l = L$) untuk satu sampel menjadi $\delta^{(L)} = \hat{y} - y$. Suku galat tersebut kemudian dipropagasikan mundur ke setiap *hidden layer* ($l = L-1, \dots, 1$) berdasarkan kontribusi bobot pada lapisan berikutnya dan turunan fungsi aktivasi lapisan terkait [5]:

$$\delta_j^{(l)} = \left( \sum_{k=1}^{n_{l+1}} w_{kj}^{(l+1)} \delta_k^{(l+1)} \right) g'^{(l)}\!\left(z_j^{(l)}\right)$$

Setelah suku galat $\delta_j^{(l)}$ diperoleh di seluruh lapisan, gradien terhadap bobot dan bias dihitung melalui $\frac{\partial \mathcal{L}}{\partial w_{ji}^{(l)}} = \delta_j^{(l)} a_i^{(l-1)}$ dan $\frac{\partial \mathcal{L}}{\partial b_j^{(l)}} = \delta_j^{(l)}$, lalu parameter jaringan diperbarui secara iteratif ke arah negatif gradien dengan laju pembelajaran (*learning rate*) $\eta$ [5], [6]:

$$w_{ji}^{(l)} \leftarrow w_{ji}^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial w_{ji}^{(l)}}, \qquad b_j^{(l)} \leftarrow b_j^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial b_j^{(l)}}$$

Siklus *forward propagation* dan *backpropagation* tersebut diulang selama sejumlah *epoch* hingga nilai kerugian konvergen atau mencapai kriteria penghentian yang ditetapkan [5].

### 2.4 Domain Masalah: Diabetes Melitus

Diabetes melitus merupakan gangguan metabolisme karbohidrat kronis yang ditandai oleh peningkatan konsentrasi glukosa darah (hiperglikemia) akibat glukosa tidak dapat dimanfaatkan secara memadai sebagai sumber energi dan sekaligus diproduksi secara berlebih melalui proses glukoneogenesis serta glikogenolisis yang tidak terkontrol [2], [3]. Kondisi hiperglikemia kronis tersebut bersumber dari defek sekresi hormon insulin oleh sel beta pankreas, gangguan kerja hormon insulin pada jaringan target (resistensi insulin), maupun kombinasi keduanya [2], [3].

Secara klinis, pedoman ADA tahun 2026 dan konsensus PERKENI tahun 2024 mengklasifikasikan diabetes melitus ke dalam empat kategori utama [2], [3]. Kategori pertama adalah diabetes melitus tipe 1 yang mencakup 5–10% kasus akibat destruksi sel beta pankreas (baik melalui mekanisme autoimun maupun idiopatik) yang berujung pada defisiensi insulin absolut [2], [3]. Kategori kedua adalah diabetes melitus tipe 2 (DMT2) yang mencakup 90–95% dari seluruh kasus diabetes, ditandai oleh spektrum gangguan mulai dari dominasi resistensi insulin disertai defisiensi insulin relatif hingga defek sekresi insulin progresif nonautoimun yang disertai resistensi insulin [2], [3]. Kategori ketiga adalah diabetes melitus gestasional (DMG), yakni intoleransi glukosa yang pertama kali terdiagnosis pada trimester kedua atau ketiga kehamilan dan tidak termasuk diabetes yang sudah nyata sebelum kehamilan [2], [3]. Kategori keempat mencakup tipe spesifik lain akibat penyebab sekunder, seperti sindrom diabetes monogenik (diabetes neonatal dan *maturity-onset diabetes of the young* atau MODY), penyakit eksokrin pankreas (fibrosis kistik dan pankreatitis), serta diabetes yang diinduksi obat atau zat kimia seperti glukokortikoid dan terapi antiretroviral [2], [3].

Penegakan diagnosis klinis diabetes melitus pada individu dewasa tidak hamil mengikuti kriteria laboratorium enzimatik plasma darah vena yang ditetapkan oleh ADA dan PERKENI [2], [3]. Diagnosis DM dinyatakan tegak apabila memenuhi salah satu dari empat kriteria berikut [2], [3]:

- Kadar HbA1c $\ge 6,5\%$ ($\ge 48\text{ mmol/mol}$) menggunakan metode pemeriksaan yang tersertifikasi oleh *National Glycohemoglobin Standardization Program* (NGSP) dan terstandardisasi terhadap *assay* *Diabetes Control and Complications Trial* (DCCT).
- Kadar glukosa darah puasa (GDP) $\ge 126\text{ mg/dL}$ ($\ge 7,0\text{ mmol/L}$), dengan ketentuan puasa berarti tidak ada asupan kalori selama minimal 8 jam.
- Kadar glukosa plasma 2 jam pasca-Tes Toleransi Glukosa Oral (TTGO) dengan beban glukosa standar sebesar 75 gram glukosa anhidrat yang dilarutkan dalam air mencapai $\ge 200\text{ mg/dL}$ ($\ge 11,1\text{ mmol/L}$) sesuai protokol *World Health Organization* (WHO).
- Kadar glukosa darah sewaktu (GDS) $\ge 200\text{ mg/dL}$ ($\ge 11,1\text{ mmol/L}$) pada pasien yang disertai keluhan klasik hiperglikemia (poliuria, polidipsia, polifagia, dan penurunan berat badan tanpa sebab yang jelas) atau krisis hiperglikemia.

Tanpa adanya hiperglikemia yang jelas secara klinis, konfirmasi diagnosis memerlukan pengulangan pemeriksaan yang sama atau hasil abnormal pada dua uji yang berbeda [3]. Selain ambang diagnosis DM, kedua pedoman juga mendefinisikan kondisi pradiabetes sebagai fase transisi risiko tinggi, yaitu glukosa darah puasa terganggu pada rentang $100\text{–}125\text{ mg/dL}$, toleransi glukosa terganggu pada glukosa plasma 2 jam pasca-TTGO $140\text{–}199\text{ mg/dL}$, atau HbA1c $5,7\text{–}6,4\%$ [2], [3]. ADA menegaskan bahwa pengujian glukosa plasma 2 jam pasca-TTGO 75 gram memiliki sensitivitas yang lebih tinggi dibandingkan GDP maupun HbA1c dalam mendeteksi kasus pradiabetes dan diabetes [3].

Faktor risiko utama DMT2 terbagi menjadi faktor yang tidak dapat dimodifikasi dan faktor yang dapat dimodifikasi [2], [3]. Faktor risiko yang tidak dapat dimodifikasi meliputi pertambahan usia (skrining umum dianjurkan mulai usia $\ge 35$ tahun menurut ADA dan $> 40$ tahun dalam panduan pencegahan primer PERKENI), riwayat keluarga diabetes pada kerabat tingkat pertama, ras atau etnik berisiko tinggi termasuk penduduk asli Amerika, riwayat diabetes melitus gestasional atau melahirkan bayi dengan berat $> 4.000$ gram, serta riwayat berat badan lahir rendah $< 2,5\text{ kg}$ [2], [3]. Sementara itu, faktor risiko yang dapat dimodifikasi mencakup kelebihan berat badan dan obesitas ($\text{IMT} \ge 25\text{ kg/m}^2$ secara umum atau $\ge 23\text{ kg/m}^2$ pada populasi keturunan Asia), kurangnya aktivitas fisik, hipertensi (tekanan darah $\ge 130/80\text{ mmHg}$ menurut ADA atau $> 140/90\text{ mmHg}$ menurut PERKENI), dislipidemia ($\text{HDL} < 35\text{ mg/dL}$ dan/atau trigliserida $> 250\text{ mg/dL}$), serta pola makan tidak sehat tinggi gula dan rendah serat [2], [3].

### 2.5 Dataset *Pima Indians Diabetes*

Dataset *Pima Indians Diabetes* (PID) berasal dari studi kohort longitudinal yang dilaksanakan sejak tahun 1965 oleh *National Institute of Diabetes and Digestive and Kidney Diseases* (NIDDK) terhadap komunitas suku Pima Indian di wilayah dekat Phoenix, Arizona, Amerika Serikat [4]. Populasi tersebut diteliti secara berkelanjutan karena memiliki tingkat insidensi dan prevalensi diabetes melitus yang sangat tinggi, yakni tercatat mencapai 19 kali lebih besar dibandingkan populasi di Rochester, Minnesota [4]. Dalam protokol pengumpulan data NIDDK, setiap penduduk komunitas berusia di atas 5 tahun diminta menjalani pemeriksaan medis terstandar setiap dua tahun sekali, termasuk pelaksanaan TTGO 75 gram yang mengacu pada kriteria diagnosis WHO berupa kadar glukosa plasma 2 jam pascabeban $\ge 200\text{ mg/dL}$ ($11,1\text{ mmol/L}$) [4].

Pada penelitian induk oleh Smith et al. [4], seleksi data dari arsip pemeriksaan NIDDK dilakukan secara ketat berdasarkan empat kriteria inklusi dan eksklusi. Pertama, subjek merupakan perempuan. Kedua, subjek berusia minimal 21 tahun pada saat pemeriksaan indeks (*index examination*) yang dijadikan titik pengamatan model. Ketiga, hanya satu pemeriksaan indeks non-diabetik yang dipilih per subjek yang memenuhi salah satu dari dua kondisi luaran: terdiagnosis diabetes dalam kurun waktu lima tahun setelah pemeriksaan indeks, atau hasil TTGO yang dilakukan lima tahun atau lebih setelah pemeriksaan indeks tetap menunjukkan status bebas diabetes. Keempat, apabila diabetes muncul dalam waktu kurang dari satu tahun sejak pemeriksaan indeks, data pemeriksaan tersebut dikeluarkan untuk mencegah model hanya mempelajari kasus yang terlalu mudah diprediksi; sekitar 75% dari kasus yang dikecualikan tersebut terdiagnosis dalam enam bulan [4].

Hasil seleksi tersebut menghasilkan tepat 768 baris observasi dengan 8 fitur input klinis-demografis dan 1 variabel target biner `Outcome` [4], [7], [8]. Variabel `Outcome` bernilai `0` apabila subjek tetap bebas diabetes setidaknya lima tahun setelah pemeriksaan indeks dan bernilai `1` apabila subjek terdiagnosis diabetes dalam rentang satu hingga lima tahun pascapemeriksaan indeks [4]. Distribusi kelas pada keseluruhan 768 sampel menunjukkan ketidakseimbangan moderat, yaitu 500 observasi (65,1%) berada pada kelas negatif (`0` = Tidak Diabetes) dan 268 observasi (34,9%) berada pada kelas positif (`1` = Diabetes) [5], [7], [8].

Karakteristik teknis yang menonjol pada dataset ini adalah keberadaan nilai kosong (*blank*/*unknown*) yang tercatat sejak publikasi induknya [4]. Pada Tabel 1 dan Tabel 2 laporan Smith et al. [4], lima atribut medis—meliputi glukosa plasma 2 jam (`Glucose`), tekanan darah diastolik (`BloodPressure`), ketebalan lipatan kulit trisep (`SkinThickness`), insulin serum 2 jam (`Insulin`), dan indeks massa tubuh (`BMI`)—memiliki kategori nilai *blank* untuk pengukuran yang tidak tersedia [4]. Ketika dataset tersebut dikonversi menjadi format tabel numerik pada repositori UCI dan Kaggle, entri yang tidak tercatat tersebut direpresentasikan dengan angka `0` [7], [8]. Secara fisiologis, nilai `0` pada kelima atribut biologis tersebut tidak mungkin terjadi pada subjek hidup sehingga angka `0` berfungsi sebagai *hidden missing value* yang perlu diimputasi menggunakan statistik representatif seperti median tanpa membuang baris agar jumlah sampel yang terbatas tetap terjaga [7], [8].

### 2.6 Kajian dan Justifikasi Ilmiah Fitur Input

Setiap fitur pada dataset *Pima Indians Diabetes* dipilih dalam studi NIDDK berdasarkan bukti epidemiologis bahwa kedelapan variabel tersebut merupakan faktor risiko signifikan bagi timbulnya diabetes melitus pada populasi Pima maupun populasi umum [4]. Penjelasan mengenai satuan, mekanisme patofisiologis, dan dasar rujukan ilmiah dari masing-masing fitur input disajikan pada Tabel 2.1.

**Tabel 2.1 Kajian dan Justifikasi Ilmiah Kedelapan Fitur Input Dataset *Pima Indians Diabetes***

| No | Nama Fitur | Deskripsi & Satuan | Mekanisme Klinis Terkait Risiko Diabetes Melitus | Rujukan Ilmiah |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `Pregnancies` | Frekuensi kehamilan yang pernah dialami subjek (kali; rentang 0–17) | Kehamilan memicu perubahan endokrin dan metabolik melalui hormon plasenta (seperti progesteron dan hormon pertumbuhan) serta sekresi sitokin/adipokin (TNF-$\alpha$, leptin, adiponektin, dan IL-6) yang menurunkan sensitivitas insulin dan mendorong redistribusi lemak tubuh. Studi Musa et al. [9] pada 397 perempuan menunjukkan prevalensi DMT2 meningkat seiring paritas dari 18,2% (nulipara) menjadi 38,8% pada paritas $> 5$ ($p = 0,003$), dengan risiko terajustasi signifikan (AOR = 1,11; $p = 0,017$; dan pada usia $< 50$ tahun paritas $> 5$ mencapai AOR = 4,63; $p = 0,006$). Riwayat DMG dan makrosomia juga merupakan prediktor kuat progresi menuju DMT2. | [2], [3], [8]–[10] |
| 2 | `Glucose` | Konsentrasi glukosa plasma 2 jam pasca-TTGO 75 gram ($\text{mg/dL}$; rentang 0–199, nilai `0` tidak valid) | Menggambarkan kapabilitas jaringan perifer (otot rangka, hati, dan jaringan adiposa) merespons insulin untuk membersihkan lonjakan glukosa darah setelah beban glukosa oral standar 75 gram. Penurunan responsivitas insulin dan gangguan sekresi insulin pascabeban menyebabkan hiperglikemia persisten. Ambang $\ge 200\text{ mg/dL}$ merupakan kriteria diagnostik DM dan $140\text{–}199\text{ mg/dL}$ menandai toleransi glukosa terganggu; pengujian 2-h PG juga lebih sensitif dibanding GDP dan HbA1c. Pada pemodelan klasifikasi, `Glucose` konsisten menjadi prediktor terkuat (skor kepentingan 100,00 dan *root node* pohon klasifikasi). | [2]–[4], [7], [8] |
| 3 | `BloodPressure` | Tekanan darah diastolik ($\text{mmHg}$; rentang 0–122, nilai `0` tidak valid) | Mencerminkan resistensi vaskular perifer saat fase relaksasi jantung. Tekanan darah tinggi berkaitan dengan disfungsi endotel, penurunan perfusi mikrovaskular otot rangka, dan peningkatan resistensi insulin sebagai komponen sindrom metabolik. Tekanan darah diastolik di atas batas normal $80\text{ mmHg}$ dikaitkan dengan penurunan sensitivitas sel terhadap insulin dan gangguan regulasi glukosa darah, sehingga hipertensi ditetapkan sebagai kriteria skrining wajib pada pedoman klinis ($\ge 130/80\text{ mmHg}$ pada ADA dan $> 140/90\text{ mmHg}$ pada PERKENI). | [2], [3], [10] |
| 4 | `SkinThickness` | Ketebalan lipatan kulit otot trisep ($\text{mm}$; rentang 0–99, nilai `0` tidak valid) | Indikator antropometri noninvasif untuk mengestimasi timbunan lemak subkutan perifer (sekitar separuh lemak tubuh tersimpan di bawah kulit). Kelebihan lemak subkutan meningkatkan pelepasan asam lemak bebas dan adipokin proinflamasi pengganggu sinyal insulin serta menurunkan densitas kapiler dan aliran darah subkutan yang menghambat kinetika absorpsi insulin. Studi Larasati et al. [11] membuktikan korelasi positif antara lipatan kulit trisep dan dosis insulin harian total pasien DMT2 ($r = 0,325; p = 0,018$). Studi Guerra Valencia et al. [12] pada 908 subjek juga mencatat median lipatan kulit trisep kelompok resistensi insulin jauh lebih tinggi (perempuan 38,93 mm berbanding 25,07 mm; $p < 0,001$; AUC = 0,72) serta lipatan kulit ekstremitas atas berasosiasi kuat dengan resistensi insulin (*adjusted* OR = 4,25; $p = 0,001$). | [10]–[12] |
| 5 | `Insulin` | Kadar insulin serum 2 jam pasca-TTGO ($\mu\text{U/mL}$; rentang 0–846, nilai `0` tidak valid) | Mengukur respons sekresi insulin oleh sel beta pankreas dua jam setelah stimulus glukosa oral. Pada fase awal patogenesis DMT2, resistensi insulin jaringan target mendorong sel beta melakukan kompensasi berupa hiperinsulinemia sehingga kadar insulin tampak normal atau meningkat namun tetap gagal menormalkan glukosa darah; seiring progresivitas penyakit terjadi defisiensi insulin relatif akibat kegagalan kompensasi sel beta. `Insulin` juga tercatat berkorelasi positif dengan glukosa darah dan menempati lima besar fitur paling informatif dalam klasifikasi DMT2 (skor kepentingan 42,80). | [2], [3], [7] |
| 6 | `BMI` | Indeks Massa Tubuh: $\text{berat (kg)} / \text{tinggi (m)}^2$ ($\text{kg/m}^2$; rentang 0–67,1, nilai `0` tidak valid) | Merepresentasikan derajat adipositas tubuh total. Obesitas memicu penumpukan lemak viseral dan ektopik (termasuk pada hati dan pankreas) yang meningkatkan mediator inflamasi sistemik, asam lemak bebas, serta leptin sehingga menurunkan sensitivitas reseptor insulin dan merusak fungsi sel beta. Guerra Valencia et al. [12] melaporkan perbedaan BMI signifikan antara kelompok resistensi insulin dan non-resistensi insulin ($p < 0,001$; median perempuan 31,77 berbanding $25,73\text{ kg/m}^2$; laki-laki 29,63 berbanding $24,73\text{ kg/m}^2$). Pedoman klinis menetapkan $\text{IMT} \ge 23\text{ kg/m}^2$ (populasi Asia) atau $\ge 25\text{ kg/m}^2$ (umum) sebagai ambang skrining risiko DMT2, dan `BMI` menempati peringkat kedua fitur paling penting (skor 59,98). | [2], [3], [7], [8], [10], [12] |
| 7 | `DiabetesPedigreeFunction` | Indeks silsilah risiko genetik diabetes keluarga (skor kontinu; rentang 0,078–2,42) | Diformulasikan oleh Smith et al. [4] melalui pembobotan proporsi gen yang dibagi ($0,500$ untuk orang tua/saudara kandung; $0,250$ untuk kakek-nenek/paman/bibi/saudara tiri; $0,125$ untuk sepupu pertama/paman-bibi tiri) serta usia saat diagnosis atau pemeriksaan bebas DM terakhir untuk menyintesis beban genetik keluarga. Secara epidemiologis, riwayat keluarga DM meningkatkan risiko DMT2 secara signifikan dengan AOR = 3,26 (95% CI: 1,98–5,38; $p < 0,001$) serta melibatkan lebih dari 250 lokus kerentanan genetik. Fitur ini juga signifikan pada pemodelan statistik multivariabel ($p < 0,01$). | [2]–[4], [8], [9] |
| 8 | `Age` | Usia subjek saat pemeriksaan indeks (tahun; rentang 21–81) | Penuaan menurunkan sensitivitas sel beta pankreas terhadap inkretin, mengganggu sekresi insulin pascaprandial, mengurangi massa otot rangka sebesar 30–40% yang digantikan oleh jaringan adiposa sentral, serta menurunkan kadar hormon protektif $17\beta$-estradiol pada perempuan pascamenopause. Musa et al. [9] melaporkan peningkatan usia menaikkan risiko DMT2 sebesar AOR = 1,04 per tahun (95% CI: 1,02–1,06; $p < 0,001$). Pedoman klinis merekomendasikan skrining dimulai pada usia $\ge 35$ tahun (ADA) atau $> 40$ tahun (PERKENI), dan `Age` menduduki peringkat ketiga fitur terpenting (skor 56,04) dalam pemodelan klasifikasi. | [2], [3], [7]–[10] |

Kedelapan fitur input pada Tabel 2.1 membentuk representasi klinis yang saling melengkapi karena mencakup dua dimensi utama patogenesis diabetes melitus tipe 2, yaitu faktor kerentanan intrinsik dan faktor disfungsi metabolik-antropometrik. Dimensi kerentanan intrinsik direpresentasikan oleh `Age`, `DiabetesPedigreeFunction`, dan `Pregnancies` yang menggambarkan penurunan kapasitas metabolik seiring pertambahan usia, beban predisposisi genetik keluarga, serta stres metabolik berulang akibat kehamilan [4], [9]. Sementara itu, dimensi adipositas dan regulasi glukosa-insulin direpresentasikan oleh `BMI`, `SkinThickness`, `BloodPressure`, `Glucose`, dan `Insulin` yang menangkap spektrum perubahan mulai dari akumulasi lemak tubuh dan perifer, resistensi vaskular, hiperinsulinemia kompensatorik, hingga hiperglikemia pascapembebanan glukosa [2], [3], [11], [12].

Keterkaitan antarfitur tersebut juga terbukti secara kuantitatif pada analisis eksploratori dataset *Pima Indians Diabetes* terdahulu. Joshi dan Dhakal [8] menemukan korelasi berpasangan yang kuat antara `Pregnancies` dan `Age` ($r = 0,59$) serta antara `BMI` dan `SkinThickness` ($r = 0,54$), yang selaras secara biologis karena akumulasi jumlah kehamilan beriringan dengan usia dan ketebalan lemak subkutan sejalan dengan indeks massa tubuh. Selain itu, pengujian peringkat kepentingan fitur oleh Chang et al. [7] menunjukkan bahwa `Glucose` (100,00), `BMI` (59,98), `Age` (56,04), `Insulin` (42,80), dan `SkinThickness` (29,91) memberikan daya pisah utama, sedangkan `Pregnancies` dan `DiabetesPedigreeFunction` berperan signifikan ketika interaksi nonlinear dan multivariabel ikut diperhitungkan sebagaimana ditunjukkan pada pemodelan regresi berinteraksi [8].

### 2.7 Penelitian Terdahulu

Berbagai penelitian telah mengeksplorasi pemodelan klasifikasi risiko diabetes melitus menggunakan dataset *Pima Indians Diabetes* dengan pendekatan pembelajaran mesin maupun jaringan saraf tiruan. Rangkuman hasil dari enam penelitian terdahulu yang menjadi rujukan utama proyek ini disajikan pada Tabel 2.2.

**Tabel 2.2 Ringkasan Penelitian Terdahulu Terkait Klasifikasi Diabetes pada Dataset *Pima Indians Diabetes***

| No | Peneliti & Tahun | Dataset & Pembagian Data | Metode / Konfigurasi | Hasil Evaluasi Utama |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Smith et al. (1988) [4] | *Pima Indians Diabetes* (768 kasus: 576 data latih, 192 data uji; diskritisasi kategori termasuk kategori *blank*) | Algoritma pembelajaran awal ADAP (*adaptive perceptron-like analog*, 100.000 *association units*, *threshold* koneksi $= 4$, nilai batas diskriminasi $= 0,448$) | Titik potong silang (*crossover point*) kurva ROC menghasilkan **Sensitivitas = 76%** dan **Spesifisitas = 76%**. |
| 2 | Naz dan Ahuja (2020) [6] | *Pima Indians Diabetes* (768 baris: 500 non-diabetes, 268 diabetes; pembagian 80:20 dan *shuffled sampling* pada RapidMiner Studio 9.2.000) | Perbandingan *Decision Tree* (DT, *Information Gain*), *Naive Bayes* (NB), *Artificial Neural Network* (ANN: 2 *hidden layer*, 500 siklus latih, $\eta = 0,1$), dan *Deep Learning* (DL: arsitektur 8-50-50-2, aktivasi *Rectifier*, keluaran *Softmax*, regularisasi $L_1 = 10^{-5}$) | **DL** mencatat kinerja tertinggi dengan **Akurasi = 98,07%**, Presisi = 95,22%, Recall = 98,46%, F-Measure = 96,81%, Spesifisitas = 99,29%, Sensitivitas = 95,52%; diikuti **DT** (Akurasi = 96,62%, F-Measure = 94,72%), **ANN** (Akurasi = 90,34%, F-Measure = 85,98%), dan **NB** (Akurasi = 76,33%, F-Measure = 61,67%). |
| 3 | Bukhari et al. (2021) [5] | *Pima Indians Diabetes* (768 baris: 500 non-diabetes, 268 diabetes; pembagian 70% latih [$\approx 537$], 15% validasi [$\approx 115$], 15% uji [$\approx 115$]) | *Artificial Backpropagation Scaled Conjugate Gradient Neural Network* (ABP-SCGNN) dengan 1 *hidden layer* (uji 5–50 neuron, optimal 20 neuron; aktivasi Sigmoid; 5.000 *epoch*; $\eta = 0,25$; momentum $= 0,5$), dibandingkan dengan *Multilayer Perceptron* (MLP) dan *Bayesian Regularized* | **ABP-SCGNN** dengan 20 neuron mencapai akurasi validasi **92,708%** (dilaporkan sebesar **93%** pada ringkasan dan teks utama) dan MSE validasi **$2,190 \times 10^{-3}$** (serta akurasi validasi 93,34% dan MSE $2,054 \times 10^{-3}$ pada 40 neuron), mengungguli **MLP** (91,9% pada 20 neuron) dan **Bayesian Regularized** (76,5% pada 20 neuron). |
| 4 | Wijaya et al. (2021) [10] | *Pima Indians Diabetes* dari UCI (dalam naskah tercatat 774 rekaman; fitur dibulatkan ke *integer* dan dikonversi ke representasi biner) | Perbandingan *Deep Belief Network* (DBN: tumpukan RBM *unsupervised* yang dievaluasi dengan fungsi *Backpropagation* 4 kelas) dan *NeuroEvolution of Augmenting Topologies* (NEAT: 10 individu, maks. 50 *epoch*, 50 iterasi evolusi, fungsi *fitness* MLP) | **NEAT** memperoleh akurasi maksimum **74,53%** dan rata-rata **71,98%** (10 kali pengujian), sedangkan **DBN** murni hanya memperoleh akurasi maksimum **34,82%** dan rata-rata **22,62%** (20 kali evaluasi) sehingga hanya sesuai sebagai inisialisasi bobot awal bagi *Backpropagation*. |
| 5 | Joshi dan Dhakal (2021) [8] | *Pima Indians Diabetes* (768 baris: 268 diabetes [34,9%]; imputasi median untuk nilai `0` di 5 kolom medis) | Regresi Logistik dengan seleksi subset terbaik dan suku interaksi (validasi silang 8-*fold*) serta *Classification Tree* (pembagian 75:25 = 576 latih : 192 uji, pemangkasan menjadi 6 dan 10 *terminal node*) | **Regresi Logistik Model 6** (dengan 4 suku interaksi) mencapai akurasi prediksi **78,26%** (*CV error* 22,86%; Model 3 dengan lima prediktor utama 77,73% dan Model 2 penuh delapan fitur 74,48%); **Classification Tree** penuh (13 *node*) mencapai **73,96%** dan meningkat menjadi **74,48%** setelah pemangkasan ke 6 dan 10 *node*. |
| 6 | Chang et al. (2022) [7] | *Pima Indians Diabetes* dari Kaggle (768 baris: 500 non-diabetes, 268 diabetes; imputasi median untuk nilai `0` di 5 atribut; tanpa *scaling*; pembagian 70:30 = 538 latih : 230 uji) | Perbandingan *J48 Decision Tree*, *Random Forest*, dan *Naïve Bayes* pada seluruh 8 fitur, subset 3 fitur (`Glucose`, `BMI`, `Age`), dan subset 5 fitur menggunakan PCA, *k-means*, dan peringkat kepentingan fitur | Pada seluruh 8 fitur, **Random Forest** unggul dengan **Akurasi = 79,57%**, Presisi = 89,40%, Sensitivitas = 81,33%, Spesifisitas = 75,00%, *F-score* = 85,17%, dan AUC = 86,24% (diikuti *Naïve Bayes* 78,67% dan J48 74,78%); pada subset 3 fitur, **Naïve Bayes** mencapai **Akurasi = 79,13%** dan AUC = 86,15%. |

Berdasarkan perbandingan pada Tabel 2.2, masih terdapat sejumlah celah metodologis dan implementasi yang belum terjawab secara tuntas dalam studi terdahulu. Penelitian awal oleh Smith et al. [4] serta studi neuroevolusi dan model generatif tanpa pengawasan oleh Wijaya et al. [10] belum mencapai performa klasifikasi yang tinggi (sensitivitas dan spesifisitas 76% pada ADAP, 74,53% pada NEAT, dan 34,82% pada DBN murni). Studi Joshi dan Dhakal [8] maupun Chang et al. [7] telah menangani *hidden missing value* bernilai `0` pada lima kolom medis menggunakan imputasi median, namun keduanya tidak menguji model jaringan saraf tiruan dengan standardisasi fitur dan masih menghasilkan akurasi puncak di kisaran 78,26%–79,57%. Di sisi lain, studi berbasis jaringan saraf dengan akurasi tinggi seperti Bukhari et al. [5] (93% dengan ABP-SCGNN) hanya melaporkan akurasi dan MSE tanpa memaparkan *Precision*, *Recall*, *F1-Score*, serta penanganan eksplisit terhadap *hidden missing value* maupun *outlier*, sedangkan Naz dan Ahuja [6] (98,07% dengan DL) menggunakan *shuffled sampling* di RapidMiner tanpa menjabarkan protokol pencegahan *data leakage* saat transformasi data dan belum mewujudkan model ke dalam antarmuka pengguna. Oleh karena itu, proyek ini memosisikan diri untuk menjembatani kesenjangan tersebut dengan membangun alur prapemrosesan data klinis yang ketat dan bebas *data leakage*—mencakup konversi nilai `0` pada lima kolom medis menjadi `NaN`, *stratified split* 80:20, diikuti imputasi median, pembatasan *outlier* dengan IQR *capping* eksak, dan `StandardScaler` berbasis data latih—yang dipadukan dengan eksperimen variasi arsitektur BPNN, evaluasi metrik klasifikasi yang lengkap termasuk *Recall* dan *F1-Score*, serta integrasi model terbaik ke dalam aplikasi web purwarupa skrining berbasis Streamlit.

---

## BAB III
## METODOLOGI PROYEK

### 3.1 Tahapan Penelitian dan Alur Kerja Proyek

Pelaksanaan proyek klasifikasi risiko penyakit diabetes melitus ini dirancang mengikuti siklus kerja *Data Science* yang terstruktur dan reproduksibel, dimulai dari pemahaman data mentah hingga integrasi model ke antarmuka pengguna berbasis web. Secara berurutan, alur *end-to-end* proyek ini mencakup tahap *Data Understanding*, penandaan *hidden missing value* (`0` $\rightarrow$ `NaN` pada lima kolom medis), *Stratified Train-Test Split* 80:20 (`random_state = 42`), estimasi parameter pembersihan (median imputasi dan batas IQR eksak dari nilai non-`NaN`) khusus pada `X_train`, transformasi skala menggunakan `StandardScaler` yang di-*fit* hanya pada `X_train`, pelatihan serta evaluasi tiga skenario BPNN, hingga integrasi model terbaik ke purwarupa Streamlit. Prinsip metodologis utama pada keseluruhan alur tersebut adalah pemisahan himpunan data sebelum estimasi parameter statistik apa pun sehingga data uji tidak memengaruhi proses imputasi, pembatasan pencilan, maupun penyamaan skala fitur. Rincian tahapan beserta titik pengendalian *data leakage* disajikan pada **Tabel 3.1**.

**Tabel 3.1 Tahapan Alur Kerja Proyek dan Titik Pengendalian *Data Leakage***

| Tahap | Proses Utama | Masukan | Keluaran / Artefak | Pengendalian *Data Leakage* |
| :---: | :--- | :--- | :--- | :--- |
| 1 | *Data Understanding* & Pemeriksaan Duplikat | `diabetes.csv` (`768 × 9`) | `statistik_deskriptif_sebelum.csv`, `boxplot_sebelum.png` | Hanya inspeksi deskriptif tanpa transformasi fitur |
| 2 | Konversi *Hidden Missing Value* (`0` $\rightarrow$ `NaN`) | Dataset mentah 768 baris | Data tertanda `NaN` pada 5 kolom medis | Transformasi deterministik per sel tanpa agregasi |
| 3 | *Stratified Train-Test Split* (80:20) | Matriks fitur `X` dan target `y` | `X_train_nan` (`614 × 8`), `X_test_nan` (`154 × 8`) | Pemisahan sebelum estimasi median, kuartil, dan skala |
| 4 | Imputasi Median 5 Kolom Medis | `X_train_nan`, `X_test_nan` | `median_pengisi_missing.csv`, data terimputasi | Median dihitung eksklusif dari `X_train_nan` non-`NaN` |
| 5 | Penanganan *Outlier* dengan IQR *Capping* | `X_train_nan`, data terimputasi | `ringkasan_outlier_iqr.csv`, `X_train_clean_unscaled.csv`, `X_test_clean_unscaled.csv` | Kuartil $Q_1, Q_3$ dihitung eksklusif dari `X_train_nan` non-`NaN` |
| 6 | Standardisasi Fitur (`StandardScaler`) | `X_train_clean`, `X_test_clean` | `X_train.csv`, `X_test.csv`, `scaler.joblib`, `preprocess_config.json` | Metode `.fit()` hanya pada `X_train_clean` (`614` sampel) |
| 7 | Pelatihan & Evaluasi 3 Skenario BPNN | `X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv` | `hasil_evaluasi_3_skenario.csv`, 4 grafik evaluasi, `best_bpnn_model.joblib`, `model_metadata.json` | Evaluasi akhir satu kali pada `X_test.csv` yang terisolasi |
| 8 | Integrasi Aplikasi Web Streamlit | `app.py` + artefak preprocessing & model | Antarmuka skrining interaktif lokal | Input tunggal melewati median, *capping*, dan *scaler* latih |

### 3.2 Lingkungan Pengembangan dan Alat

Implementasi seluruh tahapan prapemrosesan data, pelatihan model BPNN, serta pembangunan aplikasi antarmuka web dilakukan menggunakan bahasa pemrograman Python versi `3.12.10` pada sistem operasi Windows dengan penetapan *random seed* deterministik (`random_state = 42`, `PYTHONHASHSEED = 42`) agar setiap eksperimen dapat direproduksi secara identik. Pengolahan tabel numerik dan manipulasi matriks memanfaatkan pustaka `pandas` (`3.1.1`) dan `numpy` (`2.5.4`), sedangkan visualisasi distribusi data serta grafik evaluasi kinerja model beresolusi tinggi (`300 dpi`) dibangun dengan `matplotlib` (`3.11.2`) dalam gaya monokrom kontras tinggi agar tetap terbaca jelas pada cetakan hitam-putih.

Tahapan prapemrosesan dan pemodelan pembelajaran mesin mengandalkan pustaka `scikit-learn` (`1.9.1`) bersama `joblib` (`1.6.0`) untuk serialisasi objek model dan *scaler*. Pemilihan `MLPClassifier` dari modul `sklearn.neural_network` didasarkan pada pertimbangan stabilitas komputasi pada Python 3.12 serta keselarasan penuh terhadap formulasi matematis BPNN pada Subbab 2.3: jaringan menggunakan aktivasi *Rectified Linear Unit* (`relu`) di setiap *hidden layer*, secara otomatis menetapkan fungsi aktivasi keluaran `logistic` (Sigmoid) untuk klasifikasi biner, mengoptimalkan fungsi kerugian *Binary Cross-Entropy* (`log_loss`), dan mendukung pembobotan sampel kelas melalui argumen `sample_weight` pada `.fit()`. Pada sisi antarmuka pengguna, purwarupa skrining dirancang menggunakan kerangka kerja web `streamlit` dengan daftar dependensi terdokumentasi di `3_Web_App/requirements.txt`.

### 3.3 Desain Prapemrosesan Data Bebas *Data Leakage*

Alur prapemrosesan pada proyek ini dibangun dengan urutan *split-first* di dalam berkas `1_Preprocessing/Preprocessing_Diabetes.ipynb` untuk menjamin tidak ada informasi distribusi data uji yang bocor ke proses pelatihan. Pada tahap awal, kolom `Pregnancies` dan variabel target `Outcome` dipertahankan apa adanya karena nilai `0` pada kedua variabel tersebut sah secara klinis (nulipara dan status non-diabetes). Sebaliknya, nilai `0` pada lima kolom pengukuran biologis (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI`) dikonversi terlebih dahulu menjadi `np.nan` sebagai penanda *hidden missing value* [4], [7], [8]. Mengingat konversi tersebut hanya memeriksa nilai sel secara individual tanpa menghitung statistik agregat apa pun, pelaksanaannya sebelum pemisahan data tidak menimbulkan *data leakage*.

Setelah seluruh nilai kosong tersembunyi ditandai, dataset dibagi menggunakan `train_test_split` dengan rasio 80:20 (`test_size = 0.20`), `random_state = 42`, dan opsi `stratify = y` guna mempertahankan rasio kelas sekitar $65{,}1\% : 34{,}9\%$ pada himpunan latih (`614` sampel) maupun himpunan uji (`154` sampel). Seluruh estimasi statistik pembersihan kemudian hanya dihitung pada data latih: pertama, nilai median masing-masing dari kelima kolom medis dihitung dari entri `X_train` yang valid (non-`NaN`) lalu digunakan untuk mengisi `NaN` pada `X_train` maupun `X_test`. Pemilihan imputasi median tanpa menghapus baris merujuk pada sifat distribusi fitur medis yang miring (*skewed*) serta kebutuhan mempertahankan seluruh 768 observasi [7], [8].

Untuk menangani nilai ekstrem (*outlier*) tanpa menghapus baris data [7], diterapkan metode *Interquartile Range* (IQR) *capping* (*winsorizing*). Nilai kuartil pertama ($Q_1$) dan kuartil ketiga ($Q_3$) dihitung secara eksklusif dari subset `X_train` **sebelum imputasi** (yakni dari nilai valid non-`NaN`) menggunakan nilai pecahan eksak tanpa pembulatan `ceil` atau `floor`. Penghitungan kuartil sebelum imputasi sangat krusial, khususnya pada atribut `Insulin` dan `SkinThickness` yang masing-masing memuat `374` dan `227` nilai nol tersembunyi; apabila IQR dihitung sesudah imputasi, ratusan nilai median yang identik akan menyempitkan rentang kuartil secara artifisial sehingga mayoritas observasi normal keliru ditandai sebagai *outlier*. Batas bawah dan batas atas IQR eksak dirumuskan sebagai:

$$\text{IQR} = Q_3 - Q_1$$

$$B_{\text{bawah}} = Q_1 - 1,5 \times \text{IQR}, \qquad B_{\text{atas}} = Q_3 + 1,5 \times \text{IQR}$$

Setiap nilai di luar interval $[B_{\text{bawah}}, B_{\text{atas}}]$ pada `X_train` maupun `X_test` dipotong (*clipped*) tepat ke nilai batasnya menggunakan `.clip(lower=B_bawah, upper=B_atas)`. Tahap terakhir prapemrosesan adalah standardisasi kedelapan fitur menggunakan `StandardScaler` yang hanya di-*fit* pada `X_train` bersih untuk memperoleh rata-rata latih $\mu_{\text{train}}$ dan simpangan baku latih $\sigma_{\text{train}}$ per fitur:

$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

Transformasi tersebut menghasilkan fitur latih dengan rata-rata nol dan variansi satuan agar proses optimasi gradien BPNN konvergen secara stabil, sementara `X_test` ditransformasikan memakai $\mu_{\text{train}}$ dan $\sigma_{\text{train}}$ yang sama. Parameter hasil *fitting* disimpan ke `scaler.joblib`, sedangkan urutan fitur (`feature_order`), median latih (`train_medians`), batas IQR eksak (`iqr_bounds`), dan metadata pemisahan (`split_info`) disimpan terstruktur dalam `preprocess_config.json`.

### 3.4 Rancangan Skenario Eksperimen BPNN

Pemodelan klasifikasi diimplementasikan pada berkas `2_Modeling_BPNN/train_bpnn.py` dan `2_Modeling_BPNN/Modeling_BPNN.ipynb` dengan memuat langsung `X_train.csv` (`614 × 8`) dan `X_test.csv` (`154 × 8`) tanpa melakukan *scaling* ulang. Seluruh skenario menggunakan arsitektur umpan-maju dengan fungsi aktivasi `relu` pada seluruh *hidden layer*, satu neuron keluaran `logistic` (Sigmoid) yang mengoptimalkan kerugian `log_loss` (*Binary Cross-Entropy*), pengoptimal `adam`, serta ambang keputusan standar `0,50`. Rincian konfigurasi ketiga skenario eksperimen disajikan pada **Tabel 3.2**.

**Tabel 3.2 Rancangan Konfigurasi Tiga Skenario Eksperimen BPNN**

| Parameter Konfigurasi | Skenario 1 (*Baseline*) | Skenario 2 (*Deeper Network*) | Skenario 3 (*Reg L2 + Early Stopping + Balanced*) |
| :--- | :---: | :---: | :---: |
| Arsitektur Jaringan | `8 - 16 - 1` | `8 - 32 - 16 - 1` | `8 - 32 - 16 - 1` |
| `hidden_layer_sizes` | `(16,)` | `(32, 16)` | `(32, 16)` |
| Aktivasi *Hidden* $\rightarrow$ *Output* | `relu` $\rightarrow$ `logistic` | `relu` $\rightarrow$ `logistic` | `relu` $\rightarrow$ `logistic` |
| *Optimizer* & *Loss* | `adam`, `log_loss` | `adam`, `log_loss` | `adam`, `log_loss` |
| `learning_rate_init` ($\eta$) | `0,01` | `0,001` | `0,001` |
| `batch_size` | `32` | `32` | `16` |
| Regularisasi L2 (`alpha`) | `0,0001` | `0,0001` | `0,05` |
| `max_iter` (*Epoch* Maksimum) | `200` | `300` | `300` |
| `early_stopping` | `False` | `False` | `True` (`validation_fraction=0,15`, `n_iter_no_change=20`) |
| Pembobotan Kelas (`sample_weight`) | `None` | `None` | `balanced` (diuji terhadap varian `None`) |
| `random_state` | `42` | `42` | `42` |

Perubahan rancangan dari Skenario 1 menuju Skenario 3 disusun berdasarkan hipotesis bertahap. Skenario 1 berfungsi sebagai garis dasar (*baseline*) dengan satu lapisan tersembunyi berkapasitas `16` neuron dan laju pembelajaran relatif besar (`0,01`). Skenario 2 memperdalam arsitektur menjadi dua lapisan tersembunyi (`32` dan `16` neuron) disertai laju pembelajaran lebih halus (`0,001`) guna menguji apakah penambahan kapasitas representasi mampu menangkap interaksi nonlinear antarindikator klinis pada dataset berukuran 614 sampel latih. Selanjutnya, Skenario 3 mempertahankan kapasitas arsitektur `8-32-16-1` namun menambahkan tiga mekanisme pengendalian generalisasi dan ketidakseimbangan kelas: peningkatan penalti regularisasi $L_2$ (`alpha = 0,05`), penerapan *early stopping* berbasis `15%` data validasi internal (`n_iter_no_change = 20`) untuk menghentikan pelatihan sebelum jaringan menghafal *noise* latih, serta uji ablasi pembobotan kelas `sample_weight = 'balanced'` guna meningkatkan sensitivitas terhadap kelas positif (`Outcome = 1`) yang porsinya hanya `34,85%` pada data latih.

### 3.5 Metrik Evaluasi dan Kriteria Pemilihan Model Terbaik

Evaluasi kinerja ketiga model dilakukan secara komparatif menggunakan *Confusion Matrix* ($TP$, $TN$, $FP$, $FN$), *Accuracy*, *Precision*, *Recall*, dan *F1-Score* berdasarkan persamaan pada Subbab 2.2, dilengkapi dengan metrik kurva *Receiver Operating Characteristic — Area Under Curve* (*ROC-AUC*) untuk mengukur daya pisah probabilistik model lintas ambang keputusan. Pada kasus skrining awal penyakit diabetes melitus, kesalahan *False Negative* ($FN$) berimplikasi jauh lebih kritis daripada *False Positive* ($FP$) karena pasien yang sebenarnya berisiko diabetes tidak memperoleh peringatan dini untuk pemeriksaan konfirmasi [6], [7]. Di samping metrik pada data uji, penelitian ini juga memantau selisih kinerja antara data latih dan data uji (*generalization gap*) berupa $\text{Gap Accuracy} = \text{Accuracy}_{\text{train}} - \text{Accuracy}_{\text{test}}$ serta $\text{Gap F1} = \text{F1}_{\text{train}} - \text{F1}_{\text{test}}$ sebagai indikator kuantitatif ada tidaknya *overfitting*. Oleh sebab itu, kriteria pemilihan model terbaik yang disimpan ke `best_bpnn_model.joblib` tidak hanya bertumpu pada *Accuracy* semata, melainkan memprioritaskan keseimbangan antara *F1-Score* dan *Recall* pada data uji dengan tetap menjaga tingkat *Accuracy* yang kompetitif serta selisih skor latih-uji yang paling rendah.

### 3.6 Perancangan Aplikasi Purwarupa Streamlit

Model BPNN terbaik bersama artefak prapemrosesan diintegrasikan ke dalam aplikasi web interaktif `3_Web_App/app.py` agar delapan parameter klinis masukan pengguna dapat diproses dalam satu alur inferensi yang identik dengan tahap pelatihan. Ketika pengguna mengisi formulir delapan parameter (atau memilih salah satu tombol *preset* profil risiko rendah dan tinggi), aplikasi menyusun vektor input tepat sesuai urutan `feature_order` dalam `preprocess_config.json`. Apabila pengguna memasukkan nilai `0` pada salah satu dari lima kolom medis (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, atau `BMI`) karena hasil pemeriksaan laboratorium belum tersedia, sistem secara otomatis mengimputasi nilai tersebut dengan median data latih (`train_medians`) dan menampilkan pemberitahuan eksplisit mengenai atribut mana saja yang diimputasi, sementara nilai `0` pada `Pregnancies` tetap dipertahankan.

Langkah berikutnya memotong nilai ekstrem masukan menggunakan batas `iqr_bounds` (`lower` dan `upper`) hasil pelatihan sebelum meneruskan vektor bersih ke `scaler.transform()` dari `scaler.joblib`. Vektor terstandardisasi berdimensi `1 × 8` kemudian dievaluasi oleh `best_bpnn_model.joblib` melalui fungsi `predict_proba` untuk menghasilkan probabilitas kelas positif dalam rentang `0%–100%` dan klasifikasi biner pada ambang `0,50`. Hasil ditampilkan dalam bentuk kartu status risiko tinggi atau risiko rendah, bilah kemajuan (*progress bar*), tabel pembanding nilai input pengguna terhadap ambang klinis rujukan PERKENI 2024 dan ADA 2026 [2], [3], status prapemrosesan tiap fitur, identitas tim penyusun pada *sidebar*, serta *disclaimer* medis bahwa sistem hanya berfungsi sebagai purwarupa skrining awal dan bukan pengganti diagnosis dokter.

---

## BAB IV
## HASIL DAN PEMBAHASAN

### 4.1 Hasil *Data Understanding*

Pemeriksaan awal terhadap berkas mentah `diabetes.csv` memastikan dataset memiliki dimensi tepat **768 baris observasi dan 9 kolom** (8 fitur input numerik dan 1 kolom target `Outcome`), dengan **0 nilai `NaN` eksplisit** dan **0 baris duplikat**. Distribusi label kelas pada keseluruhan 768 baris menunjukkan ketidakseimbangan kelas moderat, yakni sebanyak **500 observasi (`65,10%`)** termasuk kelas negatif (`Outcome = 0`, tidak diabetes) dan **268 observasi (`34,90%`)** termasuk kelas positif (`Outcome = 1`, diabetes).

Meskipun tidak ditemukan nilai `NaN` bawaan, inspeksi nilai nol mengungkapkan adanya **652 sel bernilai `0`** yang tersebar pada lima atribut medis yang secara fisiologis tidak mungkin bernilai nol pada manusia hidup. Proporsi nilai nol terbesar terdapat pada `Insulin` sebanyak **374 baris (`48,70%`)** dan `SkinThickness` sebanyak **227 baris (`29,56%`)**, diikuti `BloodPressure` (**35 baris / `4,56%`**), `BMI` (**11 baris / `1,43%`**), serta `Glucose` (**5 baris / `0,65%`**). Sementara itu, kolom `Pregnancies` mencatat **111 observasi bernilai `0` (`14,45%`)** yang valid secara medis sehingga dipertahankan tanpa perubahan. Rekapitulasi jumlah nilai nol dan statistik deskriptif sebelum prapemrosesan dirangkum pada **Tabel 4.1** dan **Tabel 4.2**.

**Tabel 4.1 Rekapitulasi Nilai `0` (*Hidden Missing Value*) Sebelum dan Sesudah Pembersihan Data ($N = 768$)**

| Kolom / Atribut | Jumlah `0` Sebelum | Persentase Sebelum | Jumlah `0` Sesudah | Perlakuan Metodologis |
| :--- | :---: | :---: | :---: | :--- |
| `Pregnancies` | 111 | 14,45% | 111 | Valid (tidak diubah) |
| `Glucose` | 5 | 0,65% | 0 | Ditandai `NaN` $\rightarrow$ imputasi median latih (`117,0`) |
| `BloodPressure` | 35 | 4,56% | 0 | Ditandai `NaN` $\rightarrow$ imputasi median latih (`72,0`) |
| `SkinThickness` | 227 | 29,56% | 0 | Ditandai `NaN` $\rightarrow$ imputasi median latih (`29,0`) |
| `Insulin` | 374 | 48,70% | 0 | Ditandai `NaN` $\rightarrow$ imputasi median latih (`125,0`) |
| `BMI` | 11 | 1,43% | 0 | Ditandai `NaN` $\rightarrow$ imputasi median latih (`32,4`) |
| `DiabetesPedigreeFunction` | 0 | 0,00% | 0 | Tidak terdapat nilai `0` |
| `Age` | 0 | 0,00% | 0 | Tidak terdapat nilai `0` |
| `Outcome` | 500 | 65,10% | 500 | Label target biner utuh (`0` = 500, `1` = 268) |
| **Total 5 Kolom Medis** | **652** | — | **0** | **Bebas *hidden missing value* & 0 `NaN` tersisa** |

**Tabel 4.2 Statistik Deskriptif Dataset *Pima Indians Diabetes* Sebelum Prapemrosesan ($N = 768$)**

| Fitur / Target | *Count* | *Mean* | *Std* | *Min* | 25% ($Q_1$) | 50% (Median) | 75% ($Q_3$) | *Max* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pregnancies` | 768 | 3,845 | 3,370 | 0,000 | 1,000 | 3,000 | 6,000 | 17,000 |
| `Glucose` | 768 | 120,895 | 31,973 | 0,000 | 99,000 | 117,000 | 140,250 | 199,000 |
| `BloodPressure` | 768 | 69,105 | 19,356 | 0,000 | 62,000 | 72,000 | 80,000 | 122,000 |
| `SkinThickness` | 768 | 20,536 | 15,952 | 0,000 | 0,000 | 23,000 | 32,000 | 99,000 |
| `Insulin` | 768 | 79,799 | 115,244 | 0,000 | 0,000 | 30,500 | 127,250 | 846,000 |
| `BMI` | 768 | 31,993 | 7,884 | 0,000 | 27,300 | 32,000 | 36,600 | 67,100 |
| `DiabetesPedigreeFunction` | 768 | 0,472 | 0,331 | 0,078 | 0,244 | 0,372 | 0,626 | 2,420 |
| `Age` | 768 | 33,241 | 11,760 | 21,000 | 24,000 | 29,000 | 41,000 | 81,000 |
| `Outcome` | 768 | 0,349 | 0,477 | 0,000 | 0,000 | 0,000 | 1,000 | 1,000 |

### 4.2 Hasil Prapemrosesan Data (*Split-First*)

Setelah angka `0` pada lima kolom medis ditandai sebagai `np.nan`, pemisahan data terstratifikasi 80:20 (`random_state = 42`, `stratify = y`) menghasilkan **614 baris data latih** (`400` kelas `0` atau `65,15%`, dan `214` kelas `1` atau `34,85%`) serta **154 baris data uji** (`100` kelas `0` atau `64,94%`, dan `54` kelas `1` atau `35,06%`). Keseimbangan proporsi kelas antara keseluruhan data, himpunan latih, dan himpunan uji terjaga pada selisih di bawah 0,25 poin persentase.

Estimasi nilai median imputasi hanya dari observasi non-`NaN` pada `X_train` menghasilkan parameter pengisi yang tercantum pada **Tabel 4.3**. Setelah nilai median tersebut diterapkan pada `X_train` dan `X_test`, seluruh kolom medis terbebas dari nilai `0` maupun `NaN` tanpa mengurangi satu baris observasi pun.

**Tabel 4.3 Nilai Median Imputasi Lima Kolom Medis (Dihitung dari `X_train` Non-`NaN`, $n = 614$)**

| Kolom Medis | Jumlah `NaN` (`X_train` / `X_test` / Total) | Nilai Median Pengisi (`train_medians`) | Sisa `NaN` & Nilai `0` Sesudah Imputasi |
| :--- | :---: | :---: | :---: |
| `Glucose` | 4 / 1 / 5 | **117,0** | 0 |
| `BloodPressure` | 23 / 12 / 35 | **72,0** | 0 |
| `SkinThickness` | 175 / 52 / 227 | **29,0** | 0 |
| `Insulin` | 290 / 84 / 374 | **125,0** | 0 |
| `BMI` | 9 / 2 / 11 | **32,4** | 0 |

Selanjutnya, batas *Interquartile Range* (IQR) eksak yang dihitung khusus dari data latih `X_train` sebelum imputasi (non-`NaN`) mengidentifikasi sebanyak **65 sel *outlier* pada data latih** dan **23 sel *outlier* pada data uji** (total gabungan **88 sel**), yang seluruhnya dikembalikan ke batas terdekat menggunakan `.clip(lower, upper)`. Rincian kuartil latih, batas bawah/atas eksak, dan jumlah nilai yang terkena pemotongan pada masing-masing subset ditampilkan pada **Tabel 4.4**.

**Tabel 4.4 Batas IQR Eksak dan Jumlah *Outlier* Data Latih (`X_train`) vs Data Uji (`X_test`)**

| Fitur | $Q_1$ (`X_train`) | $Q_3$ (`X_train`) | $\text{IQR}$ | Batas Bawah ($B_{\text{bawah}}$) | Batas Atas ($B_{\text{atas}}$) | *Outlier* Latih (Bawah/Atas/Total) | *Outlier* Uji (Bawah/Atas/Total) | Total Terpotong |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pregnancies` | 1,0000 | 6,0000 | 5,0000 | -6,5000 | 13,5000 | 0 / 2 / **2** (0,33%) | 0 / 2 / **2** (1,30%) | **4** |
| `Glucose` | 99,0000 | 140,7500 | 41,7500 | 36,3750 | 203,3750 | 0 / 0 / **0** (0,00%) | 0 / 0 / **0** (0,00%) | **0** |
| `BloodPressure` | 64,0000 | 80,0000 | 16,0000 | 40,0000 | 104,0000 | 4 / 9 / **13** (2,20%) | 0 / 1 / **1** (0,70%) | **14** |
| `SkinThickness` | 21,0000 | 36,0000 | 15,0000 | -1,5000 | 58,5000 | 0 / 2 / **2** (0,46%) | 0 / 1 / **1** (0,98%) | **3** |
| `Insulin` | 76,0000 | 183,5000 | 107,5000 | -85,2500 | 344,7500 | 0 / 17 / **17** (5,25%) | 0 / 8 / **8** (11,43%) | **25** |
| `BMI` | 27,6000 | 36,6000 | 9,0000 | 14,1000 | 50,1000 | 0 / 6 / **6** (0,99%) | 0 / 2 / **2** (1,32%) | **8** |
| `DiabetesPedigreeFunction` | 0,2450 | 0,6392 | 0,3942 | -0,3464 | 1,2306 | 0 / 19 / **19** (3,09%) | 0 / 6 / **6** (3,90%) | **25** |
| `Age` | 24,0000 | 41,0000 | 17,0000 | -1,5000 | 66,5000 | 0 / 6 / **6** (0,98%) | 0 / 3 / **3** (1,95%) | **9** |
| **Total** | — | — | — | — | — | **65** | **23** | **88** |

Dampak gabungan imputasi median dan *IQR capping* terhadap sebaran nilai (pada skala asli sebelum standardisasi, 768 baris gabungan) tercermin jelas pada perubahan pemusatan serta penyebaran data. Nilai rata-rata `Insulin` meningkat dari `79,799` menjadi `135,514` dengan simpangan baku menyusut hampir separuhnya dari `115,244` menjadi `63,829`, sementara nilai maksimum ekstremnya turun dari `846,00` menjadi `344,75`. Hal serupa terjadi pada `SkinThickness` (rata-rata naik dari `20,536` menjadi `29,048`, maksimum turun dari `99,00` menjadi `58,50`), `BloodPressure` (rata-rata naik dari `69,105` menjadi `72,358`, rentang memadat menjadi `40,00–104,00`), `BMI` (maksimum turun dari `67,10` menjadi `50,10`), `DiabetesPedigreeFunction` (maksimum turun dari `2,420` menjadi `1,231`), `Pregnancies` (maksimum dari `17,00` menjadi `13,50`), dan `Age` (maksimum dari `81,00` menjadi `66,50`). Perubahan sebaran sebelum dan sesudah pembersihan divisualisasikan pada **Gambar 4.1**.

![Perbandingan Boxplot Sebelum vs Sesudah Preprocessing Bebas Data Leakage](../1_Preprocessing/output/boxplot_perbandingan.png)

**Gambar 4.1 Perbandingan *Boxplot* Kedelapan Fitur Input Sebelum dan Sesudah Prapemrosesan (Skala Asli, Sebelum Standardisasi)**

Pada **Gambar 4.1**, fitur `Insulin` dan `SkinThickness` tetap menampilkan titik-titik pencilan visual di atas dan di bawah kotak *boxplot* sesudah pembersihan; kondisi tersebut bukan kegagalan *capping*, melainkan konsekuensi matematis imputasi median pada ratusan observasi (374 baris pada `Insulin` menjadi `125,0` dan 227 baris pada `SkinThickness` menjadi `29,0`) sehingga kuartil ke-1 dan ke-3 pasca-imputasi merapat (`121,5–127,25` pada `Insulin`). Seluruh titik tersebut telah berada di dalam batas IQR valid data latih (`[14,0; 344,75]` pada `Insulin` dan `[7,0; 58,5]` pada `SkinThickness`).

Tahap standardisasi akhir mengonfirmasi bahwa `StandardScaler` hanya di-*fit* pada `X_train` (`614` sampel), dibuktikan oleh statistik distribusi hasil transformasi pada **Tabel 4.5**. Seluruh delapan fitur pada `X_train.csv` memiliki rata-rata tepat `0,0000` dan simpangan baku populasi (`ddof=0`) tepat `1,0000`, sedangkan pada `X_test.csv` rata-rata berkisar antara `-0,1041` hingga `+0,1340` dan simpangan baku antara `0,9566` hingga `1,1473` (bukan `0,0000` dan `1,0000`), yang menjadi bukti kuantitatif bahwa parameter distribusi data uji tidak digunakan untuk *fitting* *scaler*.

**Tabel 4.5 Verifikasi Statistik Standardisasi `StandardScaler` pada `X_train` dan `X_test`**

| Fitur | $\mu_{\text{train}}$ (`scaler.mean_`) | $\sigma_{\text{train}}$ (`scaler.scale_`) | Mean `X_train` | Std `X_train` (`ddof=0`) | Mean `X_test` | Std `X_test` (`ddof=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pregnancies` | 3,8127 | 3,2892 | 0,0000 | 1,0000 | 0,0372 | 1,0771 |
| `Glucose` | 121,6710 | 29,9794 | 0,0000 | 1,0000 | -0,0025 | 1,0711 |
| `BloodPressure` | 72,1075 | 11,7794 | 0,0000 | 1,0000 | 0,1061 | 0,9566 |
| `SkinThickness` | 28,9739 | 8,4986 | 0,0000 | 1,0000 | 0,0432 | 0,9723 |
| `Insulin` | 133,8546 | 61,7717 | 0,0000 | 1,0000 | 0,1340 | 1,1473 |
| `BMI` | 32,3876 | 6,6121 | 0,0000 | 1,0000 | 0,0042 | 1,0349 |
| `DiabetesPedigreeFunction` | 0,4661 | 0,2898 | 0,0000 | 1,0000 | -0,1041 | 0,9694 |
| `Age` | 33,3192 | 11,6721 | 0,0000 | 1,0000 | -0,0510 | 0,9768 |

### 4.3 Hasil Pelatihan dan Evaluasi Model BPNN (3 Skenario)

Ketiga skenario BPNN dilatih pada `X_train.csv` (`614 × 8`) dan dievaluasi pada `X_test.csv` (`154 × 8`) dengan ambang keputusan `0,50`. Rangkuman seluruh metrik pelatihan, metrik pengujian, komponen *Confusion Matrix*, serta selisih skor latih terhadap uji disajikan pada **Tabel 4.6**.

**Tabel 4.6 Hasil Evaluasi Kinerja Tiga Skenario Eksperimen BPNN pada Data Latih dan Data Uji**

| Skenario | Epoch | *Final Loss* | *Train Acc* | *Train F1* | *Test Acc* | *Test Prec* | *Test Recall* | *Test F1-Score* | *ROC-AUC* | TP | TN | FP | FN | Gap Acc / Gap F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Skenario 1** (`8-16-1`, *Baseline*) | 137 | 0,3269 | 0,8632 | 0,8125 | **0,7273** | **0,6111** | 0,6111 | 0,6111 | 0,8000 | 33 | 79 | 21 | 21 | 0,1359 / 0,2014 |
| **Skenario 2** (`8-32-16-1`, *Deeper*) | 300 | 0,1399 | 0,9593 | 0,9417 | 0,6948 | 0,5614 | 0,5926 | 0,5766 | 0,7676 | 32 | 75 | 25 | 22 | 0,2645 / 0,3651 |
| **Skenario 3** (`8-32-16-1`, Reg L2 + ES + *Balanced*) | 30 | 0,4499 | 0,7850 | 0,7155 | 0,7208 | 0,5821 | **0,7222** | **0,6446** | **0,8094** | 39 | 72 | 28 | 15 | **0,0642 / 0,0709** |

Selain membandingkan ketiga skenario utama, pada Skenario 3 turut dijalankan uji ablasi antara pelatihan tanpa pembobotan kelas (`sample_weight = None`) dan dengan pembobotan kelas seimbang (`sample_weight = 'balanced'`). Varian Skenario 3 tanpa bobot berhenti pada epoch ke-36 (`best_validation_score_ = 0,7849`) dan menghasilkan *Test Accuracy* `0,7208`, *Test Precision* `0,6122`, *Test Recall* `0,5556`, *Test F1-Score* `0,5825`, serta *ROC-AUC* `0,8180` (`TP = 30`, `FN = 24`). Penerapan `sample_weight = 'balanced'` berhenti lebih awal pada epoch ke-30 dengan puncak akurasi validasi `0,8161` pada epoch ke-9, menaikkan **Test Recall sebesar +16,66 poin persentase** (`55,56%` $\rightarrow$ `72,22%`) serta **Test F1-Score sebesar +6,21 poin** (`0,5825` $\rightarrow$ `0,6446`) **tanpa menurunkan *Test Accuracy*** (tetap `0,7208`). Atas dasar peningkatan deteksi kelas positif tersebut, varian `sample_weight = 'balanced'` ditetapkan sebagai konfigurasi resmi Skenario 3.

![Kurva Pembelajaran Pelatihan BPNN pada 3 Skenario Eksperimen](../2_Modeling_BPNN/output/loss_curve_3_skenario.png)

**Gambar 4.2 Kurva *Training Loss* Ketiga Skenario dan *Validation Accuracy* Skenario 3**

Dinamika optimasi selama pelatihan diperlihatkan pada **Gambar 4.2**. Pada panel (a), Skenario 1 berhenti pada epoch ke-137 dengan *loss* `0,3269`, sedangkan Skenario 2 terus menekan *training loss* hingga mencapai batas maksimum 300 epoch pada nilai `0,1399` tanpa mencapai konvergensi. Penurunan *loss* yang sangat rendah disertai *Train Accuracy* `95,93%` pada Skenario 2 tidak diimbangi oleh performa pada data uji, menandakan jaringan berkapasitas besar tersebut mengalami *overfitting* terhadap pola spesifik data latih. Sebaliknya, pada panel (b), mekanisme *early stopping* pada Skenario 3 mendeteksi puncak akurasi validasi `0,8161` pada epoch ke-9 lalu menghentikan pelatihan di epoch ke-30 setelah 20 epoch berturut-turut tidak terjadi perbaikan pada set validasi (`final loss = 0,4499`), sehingga bobot terbaik sebelum *overfitting* tetap terjaga.

![Confusion Matrix Data Uji Ketiga Skenario BPNN](../2_Modeling_BPNN/output/confusion_matrix_3_skenario.png)

**Gambar 4.3 *Confusion Matrix* Data Uji ($n = 154$) Ketiga Skenario BPNN**

Berdasarkan **Gambar 4.3**, dari 54 pasien positif diabetes aktual pada himpunan uji, Skenario 1 hanya berhasil mendeteksi `33` kasus (`FN = 21`) dan Skenario 2 mendeteksi `32` kasus (`FN = 22`). Skenario 3 berhasil meningkatkan jumlah *True Positive* menjadi **`39` kasus** sekaligus menekan *False Negative* menjadi hanya **`15` kasus (`9,7%`)**. Konsekuensi logis dari peningkatan sensitivitas pada kelas positif tersebut adalah kenaikan *False Positive* dari `21` (Skenario 1) menjadi `28` (Skenario 3), yang menggeser *Precision* dari `61,11%` (Skenario 1) menjadi `58,21%` (Skenario 3).

![Perbandingan Metrik Evaluasi Data Uji Ketiga Skenario BPNN](../2_Modeling_BPNN/output/perbandingan_metrik_skenario.png)

**Gambar 4.4 Perbandingan *Accuracy*, *Precision*, *Recall*, dan *F1-Score* Data Uji Antar Skenario**

![Kurva ROC Data Uji Ketiga Skenario BPNN](../2_Modeling_BPNN/output/roc_curve_3_skenario.png)

**Gambar 4.5 Kurva ROC dan Nilai *AUC* Data Uji Ketiga Skenario BPNN**

Perbandingan metrik keseluruhan pada **Gambar 4.4** dan kurva ROC pada **Gambar 4.5** mengukuhkan keunggulan Skenario 3. Skenario 3 mencapai nilai tertinggi pada tiga indikator krusial untuk skrining klinis, yaitu *Recall* uji (`0,7222`), *F1-Score* uji (`0,6446`), dan *ROC-AUC* (`0,8094`), sementara *Accuracy* ujinya (`0,7208`) hanya terpaut satu observasi uji (`0,65%`) dari Skenario 1 (`0,7273`) dan melampaui Skenario 2 (`0,6948`). Di samping itu, Skenario 3 mencatat celah generalisasi terkecil (`Gap Accuracy = 0,0642` dan `Gap F1 = 0,0709`), sehingga dipilih dan disimpan ke `best_bpnn_model.joblib`.

### 4.4 Pembahasan Komparatif dan Analisis Kritis

Hasil eksperimen menunjukkan pola pengaruh arsitektur dan regularisasi yang konsisten secara teoretis pada dataset tabular medis berukuran sedang (`614` sampel latih). Penambahan kedalaman lapisan menjadi dua *hidden layer* (`8-32-16-1`) pada Skenario 2 tanpa regularisasi yang memadai memicu lonjakan kapasitas parameter bebas sehingga *Train Accuracy* meningkat hingga `95,93%`, tetapi *Test Accuracy* justru merosot menjadi `69,48%` dengan *generalization gap* sebesar `26,45%`. Penerapan regularisasi $L_2$ (`alpha = 0,05`), *mini-batch* lebih kecil (`16`), *early stopping*, dan penyeimbangan bobot kelas pada Skenario 3 berhasil memangkas *gap* tersebut menjadi `6,42%` sekaligus mengangkat *Recall* dari `59,26%` (Skenario 2) dan `61,11%` (Skenario 1) menjadi `72,22%`.

Apabila ditempatkan terhadap penelitian terdahulu pada **Tabel 2.2**, capaian akurasi uji bebas *data leakage* sekitar `72,08%–72,73%` dan *ROC-AUC* `0,8094` berada dalam rentang realistis bagi dataset *Pima Indians Diabetes* yang diuji secara ketat tanpa kebocoran data. Kinerja ini sejalan dengan model klasik dan evolusioner yang menguji generalisasi pada data terpisah, antara lain algoritma awal ADAP oleh Smith et al. [4] (sensitivitas dan spesifisitas `76%`), metode NEAT oleh Wijaya et al. [10] (rata-rata `71,98%`, maksimum `74,53%`), *Classification Tree* terpangkas oleh Joshi dan Dhakal [8] (`74,48%`, regresi logistik penuh `74,48%`, model interaksi `78,26%`), serta J48 dan *Random Forest* oleh Chang et al. [7] (`74,78%–79,57%`). Sebaliknya, penelitian yang melaporkan akurasi di atas `90%` seperti Bukhari et al. [5] (`93%` akurasi validasi tanpa pelaporan *Recall*/*F1-Score* dan tanpa protokol *hidden missing value*) serta Naz dan Ahuja [6] (`98,07%` di RapidMiner dengan *shuffled sampling* tanpa dokumentasi pencegahan *data leakage*) tidak menggunakan protokol pemisahan parameter prapemrosesan *split-first* yang dapat diaudit ulang secara ketat. Dengan demikian, angka kinerja Skenario 3 pada proyek ini mencerminkan kemampuan generalisasi sebenarnya dari data klinis mentah tanpa optimisme semu akibat *data leakage*.

Dari sudut pandang keterbatasan, terdapat tiga aspek yang perlu dicermati. Pertama, ukuran sampel latih bersih hanya `614` baris dengan `214` kasus positif sehingga varian arsitektur jaringan saraf dalam memiliki keterbatasan daya generalisasi dibandingkan dataset klinis berskala ribuan pasien. Kedua, populasi dataset *Pima Indians Diabetes* terbatas pada perempuan berusia $\ge 21$ tahun dari satu kelompok etnik tertentu [4], sehingga bobot model tidak serta-merta merepresentasikan populasi laki-laki maupun kelompok demografis lain. Ketiga, meskipun *Recall* Skenario 3 mencapai `72,22%`, nilai *Precision* sebesar `58,21%` menyisakan `28` kasus *False Positive*; artinya hasil positif pada sistem harus diposisikan sebagai sinyal kehati-hatian untuk menjalani pemeriksaan laboratorium resmi (glukosa darah puasa, TTGO 75 gram, atau HbA1c) sesuai pedoman PERKENI dan ADA [2], [3].

### 4.5 Implementasi dan Pengujian Aplikasi Purwarupa Streamlit

Model terbaik Skenario 3 (`best_bpnn_model.joblib`), konfigurasi parameter prapemrosesan (`preprocess_config.json`), serta `scaler.joblib` berhasil diintegrasikan ke dalam aplikasi antarmuka web `3_Web_App/app.py`. Aplikasi menyediakan dua kolom pengisian untuk kedelapan parameter klinis lengkap dengan satuan, tombol pengisi otomatis untuk profil risiko rendah dan tinggi, kartu status hasil klasifikasi disertai persentase probabilitas dan bilah kemajuan, catatan transparan apabila ada input `0` medis yang diimputasi otomatis atau nilai ekstrem yang dipotong ke batas IQR, tabel perbandingan nilai pengguna terhadap ambang klinis PERKENI dan ADA [2], [3], serta identitas tim dan *disclaimer* medis di *sidebar* maupun halaman utama.

Pengujian otomatis jalur inferensi Python dari direktori root terhadap `app.py` (dengan validasi `py_compile` lulus dan `0` proses server `streamlit` tertinggal di latar belakang; *shim* sementara digunakan untuk `@st.cache_resource` karena paket `streamlit` diinstal terpisah melalui `requirements.txt` sebelum peluncuran lokal) menghasilkan keluaran seperti tercantum pada **Tabel 4.7**.

**Tabel 4.7 Hasil Pengujian Otomatis *Pipeline* Inferensi Aplikasi Streamlit (`threshold = 0,50`)**

| Kasus Uji | Nilai Masukan Utama | Imputasi Median & *IQR Capping* Otomatis | Probabilitas Risiko | Prediksi Kelas |
| :--- | :--- | :--- | :---: | :---: |
| **Profil Risiko Rendah (*Preset* 1)** | `Pregnancies=1`, `Glucose=95`, `BloodPressure=68`, `SkinThickness=22`, `Insulin=85`, `BMI=23,5`, `DPF=0,250`, `Age=25` | Tidak ada imputasi maupun *capping* (`Nilai Asli`) | **2,17%** (`0,021678`) | **`0` — Tidak Berisiko / Risiko Rendah** |
| **Profil Risiko Tinggi (*Preset* 2)** | `Pregnancies=6`, `Glucose=168`, `BloodPressure=88`, `SkinThickness=35`, `Insulin=210`, `BMI=36,2`, `DPF=0,850`, `Age=52` | Tidak ada imputasi maupun *capping* (`Nilai Asli`) | **92,77%** (`0,927696`) | **`1` — Berisiko Diabetes** |
| **Uji Nilai `0` Kolom Medis + Ekstrem** | `Pregnancies=0`, `Glucose=130`, `BloodPressure=0`, `SkinThickness=0`, `Insulin=500`, `BMI=0`, `DPF=0,450`, `Age=35` | `Pregnancies=0` utuh; `BloodPressure` (`0→72,0`), `SkinThickness` (`0→29,0`), `BMI` (`0→32,4`) terimputasi; `Insulin` (`500→344,75`) ter-*capping* | **42,45%** (`0,424523`) | **`0` — Tidak Berisiko / Risiko Rendah** |

Ketiga kasus uji menunjukkan seluruh rantai transformasi bekerja konsisten: profil risiko rendah menghasilkan probabilitas `2,17%` (kelas `0`), profil risiko tinggi menghasilkan `92,77%` (kelas `1`), dan masukan tak lengkap dengan angka `0` di tiga kolom medis serta `Insulin = 500` terimputasi ke median latih dan terpangkas tepat ke batas atas IQR `344,75` tanpa menimbulkan galat dimensi maupun kegagalan pembacaan berkas.

![Tampilan Antarmuka Halaman Utama dan Formulir Input Aplikasi Streamlit](../3_Web_App/screenshots/ui_input.png)

**Gambar 4.6 Tampilan Antarmuka Halaman Utama, *Sidebar* Spesifikasi Model, Tombol *Preset*, dan Formulir Input 8 Parameter Klinis**

Sebagaimana terlihat pada **Gambar 4.6**, aplikasi yang berjalan secara lokal pada alamat `localhost:8501` menampilkan bilah sisi (*sidebar*) berisi identitas tim penyusun, spesifikasi model terbaik Skenario 3 (`8-32-16-1`, `Test Recall 72,22%`, `Test F1-Score 0,6446`, `ROC-AUC 0,8094`, dan ambang `0,50`), serta kotak *disclaimer* medis. Pada area utama di bawah catatan peringatan klinis, tersedia dua tombol pengisi cepat (*Isi Contoh Profil Risiko Rendah* dan *Isi Contoh Profil Risiko Tinggi*) yang langsung mengisi formulir dua kolom berisi delapan parameter klinis (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, dan `Age`) sebelum tombol *Analisis Risiko Diabetes* dijalankan.

![Tampilan Hasil Skrining Profil Risiko Tinggi dan Tabel Referensi Klinis pada Streamlit](../3_Web_App/screenshots/ui_hasil.png)

**Gambar 4.7 Tampilan Hasil Skrining Profil Risiko Tinggi (`92,77%`, `Outcome = 1`) dan Tabel Perbandingan Referensi Klinis**

Pada **Gambar 4.7**, pengujian profil risiko tinggi langsung melalui antarmuka web menampilkan kartu peringatan berwarna kontras dengan status **Berisiko Diabetes (`Outcome = 1`)**, metrik probabilitas **`92,77%`**, serta bilah kemajuan yang hampir penuh. Di bawah kartu status, aplikasi menyajikan tabel perbandingan terstruktur antara nilai masukan pengguna, nilai yang diproses, ambang referensi klinis (seperti glukosa 2 jam pasca-TTGO pada rentang pradiabetes `140–199 mg/dL`, tekanan darah diastolik `88,0 mmHg` di atas batas waspada ADA `80 mmHg`, dan IMT `36,2 kg/m²` pada kategori obesitas), serta interpretasi klinis tiap parameter secara transparan.

---

## BAB V
## KESIMPULAN DAN SARAN

### 5.1 Kesimpulan

Berdasarkan hasil perancangan prapemrosesan, eksperimen pemodelan, dan implementasi aplikasi purwarupa yang telah dilaksanakan, diperoleh tiga kesimpulan utama sesuai rumusan masalah penelitian sebagai berikut:

1. **Perancangan Prapemrosesan Data Bebas *Data Leakage*:** Alur prapemrosesan *split-first* berhasil membersihkan **652 nilai `0` tidak valid** pada lima kolom medis (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) serta membatasi **88 sel *outlier*** (`65` sel di data latih dan `23` sel di data uji) menggunakan *IQR capping* eksak tanpa menghapus satu baris pun dari **768 observasi**. Dengan membagi data lebih awal secara *stratified* 80:20 (`614` latih : `154` uji) sebelum estimasi median imputasi (`Glucose = 117,0`, `BloodPressure = 72,0`, `SkinThickness = 29,0`, `Insulin = 125,0`, `BMI = 32,4`), batas IQR eksak, dan `StandardScaler`, dataset terstandardisasi terbukti bebas *data leakage* (`X_train` berata-rata `0,0000` dan simpangan baku `1,0000`, sedangkan `X_test` berata-rata `[-0,1041; +0,1340]` dan simpangan baku `[0,9566; 1,1473]`).
2. **Pengaruh Variasi Arsitektur dan *Hyperparameter* BPNN:** Penambahan kedalaman arsitektur dari `8-16-1` (Skenario 1: *Test Accuracy* `72,73%`, *F1-Score* `0,6111`, *Gap Accuracy* `13,59%`) menjadi `8-32-16-1` tanpa regularisasi kuat (Skenario 2) memicu *overfitting* dengan lonjakan *Train Accuracy* ke `95,93%` tetapi penurunan *Test Accuracy* menjadi `69,48%` dan *F1-Score* `0,5766` (*Gap Accuracy* `26,45%`). Kombinasi regularisasi $L_2$ (`alpha = 0,05`), *batch size* `16`, *early stopping*, dan pembobotan `sample_weight = 'balanced'` pada **Skenario 3** terbukti paling seimbang dan terpilih sebagai model terbaik dengan capaian ***Test Recall* `72,22%`** (`39` dari `54` kasus positif terdeteksi, menekan *False Negative* menjadi `15`), ***Test F1-Score* `0,6446`**, ***ROC-AUC* `0,8094`**, *Test Accuracy* `72,08%`, serta selisih skor latih-uji terkecil (*Gap Accuracy* `6,42%` dan *Gap F1* `7,09%`).
3. **Integrasi Aplikasi Purwarupa Berbasis Streamlit:** Model BPNN terbaik (`best_bpnn_model.joblib`), `scaler.joblib`, dan `preprocess_config.json` berhasil diintegrasikan ke dalam aplikasi web `3_Web_App/app.py` yang menjalankan imputasi otomatis angka `0` medis, *IQR capping*, standardisasi, visualisasi probabilitas, dan pembandingan ambang klinis secara konsisten. Pengujian otomatis mengonfirmasi sistem memprediksi profil risiko rendah sebesar **`2,17%` (kelas `0`)**, profil risiko tinggi sebesar **`92,77%` (kelas `1`)**, dan kasus data tak lengkap bernilai `0` + ekstrem sebesar **`42,45%` (kelas `0`)** tanpa galat alur maupun dimensi fitur.

### 5.2 Saran

Untuk pengembangan penelitian dan penyempurnaan sistem purwarupa pada tahap selanjutnya, disarankan empat langkah berikut:

1. **Validasi Silang dan Penyetelan *Hyperparameter* Sistematis:** Mengingat ukuran data latih hanya 614 sampel, eksperimen lanjutan sebaiknya menerapkan *Stratified K-Fold Cross-Validation* (misalnya 5-*fold* atau 10-*fold*) yang dipadukan dengan `GridSearchCV` atau optimasi Bayesian di dalam *pipeline* (*Pipeline* scikit-learn) agar estimasi kinerja lebih stabil dan tetap bebas *data leakage*.
2. **Penanganan Ketidakseimbangan Kelas dan Kalibrasi Ambang Keputusan:** Perlu dikaji teknik penyeimbangan data sintetis seperti *SMOTE* yang diterapkan eksklusif di dalam *fold* pelatihan serta analisis pergeseran ambang probabilitas (*threshold tuning* berdasarkan kurva *Precision-Recall*) untuk menekan angka *False Positive* (`28` kasus) tanpa mengorbankan capaian *Recall* (`72,22%`).
3. **Perluasan Cakupan Demografis Dataset Klinis:** Melakukan pelatihan ulang atau kalibrasi transfer menggunakan dataset klinis lokal Indonesia yang mencakup pasien laki-laki, rentang usia lebih luas, serta variabel tambahan seperti HbA1c dan glukosa darah puasa [2], [3] sehingga cakupan skrining lebih representatif di luar populasi perempuan Pima Indian [4].
4. **Pengujian Kegunaan dan *Deployment* Daring:** Menambahkan pencatatan riwayat skrining anonim, menyertakan visualisasi fitur dominan pada tingkat individu, serta menyebarkan aplikasi ke layanan *hosting* daring (seperti *Streamlit Community Cloud*) disertai uji kegunaan (*usability testing*) oleh tenaga kesehatan maupun pengguna umum sebelum dimanfaatkan sebagai alat edukasi skrining komunitas.

---

## DAFTAR PUSTAKA

[1] International Diabetes Federation, "Diabetes around the world - 2024," in *IDF Diabetes Atlas*, 11th ed., International Diabetes Federation, 2025. [Online]. Available: https://diabetesatlas.org/

[2] Perkumpulan Endokrinologi Indonesia (PERKENI), *Buku Pedoman Pengelolaan dan Pencegahan Diabetes Melitus Tipe 2 Dewasa di Indonesia 2024*. Jakarta: Pengurus Besar Perkumpulan Endokrinologi Indonesia (PB PERKENI), 2024.

[3] American Diabetes Association Professional Practice Committee for Diabetes, "2. Diagnosis and classification of diabetes: Standards of Care in Diabetes—2026," *Diabetes Care*, vol. 49, suppl. 1, pp. S27–S49, Jan. 2026, doi: 10.2337/dc26-S002.

[4] J. W. Smith, J. E. Everhart, W. C. Dickson, W. C. Knowler, and R. S. Johannes, "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus," in *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 1988, pp. 261–265.

[5] M. M. Bukhari, B. F. Alkhamees, S. Hussain, A. Gumaei, A. Assiri, and S. S. Ullah, "An improved artificial neural network model for effective diabetes prediction," *Complexity*, vol. 2021, Art. ID 5525271, Apr. 2021, doi: 10.1155/2021/5525271.

[6] H. Naz and S. Ahuja, "Deep learning approach for diabetes prediction using PIMA Indian dataset," *Journal of Diabetes & Metabolic Disorders*, vol. 19, pp. 391–403, Apr. 2020, doi: 10.1007/s40200-020-00520-5.

[7] V. Chang, J. Bailey, Q. A. Xu, and Z. Sun, "Pima Indians diabetes mellitus classification based on machine learning (ML) algorithms," *Neural Computing and Applications*, Mar. 2022, doi: 10.1007/s00521-022-07049-z.

[8] R. D. Joshi and C. K. Dhakal, "Predicting type 2 diabetes using logistic regression and machine learning approaches," *International Journal of Environmental Research and Public Health*, vol. 18, no. 14, art. no. 7346, Jul. 2021, doi: 10.3390/ijerph18147346.

[9] I. R. Musa, O. E. Osman, and I. Adam, "The association between parity and type 2 diabetes mellitus: a cross-sectional, community-based study," *BMC Endocrine Disorders*, vol. 24, art. no. 233, Oct. 2024, doi: 10.1186/s12902-024-01767-2.

[10] A. B. M. Wijaya, D. S. Ikawahyuni, R. Gea, and F. Maedjaja, "Role comparison between Deep Belief Neural Network and NeuroEvolution of Augmenting Topologies to detect diabetes," *JOIV: International Journal on Informatics Visualization*, vol. 5, no. 2, pp. 156–161, Jun. 2021.

[11] A. P. Larasati, J. H. Prajitno, and B. Purwanto, "Correlation between skinfold thickness and total daily dose of insulin in patients with type 2 diabetes mellitus in a tertiary hospital," *Current Internal Medicine Research and Practice Surabaya Journal*, vol. 4, no. 2, pp. 59–63, Aug. 2023, doi: 10.20473/cimrj.v4i2.49154.

[12] J. Guerra Valencia, N. C. Barengo, D. Torres-Quispe, and L. Saavedra-Garcia, "Diagnostic accuracy of various anthropometric indexes for assessing insulin resistance in the Peruvian population: An analytical cross-sectional study," *Journal of Public Health Research*, vol. 14, no. 3, pp. 1–12, Sep. 2025, doi: 10.1177/22799036251377581.
