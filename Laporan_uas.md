# Laporan UAS Kecerdasan Buatan

## 1. Judul Proyek

**Prediksi Status Gizi Balita Menggunakan Algoritma K-Nearest Neighbor (KNN) dan Decision Tree**

- Nama Kelompok: `[Khansa Syafiqa Faadihillah Adiwinata - 2406097]
- Domain Proyek (Latar Belakang): Status gizi balita — mencakup kondisi
  *normal*, *stunted*, *severely stunted*, dan *tinggi* — merupakan indikator
  penting tumbuh kembang anak yang selama ini sering dinilai secara manual
  oleh tenaga kesehatan menggunakan grafik pertumbuhan/standar antropometri.
  Proses manual ini rentan terhadap kesalahan pencatatan dan keterlambatan
  identifikasi. Proyek ini membangun model klasifikasi yang memprediksi
  status gizi balita hanya dari tiga variabel yang mudah diukur: umur
  (bulan), jenis kelamin, dan tinggi badan (cm), sebagai alat bantu deteksi
  awal, dengan membandingkan dua algoritma: K-Nearest Neighbor (KNN) dan
  Decision Tree.

## 2. Business Understanding

- **Permasalahan dunia nyata dan literatur review**: Deteksi dini masalah
  gizi (termasuk stunting) pada balita masih banyak dilakukan secara manual
  melalui pencatatan pada grafik pertumbuhan, yang berpotensi menimbulkan
  kesalahan pencatatan maupun keterlambatan identifikasi. Penelitian
  sebelumnya menunjukkan algoritma machine learning seperti KNN, Naive
  Bayes, dan SVM dapat mengklasifikasikan status gizi balita dengan akurasi
  yang baik menggunakan data antropometri sederhana (lihat bagian
  Referensi).
- **Tujuan proyek**: Membangun dan membandingkan dua model klasifikasi
  multikelas (KNN dan Decision Tree) yang memprediksi status gizi balita
  (`normal`, `stunted`, `severely stunted`, `tinggi`) dari data umur, jenis
  kelamin, dan tinggi badan, lalu memilih model dengan performa terbaik.
- **Siapa user/pengguna sistem**: Tenaga kesehatan (kader Posyandu,
  bidan/perawat) dan pengembang aplikasi kesehatan yang membutuhkan modul
  skrining awal status gizi balita.
- **Solusi dan manfaat implementasi AI**: Model terpilih diekspor sebagai
  satu bundle `joblib` (pipeline preprocessing + model) sehingga dapat
  langsung diintegrasikan ke backend (Flask/FastAPI) atau aplikasi
  web/mobile lain tanpa perlu mengulang proses normalisasi/encoding secara
  manual, mempercepat proses skrining dibanding pencatatan manual.

## 3. Data Understanding

- **Sumber data**: `data_balita.csv`.
- **Deskripsi fitur (atribut)**:
  | Kolom | Tipe | Keterangan |
  |---|---|---|
  | `Umur (bulan)` | numerik | usia balita dalam bulan, divalidasi pada rentang 0–60 bulan |
  | `Jenis Kelamin` | kategorik | `laki-laki` / `perempuan` |
  | `Tinggi Badan (cm)` | numerik | tinggi badan balita, divalidasi pada rentang 30–150 cm |
  | `Status Gizi` (target) | kategorik | `normal`, `stunted`, `severely stunted`, `tinggi` |
- **Ukuran dan format data**: File CSV dengan **120.999 baris** data mentah
  dan 4 kolom. Tidak ada missing value pada data mentah, namun terdapat
  **81.574 baris duplikasi identik** yang dihapus pada tahap Data
  Preparation, sehingga data bersih yang dipakai untuk modeling berjumlah
  **39.425 baris**.
- **Tipe data dan target klasifikasi**: Klasifikasi multikelas (4 kelas)
  pada kolom `Status Gizi`, dengan 3 fitur input (1 kategorik, 2 numerik).

## 4. Exploratory Data Analysis (EDA)

Dilakukan pada notebook (`uas_model.ipynb`, bagian "2. Exploratory Data
Analysis"):

- **Visualisasi distribusi data**: bar chart distribusi kelas `Status Gizi`,
  bar chart distribusi `Jenis Kelamin`, histogram `Umur (bulan)`, dan
  histogram `Tinggi Badan (cm)`.
- **Analisis pola antar fitur**: scatter plot `Umur (bulan)` vs
  `Tinggi Badan (cm)` yang diwarnai per kelas `Status Gizi`, untuk melihat
  pola pertumbuhan tiap kelompok status gizi.
- **Deteksi data tidak seimbang (setelah pembersihan)**: distribusi kelas
  target **tidak seimbang** — kelas `normal` mendominasi dengan 21.514 baris
  (54,57%), diikuti `tinggi` 6.974 baris (17,69%), `severely stunted` 6.520
  baris (16,54%), dan `stunted` sebagai kelas paling sedikit dengan 4.417
  baris (11,20%). Ketidakseimbangan ini menjadi alasan metrik evaluasi
  menggunakan **rata-rata macro** (bukan hanya accuracy), agar performa pada
  kelas minoritas (`stunted`) tetap terukur secara adil.
- **Insight awal**: Umur dan tinggi badan menunjukkan pola yang jelas
  berbeda antar kelas status gizi (semakin tinggi badan relatif terhadap
  umur tertentu, semakin condong ke kelas `tinggi`; semakin rendah, semakin
  condong ke `stunted`/`severely stunted`), yang menjelaskan mengapa model
  berbasis jarak (KNN) maupun pemisahan berbasis aturan (Decision Tree)
  sama-sama dapat mencapai akurasi tinggi hanya dari dua fitur numerik ini.

## 5. Data Preparation

Dilakukan pada notebook bagian "3. Data Processing" dan "4. Feature
Engineering":

- **Pembersihan data**: normalisasi teks kategorik (`strip`, `lower`, spasi
  ganda dirapikan), konversi kolom numerik dengan `pd.to_numeric` (nilai
  gagal konversi menjadi `NaN`), nilai umur/tinggi badan di luar rentang
  valid (umur 0–60 bulan, tinggi 30–150 cm) diubah menjadi `NaN`, baris
  dengan target di luar 4 kelas valid dihapus (pada dataset ini: 0 baris),
  serta **81.574 baris duplikasi identik dihapus** untuk mencegah data
  leakage. Tidak ditemukan kelompok fitur identik dengan label berbeda
  (konflik label = 0).
- **Encoding data kategorik**: `Jenis Kelamin` di-encode dengan
  `OneHotEncoder(handle_unknown='ignore')` setelah diimputasi dengan nilai
  modus (`SimpleImputer(strategy='most_frequent')`).
- **Normalisasi/standardisasi numerik**: `Umur (bulan)` dan
  `Tinggi Badan (cm)` diimputasi dengan median (`SimpleImputer(strategy=
  'median')`) lalu distandarisasi dengan `StandardScaler`.
- **Split data**: `train_test_split` 80% train (31.540 baris) / 20% test
  (7.885 baris), `stratify=y` agar proporsi tiap kelas tetap terjaga di
  train maupun test set, `random_state=42` agar hasil dapat direproduksi.
  Seluruh transformasi digabung dalam satu `ColumnTransformer` + `Pipeline`
  scikit-learn agar preprocessing hanya "belajar" dari data train (tidak ada
  data leakage ke test set), dan pipeline yang sama dipakai ulang untuk
  kedua algoritma (KNN dan Decision Tree) agar perbandingan adil.

## 6. Modeling

Dua algoritma diimplementasikan dan dibandingkan, keduanya memakai
`preprocessor` (ColumnTransformer) yang identik:

### 6.1 K-Nearest Neighbor (KNN)

- `metric='minkowski'`, `p=2` (setara Euclidean distance), `weights=
  'uniform'`, `algorithm='kd_tree'`.
- Tujuh kandidat K dicoba — `[3, 5, 7, 9, 11, 15, 21]` — dievaluasi pada
  subset validation (stratified split dari data training) menggunakan
  F1-Score macro:

  | K | Accuracy | Precision Macro | Recall Macro | F1-Score Macro |
  |---|---|---|---|---|
  | **3** | **0,9745** | **0,9600** | **0,9660** | **0,9629** |
  | 15 | 0,9715 | 0,9587 | 0,9578 | 0,9580 |
  | 5 | 0,9690 | 0,9545 | 0,9555 | 0,9550 |
  | 11 | 0,9680 | 0,9530 | 0,9531 | 0,9530 |
  | 7 | 0,9680 | 0,9509 | 0,9544 | 0,9526 |
  | 21 | 0,9665 | 0,9547 | 0,9504 | 0,9523 |
  | 9 | 0,9670 | 0,9521 | 0,9523 | 0,9521 |

  **K terbaik = 3.** Model final kemudian dilatih ulang pada seluruh data
  training (31.540 baris) menggunakan K = 3.

### 6.2 Decision Tree (Model Pembanding)

- `DecisionTreeClassifier` dengan `random_state=42`.
- Lima kandidat `max_depth` dicoba — `[3, 5, 7, 10, tanpa batas]` — pada
  subset validation yang sama:

  | Max Depth | Accuracy | Precision Macro | Recall Macro | F1-Score Macro |
  |---|---|---|---|---|
  | **Tanpa batas** | **0,9635** | **0,9502** | **0,9456** | **0,9475** |
  | 10 | 0,8985 | 0,8774 | 0,8579 | 0,8640 |
  | 7 | 0,7850 | 0,7630 | 0,7173 | 0,7354 |
  | 5 | 0,6950 | 0,6925 | 0,5394 | 0,5761 |
  | 3 | 0,5900 | 0,4354 | 0,3458 | 0,3392 |

  **Max depth terbaik = tanpa batas.** Semakin dangkal pohon, performa turun
  drastis — menandakan pola pemisahan antar kelas di data ini cukup rumit
  untuk decision boundary sederhana.

### 6.3 Implementasi

Seluruh implementasi (fungsi `build_knn_pipeline`, `build_dt_pipeline`,
proses tuning, serta pelatihan model final) ada pada notebook
`uas_model.ipynb`, bagian "5. Modelling KNN", "6a. Model Pembanding:
Decision Tree", dan "6b. Perbandingan KNN vs Decision Tree".

### 6.4 Visualisasi model

- Performa tiap kandidat K divisualisasikan dalam grafik garis (Accuracy dan
  F1-Score macro terhadap nilai K).
- Confusion matrix (mentah dan ternormalisasi) divisualisasikan untuk KNN
  maupun Decision Tree.

## 7. Evaluation

Kedua model dievaluasi pada **test set yang sama** (7.885 baris, 20% data
yang dipisah sebelum tuning maupun training final):

| Metrik | KNN (K=3) | Decision Tree (tanpa batas) |
|---|---|---|
| Accuracy | **0,9912** | 0,9892 |
| Precision Macro | **0,9883** | 0,9845 |
| Recall Macro | **0,9874** | 0,9849 |
| F1-Score Macro | **0,9879** | 0,9847 |
| F1-Score Weighted | **0,9912** | 0,9892 |

**Classification report KNN (K=3) per kelas:**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| normal | 0,9944 | 0,9951 | 0,9948 | 4.303 |
| severely stunted | 0,9900 | 0,9916 | 0,9908 | 1.304 |
| stunted | 0,9772 | 0,9717 | 0,9744 | 883 |
| tinggi | 0,9914 | 0,9914 | 0,9914 | 1.395 |

**Classification report Decision Tree per kelas:**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| normal | 0,9942 | 0,9930 | 0,9936 | 4.303 |
| severely stunted | 0,9863 | 0,9908 | 0,9885 | 1.304 |
| stunted | 0,9670 | 0,9638 | 0,9654 | 883 |
| tinggi | 0,9907 | 0,9921 | 0,9914 | 1.395 |

- **Confusion matrix**: dihitung dan divisualisasikan dua versi (nilai
  mentah dan ternormalisasi) untuk kedua model, untuk melihat kelas mana
  yang paling sering tertukar.
- **Analisis kesalahan prediksi (KNN)**: dari 7.885 data uji, KNN memprediksi
  benar 7.816 data dan salah pada 69 data (± 0,88%). Kesalahan paling sering
  terjadi antar kelas yang berdekatan secara antropometris (misalnya
  `stunted` vs `severely stunted`, atau `normal` vs `tinggi`), sesuai dugaan
  karena batas antar kelas ini secara alami tidak diskrit tajam.
- **Penjelasan kinerja model dan model terbaik**: **KNN (K=3) unggul tipis
  di semua metrik dibanding Decision Tree** (F1-Score Macro 0,9879 vs
  0,9847). Kedua model paling lemah pada kelas `stunted` — kelas dengan
  jumlah data paling sedikit (support 883, 11,2% dari total) — yang
  konsisten dengan pola ketidakseimbangan kelas yang ditemukan pada tahap
  EDA. Decision Tree hanya mencapai performa baik saat dibiarkan tumbuh
  tanpa batas kedalaman, yang mengindikasikan model ini lebih rentan
  *overfitting* pada data training dibanding KNN yang meregularisasi diri
  secara alami lewat parameter K. **Kesimpulan: KNN (K=3) dipilih sebagai
  model terbaik** karena metrik lebih tinggi di seluruh kelas sekaligus
  lebih stabil (tidak bergantung pada kedalaman pohon yang harus di-tuning
  ketat).

## 8. Kesimpulan dan Rekomendasi

- **Ringkasan hasil modeling dan evaluasi**: Dua algoritma (KNN dan Decision
  Tree) dibangun dari 39.425 baris data bersih (setelah 81.574 duplikasi
  dihapus dari 120.999 baris data mentah), dan dievaluasi pada test set
  yang sama. KNN dengan K=3 mencapai Accuracy 99,12% dan F1-Score Macro
  98,79%, sedikit lebih baik dari Decision Tree tanpa batas kedalaman yang
  mencapai Accuracy 98,92% dan F1-Score Macro 98,47%.
- **Apakah tujuan proyek tercapai?** Ya — kedua model mampu memprediksi
  status gizi balita dengan akurasi sangat tinggi (>98%) hanya dari tiga
  fitur sederhana (umur, jenis kelamin, tinggi badan), dan KNN (K=3) dipilih
  sebagai model final karena performa terbaik dan paling stabil.
- **Kelebihan model**:
  - Pipeline preprocessing dan model disatukan (`Pipeline` +
    `ColumnTransformer`), sehingga tidak ada data leakage dan model mudah
    dipakai ulang (`joblib`) tanpa preprocessing manual.
  - Nilai K/kedalaman pohon dipilih secara sistematis melalui tuning
    berbasis F1-Score macro pada subset validation, bukan nilai default
    sembarang.
  - Evaluasi mencakup metrik yang sesuai untuk klasifikasi multikelas dengan
    kelas tidak seimbang (macro averaging), bukan hanya accuracy, dan
    membandingkan dua algoritma pada test set yang identik.
- **Keterbatasan model**:
  - Hanya menggunakan 3 fitur (umur, jenis kelamin, tinggi badan); belum
    memasukkan variabel lain yang secara medis relevan (misalnya berat
    badan, riwayat kelahiran, status ekonomi keluarga).
  - Distribusi kelas tidak seimbang (kelas `stunted` hanya 11,2% data),
    dan performa terendah kedua model memang terjadi pada kelas ini.
  - KNN cenderung lebih lambat untuk data uji berukuran sangat besar karena
    bersifat *instance-based learning* (menyimpan seluruh data training),
    sedangkan Decision Tree tanpa batas kedalaman berisiko *overfitting*
    pada data baru di luar distribusi data latih.
- **Rekomendasi perbaikan**:
  - Mencoba algoritma lain (SVM, Naive Bayes, atau Random Forest) sebagai
    pembanding tambahan.
  - Melakukan hyperparameter tuning lebih lanjut untuk KNN (misalnya bobot
    jarak `weights='distance'`) dan untuk Decision Tree (misalnya
    `min_samples_leaf`, `ccp_alpha` untuk pruning) agar mengurangi risiko
    overfitting tanpa mengorbankan akurasi.
  - Menambah teknik penyeimbangan kelas (misalnya oversampling pada kelas
    `stunted`) untuk meningkatkan recall pada kelas minoritas tersebut.
  - Menambah jumlah/variasi fitur bila tersedia data tambahan yang relevan
    secara medis.

## 9. Referensi

Ditulis dengan gaya APA:

1. Candra, A., Erkamim, M., Muharrom, M., & Prayitno, E. (2024). Klasifikasi
   stunting pada balita berdasarkan status gizi menggunakan pendekatan
   Support Vector Machine (SVM). *Jurnal Ilmiah FIFO, 16*(2), 171–181.
2. Fitrianingsih, D., Bettiza, M., & Uperiati, A. (2021). Klasifikasi status
   gizi pada pertumbuhan balita menggunakan K-Nearest Neighbor (KNN).
   *Student Online Journal, 2*(1), 106–111.
3. Dwiyanti, D. S., & Saptari, M. A. (2023). Perancangan sistem informasi
   status gizi balita (stunting) di UPTD Puskesmas Muara Satu dan Muara Dua
   menggunakan metode Naïve Bayes Classification dan K-Nearest Neighbor
   berbasis web. *Sisfo: Jurnal Ilmiah Sistem Informasi, 7*(2).
   https://doi.org/10.29103/sisfo.v7i2.14626
4. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
   Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
   Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
   Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal
   of Machine Learning Research, 12*, 2825–2830.
5. Kementerian Kesehatan Republik Indonesia. (2020). *Peraturan Menteri
   Kesehatan Republik Indonesia Nomor 2 Tahun 2020 tentang Standar
   Antropometri Anak*.

## 10. Lampiran

- Dataset mentah: [`data/dataset/data_balita.csv`](./data/dataset/data_balita.csv)
- Notebook lengkap (kode EDA, preprocessing, modeling KNN & Decision Tree,
  evaluasi, dan perbandingan): [`uas_model.ipynb`](./uas_model.ipynb)
- Grafik tambahan (distribusi kelas, confusion matrix kedua model, grafik
  performa per K) dapat dilihat langsung di output `uas_model.ipynb` setelah
  dijalankan.