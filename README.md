# Laporan Proyek Machine Learning
Nama : Muhammad Rafiqi Raihan Imaratul Huda

## Domain Proyek

Tempat tinggal merupakan kebutuhan paling mendasar dari manusia dimana tempat tinggal diperlukan untuk berlindung dan menetap. Ada berbagai jenis tempat tinggal seperti rumah dan apartemen. tempat tinggal ini memiliki nilai yang berdasarkan fitur dan karakteristik yang dimiliki oleh tempat tinggal tersebut, seperti lokasi, luas, jumlah kamar, jumlah kamar mandi, serta properti yang tersedia di tempat tersebut.

Harga dari setiap rumah diukur berdasarkan nilai yang dimiliki oleh rumah tersebut. Namun harga rumah sering tidak menentu setiap waktunya dan sulit untuk melakukan prediksi akurat secara manual. Oleh karena itu perusahaan harus membuat suatu sistem teknologi untuk membantu memprediksi harga rumah dengan presisi dan tepat.

Untuk melaksanakan sistem tersebut perlu membuat sistem dengan model machine learning. Diharapkan model ini mampu memperdiksi harga dengan presisi dan tepat sesuai dengan harga pasar. Prediksi ini nantinya juga bisa dugunakan oleh perusahaan untuk referensi dalam menyewa rumah supaya mendapatkan harga yang mampu memberikan keuntungan bagi perusahaan.


## Business Understanding

Proyek ini dibangun untuk perusahaan dengan karakteristik seperti berikut:
- Perusahaan membeli atau menjual rumah dan apartemen kemudian menyewakan kepada konsumen.


### Problem Statements

- Fitur apa yang paling berpengaruh terhadap harga sewa rumah atau apartemen?
- Bagaimana cara memproses data agar dapat dilatih dengan baik oleh model?
- Berapa harga sewa rumah di pasaran berdasarkan karakteristik tertentu?

### Goals

- Mengetahui fitur yang paling berpengaruh pada harga sewa rumah atau apartemen.
- Melakukan persiapan data untuk dapat dilatih oleh model.
- Membuat model machine learning yang dapat memprediksi harga sewa rumah seakurat mungkin berdasarkan karakteristik tertentu.


## Data Understanding
Dataset yang digunakan dalam proyek ini merupakan harga sewa rumah dengan berbagai karakteristik di India. Dataset ini dapat di download di [House Rent Prediction Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset).

Berikut informasi pada dataset :

 + Dataset memiliki format CSV (Comma-Seperated Values).
 + Dataset memiliki 4746 sample dengan 12 fitur.
 + Dataset memiliki 4 fitur bertipe int64 dan 8 fitur bertipe object.
 + Tidak ada missing value dalam dataset.

### Variabel-variabel pada House Rent Prediction Dataset adalah sebagai berikut:
- Posted On: Tanggal data diposting.
- BHK: Jumlah dari kamar tidur, aula, dan dapur.
- Rent: Harga sewa dari rumah/apartemen.
- Size: Luas dari rumah/apartemen dalam square feet (sqft).
- Floor: Letak dan jumlah lantai rumah/apartemen.
- Area Type: Ukuran dari rumah dalam kategori Super Area atau Carpet Area atau Build Area.
- Area Locality: Lokasi rumah/apartemen.
- City: Kota dimana rumah/apartemen berada.
- Furnishing Status: Status perabotan rumah/apartemen, baik Furnished atau Semi-Furnished atau Unfurnished.
- Tenant Preferred: Jenis penyewa yang diutamakan pemilik atau agen.
- Bathroom: Jumlah kamar mandi.
- Point of Contact: Kontak yang dihubungi untuk informasi lebih lanjut mengenai rumah/apartemen.


## Data Preparation
- One Hot Encoding
  One hot encoding adalah teknik mengubah data kategorik menjadi data numerik dimana setiap kategori menjadi kolom baru dengan nilai 0 atau 1. Fitur yang akan diubah menjadi numerik pada proyek ini adalah Area Type, City, Furnishing Status, dan Tenant Preferred.

- Train Test Split
  Train test split aja proses membagi data menjadi data latih dan data uji. Data latih akan digunakan untuk membangun model, sedangkan data uji akan digunakan untuk menguji performa model. Pada proyek ini dataset sebesar 3696 dibagi menjadi 3511 untuk data latih dan 185 untuk data uji.

- Standarisasi
  Algoritma machine learning akan memiliki performa lebih baik dan bekerja lebih cepat jika dimodelkan dengan data seragam yang memiliki skala relatif sama. Salah satu teknik normalisasi yang digunakan pada proyek ini adalah Standarisasi dengan sklearn.preprocessing.StandardScaler.


## Modeling
Algoritma Penelitian ini melakukan pemodelan dengan 3 algoritma, yaitu K-Nearest Neighbour, Random Forest.

  + K-Nearest Neighbour
    K-Nearest Neighbour bekerja dengan membandingkan jarak satu sampel ke sampel pelatihan lain dengan memilih sejumlah k tetangga terdekat. Proyek ini menggunakan [sklearn.neighbors.KNeighborsRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html) dengan memasukkan X_train dan y_train dalam membangun model. Parameter yang digunakan pada proyek ini adalah :
    + `n_neighbors` = Jumlah k tetangga tedekat.
       Parameter yang saya gunakan adalah 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15.

  + Random Forest
    Algoritma random forest adalah teknik dalam machine learning dengan metode ensemble. Teknik ini beroperasi dengan membangun banyak decision tree pada waktu pelatihan. Proyek ini menggunakan [sklearn.ensemble.RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html) dengan memasukkan X_train dan y_train dalam membangun model. Parameter yang digunakan pada proyek ini adalah :
    + `n_estimators` = Jumlah maksimum estimator   di mana boosting dihentikan.
      Parameter yang saya gunakan adalah 25, 50, 75, 100.
    + `max_depth` = Kedalaman maksimum setiap tree.
      Parameter yang saya gunakan adalah 8, 16, 32, 64.
    + `random_state` = Mengontrol seed acak yang diberikan pada setiap base_estimator pada setiap iterasi boosting.
      Parameter yang saya gunakan adalah 11, 33, 55, 77.

  + Adaboost
    AdaBoost juga disebut Adaptive Boosting adalah teknik dalam machine learning dengan metode ensemble.  Algoritma yang paling umum digunakan dengan AdaBoost adalah pohon keputusan (decision trees) satu tingkat yang berarti memiliki pohon Keputusan dengan hanya 1 split. Pohon-pohon ini juga disebut Decision Stumps. Algoritma ini bertujuan untuk meningkatkan performa atau akurasi prediksi dengan cara menggabungkan beberapa model sederhana dan dianggap lemah (weak learners) secara berurutan sehingga membentuk suatu model yang kuat (strong ensemble learner). Proyek ini menggunakan [sklearn.ensemble.AdaBoostRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostRegressor.html) dengan memasukkan X_train dan y_train dalam membangun model. Parameter yang digunakan pada proyek ini adalah :
    + `n_estimators` = Jumlah maksimum estimator di mana boosting dihentikan.
      Parameter yang saya gunakan adalah 25, 50, 75, 100.
    + `learning_rate` = Learning rate memperkuat kontribusi setiap regressor. 0.1, 0.05, 0.01, 0.05, 0.001.
    + `random_state` = Mengontrol seed acak yang diberikan pada setiap base_estimator pada setiap iterasi boosting.
    Parameter yang saya gunakan adalah 11, 33, 55, 77.

  + Hyperparameter Tuning (Grid Search)
    Hyperparameter tuning adalah cara untuk mendapatkan parameter terbaik dari algoritma dalam membangun model. Salah satu teknik dalam hyperparameter tuning yang digunakan dalam proyek ini adalah grid search. Berikut adalah hasil dari Grid Search pada proyek ini :

    | model    | best_params                                                     |
    |----------|-----------------------------------------------------------------|
    | knn      | {'n_neighbors': 7}                                              |
    | rf       | {'max_depth': 8, 'n_estimators': 25, 'random_stste': 11}        |
    | boosting | {'learning_rate': 0.1, 'n_estimators': 100, 'random_state': 77} |

## Evaluation
Metrik evaluasi yang digunakan pada proyek ini adalah akurasi dan mean squared error (MSE). Akurasi menentukan tingkat kemiripan antara hasil prediksi dengan nilai yang sebenarnya (y_test). Mean squared error (MSE) mengukur error dalam model statistik dengan cara menghitung rata-rata error dari kuadrat hasil aktual dikurang hasil prediksi.

Berikut formulan MSE :
![MSE](https://github.com/rafiqiraihan/Machine-Learning-Terapan/assets/108949623/6541ebc2-708c-42ea-9b29-ec8b9bb100b6)


Berikut hasil evaluasi pada proyek ini :

+ Akurasi
  | model    | accuracy |
  |----------|----------|
  | knn      | 0.726775 |
  | boosting | 0.899616 |
  | rf       | 0.927534 |

+ Mean Squared Error(MSE)

  ![hasil evaluation](https://github.com/rafiqiraihan/Machine-Learning-Terapan/assets/108949623/3bf2cb52-fbe4-4433-a682-85a17532b3a6)

  


Dari hasil tersebut dapat dilihat bahwa model dengan algoritma Random Forest memiliki akurasi lebih tinggi tinggi dan tingkat error lebih kecil dibandingkan algoritma lainnya dalam proyek ini.


