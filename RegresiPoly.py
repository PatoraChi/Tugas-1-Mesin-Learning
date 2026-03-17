import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

Buah = ['Maize', 'Potatoes', 'Rice, paddy', 'Sorghum', 'Soybeans', 'Wheat', 'Cassava', 'Sweet potatoes', 'Plantains and others', 'Yams']
df = pd.read_csv('yield_df.csv')
# Mengambil Sweet potatoes (indeks 7)
df_sayuran = df[df['Item'] == Buah[7]]

CurahHujan = df_sayuran['average_rain_fall_mm_per_year'].values
Suhu = df_sayuran['avg_temp'].values
Pestisida = df_sayuran['pesticides_tonnes'].values
HasilPanen = df_sayuran['hg/ha_yield'].values

bias = np.ones(len(CurahHujan))

CurahHujanSekarang = 2000
SuhuSekarang = 25
PestisidaSekarang = 10

def PrediksiHujanSuhu():
    CurahHujan2 = CurahHujan ** 2
    Suhu2 = Suhu ** 2
    Suhu_CurahHujan = Suhu * CurahHujan
    X = np.column_stack((bias, CurahHujan, Suhu, CurahHujan2, Suhu2, Suhu_CurahHujan))
    Y = HasilPanen.reshape(-1, 1)
    Xt = X.T
    XtX = Xt.dot(X)
    XtY = Xt.dot(Y)
    EliminasiGauss = np.linalg.solve(XtX, XtY)
    b0, b1, b2, b3, b4, b5 = EliminasiGauss.flatten()
    print(b0, b1, b2, b3, b4, b5)
    
    HasilPanenPrediksi = b0 + b1 * CurahHujanSekarang + b2 * SuhuSekarang + b3 * CurahHujanSekarang**2 + b4 * SuhuSekarang**2 + b5 * SuhuSekarang * CurahHujanSekarang
    print(f"Prediksi hasil panen {df_sayuran['Item'].iloc[0]} untuk curah hujan {CurahHujanSekarang} mm dan suhu {SuhuSekarang} °C \nadalah: {HasilPanenPrediksi:.2f} hg/ha\n")
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. Buat jaring-jaring (x_surf, y_surf) TERLEBIH DAHULU
    x_surf = np.linspace(CurahHujan.min(), CurahHujan.max(), 20)
    y_surf = np.linspace(Suhu.min(), Suhu.max(), 20)
    x_surf, y_surf = np.meshgrid(x_surf, y_surf)
    
    # 2. Hitung z_surf dengan rumus POLINOMIAL (b0 sampai b5)
    z_surf = b0 + (b1 * x_surf) + (b2 * y_surf) + (b3 * x_surf**2) + (b4 * y_surf**2) + (b5 * y_surf * x_surf)

    ax.plot_surface(x_surf, y_surf, z_surf, color='red', alpha=0.3)
    ax.scatter(CurahHujan, Suhu, HasilPanen, color='blue', label='Data Aktual (Sweet potatoes)', alpha=0.5)
    ax.scatter(CurahHujanSekarang, SuhuSekarang, HasilPanenPrediksi, color='red', label='Prediksi', alpha=0.5)
    ax.set_xlabel('Curah Hujan (mm/tahun)')
    ax.set_ylabel('Suhu Rata-rata (°C)')
    ax.set_zlabel('Hasil Panen (hg/ha)')
    ax.set_title('Regresi Polinomial 3D: Curah Hujan & Suhu')
    ax.legend()


def PrediksiHujanPestisida():
    CurahHujan2 = CurahHujan ** 2
    Pestisida2 = Pestisida ** 2
    Pestisida_CurahHujan = Pestisida * CurahHujan
    X = np.column_stack((bias, CurahHujan, Pestisida, CurahHujan2, Pestisida2, Pestisida_CurahHujan))
    Y = HasilPanen.reshape(-1, 1)
    Xt = X.T
    XtX = Xt.dot(X)
    XtY = Xt.dot(Y)
    EliminasiGauss = np.linalg.solve(XtX, XtY)
    b0, b1, b2, b3, b4, b5 = EliminasiGauss.flatten()
    print(b0, b1, b2, b3, b4, b5)
    HasilPanenPrediksi = b0 + b1 * CurahHujanSekarang + b2 * PestisidaSekarang + b3 * CurahHujanSekarang**2 + b4 * PestisidaSekarang**2 + b5 * PestisidaSekarang * CurahHujanSekarang
    print(f"Prediksi hasil panen {df_sayuran['Item'].iloc[0]} untuk curah hujan {CurahHujanSekarang} mm dan pestisida {PestisidaSekarang} tonnes \nadalah: {HasilPanenPrediksi:.2f} hg/ha\n")
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. Buat jaring-jaring MENGGUNAKAN PESTISIDA, bukan Suhu
    x_surf = np.linspace(CurahHujan.min(), CurahHujan.max(), 20)
    y_surf = np.linspace(Pestisida.min(), Pestisida.max(), 20)
    x_surf, y_surf = np.meshgrid(x_surf, y_surf)
    
    # 2. Hitung z_surf dengan rumus POLINOMIAL
    z_surf = b0 + (b1 * x_surf) + (b2 * y_surf) + (b3 * x_surf**2) + (b4 * y_surf**2) + (b5 * y_surf * x_surf)

    ax.plot_surface(x_surf, y_surf, z_surf, color='green', alpha=0.3) # Aku ganti hijau agar beda
    ax.scatter(CurahHujan, Pestisida, HasilPanen, color='blue', label='Data Aktual (Sweet potatoes)', alpha=0.5)
    ax.scatter(CurahHujanSekarang, PestisidaSekarang, HasilPanenPrediksi, color='red', label='Prediksi', alpha=0.5)
   
    ax.set_xlabel('Curah Hujan (mm/tahun)')
    ax.set_ylabel('Pestisida (tonnes)') # Label diubah
    ax.set_zlabel('Hasil Panen (hg/ha)')
    ax.set_title('Regresi Polinomial 3D: Curah Hujan & Pestisida')
    ax.legend()


# Memanggil kedua fungsi
PrediksiHujanSuhu()
PrediksiHujanPestisida()

# Menampilkan grafik (akan muncul 2 jendela secara bersamaan)
plt.show()