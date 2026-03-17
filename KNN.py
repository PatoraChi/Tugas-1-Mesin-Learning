import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


Buah = [('Maize',0), ('Potatoes',0), ('Rice, paddy',0), ('Sorghum',0), ('Soybeans',0), ('Wheat',0), ('Cassava',0), ('Sweet potatoes',0), ('Plantains and others',0), ('Yams',0)]
df = pd.read_csv('yield_df.csv')
df_sayuran = df['Item'].values


DataLama = df[['average_rain_fall_mm_per_year', 'avg_temp', 'pesticides_tonnes', 'hg/ha_yield']].values
# DataLama = df[['average_rain_fall_mm_per_year', 'pesticides_tonnes', 'hg/ha_yield']].values
CurahHujanSekarang = 1000
PestisidaSekarang = 120
SuhuSekarang = 34
HasilPanenSekarang = 80613

DataBaru = [[CurahHujanSekarang, SuhuSekarang, PestisidaSekarang, HasilPanenSekarang]]
# DataBaru = [[CurahHujanSekarang, PestisidaSekarang, HasilPanenSekarang]]
# NORMALISASI
scaller = MinMaxScaler()
DataLamaNorm = scaller.fit_transform(DataLama)
DataBaruNorm = scaller.transform(DataBaru)


pca = PCA(n_components=2)
DataLamaPCA = pca.fit_transform(DataLamaNorm)
DataBaruPCA = pca.transform(DataBaruNorm)

k = 3

def resetVoting():
    for i in Buah:
        Buah[Buah.index(i)] = (i[0], 0)

def VisualisasiKNN(tetangga_terdekat_index, judul_metode):
    plt.figure(figsize=(10, 6))
    colors = plt.colormaps['tab10']
    
    # Ambil koordinat 2D Data Baru hasil PCA
    PCA_Baru_X = DataBaruPCA[0][0]
    PCA_Baru_Y = DataBaruPCA[0][1]

    # Gambar titik data lama (menggunakan koordinat PCA)
    for i, (nama_buah, _) in enumerate(Buah):
        idx_buah = np.where(df_sayuran == nama_buah)
        plt.scatter(DataLamaPCA[idx_buah, 0], DataLamaPCA[idx_buah, 1], 
                    color=colors(i), label=nama_buah, alpha=0.15, s=10)

    # Gambar Titik Data Baru
    plt.scatter(PCA_Baru_X, PCA_Baru_Y, color='red', marker='*', s=500, edgecolor='black', label='Data Baru', zorder=10)
    
    # Gambar Garis ke Tetangga
    for index in tetangga_terdekat_index:
        PCA_Tetangga_X = DataLamaPCA[index, 0]
        PCA_Tetangga_Y = DataLamaPCA[index, 1]
        Tanaman_Tetangga = df_sayuran[index]
        
        # Titik hitam untuk tetangga
        plt.scatter(PCA_Tetangga_X, PCA_Tetangga_Y, color='black', s=100, edgecolors='white', zorder=5)
        
        # Garis putus-putus
        plt.plot([PCA_Baru_X, PCA_Tetangga_X], [PCA_Baru_Y, PCA_Tetangga_Y], 
                 color='black', linestyle='--', linewidth=2)
        
        # Label nama tanaman tetangga
        plt.text(PCA_Tetangga_X + 0.02, PCA_Tetangga_Y + 0.02, Tanaman_Tetangga, fontsize=10, weight='bold', color='black')

    plt.title(f'Visualisasi KNN (k={k}): {judul_metode}\n(PCA: Rangkuman 4 Dimensi Jadi 2D)', fontsize=14)
    plt.xlabel('Principal Component 1 (Rangkuman Fitur Dominan 1)', fontsize=12)
    plt.ylabel('Principal Component 2 (Rangkuman Fitur Dominan 2)', fontsize=12)
    
    leg = plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    for lh in leg.legend_handles: 
        lh.set_alpha(1)
        
    plt.tight_layout()
    plt.show()



# --- METODE EUCLIDEAN ---
def Euclidean():
    print("--- EUCLIDEAN ---")
    dEuclideanNorm = np.sqrt((DataLamaNorm[:, 0] - DataBaruNorm[0][0])**2 + (DataLamaNorm[:, 1] - DataBaruNorm[0][1])**2 + (DataLamaNorm[:, 2] - DataBaruNorm[0][2])**2 + (DataLamaNorm[:, 3] - DataBaruNorm[0][3])**2)
    dEuclidean = np.sqrt((DataLama[:, 0] - DataBaru[0][0])**2 + (DataLama[:, 1] - DataBaru[0][1])**2 + (DataLama[:, 2] - DataBaru[0][2])**2 + (DataLama[:, 3] - DataBaru[0][3])**2)
    
    tetangga_terdekat_indexEuclidean = np.argsort(dEuclidean)[:k]
    tetangga_terdekat_indexEuclideanNorm = np.argsort(dEuclideanNorm)[:k]
    
    # Tanpa Normalisasi
    for i in range(k):
        for buah in Buah:
            if df_sayuran[tetangga_terdekat_indexEuclidean[i]] == buah[0]:
                Buah[Buah.index(buah)] = (buah[0], buah[1] + 1)
                
    Prediksi_jenis_tanaman = max(Buah, key=lambda x: x[1])[0]
    
    print(f"Prediksi (Tanpa Normalisasi): {Prediksi_jenis_tanaman}")
    VisualisasiKNN(tetangga_terdekat_indexEuclidean, "Metode Euclidean (Tanpa Normalisasi)")
    resetVoting()

    # Dengan Normalisasi
    for i in range(k):
        for buah in Buah:
            if df_sayuran[tetangga_terdekat_indexEuclideanNorm[i]] == buah[0]:
                Buah[Buah.index(buah)] = (buah[0], buah[1] + 1)
    Prediksi_jenis_tanaman = max(Buah, key=lambda x: x[1])[0]
    print(f"Prediksi (Dengan Normalisasi): {Prediksi_jenis_tanaman}\n")
    VisualisasiKNN(tetangga_terdekat_indexEuclideanNorm, "Metode Euclidean (Dengan Normalisasi)")
    resetVoting()

# --- METODE MANHATTAN ---
def Manhattan():
    print("--- MANHATTAN ---")
    dManhattan = np.abs(DataLama[:, 0] - DataBaru[0][0]) + np.abs(DataLama[:, 1] - DataBaru[0][1]) + np.abs(DataLama[:, 2] - DataBaru[0][2]) + np.abs(DataLama[:, 3] - DataBaru[0][3])
    dManhattanNorm = np.abs(DataLamaNorm[:, 0] - DataBaruNorm[0][0]) + np.abs(DataLamaNorm[:, 1] - DataBaruNorm[0][1]) + np.abs(DataLamaNorm[:, 2] - DataBaruNorm[0][2]) + np.abs(DataLamaNorm[:, 3] - DataBaruNorm[0][3])
    
    tetangga_terdekat_indexManhattan = np.argsort(dManhattan)[:k]
    tetangga_terdekat_indexManhattanNorm = np.argsort(dManhattanNorm)[:k]
    
    # Tanpa Normalisasi
    for i in range(k):
        for buah in Buah:
            if df_sayuran[tetangga_terdekat_indexManhattan[i]] == buah[0]:
                Buah[Buah.index(buah)] = (buah[0], buah[1] + 1)
    Prediksi_jenis_tanaman = max(Buah, key=lambda x: x[1])[0]
    print(f"Prediksi (Tanpa Normalisasi): {Prediksi_jenis_tanaman}")
    VisualisasiKNN(tetangga_terdekat_indexManhattan, "Metode Manhattan (Tanpa Normalisasi)")
    resetVoting()

    # Dengan Normalisasi
    for i in range(k):
        for buah in Buah:
            if df_sayuran[tetangga_terdekat_indexManhattanNorm[i]] == buah[0]:
                Buah[Buah.index(buah)] = (buah[0], buah[1] + 1)
    Prediksi_jenis_tanaman = max(Buah, key=lambda x: x[1])[0]
    print(f"Prediksi (Dengan Normalisasi): {Prediksi_jenis_tanaman}\n")
    VisualisasiKNN(tetangga_terdekat_indexManhattanNorm, "Metode Manhattan (Dengan Normalisasi)")
    resetVoting()

# --- METODE COSINE ---
def Cosine():
    print("--- COSINE ---")
    LamaDotBaru = np.dot(DataLama, DataBaru[0])
    NormLama = np.linalg.norm(DataLama, axis=1)
    NormBaru = np.linalg.norm(DataBaru[0])
    similarityCosine = LamaDotBaru / (NormLama * NormBaru)
    dCosine = 1 - similarityCosine

    LamaDotBaruNorm = np.dot(DataLamaNorm, DataBaruNorm[0])
    NormLamaNorm = np.linalg.norm(DataLamaNorm, axis=1)
    NormBaruNorm = np.linalg.norm(DataBaruNorm[0])
    similarityCosineNorm = LamaDotBaruNorm / (NormLamaNorm * NormBaruNorm)
    dCosineNorm = 1 - similarityCosineNorm

    tetangga_terdekat_indexCosine = np.argsort(dCosine)[:k]
    tetangga_terdekat_indexCosineNorm = np.argsort(dCosineNorm)[:k]
    
    # Tanpa Normalisasi
    for i in range(k):
        for buah in Buah:
            if df_sayuran[tetangga_terdekat_indexCosine[i]] == buah[0]:
                Buah[Buah.index(buah)] = (buah[0], buah[1] + 1)
    Prediksi_jenis_tanaman = max(Buah, key=lambda x: x[1])[0]
    print(f"Prediksi (Tanpa Normalisasi): {Prediksi_jenis_tanaman}")
    VisualisasiKNN(tetangga_terdekat_indexCosine, "Metode Cosine (Tanpa Normalisasi)")
    resetVoting()

    # Dengan Normalisasi
    for i in range(k):
        for buah in Buah:
            if df_sayuran[tetangga_terdekat_indexCosineNorm[i]] == buah[0]:
                Buah[Buah.index(buah)] = (buah[0], buah[1] + 1)
    Prediksi_jenis_tanaman = max(Buah, key=lambda x: x[1])[0]
    print(f"Prediksi (Dengan Normalisasi): {Prediksi_jenis_tanaman}\n")
    VisualisasiKNN(tetangga_terdekat_indexCosineNorm, "Metode Cosine (Dengan Normalisasi)")
    resetVoting()

# --- EKSEKUSI ---
Euclidean()
Manhattan()
Cosine()
print("Selesai memproses semua metode!")