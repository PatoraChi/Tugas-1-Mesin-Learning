import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score


df = pd.read_csv('yield_df.csv')
df_sayuran = df[df['Item'] == 'Sweet potatoes']

# Target Y selalu sama (0 = Rendah, 1 = Tinggi)
hasil_panen_asli = df_sayuran['hg/ha_yield'].values
batas_median = np.median(hasil_panen_asli)
Y = np.where(hasil_panen_asli > batas_median, 1, 0)

# Inisialisasi Model SVM
models = {
    'Linear': SVC(kernel='linear', C=100.0),
    'Poly': SVC(kernel='poly', degree=3, C=100.0),
    'RBF': SVC(kernel='rbf', gamma='scale', C=100.0)
}


def svm_tanpa_pca():
    print("="*50)
    print("SKENARIO 1: TANPA PCA (Input: Hujan & Suhu)")
    print("="*50)
    
    X_2D = df_sayuran[['average_rain_fall_mm_per_year', 'avg_temp']].values
    X_train, X_test, Y_train, Y_test = train_test_split(X_2D, Y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    fig, sub = plt.subplots(1, 3, figsize=(16, 5))
    plt.subplots_adjust(wspace=0.3)
    
    x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
    y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05), np.arange(y_min, y_max, 0.05))

    for (name, model), ax in zip(models.items(), sub.flatten()):
        model.fit(X_train_scaled, Y_train)
        
        # Akurasi
        acc_train = accuracy_score(Y_train, model.predict(X_train_scaled))
        acc_test = accuracy_score(Y_test, model.predict(X_test_scaled))
        print(f"Kernel {name:6} -> Akurasi Train: {acc_train*100:.1f}% | Akurasi Test: {acc_test*100:.1f}%")
        
        # Plot
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.5)
        ax.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=Y_train, cmap=plt.cm.coolwarm, edgecolors='k', s=30)
        ax.set_title(f"SVM {name} (Tanpa PCA)")
        ax.set_xlabel('Curah Hujan (Scaled)')
        ax.set_ylabel('Suhu (Scaled)')

    plt.suptitle('SKENARIO 1: 2 Input Asli (Curah Hujan & Suhu)\nTUTUP JENDELA INI UNTUK MELIHAT HASIL PCA', fontsize=14, fontweight='bold', color='red')
    plt.show() # Gambar pertama muncul, program berhenti sejenak sampai di-close


def svm_dengan_pca():
    print("\n" + "="*50)
    print("SKENARIO 2: DENGAN PCA (Input: Hujan, Suhu, Pestisida)")
    print("="*50)
    
    X_3D = df_sayuran[['average_rain_fall_mm_per_year', 'avg_temp', 'pesticides_tonnes']].values
    X_train, X_test, Y_train, Y_test = train_test_split(X_3D, Y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    print(f"Informasi yang dipertahankan PCA: {sum(pca.explained_variance_ratio_) * 100:.2f}%\n")
    
    fig,sub = plt.subplots(1, 3, figsize=(16, 5))
    plt.subplots_adjust(wspace=0.3)
    
    x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
    y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05), np.arange(y_min, y_max, 0.05))

    for (name, model), ax in zip(models.items(), sub.flatten()):
        model.fit(X_train_pca, Y_train)
        
        # Akurasi
        acc_train = accuracy_score(Y_train, model.predict(X_train_pca))
        acc_test = accuracy_score(Y_test, model.predict(X_test_pca))
        print(f"Kernel {name:6} -> Akurasi Train: {acc_train*100:.1f}% | Akurasi Test: {acc_test*100:.1f}%")
        
        # Plot
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.5)
        ax.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=Y_train, cmap=plt.cm.coolwarm, edgecolors='k', s=30)
        ax.set_title(f"SVM {name} (Dengan PCA)")
        ax.set_xlabel('Principal Component 1 (PC1)')
        ax.set_ylabel('Principal Component 2 (PC2)')

    plt.suptitle('SKENARIO 2: 3 Input direduksi dengan PCA', fontsize=14, fontweight='bold', color='blue')
    plt.show() # Gambar kedua muncul


svm_tanpa_pca()
svm_dengan_pca()