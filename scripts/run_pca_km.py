#!/usr/bin/env python3
"""Run PCA and K-Means analyses."""
import numpy as np
import pickle
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
import warnings
warnings.filterwarnings('ignore')

BASE = '/home/jlu09406/iot-classifier'
OUT = os.path.join(BASE, 'analysis')
os.makedirs(OUT, exist_ok=True)

# Load
X_test = np.load(os.path.join(BASE, 'processed/X_test.npy'))
y_test = np.load(os.path.join(BASE, 'processed/y_test.npy'))
with open(os.path.join(BASE, 'processed/feature_names.pkl'), 'rb') as f:
    feature_names = pickle.load(f)
with open(os.path.join(BASE, 'processed/label_encoder.pkl'), 'rb') as f:
    le = pickle.load(f)

print(f"Loaded X_test: {X_test.shape}, y_test: {y_test.shape}")

# PCA
N_PCA = 50000
idx = np.random.RandomState(42).choice(len(X_test), size=N_PCA, replace=False)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_test[idx])
y_sub = y_test[idx]
print(f"Scaled: {X_scaled.shape}")

pca2 = PCA(n_components=2, random_state=42)
X_pca2 = pca2.fit_transform(X_scaled)
evr2 = pca2.explained_variance_ratio_
print(f"PCA 2D explained variance: {evr2.sum()*100:.2f}%")

# Scree (n_components = 50, not 100, since we only have 85 features)
n_comp = 50
pca_full = PCA(n_components=n_comp, random_state=42)
pca_full.fit(X_scaled)
evr = pca_full.explained_variance_ratio_
cumsum = np.cumsum(evr)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.bar(range(1, n_comp+1), evr, color='steelblue')
plt.xlabel('PC'); plt.ylabel('Variance Ratio'); plt.title('Individual PC Variance')
plt.xticks([1, 5, 10, 20, 30, 50])
plt.subplot(1, 2, 2)
plt.plot(range(1, n_comp+1), cumsum, 'b-')
plt.axhline(0.95, color='r', ls='--', label='95%')
plt.axhline(0.99, color='g', ls='--', label='99%')
plt.xlabel('Components'); plt.ylabel('Cumulative Variance'); plt.title('Cumulative Variance')
plt.legend()
plt.xticks([1, 5, 10, 20, 30, 50])
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'pca_scree.png'), dpi=150)
plt.close()
print("Saved: pca_scree.png")

# 2D scatter
plt.figure(figsize=(12, 10))
sc = plt.scatter(X_pca2[:, 0], X_pca2[:, 1], c=y_sub, cmap='tab20', alpha=0.3, s=5)
plt.xlabel(f'PC1 ({evr2[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({evr2[1]*100:.1f}%)')
plt.title('PCA 2D Projection of IoT Device Traffic')
plt.colorbar(sc, label='Device Type Index')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'pca_2d_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: pca_2d_scatter.png")

# K-Means
km = KMeans(n_clusters=24, random_state=42, n_init=5)
km.fit(X_pca2)
sil = silhouette_score(X_pca2, km.labels_)
ari = adjusted_rand_score(y_sub, km.labels_)
nmi = normalized_mutual_info_score(y_sub, km.labels_)
print(f"KMeans: Silhouette={sil:.4f} ARI={ari:.4f} NMI={nmi:.4f}")

# Elbow
inertias = []
for k in range(2, 25):
    km_k = KMeans(n_clusters=k, random_state=42, n_init=3)
    km_k.fit(X_pca2)
    inertias.append(km_k.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(range(2, 25)), inertias, 'bo-')
plt.xlabel('Clusters'); plt.ylabel('Inertia'); plt.title('KMeans Elbow')
plt.xticks(list(range(2, 25)))
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'kmeans_elbow.png'), dpi=150)
plt.close()
print("Saved: kmeans_elbow.png")

# Save all
results = {
    "pca": {
        "explained_variance_2d": float(evr2.sum()),
        "pc1_variance": float(evr2[0]),
        "pc2_variance": float(evr2[1]),
        "explained_variance_50d": float(cumsum[-1])
    },
    "kmeans": {
        "k": 24,
        "silhouette_score": float(sil),
        "adjusted_rand_index": float(ari),
        "normalized_mutual_info": float(nmi)
    },
    "n_components_95pct": int(np.searchsorted(cumsum, 0.95) + 1),
    "n_components_99pct": int(np.searchsorted(cumsum, 0.99) + 1),
}
with open(os.path.join(OUT, 'pca_km_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"Saved: pca_km_results.json")
print(f"\n95% variance: {results['n_components_95pct']} components")
print(f"99% variance: {results['n_components_99pct']} components")
print("\nDone!")
