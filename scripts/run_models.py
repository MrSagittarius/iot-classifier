#!/usr/bin/env python3
"""Run all model analyses with smaller samples for speed."""
import numpy as np
import pickle
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_class_weight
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

# Load RF model
with open(os.path.join(BASE, 'models/iot_classifier_v2.pkl'), 'rb') as f:
    rf = pickle.load(f)

# Small stratified sample for training models
N = 50000  # 50K samples total
sample_per_class = N // len(le.classes_)
X_tr, y_tr = [], []
for cls in range(len(le.classes_)):
    mask = np.where(y_test == cls)[0]
    n = min(sample_per_class, len(mask))
    idx = np.random.RandomState(42).choice(mask, size=n, replace=False)
    X_tr.append(X_test[idx])
    y_tr.append(y_test[idx])
X_tr = np.vstack(X_tr)
y_tr = np.concatenate(y_tr)
print(f"Training sample: {X_tr.shape}")

results = {}

# --- 1. LOGISTIC REGRESSION (baseline) ---
print("\n=== LOGISTIC REGRESSION (baseline) ===")
lr = LogisticRegression(max_iter=500, class_weight='balanced', solver='lbfgs', random_state=42)
lr.fit(X_tr, y_tr)
y_lr = lr.predict(X_test)
lr_res = {
    "accuracy": float(accuracy_score(y_test, y_lr)),
    "f1_weighted": float(f1_score(y_test, y_lr, average='weighted', zero_division=0)),
    "f1_macro": float(f1_score(y_test, y_lr, average='macro', zero_division=0)),
    "precision": float(precision_score(y_test, y_lr, average='weighted', zero_division=0)),
    "recall": float(recall_score(y_test, y_lr, average='weighted', zero_division=0)),
}
results['logistic_regression'] = lr_res
print(f"  Acc={lr_res['accuracy']:.4f} F1w={lr_res['f1_weighted']:.4f} F1m={lr_res['f1_macro']:.4f}")

# --- 2. DECISION TREE ---
print("\n=== DECISION TREE ===")
dt = DecisionTreeClassifier(max_depth=30, min_samples_split=10, min_samples_leaf=5,
                            class_weight='balanced', random_state=42)
dt.fit(X_tr, y_tr)
y_dt = dt.predict(X_test)
dt_res = {
    "accuracy": float(accuracy_score(y_test, y_dt)),
    "f1_weighted": float(f1_score(y_test, y_dt, average='weighted', zero_division=0)),
    "f1_macro": float(f1_score(y_test, y_dt, average='macro', zero_division=0)),
    "n_nodes": int(dt.tree_.node_count),
}
results['decision_tree'] = dt_res
print(f"  Acc={dt_res['accuracy']:.4f} F1w={dt_res['f1_weighted']:.4f} F1m={dt_res['f1_macro']:.4f}")

# --- 3. RANDOM FOREST (final) ---
print("\n=== RANDOM FOREST (final) ===")
y_rf = rf.predict(X_test)
rf_res = {
    "accuracy": float(accuracy_score(y_test, y_rf)),
    "f1_weighted": float(f1_score(y_test, y_rf, average='weighted', zero_division=0)),
    "f1_macro": float(f1_score(y_test, y_rf, average='macro', zero_division=0)),
}
results['random_forest'] = rf_res
print(f"  Acc={rf_res['accuracy']:.4f} F1w={rf_res['f1_weighted']:.4f} F1m={rf_res['f1_macro']:.4f}")

# --- 4. OVERFITTING ANALYSIS ---
print("\n=== OVERFITTING ANALYSIS ===")
overfit = {}
for name, model in [('logistic_regression', lr), ('decision_tree', dt), ('random_forest', rf)]:
    tr_pred = model.predict(X_tr)
    te_pred = model.predict(X_test)
    tr_acc = accuracy_score(y_tr, tr_pred)
    te_acc = accuracy_score(y_test, te_pred)
    gap = tr_acc - te_acc
    overfit[name] = {"train_acc": float(tr_acc), "test_acc": float(te_acc), "gap": float(gap)}
    print(f"  {name}: Train={tr_acc:.4f} Test={te_acc:.4f} Gap={gap:.4f}")

with open(os.path.join(OUT, 'overfitting_analysis.json'), 'w') as f:
    json.dump(overfit, f, indent=2)

# --- 5. PCA ---
print("\n=== PCA ===")
N_PCA = 50000
idx = np.random.RandomState(42).choice(len(X_test), size=N_PCA, replace=False)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_test[idx])
y_sub = y_test[idx]

pca2 = PCA(n_components=2, random_state=42)
X_pca2 = pca2.fit_transform(X_scaled)
evr2 = pca2.explained_variance_ratio_
print(f"PCA 2D explained variance: {evr2.sum()*100:.2f}%")

# Scree
n_comp = 100
pca_full = PCA(n_components=n_comp, random_state=42)
pca_full.fit(X_scaled)
evr = pca_full.explained_variance_ratio_
cumsum = np.cumsum(evr)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.bar(range(1, n_comp+1), evr, color='steelblue')
plt.xlabel('PC'); plt.ylabel('Variance Ratio'); plt.title('Individual PC Variance')
plt.subplot(1, 2, 2)
plt.plot(range(1, n_comp+1), cumsum, 'b-')
plt.axhline(0.95, color='r', ls='--', label='95%')
plt.xlabel('Components'); plt.ylabel('Cumulative Variance'); plt.title('Cumulative Variance')
plt.legend()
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

# --- 6. K-MEANS ---
print("\n=== K-MEANS ===")
km = KMeans(n_clusters=24, random_state=42, n_init=5)
km.fit(X_pca2)

from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
sil = silhouette_score(X_pca2, km.labels_)
ari = adjusted_rand_score(y_sub, km.labels_)
nmi = normalized_mutual_info_score(y_sub, km.labels_)

km_res = {
    "k": 24,
    "silhouette_score": float(sil),
    "adjusted_rand_index": float(ari),
    "normalized_mutual_info": float(nmi),
}
print(f"  Silhouette={sil:.4f} ARI={ari:.4f} NMI={nmi:.4f}")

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

# --- 7. FEATURE IMPORTANCE (top 20) ---
print("\n=== FEATURE IMPORTANCE (Top 20) ===")
fi = rf.feature_importances_
fi_sorted = np.argsort(fi)[::-1][:20]
for i, idx2 in enumerate(fi_sorted):
    print(f"  {i+1:>2}. {feature_names[idx2]}: {fi[idx2]*100:.2f}%")

# --- 8. SAVE ALL ---
all_results = {
    "models": results,
    "overfitting": overfit,
    "pca": {"explained_variance_2d": float(evr2.sum())},
    "kmeans": km_res,
    "top_features": [(feature_names[i], float(fi[i])) for i in fi_sorted],
}
with open(os.path.join(OUT, 'all_analysis_results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

# Per-class reports
with open(os.path.join(OUT, 'lr_classification_report.txt'), 'w') as f:
    f.write(classification_report(y_test, y_lr, target_names=le.classes_, zero_division=0))
with open(os.path.join(OUT, 'dt_classification_report.txt'), 'w') as f:
    f.write(classification_report(y_test, y_dt, target_names=le.classes_, zero_division=0))
with open(os.path.join(OUT, 'rf_classification_report.txt'), 'w') as f:
    f.write(classification_report(y_test, y_rf, target_names=le.classes_, zero_division=0))

print("\n" + "=" * 60)
print("ALL DONE. Summary:")
print("=" * 60)
for name, res in results.items():
    print(f"  {name:<25} Acc={res['accuracy']:.4f} F1w={res['f1_weighted']:.4f} F1m={res['f1_macro']:.4f}")
print(f"\nFiles in {OUT}:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f}")
