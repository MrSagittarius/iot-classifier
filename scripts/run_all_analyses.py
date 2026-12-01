#!/usr/bin/env python3
"""
Run all analyses required by project requirements:
1. EDA with visualizations
2. Logistic Regression baseline
3. Decision Tree
4. PCA (dimensionality reduction + clustering)
5. K-Means
6. Model comparison table
"""
import numpy as np
import pandas as pd
import pickle
import os
import json
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                             recall_score, classification_report, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
import warnings
warnings.filterwarnings('ignore')

BASE = '/home/jlu09406/iot-classifier'
OUT = os.path.join(BASE, 'analysis')
os.makedirs(OUT, exist_ok=True)

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

# Load processed data
X_train = np.load(os.path.join(BASE, 'processed/X_train.npy'))
X_test = np.load(os.path.join(BASE, 'processed/X_test.npy'))
y_train = np.load(os.path.join(BASE, 'processed/y_train.npy'))
y_test = np.load(os.path.join(BASE, 'processed/y_test.npy'))

with open(os.path.join(BASE, 'processed/feature_names.pkl'), 'rb') as f:
    feature_names = pickle.load(f)
with open(os.path.join(BASE, 'processed/label_encoder.pkl'), 'rb') as f:
    le = pickle.load(f)

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Classes: {len(le.classes_)}")
print(f"Features: {len(feature_names)}")

# Use a sample for models that are memory-intensive (LogReg, DT)
# 200K samples per class is enough for a good baseline
sample_size = min(200000, len(y_train) // 5)
# Stratified sample
from sklearn.utils import resample
X_sample, y_sample = [], []
for cls in range(len(le.classes_)):
    mask = y_train == cls
    n = min(sample_size, mask.sum())
    idx = np.where(mask)[0]
    chosen = np.random.RandomState(42).choice(idx, size=n, replace=False)
    X_sample.append(X_train[chosen])
    y_sample.append(y_train[chosen])
X_train_s = np.vstack(X_sample)
y_train_s = np.concatenate(y_sample)
print(f"Sampled training data: {X_train_s.shape}")

# =================================================================
# SECTION 1: EDA
# =================================================================
print("\n" + "=" * 60)
print("SECTION 1: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1a. Class distribution
plt.figure(figsize=(14, 5))
counts = np.bincount(y_test, minlength=len(le.classes_))
xpos = np.arange(len(le.classes_))
bars = plt.bar(xpos, counts, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(le.classes_))))
plt.xticks(xpos, le.classes_, rotation=60, ha='right', fontsize=7)
plt.ylabel('Number of Samples')
plt.title('Device Type Distribution (Test Set)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'eda_01_class_distribution.png'), dpi=150)
plt.close()
print("Saved: eda_01_class_distribution.png")

# 1b. Feature correlation heatmap (top 20 features)
from sklearn.feature_selection import mutual_info_classif
# Use a small subset for speed
small_idx = np.random.RandomState(42).choice(len(X_test), size=5000, replace=False)
X_small = X_test[small_idx]
y_small = y_test[small_idx]

mi = mutual_info_classif(X_small, y_small, random_state=42)
top_features = np.argsort(mi)[::-1][:20]
top_names = [feature_names[i] for i in top_features]
mi_top = mi[top_features]

corr = np.corrcoef(X_small[:, top_features].T)
plt.figure(figsize=(12, 10))
sns.heatmap(corr, xticklabels=top_names, yticklabels=top_names, 
            annot=False, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=0.5)
plt.title('Feature Correlation Heatmap (Top 20 Features by Mutual Info)')
plt.xticks(rotation=60, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'eda_02_correlation_heatmap.png'), dpi=150)
plt.close()
print("Saved: eda_02_correlation_heatmap.png")

# 1c. Feature distribution plots
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, idx in enumerate(top_features[:6]):
    ax = axes[i]
    data = X_small[:, idx]
    # Handle large values
    data = data[~np.isinf(data)]
    if len(data) > 10000:
        data = data[np.random.RandomState(42).choice(len(data), 10000, replace=False)]
    ax.hist(data, bins=50, density=True, alpha=0.7, color='steelblue')
    ax.set_title(f'{feature_names[idx]}', fontsize=9)
    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
for j in range(6, len(axes)):
    axes[j].set_visible(False)
plt.suptitle('Feature Distributions (Top Features)', fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'eda_03_feature_distributions.png'), dpi=150)
plt.close()
print("Saved: eda_03_feature_distributions.png")

# 1d. Missing values check
missing = np.isnan(X_train).sum(axis=0)
missing_pct = missing / len(X_train) * 100
missing_df = pd.DataFrame({'feature': feature_names, 'missing_count': missing, 'missing_pct': missing_pct})
missing_df = missing_df[missing_df['missing_count'] > 0]
print(f"\nMissing values in training data: {missing_df['missing_count'].sum()} total cells")
if len(missing_df) > 0:
    print(missing_df.to_string(index=False))

# EDA summary text
eda_summary = {
    "class_distribution": {le.classes_[i]: int(counts[i]) for i in range(len(counts))},
    "top_features_by_mi": list(zip(top_names, [float(m) for m in mi_top])),
    "missing_values": {
        "total_missing_cells": int(missing_df['missing_count'].sum()) if len(missing_df) > 0 else 0,
        "features_with_missing": int((missing > 0).sum())
    },
    "feature_correlation_note": "Strong correlations exist between timing-related features (IAT variants) and byte-count features"
}
with open(os.path.join(OUT, 'eda_summary.json'), 'w') as f:
    json.dump(eda_summary, f, indent=2)
print("Saved: eda_summary.json")

# =================================================================
# SECTION 2: BASELINE - LOGISTIC REGREGATION
# =================================================================
print("\n" + "=" * 60)
print("SECTION 2: BASELINE MODEL (LOGISTIC REGRESSION)")
print("=" * 60)

# Compute class weights
from sklearn.utils.class_weight import compute_class_weight
weights = compute_class_weight('balanced', classes=np.unique(y_train_s), y=y_train_s)
class_weight = dict(zip(np.unique(y_train_s), weights))

lr = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    solver='saga',
    random_state=42,
    n_jobs=-1,
    C=1.0
)
print("Training Logistic Regression (baseline)...")
lr.fit(X_train_s, y_train_s)

y_pred_lr = lr.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr, average='weighted', zero_division=0)
f1_macro_lr = f1_score(y_test, y_pred_lr, average='macro', zero_division=0)
precision_lr = precision_score(y_test, y_pred_lr, average='weighted', zero_division=0)
recall_lr = recall_score(y_test, y_pred_lr, average='weighted', zero_division=0)

print(f"\nLogistic Regression (Baseline) Results:")
print(f"  Accuracy:  {acc_lr:.4f} ({acc_lr*100:.1f}%)")
print(f"  F1 Weighted: {f1_lr:.4f}")
print(f"  F1 Macro:    {f1_macro_lr:.4f}")
print(f"  Precision:   {precision_lr:.4f}")
print(f"  Recall:      {recall_lr:.4f}")

lr_results = {
    "accuracy": float(acc_lr),
    "f1_weighted": float(f1_lr),
    "f1_macro": float(f1_macro_lr),
    "precision": float(precision_lr),
    "recall": float(recall_lr)
}
with open(os.path.join(OUT, 'lr_baseline_results.json'), 'w') as f:
    json.dump(lr_results, f, indent=2)

# Per-class for LR
lr_report = classification_report(y_test, y_pred_lr, target_names=le.classes_, zero_division=0)
with open(os.path.join(OUT, 'lr_baseline_report.txt'), 'w') as f:
    f.write(lr_report)
print("Saved: lr_baseline_results.json, lr_baseline_report.txt")

# =================================================================
# SECTION 3: DECISION TREE
# =================================================================
print("\n" + "=" * 60)
print("SECTION 3: DECISION TREE")
print("=" * 60)

dt = DecisionTreeClassifier(
    max_depth=30,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42
)
print("Training Decision Tree...")
dt.fit(X_train_s, y_train_s)

y_pred_dt = dt.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)
f1_dt = f1_score(y_test, y_pred_dt, average='weighted', zero_division=0)
f1_macro_dt = f1_score(y_test, y_pred_dt, average='macro', zero_division=0)

print(f"\nDecision Tree Results:")
print(f"  Accuracy:  {acc_dt:.4f} ({acc_dt*100:.1f}%)")
print(f"  F1 Weighted: {f1_dt:.4f}")
print(f"  F1 Macro:    {f1_macro_dt:.4f}")
print(f"  N nodes:     {dt.tree_.node_count}")

dt_results = {
    "accuracy": float(acc_dt),
    "f1_weighted": float(f1_dt),
    "f1_macro": float(f1_macro_dt),
    "n_nodes": int(dt.tree_.node_count)
}
with open(os.path.join(OUT, 'dt_results.json'), 'w') as f:
    json.dump(dt_results, f, indent=2)

# =================================================================
# SECTION 4: RANDOM FOREST (final model)
# =================================================================
print("\n" + "=" * 60)
print("SECTION 4: RANDOM FOREST (FINAL MODEL)")
print("=" * 60)

# Load the pre-trained v2 model
with open(os.path.join(BASE, 'models/iot_classifier_v2.pkl'), 'rb') as f:
    rf = pickle.load(f)

y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted', zero_division=0)
f1_macro_rf = f1_score(y_test, y_pred_rf, average='macro', zero_division=0)

print(f"\nRandom Forest (Final) Results:")
print(f"  Accuracy:  {acc_rf:.4f} ({acc_rf*100:.1f}%)")
print(f"  F1 Weighted: {f1_rf:.4f}")
print(f"  F1 Macro:    {f1_macro_rf:.4f}")

rf_results = {
    "accuracy": float(acc_rf),
    "f1_weighted": float(f1_rf),
    "f1_macro": float(f1_macro_rf)
}
with open(os.path.join(OUT, 'rf_results.json'), 'w') as f:
    json.dump(rf_results, f, indent=2)

# Per-class RF report
rf_report = classification_report(y_test, y_pred_rf, target_names=le.classes_, zero_division=0)
with open(os.path.join(OUT, 'rf_report.txt'), 'w') as f:
    f.write(rf_report)

# Feature importance
fi = rf.feature_importances_
fi_df = pd.DataFrame({'feature': feature_names, 'importance': fi}).sort_values('importance', ascending=False)
fi_df.to_csv(os.path.join(OUT, 'feature_importance.csv'), index=False)
print("Saved: rf_results.json, rf_report.txt, feature_importance.csv")

# =================================================================
# SECTION 5: PCA + K-MEANS
# =================================================================
print("\n" + "=" * 60)
print("SECTION 5: PCA DIMENSIONALITY REDUCTION + K-MEANS")
print("=" * 60)

# Scale for PCA
print("Scaling data for PCA...")
scaler = StandardScaler()
# Use a subset for PCA (full data is 2M+ samples)
n_pca = min(50000, len(X_test))
pca_idx = np.random.RandomState(42).choice(len(X_test), size=n_pca, replace=False)
X_test_scaled = scaler.fit_transform(X_test[pca_idx])
y_test_sub = y_test[pca_idx]

# PCA
print("Running PCA...")
pca = PCA(n_components=2, random_state=42)
X_pca2 = pca.fit_transform(X_test_scaled)
print(f"Explained variance (2D): {pca.explained_variance_ratio_.sum()*100:.2f}%")

# PCA with 50 components
pca50 = PCA(n_components=50, random_state=42)
pca50.fit(X_test_scaled)
print(f"Explained variance (50D): {pca50.explained_variance_ratio_.sum()*100:.2f}%")

# Scree plot
n_comp = 100
pca_full = PCA(n_components=n_comp, random_state=42)
pca_full.fit(X_test_scaled)
evr = pca_full.explained_variance_ratio_
cumsum = np.cumsum(evr)

plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
plt.bar(range(1, n_comp+1), evr, alpha=0.7, color='steelblue')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('Individual PC Explained Variance')
plt.xticks([1, 10, 25, 50, 75, 100])

plt.subplot(1, 2, 2)
plt.plot(range(1, n_comp+1), cumsum, 'b-', linewidth=2)
plt.axhline(y=0.95, color='r', linestyle='--', label='95% threshold')
plt.axhline(y=0.99, color='g', linestyle='--', label='99% threshold')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Cumulative Explained Variance')
plt.legend()
plt.xticks([1, 10, 25, 50, 75, 100])

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'pca_scree.png'), dpi=150)
plt.close()
print("Saved: pca_scree.png")

# 2D PCA scatter colored by class
plt.figure(figsize=(12, 10))
sc = plt.scatter(X_pca2[:, 0], X_pca2[:, 1], c=y_test_sub, cmap='tab20', alpha=0.3, s=5)
plt.colorbar(sc, label='Device Type Index')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
plt.title('PCA 2D Projection of IoT Device Traffic Features')
plt.legend([plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=plt.cm.tab20(i/23), markersize=8) for i in range(24)],
           le.classes_, loc='center left', bbox_to_anchor=(1.05, 0.5), fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'pca_2d_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: pca_2d_scatter.png")

# K-Means on PCA 2D
print("\nRunning K-Means (k=24 to match device types)...")
kmeans = KMeans(n_clusters=24, random_state=42, n_init=10)
kmeans.fit(X_pca2)

# Evaluate KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
sil = silhouette_score(X_pca2, kmeans.labels_)
ari = adjusted_rand_score(y_test_sub, kmeans.labels_)
nmi = normalized_mutual_info_score(y_test_sub, kmeans.labels_)

print(f"KMeans Results (k=24):")
print(f"  Silhouette Score: {sil:.4f}")
print(f"  Adjusted Rand Index: {ari:.4f}")
print(f"  Normalized Mutual Info: {nmi:.4f}")

# KMeans cluster sizes
cluster_counts = np.bincount(kmeans.labels_, minlength=24)
print(f"  Cluster sizes (min={cluster_counts.min()}, max={cluster_counts.max()}, mean={cluster_counts.mean():.0f})")

km_results = {
    "k": 24,
    "silhouette_score": float(sil),
    "adjusted_rand_index": float(ari),
    "normalized_mutual_info": float(nmi),
    "cluster_sizes": cluster_counts.tolist()
}
with open(os.path.join(OUT, 'kmeans_results.json'), 'w') as f:
    json.dump(km_results, f, indent=2)

# KMeans elbow plot
inertias = []
ks = list(range(2, 25))
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=5)
    km.fit(X_pca2)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(ks, inertias, 'bo-', linewidth=2)
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.title('KMeans Elbow Method')
plt.xticks(ks)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'kmeans_elbow.png'), dpi=150)
plt.close()
print("Saved: kmeans_elbow.png")

# =================================================================
# SECTION 6: OVERFITTING / UNDERFITTING ANALYSIS
# =================================================================
print("\n" + "=" * 60)
print("SECTION 6: OVERFITTING ANALYSIS")
print("=" * 60)

# Compare training vs test performance for each model
def eval_both(model, X_tr, y_tr, X_te, y_te, name):
    """Evaluate on both train and test to detect overfitting"""
    y_tr_pred = model.predict(X_tr)
    y_te_pred = model.predict(X_te)
    tr_acc = accuracy_score(y_tr, y_tr_pred)
    te_acc = accuracy_score(y_te, y_te_pred)
    gap = tr_acc - te_acc
    print(f"  {name}: Train Acc={tr_acc:.4f}, Test Acc={te_acc:.4f}, Gap={gap:.4f}")
    return tr_acc, te_acc, gap

overfit_results = {}
overfit_results['logistic_regression'] = eval_both(lr, X_train_s, y_train_s, X_test, y_test, "Logistic Regression")
overfit_results['decision_tree'] = eval_both(dt, X_train_s, y_train_s, X_test, y_test, "Decision Tree")
overfit_results['random_forest'] = eval_both(rf, X_train_s, y_train_s, X_test, y_test, "Random Forest")

with open(os.path.join(OUT, 'overfitting_analysis.json'), 'w') as f:
    json.dump(overfit_results, f, indent=2)
print("Saved: overfitting_analysis.json")

# =================================================================
# SECTION 7: MODEL COMPARISON TABLE
# =================================================================
print("\n" + "=" * 60)
print("SECTION 7: MODEL COMPARISON")
print("=" * 60)

comparison = {
    "logistic_regression": {
        "accuracy": lr_results["accuracy"],
        "f1_weighted": lr_results["f1_weighted"],
        "f1_macro": lr_results["f1_macro"]
    },
    "decision_tree": {
        "accuracy": dt_results["accuracy"],
        "f1_weighted": dt_results["f1_weighted"],
        "f1_macro": dt_results["f1_macro"]
    },
    "random_forest": {
        "accuracy": rf_results["accuracy"],
        "f1_weighted": rf_results["f1_weighted"],
        "f1_macro": rf_results["f1_macro"]
    }
}

# Add comparison to existing notebook results
nb_path = os.path.join(BASE, 'notebooks/model_training.ipynb')
try:
    with open(nb_path) as f:
        nb = json.load(f)
    # Look for the comparison table cell
    for cell in nb.get('cells', []):
        src = cell.get('source', [])
        text = ''.join(src) if isinstance(src, list) else str(src)
        if 'COMPARISON TABLE' in text:
            # Extract the comparison output
            outputs = cell.get('outputs', [])
            for o in outputs:
                if 'text' in o:
                    print("Found comparison in notebook:")
                    print(''.join(o['text']) if isinstance(o['text'], list) else o['text'])
            break
except Exception as e:
    print(f"Notebook check: {e}")

comparison_json = {k: {kk: vv for kk, vv in v.items()} for k, v in comparison.items()}
with open(os.path.join(OUT, 'model_comparison.json'), 'w') as f:
    json.dump(comparison_json, f, indent=2)
print("Saved: model_comparison.json")

# Print final comparison
print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':<25} {'Accuracy':<12} {'F1 Weighted':<14} {'F1 Macro':<12}")
print("-" * 63)
for name, res in comparison.items():
    print(f"{name:<25} {res['accuracy']:<12.4f} {res['f1_weighted']:<14.4f} {res['f1_macro']:<12.4f}")

print("\n" + "=" * 60)
print("ALL ANALYSES COMPLETE")
print("=" * 60)
print(f"\nAll outputs saved to: {OUT}")
print("\nFiles created:")
for f in sorted(os.listdir(OUT)):
    size = os.path.getsize(os.path.join(OUT, f))
    print(f"  {f} ({size:,} bytes)")
