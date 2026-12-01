# ========== TRAIN IoT CLASSIFIER v2 ==========
# Goal: Train a better model using ALL data files with 24 device types
# Combines CIC_IoT_Part_1, Part_2, Lab_1, Lab_2, UNSW_IoT_Traces
# Handles imbalance, cleans data, adds feature engineering

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import pickle
import os
import time

# ==============================
# CONFIGURATION
# ==============================
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# All CSV files to combine for training
DATA_FILES = [
    "CIC_IoT_Part_1.csv",
    "CIC_IoT_Part_2.csv",
    "Lab_1.csv",
    "Lab_2.csv",
    "UNSW_IoT_Traces.csv",
]

# ==============================
# STEP 1: LOAD ALL DATA
# ==============================
print("=" * 60)
print("IoT Classifier Training v2")
print("=" * 60)

print("\n[1/5] Loading all data files...")
dfs = []
for f in DATA_FILES:
    path = os.path.join(DATA_DIR, f)
    print(f"  Loading {f}...", end=" ", flush=True)
    df_part = pd.read_csv(path)
    print(f"got {len(df_part):,} rows")
    dfs.append(df_part)

df = pd.concat(dfs, ignore_index=True)
print(f"\n  Total dataset: {len(df):,} rows across all files")
print(f"  Total columns: {len(df.columns)}")

# ==============================
# STEP 2: CLEAN AND PREPARE DATA
# ==============================
print("\n[2/5] Cleaning data...")

# Remove metadata / non-feature columns
drop_cols = [
    "Unnamed: 0", "FlowID", "SrcIP", "MAC", "SrcPort", 
    "DstIP", "DstPort", "Protocol", "Timestamp", 
    "DeviceName", "Source", "connection_type", "Type",
]
X_raw = df.drop(columns=drop_cols, errors="ignore")

# Fix placeholder values: InitFwdWinByts and InitBwdWinByts often have -1
# meaning "not available". Replace with 0 or median
X_raw["InitFwdWinByts"] = X_raw["InitFwdWinByts"].replace(-1, 0)
X_raw["InitBwdWinByts"] = X_raw["InitBwdWinByts"].replace(-1, 0)

# FwdIATMin has negative values - clip to 0
X_raw["FwdIATMin"] = X_raw["FwdIATMin"].clip(0)

# Target variable
y = df["Type"]

print(f"  Features: {X_raw.shape[1]}")
print(f"  Device types: {y.nunique()} unique labels")
print(f"  Distribution:")
type_counts = y.value_counts()
for t, c in type_counts.head(10).items():
    print(f"    {t}: {c:,} ({c/len(y)*100:.1f}%)")
print(f"    ... and {len(type_counts)-10} more types")

# ==============================
# STEP 3: FEATURE ENGINEERING
# ==============================
print("\n[3/5] Feature engineering...")

X = X_raw.copy()

# Protocol is numeric but categorical - we'll keep as-is for tree models
# Add ratio features that help distinguish traffic patterns
X["FwdBwdRatio"] = X["TotFwdPkts"] / (X["TotBwdPkts"] + 1)  # avoid div by zero
X["FwdBwdBytesRatio"] = X["TotLenFwdPkts"] / (X["TotLenBwdPkts"] + 1)
X["PktLenRange"] = X["PktLenMax"] - X["PktLenMin"]

# Flow intensity ratios
X["BytesPerPkt"] = X["FlowByts/s"] / (X["FlowPkts/s"] + 0.001)

# IAT statistics
X["FwdBwdIATRatio"] = X["FwdIATTot"] / (X["BwdIATTot"] + 1)

# Header efficiency
X["HeaderPktRatio"] = X["FwdHeaderLen"] / (X["FwdPkts/s"] + 0.001)

# Flag activity - how many different flags are set
X["FlagActivity"] = (X["SYNFlagCnt"] > 0).astype(int) + \
                    (X["ACKFlagCnt"] > 0).astype(int) + \
                    (X["PSHFlagCnt"] > 0).astype(int) + \
                    (X["FINFlagCnt"] > 0).astype(int) + \
                    (X["RSTFlagCnt"] > 0).astype(int)

# Subflow efficiency
X["FwdPktByteRatio"] = X["SubflowFwdByts"] / (X["SubflowFwdPkts"] + 1)
X["BwdPktByteRatio"] = X["SubflowBwdByts"] / (X["SubflowBwdPkts"] + 1)

# Handle infinities and NaN
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

print(f"  Added {X.shape[1] - X_raw.shape[1]} new ratio features")
print(f"  Total features: {X.shape[1]}")

# ==============================
# STEP 4: TRAIN THE MODEL
# ==============================
print("\n[4/5] Training model...")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Class weighting to handle imbalance (Camera 38% vs Scale 0.002%)
classes = np.unique(y_encoded)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_encoded
)
weight_dict = {c: w for c, w in zip(classes, class_weights)}

print(f"  Encoding {len(classes)} device types")
print(f"  Using class weights (scale: {class_weights[0]:.2f}, camera: {class_weights[-1]:.2f})")

# Split data: 75% train, 25% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
)
print(f"  Training: {len(X_train):,} | Testing: {len(X_test):,}")

# Train Random Forest with class weights for imbalance
print(f"\n  Training Random Forest (200 trees, balanced)...")
start_time = time.time()

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=25,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight=weight_dict,
    random_state=42,
    n_jobs=-1,
    verbose=1,
)

model.fit(X_train, y_train)
train_time = time.time() - start_time
print(f"  Training took {train_time:.1f}s")

# ==============================
# STEP 5: EVALUATE
# ==============================
print("\n[5/5] Evaluating model...")

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
f1_macro = f1_score(y_test, preds, average="macro")
f1_weighted = f1_score(y_test, preds, average="weighted")

print(f"\n  Test Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
print(f"  F1 Macro:       {f1_macro:.4f}")
print(f"  F1 Weighted:    {f1_weighted:.4f}")

# Per-type report (top 15 types)
print("\n  Per-device performance (top 15):")
report = classification_report(
    y_test, preds, 
    target_names=label_encoder.classes_, 
    output_dict=True
)
for i, name in enumerate(label_encoder.classes_[:15]):
    prec = report[name]["precision"]
    rec = report[name]["recall"]
    f1 = report[name]["f1-score"]
    s = report[name]["support"]
    print(f"    {name:20s}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  ({int(s):,} samples)")

# ==============================
# SAVE MODEL
# ==============================
print("\n  Saving model...")

model_path = os.path.join(MODEL_DIR, "iot_classifier_v2.pkl")
encoder_path = os.path.join(MODEL_DIR, "label_encoder_v2.pkl")

pickle.dump(model, open(model_path, "wb"))
pickle.dump(label_encoder, open(encoder_path, "wb"))

print(f"  Model saved: {model_path}")
print(f"  Encoder saved: {encoder_path}")

# Feature importance
importances = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

imp_path = os.path.join(MODEL_DIR, "feature_importance_v2.csv")
importances.to_csv(imp_path, index=False)
print(f"  Feature importance: {imp_path}")

# Top 20 features
print("\n  Top 20 features:")
for i in range(min(20, len(importances))):
    row = importances.iloc[i]
    print(f"    {row['feature']:30s}  {row['importance']:.4f}")

print("\n" + "=" * 60)
print("Training complete!")
print("=" * 60)
