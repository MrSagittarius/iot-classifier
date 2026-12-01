# ========== TRAIN IoT CLASSIFIER ==========
# Goal: Train a Random Forest to detect 10 IoT device types
# Beginner-friendly, no overcomplication

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

# ---------- LOAD DATA ----------
print("Loading dataset...")
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "CIC_IoT_Part_1.csv")
df = pd.read_csv(DATA_PATH)

print(f"   Rows: {len(df):,}  |  Columns: {len(df.columns)}")

# ---------- PREPARE FEATURES ----------
# Drop non-numeric columns: FlowID, IPs, MAC, Timestamp, DeviceName
# Keep only numeric network flow features
drop_cols = ["FlowID", "SrcIP", "MAC", "SrcPort", "DstIP", "DstPort",
             "Protocol", "Timestamp", "DeviceName", "Source", "connection_type",
             "Unnamed: 0", "Type"]
X = df.drop(columns=drop_cols, errors="ignore")

# Our target: device Type
y = df["Type"]

# ---------- ENCODE LABELS ----------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"   Device types found: {list(label_encoder.classes_)}")

# ---------- TRAIN / TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.25, random_state=42
)
print(f"   Training: {len(X_train):,}  |  Testing: {len(X_test):,}")

# ---------- TRAIN RANDOM FOREST ----------
print("\nTraining Random Forest (100 trees)...")
model = RandomForestClassifier(
    n_estimators=100,       # Number of trees
    max_depth=20,           # Cap tree depth to avoid overfitting
    random_state=42,
    n_jobs=-1,              # Use all CPU cores
    verbose=1
)
model.fit(X_train, y_train)

# ---------- EVALUATE ----------
print("\nEvaluating...")
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"\nTest Accuracy: {acc:.4f}  ({acc*100:.1f}%)")
print("\nPer device type:")
print(classification_report(y_test, preds, target_names=label_encoder.classes_))

# ---------- SAVE MODEL & ENCODER ----------
model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(model_dir, "iot_classifier.pkl")
encoder_path = os.path.join(model_dir, "label_encoder.pkl")

pickle.dump(model, open(model_path, "wb"))
pickle.dump(label_encoder, open(encoder_path, "wb"))

print(f"\nModel saved: {model_path}")
print(f"Encoder saved: {encoder_path}")

# ---------- FEATURE IMPORTANCE ----------
importances = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

top_20 = importances.head(20)
print("\nTop 20 features:")
for i, row in top_20.iterrows():
    print(f"   {row['feature']:30s}  {row['importance']:.4f}")

# Save importance for reference
imp_path = os.path.join(model_dir, "feature_importance.csv")
importances.to_csv(imp_path, index=False)
print(f"Feature importance saved: {imp_path}")
print("\nDone! Model is ready to classify devices.")
