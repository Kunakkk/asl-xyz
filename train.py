# train.py
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump

CSV_PATH = Path("asl_xyz_features.csv")      # ใช้ relative path
MODEL_PATH = Path("asl_svc.joblib")
META_PATH  = Path("feature_meta.json")

def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Not found: {CSV_PATH.resolve()}")

    df = pd.read_csv(CSV_PATH)
    y = df["label"].values
    X = df.drop(columns=["label"]).values.astype(np.float32)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=10.0, gamma="scale"))
    ])
    model.fit(Xtr, ytr)

    pred = model.predict(Xte)
    print("Accuracy:", accuracy_score(yte, pred))
    print(classification_report(yte, pred))

    dump(model, MODEL_PATH)
    meta = {
        "classes": sorted(df["label"].unique().tolist()),
        "feature_dim": int(X.shape[1]),
        "csv_path": str(CSV_PATH)
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("saved", MODEL_PATH, "and", META_PATH)

if __name__ == "__main__":
    main()
