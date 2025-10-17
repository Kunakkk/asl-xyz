# build_dataset.py (verbose)
from __future__ import annotations
from typing import Optional
from pathlib import Path
import os, csv, warnings
import numpy as np
import cv2

# เงียบ log ยิบย่อย
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype()", category=UserWarning)

# รองรับ import mediapipe หลายแบบ
try:
    from mediapipe.solutions.hands import Hands as MPHands
except Exception:
    try:
        from mediapipe.python.solutions.hands import Hands as MPHands
    except Exception:
        import mediapipe as mp
        MPHands = mp.solutions.hands.Hands  # type: ignore

import features

CLASSES = ['A','B','C','D','E','F','G','H','I',
           'K','L','M','N','O','P','Q','R','S','T',
           'U','V','W','X','Y']

def process_image(img_bgr: np.ndarray, hands: MPHands) -> Optional[np.ndarray]:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)
    if not res.multi_hand_landmarks:
        return None
    hand = res.multi_hand_landmarks[0]
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
    return features.extract_features(pts)

def main():
    root = Path('data/asl_images')
    out_csv = 'asl_xyz_features.csv'
    rows: list[tuple[str, np.ndarray]] = []

    print(f"[INFO] Scanning dataset under: {root.resolve()}")

    with MPHands(static_image_mode=True, max_num_hands=1, model_complexity=1) as hands:
        for label in CLASSES:
            folder = root / label
            if not folder.is_dir():
                print(f"[WARN] skip {folder} (not found)")
                continue

            files = []
            for ext in ('*.jpg','*.jpeg','*.png','*.bmp'):
                files += list(folder.glob(ext))
            total = len(files)
            print(f"[INFO] {label}: {total} images")

            ok_cnt = 0
            for i, path in enumerate(files, 1):
                img = cv2.imread(str(path))
                if img is None:
                    continue
                feat = process_image(img, hands)
                if feat is not None:
                    rows.append((label, feat))
                    ok_cnt += 1
                if i % 100 == 0 or i == total:
                    print(f"   → {label}: {i}/{total} processed, {ok_cnt} valid", end="\r")
            print()  # ขึ้นบรรทัดใหม่ต่อคลาส

    if not rows:
        print('[ERROR] no rows to save'); return

    X = np.stack([r[1] for r in rows])
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label'] + [f'f{i}' for i in range(X.shape[1])])
        for label, feat in rows:
            w.writerow([label] + feat.astype(float).tolist())

    print(f"[DONE] saved {out_csv} rows: {len(rows)}")

if __name__ == '__main__':
    main()