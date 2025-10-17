# features.py
from __future__ import annotations
import numpy as np

# ดัชนี landmark (MediaPipe Hands)
WRIST = 0
# Thumb
TH_CMC, TH_MCP, TH_IP, TH_TIP = 1, 2, 3, 4
# Index–Pinky
IDX_MCP, IDX_PIP, IDX_DIP, IDX_TIP = 5, 6, 7, 8
MID_MCP, MID_PIP, MID_DIP, MID_TIP = 9, 10, 11, 12
RNG_MCP, RNG_PIP, RNG_DIP, RNG_TIP = 13, 14, 15, 16
PNK_MCP, PNK_PIP, PNK_DIP, PNK_TIP = 17, 18, 19, 20

OTHER_MCP = [IDX_MCP, MID_MCP, RNG_MCP, PNK_MCP]
OTHER_PIP = [IDX_PIP, MID_PIP, RNG_PIP, PNK_PIP]
OTHER_DIP = [IDX_DIP, MID_DIP, RNG_DIP, PNK_DIP]
OTHER_TIP = [IDX_TIP, MID_TIP, RNG_TIP, PNK_TIP]
ALL_TIPS  = [TH_TIP, IDX_TIP, MID_TIP, RNG_TIP, PNK_TIP]

def _safe_norm(v: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.linalg.norm(v) + eps)

def _angle_3pt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """มุม ABC ที่จุด B (เรเดียน)"""
    v1, v2 = a - b, c - b
    denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-8)
    cosang = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
    return float(np.arccos(cosang))

def normalize_landmarks(lm: np.ndarray) -> tuple[np.ndarray, float]:
    """ย้ายข้อมือเป็นจุดกำเนิด + สเกลด้วยระยะ wrist→middle_mcp (กันสเกล/ระยะกล้อง)"""
    lm = lm.astype(np.float32)
    wrist = lm[WRIST]
    lm_rel = lm - wrist
    hand_size = float(np.linalg.norm(lm[MID_MCP] - wrist) + 1e-8)
    lm_norm = lm_rel / hand_size
    return lm_norm, hand_size

def extract_features(lm_xyz: np.ndarray) -> np.ndarray:
    """รับ landmark (21,3) → ฟีเจอร์ (93,)"""
    lm, _ = normalize_landmarks(lm_xyz)
    feats = []

    # 1) พิกัด normalized ทั้งหมด 21×3 = 63
    feats.append(lm.flatten())

    # 2) ระยะจากข้อมือไปปลายนิ้วทั้ง 5 = 5
    wrist = lm[WRIST]
    feats.append(np.array([np.linalg.norm(lm[t] - wrist) for t in ALL_TIPS], dtype=np.float32))

    # 3) มุมต่อข้อนิ้ว
    angs = []
    # 3.1) นิ้วโป้ง: (CMC–MCP–IP) และ (MCP–IP–TIP)
    angs.append(_angle_3pt(lm[TH_CMC], lm[TH_MCP], lm[TH_IP]))
    angs.append(_angle_3pt(lm[TH_MCP], lm[TH_IP],  lm[TH_TIP]))
    # 3.2) นิ้วชี้–ก้อย: (MCP–PIP–DIP) และ (PIP–DIP–TIP)
    for mcp, pip, dip, tip in zip(OTHER_MCP, OTHER_PIP, OTHER_DIP, OTHER_TIP):
        angs.append(_angle_3pt(lm[mcp], lm[pip], lm[dip]))
        angs.append(_angle_3pt(lm[pip], lm[dip], lm[tip]))
    feats.append(np.array(angs, dtype=np.float32))  # รวม 10 ค่า

    # 4) เวกเตอร์ tip - mcp สำหรับนิ้วทั้ง 5 (5×3) = 15
    diffs = []
    diffs.extend((lm[TH_TIP]  - lm[TH_MCP]).tolist())
    for mcp, tip in zip(OTHER_MCP, OTHER_TIP):
        diffs.extend((lm[tip] - lm[mcp]).tolist())
    feats.append(np.array(diffs, dtype=np.float32))

        # 5) Dot/Cross features (เวกเตอร์นิ้ว + ฝ่ามือ)
    # unit direction ของนิ้วทั้ง 5: [thumb, index, middle, ring, pinky]
    dir_list = []
    for mcp, tip in [(TH_MCP, TH_TIP),
                     (IDX_MCP, IDX_TIP), (MID_MCP, MID_TIP),
                     (RNG_MCP, RNG_TIP), (PNK_MCP, PNK_TIP)]:
        v = lm[tip] - lm[mcp]
        n = np.linalg.norm(v) + 1e-8
        dir_list.append(v / n)

    # adjacent pairs: (T-I), (I-M), (M-R), (R-P)
    pairs = [(0,1), (1,2), (2,3), (3,4)]
    dots    = [float(np.dot(dir_list[i], dir_list[j])) for (i,j) in pairs]
    crosses = [float(np.linalg.norm(np.cross(dir_list[i], dir_list[j])))
               for (i,j) in pairs]
    feats.append(np.array(dots + crosses, dtype=np.float32))

    # palm normal (WRIST->Index_MCP) x (WRIST->Pinky_MCP)
    vi = lm[IDX_MCP] - lm[WRIST]
    vp = lm[PNK_MCP] - lm[WRIST]
    palm = np.cross(vi, vp)
    palm /= (np.linalg.norm(palm) + 1e-8)

    # dot ฝ่ามือกับเวกเตอร์นิ้วทั้ง 5 + แนวกล้อง (z-axis)
    palm_dots = [float(np.dot(palm, d)) for d in dir_list]
    palm_cam  = float(np.dot(palm, np.array([0,0,1], dtype=np.float32)))  # optional
    feats.append(np.array(palm_dots + [palm_cam], dtype=np.float32))

 # 5) Dot/Cross features (เวกเตอร์นิ้ว + ฝ่ามือ)
    # unit direction ของนิ้วทั้ง 5: [thumb, index, middle, ring, pinky]
    dir_list = []
    for mcp, tip in [(TH_MCP, TH_TIP),
                     (IDX_MCP, IDX_TIP), (MID_MCP, MID_TIP),
                     (RNG_MCP, RNG_TIP), (PNK_MCP, PNK_TIP)]:
        v = lm[tip] - lm[mcp]
        n = np.linalg.norm(v) + 1e-8
        dir_list.append(v / n)

    # adjacent pairs: (T-I), (I-M), (M-R), (R-P)
    pairs = [(0,1), (1,2), (2,3), (3,4)]
    dots    = [float(np.dot(dir_list[i], dir_list[j])) for (i,j) in pairs]
    crosses = [float(np.linalg.norm(np.cross(dir_list[i], dir_list[j])))
               for (i,j) in pairs]
    feats.append(np.array(dots + crosses, dtype=np.float32))

    # palm normal (WRIST->Index_MCP) x (WRIST->Pinky_MCP)
    vi = lm[IDX_MCP] - lm[WRIST]
    vp = lm[PNK_MCP] - lm[WRIST]
    palm = np.cross(vi, vp)
    palm /= (np.linalg.norm(palm) + 1e-8)

    # dot ฝ่ามือกับเวกเตอร์นิ้วทั้ง 5 + แนวกล้อง (z-axis)
    palm_dots = [float(np.dot(palm, d)) for d in dir_list]
    palm_cam  = float(np.dot(palm, np.array([0,0,1], dtype=np.float32)))  # optional
    feats.append(np.array(palm_dots + [palm_cam], dtype=np.float32))
    
    return np.concatenate(feats, axis=0).astype(np.float32)
