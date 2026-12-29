"""Shared Mandarin Chinese phoneme vocabulary, articulatory features, prosody,
spectral priors, and pinyin-to-phoneme frontend for zhima-tts (layout zh-l1-1).

This module is the single source of truth mirrored bit-for-bit in src/zhima_tts.cpp
and src/zhima_hot.cpp.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

# ---------------------------------------------------------------------------
# Phoneme vocabulary (layout zh-l1-1, 67 symbols)
# Aligns directly with Mandarin initial + final representation (BZNSYP compatible).
# ---------------------------------------------------------------------------
SPECIAL_SYMS = ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!"]

INITIALS = [
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "zh", "ch", "sh", "r",
    "z", "c", "s",
]

FINALS_MONO = ["a", "o", "e", "i", "u", "v", "er", "ix", "iy"]
FINALS_COMP = [
    "ai", "ei", "ao", "ou",
    "ia", "ie", "ua", "uo", "ve",
    "iao", "iou", "uai", "uei",
]
FINALS_NASAL = [
    "an", "en", "in", "vn",
    "ian", "uan", "van", "uen",
    "ang", "eng", "ing", "ong",
    "iang", "uang", "iong", "ueng",
]
FINALS = FINALS_MONO + FINALS_COMP + FINALS_NASAL

SYMBOLS: List[str] = SPECIAL_SYMS + INITIALS + FINALS
SYM2ID: Dict[str, int] = {s: i for i, s in enumerate(SYMBOLS)}
VOCAB = len(SYMBOLS)  # 67

ID_PAD = SYM2ID["<pad>"]
ID_BOS = SYM2ID["<bos>"]
ID_EOS = SYM2ID["<eos>"]
ID_SP = SYM2ID["<sp>"]
ID_UNK = SYM2ID["<unk>"]
ID_PAU = SYM2ID["_"]
ID_Q = SYM2ID["?"]
ID_EX = SYM2ID["!"]

INITIAL_IDS = {SYM2ID[s] for s in INITIALS}
FINAL_IDS = {SYM2ID[s] for s in FINALS}
BREAK_IDS = {ID_BOS, ID_EOS, ID_SP, ID_PAU, ID_Q, ID_EX}
MAJOR_BREAK_IDS = {ID_PAU, ID_EOS, ID_Q, ID_EX}

VOICED_INITIAL_IDS = {SYM2ID[s] for s in ["m", "n", "l", "r"]}
ASPIRATED_IDS = {SYM2ID[s] for s in ["p", "t", "k", "q", "ch", "c"]}
FRICATIVE_IDS = {SYM2ID[s] for s in ["f", "h", "x", "sh", "s"]}
AFFRICATE_IDS = {SYM2ID[s] for s in ["j", "q", "zh", "ch", "z", "c"]}
STOP_IDS = {SYM2ID[s] for s in ["b", "p", "d", "t", "g", "k"]}
NASAL_LIQUID_IDS = {SYM2ID[s] for s in ["m", "n", "l", "r"]}
ASPIRATED_FRIC_IDS = ASPIRATED_IDS | FRICATIVE_IDS

N_PROS_V2 = 16

# ---------------------------------------------------------------------------
# Compact 0-byte phonetic base-duration factorization (VOCAB -> N_BASE = 32)
# Groups acoustically similar finals/initials so base_dur stays tiny!
# ---------------------------------------------------------------------------
BASE_GROUPS: List[Tuple[str, List[str]]] = [
    ("bos", ["<bos>"]),
    ("eos", ["<eos>"]),
    ("sp", ["<pad>", "<sp>", "<unk>"]),
    ("pau", ["_"]),
    ("q", ["?"]),
    ("ex", ["!"]),
    ("stop_ua", ["b", "d", "g"]),
    ("stop_as", ["p", "t", "k"]),
    ("aff_ua_al", ["z", "zh"]),
    ("aff_as_al", ["c", "ch"]),
    ("aff_j", ["j"]),
    ("aff_q", ["q"]),
    ("fric_f", ["f"]),
    ("fric_h", ["h"]),
    ("fric_x", ["x"]),
    ("fric_sh", ["sh"]),
    ("fric_s", ["s"]),
    ("nas_m", ["m"]),
    ("nas_n", ["n"]),
    ("liq_l", ["l"]),
    ("liq_r", ["r"]),
    ("f_a", ["a", "o", "e"]),
    ("f_i", ["i", "u", "v"]),
    ("f_er", ["er"]),
    ("f_ap", ["ix", "iy"]),
    ("f_diph_f", ["ai", "ei", "ao", "ou"]),
    ("f_diph_m", ["ia", "ie", "ua", "uo", "ve"]),
    ("f_tri", ["iao", "iou", "uai", "uei"]),
    ("f_n_s", ["an", "en", "in", "vn"]),
    ("f_n_m", ["ian", "uan", "van", "uen"]),
    ("f_ng_s", ["ang", "eng", "ing", "ong"]),
    ("f_ng_m", ["iang", "uang", "iong", "ueng"]),
]
N_BASE_TOK = len(BASE_GROUPS)  # 32

SYM_TO_BASE_IDX: List[int] = [0] * VOCAB
for _bi, (_gn, _members) in enumerate(BASE_GROUPS):
    for _m in _members:
        SYM_TO_BASE_IDX[SYM2ID[_m]] = _bi


def build_phoneme_factor_matrix() -> np.ndarray:
    """Zero-byte deterministic (VOCAB, N_BASE_TOK) matrix mapping base groups to all symbols."""
    M = np.zeros((VOCAB, N_BASE_TOK), dtype=np.float32)
    for i, bi in enumerate(SYM_TO_BASE_IDX):
        M[i, bi] = 1.0
    return M


# ---------------------------------------------------------------------------
# Zero-byte 24-dim Mandarin articulatory feature matrix (VOCAB, 24)
#   0..5 : special, bos, eos, break, question, exclaim
#   6    : is_final
#   7    : is_initial
#   8    : is_voiced (all finals + m, n, l, r)
#   9    : is_aspirated (p,t,k,q,ch,c=1.0; f,s,sh,x,h=0.5)
#  10..13: manner (stop, affricate, fricative, nasal/liquid)
#  14..18: place (labial, alveolar, retroflex, palatal, velar)
#  19..21: vowel nucleus (height, backness, roundness)
#  22    : medial glide (i-=+1.0, u-=-1.0, v-=+0.5)
#  23    : coda glide (-i=+1.0, -u=-1.0, -n=+0.5, -ng=-0.5, -r=+0.25)
# ---------------------------------------------------------------------------
_INIT_PROPS: Dict[str, Tuple[int, float, int, int]] = {
    # sym: (voiced, aspirated, manner_idx, place_idx)
    "b":  (0, 0.0, 10, 14), "p":  (0, 1.0, 10, 14),
    "m":  (1, 0.0, 13, 14), "f":  (0, 0.5, 12, 14),
    "d":  (0, 0.0, 10, 15), "t":  (0, 1.0, 10, 15),
    "n":  (1, 0.0, 13, 15), "l":  (1, 0.0, 13, 15),
    "g":  (0, 0.0, 10, 18), "k":  (0, 1.0, 10, 18),
    "h":  (0, 0.5, 12, 18),
    "j":  (0, 0.0, 11, 17), "q":  (0, 1.0, 11, 17), "x":  (0, 0.5, 12, 17),
    "zh": (0, 0.0, 11, 16), "ch": (0, 1.0, 11, 16), "sh": (0, 0.5, 12, 16), "r": (1, 0.0, 13, 16),
    "z":  (0, 0.0, 11, 15), "c":  (0, 1.0, 11, 15), "s":  (0, 0.5, 12, 15),
}

# (height, backness, roundness, medial, coda)
_FINAL_PROPS: Dict[str, Tuple[float, float, float, float, float]] = {
    "a":    (0.0,  0.5, 0.0,  0.0,  0.0),
    "o":    (0.4,  0.9, 1.0,  0.0,  0.0),
    "e":    (0.5,  0.8, 0.0,  0.0,  0.0),
    "i":    (1.0,  0.0, 0.0,  0.0,  0.0),
    "u":    (1.0,  1.0, 1.0,  0.0,  0.0),
    "v":    (1.0,  0.0, 1.0,  0.0,  0.0),
    "er":   (0.5,  0.5, 0.2,  0.0,  0.25),
    "ix":   (0.9,  0.2, 0.0,  0.0,  0.0),
    "iy":   (0.85, 0.4, 0.0,  0.0,  0.0),
    "ai":   (0.1,  0.3, 0.0,  0.0,  1.0),
    "ei":   (0.5,  0.2, 0.0,  0.0,  1.0),
    "ao":   (0.1,  0.7, 0.4,  0.0, -1.0),
    "ou":   (0.5,  0.9, 0.8,  0.0, -1.0),
    "ia":   (0.1,  0.4, 0.0,  1.0,  0.0),
    "ie":   (0.5,  0.1, 0.0,  1.0,  0.0),
    "ua":   (0.1,  0.6, 0.3, -1.0,  0.0),
    "uo":   (0.45, 0.9, 1.0, -1.0,  0.0),
    "ve":   (0.5,  0.1, 0.8,  0.5,  0.0),
    "iao":  (0.15, 0.6, 0.4,  1.0, -1.0),
    "iou":  (0.55, 0.8, 0.7,  1.0, -1.0),
    "uai":  (0.15, 0.4, 0.3, -1.0,  1.0),
    "uei":  (0.55, 0.3, 0.3, -1.0,  1.0),
    "an":   (0.1,  0.4, 0.0,  0.0,  0.5),
    "en":   (0.5,  0.5, 0.0,  0.0,  0.5),
    "in":   (0.95, 0.1, 0.0,  0.0,  0.5),
    "vn":   (0.95, 0.1, 1.0,  0.0,  0.5),
    "ian":  (0.25, 0.2, 0.0,  1.0,  0.5),
    "uan":  (0.15, 0.5, 0.3, -1.0,  0.5),
    "van":  (0.25, 0.2, 0.7,  0.5,  0.5),
    "uen":  (0.55, 0.5, 0.4, -1.0,  0.5),
    "ang":  (0.05, 0.7, 0.0,  0.0, -0.5),
    "eng":  (0.45, 0.7, 0.0,  0.0, -0.5),
    "ing":  (0.95, 0.1, 0.0,  0.0, -0.5),
    "ong":  (0.65, 1.0, 1.0,  0.0, -0.5),
    "iang": (0.15, 0.6, 0.0,  1.0, -0.5),
    "uang": (0.15, 0.7, 0.3, -1.0, -0.5),
    "iong": (0.65, 0.8, 1.0,  1.0, -0.5),
    "ueng": (0.45, 0.7, 0.4, -1.0, -0.5),
}


def build_articulatory_matrix() -> np.ndarray:
    """Zero-byte deterministic Mandarin articulatory feature matrix (VOCAB, 24)."""
    mat = np.zeros((VOCAB, 24), dtype=np.float32)
    for i, s in enumerate(SYMBOLS):
        if s in ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>"):
            mat[i, 0] = 1.0
            if s == "<bos>":
                mat[i, 1] = 1.0
            elif s == "<eos>":
                mat[i, 2] = 1.0
            elif s == "<sp>":
                mat[i, 3] = 1.0
        elif s in ("_", "?", "!"):
            mat[i, 3] = 1.0
            if s == "?":
                mat[i, 4] = 1.0
            elif s == "!":
                mat[i, 5] = 1.0
        elif s in _INIT_PROPS:
            voiced, asp, man, place = _INIT_PROPS[s]
            mat[i, 7] = 1.0
            mat[i, 8] = float(voiced)
            mat[i, 9] = asp
            mat[i, man] = 1.0
            mat[i, place] = 1.0
        elif s in _FINAL_PROPS:
            h, b, rd, med, coda = _FINAL_PROPS[s]
            mat[i, 6] = 1.0
            mat[i, 8] = 1.0
            mat[i, 19] = h
            mat[i, 20] = b
            mat[i, 21] = rd
            mat[i, 22] = med
            mat[i, 23] = coda
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 1e-6, mat / norms, mat)


# ---------------------------------------------------------------------------
# Zero-byte 16-dim Mandarin Prosody v2 features (ids, tones in 0..5)
#   0..5 : tone one-hot (0=break/none, 1..4=tones 1-4, 5=neutral tone)
#   6    : utterance relative position i / max(L-1, 1)
#   7    : utterance tail decay exp(-(L-1-i)/4.0)
#   8    : phrase relative position
#   9    : phrase tail decay exp(-(pe-1-i)/2.0)
#  10    : question rise is_q * (0.2 + 0.8 * exp(-(L-1-i)/5.0))
#  11    : sonority (final=+1.0, voiced_init=+0.4, unvoiced_init=0.0, break=-1.0)
#  12    : major-break pre-final hold (is_final && is_major_break(next))
#  13    : prev syllable tone end-height (1/2 -> +1, 3/4 -> -1, else 0)
#  14    : next syllable tone start-height (1/4 -> +1, 2/3 -> -1, else 0)
#  15    : fricative/aspirated burst flag (asp/fric=1.0, r=0.5, else 0.0)
# ---------------------------------------------------------------------------
def compute_prosody_v2_np(ids: np.ndarray, tones: np.ndarray) -> np.ndarray:
    L = len(ids)
    feat = np.zeros((L, N_PROS_V2), dtype=np.float32)
    is_q = 1.0 if np.any(ids == ID_Q) else 0.0

    # Group into syllables (each final closes a syllable; an initial + final share one syllable)
    syl_of = [-1] * L
    syl_tone: List[int] = []
    i = 0
    while i < L:
        tok = int(ids[i])
        if tok in BREAK_IDS:
            i += 1
            continue
        if tok in INITIAL_IDS and i + 1 < L and int(ids[i + 1]) in FINAL_IDS:
            sid = len(syl_tone)
            syl_of[i] = sid
            syl_of[i + 1] = sid
            syl_tone.append(int(tones[i + 1]))
            i += 2
        else:
            sid = len(syl_tone)
            syl_of[i] = sid
            syl_tone.append(int(tones[i]))
            i += 1

    # Phrase-relative positions
    i = 0
    while i < L:
        if int(ids[i]) in BREAK_IDS:
            i += 1
            continue
        ps = i
        while i < L and int(ids[i]) not in BREAK_IDS:
            i += 1
        pe = i
        plen = max(pe - ps, 1)
        for idx, k in enumerate(range(ps, pe)):
            feat[k, 8] = idx / max(plen - 1, 1)
            feat[k, 9] = math.exp(-(pe - 1 - k) / 2.0)

    denom = max(L - 1, 1)
    for k in range(L):
        t = int(tones[k])
        if 0 <= t <= 5:
            feat[k, t] = 1.0
        feat[k, 6] = k / denom
        feat[k, 7] = math.exp(-(L - 1 - k) / 4.0)
        feat[k, 10] = is_q * (0.2 + 0.8 * math.exp(-(L - 1 - k) / 5.0))

        tok = int(ids[k])
        nxt = int(ids[k + 1]) if k + 1 < L else ID_EOS
        if tok in FINAL_IDS:
            feat[k, 11] = 1.0
        elif tok in VOICED_INITIAL_IDS:
            feat[k, 11] = 0.4
        elif tok in BREAK_IDS:
            feat[k, 11] = -1.0
        else:
            feat[k, 11] = 0.0

        if tok in FINAL_IDS and nxt in MAJOR_BREAK_IDS:
            feat[k, 12] = 1.0

        sid = syl_of[k]
        if sid >= 0:
            if sid > 0:
                pt = syl_tone[sid - 1]
                if pt in (1, 2):
                    feat[k, 13] = 1.0
                elif pt in (3, 4):
                    feat[k, 13] = -1.0
            if sid + 1 < len(syl_tone):
                nt = syl_tone[sid + 1]
                if nt in (1, 4):
                    feat[k, 14] = 1.0
                elif nt in (2, 3):
                    feat[k, 14] = -1.0

        if tok in ASPIRATED_FRIC_IDS:
            feat[k, 15] = 1.0
        elif tok == SYM2ID["r"]:
            feat[k, 15] = 0.5
    return feat


def mandarin_f0_prior(pros: "torch.Tensor") -> "torch.Tensor":
    """Zero-byte deterministic Mandarin 5-level Chao tone Bezier F0 prior -> (B, L, 3).

    Calibrated on BZNSYP connected speech with carryover (prev_hi) & anticipatory (next_hi)
    tone coarticulation and natural utterance declination (0-byte val RMSE: 273c, r=0.74).
    """
    t1, t2, t3, t4, t5 = pros[..., 1], pros[..., 2], pros[..., 3], pros[..., 4], pros[..., 5]
    pre_p = pros[..., 12]
    prev_hi = pros[..., 13]
    next_hi = pros[..., 14]
    decl = -0.22 * pros[..., 6] - 0.08 * pre_p
    q_rise = 0.25 * pros[..., 10]
    c0 = decl + 0.16 * t1 - 0.09 * t2 - 0.05 * t3 + 0.17 * t4 - 0.02 * t5 + 0.068 * prev_hi - 0.018 * next_hi
    c1 = decl + 0.24 * t1 - 0.07 * t2 - 0.19 * t3 + 0.16 * t4 + 0.01 * t5 + 0.044 * prev_hi - 0.028 * next_hi + 0.35 * q_rise
    c2 = decl + 0.27 * t1 + 0.06 * t2 - 0.27 * t3 + 0.07 * t4 + 0.01 * t5 + 0.025 * prev_hi - 0.027 * next_hi + q_rise
    return torch.stack([c0, c1, c2], dim=-1)


# ---------------------------------------------------------------------------
# Zero-byte Mandarin analytic physical spectral prior (VOCAB, 64) & (VOCAB, 32)
# ---------------------------------------------------------------------------
_NUCLEUS_FORMANTS: Dict[str, Tuple[float, float, float]] = {
    "a":  (880, 1380, 2750),
    "o":  (520,  920, 2650),
    "e":  (560, 1280, 2650),
    "i":  (320, 2600, 3300),
    "u":  (350,  860, 2550),
    "v":  (330, 2050, 2500),
    "er": (540, 1420, 1950),
    "ix": (380, 1850, 2900),
    "iy": (400, 1650, 2400),
}

_FINAL_FORMANT_MAP: Dict[str, Tuple[float, float, float]] = {
    **_NUCLEUS_FORMANTS,
    "ai":   (760, 1750, 2750),
    "ei":   (460, 2250, 2900),
    "ao":   (740, 1120, 2650),
    "ou":   (470,  940, 2600),
    "ia":   (680, 1800, 2850),
    "ie":   (470, 2200, 2900),
    "ua":   (680, 1140, 2650),
    "uo":   (470,  910, 2600),
    "ve":   (450, 1920, 2550),
    "iao":  (620, 1520, 2750),
    "iou":  (440, 1400, 2650),
    "uai":  (640, 1480, 2700),
    "uei":  (450, 1750, 2750),
    "an":   (760, 1480, 2700),
    "en":   (520, 1420, 2650),
    "in":   (330, 2450, 3150),
    "vn":   (340, 1950, 2500),
    "ian":  (540, 1950, 2800),
    "uan":  (660, 1240, 2650),
    "van":  (500, 1850, 2550),
    "uen":  (460, 1280, 2600),
    "ang":  (780, 1260, 2650),
    "eng":  (530, 1250, 2600),
    "ing":  (340, 2400, 3100),
    "ong":  (440,  860, 2550),
    "iang": (640, 1650, 2750),
    "uang": (650, 1080, 2650),
    "iong": (410, 1450, 2550),
    "ueng": (490, 1150, 2600),
}


def build_analytic_spectral_prior_mel(n_mh: int = 64, n_mn: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    mel_max = math.log1p(12000.0 / 700.0)
    mel_h = np.linspace(0.0, mel_max, n_mh, dtype=np.float64)
    hz_h = 700.0 * np.expm1(mel_h)
    mel_n = np.linspace(0.0, mel_max, n_mn, dtype=np.float64)
    hz_n = 700.0 * np.expm1(mel_n)

    def bump(hz_arr, center_hz, bw_mel, amp):
        m = np.log1p(hz_arr / 700.0) / mel_max
        mc = math.log1p(center_hz / 700.0) / mel_max
        return amp * np.exp(-0.5 * ((m - mc) / bw_mel) ** 2)

    mh_n = mel_h / mel_max
    mn_n = mel_n / mel_max
    sh = np.zeros((VOCAB, n_mh), dtype=np.float64)
    sn = np.zeros((VOCAB, n_mn), dtype=np.float64)

    for s in SPECIAL_SYMS:
        idx = SYM2ID[s]
        sh[idx] = -5.5
        sn[idx] = -4.5

    for s, (f1, f2, f3) in _FINAL_FORMANT_MAP.items():
        idx = SYM2ID[s]
        is_nasal = s in FINALS_NASAL
        nas_boost = bump(hz_h, 290.0, 0.08, 0.9) if is_nasal else 0.0
        tilt = 1.6 - (4.0 if is_nasal else 3.6) * mh_n
        sh[idx] = (
            tilt
            + nas_boost
            + bump(hz_h, f1, 0.070, 2.0)
            + bump(hz_h, f2, 0.080, 1.6)
            + bump(hz_h, f3, 0.085, 0.85)
        )
        sn[idx] = -1.9 + 0.7 * mn_n + bump(hz_n, f2, 0.13, 0.65)

    for s in ("m", "n"):
        idx = SYM2ID[s]
        sh[idx] = 1.0 - 4.8 * mh_n + bump(hz_h, 290, 0.08, 2.2) + bump(hz_h, 1200, 0.10, 0.8)
        sn[idx] = -2.8 - 0.5 * mn_n

    for s, f2 in (("l", 1600.0), ("r", 1550.0)):
        idx = SYM2ID[s]
        sh[idx] = 0.8 - 3.8 * mh_n + bump(hz_h, 420, 0.09, 1.5) + bump(hz_h, f2, 0.11, 1.1)
        sn[idx] = -2.2 + 0.3 * mn_n + (bump(hz_n, 2600, 0.15, 0.9) if s == "r" else 0.0)

    # Unaspirated stops (short low-energy burst)
    for s, cf in (("b", 1400.0), ("d", 3200.0), ("g", 2400.0)):
        idx = SYM2ID[s]
        sh[idx] = -4.2
        sn[idx] = -1.8 + bump(hz_n, cf, 0.16, 1.5)

    # Aspirated stops (stronger burst + aspiration)
    for s, cf in (("p", 1600.0), ("t", 3600.0), ("k", 2600.0)):
        idx = SYM2ID[s]
        sh[idx] = -4.4
        sn[idx] = -1.2 + 0.6 * mn_n + bump(hz_n, cf, 0.17, 2.2)

    # Fricatives & Affricates: retroflex (2.6-3.2 kHz), palatal (3.8-4.5 kHz), alveolar (6.2-7.4 kHz)
    fric_spec = {
        "f":  (2400.0, 1.8),
        "h":  (1800.0, 2.0),
        "zh": (2800.0, 2.2),
        "ch": (2900.0, 2.6),
        "sh": (2950.0, 2.9),
        "j":  (4100.0, 2.2),
        "q":  (4200.0, 2.7),
        "x":  (4300.0, 2.9),
        "z":  (6200.0, 2.2),
        "c":  (6500.0, 2.7),
        "s":  (6900.0, 3.0),
    }
    for s, (cf, amp) in fric_spec.items():
        idx = SYM2ID[s]
        sh[idx] = -4.6
        sn[idx] = -1.1 + 0.9 * mn_n + bump(hz_n, cf, 0.15, amp)

    sh -= sh.mean(axis=0, keepdims=True)
    sn -= sn.mean(axis=0, keepdims=True)
    return sh.astype(np.float32), sn.astype(np.float32)


_COMP_START_END: Dict[str, Tuple[str, str]] = {
    "ai": ("a", "i"), "ei": ("e", "i"), "ao": ("a", "u"), "ou": ("o", "u"),
    "ia": ("i", "a"), "ie": ("i", "e"), "ua": ("u", "a"), "uo": ("u", "o"), "ve": ("v", "e"),
    "iao": ("i", "o"), "iou": ("i", "u"), "uai": ("u", "i"), "uei": ("u", "i"),
}

_NASAL_START: Dict[str, str] = {
    "an": "a", "en": "e", "in": "i", "vn": "v",
    "ian": "e", "uan": "a", "van": "e", "uen": "e",
    "ang": "a", "eng": "e", "ing": "i", "ong": "u",
    "iang": "a", "uang": "a", "iong": "v", "ueng": "e",
}


def build_analytic_spectral_prior_mel_dyn(
    n_mh: int = 64, n_mn: int = 32
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-byte dynamic start/end Mandarin spectral prior (VOCAB, 64)x2 & (VOCAB, 32).

    Monophthongs, initials, and breaks have sh_s == sh_e.
    Compound finals glide smoothly from start vowel to end vowel;
    nasal finals glide from oral vowel nucleus to alveolar (-n) or velar (-ng) nasal coda.
    """
    mel_max = math.log1p(12000.0 / 700.0)
    mel_h = np.linspace(0.0, mel_max, n_mh, dtype=np.float64)
    hz_h = 700.0 * np.expm1(mel_h)
    mh_n = mel_h / mel_max

    def bump(hz_arr, center_hz, bw_mel, amp):
        m = np.log1p(hz_arr / 700.0) / mel_max
        mc = math.log1p(center_hz / 700.0) / mel_max
        return amp * np.exp(-0.5 * ((m - mc) / bw_mel) ** 2)

    sh_base, sn = build_analytic_spectral_prior_mel(n_mh, n_mn)
    sh_s = sh_base.astype(np.float64).copy()
    sh_e = sh_base.astype(np.float64).copy()

    # Reconstruct centering offset using uncentered 'a'
    fa1, fa2, fa3 = _NUCLEUS_FORMANTS["a"]
    a_uncentered = (
        (1.6 - 3.6 * mh_n)
        + bump(hz_h, fa1, 0.070, 2.0)
        + bump(hz_h, fa2, 0.080, 1.6)
        + bump(hz_h, fa3, 0.085, 0.85)
    )
    center_off = a_uncentered - sh_base[SYM2ID["a"]].astype(np.float64)

    def nasal_coda(f1: float, f2: float, f3: float) -> np.ndarray:
        return (
            (1.1 - 5.2 * mh_n)
            + bump(hz_h, 290.0, 0.08, 1.8)
            + bump(hz_h, f1, 0.070, 1.5)
            + bump(hz_h, f2, 0.080, 1.1)
            + bump(hz_h, f3, 0.085, 0.55)
            - center_off
        )

    nas_n_end = nasal_coda(320.0, 1550.0, 2600.0)
    nas_ng_end = nasal_coda(340.0, 1050.0, 2500.0)

    for s, (v1, v2) in _COMP_START_END.items():
        idx = SYM2ID[s]
        sh_s[idx] = sh_base[SYM2ID[v1]]
        sh_e[idx] = sh_base[SYM2ID[v2]]

    for s, v1 in _NASAL_START.items():
        idx = SYM2ID[s]
        sh_s[idx] = sh_base[SYM2ID[v1]]
        sh_e[idx] = nas_ng_end if s.endswith("ng") else nas_n_end

    mu = 0.5 * (sh_s.mean(axis=0, keepdims=True) + sh_e.mean(axis=0, keepdims=True))
    sh_s -= mu
    sh_e -= mu
    return sh_s.astype(np.float32), sh_e.astype(np.float32), sn.astype(np.float32)


def build_analytic_spectral_prior_dyn(ch: int, cn: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mel_max = math.log1p(12000.0 / 700.0)
    th_h = (np.linspace(0.0, mel_max, 64, dtype=np.float64) / mel_max) * math.pi
    Bh = np.cos(np.outer(np.arange(ch, dtype=np.float64), th_h))
    Bh_pinv = np.linalg.pinv(Bh.T)
    th_n = (np.linspace(0.0, mel_max, 32, dtype=np.float64) / mel_max) * math.pi
    Bn = np.cos(np.outer(np.arange(cn, dtype=np.float64), th_n))
    Bn_pinv = np.linalg.pinv(Bn.T)
    sh_s, sh_e, sn = build_analytic_spectral_prior_mel_dyn(64, 32)
    P_hs = (sh_s.astype(np.float64) @ Bh_pinv.T).astype(np.float32)
    P_he = (sh_e.astype(np.float64) @ Bh_pinv.T).astype(np.float32)
    P_n = (sn.astype(np.float64) @ Bn_pinv.T).astype(np.float32)
    mu_h = 0.5 * (P_hs.mean(axis=0, keepdims=True) + P_he.mean(axis=0, keepdims=True))
    P_hs -= mu_h
    P_he -= mu_h
    P_n -= P_n.mean(axis=0, keepdims=True)
    return P_hs, P_he, P_n


def build_analytic_spectral_prior(ch: int, cn: int) -> Tuple[np.ndarray, np.ndarray]:
    mel_max = math.log1p(12000.0 / 700.0)
    th_h = (np.linspace(0.0, mel_max, 64, dtype=np.float64) / mel_max) * math.pi
    Bh = np.cos(np.outer(np.arange(ch, dtype=np.float64), th_h))
    Bh_pinv = np.linalg.pinv(Bh.T)
    th_n = (np.linspace(0.0, mel_max, 32, dtype=np.float64) / mel_max) * math.pi
    Bn = np.cos(np.outer(np.arange(cn, dtype=np.float64), th_n))
    Bn_pinv = np.linalg.pinv(Bn.T)
    sh, sn = build_analytic_spectral_prior_mel(64, 32)
    P_h = (sh.astype(np.float64) @ Bh_pinv.T).astype(np.float32)
    P_n = (sn.astype(np.float64) @ Bn_pinv.T).astype(np.float32)
    P_h -= P_h.mean(axis=0, keepdims=True)
    P_n -= P_n.mean(axis=0, keepdims=True)
    return P_h, P_n


def build_duration_prior() -> np.ndarray:
    """Zero-byte Mandarin phoneme log1p(d) duration prior (mean-shifted by ~2.0)."""
    p = np.full(VOCAB, 2.0, dtype=np.float32)
    for s in ("<pad>", "<sp>", "<unk>"):
        p[SYM2ID[s]] = 1.60
    p[ID_BOS] = 2.60
    p[ID_EOS] = 2.60
    p[ID_PAU] = 3.20
    p[ID_Q] = 3.20
    p[ID_EX] = 3.20
    for s in ("b", "d", "g"):
        p[SYM2ID[s]] = 1.65
    for s in ("p", "t", "k", "f", "h", "s", "sh", "x", "z", "c", "zh", "ch", "j", "q"):
        p[SYM2ID[s]] = 2.15
    for s in ("m", "n", "l", "r"):
        p[SYM2ID[s]] = 1.75
    for s in FINALS_MONO:
        p[SYM2ID[s]] = 2.55
    for s in FINALS_COMP:
        p[SYM2ID[s]] = 2.85
    for s in FINALS_NASAL:
        p[SYM2ID[s]] = 2.95
    p -= 2.25
    return p


def build_phoneme_spring_class() -> np.ndarray:
    """0=smooth (finals, nasals, liquids), 1=medium (fricatives), 2=sharp (stops, affricates, breaks)."""
    cls = np.zeros((VOCAB, 3), dtype=np.float32)
    smooth_ids = FINAL_IDS | NASAL_LIQUID_IDS
    medium_ids = FRICATIVE_IDS
    for i in range(VOCAB):
        if i in smooth_ids:
            cls[i, 0] = 1.0
        elif i in medium_ids:
            cls[i, 1] = 1.0
        else:
            cls[i, 2] = 1.0
    return cls


# ---------------------------------------------------------------------------
# Pinyin syllable <-> (initial, final) decomposition (must match C++ frontend!)
# ---------------------------------------------------------------------------
_SORTED_INITIALS = sorted(INITIALS, key=len, reverse=True)

_FINAL_NORM_MAP = {
    "iu": "iou",
    "ui": "uei",
    "un": "uen",
    "ü": "v",
    "üe": "ve",
    "üan": "van",
    "ün": "vn",
    "ue": "ve",
    "ueng": "ueng",
    "iong": "iong",
    "io": "uo",
    "ng": "eng",
    "m": "en",
    "n": "en",
    "hm": "en",
    "hng": "eng",
}

_ZERO_INIT_MAP = {
    "yi": "i", "yin": "in", "ying": "ing",
    "ya": "ia", "yo": "uo", "ye": "ie", "yai": "ai",
    "yao": "iao", "you": "iou", "yan": "ian", "yang": "iang", "yong": "iong",
    "wu": "u",
    "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei",
    "wan": "uan", "wen": "uen", "wang": "uang", "weng": "ueng",
    "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
}


def split_pinyin_syllable(raw: str) -> Tuple[Optional[str], Optional[str]]:
    """Split a toneless pinyin syllable into canonical (initial_or_None, final)."""
    s = raw.strip().lower().replace("u:", "v").replace("ü", "v")
    if not s:
        return None, None
    # Strip trailing 'r' for erhua if not standalone 'er'
    if len(s) >= 2 and s != "er" and s.endswith("r") and s[:-1] not in INITIALS:
        # Leave handling to caller if needed; keep fallback clean
        pass
    if s in _ZERO_INIT_MAP:
        return None, _ZERO_INIT_MAP[s]
    if s in ("ng", "hng"):
        return None, "eng"
    if s in ("m", "n", "hm"):
        return None, "en"
    if s.startswith("y") and s[1:] in ("a", "o", "e", "ao", "ou", "an", "ang", "ong", "i", "in", "ing"):
        sub = _ZERO_INIT_MAP.get(s)
        if sub:
            return None, sub
    if s.startswith("w"):
        sub = _ZERO_INIT_MAP.get(s)
        if sub:
            return None, sub

    init: Optional[str] = None
    fin = s
    for cand in _SORTED_INITIALS:
        if s.startswith(cand) and len(s) > len(cand):
            init = cand
            fin = s[len(cand):]
            break

    if init in ("j", "q", "x"):
        if fin == "u":
            fin = "v"
        elif fin == "ue":
            fin = "ve"
        elif fin == "uan":
            fin = "van"
        elif fin == "un":
            fin = "vn"
    if init in ("z", "c", "s") and fin == "i":
        fin = "ix"
    elif init in ("zh", "ch", "sh", "r") and fin == "i":
        fin = "iy"
    elif fin == "ue" and init in ("l", "n"):
        fin = "ve"
    elif fin in _FINAL_NORM_MAP:
        fin = _FINAL_NORM_MAP[fin]

    if fin not in SYM2ID or SYM2ID[fin] not in FINAL_IDS:
        # Handle erhua like 'ar', 'anr', 'ir', 'our'
        if len(fin) >= 2 and fin.endswith("r"):
            f0 = fin[:-1]
            if f0 in _FINAL_NORM_MAP:
                f0 = _FINAL_NORM_MAP[f0]
            if init in ("z", "c", "s") and f0 == "i":
                f0 = "ix"
            elif init in ("zh", "ch", "sh", "r") and f0 == "i":
                f0 = "iy"
            elif init in ("j", "q", "x") and f0 == "u":
                f0 = "v"
            if f0 in SYM2ID and SYM2ID[f0] in FINAL_IDS:
                return init, f0
        return init, None
    return init, fin


def pinyin_text_to_ids_tones(text: str) -> Tuple[List[int], List[int]]:
    """Parse accented Mandarin pinyin text like `ni2 hao3 / jin1 tian1 _ tian1 qi4 hao3 ?`
    into (ids, tones) matching src/zhima_tts.cpp bit-for-bit.
    """
    ids: List[int] = [ID_BOS]
    tones: List[int] = [0]
    fin_punct = 0

    s = text.strip()
    if s.endswith("?") or s.endswith("？"):
        fin_punct = ID_Q
    elif s.endswith("!") or s.endswith("！"):
        fin_punct = ID_EX

    # Normalize punctuation separators
    s = re.sub(r"[，,、。.;；：:]+", " _ ", s)
    s = re.sub(r"[？?！!]+", " ", s)
    toks = s.split()
    for tok in toks:
        if tok == "/":
            if ids[-1] != ID_SP and ids[-1] != ID_PAU and ids[-1] != ID_BOS:
                ids.append(ID_SP)
                tones.append(0)
            continue
        if tok == "_":
            if ids[-1] == ID_SP:
                ids[-1] = ID_PAU
            elif ids[-1] != ID_PAU and ids[-1] != ID_BOS:
                ids.append(ID_PAU)
                tones.append(0)
            continue

        # Parse syllable + optional tone digit 1..5
        m = re.match(r"^([a-zA-ZüÜ:]+)([1-5]?)$", tok)
        if not m:
            continue
        base = m.group(1).lower()
        tone = int(m.group(2)) if m.group(2) else 5

        has_erhua = False
        if len(base) >= 3 and base != "er" and base.endswith("r"):
            # Try splitting without trailing r only if whole word isn't a valid syllable
            _i0, _f0 = split_pinyin_syllable(base)
            if _f0 is None:
                base = base[:-1]
                has_erhua = True

        init, fin = split_pinyin_syllable(base)
        if fin is None:
            continue
        if init is not None:
            ids.append(SYM2ID[init])
            tones.append(tone)
        ids.append(SYM2ID[fin])
        tones.append(tone)
        if has_erhua:
            ids.append(SYM2ID["er"])
            tones.append(5)

    # Trim trailing sp/pau
    while len(ids) > 1 and ids[-1] in (ID_SP, ID_PAU):
        ids.pop()
        tones.pop()
    if fin_punct:
        ids.append(fin_punct)
        tones.append(0)
    ids.append(ID_EOS)
    tones.append(0)
    return ids, tones
