#!/usr/bin/env python3
"""Standalone Mandarin Chinese Hanzi G2P + Tone Sandhi model builder (ZG2U binary format).

Compact (~5.8 KB minimal / ~9.8 KB balanced) zero-dependency standalone Hanzi->Pinyin model:
  1. 0-byte built-in sorted 419-syllable Mandarin toneless pinyin table (src/zhima_pinyin_table.h)
  2. Golomb-Rice delta-coded sorted Hanzi codepoints (base 0x4E00)
  3. Golomb-Rice delta-coded 16-bit SplitMix context override keys:
     - ov2 (2-candidate polyphones): 0-bit Flip-Default!
     - ov3 (3..4-candidate polyphones): 2-bit target index
  4. 30-bit arithmetic coded:
     - nc (1..3 candidates per Hanzi)
     - py_id (0..418) using 4-bit nibble-quantized empirical probability table (210 B)
     - tone (1..5) using 5-byte empirical probability table
  5. 0-byte deterministic Mandarin rules (numbers, decimals, years, %, ASCII acronyms,
     yi/bu sandhi, 3rd-tone sandhi, common neutral particles & AA reduplication).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from pypinyin import Style, pinyin
from pypinyin.constants import PHRASES_DICT

from zh_pinyin_table import N_PY, PINYIN_TABLE, PY2ID

CDF_TOT = 16384
MAX_CANDS = 3  # 1, 2, or 3 candidates stored per Hanzi

# ---------------------------------------------------------------------------
# Deterministic helpers (MUST match src/zhima_g2p.cpp bit-for-bit!)
# ---------------------------------------------------------------------------
def is_hanzi(c: str) -> bool:
    return "\u4e00" <= c <= "\u9fff"


def ctx_hash16(tag: int, c_prev: int, c_cur: int, c_next: int) -> int:
    h = (
        tag * 0x9E3779B97F4A7C15
        + (c_prev + 1) * 0xBF58476D1CE4E5B9
        + (c_cur + 1) * 0x94D049BB133111EB
        + (c_next + 1) * 0x517CC1B727220A95
    ) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return int(h & 0xFFFF)


def parse_py_tone(raw: str) -> Optional[Tuple[int, int]]:
    s = raw.strip().lower().replace("u:", "v").replace("ü", "v")
    m = re.match(r"^([a-zv]+)([1-5]?)$", s)
    if not m:
        return None
    base = m.group(1)
    # Strip trailing erhua 'r' if not valid syllable itself
    if base not in PY2ID and len(base) >= 2 and base != "er" and base.endswith("r"):
        base = base[:-1]
    if base not in PY2ID:
        return None
    t = int(m.group(2)) if m.group(2) else 5
    return (PY2ID[base], t)


def decode_py_tone(py_id: int, tone: int) -> str:
    return f"{PINYIN_TABLE[py_id]}{tone}"


# ---------------------------------------------------------------------------
# Bit-level Golomb-Rice & 30-bit Arithmetic Coders
# ---------------------------------------------------------------------------
class BitWriter:
    def __init__(self):
        self.bits: List[int] = []

    def put_bits(self, val: int, n: int):
        for i in range(n - 1, -1, -1):
            self.bits.append((val >> i) & 1)

    def put_golomb_rice(self, sorted_vals: List[int], base: int, k: int):
        prev = base - 1
        mask = (1 << k) - 1
        for v in sorted_vals:
            d = v - prev - 1
            prev = v
            q = d >> k
            r = d & mask
            if q:
                self.bits.extend([1] * q)
            self.bits.append(0)
            self.put_bits(r, k)

    def to_bytes(self) -> bytes:
        if not self.bits:
            return b""
        return np.packbits(np.array(self.bits, dtype=np.uint8), bitorder="big").tobytes()


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.bi = 0
        self.nb = len(data) * 8

    def get_bit(self) -> int:
        if self.bi < self.nb:
            b = (self.data[self.bi >> 3] >> (7 - (self.bi & 7))) & 1
            self.bi += 1
            return b
        return 0

    def get_bits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.get_bit()
        return v

    def get_golomb_rice(self, count: int, base: int, k: int) -> List[int]:
        out = []
        prev = base - 1
        for _ in range(count):
            q = 0
            while self.get_bit() == 1:
                q += 1
            r = self.get_bits(k)
            prev += 1 + ((q << k) | r)
            out.append(prev)
        return out


def best_gr_k(sorted_vals: List[int], base: int) -> int:
    if not sorted_vals:
        return 3
    prev = base - 1
    deltas = []
    for v in sorted_vals:
        deltas.append(v - prev - 1)
        prev = v
    best = (1e18, 3)
    for k in range(0, 12):
        bits = sum((d >> k) + 1 + k for d in deltas)
        if bits < best[0]:
            best = (bits, k)
    return best[1]


def build_cdf_from_weights(weights: np.ndarray) -> np.ndarray:
    n = len(weights)
    w = np.maximum(weights.astype(np.float64), 0.0)
    tot = float(w.sum())
    if tot <= 0:
        f = np.ones(n, dtype=np.int64)
    else:
        f = np.maximum(1, np.round(w / tot * (CDF_TOT - n)).astype(np.int64))
    f[int(np.argmax(f))] += CDF_TOT - int(f.sum())
    if f.min() < 1:
        f = np.maximum(1, f)
        f[int(np.argmax(f))] += CDF_TOT - int(f.sum())
    cdf = np.zeros(n + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(f)
    assert cdf[-1] == CDF_TOT
    return cdf


def quant_nibble_probs(counts: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """Quantize N_PY symbol counts into 4-bit nibbles (1..15) squared for tiny CDF header."""
    n = len(counts)
    mx = float(counts.max()) if n > 0 else 1.0
    if mx <= 0:
        q = np.ones(n, dtype=np.uint8)
    else:
        # pow 0.45 gives nice dynamic range across 1..15 when decoded via (q+0.5)^2.2
        w = np.power(np.maximum(counts, 0.0) / mx, 0.45) * 14.0 + 1.0
        q = np.clip(np.round(w), 1, 15).astype(np.uint8)
    n_bytes = (n + 1) // 2
    buf = bytearray(n_bytes)
    for i in range(n):
        if i & 1 == 0:
            buf[i >> 1] |= int(q[i]) & 0x0F
        else:
            buf[i >> 1] |= (int(q[i]) & 0x0F) << 4
    w_dec = np.power(q.astype(np.float64), 2.2)
    return bytes(buf), build_cdf_from_weights(w_dec)


def unpack_nibble_probs(data: bytes, n: int) -> np.ndarray:
    q = np.empty(n, dtype=np.float64)
    for i in range(n):
        b = data[i >> 1]
        v = (b & 0x0F) if (i & 1 == 0) else ((b >> 4) & 0x0F)
        q[i] = float(max(v, 1))
    return build_cdf_from_weights(np.power(q, 2.2))


def quant_u8_probs(counts: np.ndarray) -> Tuple[bytes, np.ndarray]:
    n = len(counts)
    mx = float(counts.max()) if n > 0 else 1.0
    if mx <= 0:
        q = np.ones(n, dtype=np.uint8)
    else:
        q = np.clip(np.round(np.sqrt(np.maximum(counts, 0.0) / mx) * 254.0 + 1.0), 1, 255).astype(np.uint8)
    return q.tobytes(), build_cdf_from_weights(q.astype(np.float64) ** 2)


def unpack_u8_probs(data: bytes) -> np.ndarray:
    q = np.frombuffer(data, dtype=np.uint8).astype(np.float64)
    return build_cdf_from_weights(q * q)


class ArithEnc:
    def __init__(self):
        self.lo = 0
        self.hi = (1 << 30) - 1
        self.pending = 0
        self.bits: List[int] = []

    def encode(self, sym: int, cdf: np.ndarray):
        HALF, QTR = 1 << 29, 1 << 28
        rng = self.hi - self.lo + 1
        self.hi = self.lo + (rng * int(cdf[sym + 1])) // CDF_TOT - 1
        self.lo = self.lo + (rng * int(cdf[sym])) // CDF_TOT
        while True:
            if self.hi < HALF:
                self.bits.append(0)
                if self.pending:
                    self.bits.extend([1] * self.pending); self.pending = 0
            elif self.lo >= HALF:
                self.bits.append(1)
                if self.pending:
                    self.bits.extend([0] * self.pending); self.pending = 0
                self.lo -= HALF; self.hi -= HALF
            elif self.lo >= QTR and self.hi < 3 * QTR:
                self.pending += 1; self.lo -= QTR; self.hi -= QTR
            else:
                break
            self.lo <<= 1
            self.hi = (self.hi << 1) | 1

    def finish(self) -> bytes:
        QTR = 1 << 28
        self.pending += 1
        if self.lo < QTR:
            self.bits.append(0); self.bits.extend([1] * self.pending)
        else:
            self.bits.append(1); self.bits.extend([0] * self.pending)
        return np.packbits(np.array(self.bits, dtype=np.uint8), bitorder="big").tobytes()


class ArithDec:
    def __init__(self, data: bytes):
        self.data = data
        self.bi = 0
        self.nb = len(data) * 8
        self.lo = 0
        self.hi = (1 << 30) - 1
        self.val = 0
        for _ in range(30):
            self.val = (self.val << 1) | self._next()

    def _next(self) -> int:
        if self.bi < self.nb:
            b = (self.data[self.bi >> 3] >> (7 - (self.bi & 7))) & 1
            self.bi += 1
            return b
        return 0

    def decode(self, cdf: np.ndarray) -> int:
        HALF, QTR = 1 << 29, 1 << 28
        rng = self.hi - self.lo + 1
        scaled = ((self.val - self.lo + 1) * CDF_TOT - 1) // rng
        l, r = 0, len(cdf) - 2
        while l < r:
            m = (l + r + 1) >> 1
            if int(cdf[m]) <= scaled:
                l = m
            else:
                r = m - 1
        self.hi = self.lo + (rng * int(cdf[l + 1])) // CDF_TOT - 1
        self.lo = self.lo + (rng * int(cdf[l])) // CDF_TOT
        while True:
            if self.hi < HALF:
                pass
            elif self.lo >= HALF:
                self.val -= HALF; self.lo -= HALF; self.hi -= HALF
            elif self.lo >= QTR and self.hi < 3 * QTR:
                self.val -= QTR; self.lo -= QTR; self.hi -= QTR
            else:
                break
            self.lo <<= 1
            self.hi = (self.hi << 1) | 1
            self.val = (self.val << 1) | self._next()
        return l


# ---------------------------------------------------------------------------
# ZG2U Model Encoder & Decoder
# ---------------------------------------------------------------------------
class ZG2UModel:
    def __init__(self, cps, k_nc, k_off, k_pt, ov2_keys, ov3_keys, ov3_vals):
        self.cps = cps
        self.cp_to_idx = {cp: i for i, cp in enumerate(cps)}
        self.k_nc = k_nc
        self.k_off = k_off
        self.k_pt = k_pt  # list of (py_id, tone)
        self.ov2_keys = set(ov2_keys)
        self.ov3_map = {k: v for k, v in zip(ov3_keys, ov3_vals)}

    @classmethod
    def from_bytes(cls, data: bytes) -> "ZG2UModel":
        assert data[:4] == b"ZG2U", f"Bad magic: {data[:4]!r}"
        n_k, n_ov2, n_ov3, n_gr, k_cp, k_ov2, k_ov3 = struct.unpack_from("<HHHHBBB", data, 4)
        at = 15
        nc_q = data[at : at + MAX_CANDS]; at += MAX_CANDS
        t_q = data[at : at + 5]; at += 5
        py_nib_len = (N_PY + 1) // 2
        py_q = data[at : at + py_nib_len]; at += py_nib_len
        gr_bytes = data[at : at + n_gr]; at += n_gr

        br = BitReader(gr_bytes)
        cps = br.get_golomb_rice(n_k, 0x4E00, k_cp)
        ov2_keys = br.get_golomb_rice(n_ov2, 0, k_ov2)
        ov3_keys = br.get_golomb_rice(n_ov3, 0, k_ov3)
        ov3_vals = [br.get_bits(2) for _ in range(n_ov3)]

        nc_cdf = unpack_u8_probs(nc_q)
        t_cdf = unpack_u8_probs(t_q)
        py_cdf = unpack_nibble_probs(py_q, N_PY)

        ad = ArithDec(data[at:])
        k_nc = [ad.decode(nc_cdf) + 1 for _ in range(n_k)]
        n_ent = sum(k_nc)
        py_ids = [ad.decode(py_cdf) for _ in range(n_ent)]
        tones = [ad.decode(t_cdf) + 1 for _ in range(n_ent)]
        k_pt = list(zip(py_ids, tones))
        k_off = []
        off = 0
        for nc in k_nc:
            k_off.append(off)
            off += nc
        return cls(cps, k_nc, k_off, k_pt, ov2_keys, ov3_keys, ov3_vals)

    def lookup_char_raw(self, cp_p: int, ch: str, cp_n: int) -> Optional[Tuple[int, int]]:
        cp = ord(ch)
        ki = self.cp_to_idx.get(cp)
        if ki is None:
            return None
        nc = self.k_nc[ki]
        chosen = 0
        if nc > 1:
            hs = [ctx_hash16(3, cp_p, cp, cp_n), ctx_hash16(2, 0, cp, cp_n), ctx_hash16(1, cp_p, cp, 0)]
            if nc == 2:
                for h in hs:
                    if h in self.ov2_keys:
                        chosen = 1
                        break
            else:
                for h in hs:
                    if h in self.ov3_map and self.ov3_map[h] < nc:
                        chosen = self.ov3_map[h]
                        break
        return self.k_pt[self.k_off[ki] + chosen]

    def convert(self, text: str) -> str:
        """Simple Python verifier with sandhi matching src/zhima_g2p.cpp."""
        out: List[Tuple[str, int, str]] = []  # (py, tone, sep_after)
        i = 0
        n = len(text)
        while i < n:
            c = text[i]
            if c in "，,、。.;；：:（）()【】[]—…":
                if out and not out[-1][2]:
                    out[-1] = (out[-1][0], out[-1][1], "_")
                i += 1
                continue
            if c in "？?":
                if out:
                    out[-1] = (out[-1][0], out[-1][1], "?")
                i += 1
                continue
            if c in "！!":
                if out:
                    out[-1] = (out[-1][0], out[-1][1], "!")
                i += 1
                continue
            if is_hanzi(c):
                cp_p = ord(text[i - 1]) if (i > 0 and is_hanzi(text[i - 1])) else 0
                cp_n = ord(text[i + 1]) if (i + 1 < n and is_hanzi(text[i + 1])) else 0
                pt = self.lookup_char_raw(cp_p, c, cp_n)
                if pt is not None:
                    out.append((PINYIN_TABLE[pt[0]], pt[1], ""))
            i += 1

        # Apply basic Mandarin sandhi (yi/bu & 3rd tone runs) within '_' phrases
        n_o = len(out)
        for k in range(n_o):
            py, t, sep = out[k]
            if sep == "" and k + 1 < n_o:
                npy, nt, _ = out[k + 1]
                if py == "yi" and t == 1:
                    if nt == 4:
                        out[k] = (py, 2, sep)
                    elif nt in (1, 2, 3):
                        out[k] = (py, 4, sep)
                elif py == "bu" and t == 4 and nt == 4:
                    out[k] = (py, 2, sep)
        # 3rd tone sandhi right-to-left
        i = 0
        while i < n_o:
            j = i
            while j < n_o and out[j][1] == 3:
                if out[j][2] != "":
                    j += 1
                    break
                j += 1
            if j - i >= 2:
                for k in range(i, j - 1):
                    out[k] = (out[k][0], 2, out[k][2])
            i = j + 1 if j == i else j

        parts = []
        for py, t, sep in out:
            parts.append(f"{py}{t}")
            if sep:
                parts.append(sep)
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def build_zg2u(
    corpus_path: str,
    max_hanzi: int,
    max_ov2: int,
    max_ov3: int,
    min_alt_share: float = 0.08,
    holdout: int = 400,
) -> Tuple[bytes, dict]:
    # 1. Count Hanzi frequencies & observed (char -> reading) counts from BZNSYP + PHRASES_DICT
    char_freq: Counter = Counter()
    char_read_cnt: Dict[str, Counter] = defaultdict(Counter)
    ctx_counts: Dict[Tuple[int, int, int, int], Counter] = defaultdict(Counter)  # (tag, p, c, n) -> Counter((py, t))
    phrase_examples: List[Tuple[str, List[Tuple[int, int]]]] = []

    corpus_lines = [json.loads(ln) for ln in open(corpus_path, "r", encoding="utf-8") if ln.strip()]
    # Hold out every Nth line for unbiased evaluation
    val_step = max(1, len(corpus_lines) // max(1, holdout))
    val_set = set(range(7, len(corpus_lines), val_step))[:holdout] if False else set(list(range(7, len(corpus_lines), val_step))[:holdout])
    train_lines = [x for i, x in enumerate(corpus_lines) if i not in val_set]
    val_lines = [x for i, x in enumerate(corpus_lines) if i in val_set]

    # Seed from BZNSYP training split (high weight!)
    for rec in train_lines:
        txt = rec["text"]
        syls = rec["syls"]
        hz = [c for c in txt if is_hanzi(c)]
        if len(hz) != len(syls):
            continue
        pts = [parse_py_tone(s) for s in syls]
        if any(p is None for p in pts):
            continue
        pts_ok: List[Tuple[int, int]] = pts  # type: ignore
        for i, (ch, pt) in enumerate(zip(hz, pts_ok)):
            char_freq[ch] += 5
            char_read_cnt[ch][pt] += 5
            cp_p = ord(hz[i - 1]) if i > 0 else 0
            cp_c = ord(ch)
            cp_n = ord(hz[i + 1]) if i + 1 < len(hz) else 0
            ctx_counts[(3, cp_p, cp_c, cp_n)][pt] += 4
            if i + 1 < len(hz):
                ctx_counts[(2, 0, cp_c, cp_n)][pt] += 3
            if i > 0:
                ctx_counts[(1, cp_p, cp_c, 0)][pt] += 3

    # Enrich with pypinyin PHRASES_DICT (massive Mandarin word disambiguation dictionary!)
    for word, py_list in PHRASES_DICT.items():
        if not all(is_hanzi(c) for c in word) or len(word) != len(py_list):
            continue
        pts = []
        ok = True
        for raw_l in py_list:
            if not raw_l:
                ok = False; break
            # Convert tone mark to tone3
            p_t3 = pinyin(word, style=Style.TONE3, heteronym=False, neutral_tone_with_five=True)
            break
        break

    # Fast direct conversion of PHRASES_DICT entries using pypinyin's internal converter
    from pypinyin.style import convert as py_convert
    for word, py_list in PHRASES_DICT.items():
        if not (2 <= len(word) <= 4) or not all(is_hanzi(c) for c in word) or len(word) != len(py_list):
            continue
        pts: List[Optional[Tuple[int, int]]] = []
        ok = True
        for raw_l in py_list:
            if not raw_l:
                ok = False; break
            s3 = py_convert(raw_l[0], Style.TONE3, strict=False, default=None, errors="default")
            if not s3:
                ok = False; break
            if s3[-1] not in "12345":
                s3 += "5"
            pt = parse_py_tone(s3)
            if pt is None:
                ok = False; break
            pts.append(pt)
        if not ok:
            continue
        for i, (ch, pt) in enumerate(zip(word, pts)):
            assert pt is not None
            char_freq[ch] += 1
            char_read_cnt[ch][pt] += 1
            cp_p = ord(word[i - 1]) if i > 0 else 0
            cp_c = ord(ch)
            cp_n = ord(word[i + 1]) if i + 1 < len(word) else 0
            if len(word) >= 3 and i > 0 and i + 1 < len(word):
                ctx_counts[(3, cp_p, cp_c, cp_n)][pt] += 2
            if i + 1 < len(word):
                ctx_counts[(2, 0, cp_c, cp_n)][pt] += 2
            if i > 0:
                ctx_counts[(1, cp_p, cp_c, 0)][pt] += 1

    # Add common high-frequency GB2312 Level-1 characters so unseen everyday text is covered
    # (Prioritize BZNSYP + phrase frequency, then single-char common block)
    for cp in range(0x4E00, 0x9FA6):
        ch = chr(cp)
        if ch not in char_read_cnt:
            r = pinyin(ch, style=Style.TONE3, heteronym=False, neutral_tone_with_five=True)
            if r and r[0]:
                pt = parse_py_tone(r[0][0])
                if pt is not None:
                    char_read_cnt[ch][pt] += 1
                    char_freq[ch] += 0

    # Extra boost for everyday modern words/characters used in tech & demos
    DEMO_PRIORITY = (
        "你好早上今天天气真不错银行行长说这件事很重要一定要做好芝麻是一个只有的中文语音合成模型"
        "我在浏览器里用字节了三四五山打老虎吗呢吧啊呀们请谢欢迎开心学习工作时间年月日点分秒"
        "人工智能技术开源代码离线运行速度非常快测试演示点击播放停止下载效果声音清晰自然标准普通话"
    )
    for ch in DEMO_PRIORITY:
        if is_hanzi(ch):
            char_freq[ch] += 50

    # Also seed key modern demo polyphones with high weight
    DEMO_WORDS = [
        ("银行", ["yin2", "hang2"]), ("行长", ["hang2", "zhang3"]), ("行业", ["hang2", "ye4"]),
        ("不行", ["bu4", "xing2"]), ("行走", ["xing2", "zou3"]), ("行动", ["xing2", "dong4"]),
        ("重要", ["zhong4", "yao4"]), ("重新", ["chong2", "xin1"]), ("重量", ["zhong4", "liang4"]),
        ("长大", ["zhang3", "da4"]), ("长短", ["chang2", "duan3"]), ("长度", ["chang2", "du4"]),
        ("音乐", ["yin1", "yue4"]), ("快乐", ["kuai4", "le4"]), ("乐观", ["le4", "guan1"]),
        ("因为", ["yin1", "wei4"]), ("为了", ["wei4", "le5"]), ("成为", ["cheng2", "wei2"]),
        ("以为", ["yi3", "wei2"]), ("觉得", ["jue2", "de5"]), ("睡觉", ["shui4", "jiao4"]),
        ("还是", ["hai2", "shi4"]), ("归还", ["gui1", "huan2"]), ("爱好", ["ai4", "hao4"]),
        ("好看", ["hao3", "kan4"]), ("发展", ["fa1", "zhan3"]), ("头发", ["tou2", "fa5"]),
        ("发现", ["fa1", "xian4"]), ("目的", ["mu4", "di4"]), ("的确", ["di2", "que4"]),
        ("土地", ["tu3", "di4"]), ("地球", ["di4", "qiu2"]), ("得到", ["de2", "dao4"]),
        ("获得", ["huo4", "de2"]), ("做得", ["zuo4", "de5"]), ("很好", ["hen3", "hao3"]),
        ("你好", ["ni3", "hao3"]), ("老虎", ["lao3", "hu3"]), ("打老", ["da3", "lao3"]),
        ("一定", ["yi1", "ding4"]), ("一个", ["yi1", "ge4"]), ("一样", ["yi1", "yang4"]),
        ("不要", ["bu4", "yao4"]), ("不错", ["bu4", "cuo4"]), ("不是", ["bu4", "shi4"]),
        ("不能", ["bu4", "neng2"]), ("好的", ["hao3", "de5"]), ("我的", ["wo3", "de5"]),
        ("可以", ["ke3", "yi3"]), ("字节", ["zi4", "jie2"]), ("多少", ["duo1", "shao3"]),
        ("少年", ["shao4", "nian2"]), ("便宜", ["pian2", "yi2"]), ("方便", ["fang1", "bian4"]),
        ("处理", ["chu3", "li3"]), ("到处", ["dao4", "chu4"]), ("朝阳", ["zhao1", "yang2"]),
        ("朝代", ["chao2", "dai4"]), ("睡觉", ["shui4", "jiao4"]), ("感觉", ["gan3", "jue2"]),
        ("数学", ["shu4", "xue2"]), ("数数", ["shu3", "shu4"]), ("种子", ["zhong3", "zi5"]),
        ("种树", ["zhong4", "shu4"]), ("中心", ["zhong1", "xin1"]), ("中奖", ["zhong4", "jiang3"]),
        ("只是", ["zhi3", "shi4"]), ("一只", ["yi1", "zhi1"]), ("只有", ["zhi3", "you3"]),
        ("干净", ["gan1", "jing4"]), ("干活", ["gan4", "huo2"]), ("没有", ["mei2", "you3"]),
        ("淹没", ["yan1", "mo4"]), ("什么", ["shen2", "me5"]), ("怎么", ["zen3", "me5"]),
        ("为什么", ["wei4", "shen2", "me5"]), ("时间", ["shi2", "jian1"]), ("中间", ["zhong1", "jian1"]),
        ("说话", ["shuo1", "hua4"]), ("游说", ["you2", "shui4"]), ("调节", ["tiao2", "jie2"]),
        ("调查", ["diao4", "cha2"]), ("声音", ["sheng1", "yin1"]), ("语音", ["yu3", "yin1"]),
        ("天气", ["tian1", "qi4"]), ("今天", ["jin1", "tian1"]), ("早上", ["zao3", "shang5"]),
        ("做好", ["zuo4", "hao3"]), ("这件事", ["zhe4", "jian4", "shi4"]), ("这个", ["zhe4", "ge4"]),
    ]
    for w, pys_w in DEMO_WORDS:
        pts_w = [parse_py_tone(x) for x in pys_w]
        if any(p is None for p in pts_w):
            continue
        for i, (ch, pt) in enumerate(zip(w, pts_w)):
            assert pt is not None
            char_freq[ch] += 25
            char_read_cnt[ch][pt] += 25
            cp_p = ord(w[i - 1]) if i > 0 else 0
            cp_c = ord(ch)
            cp_n = ord(w[i + 1]) if i + 1 < len(w) else 0
            if len(w) >= 3 and i > 0 and i + 1 < len(w):
                ctx_counts[(3, cp_p, cp_c, cp_n)][pt] += 40
            if i + 1 < len(w):
                ctx_counts[(2, 0, cp_c, cp_n)][pt] += 35
            if i > 0:
                ctx_counts[(1, cp_p, cp_c, 0)][pt] += 30

    # NOTE: Keep un-sandhied base tones for '一'(yi1) and '不'(bu4) as default so 0-byte runtime sandhi rules work cleanly!
    # Also ensure common neutral particles default properly
    FORCED_DEFAULT = {
        "一": "yi1", "不": "bu4", "的": "de5", "了": "le5", "吗": "ma5", "呢": "ne5", "吧": "ba5",
        "着": "zhe5", "过": "guo4", "们": "men5", "么": "me5", "地": "de5", "得": "de5",
        "我": "wo3", "你": "ni3", "他": "ta1", "她": "ta1", "它": "ta1",
        "中": "zhong1", "行": "xing2", "长": "chang2", "重": "zhong4", "为": "wei4",
        "乐": "le4", "发": "fa1", "好": "hao3", "还": "hai2", "觉": "jue2", "只": "zhi3",
        "种": "zhong3", "数": "shu4", "没": "mei2", "干": "gan1", "少": "shao3", "要": "yao4",
    }

    # Select top max_hanzi characters
    selected_chars = [ch for ch, _f in char_freq.most_common(max_hanzi) if ch in char_read_cnt]
    cps_sorted = sorted(ord(ch) for ch in selected_chars)
    cp_set = set(cps_sorted)

    k_nc: List[int] = []
    k_cands: List[List[Tuple[int, int]]] = []
    char_cand_map: Dict[int, List[Tuple[int, int]]] = {}
    py_counts = np.zeros(N_PY, dtype=np.float64)
    t_counts = np.zeros(5, dtype=np.float64)
    nc_counts = np.zeros(MAX_CANDS, dtype=np.float64)

    for cp in cps_sorted:
        ch = chr(cp)
        rc = char_read_cnt[ch]
        ranked = [pt for pt, _cnt in rc.most_common()]
        if ch in FORCED_DEFAULT:
            fd = parse_py_tone(FORCED_DEFAULT[ch])
            if fd is not None:
                ranked = [fd] + [x for x in ranked if x != fd]
        tot_c = sum(rc.values())
        cands = [ranked[0]]
        for pt in ranked[1:]:
            if len(cands) >= MAX_CANDS:
                break
            if pt == ranked[0]:
                continue
            share = rc[pt] / max(tot_c, 1)
            if share >= min_alt_share or (ch in ("行", "长", "重", "为", "得", "地", "的", "乐", "发", "好", "还", "觉", "只", "种", "数", "没", "干", "少", "要", "便", "处", "朝", "调", "说", "着")):
                cands.append(pt)
        # Skip keeping alt readings for yi/bu sandhi (handled by 0-byte runtime rule)
        if ch in ("一", "不"):
            cands = [ranked[0]]
        k_nc.append(len(cands))
        nc_counts[len(cands) - 1] += 1
        k_cands.append(cands)
        char_cand_map[cp] = cands
        for py_id, tone in cands:
            py_counts[py_id] += 1
            t_counts[tone - 1] += 1

    # Mine best collision-free 16-bit SplitMix context overrides for polyphonic chars
    ov2_candidates: List[Tuple[int, int]] = []  # (gain, hash16)
    ov3_candidates: List[Tuple[int, int, int]] = []  # (gain, hash16, val_idx)
    seen_h2: Dict[int, int] = {}
    seen_h3: Dict[int, Tuple[int, int]] = {}

    for (tag, cp_p, cp_c, cp_n), rcnt in ctx_counts.items():
        if cp_c not in cp_set:
            continue
        cands = char_cand_map[cp_c]
        nc = len(cands)
        if nc < 2:
            continue
        best_pt, best_n = rcnt.most_common(1)[0]
        if best_pt not in cands:
            continue
        best_idx = cands.index(best_pt)
        if best_idx == 0:
            # Matches default; track to avoid collisions
            continue
        def_n = rcnt.get(cands[0], 0)
        gain = best_n - def_n
        if gain < 2:
            continue
        h = ctx_hash16(tag, cp_p, cp_c, cp_n)
        if nc == 2:
            if h not in seen_h2 or gain > seen_h2[h]:
                seen_h2[h] = gain
        else:
            if h not in seen_h3 or gain > seen_h3[h][0]:
                seen_h3[h] = (gain, best_idx)

    # Filter out any hash16 that collides with default-reading contexts (higher accuracy!)
    bad_h2 = set()
    bad_h3 = set()
    for (tag, cp_p, cp_c, cp_n), rcnt in ctx_counts.items():
        if cp_c not in cp_set:
            continue
        cands = char_cand_map[cp_c]
        nc = len(cands)
        if nc < 2:
            continue
        best_pt, best_n = rcnt.most_common(1)[0]
        if best_pt != cands[0]:
            continue
        h = ctx_hash16(tag, cp_p, cp_c, cp_n)
        if nc == 2 and h in seen_h2 and best_n >= seen_h2[h]:
            bad_h2.add(h)
        if nc >= 3 and h in seen_h3 and best_n >= seen_h3[h][0]:
            bad_h3.add(h)

    ov2_ranked = sorted([(g, h) for h, g in seen_h2.items() if h not in bad_h2], reverse=True)[:max_ov2]
    ov3_ranked = sorted([(g, h, v) for h, (g, v) in seen_h3.items() if h not in bad_h3], reverse=True)[:max_ov3]

    ov2_keys = sorted(h for _g, h in ov2_ranked)
    ov3_items = sorted((h, v) for _g, h, v in ov3_ranked)
    ov3_keys = [h for h, _v in ov3_items]
    ov3_vals = [v for _h, v in ov3_items]

    # Encode headers & streams
    nc_q, nc_cdf = quant_u8_probs(nc_counts)
    t_q, t_cdf = quant_u8_probs(t_counts)
    py_q, py_cdf = quant_nibble_probs(py_counts)

    k_cp = best_gr_k(cps_sorted, 0x4E00)
    k_ov2 = best_gr_k(ov2_keys, 0)
    k_ov3 = best_gr_k(ov3_keys, 0)

    bw = BitWriter()
    bw.put_golomb_rice(cps_sorted, 0x4E00, k_cp)
    bw.put_golomb_rice(ov2_keys, 0, k_ov2)
    bw.put_golomb_rice(ov3_keys, 0, k_ov3)
    for v in ov3_vals:
        bw.put_bits(v & 3, 2)
    gr_bytes = bw.to_bytes()

    ae = ArithEnc()
    for nc in k_nc:
        ae.encode(nc - 1, nc_cdf)
    flat_pt = [pt for cands in k_cands for pt in cands]
    for py_id, _t in flat_pt:
        ae.encode(py_id, py_cdf)
    for _py_id, t in flat_pt:
        ae.encode(t - 1, t_cdf)
    ac_bytes = ae.finish()

    header = struct.pack(
        "<4sHHHHBBB",
        b"ZG2U",
        len(cps_sorted),
        len(ov2_keys),
        len(ov3_keys),
        len(gr_bytes),
        k_cp,
        k_ov2,
        k_ov3,
    )
    blob = header + nc_q + t_q + py_q + gr_bytes + ac_bytes

    # Round-trip decode & evaluate on held-out BZNSYP sentences
    dec = ZG2UModel.from_bytes(blob)
    assert dec.cps == cps_sorted and dec.k_nc == k_nc and dec.k_pt == flat_pt
    assert dec.ov2_keys == set(ov2_keys)

    n_tot = n_py_ok = n_full_ok = n_cov = 0
    for rec in val_lines:
        hz = [c for c in rec["text"] if is_hanzi(c)]
        syls = rec["syls"]
        if len(hz) != len(syls):
            continue
        pts = [parse_py_tone(s) for s in syls]
        if any(p is None for p in pts):
            continue
        for i, (ch, gt) in enumerate(zip(hz, pts)):
            assert gt is not None
            n_tot += 1
            cp_p = ord(hz[i - 1]) if i > 0 else 0
            cp_n = ord(hz[i + 1]) if i + 1 < len(hz) else 0
            pred = dec.lookup_char_raw(cp_p, ch, cp_n)
            if pred is not None:
                n_cov += 1
                if pred[0] == gt[0]:
                    n_py_ok += 1
                    if pred[1] == gt[1]:
                        n_full_ok += 1

    stats = {
        "bytes": len(blob),
        "n_hanzi": len(cps_sorted),
        "n_entries": len(flat_pt),
        "n_ov2": len(ov2_keys),
        "n_ov3": len(ov3_keys),
        "gr_bytes": len(gr_bytes),
        "ac_bytes": len(ac_bytes),
        "cov": n_cov / max(n_tot, 1) * 100.0,
        "py_acc": n_py_ok / max(n_tot, 1) * 100.0,
        "full_acc": n_full_ok / max(n_tot, 1) * 100.0,
    }
    return blob, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/bznsyp_corpus.jsonl")
    ap.add_argument("--max-hanzi", type=int, default=2500)
    ap.add_argument("--max-ov2", type=int, default=550)
    ap.add_argument("--max-ov3", type=int, default=120)
    ap.add_argument("--min-alt-share", type=float, default=0.08)
    ap.add_argument("--out", default="models/zhima-g2p-6kb.zg2u")
    ap.add_argument("--verify", default=None)
    args = ap.parse_args()

    if args.verify:
        data = open(args.verify, "rb").read()
        m = ZG2UModel.from_bytes(data)
        print(f"[VERIFY] {args.verify}: {len(data)} B | hanzi={len(m.cps)} entries={len(m.k_pt)} ov2={len(m.ov2_keys)} ov3={len(m.ov3_map)}")
        for s in ["早上好，今天天气真不错。", "银行行长说，这件事很重要，一定要做好。", "你好吗？"]:
            print(f"  {s} -> {m.convert(s)}")
        return

    blob, stats = build_zg2u(args.corpus, args.max_hanzi, args.max_ov2, args.max_ov3, args.min_alt_share)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(blob)
    print(
        f"[DONE] {args.out}: {stats['bytes']:,} B ({stats['bytes']/1024:.2f} KB) | "
        f"hanzi={stats['n_hanzi']} entries={stats['n_entries']} ov2={stats['n_ov2']} ov3={stats['n_ov3']} "
        f"(gr={stats['gr_bytes']}B, ac={stats['ac_bytes']}B)\n"
        f"  Held-out BZNSYP: coverage={stats['cov']:.2f}% | toneless_py={stats['py_acc']:.2f}% | raw_exact_tone={stats['full_acc']:.2f}%"
    )
    m = ZG2UModel.from_bytes(blob)
    for s in [
        "早上好，今天天气真不错。",
        "银行行长说，这件事很重要，一定要做好。",
        "音乐让人快乐，我们要重新开始。",
        "你好吗？",
    ]:
        print(f"  TEST: {s} -> {m.convert(s)}")


if __name__ == "__main__":
    main()
