#!/usr/bin/env python3
"""Extract BZNSYP (Data Baker Mandarin 10k) acoustic features into data/acoustic_cache.pt
and G2P corpus data/bznsyp_corpus.jsonl.

Features match zhima-tts vocode_breathy:
  - 24 kHz mono, hop = 256 samples (10.667 ms)
  - f0 : log(F0_Hz / 200.0), smoothly interpolated over unvoiced regions
  - sh : voiced harmonic log-magnitude spectrum on 64 Mel bins (0..12 kHz)
  - sn : aperiodic/noise log-magnitude spectrum on 32 Mel bins (0..12 kHz)
  - d  : frame counts per phoneme aligned from PhoneLabeling/*.interval
  - raw: [log1p(d), is_active_logit]
  - ids: phoneme IDs (layout zh-l1-1)
  - tones: 0 (break) or 1..5 per phoneme (both initial & final carry syllable tone)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyworld as pw
import soundfile as sf
from scipy.signal import resample_poly

from zh_phonemes import (
    FINAL_IDS,
    ID_BOS,
    ID_EOS,
    ID_EX,
    ID_PAU,
    ID_Q,
    ID_SP,
    INITIAL_IDS,
    SYM2ID,
    SYMBOLS,
    split_pinyin_syllable,
)

SR = 24000
HOP = 256
N_FFT_H = 512
N_BINS_H = N_FFT_H // 2 + 1  # 257
N_MH = 64
N_MN = 32

# Exact mapping for BZNSYP PhoneLabeling tokens -> zh-l1-1 symbols
_BZNSYP_MAP: Dict[str, str] = {
    "sil": "_SIL_",
    "sp": "_SP_",
    "sp1": "_SP_",
    "sp2": "_SP_",
    "ii": "ix",
    "iii": "iy",
    "iz": "ix",
    "v": "v",
    "u:": "v",
    "van": "van",
    "ve": "ve",
    "vn": "vn",
    "ue": "ve",
    "iu": "iou",
    "ui": "uei",
    "un": "uen",
    "io": "uo",
    "ng": "eng",
}

_ZERO_INIT_PREFIX = {"y", "w"}


def parse_interval(path: str) -> List[Tuple[float, float, str]]:
    """Parse Praat TextGrid / .interval file (tier 1) into [(t0, t1, phone_label), ...]."""
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    # Detect short-text vs long-text Praat TextGrid format
    items: List[Tuple[float, float, str]] = []
    if "xmin =" in txt:
        cur_t0 = cur_t1 = None
        for ln in lines:
            m0 = re.match(r"xmin\s*=\s*([0-9.eE+-]+)", ln)
            m1 = re.match(r"xmax\s*=\s*([0-9.eE+-]+)", ln)
            mt = re.match(r'text\s*=\s*"([^"]*)"', ln)
            if m0:
                cur_t0 = float(m0.group(1))
            elif m1:
                cur_t1 = float(m1.group(1))
            elif mt and cur_t0 is not None and cur_t1 is not None:
                items.append((cur_t0, cur_t1, mt.group(1).strip()))
                cur_t0 = cur_t1 = None
        # Skip header xmin/xmax entry if present (first item might be whole file)
        if len(items) > 1 and abs(items[0][0]) < 1e-6 and items[0][2] == "":
            items = items[1:]
    else:
        # Short format: header lines then triplets (t0, t1, "label")
        i = 0
        while i < len(lines) and not lines[i].startswith('"'):
            i += 1
        # Usually after tier header: t0, t1, "label"
        start = 0
        for idx, ln in enumerate(lines):
            if ln.startswith('"IntervalTier"') or ln.startswith('"TextTier"'):
                start = idx + 5
                break
        i = start
        while i + 2 < len(lines):
            try:
                t0 = float(lines[i])
                t1 = float(lines[i + 1])
                lab = lines[i + 2].strip('"').strip()
                items.append((t0, t1, lab))
                i += 3
            except ValueError:
                i += 1
    return items


def parse_prosody_file(path: str) -> Dict[str, Tuple[str, List[str], List[int], str]]:
    """Parse BZNSYP ProsodyLabeling/000001-010000.txt.

    Returns dict: utt_id -> (clean_text, syllable_pinyins_with_tone, break_after_syl, end_punct).
    """
    out: Dict[str, Tuple[str, List[str], List[int], str]] = {}
    lines = [ln.rstrip("\r\n") for ln in open(path, "r", encoding="utf-8")]
    i = 0
    while i + 1 < len(lines):
        header = lines[i].strip()
        if not header:
            i += 1
            continue
        parts = header.split("\t", 1)
        if len(parts) != 2:
            i += 1
            continue
        uid, text_raw = parts[0].strip(), parts[1].strip()
        py_line = lines[i + 1].strip()
        i += 2

        end_punct = ""
        if "？" in text_raw or "?" in text_raw:
            end_punct = "?"
        elif "！" in text_raw or "!" in text_raw:
            end_punct = "!"

        # Record prosody break (#1/#2/#3/#4) and punctuation pauses after each Hanzi char
        breaks: List[int] = []
        clean_chars: List[str] = []
        j = 0
        while j < len(text_raw):
            ch = text_raw[j]
            if ch == "#" and j + 1 < len(text_raw) and text_raw[j + 1].isdigit():
                lv = int(text_raw[j + 1])
                if breaks:
                    breaks[-1] = max(breaks[-1], lv)
                j += 2
                continue
            if ch in "，,、。.;；：:？?！!":
                if breaks and ch in "，,、。.;；：:？?！!":
                    breaks[-1] = max(breaks[-1], 3)
                j += 1
                continue
            if ch in "“”\"'‘’（）()《》<>—-…· \t":
                j += 1
                continue
            clean_chars.append(ch)
            breaks.append(0)
            j += 1

        syls = py_line.split()
        # Handle erhua: '儿' might be merged into previous syllable (e.g. 'yir1' or 'huar1')
        # Keep raw list; clean_text preserves characters for G2P corpus alignment
        if len(breaks) < len(syls):
            breaks.extend([0] * (len(syls) - len(breaks)))
        out[uid] = ("".join(clean_chars), syls, breaks[: len(syls)], end_punct)
    return out


def _build_mel_interp_matrix(n_fft_bins: int, n_mel: int, sr: int = SR) -> np.ndarray:
    """Linear-interpolation matrix from linear FFT log-mag bins to Mel-spaced log-mag bins."""
    mel_max = math.log1p((sr * 0.5) / 700.0)
    mel_grid = np.linspace(0.0, mel_max, n_mel, dtype=np.float64)
    hz_grid = 700.0 * np.expm1(mel_grid)
    u = hz_grid / (sr * 0.5) * (n_fft_bins - 1)
    M = np.zeros((n_fft_bins, n_mel), dtype=np.float64)
    for m in range(n_mel):
        i0 = int(math.floor(u[m]))
        i0 = max(0, min(i0, n_fft_bins - 2))
        fr = u[m] - i0
        M[i0, m] += 1.0 - fr
        M[i0 + 1, m] += fr
    return M


_MEL_H_MAT = _build_mel_interp_matrix(N_BINS_H, N_MH)
_MEL_N_MAT = _build_mel_interp_matrix(N_BINS_H, N_MN)


def _norm_bz_phone(lab: str) -> Tuple[str, Optional[int]]:
    """Return (canonical_sym_or_marker, optional_tone)."""
    s = lab.strip()
    if s in ("", "sil", "SIL"):
        return "_SIL_", None
    if s in ("sp", "SP", "pau"):
        return "_SP_", None
    if s.startswith("er"):
        t = int(s[-1]) if s[-1].isdigit() else None
        return "er", t

    tone: Optional[int] = None
    if s and s[-1].isdigit():
        tone = int(s[-1])
        s = s[:-1]
    if s in _BZNSYP_MAP:
        return _BZNSYP_MAP[s], tone
    if s in SYM2ID:
        return s, tone
    # Handle erhua final in interval like 'ar', 'anr', 'ir', 'ier', 'our'
    if len(s) >= 2 and s.endswith("r"):
        base = s[:-1]
        base = _BZNSYP_MAP.get(base, base)
        if base in SYM2ID:
            return base, tone
    # Fallback via split_pinyin_syllable
    init, fin = split_pinyin_syllable(s)
    if fin is not None and init is None:
        return fin, tone
    return s, tone


def _interp_f0(f0_hz: np.ndarray) -> np.ndarray:
    """Log-linearly interpolate F0 across unvoiced frames."""
    uv = f0_hz <= 40.0
    if np.all(uv):
        return np.zeros(len(f0_hz), dtype=np.float32)
    idx = np.arange(len(f0_hz))
    logf0 = np.log(np.clip(f0_hz, 50.0, 900.0) / 200.0)
    logf0[uv] = np.interp(idx[uv], idx[~uv], logf0[~uv])
    return logf0.astype(np.float32)


def _process_one(args_tuple):
    uid, wav_path, int_path, pros_info = args_tuple
    try:
        audio, sr_in = sf.read(wav_path, dtype="float64")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr_in != SR:
            g = math.gcd(int(sr_in), SR)
            audio = resample_poly(audio, SR // g, int(sr_in) // g)
        audio = audio.astype(np.float64)
        peak = float(np.max(np.abs(audio)))
        if peak < 1e-4:
            return None
        # Gentle loudness normalization to consistent scale for CheapTrick
        audio = audio / max(peak, 0.05) * 0.65

        # Parse intervals
        raw_ints = parse_interval(int_path)
        if not raw_ints:
            return None

        clean_text, syls, breaks, end_punct = pros_info
        # Extract syllable tones (1..5) from ProsodyLabeling
        syl_tones: List[int] = []
        for sy in syls:
            m = re.match(r"^[a-zA-ZüÜ:]+([1-5]?)$", sy)
            t = int(m.group(1)) if (m and m.group(1)) else 5
            syl_tones.append(t)

        # Build (sym_id, tone, t0, t1) sequence
        # Also trim excessive leading/trailing silence to max ~12 frames (~128 ms)
        frame_period_ms = (HOP / SR) * 1000.0
        n_frames_audio = max(1, int(math.floor(len(audio) / HOP)))

        mapped_items: List[Tuple[int, int, int]] = []  # (id, tone, n_frames)
        syl_ptr = 0
        pending_init: Optional[Tuple[int, int]] = None  # (id, d_frames)

        raw_seq: List[Tuple[str, Optional[int], int]] = []
        prev_end_f = 0
        for t0, t1, lab in raw_ints:
            f0_i = max(prev_end_f, int(round(t0 * SR / HOP)))
            f1_i = min(n_frames_audio, int(round(t1 * SR / HOP)))
            df = f1_i - f0_i
            if df <= 0:
                continue
            prev_end_f = f1_i
            sym, tone_opt = _norm_bz_phone(lab)
            if sym == "_SIL_" or sym == "_SP_":
                raw_seq.append((sym, 0, df))
            elif sym in SYM2ID:
                raw_seq.append((sym, tone_opt, df))
            else:
                # Unknown token in this utterance: skip utterance cleanly
                return ("BAD_TOK", sym)

        if not raw_seq:
            return None

        # Trim very long leading/trailing silences
        while raw_seq and raw_seq[0][0] in ("_SIL_", "_SP_") and raw_seq[0][2] > 14:
            # We'll trim audio start offset too
            break
        start_trim_f = 0
        if raw_seq[0][0] in ("_SIL_", "_SP_") and raw_seq[0][2] > 10:
            cut = raw_seq[0][2] - 8
            start_trim_f = cut
            raw_seq[0] = (raw_seq[0][0], 0, 8)
        end_trim_f = n_frames_audio
        if raw_seq[-1][0] in ("_SIL_", "_SP_") and raw_seq[-1][2] > 10:
            cut = raw_seq[-1][2] - 8
            end_trim_f = n_frames_audio - cut
            raw_seq[-1] = (raw_seq[-1][0], 0, 8)

        # Assign tones & map _SIL_/_SP_ -> <bos>, <eos>, _, <sp>
        ids_l: List[int] = []
        tones_l: List[int] = []
        d_l: List[int] = []
        n_total = len(raw_seq)
        for idx, (sym, tone_opt, df) in enumerate(raw_seq):
            if sym in ("_SIL_", "_SP_"):
                if idx == 0:
                    ids_l.append(ID_BOS)
                    tones_l.append(0)
                    d_l.append(df)
                elif idx == n_total - 1:
                    if end_punct == "?":
                        ids_l.append(ID_Q)
                        tones_l.append(0)
                        d_l.append(max(1, df // 2))
                        ids_l.append(ID_EOS)
                        tones_l.append(0)
                        d_l.append(max(1, df - df // 2))
                    elif end_punct == "!":
                        ids_l.append(ID_EX)
                        tones_l.append(0)
                        d_l.append(max(1, df // 2))
                        ids_l.append(ID_EOS)
                        tones_l.append(0)
                        d_l.append(max(1, df - df // 2))
                    else:
                        ids_l.append(ID_EOS)
                        tones_l.append(0)
                        d_l.append(df)
                else:
                    if df >= 6 or sym == "_SIL_":
                        ids_l.append(ID_PAU)
                    else:
                        ids_l.append(ID_SP)
                    tones_l.append(0)
                    d_l.append(df)
            else:
                sid = SYM2ID[sym]
                if sid in INITIAL_IDS:
                    # Wait for following final's tone if available
                    cur_t = syl_tones[syl_ptr] if syl_ptr < len(syl_tones) else 5
                    if tone_opt is not None and 1 <= tone_opt <= 5:
                        cur_t = tone_opt
                    ids_l.append(sid)
                    tones_l.append(cur_t)
                    d_l.append(df)
                else:
                    cur_t = tone_opt if (tone_opt is not None and 1 <= tone_opt <= 5) else (
                        syl_tones[syl_ptr] if syl_ptr < len(syl_tones) else 5
                    )
                    # Back-fill preceding initial's tone to match final
                    if ids_l and ids_l[-1] in INITIAL_IDS:
                        tones_l[-1] = cur_t
                    ids_l.append(sid)
                    tones_l.append(cur_t)
                    d_l.append(df)
                    syl_ptr += 1

        # Guarantee BOS / EOS framing
        if not ids_l or ids_l[0] != ID_BOS:
            ids_l.insert(0, ID_BOS)
            tones_l.insert(0, 0)
            d_l.insert(0, 1)
        if ids_l[-1] != ID_EOS:
            if end_punct == "?":
                ids_l.append(ID_Q); tones_l.append(0); d_l.append(1)
            elif end_punct == "!":
                ids_l.append(ID_EX); tones_l.append(0); d_l.append(1)
            ids_l.append(ID_EOS)
            tones_l.append(0)
            d_l.append(1)

        total_f = sum(d_l)
        if total_f < 20 or total_f > 1800:
            return None

        # Slice trimmed audio
        a0 = start_trim_f * HOP
        a1 = min(len(audio), a0 + total_f * HOP)
        if a1 - a0 < total_f * HOP:
            pad_len = total_f * HOP - (a1 - a0)
            aud_seg = np.pad(audio[a0:a1], (0, pad_len))
        else:
            aud_seg = audio[a0:a1]

        # Extract WORLD features at exact hop = 256 / 24000 s
        _f0, t = pw.dio(aud_seg, SR, frame_period=frame_period_ms, f0_floor=70.0, f0_ceil=650.0)
        f0_hz = pw.stonemask(aud_seg, _f0, t, SR)
        sp = pw.cheaptrick(aud_seg, f0_hz, t, SR, fft_size=N_FFT_H)
        ap = pw.d4c(aud_seg, f0_hz, t, SR, fft_size=N_FFT_H)

        # Match exact frame count total_f
        def _fit_len(arr, tgt):
            if arr.shape[0] >= tgt:
                return arr[:tgt]
            pad_n = tgt - arr.shape[0]
            if arr.ndim == 1:
                return np.pad(arr, (0, pad_n), mode="edge")
            return np.pad(arr, ((0, pad_n), (0, 0)), mode="edge")

        f0_hz = _fit_len(f0_hz, total_f)
        sp = _fit_len(sp, total_f)
        ap = _fit_len(ap, total_f)

        # Decompose CheapTrick power spectrum into harmonic & aperiodic log-magnitude spectra
        # WORLD sp is power spectrum (amplitude^2), ap is aperiodicity ratio in [0, 1]
        ap_c = np.clip(ap, 1e-4, 0.9999)
        amp_tot = np.sqrt(np.maximum(sp, 1e-12))
        # Harmonic vs noise weighting matching vocode_breathy pulse/noise balance:
        #   In vocode_breathy, pulse is unit-RMS harmonic comb, noise is unit-std Gaussian.
        #   Log-mag is ln(amplitude).
        amp_h = amp_tot * np.sqrt(np.clip(1.0 - ap_c * ap_c, 1e-5, 1.0))
        amp_n = amp_tot * ap_c

        log_h_257 = np.clip(np.log(np.maximum(amp_h, 1e-6)), -14.0, 6.0)
        log_n_257 = np.clip(np.log(np.maximum(amp_n, 1e-6)), -14.0, 6.0)

        # Scale gain slightly so CheapTrick loudness sits in the same range as awa-tts (-14..6 log mag)
        # Empirically calibrate offset via copy-synthesis check script!
        sh64 = (log_h_257 @ _MEL_H_MAT).astype(np.float16)
        sn32 = (log_n_257 @ _MEL_N_MAT).astype(np.float16)
        logf0 = _interp_f0(f0_hz)

        # Also check if voiced frames exist
        if float(np.sum(f0_hz > 50.0)) < 5:
            return None

        ids_arr = np.array(ids_l, dtype=np.int16)
        tones_arr = np.array(tones_l, dtype=np.int8)
        d_arr = np.array(d_l, dtype=np.int16)
        raw_arr = np.stack([np.log1p(d_arr.astype(np.float32)), np.full(len(d_arr), 4.0, dtype=np.float32)], axis=-1).astype(np.float16)

        return (uid, ids_arr, tones_arr, d_arr, raw_arr, logf0, sh64, sn32, clean_text, syls, breaks, end_punct)
    except Exception as e:
        return ("ERR", f"{uid}: {e}")


def find_bznsyp_root(base: str) -> str:
    for root, dirs, _files in os.walk(base):
        if "Wave" in dirs and "PhoneLabeling" in dirs and "ProsodyLabeling" in dirs:
            return root
    raise FileNotFoundError(f"Could not find Wave/PhoneLabeling/ProsodyLabeling under {base}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-cache", default="data/acoustic_cache.pt")
    ap.add_argument("--out-corpus", default="data/bznsyp_corpus.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="0 = all 10000 utterances")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--inspect-only", action="store_true")
    ap.add_argument("--spec-offset", type=float, default=0.0, help="Global log-magnitude offset calibrated for vocode_breathy.")
    args = ap.parse_args()

    bz_root = find_bznsyp_root(args.raw_dir)
    wave_dir = os.path.join(bz_root, "Wave")
    int_dir = os.path.join(bz_root, "PhoneLabeling")
    pros_files = glob.glob(os.path.join(bz_root, "ProsodyLabeling", "*.txt"))
    print(f"Found BZNSYP root: {bz_root} (prosody files: {pros_files})", flush=True)

    if args.inspect_only:
        toks = set()
        sample_ints = sorted(glob.glob(os.path.join(int_dir, "*.interval")))
        for p in sample_ints[:500]:
            for _t0, _t1, lab in parse_interval(p):
                toks.add(lab)
        print(f"Scanned {min(500, len(sample_ints))} / {len(sample_ints)} intervals, {len(toks)} unique raw tokens:")
        print(sorted(toks))
        print("\nSample interval 0:", parse_interval(sample_ints[0])[:15])
        pros = parse_prosody_file(pros_files[0])
        k0 = sorted(pros.keys())[0]
        print(f"Sample prosody {k0}:", pros[k0])
        # Check unmapped tokens
        bad = set()
        for t in toks:
            sym, _ = _norm_bz_phone(t)
            if sym not in ("_SIL_", "_SP_") and sym not in SYM2ID:
                bad.add(t)
        print("Unmapped raw tokens in first 500 files:", sorted(bad))
        return

    import torch

    pros_map = parse_prosody_file(pros_files[0])
    print(f"Loaded {len(pros_map)} prosody entries", flush=True)

    tasks = []
    for uid in sorted(pros_map.keys()):
        wav_p = os.path.join(wave_dir, f"{uid}.wav")
        int_p = os.path.join(int_dir, f"{uid}.interval")
        if os.path.exists(wav_p) and os.path.exists(int_p):
            tasks.append((uid, wav_p, int_p, pros_map[uid]))
    if args.limit > 0:
        tasks = tasks[: args.limit]
    print(f"Processing {len(tasks)} utterances with {args.workers} workers...", flush=True)

    t0 = time.time()
    results = []
    bad_toks: Dict[str, int] = {}
    errs = 0
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one, tk) for tk in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if done % 1000 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} done ({time.time()-t0:.1f}s) valid={len(results)} bad={sum(bad_toks.values())} err={errs}", flush=True)
            if res is None:
                continue
            if res[0] == "BAD_TOK":
                bad_toks[res[1]] = bad_toks.get(res[1], 0) + 1
                continue
            if res[0] == "ERR":
                errs += 1
                if errs <= 5:
                    print("  ERR:", res[1], flush=True)
                continue
            results.append(res)

    results.sort(key=lambda x: x[0])
    if bad_toks:
        print(f"Skipped utterances with unmapped tokens: {sorted(bad_toks.items(), key=lambda x: -x[1])[:25]}", flush=True)

    if not results:
        raise RuntimeError("No valid utterances extracted!")

    # Apply global log-magnitude calibration offset so CheapTrick levels align nicely with vocode_breathy
    all_ids, all_tones, all_d, all_raw = [], [], [], []
    all_f0, all_sh, all_sn = [], [], []
    p_off = [0]
    f_off = [0]

    os.makedirs(os.path.dirname(args.out_corpus) or ".", exist_ok=True)
    with open(args.out_corpus, "w", encoding="utf-8") as cf:
        for uid, ids_a, tones_a, d_a, raw_a, f0_a, sh_a, sn_a, text, syls, brks, ep in results:
            all_ids.append(ids_a)
            all_tones.append(tones_a)
            all_d.append(d_a)
            all_raw.append(raw_a)
            all_f0.append(f0_a)
            sh_c = np.clip(sh_a.astype(np.float32) + args.spec_offset, -14.0, 6.0).astype(np.float16)
            sn_c = np.clip(sn_a.astype(np.float32) + args.spec_offset, -14.0, 6.0).astype(np.float16)
            all_sh.append(sh_c)
            all_sn.append(sn_c)
            p_off.append(p_off[-1] + len(ids_a))
            f_off.append(f_off[-1] + len(f0_a))
            # Build readable accented pinyin with phrase breaks for G2P builder
            reading_parts = []
            for k, sy in enumerate(syls):
                reading_parts.append(sy)
                if k < len(brks) and k + 1 < len(syls):
                    if brks[k] >= 3:
                        reading_parts.append("_")
                    elif brks[k] == 2:
                        reading_parts.append("/")
            reading = " ".join(reading_parts) + (f" {ep}" if ep else "")
            cf.write(json.dumps({"id": uid, "text": text, "reading": reading, "syls": syls, "breaks": brks}, ensure_ascii=False) + "\n")

    cache = {
        "ids": torch.from_numpy(np.concatenate(all_ids)),
        "tones": torch.from_numpy(np.concatenate(all_tones)),
        "pit": torch.from_numpy(np.concatenate(all_tones)),
        "d": torch.from_numpy(np.concatenate(all_d)),
        "raw": torch.from_numpy(np.concatenate(all_raw)),
        "p_off": torch.tensor(p_off, dtype=torch.int64),
        "f_off": torch.tensor(f_off, dtype=torch.int64),
        "f0": torch.from_numpy(np.concatenate(all_f0)),
        "sh": torch.from_numpy(np.concatenate(all_sh)),
        "sn": torch.from_numpy(np.concatenate(all_sn)),
    }
    os.makedirs(os.path.dirname(args.out_cache) or ".", exist_ok=True)
    torch.save(cache, args.out_cache)

    f0_np = cache["f0"].numpy()
    sh_np = cache["sh"].numpy().astype(np.float32)
    sn_np = cache["sn"].numpy().astype(np.float32)
    print(
        f"\n[DONE] Saved {len(results)} utts, {f_off[-1]:,} frames, {p_off[-1]:,} phonemes -> {args.out_cache} ({time.time()-t0:.1f}s)\n"
        f"  f0 log(Hz/200): mean={f0_np.mean():.3f} (≈{200*math.exp(f0_np.mean()):.1f} Hz), p10={np.percentile(f0_np,10):.3f}, p90={np.percentile(f0_np,90):.3f}\n"
        f"  sh[:,0]: mean={sh_np[:,0].mean():.2f}, p05={np.percentile(sh_np[:,0],5):.2f}, p95={np.percentile(sh_np[:,0],95):.2f}\n"
        f"  sn[:,0]: mean={sn_np[:,0].mean():.2f}, p05={np.percentile(sn_np[:,0],5):.2f}, p95={np.percentile(sn_np[:,0],95):.2f}\n"
        f"  corpus -> {args.out_corpus}",
        flush=True,
    )


if __name__ == "__main__":
    main()
