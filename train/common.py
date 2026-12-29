"""Shared primitives for training zhima-tts Mandarin acoustic models
(K2FN 1.5-2.0 KB, A5V2 512-768 B, A5HF 500 B, A26 252 B).

Completely self-contained (PyTorch + NumPy + train/zh_phonemes.py).
"""
from __future__ import annotations

import math
import struct
import time
from typing import List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from zh_phonemes import (
    ASPIRATED_FRIC_IDS,
    BREAK_IDS,
    FINAL_IDS,
    FINALS,
    ID_BOS,
    ID_EOS,
    ID_EX,
    ID_PAU,
    ID_Q,
    ID_SP,
    INITIAL_IDS,
    INITIALS,
    MAJOR_BREAK_IDS,
    N_BASE_TOK,
    N_PROS_V2,
    SYM2ID,
    SYMBOLS,
    VOCAB,
    VOICED_INITIAL_IDS,
    build_analytic_spectral_prior,
    build_analytic_spectral_prior_dyn,
    build_analytic_spectral_prior_mel,
    build_analytic_spectral_prior_mel_dyn,
    build_articulatory_matrix,
    build_duration_prior,
    build_phoneme_factor_matrix,
    build_phoneme_spring_class,
    compute_prosody_v2_np,
    mandarin_f0_prior,
    pinyin_text_to_ids_tones,
)

# ---------------------------------------------------------------------------
# Constants (must match src/zhima_tts.cpp bit-for-bit)
# ---------------------------------------------------------------------------
SR = 24000.0
HOP = 256
N_FFT_H = 512
N_BINS_H = N_FFT_H // 2 + 1  # 257
N_FFT_N = 256
N_BINS_N = N_FFT_N // 2 + 1  # 129

N_PHASE_16 = 16  # K2FN loud-vowel anti-causal glottal phase coeffs
N_PHASE_12 = 12  # A5V2/A5HF/A26 4-bit / 2-byte glottal phase coeffs

DEFAULT_GLOTTAL_PHASE_16 = np.array(
    [
        5.64694, 2.44553, -2.26767, -1.73410,
        0.00000, 0.66696, -1.33392, -1.02267,
        -0.26678, 0.17786, -0.40018, -0.08893,
        -0.88928, 0.17786, 0.26678, -1.24500,
    ],
    dtype=np.float32,
)

# 5-bit symmetric quantizer & 30-bit integer range coder parameters
QMAX = 15              # 31 signed levels: -15..0..+15 (stored as 0..30, 15 == 0)
N_SYM = 2 * QMAX + 1   # 31
CDF_TOT = 1 << 14      # 16384
LOG_STEP_B = 0.038     # exp(-127*0.038)=0.0080 .. exp(+127*0.038)=124.7

# A26 f0_bias packing range (covers male ~90 Hz to high female ~664 Hz)
A26_F0_BIAS_LO = -0.8
A26_F0_BIAS_HI = 1.2


def build_cheb_layer_basis(n_loops: int) -> np.ndarray:
    t = np.linspace(-1.0, 1.0, n_loops, dtype=np.float32)
    return np.stack([np.ones_like(t), t, 2.0 * t * t - 1.0], axis=-1)


def coarticulate_prior(x: "torch.Tensor", kern: "torch.Tensor") -> "torch.Tensor":
    B, T, C = x.shape
    xt = F.pad(x.transpose(1, 2).reshape(B * C, 1, T), (2, 2), mode="replicate")
    return F.conv1d(xt, kern).reshape(B, C, T).transpose(1, 2)


def pack_i4_deltas(ql_vec: np.ndarray) -> bytes:
    base = int(np.clip(round(float(np.median(ql_vec))), -127, 127))
    d = np.clip(ql_vec - base, -7, 7).astype(np.int32)
    packed = bytearray(len(d) // 2)
    for i in range(0, len(d), 2):
        packed[i // 2] = (int(d[i] + 8) & 0x0F) | ((int(d[i + 1] + 8) & 0x0F) << 4)
    return struct.pack("<b", base) + bytes(packed)


def unpack_i4_deltas(data: bytes, at: int, ch: int) -> Tuple[np.ndarray, int]:
    base = struct.unpack_from("<b", data, at)[0]
    at += 1
    out = np.zeros(ch, dtype=np.float32)
    for i in range(0, ch, 2):
        b = data[at + i // 2]
        out[i] = float(base + (b & 0x0F) - 8)
        out[i + 1] = float(base + ((b >> 4) & 0x0F) - 8)
    at += ch // 2
    return out, at


# ---------------------------------------------------------------------------
# Exact 30-Bit Integer Range Coder & 2-Byte Spike-and-Laplace Prior
# ---------------------------------------------------------------------------
def build_spike_laplace_cdf(p0_byte: int, beta_byte: int) -> np.ndarray:
    p0 = 0.05 + (p0_byte / 255.0) * 0.90
    beta = 0.15 + (beta_byte / 255.0) * 2.50
    ks = np.arange(-QMAX, QMAX + 1, dtype=np.float64)
    probs = np.zeros(N_SYM, dtype=np.float64)
    nz = ks != 0
    w_nz = np.exp(-beta * np.abs(ks[nz]))
    probs[nz] = (1.0 - p0) * (w_nz / w_nz.sum())
    probs[QMAX] = p0
    counts = np.maximum(1, np.round(probs * (CDF_TOT - N_SYM)).astype(np.int64))
    counts[QMAX] += CDF_TOT - int(counts.sum())
    if counts[QMAX] < 1:
        counts = np.maximum(1, counts)
        counts[int(np.argmax(counts))] += CDF_TOT - int(counts.sum())
    cdf = np.zeros(N_SYM + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(counts)
    assert cdf[-1] == CDF_TOT
    return cdf


def fit_best_2byte_prior(syms: np.ndarray) -> Tuple[int, int, float]:
    p0_emp = float((syms == QMAX).mean())
    nz_abs = np.abs(syms[syms != QMAX] - QMAX)
    mean_nz = float(nz_abs.mean()) if len(nz_abs) > 0 else 1.5
    beta_emp = -math.log(max(0.05, min(0.95, 1.0 - 1.0 / max(mean_nz, 1.05))))
    p0_b = int(np.clip(round((p0_emp - 0.05) / 0.90 * 255.0), 0, 255))
    beta_b = int(np.clip(round((beta_emp - 0.15) / 2.50 * 255.0), 0, 255))
    counts_emp = np.bincount(syms, minlength=N_SYM)
    best = (1e18, p0_b, beta_b)
    for dp in (-2, -1, 0, 1, 2):
        for db in (-4, -2, 0, 2, 4):
            pb = int(np.clip(p0_b + dp, 0, 255))
            bb = int(np.clip(beta_b + db, 0, 255))
            cdf = build_spike_laplace_cdf(pb, bb)
            freq = cdf[1:] - cdf[:-1]
            bits = float(-(counts_emp * np.log2(freq / CDF_TOT)).sum())
            if bits < best[0]:
                best = (bits, pb, bb)
    return best[1], best[2], best[0]


def range_encode(syms: np.ndarray, cdf: np.ndarray) -> bytes:
    TOP = 1 << 30
    HALF = 1 << 29
    QTR = 1 << 28
    low = 0
    high = TOP - 1
    pending = 0
    bits: List[int] = []
    cdf_l = cdf.tolist()
    for s in syms.tolist():
        rng = high - low + 1
        high = low + (rng * cdf_l[s + 1]) // CDF_TOT - 1
        low = low + (rng * cdf_l[s]) // CDF_TOT
        while True:
            if high < HALF:
                bits.append(0)
                if pending:
                    bits.extend([1] * pending)
                    pending = 0
            elif low >= HALF:
                bits.append(1)
                if pending:
                    bits.extend([0] * pending)
                    pending = 0
                low -= HALF
                high -= HALF
            elif low >= QTR and high < 3 * QTR:
                pending += 1
                low -= QTR
                high -= QTR
            else:
                break
            low <<= 1
            high = (high << 1) | 1
    pending += 1
    if low < QTR:
        bits.append(0)
        bits.extend([1] * pending)
    else:
        bits.append(1)
        bits.extend([0] * pending)
    return np.packbits(np.array(bits, dtype=np.uint8), bitorder="big").tobytes()


def range_decode(data: bytes, n_syms: int, cdf: np.ndarray) -> np.ndarray:
    TOP = 1 << 30
    HALF = 1 << 29
    QTR = 1 << 28
    bit_arr = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big").tolist()
    bi = 0
    nb = len(bit_arr)

    def next_bit() -> int:
        nonlocal bi
        if bi < nb:
            b = bit_arr[bi]
            bi += 1
            return b
        return 0

    val = 0
    for _ in range(30):
        val = (val << 1) | next_bit()

    low = 0
    high = TOP - 1
    out = np.empty(n_syms, dtype=np.int64)
    cdf_l = cdf.tolist()
    for i in range(n_syms):
        rng = high - low + 1
        scaled = ((val - low + 1) * CDF_TOT - 1) // rng
        lo, hi = 0, N_SYM - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if cdf_l[mid] <= scaled:
                lo = mid
            else:
                hi = mid - 1
        s = lo
        out[i] = s
        high = low + (rng * cdf_l[s + 1]) // CDF_TOT - 1
        low = low + (rng * cdf_l[s]) // CDF_TOT
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                val -= HALF
                low -= HALF
                high -= HALF
            elif low >= QTR and high < 3 * QTR:
                val -= QTR
                low -= QTR
                high -= QTR
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            val = (val << 1) | next_bit()
    return out


# ---------------------------------------------------------------------------
# 24 kHz Minimum-Phase Physical Vocoder & WAV Writer (Pure NumPy)
# ---------------------------------------------------------------------------
def _minphase_cep_from_logmag(logmag: np.ndarray, n_fft: int) -> np.ndarray:
    cep_sym = np.fft.irfft(np.clip(logmag, -14.0, 6.0), n=n_fft, axis=1)
    cep_mp = np.zeros_like(cep_sym)
    cep_mp[:, 0] = cep_sym[:, 0]
    cep_mp[:, 1 : n_fft // 2] = 2.0 * cep_sym[:, 1 : n_fft // 2]
    cep_mp[:, n_fft // 2] = cep_sym[:, n_fft // 2]
    return cep_mp


def _shape(src: np.ndarray, n: int, hop: int, cep_all: np.ndarray) -> np.ndarray:
    h = n // 2
    length = len(src)
    n_frames = length // hop + 3
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)
    padded = np.zeros(n_frames * hop + n + h, dtype=np.float64)
    padded[h : h + length] = src
    acc = np.zeros(length + 2 * n, dtype=np.float64)
    wsum = np.zeros(length + 2 * n, dtype=np.float64)
    w2 = w * w

    idx = (np.arange(n_frames)[:, None] * hop) + np.arange(n)[None, :]
    X = np.fft.rfft(padded[idx] * w[None, :], axis=1)
    C = np.fft.rfft(cep_all[:n_frames], axis=1)
    g = np.exp(np.clip(C.real, -14.0, 6.0))
    H = g * (np.cos(C.imag) + 1j * np.sin(C.imag))
    Y = X * H
    Y[:, 0] = Y[:, 0].real
    Y[:, -1] = Y[:, -1].real
    y_frames = np.fft.irfft(Y, n=n, axis=1) * w[None, :]

    for j in range(n_frames):
        at = j * hop
        acc[at : at + n] += y_frames[j]
        wsum[at : at + n] += w2
    return acc[h : h + length] / np.maximum(wsum[h : h + length], 1e-12)


def level(pcm: np.ndarray, target_db: float = -18.0) -> np.ndarray:
    n = len(pcm)
    if n < 480:
        return np.clip(pcm, -0.99, 0.99).astype(np.float32)
    chunks = pcm[: (n // 480) * 480].reshape(-1, 480)
    db = 10.0 * np.log10(np.mean(chunks * chunks, axis=1) + 1e-10)
    top = float(np.max(db))
    on = db[db > top - 25.0]
    mean_db = float(np.mean(on)) if len(on) > 0 else -100.0
    g = float(np.clip(10.0 ** ((target_db - mean_db) / 20.0), 0.5, 2.5))
    out = pcm * g
    peak = float(np.max(np.abs(out)))
    if peak > 0.97:
        out = out * (0.97 / peak)
    return np.clip(out, -0.99, 0.99).astype(np.float32)


def vocode_breathy(
    logf0: np.ndarray,
    spec_h: np.ndarray,
    spec_n: np.ndarray,
    seed: Optional[int] = 0,
    ends: Optional[Tuple[int, int]] = None,
    fixed_phase: Optional[np.ndarray] = None,
) -> np.ndarray:
    logf0 = np.asarray(logf0, dtype=np.float64)
    spec_h = np.asarray(spec_h, dtype=np.float64)
    spec_n = np.asarray(spec_n, dtype=np.float64)
    t_all = len(logf0)
    if t_all == 0:
        return np.zeros(0, dtype=np.float32)

    f0_log = np.log(np.clip(200.0 * np.exp(logf0), 50.0, 1100.0))
    # Deterministic SplitMix32 micro-jitter (±0.30% per glottal cycle, matches C++ awa_vocode_tier3)
    n_samp = t_all * HOP
    pulse = np.empty(n_samp, dtype=np.float64)
    ph = 0.0
    j_st = 0x12345678
    j_mul = 1.0
    inv_sr = 1.0 / SR
    nyq_h = 0.47 * SR
    two_pi = 2.0 * np.pi
    for t in range(t_all):
        fa = math.exp(f0_log[t])
        fb = math.exp(f0_log[t + 1 if t + 1 < t_all else t_all - 1])
        f = fa
        fr = math.exp(math.log(fb / fa) / HOP)
        base = t * HOP
        for j in range(HOP):
            ph += f * j_mul * inv_sr
            if ph >= 1.0:
                ph -= 1.0
                j_st = (j_st + 0x9E3779B9) & 0xFFFFFFFF
                z = j_st
                z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
                z = (z ^ (z >> 16)) & 0xFFFFFFFF
                u = ((z - 0x100000000) if z >= 0x80000000 else z) / 2147483648.0
                j_mul = 1.0 + 0.0030 * u
            th = two_pi * ph
            h = nyq_h / f
            if h < 1.0:
                h = 1.0
            nh = math.floor(h)
            s0 = math.sin(0.5 * th)
            d = 2.0 * s0
            s = nh if abs(d) < 1e-6 else (math.sin((nh + 0.5) * th) / d - 0.5)
            pulse[base + j] = (s + (h - nh) * math.cos((nh + 1.0) * th)) * math.sqrt(2.0 / h)
            f *= fr

    n_harm_frames = len(pulse) // 128 + 3
    j_idx = np.arange(n_harm_frames)
    s_idx = np.minimum(j_idx, 2 * t_all - 1)
    p_idx = s_idx >> 1
    q_idx = np.minimum((s_idx + 1) >> 1, t_all - 1)
    cep_h = _minphase_cep_from_logmag(0.5 * (spec_h[p_idx] + spec_h[q_idx]), N_FFT_H)
    if fixed_phase is not None:
        fp = np.asarray(fixed_phase, dtype=np.float64)
        for i in range(len(fp)):
            val = fp[i] / (1.0 + (i + 1) / 4.0)
            cep_h[:, 1 + i] -= val
            cep_h[:, N_FFT_H - 1 - i] += val
    out = _shape(pulse, N_FFT_H, 128, cep_h)

    if seed is not None:
        rng = np.random.default_rng(seed)
        noise_src = rng.standard_normal(t_all * HOP)
        n_noise_frames = len(noise_src) // 64 + 3
        jn = np.arange(n_noise_frames)
        pn = np.minimum(jn, 4 * t_all - 1) >> 2
        cep_n = _minphase_cep_from_logmag(spec_n[pn], N_FFT_N)
        out = out + _shape(noise_src, N_FFT_N, 64, cep_n)

    if ends is not None:
        n_samp = float(len(out))
        a = max(ends[0] * HOP / 4.0, 1.0)
        b = max(ends[1] * HOP / 4.0, 1.0)
        idx = np.arange(len(out), dtype=np.float64)
        fade_in = 0.5 - 0.5 * np.cos(np.pi * np.clip((idx - a) / a, 0.0, 1.0))
        fade_out = 0.5 - 0.5 * np.cos(np.pi * np.clip((n_samp - b - idx) / b, 0.0, 1.0))
        out = out * fade_in * fade_out

    return level(out.astype(np.float32))


def write_wav(path: str, pcm: np.ndarray, sr: int = 24000) -> None:
    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(pcm16)))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", len(pcm16)))
        f.write(pcm16)


# ---------------------------------------------------------------------------
# PyTorch Quantization, Layers, Cache & Acoustic Loss
# ---------------------------------------------------------------------------
def rn(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1.2e-7)


def make_mel_dct_basis(n_bins: int, n_coeffs: int, device, sr: float = SR):
    hz = torch.linspace(0.0, sr / 2.0, n_bins, device=device, dtype=torch.float32)
    mel = torch.log1p(hz / 700.0)
    theta_mel = (mel / mel[-1]) * math.pi
    k = torch.arange(n_coeffs, device=device, dtype=torch.float32)[:, None]
    return torch.cos(k * theta_mel[None, :])


def project_to_mcep(spec, B, w_mel):
    # Solve on CPU to ensure MPS/CUDA/CPU universal stability
    orig_dev = spec.device
    B_c = B.detach().cpu().float()
    w_c = w_mel.detach().cpu().float()
    BW = B_c * w_c[None, :]
    G = BW @ B_c.T + 1e-6 * torch.eye(B_c.shape[0])
    rhs = spec.detach().cpu().float() @ BW.T
    out = torch.linalg.solve(G, rhs.transpose(-1, -2)).transpose(-1, -2)
    return out.to(orig_dev)


def build_exp_kernels(tau_fwd, tau_bwd, half_k: int = 5):
    tf = F.softplus(tau_fwd).clamp(0.15, 5.0)[:, None]
    tb = F.softplus(tau_bwd).clamp(0.15, 5.0)[:, None]
    t_neg = torch.arange(half_k, 0, -1, device=tau_fwd.device, dtype=tau_fwd.dtype)[None, :]
    t_pos = torch.arange(1, half_k + 1, device=tau_fwd.device, dtype=tau_fwd.dtype)[None, :]
    kern = torch.cat([torch.exp(-t_neg / tf), torch.ones_like(tf), torch.exp(-t_pos / tb)], dim=-1)
    kern = kern / kern.sum(dim=-1, keepdim=True)
    return kern.unsqueeze(1)


def q_i8_ste(w, use_qat: bool):
    if not use_qat:
        return w
    sc = w.abs().amax().clamp_min(1e-5) / 127.0
    return w + (torch.clamp(torch.round(w / sc), -127.0, 127.0) * sc - w).detach()


def pack_i8(t) -> bytes:
    a = t.detach().float().cpu().numpy()
    sc = float(max(np.abs(a).max(), 1e-5) / 127.0)
    return np.array([sc], dtype="<f2").tobytes() + np.clip(np.round(a / sc), -127, 127).astype(np.int8).tobytes()


def unpack_i8(data: bytes, off: int, shape):
    cnt = math.prod(shape)
    s = float(np.frombuffer(data, dtype="<f2", count=1, offset=off)[0])
    a = np.frombuffer(data, dtype=np.int8, count=cnt, offset=off + 2).astype(np.float32) * s
    return torch.from_numpy(a.reshape(shape).copy()), off + 2 + cnt


def pack_i4_phase(t) -> bytes:
    v = t.detach().float().cpu().numpy().ravel()[:N_PHASE_12]
    sc = float(np.max(np.abs(v)) / 7.0) if np.max(np.abs(v)) > 1e-8 else 1e-4
    q = np.clip(np.round(v / sc), -7, 7).astype(np.int32)
    packed = bytearray(N_PHASE_12 // 2)
    for i in range(0, N_PHASE_12, 2):
        packed[i // 2] = (int(q[i] + 8) & 0x0F) | ((int(q[i + 1] + 8) & 0x0F) << 4)
    return np.array([sc], dtype="<f2").tobytes() + bytes(packed)


def unpack_i4_phase(data: bytes, at: int):
    sc = float(np.frombuffer(data, dtype="<f2", count=1, offset=at)[0])
    at += 2
    out = np.zeros(N_PHASE_12, dtype=np.float32)
    for i in range(0, N_PHASE_12, 2):
        b = data[at + i // 2]
        out[i] = ((b & 0x0F) - 8) * sc
        out[i + 1] = (((b >> 4) & 0x0F) - 8) * sc
    at += N_PHASE_12 // 2
    return torch.from_numpy(out), at


def rd_quant_noclip(w, log_step, use_qat: bool, log_p0, log_beta, freeze_mask=None):
    if not use_qat:
        z = w.new_zeros(())
        return w, z, z

    q_log = torch.clamp(torch.round(log_step / LOG_STEP_B), -127.0, 127.0)
    q_log_st = log_step / LOG_STEP_B + (q_log - log_step / LOG_STEP_B).detach()
    s = torch.exp(q_log_st * LOG_STEP_B)

    u = w / s
    if freeze_mask is not None:
        u_eff = u * freeze_mask
        sat_pen = F.relu(u_eff.abs() - 13.0).pow(2).sum()
        q_int = torch.clamp(torch.round(u_eff), -float(QMAX), float(QMAX)) * freeze_mask
        u_st = u_eff + (q_int - u_eff).detach()
        return u_st * s, u_eff.abs().sum(), sat_pen

    sat_pen = F.relu(u.abs() - 13.0).pow(2).sum()
    q_int = torch.clamp(torch.round(u), -float(QMAX), float(QMAX))
    u_st = u + (q_int - u).detach()
    w_q = u_st * s

    p0 = torch.sigmoid(log_p0).clamp(0.05, 0.95)
    beta = F.softplus(log_beta).clamp(0.15, 2.65)
    au = u.abs()
    z_nz = 2.0 * torch.exp(-beta) * (1.0 - torch.exp(-beta * QMAX)) / (1.0 - torch.exp(-beta)).clamp_min(1e-5)
    p_zero_bump = p0 * torch.exp(-8.0 * au.clamp(max=4.0).pow(2))
    p_lap = (1.0 - p0) * torch.exp(-beta * au.clamp(min=0.5, max=25.0)) / z_nz
    bits = -torch.log2((p_zero_bump + p_lap).clamp_min(1e-12)).sum()
    return w_q, bits, sat_pen


class StratifiedAcousticCache:
    """Loads a pre-extracted Mandarin acoustic cache (.pt)."""

    def __init__(self, path: str, ch: int, cn: int, device, n_val: int = 256):
        t0 = time.time()
        self.ch, self.cn = ch, cn
        c = torch.load(path, map_location="cpu", weights_only=False)
        self.device = device
        self.p_off = c["p_off"].numpy()
        self.f_off = c["f_off"].numpy()
        self.n_total = len(self.p_off) - 1

        n_val = min(n_val, max(1, self.n_total // 8))
        stride = max(1, self.n_total // n_val)
        self.val_idx = list(range(min(15, self.n_total - 1), self.n_total, stride))[:n_val]
        val_set = set(self.val_idx)
        self.train_idx = [u for u in range(self.n_total) if u not in val_set]

        self.ids = c["ids"].to(device, dtype=torch.long)
        self.raw = c["raw"].to(device, dtype=torch.float32)
        self.d = c["d"].to(device, dtype=torch.long)
        # Clean isolated single-frame F0 octave glitches (>0.45 log-Hz from both neighbors)
        f0_np = c["f0"].numpy().astype(np.float32, copy=True)
        n_clean = 0
        for u in range(self.n_total):
            s0, s1 = int(self.f_off[u]), int(self.f_off[u + 1])
            if s1 - s0 >= 3:
                seg = f0_np[s0:s1]
                d1 = np.abs(seg[1:-1] - seg[:-2])
                d2 = np.abs(seg[1:-1] - seg[2:])
                bad = (d1 > 0.45) & (d2 > 0.45)
                if np.any(bad):
                    idx_b = np.where(bad)[0] + 1
                    seg[idx_b] = 0.5 * (seg[idx_b - 1] + seg[idx_b + 1])
                    n_clean += len(idx_b)
        self.f0 = torch.from_numpy(f0_np).to(device, dtype=torch.float32)

        ids_np = c["ids"].numpy()
        tones_np = c["tones"].numpy() if "tones" in c else c["pit"].numpy()
        pros_all = np.empty((len(ids_np), N_PROS_V2), dtype=np.float32)
        for u in range(self.n_total):
            p0, p1 = self.p_off[u], self.p_off[u + 1]
            pros_all[p0:p1] = compute_prosody_v2_np(ids_np[p0:p1], tones_np[p0:p1])
        self.pros = torch.from_numpy(pros_all).to(device, dtype=torch.float32)

        n_mh = c["sh"].shape[-1]
        n_mn = c["sn"].shape[-1]
        mel_h = torch.linspace(0.0, math.pi, n_mh, device=device)
        mel_n = torch.linspace(0.0, math.pi, n_mn, device=device)
        self.Bh = torch.cos(torch.arange(ch, device=device, dtype=torch.float32)[:, None] * mel_h[None, :])
        self.Bn = torch.cos(torch.arange(cn, device=device, dtype=torch.float32)[:, None] * mel_n[None, :])

        N = int(self.f_off[-1])
        zh = torch.empty((N, ch), device="cpu", dtype=torch.float32)
        zn = torch.empty((N, cn), device="cpu", dtype=torch.float32)
        wh = torch.ones(n_mh, device="cpu")
        wn = torch.ones(n_mn, device="cpu")
        Bh_c = self.Bh.cpu()
        Bn_c = self.Bn.cpu()
        for k in range(0, N, 200000):
            zh[k : k + 200000] = project_to_mcep(c["sh"][k : k + 200000].float(), Bh_c, wh)
            zn[k : k + 200000] = project_to_mcep(c["sn"][k : k + 200000].float(), Bn_c, wn)
        self.zh = zh.to(device)
        self.zn = zn.to(device)

        self.sh_val_map = {}
        self.sn_val_map = {}
        val_lh, val_ln = [], []
        for u in self.val_idx:
            f0_, f1_ = self.f_off[u], self.f_off[u + 1]
            sh_u = c["sh"][f0_:f1_].to(device).float()
            sn_u = c["sn"][f0_:f1_].to(device).float()
            self.sh_val_map[u] = sh_u
            self.sn_val_map[u] = sn_u
            val_lh.append(((self.zh[f0_:f1_].float() @ self.Bh - sh_u).pow(2).mean(-1).sqrt().mean().item()) * 8.686)
            val_ln.append(((self.zn[f0_:f1_].float() @ self.Bn - sn_u).pow(2).mean(-1).sqrt().mean().item()) * 8.686)
        print(
            f"Loaded cache ({self.n_total} utts, {N:,} frames, {ch}v+{cn}n Mel-DCT | "
            f"basis floor v={np.mean(val_lh):.2f}dB n={np.mean(val_ln):.2f}dB) in {time.time()-t0:.1f}s",
            flush=True,
        )

    def get_batch(self, utt_indices: List[int], include_true_spec: bool = False):
        B = len(utt_indices)
        Wp = max(int(self.p_off[u + 1] - self.p_off[u]) for u in utt_indices)
        Wf = max(int(self.f_off[u + 1] - self.f_off[u]) for u in utt_indices)
        dev = self.device

        ids = torch.zeros(B, Wp, dtype=torch.long, device=dev)
        pros = torch.zeros(B, Wp, N_PROS_V2, dtype=torch.float32, device=dev)
        raw = torch.zeros(B, Wp, 2, dtype=torch.float32, device=dev)
        d = torch.zeros(B, Wp, dtype=torch.long, device=dev)
        mask = torch.zeros(B, Wp, dtype=torch.bool, device=dev)
        f0 = torch.zeros(B, Wf, dtype=torch.float32, device=dev)
        zh = torch.zeros(B, Wf, self.ch, dtype=torch.float32, device=dev)
        zn = torch.zeros(B, Wf, self.cn, dtype=torch.float32, device=dev)
        fm = torch.zeros(B, Wf, dtype=torch.bool, device=dev)
        sh_t = torch.zeros(B, Wf, self.Bh.shape[1], dtype=torch.float32, device=dev) if include_true_spec else None
        sn_t = torch.zeros(B, Wf, self.Bn.shape[1], dtype=torch.float32, device=dev) if include_true_spec else None

        for i, u in enumerate(utt_indices):
            p0, p1 = self.p_off[u], self.p_off[u + 1]
            f0_, f1_ = self.f_off[u], self.f_off[u + 1]
            np_i, nf_i = p1 - p0, f1_ - f0_
            ids[i, :np_i] = self.ids[p0:p1]
            pros[i, :np_i] = self.pros[p0:p1]
            raw[i, :np_i] = self.raw[p0:p1]
            d[i, :np_i] = self.d[p0:p1]
            mask[i, :np_i] = True
            f0[i, :nf_i] = self.f0[f0_:f1_]
            zh[i, :nf_i] = self.zh[f0_:f1_]
            zn[i, :nf_i] = self.zn[f0_:f1_]
            fm[i, :nf_i] = True
            if include_true_spec:
                sh_t[i, :nf_i] = self.sh_val_map[u]
                sn_t[i, :nf_i] = self.sn_val_map[u]

        end = d.cumsum(1)
        f = torch.arange(Wf, device=dev)[None].expand(B, Wf).contiguous()
        ix = torch.searchsorted(end.contiguous(), f, right=True).clamp(max=Wp - 1)
        own = d.gather(1, ix).clamp_min(1)
        off = (f - (end.gather(1, ix) - own)).float()
        rel = (off + 0.5) / own
        x_pos = torch.stack(
            (rel, 1 - rel, torch.log1p(own.float()) / 4, torch.minimum(off, own - 1 - off).clamp(0, 8) / 8),
            -1,
        )
        return ids, pros, mask, raw, d, ix, x_pos, fm, f0, zh, zn, sh_t, sn_t


def _band_log_rms(spec, lo: int, hi: int):
    sub = spec[..., lo:hi].clamp(-14.0, 6.0)
    return 0.5 * (torch.logsumexp(2.0 * sub, dim=-1) - math.log(hi - lo))


def silky_native_loss(f0_p, zh_p, zn_p, dr, batch, Bh, Bn, Bh_ref=None, Bn_ref=None):
    ids, pros, mask, raw, d, ix, x_pos, fm, f0_t, zh_t, zn_t, sh_t, sn_t = batch
    W = fm.float()
    n = W.sum().clamp_min(1.0)

    v_eng = zh_t[..., 0]
    v_peak = v_eng.masked_fill(~fm, -99.0).amax(1, keepdim=True)
    vw = ((v_eng > v_peak - 2.4) & fm).float()
    vn = vw.sum().clamp_min(1.0)
    pw = ((v_eng > v_peak - 1.2) & fm).float()
    pn = pw.sum().clamp_min(1.0)

    n_eng = zn_t[..., 0]
    bw = ((n_eng > n_eng.masked_fill(~fm, -99.0).amax(1, keepdim=True) - 3.5) & fm).float()
    bn = bw.sum().clamp_min(1.0)

    sh_p = zh_p @ Bh
    sh_ref = zh_t @ (Bh_ref if Bh_ref is not None else Bh)
    sn_p = zn_p @ Bn
    sn_ref = zn_t @ (Bn_ref if Bn_ref is not None else Bn)

    eh_mel = (sh_p - sh_ref).pow(2).mean(dim=-1).add(1e-5).sqrt()
    l_h_all = (eh_mel * W).sum() / n
    l_h_loud = (eh_mel * vw).sum() / vn
    l_h_peak = (eh_mel * pw).sum() / pn
    l_h_l1 = ((sh_p - sh_ref).abs().mean(dim=-1) * vw).sum() / vn

    bands_h = [(1, 14), (14, 26), (26, 36), (36, 49), (49, 64)]
    p_bands_p = [_band_log_rms(sh_p, a, b) for a, b in bands_h]
    p_bands_t = [_band_log_rms(sh_ref, a, b) for a, b in bands_h]
    l_band_pwr = sum(((bp - bt).abs() * vw).sum() / vn for bp, bt in zip(p_bands_p, p_bands_t)) / len(bands_h)
    body_p = 0.5 * (p_bands_p[1] + p_bands_p[2])
    body_t = 0.5 * (p_bands_t[1] + p_bands_t[2])
    harsh_rel_p = p_bands_p[3] - body_p
    harsh_rel_t = p_bands_t[3] - body_t
    l_harsh_rel = ((harsh_rel_p - harsh_rel_t).abs() * (vw + pw)).sum() / (vn + pn)
    l_harsh_over = (F.relu(sh_p[..., 35:] - sh_ref[..., 35:] - 0.04).mean(dim=-1) * (vw + pw)).sum() / (vn + pn)

    w2 = fm[:, 1:].float() * fm[:, :-1].float()
    n2 = w2.sum().clamp_min(1.0)
    ref_jump = (sh_ref[:, 1:] - sh_ref[:, :-1]).abs().mean(dim=-1)
    atk_w = w2 * (ref_jump > 0.35).float()
    an = atk_w.sum().clamp_min(1.0)
    l_atk_h = (eh_mel[:, 1:] * atk_w).sum() / an
    dh_dt = (sh_p[:, 1:] - sh_p[:, :-1]) - (sh_ref[:, 1:] - sh_ref[:, :-1])
    dn_dt = (sn_p[:, 1:] - sn_p[:, :-1]) - (sn_ref[:, 1:] - sn_ref[:, :-1])
    l_flux = (dh_dt.pow(2).mean(dim=-1).add(1e-5).sqrt() * w2).sum() / n2
    l_n_flux = (dn_dt.pow(2).mean(dim=-1).add(1e-5).sqrt() * w2).sum() / n2

    en_mel = (sn_p - sn_ref).pow(2).mean(dim=-1).add(1e-5).sqrt()
    l_n_all = (en_mel * W).sum() / n
    l_n_breathy = (en_mel * bw).sum() / bn
    l_n_loud_v = (en_mel * vw).sum() / vn
    l_n_atk = (en_mel[:, 1:] * atk_w).sum() / an
    l_n_hi = ((sn_p[..., 18:] - sn_ref[..., 18:]).abs().mean(dim=-1) * (bw + vw)).sum() / (bn + vn)

    br_pwr_p = _band_log_rms(sn_p, 16, 32)
    br_pwr_t = _band_log_rms(sn_ref, 16, 32)
    l_br_pwr = ((br_pwr_p - br_pwr_t).abs() * (vw + bw)).sum() / (vn + bn)
    l_hnr_pwr = (((br_pwr_p - body_p) - (br_pwr_t - body_t)).abs() * (vw + pw)).sum() / (vn + pn)

    tilt_p = sn_p[..., 18:].mean(dim=-1) - sn_p[..., :18].mean(dim=-1)
    tilt_t = sn_ref[..., 18:].mean(dim=-1) - sn_ref[..., :18].mean(dim=-1)
    l_n_tilt = ((tilt_p - tilt_t).abs() * (bw + 0.6 * vw)).sum() / (bn + 0.6 * vn)
    lo_static = (F.relu(sn_p[..., :18] - sn_ref[..., :18] - 0.08).mean(dim=-1) * W).sum() / n

    df0 = f0_p - f0_t
    l_f0_loud = (df0.abs() * vw).sum() / vn
    l_f0_peak = (df0.abs() * pw).sum() / pn
    l_f0_l2 = (df0.pow(2) * vw).sum() / vn
    l_f0_d1 = ((df0[:, 1:] - df0[:, :-1]).abs() * vw[:, 1:] * vw[:, :-1]).sum() / vn
    l_f0_d4 = ((df0[:, 4:] - df0[:, :-4]).abs() * vw[:, 4:] * vw[:, :-4]).sum() / vn

    need = (mask & (d > 0)).float()
    M = mask.float()
    l_dur = ((dr[..., 0] - raw[..., 0]).abs() * need).sum() / need.sum().clamp_min(1.0)
    l_on = (
        F.binary_cross_entropy_with_logits(dr[..., 1], raw[..., 1].sigmoid(), reduction="none") * M
    ).sum() / M.sum().clamp_min(1.0)

    total = (
        1.5 * l_h_all + 2.2 * l_h_loud + 2.0 * l_h_peak + 1.0 * l_h_l1 + 1.4 * l_atk_h + 0.6 * l_flux
        + 3.0 * l_band_pwr + 2.5 * l_harsh_rel + 2.5 * l_harsh_over
        + 1.8 * l_n_all + 3.6 * l_n_breathy + 1.6 * l_n_loud_v + 1.2 * l_n_atk + 1.5 * l_n_hi + 0.5 * l_n_flux
        + 2.5 * l_br_pwr + 2.0 * l_hnr_pwr + 2.2 * l_n_tilt + 2.5 * lo_static
        + 14.0 * l_f0_loud + 9.0 * l_f0_peak + 20.0 * l_f0_l2 + 12.0 * (l_f0_d1 + l_f0_d4)
        + 3.5 * l_dur + 0.5 * l_on
    )

    if sh_t is not None:
        true_h_all = ((sh_p - sh_t).pow(2).mean(dim=-1).add(1e-5).sqrt() * W).sum().item() / n.item() * 8.686
        true_h_loud = ((sh_p - sh_t).pow(2).mean(dim=-1).add(1e-5).sqrt() * vw).sum().item() / vn.item() * 8.686
        true_h_peak = ((sh_p - sh_t).pow(2).mean(dim=-1).add(1e-5).sqrt() * pw).sum().item() / pn.item() * 8.686
        true_n = ((sn_p - sn_t).pow(2).mean(dim=-1).add(1e-5).sqrt() * W).sum().item() / n.item() * 8.686
        true_n_br = ((sn_p - sn_t).pow(2).mean(dim=-1).add(1e-5).sqrt() * bw).sum().item() / bn.item() * 8.686
        f0_bias_c = ((f0_p - f0_t) * vw).sum().item() / vn.item() * 1200 / math.log(2)
        harsh_db = ((harsh_rel_p - harsh_rel_t) * pw).sum().item() / pn.item() * 8.686
        return total, (
            true_h_all, true_h_loud, true_h_peak, true_n, true_n_br,
            l_f0_loud.item() * 1200 / math.log(2), f0_bias_c, l_dur.item(), harsh_db,
        )
    return total, None


def calibrate_f0_bias(model, cal_batches) -> None:
    with torch.no_grad():
        errs = []
        for batch in cal_batches:
            ids, pros, mask, raw, d, ix, x_pos, fm, f0_t, zh_t = batch[:10]
            f0_p, _, _, _, _, _ = model.forward_batch(ids, pros, mask.float(), ix, x_pos, fm)
            v_eng = zh_t[..., 0]
            vw = (v_eng > v_eng.masked_fill(~fm, -99.0).amax(1, keepdim=True) - 2.4) & fm
            if vw.any():
                errs.append((f0_t[vw] - f0_p[vw]).mean().item())
        if errs:
            model.f0_bias.data.add_(float(np.mean(errs)))


# ---------------------------------------------------------------------------
# A26 (252 B) Physics-First + 4 B VTLN + Markov 2-Context CABAC Helpers
# ---------------------------------------------------------------------------
def build_ortho_input_basis(in_dim: int, out_dim: int) -> np.ndarray:
    i = np.arange(in_dim, dtype=np.float64)[:, None]
    j = np.arange(out_dim, dtype=np.float64)[None, :]
    M = np.cos(math.pi * (i + 0.5) * (j + 0.5) / float(in_dim)) * math.sqrt(2.0 / float(in_dim))
    return M.astype(np.float32)


def build_fixed_bi_ema_dw(D: int) -> np.ndarray:
    templates = [
        [0.00, 0.00, 0.00, 0.55, 0.27, 0.12, 0.06],
        [0.06, 0.12, 0.27, 0.55, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.36, 0.28, 0.21, 0.15],
        [0.15, 0.21, 0.28, 0.36, 0.00, 0.00, 0.00],
        [0.05, 0.12, 0.21, 0.24, 0.21, 0.12, 0.05],
        [0.00, 0.00, -0.50, 0.00, 0.50, 0.00, 0.00],
        [0.00, 0.00, -0.35, 0.70, -0.35, 0.00, 0.00],
        [0.00, 0.00, 0.20, 0.60, 0.20, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.70, 0.30, 0.00, 0.00],
        [0.00, 0.00, 0.30, 0.70, 0.00, 0.00, 0.00],
        [-0.25, -0.25, 0.00, 0.00, 0.00, 0.25, 0.25],
        [0.02, 0.08, 0.20, 0.40, 0.20, 0.08, 0.02],
    ]
    dw = np.zeros((D, 1, 7), dtype=np.float32)
    for d in range(D):
        dw[d, 0, :] = templates[d % len(templates)]
    return dw


def build_dw_3basis() -> np.ndarray:
    return np.array([
        [0.00, 0.00, 0.00, 0.35, 0.30, 0.20, 0.15],
        [0.15, 0.20, 0.30, 0.35, 0.00, 0.00, 0.00],
        [0.00, -0.25, -0.25, 0.00, 0.25, 0.25, 0.00],
    ], dtype=np.float32)


def adaptive_spring_coart(x: "torch.Tensor", cls_w: "torch.Tensor") -> "torch.Tensor":
    xp = F.pad(x, (0, 0, 2, 2), mode="replicate")
    T = x.shape[1]
    x_m2, x_m1, x_0, x_p1, x_p2 = xp[:, 0:T], xp[:, 1:T + 1], xp[:, 2:T + 2], xp[:, 3:T + 3], xp[:, 4:T + 4]
    y_sm = 0.12 * (x_m2 + x_p2) + 0.23 * (x_m1 + x_p1) + 0.30 * x_0
    y_md = 0.06 * (x_m2 + x_p2) + 0.18 * (x_m1 + x_p1) + 0.52 * x_0
    y_sh = 0.02 * (x_m2 + x_p2) + 0.10 * (x_m1 + x_p1) + 0.76 * x_0
    return cls_w[..., 0:1] * y_sm + cls_w[..., 1:2] * y_md + cls_w[..., 2:3] * y_sh


def apply_vtln_4b(
    prior_VxF: "torch.Tensor", warp: "torch.Tensor", tilt: "torch.Tensor",
    curve: "torch.Tensor", fq: "torch.Tensor",
    u_grid: "torch.Tensor", sin_u: "torch.Tensor", tilt_grid: "torch.Tensor", curv_grid: "torch.Tensor",
) -> "torch.Tensor":
    F_bins = prior_VxF.shape[-1]
    u = (u_grid + float(F_bins - 1) * warp * sin_u).clamp(0.0, float(F_bins - 1) - 1e-4)
    i0 = u.long()
    i1 = (i0 + 1).clamp(max=F_bins - 1)
    fr = (u - i0.float()).unsqueeze(0)
    warped = prior_VxF[:, i0] * (1.0 - fr) + prior_VxF[:, i1] * fr
    mu_p = warped.mean(dim=-1, keepdim=True)
    shaped = mu_p + fq * (warped - mu_p)
    return shaped + tilt * tilt_grid.unsqueeze(0) + curve * curv_grid.unsqueeze(0)


def fit_2byte_glottal_phase_v2(phase12: np.ndarray) -> Tuple[int, int]:
    ks = np.arange(12, dtype=np.float64)
    decay = np.exp(-0.20 * ks)
    best = (1e18, 0, 0)
    for bi in range(16):
        b = (bi / 15.0) * (math.pi * 0.55)
        for pi in range(16):
            phi = -math.pi * 0.5 + (pi / 15.0) * math.pi
            basis = np.cos(b * ks + phi) * decay
            denom = float(np.dot(basis, basis))
            if denom < 1e-8:
                continue
            a_opt = float(np.dot(phase12, basis) / denom)
            ai = int(np.clip(round(a_opt / (8.0 / 127.0)), -127, 127))
            a = ai * (8.0 / 127.0)
            err = float(np.mean((phase12 - a * basis) ** 2))
            if err < best[0]:
                best = (err, ai, (bi & 0x0F) | ((pi & 0x0F) << 4))
    return best[1], best[2]


def unpack_2byte_glottal_phase_v2(ai: int, bp_byte: int) -> np.ndarray:
    ks = np.arange(12, dtype=np.float32)
    a = float(ai) * (8.0 / 127.0)
    b = (float(bp_byte & 0x0F) / 15.0) * (math.pi * 0.55)
    phi = -math.pi * 0.5 + (float((bp_byte >> 4) & 0x0F) / 15.0) * math.pi
    return (a * np.cos(b * ks + phi) * np.exp(-0.20 * ks)).astype(np.float32)


def pack_u8_range(val: float, lo: float, hi: float) -> int:
    return int(np.clip(round(((val - lo) / (hi - lo)) * 255.0), 0, 255))


def unpack_u8_range(b: int, lo: float, hi: float) -> float:
    return lo + (float(b) / 255.0) * (hi - lo)


def pack_u4_pair(v0: float, lo0: float, hi0: float, v1: float, lo1: float, hi1: float) -> int:
    q0 = int(np.clip(round(((v0 - lo0) / (hi0 - lo0)) * 15.0), 0, 15))
    q1 = int(np.clip(round(((v1 - lo1) / (hi1 - lo1)) * 15.0), 0, 15))
    return (q0 & 0x0F) | ((q1 & 0x0F) << 4)


def unpack_u4_pair(byte: int, lo0: float, hi0: float, lo1: float, hi1: float) -> Tuple[float, float]:
    return lo0 + (float(byte & 0x0F) / 15.0) * (hi0 - lo0), lo1 + (float((byte >> 4) & 0x0F) / 15.0) * (hi1 - lo1)


def q_ste_range(val: "torch.Tensor", lo: float, hi: float, levels: float = 255.0) -> "torch.Tensor":
    u = ((val.clamp(lo, hi) - lo) / (hi - lo)) * levels
    uq = u + (torch.round(u) - u).detach()
    return lo + (uq / levels) * (hi - lo)


def range_encode_cabac(syms: np.ndarray, cdf0: np.ndarray, cdf1: np.ndarray) -> bytes:
    TOP, HALF, QTR = 1 << 30, 1 << 29, 1 << 28
    low, high, pending = 0, TOP - 1, 0
    bits = []
    prev_nz = 0
    for s in syms.tolist():
        cdf = cdf1 if prev_nz else cdf0
        rng = high - low + 1
        high = low + (rng * int(cdf[s + 1])) // CDF_TOT - 1
        low = low + (rng * int(cdf[s])) // CDF_TOT
        while True:
            if high < HALF:
                bits.append(0)
                if pending:
                    bits.extend([1] * pending)
                    pending = 0
            elif low >= HALF:
                bits.append(1)
                if pending:
                    bits.extend([0] * pending)
                    pending = 0
                low -= HALF
                high -= HALF
            elif low >= QTR and high < 3 * QTR:
                pending += 1
                low -= QTR
                high -= QTR
            else:
                break
            low <<= 1
            high = (high << 1) | 1
        prev_nz = 1 if s != QMAX else 0
    pending += 1
    if low < QTR:
        bits.append(0)
        bits.extend([1] * pending)
    else:
        bits.append(1)
        bits.extend([0] * pending)
    pad = (-len(bits)) & 7
    if pad:
        bits.extend([0] * pad)
    arr = np.array(bits, dtype=np.uint8).reshape(-1, 8)
    return (arr @ (1 << np.arange(7, -1, -1, dtype=np.uint8))).astype(np.uint8).tobytes()


def range_decode_cabac(data: bytes, n_syms: int, cdf0: np.ndarray, cdf1: np.ndarray) -> np.ndarray:
    TOP, HALF, QTR = 1 << 30, 1 << 29, 1 << 28
    nbits = len(data) * 8
    bit_i = 0

    def next_bit():
        nonlocal bit_i
        if bit_i < nbits:
            b = (data[bit_i >> 3] >> (7 - (bit_i & 7))) & 1
            bit_i += 1
            return b
        return 0

    val = 0
    for _ in range(30):
        val = (val << 1) | next_bit()
    low, high = 0, TOP - 1
    out = np.empty(n_syms, dtype=np.int64)
    prev_nz = 0
    for i in range(n_syms):
        cdf = cdf1 if prev_nz else cdf0
        rng = high - low + 1
        scaled = ((val - low + 1) * CDF_TOT - 1) // rng
        lo_s, hi_s = 0, N_SYM
        while lo_s + 1 < hi_s:
            mid = (lo_s + hi_s) >> 1
            if int(cdf[mid]) <= scaled:
                lo_s = mid
            else:
                hi_s = mid
        s = lo_s
        out[i] = s
        high = low + (rng * int(cdf[s + 1])) // CDF_TOT - 1
        low = low + (rng * int(cdf[s])) // CDF_TOT
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                val -= HALF
                low -= HALF
                high -= HALF
            elif low >= QTR and high < 3 * QTR:
                val -= QTR
                low -= QTR
                high -= QTR
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            val = (val << 1) | next_bit()
        prev_nz = 1 if s != QMAX else 0
    return out


def fit_cabac_4byte_prior(syms: np.ndarray):
    prev_nz = np.zeros(len(syms), dtype=bool)
    if len(syms) > 1:
        prev_nz[1:] = syms[:-1] != QMAX
    s_c0 = syms[~prev_nz]
    s_c1 = syms[prev_nz]
    p0_0, b_0, bits0 = fit_best_2byte_prior(s_c0) if len(s_c0) > 0 else (200, 128, 0.0)
    p0_1, b_1, bits1 = fit_best_2byte_prior(s_c1) if len(s_c1) > 0 else (100, 128, 0.0)
    return (p0_0, b_0, p0_1, b_1), bits0 + bits1


def rd_quant_cabac(
    w: "torch.Tensor", s: "torch.Tensor", lp0_0, lb_0, lp0_1, lb_1, col_major: bool = False
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    u = w / s
    sat = F.relu(u.abs() - 13.8).pow(2).sum()
    u_c = torch.clamp(u, -float(QMAX), float(QMAX))
    q_int = u_c + (torch.round(u_c) - u_c).detach()
    w_q = q_int * s

    u_ord = (u_c.T if (col_major and u_c.ndim == 2) else u_c).abs().reshape(-1)
    q_nz = torch.sigmoid(6.0 * (u_ord - 0.5))
    q_prev = F.pad(q_nz[:-1], (1, 0), value=0.0)

    def ctx_bits(lp0, lb):
        p0 = 0.05 + 0.90 * torch.sigmoid(lp0)
        beta = 0.15 + 2.50 * torch.sigmoid(lb)
        norm_z = 2.0 * (torch.exp(-beta) - torch.exp(-beta * (QMAX + 1))) / (1.0 - torch.exp(-beta)).clamp_min(1e-5)
        b_zero = -torch.log2(p0.clamp_min(1e-5))
        b_nz = -torch.log2(((1.0 - p0) / norm_z.clamp_min(1e-5)).clamp_min(1e-6)) + (beta / math.log(2.0)) * u_ord.clamp_min(1.0)
        return (1.0 - q_nz) * b_zero + q_nz * b_nz

    bits = ((1.0 - q_prev) * ctx_bits(lp0_0, lb_0) + q_prev * ctx_bits(lp0_1, lb_1)).sum()
    return w_q, bits, sat
