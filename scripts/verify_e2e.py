#!/usr/bin/env python3
"""End-to-end verification across Python, Native ARM64 CLI, and Freestanding WASM (Node.js)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from train_voice import load_binary
from zh_phonemes import pinyin_text_to_ids_tones

TEST_TEXTS = [
    "早上好，今天天气真不错。",
    "银行行长说，这件事很重要，一定要做好。",
    "芝麻TTS是一个只有2KB的中文语音合成模型。",
    "2026年，我在浏览器里用252字节合成了中文语音！",
    "一二三四五，上山打老虎，你好吗？",
]

MODELS = [
    ("2kb", "models/zhima-voice-2kb.k2fn", "web/zhima_tts.wasm"),
    ("754b", "models/zhima-voice-754b.a5v2", "web/zhima_tts.wasm"),
    ("500b", "models/zhima-voice-500b.a5hf", "web/zhima_tts.wasm"),
    ("252b", "models/zhima-voice-252b.a26", "web/zhima_tts_252b.wasm"),
]

G2P_MODELS = [
    "models/zhima-g2p-6kb.zg2u",
    "models/zhima-g2p-10kb.zg2u",
]


def read_wav_f32(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767.0


def run_node_wasm_g2p(model_path: str, texts: list[str]) -> list[str]:
    js = r"""
const fs = require('fs');
const [, wasmPath, modelPath, textsJson] = process.argv;
(async () => {
  const wb = fs.readFileSync(wasmPath);
  const mb = fs.readFileSync(modelPath);
  const mod = new WebAssembly.Module(wb);
  if (WebAssembly.Module.imports(mod).length !== 0) throw new Error('Non-zero imports!');
  const inst = new WebAssembly.Instance(mod, {});
  const ex = inst.exports;
  ex.wasm_reset_all();
  const mp = ex.wasm_alloc(mb.length);
  new Uint8Array(ex.memory.buffer, mp, mb.length).set(mb);
  if (!ex.g2p_load(mp, mb.length)) throw new Error('g2p_load failed');
  const enc = new TextEncoder(), dec = new TextDecoder();
  const out = [];
  for (const t of JSON.parse(textsJson)) {
    ex.wasm_reset();
    const u8 = enc.encode(t);
    const tp = ex.wasm_alloc(u8.length + 1);
    const mem = new Uint8Array(ex.memory.buffer);
    mem.set(u8, tp); mem[tp + u8.length] = 0;
    const len = ex.g2p_convert(tp);
    out.push(len > 0 ? dec.decode(new Uint8Array(ex.memory.buffer, ex.g2p_out_ptr(), len)) : '');
  }
  console.log(JSON.stringify(out));
})();
"""
    res = subprocess.run(
        ["node", "-e", js, "web/zhima_g2p.wasm", model_path, json.dumps(texts, ensure_ascii=False)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


def run_node_wasm_tts(wasm_path: str, model_path: str, reading: str) -> tuple[np.ndarray, float]:
    js = r"""
const fs = require('fs');
const [, wasmPath, modelPath, reading] = process.argv;
(async () => {
  const wb = fs.readFileSync(wasmPath);
  const mb = fs.readFileSync(modelPath);
  const mod = new WebAssembly.Module(wb);
  if (WebAssembly.Module.imports(mod).length !== 0) throw new Error('Non-zero imports!');
  const inst = new WebAssembly.Instance(mod, {});
  const ex = inst.exports;
  ex.wasm_reset_all();
  const mp = ex.wasm_alloc(mb.length);
  new Uint8Array(ex.memory.buffer, mp, mb.length).set(mb);
  if (!ex.tts_load(mp, mb.length)) throw new Error('tts_load failed');
  ex.wasm_reset();
  const enc = new TextEncoder();
  const u8 = enc.encode(reading);
  const tp = ex.wasm_alloc(u8.length + 1);
  const mem = new Uint8Array(ex.memory.buffer);
  mem.set(u8, tp); mem[tp + u8.length] = 0;
  const t0 = performance.now();
  const n = ex.tts_synth(tp);
  const ms = performance.now() - t0;
  if (n <= 0) throw new Error('tts_synth returned 0');
  const pcm = new Float32Array(ex.memory.buffer, ex.tts_pcm_ptr(), n).slice();
  const outPath = process.env.OUT_F32;
  fs.writeFileSync(outPath, Buffer.from(pcm.buffer));
  console.log(JSON.stringify({n, ms}));
})();
"""
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as tf:
        out_f32 = tf.name
    try:
        env = os.environ.copy()
        env["OUT_F32"] = out_f32
        res = subprocess.run(
            ["node", "-e", js, wasm_path, model_path, reading],
            capture_output=True, text=True, check=True, env=env,
        )
        info = json.loads(res.stdout)
        pcm = np.fromfile(out_f32, dtype=np.float32)
        return pcm, info["ms"]
    finally:
        if os.path.exists(out_f32):
            os.remove(out_f32)


def main():
    print("=== 1. G2P Native vs WASM Parity ===")
    for gm in G2P_MODELS:
        wasm_outs = run_node_wasm_g2p(gm, TEST_TEXTS)
        for t, wo in zip(TEST_TEXTS, wasm_outs):
            no = subprocess.check_output(["./zhima-g2p", gm, t], text=True).strip()
            assert no == wo, f"G2P mismatch for {gm} / {t}: native={no!r} wasm={wo!r}"
        print(f"  OK {gm} ({os.path.getsize(gm):,} B): {len(TEST_TEXTS)}/{len(TEST_TEXTS)} exact match")

    reading = run_node_wasm_g2p("models/zhima-g2p-10kb.zg2u", [TEST_TEXTS[0]])[0]
    print(f"\n=== 2. TTS Python vs Native vs WASM Parity ({reading!r}) ===")
    for tag, mpath, wpath in MODELS:
        if not os.path.exists(mpath):
            print(f"  SKIP {tag} (missing {mpath})")
            continue
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_p = tf.name
        try:
            # Python round-trip check
            m = load_binary(mpath)
            assert m.export_bytes() == open(mpath, "rb").read(), f"{tag} round-trip mismatch"
            ids_l, tones_l = pinyin_text_to_ids_tones(reading)
            py_pcm = m.synthesize_wav(ids_l, tones_l, device="cpu", seed=0)

            # Native CLI
            bin_name = "./zhima-tts-252b" if tag == "252b" else "./zhima-tts"
            subprocess.run([bin_name, mpath, reading, wav_p], check=True)
            nat_pcm = read_wav_f32(wav_p)

            # WASM (general + dedicated 252b)
            wasm_pcm, wasm_ms = run_node_wasm_tts(wpath, mpath, reading)
            assert len(nat_pcm) == len(wasm_pcm), f"{tag} length mismatch: nat={len(nat_pcm)} wasm={len(wasm_pcm)}"
            assert len(py_pcm) == len(nat_pcm), f"{tag} py/nat length mismatch: py={len(py_pcm)} nat={len(nat_pcm)}"

            # Also check 252b inside general zhima_tts.wasm
            if tag == "252b":
                gen_pcm, gen_ms = run_node_wasm_tts("web/zhima_tts.wasm", mpath, reading)
                assert len(gen_pcm) == len(nat_pcm)
                print(f"  OK 252b in general wasm: len={len(gen_pcm)}, ms={gen_ms:.1f}")

            nat_rms = float(np.sqrt(np.mean(nat_pcm ** 2)))
            wasm_rms = float(np.sqrt(np.mean(wasm_pcm ** 2)))
            py_rms = float(np.sqrt(np.mean(py_pcm ** 2)))
            # Note: CLT-4 noise seed differs from numpy RNG, so compare envelopes/lengths/RMS & NaN safety
            assert not np.isnan(nat_pcm).any() and not np.isnan(wasm_pcm).any()
            assert nat_rms > 0.02 and wasm_rms > 0.02 and py_rms > 0.02
            dur = len(nat_pcm) / 24000.0
            rtf = (wasm_ms / 1000.0) / dur
            # Max diff between native & wasm (both use exact same CLT-4 noise generator!)
            max_nw = float(np.max(np.abs(nat_pcm - wasm_pcm)))
            print(
                f"  OK {tag:4s} ({os.path.getsize(mpath):,} B): dur={dur:.2f}s "
                f"rms(py/nat/wasm)=({py_rms:.3f}/{nat_rms:.3f}/{wasm_rms:.3f}) "
                f"max|nat-wasm|={max_nw:.4f} wasm={wasm_ms:.1f}ms (RTF {rtf:.4f}x, {1/rtf:.0f}x RT)"
            )
        finally:
            if os.path.exists(wav_p):
                os.remove(wav_p)


if __name__ == "__main__":
    main()
