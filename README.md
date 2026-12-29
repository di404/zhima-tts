# 芝麻 TTS (`zhima-tts`)

在线体验：**[https://di404.github.io/zhima-tts/](https://di404.github.io/zhima-tts/)**（浏览器本地 WebAssembly 离线推理，无需后端）

对标 [awa-tts](https://github.com/sizumita/awa-tts) 的中文普通话超极小神经网络语音合成引擎，包含独立中文汉字 G2P、零依赖 C++20 Native 引擎、零 JS import WebAssembly 引擎以及 100% 浏览器端离线交互 Demo。

全部 4 档声学模型基于标贝 **BZNSYP** 10,000 句普通话女声数据集（实测提取 9,999 句、3,570,632 帧、332,027 音素）训练。

## 实测体积与性能

### 声学模型（24 kHz 单声道）

| 模型文件 | 格式 | 精确大小 | 5-bit 稀疏率 | `sat15` | 验证集声学指标 | WASM 推理耗时（2.8 秒音频） |
|---|---|---:|---:|---:|---|---|
| [models/zhima-voice-2kb.k2fn](models/zhima-voice-2kb.k2fn) | `K2FN` | **2,044 B** (2.00 KB) | 64.3% | 0 | `v=10.64 dB`, `n=10.13 dB`, `harsh=-0.14 dB`, `dur=0.180` | **16.6 ms**（RTF `0.0060x`，168 倍速） |
| [models/zhima-voice-754b.a5v2](models/zhima-voice-754b.a5v2) | `A5V2` | **765 B** (0.75 KB) | 64.8% | 0 | `v=11.14 dB`, `n=10.58 dB`, `harsh=+0.56 dB`, `dur=0.185` | **12.8 ms**（RTF `0.0045x`，224 倍速） |
| [models/zhima-voice-500b.a5hf](models/zhima-voice-500b.a5hf) | `A5HF` | **500 B** (0.49 KB) | 61.0% | 0 | `v=11.71 dB`, `n=11.14 dB`, `harsh=-0.74 dB`, `dur=0.211` | **9.8 ms**（RTF `0.0035x`，282 倍速） |
| [models/zhima-voice-252b.a26](models/zhima-voice-252b.a26) | `A26` | **248 B** (0.24 KB) | 67.2% | 0 | `v=13.41 dB`, `n=12.44 dB`, `harsh=-0.65 dB`, `dur=0.220` | **9.2 ms**（RTF `0.0033x`，300 倍速） |

> 说明：2 KB 模型在验证集 50 句高能量帧上与真实基频的 Pearson 相关系数为 `0.827`（中位数 `0.830`），四声起/中/终点轮廓与真值误差均在 `0.2–0.6` 半音内。标贝女声本身音域较宽（`gt_f0 std ≈ 418 cents`），绝对音分残差约 `194 cents`。

### 中文独立 G2P 模型（`ZG2U`）

| 模型文件 | 精确大小 | 汉字数 | 多音字上下文覆写 | 留出集覆盖率 | 留出集无调拼音准确率 |
|---|---:|---:|---:|---:|---:|
| [models/zhima-g2p-6kb.zg2u](models/zhima-g2p-6kb.zg2u) | **6,900 B** (6.74 KB) | 2,500 | 500 `ov2` + 120 `ov3` | 97.27% | 96.82% |
| [models/zhima-g2p-10kb.zg2u](models/zhima-g2p-10kb.zg2u) | **10,318 B** (10.08 KB) | 3,800 | 1,100 `ov2` + 300 `ov3` | 99.41% | 98.99% |

G2P 内置零字节规则：数字、小数、年份、百分号转汉字读法，“一/不”变调，连续三声变调，常见英文缩写（`TTS`、`KB`、`MB`、`GB`、`AI`、`WASM`、`Hz`）拼读。

### 推理引擎（Zero-STL C++20 / Freestanding WASM）

| 文件 | 大小 | 说明 |
|---|---:|---|
| [web/zhima_tts.wasm](web/zhima_tts.wasm) | **55,757 B** (54.5 KB) | 全模型版 SIMD128 WASM（0 JS import） |
| [web/zhima_tts_252b.wasm](web/zhima_tts_252b.wasm) | **39,678 B** (38.7 KB) | 252 B 专用 SIMD128 WASM（0 JS import） |
| [web/zhima_g2p.wasm](web/zhima_g2p.wasm) | **14,796 B** (14.4 KB) | 独立中文 G2P WASM（0 JS import） |
| `zhima-tts` / `zhima-tts-252b` | 68,952 B / 68,784 B | Native ARM64 + NEON 汇编 CLI |
| `zhima-g2p` | 34,184 B | Native ARM64 中文 G2P CLI |

最小离线组合（`248 B` 声学 + `6,900 B` G2P + 两个最小 WASM）总计约 **60.2 KB**（纯 AI 模型合计仅 **7,148 B / 6.98 KB**）。

## 核心改动（相对日语版 `awa-tts`）

1. **普通话音素体系（`zh-l1-1`，67 符号）**：直接对齐标贝声母（21）+ 韵母（38，含舌尖元音 `ix`/`iy` 和 `v`）+ 特殊停顿/标点（8），搭配 0 字节 24 维普通话调音素性矩阵（区分送气/不送气、平翘舌/舌面、介音/韵尾）与 32 类基础时长分解矩阵（[train/zh_phonemes.py](train/zh_phonemes.py)）。
2. **五度标调贝塞尔 F0 先验**：将日语 Fujisaki 先验替换为普通话 1–4 声及轻声二阶贝塞尔先验（含半三声与句末停顿上扬），并把 `A26` 的 `f0_bias` 打包区间改为 `[-0.8, 1.2]` 以覆盖男女声音域（`~90 Hz – 664 Hz`）。
3. **普通话物理共振峰先验**：按普通话单/复/鼻韵母与塞音/擦音/塞擦音部位重写 0 字节 64+32 维 Mel 物理频谱先验与 3 档协同发音弹簧分类（`zhima_hot.cpp`）。
4. **独立中文 `ZG2U` G2P**：内置 419 个无调拼音表（[src/zhima_pinyin_table.h](src/zhima_pinyin_table.h)），用 Golomb-Rice 编码排序汉字码点与 16-bit SplitMix 多音字覆写键（2 候选 0-bit Flip-Default），用 4-bit nibble 频率表算术编码拼音和声调（[train/build_g2p.py](train/build_g2p.py)、[src/zhima_g2p.cpp](src/zhima_g2p.cpp)）。

## 快速使用

### 1. 启动浏览器离线网页 Demo

```bash
python3 -m http.server 8080 -d web
# 浏览器打开 http://127.0.0.1:8080
```

网页支持切换 4 档声学模型（选 `252 B` 时自动切到专用 `zhima_tts_252b.wasm`）、输入汉字（使用 `10 KB` G2P）或直接输入带调拼音、实时显示拼音与变调结果、用与模型字节数相同数量的芝麻排成的实时波形（点击可从该处播放）、播放/停止/WAV 下载与 `Ctrl/⌘ + Enter` 快捷键。

### 2. Native CLI 推理

```bash
# 直接输入带调拼音
./zhima-tts models/zhima-voice-2kb.k2fn "zao3 shang4 hao3 _ jin1 tian1 tian1 qi4 zhen1 bu2 cuo4 _" out.wav

# 串联独立中文 G2P（输入汉字/数字/百分数/常见英文缩写）
./zhima-tts --g2p ./zhima-g2p models/zhima-g2p-10kb.zg2u models/zhima-voice-2kb.k2fn \
  "银行行长说，这件事很重要，一定要做好。" out.wav

# 使用 248 B 极小专用引擎
./zhima-tts-252b --g2p ./zhima-g2p models/zhima-g2p-6kb.zg2u models/zhima-voice-252b.a26 \
  "早上好，今天天气真不错。" out_248b.wav
```

### 3. 编译与三端一致性校验

```bash
make native && make wasm
.venv/bin/python scripts/verify_e2e.py
```

### 4. 重新提取数据与训练

```bash
.venv/bin/python train/extract_bznsyp.py --workers 12 --spec-offset 0.0
.venv/bin/python train/build_g2p.py --corpus data/bznsyp_corpus.jsonl --max-hanzi 2500 --max-ov2 500 --max-ov3 120 --out models/zhima-g2p-6kb.zg2u
.venv/bin/python train/build_g2p.py --corpus data/bznsyp_corpus.jsonl --max-hanzi 3800 --max-ov2 1100 --max-ov3 300 --min-alt-share 0.05 --out models/zhima-g2p-10kb.zg2u
.venv/bin/python train/train_voice.py --arch 2kb  --cache data/acoustic_cache.pt --steps 7000  --device mps --out-dir models --samples data/samples.json
.venv/bin/python train/train_voice.py --arch 754b --cache data/acoustic_cache.pt --steps 8000  --device mps --out-dir models --samples data/samples.json
.venv/bin/python train/train_voice.py --arch 500b --cache data/acoustic_cache.pt --steps 9000  --device mps --out-dir models --samples data/samples.json
.venv/bin/python train/train_voice.py --arch 252b --cache data/acoustic_cache.pt --steps 11000 --target-bytes 252 --device mps --out-dir models --samples data/samples.json
```

## 目录结构

- `train/`：`zh_phonemes.py`、`zh_pinyin_table.py`、`common.py`、`extract_bznsyp.py`、`build_g2p.py`、`train_voice.py`
- `src/`：`zhima_tts.cpp`、`zhima_g2p.cpp`、`zhima_hot.cpp`、`zhima_hot.h`、`zhima_hot_arm64.S`、`zhima_wasm_shim.h`、`zhima_pinyin_table.h`
- `models/`：4 档声学模型、2 档中文 G2P 模型及示例合成音频 `wav_*/`
- `web/`：离线网页 Demo（`index.html`、`*.wasm`、`models/*`）
- `scripts/`：`verify_e2e.py` 三端一致性验证脚本
