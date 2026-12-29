CXX ?= clang++
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  COLD_FLAGS = -std=c++20 -Oz -fno-exceptions -fno-rtti
  HOT_FLAGS  = -std=c++20 -O2 -fno-unroll-loops -fno-vectorize -fno-slp-vectorize -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -ffp-contract=fast
  LINK_FLAGS = -nostdlib++ -Wl,-dead_strip -Wl,-S
  STRIP_CMD  = strip -x
  LDFLAGS_MATH =
else
  COLD_FLAGS = -std=c++20 -Oz -fno-exceptions -fno-rtti -ffunction-sections -fdata-sections
  HOT_FLAGS  = -std=c++20 -O2 -fno-unroll-loops -fno-vectorize -fno-slp-vectorize -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -ffp-contract=fast -ffunction-sections -fdata-sections
  LINK_FLAGS = -Wl,--gc-sections -s
  STRIP_CMD  = strip -s
  LDFLAGS_MATH = -lm
endif

ifeq ($(filter arm64 aarch64,$(UNAME_M)),$(UNAME_M))
  ASM_FLAGS = -DAWA_USE_ARM64_ASM
  ASM_SRC   = src/zhima_hot_arm64.S
else
  ASM_FLAGS =
  ASM_SRC   =
endif

WASM_CXX ?= /opt/homebrew/Cellar/emscripten/6.0.2/libexec/llvm/bin/clang++
VOCODER_TIER ?= 3
WASM_BASE = --target=wasm32-unknown-unknown -std=c++20 -fno-exceptions -fno-rtti -mbulk-memory -DAWA_WASM
WASM_COLD = $(WASM_BASE) -Oz
WASM_HOT  = $(WASM_BASE) -O2 -msimd128 -fno-unroll-loops -fno-vectorize -fno-slp-vectorize -fno-math-errno -fno-trapping-math -ffp-contract=fast
WASM_LINK = --target=wasm32-unknown-unknown -nostdlib -Wl,--no-entry -Wl,--gc-sections -Wl,--strip-all -fuse-ld=lld

.PHONY: all native wasm size clean

all: native wasm

native: zhima-tts zhima-tts-252b zhima-g2p

zhima-tts: src/zhima_tts.cpp src/zhima_hot.cpp src/zhima_hot.h $(ASM_SRC)
	$(CXX) $(COLD_FLAGS) -DAWA_VOCODER_TIER=3 -c src/zhima_tts.cpp -o /tmp/zhima_t3_cold.o
	$(CXX) $(HOT_FLAGS) $(ASM_FLAGS) -DAWA_VOCODER_TIER=3 -c src/zhima_hot.cpp -o /tmp/zhima_t3_hot.o
	$(CXX) /tmp/zhima_t3_cold.o /tmp/zhima_t3_hot.o $(ASM_SRC) $(LINK_FLAGS) $(LDFLAGS_MATH) -o zhima-tts && $(STRIP_CMD) zhima-tts

zhima-tts-252b: src/zhima_tts.cpp src/zhima_hot.cpp src/zhima_hot.h $(ASM_SRC)
	$(CXX) $(COLD_FLAGS) -DAWA_ONLY_A26 -DAWA_VOCODER_TIER=3 -c src/zhima_tts.cpp -o /tmp/zhima_252_cold.o
	$(CXX) $(HOT_FLAGS) $(ASM_FLAGS) -DAWA_ONLY_A26 -DAWA_VOCODER_TIER=3 -c src/zhima_hot.cpp -o /tmp/zhima_252_hot.o
	$(CXX) /tmp/zhima_252_cold.o /tmp/zhima_252_hot.o $(ASM_SRC) $(LINK_FLAGS) $(LDFLAGS_MATH) -o zhima-tts-252b && $(STRIP_CMD) zhima-tts-252b

zhima-g2p: src/zhima_g2p.cpp src/zhima_pinyin_table.h
	$(CXX) $(COLD_FLAGS) $(LINK_FLAGS) src/zhima_g2p.cpp -o zhima-g2p $(LDFLAGS_MATH) && $(STRIP_CMD) zhima-g2p

wasm: web/zhima_tts.wasm web/zhima_tts_252b.wasm web/zhima_g2p.wasm
	@wc -c web/zhima_tts.wasm web/zhima_tts_252b.wasm web/zhima_g2p.wasm web/models/* 2>/dev/null || wc -c web/zhima_tts.wasm web/zhima_tts_252b.wasm web/zhima_g2p.wasm

web/zhima_tts.wasm: src/zhima_tts.cpp src/zhima_hot.cpp src/zhima_hot.h src/zhima_wasm_shim.h
	$(WASM_CXX) $(WASM_COLD) -DAWA_VOCODER_TIER=$(VOCODER_TIER) -c src/zhima_tts.cpp -o /tmp/zhima_w_cold.o
	$(WASM_CXX) $(WASM_HOT)  -DAWA_VOCODER_TIER=$(VOCODER_TIER) -c src/zhima_hot.cpp -o /tmp/zhima_w_hot.o
	$(WASM_CXX) $(WASM_LINK) /tmp/zhima_w_cold.o /tmp/zhima_w_hot.o -o web/zhima_tts.wasm

web/zhima_tts_252b.wasm: src/zhima_tts.cpp src/zhima_hot.cpp src/zhima_hot.h src/zhima_wasm_shim.h
	$(WASM_CXX) $(WASM_COLD) -DAWA_ONLY_A26 -DAWA_VOCODER_TIER=$(VOCODER_TIER) -c src/zhima_tts.cpp -o /tmp/zhima_w252_cold.o
	$(WASM_CXX) $(WASM_HOT)  -DAWA_ONLY_A26 -DAWA_VOCODER_TIER=$(VOCODER_TIER) -c src/zhima_hot.cpp -o /tmp/zhima_w252_hot.o
	$(WASM_CXX) $(WASM_LINK) /tmp/zhima_w252_cold.o /tmp/zhima_w252_hot.o -o web/zhima_tts_252b.wasm

web/zhima_g2p.wasm: src/zhima_g2p.cpp src/zhima_pinyin_table.h src/zhima_wasm_shim.h
	$(WASM_CXX) $(WASM_COLD) $(WASM_LINK) src/zhima_g2p.cpp -o web/zhima_g2p.wasm

size: native wasm
	@wc -c zhima-tts zhima-tts-252b zhima-g2p web/*.wasm models/* 2>/dev/null || true

clean:
	rm -f zhima-tts zhima-tts-252b zhima-g2p web/*.wasm
