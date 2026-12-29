// Zhima-TTS Ultra-Tiny Cross-Platform Mandarin Chinese TTS Engine (Zero-STL C++20)
// Supports:
//   - Direct accented pinyin input (e.g. "ni2 hao3 _ jin1 tian1 tian1 qi4 zhen1 hao3 ?") -> 24 kHz WAV
//   - Automatic 2-engine chaining with zhima-g2p (--g2p <g2p_bin> <model.zg2u>)
//   - Supports K2FN (2 KB), A5V2 (754 B), A5HF (500 B), and A26 (252 B)!
#ifndef AWA_VOCODER_TIER
#define AWA_VOCODER_TIER 3
#endif
#ifdef AWA_WASM
#include "zhima_wasm_shim.h"
#elif defined(AWA_EMBEDDED)
#include "awa_embedded_shim.h"
#include "awa_embedded.h"
#else
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#define AWA_POPEN _popen
#define AWA_PCLOSE _pclose
#else
#define AWA_POPEN popen
#define AWA_PCLOSE pclose
#endif
#endif

#include "zhima_hot.h"

static constexpr int VOCAB = 67;
static constexpr int N_BASE = 32;
static constexpr int N_ART = 24;
static constexpr int N_PROS = 16;
static constexpr int QMAX = 15;
static constexpr int N_SYM = 31;
static constexpr int CDF_TOT = 16384;
static constexpr float LOG_STEP_B = 0.038f;
static constexpr float A26_F0_BIAS_LO = -0.8f;
static constexpr float A26_F0_BIAS_HI = 1.2f;
static constexpr int SR = 24000;
static constexpr int HOP = 256;
static constexpr int N_FFT_H = 512;
static constexpr int N_BINS_H = 257;
static constexpr int N_FFT_N = 256;
static constexpr int N_BINS_N = 129;
static constexpr double PI = 3.14159265358979323846;

static void* vec_grow(void* d, int& cap, int c, size_t esz) {
    if (c > cap) {
        int nc = cap ? cap * 2 : 64;
        while (nc < c) nc *= 2;
        d = std::realloc(d, (size_t)nc * esz);
        cap = nc;
    }
    return d;
}

template <typename T>
struct Vec {
    T* d = nullptr;
    int n = 0, cap = 0;
    ~Vec() { std::free(d); }
    void reserve(int c) { d = (T*)vec_grow(d, cap, c, sizeof(T)); }
    void resize(int m) { reserve(m); if (m > n) std::memset((void*)(d + n), 0, (size_t)(m - n) * sizeof(T)); n = m; }
    void push(T v) { if (n == cap) reserve(n + 1); d[n++] = v; }
    T& operator[](int i) { return d[i]; }
    const T& operator[](int i) const { return d[i]; }
};

#ifndef AWA_ONLY_A26
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else { e = 1; while ((m & 1024) == 0) { m <<= 1; e--; } m &= 1023; out = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) out = s | 0x7f800000u | (m << 13);
    else out = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &out, 4); return f;
}

static uint16_t rd_u16(const uint8_t* b, int& at) {
    uint16_t v = (uint16_t)b[at] | ((uint16_t)b[at + 1] << 8); at += 2; return v;
}

static void unpack_i8(const uint8_t* b, int& at, float* out, int cnt) {
    float sc = f16_to_f32(rd_u16(b, at));
    for (int i = 0; i < cnt; i++) out[i] = (float)(int8_t)b[at + i] * sc;
    at += cnt;
}
#endif

static void build_cdf(uint8_t p0_b, uint8_t beta_b, int64_t cdf[N_SYM + 1]) {
    double p0 = 0.05 + (p0_b / 255.0) * 0.90;
    double beta = 0.15 + (beta_b / 255.0) * 2.50;
    double w[N_SYM], wsum = 0.0;
    for (int i = 0; i < N_SYM; i++) {
        int k = i - QMAX;
        w[i] = (k == 0) ? 0.0 : std::exp(-beta * std::abs(k));
        wsum += w[i];
    }
    int64_t counts[N_SYM], csum = 0;
    for (int i = 0; i < N_SYM; i++) {
        double p = (i == QMAX) ? p0 : (1.0 - p0) * (w[i] / wsum);
        int64_t c = (int64_t)std::llround(p * (CDF_TOT - N_SYM));
        if (c < 1) c = 1;
        counts[i] = c; csum += c;
    }
    counts[QMAX] += CDF_TOT - csum;
    if (counts[QMAX] < 1) {
        int best = 0; csum = 0;
        for (int i = 0; i < N_SYM; i++) {
            if (counts[i] < 1) counts[i] = 1;
            csum += counts[i];
            if (counts[i] > counts[best]) best = i;
        }
        counts[best] += CDF_TOT - csum;
    }
    cdf[0] = 0;
    for (int i = 0; i < N_SYM; i++) cdf[i + 1] = cdf[i] + counts[i];
}

static void range_decode_cabac(const uint8_t* buf, int blen, int n_syms,
                               const int64_t cdf0[N_SYM + 1], const int64_t cdf1[N_SYM + 1], int16_t* out) {
    constexpr int64_t TOP = 1LL << 30, HALF = 1LL << 29, QTR = 1LL << 28;
    int bi = 0, nb = blen * 8;
    auto next_bit = [&]() -> int64_t {
        if (bi < nb) { int bit = (buf[bi >> 3] >> (7 - (bi & 7))) & 1; bi++; return bit; }
        return 0;
    };
    int64_t val = 0;
    for (int i = 0; i < 30; i++) val = (val << 1) | next_bit();
    int64_t lo = 0, hi = TOP - 1;
    int prev_nz = 0;
    for (int i = 0; i < n_syms; i++) {
        const int64_t* cdf = prev_nz ? cdf1 : cdf0;
        int64_t rng = hi - lo + 1;
        int64_t scaled = ((val - lo + 1) * CDF_TOT - 1) / rng;
        int l = 0, r = N_SYM - 1;
        while (l < r) { int mid = (l + r + 1) >> 1; if (cdf[mid] <= scaled) l = mid; else r = mid - 1; }
        out[i] = (int16_t)(l - QMAX);
        hi = lo + (rng * cdf[l + 1]) / CDF_TOT - 1;
        lo = lo + (rng * cdf[l]) / CDF_TOT;
        for (;;) {
            if (hi < HALF) {
            } else if (lo >= HALF) { val -= HALF; lo -= HALF; hi -= HALF;
            } else if (lo >= QTR && hi < 3 * QTR) { val -= QTR; lo -= QTR; hi -= QTR;
            } else break;
            lo <<= 1; hi = (hi << 1) | 1; val = (val << 1) | next_bit();
        }
        prev_nz = (l != QMAX) ? 1 : 0;
    }
}

#ifndef AWA_ONLY_A26
static inline void range_decode(const uint8_t* buf, int blen, int n_syms, const int64_t cdf[N_SYM + 1], int16_t* out) {
    range_decode_cabac(buf, blen, n_syms, cdf, cdf, out);
}
#endif

// ---------------- Layout zh-l1-1 Phoneme Tables (67 symbols, matches train/zh_phonemes.py) ----------------
static const char* const SYMS[VOCAB] = {
    "<pad>","<bos>","<eos>","<sp>","<unk>","_","?","!",
    "b","p","m","f","d","t","n","l","g","k","h","j","q","x","zh","ch","sh","r","z","c","s",
    "a","o","e","i","u","v","er","ix","iy",
    "ai","ei","ao","ou","ia","ie","ua","uo","ve","iao","iou","uai","uei",
    "an","en","in","vn","ian","uan","van","uen","ang","eng","ing","ong","iang","uang","iong","ueng"
};
enum {
    ID_PAD=0, ID_BOS=1, ID_EOS=2, ID_SP=3, ID_UNK=4, ID_PAU=5, ID_Q=6, ID_EX=7,
    ID_B=8, ID_P=9, ID_M=10, ID_F=11, ID_D=12, ID_T=13, ID_N=14, ID_L=15,
    ID_G=16, ID_K=17, ID_H=18, ID_J=19, ID_Q_I=20, ID_X=21,
    ID_ZH=22, ID_CH=23, ID_SH=24, ID_R=25, ID_Z=26, ID_C=27, ID_S=28,
    ID_A=29, ID_O=30, ID_E=31, ID_I=32, ID_U=33, ID_V=34, ID_ER=35, ID_IX=36, ID_IY=37
};

static bool is_initial_id(int id) { return id >= 8 && id <= 28; }
static bool is_final_id(int id) { return id >= 29 && id < VOCAB; }
static bool is_break_id(int id) { return id == ID_BOS || id == ID_EOS || id == ID_SP || id == ID_PAU || id == ID_Q || id == ID_EX; }
static bool is_major_break(int id) { return id == ID_PAU || id == ID_EOS || id == ID_Q || id == ID_EX; }
static bool is_voiced_init(int id) { return id == ID_M || id == ID_N || id == ID_L || id == ID_R; }
static bool is_asp_fric(int id) {
    return id==ID_P||id==ID_T||id==ID_K||id==ID_Q_I||id==ID_CH||id==ID_C||
           id==ID_F||id==ID_H||id==ID_X||id==ID_SH||id==ID_S;
}

static int find_sym(const char* s) {
    for (int i = 8; i < VOCAB; i++) if (std::strcmp(SYMS[i], s) == 0) return i;
    return -1;
}

static bool str_eq(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

// ---------------- Mandarin Pinyin Frontend (matches train/zh_phonemes.py bit-for-bit) ----------------
static bool split_pinyin_syl(const char* raw, int& init_id, int& fin_id) {
    init_id = -1; fin_id = -1;
    char s[32]; int n = 0;
    for (const char* p = raw; *p && n < 30; p++) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c += 32;
        if (c == ':' && n > 0 && s[n - 1] == 'u') { s[n - 1] = 'v'; continue; }
        s[n++] = c;
    }
    s[n] = '\0';
    if (n == 0) return false;

    // Zero-initial map
    struct ZMap { const char* k; const char* v; };
    static const ZMap ZMAPS[] = {
        {"yi","i"},{"yin","in"},{"ying","ing"},
        {"ya","ia"},{"yo","uo"},{"ye","ie"},{"yai","ai"},
        {"yao","iao"},{"you","iou"},{"yan","ian"},{"yang","iang"},{"yong","iong"},
        {"wu","u"},{"wa","ua"},{"wo","uo"},{"wai","uai"},{"wei","uei"},
        {"wan","uan"},{"wen","uen"},{"wang","uang"},{"weng","ueng"},
        {"yu","v"},{"yue","ve"},{"yuan","van"},{"yun","vn"},
        {"ng","eng"},{"hng","eng"},{"m","en"},{"n","en"},{"hm","en"},
    };
    for (const auto& z : ZMAPS) if (str_eq(s, z.k)) { fin_id = find_sym(z.v); return fin_id >= 0; }

    // Initial matching (2-char first)
    const char* fin = s;
    if (n > 2 && s[1] == 'h' && (s[0]=='z' || s[0]=='c' || s[0]=='s')) {
        init_id = (s[0]=='z') ? ID_ZH : (s[0]=='c' ? ID_CH : ID_SH);
        fin = s + 2;
    } else if (n > 1) {
        char c0 = s[0];
        static const char I1[] = "bpmfdtnlgkhjqxrzcs";
        for (int k = 0; I1[k]; k++) {
            if (c0 == I1[k]) {
                char tmp[2] = {c0, 0};
                init_id = find_sym(tmp);
                fin = s + 1;
                break;
            }
        }
    }

    char fb[32]; std::memcpy(fb, fin, (size_t)(std::strlen(fin) + 1));
    if (init_id == ID_J || init_id == ID_Q_I || init_id == ID_X) {
        if (str_eq(fb, "u")) std::memcpy(fb, "v", 2);
        else if (str_eq(fb, "ue")) std::memcpy(fb, "ve", 3);
        else if (str_eq(fb, "uan")) std::memcpy(fb, "van", 4);
        else if (str_eq(fb, "un")) std::memcpy(fb, "vn", 3);
    }
    if ((init_id == ID_Z || init_id == ID_C || init_id == ID_S) && str_eq(fb, "i")) std::memcpy(fb, "ix", 3);
    else if ((init_id == ID_ZH || init_id == ID_CH || init_id == ID_SH || init_id == ID_R) && str_eq(fb, "i")) std::memcpy(fb, "iy", 3);
    else if (str_eq(fb, "iu")) std::memcpy(fb, "iou", 4);
    else if (str_eq(fb, "ui")) std::memcpy(fb, "uei", 4);
    else if (str_eq(fb, "un")) std::memcpy(fb, "uen", 4);
    else if (str_eq(fb, "ue")) std::memcpy(fb, "ve", 3);
    else if (str_eq(fb, "io")) std::memcpy(fb, "uo", 3);
    else if (str_eq(fb, "ng")) std::memcpy(fb, "eng", 4);

    fin_id = find_sym(fb);
    if (fin_id >= 0 && is_final_id(fin_id)) return true;

    // Fallback: erhua suffix stripped
    int fl = (int)std::strlen(fb);
    if (fl >= 2 && fb[fl - 1] == 'r') {
        fb[fl - 1] = '\0';
        if ((init_id == ID_Z || init_id == ID_C || init_id == ID_S) && str_eq(fb, "i")) std::memcpy(fb, "ix", 3);
        else if ((init_id == ID_ZH || init_id == ID_CH || init_id == ID_SH || init_id == ID_R) && str_eq(fb, "i")) std::memcpy(fb, "iy", 3);
        else if ((init_id == ID_J || init_id == ID_Q_I || init_id == ID_X) && str_eq(fb, "u")) std::memcpy(fb, "v", 2);
        else if (str_eq(fb, "iu")) std::memcpy(fb, "iou", 4);
        else if (str_eq(fb, "ui")) std::memcpy(fb, "uei", 4);
        else if (str_eq(fb, "un")) std::memcpy(fb, "uen", 4);
        fin_id = find_sym(fb);
        return fin_id >= 0 && is_final_id(fin_id);
    }
    return false;
}

static bool has_hanzi_or_non_pinyin(const char* s) {
    const uint8_t* p = (const uint8_t*)s;
    while (*p) {
        uint32_t c = *p;
        if (c < 0x80) {
            if (c == '%' || (c >= 'A' && c <= 'Z')) return true;
            p++;
        } else if ((c & 0xE0) == 0xC0 && p[1]) { p += 2;
        } else if ((c & 0xF0) == 0xE0 && p[1] && p[2]) {
            uint32_t cp = ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
            if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
            p += 3;
        } else if ((c & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) { p += 4;
        } else p++;
    }
    return false;
}

static bool pinyin_to_ids_tones(const char* input, Vec<int>& ids, Vec<int>& tones) {
    ids.push(ID_BOS); tones.push(0);
    // Check trailing punctuation
    int fin_punct = 0;
    int len = (int)std::strlen(input);
    for (int i = len - 1; i >= 0; i--) {
        unsigned char c = (unsigned char)input[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
        if (c == '?') { fin_punct = ID_Q; break; }
        if (c == '!') { fin_punct = ID_EX; break; }
        // UTF-8 ？(EF BC 9F) or ！(EF BC 81)
        if (i >= 2 && (unsigned char)input[i - 2] == 0xEF && (unsigned char)input[i - 1] == 0xBC) {
            if (c == 0x9F) { fin_punct = ID_Q; break; }
            if (c == 0x81) { fin_punct = ID_EX; break; }
        }
        break;
    }

    const uint8_t* p = (const uint8_t*)input;
    char tok[32]; int tn = 0;
    auto flush_tok = [&]() {
        if (tn == 0) return;
        tok[tn] = '\0'; tn = 0;
        if (str_eq(tok, "/")) {
            int last = ids[ids.n - 1];
            if (last != ID_SP && last != ID_PAU && last != ID_BOS) { ids.push(ID_SP); tones.push(0); }
            return;
        }
        if (str_eq(tok, "_")) {
            int last = ids[ids.n - 1];
            if (last == ID_SP) ids[ids.n - 1] = ID_PAU;
            else if (last != ID_PAU && last != ID_BOS) { ids.push(ID_PAU); tones.push(0); }
            return;
        }
        int tl = (int)std::strlen(tok);
        int tone = 5;
        if (tl > 0 && tok[tl - 1] >= '1' && tok[tl - 1] <= '5') {
            tone = tok[tl - 1] - '0';
            tok[tl - 1] = '\0';
            tl--;
        }
        bool has_erhua = false;
        int iid = -1, fid = -1;
        if (!split_pinyin_syl(tok, iid, fid)) return;
        if (tl >= 3 && !str_eq(tok, "er") && tok[tl - 1] == 'r') {
            // Check if whole string without 'r' is needed
            int f_full = find_sym(tok);
            if (f_full < 0) has_erhua = true;
        }
        if (iid >= 0) { ids.push(iid); tones.push(tone); }
        ids.push(fid); tones.push(tone);
        if (has_erhua) { ids.push(ID_ER); tones.push(5); }
    };

    while (*p) {
        uint32_t c = *p;
        if (c < 0x80) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '?' || c == '!') {
                flush_tok();
            } else if (c == ',' || c == '.' || c == ';' || c == ':' || c == '_') {
                flush_tok();
                int last = ids[ids.n - 1];
                if (last == ID_SP) ids[ids.n - 1] = ID_PAU;
                else if (last != ID_PAU && last != ID_BOS) { ids.push(ID_PAU); tones.push(0); }
            } else if (c == '/') {
                flush_tok();
                int last = ids[ids.n - 1];
                if (last != ID_SP && last != ID_PAU && last != ID_BOS) { ids.push(ID_SP); tones.push(0); }
            } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '1' && c <= '5') || c == ':') {
                if (tn < 30) tok[tn++] = (char)c;
            }
            p++;
        } else if ((c & 0xE0) == 0xC0 && p[1]) {
            uint32_t cp = ((c & 0x1F) << 6) | (p[1] & 0x3F);
            if (cp == 0x00FC || cp == 0x00DC) { if (tn < 30) tok[tn++] = 'v'; } // ü/Ü
            p += 2;
        } else if ((c & 0xF0) == 0xE0 && p[1] && p[2]) {
            uint32_t cp = ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
            flush_tok();
            if (cp==0x3001||cp==0xFF0C||cp==0x3002||cp==0xFF1B||cp==0xFF1A) {
                int last = ids[ids.n - 1];
                if (last == ID_SP) ids[ids.n - 1] = ID_PAU;
                else if (last != ID_PAU && last != ID_BOS) { ids.push(ID_PAU); tones.push(0); }
            }
            p += 3;
        } else if ((c & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) { p += 4;
        } else p++;
    }
    flush_tok();

    while (ids.n > 1 && (ids[ids.n - 1] == ID_SP || ids[ids.n - 1] == ID_PAU)) { ids.n--; tones.n--; }
    if (ids.n <= 1) return false;
    if (fin_punct) { ids.push(fin_punct); tones.push(0); }
    ids.push(ID_EOS); tones.push(0);
    return true;
}

// ---------------- Zero-Byte Mandarin Articulatory (67x24), Base-Dur (32->67) & Prosody_v2 (Lx16) ----------------
static void build_articulatory(float art[VOCAB][N_ART]) {
    std::memset(art, 0, sizeof(float) * VOCAB * N_ART);
    for (int i = 0; i <= 4; i++) art[i][0] = 1.0f;
    art[ID_BOS][1] = 1.0f; art[ID_EOS][2] = 1.0f; art[ID_SP][3] = 1.0f;
    art[ID_PAU][3] = 1.0f; art[ID_Q][3] = 1.0f; art[ID_Q][4] = 1.0f; art[ID_EX][3] = 1.0f; art[ID_EX][5] = 1.0f;

    struct IP { int8_t id, v, man, pl; float asp; };
    static const IP IPS[21] = {
        {8,0,10,14,0.0f},{9,0,10,14,1.0f},{10,1,13,14,0.0f},{11,0,12,14,0.5f},
        {12,0,10,15,0.0f},{13,0,10,15,1.0f},{14,1,13,15,0.0f},{15,1,13,15,0.0f},
        {16,0,10,18,0.0f},{17,0,10,18,1.0f},{18,0,12,18,0.5f},
        {19,0,11,17,0.0f},{20,0,11,17,1.0f},{21,0,12,17,0.5f},
        {22,0,11,16,0.0f},{23,0,11,16,1.0f},{24,0,12,16,0.5f},{25,1,13,16,0.0f},
        {26,0,11,15,0.0f},{27,0,11,15,1.0f},{28,0,12,15,0.5f},
    };
    for (const auto& ip : IPS) {
        art[ip.id][7] = 1.0f; art[ip.id][8] = (float)ip.v; art[ip.id][9] = ip.asp;
        art[ip.id][ip.man] = 1.0f; art[ip.id][ip.pl] = 1.0f;
    }

    static const float FP[38][5] = {
        // 29..37: a o e i u v er ix iy
        {0.0f,0.5f,0.0f,0.0f,0.0f}, {0.4f,0.9f,1.0f,0.0f,0.0f}, {0.5f,0.8f,0.0f,0.0f,0.0f},
        {1.0f,0.0f,0.0f,0.0f,0.0f}, {1.0f,1.0f,1.0f,0.0f,0.0f}, {1.0f,0.0f,1.0f,0.0f,0.0f},
        {0.5f,0.5f,0.2f,0.0f,0.25f},{0.9f,0.2f,0.0f,0.0f,0.0f}, {0.85f,0.4f,0.0f,0.0f,0.0f},
        // 38..50: ai ei ao ou ia ie ua uo ve iao iou uai uei
        {0.1f,0.3f,0.0f,0.0f,1.0f}, {0.5f,0.2f,0.0f,0.0f,1.0f}, {0.1f,0.7f,0.4f,0.0f,-1.0f},{0.5f,0.9f,0.8f,0.0f,-1.0f},
        {0.1f,0.4f,0.0f,1.0f,0.0f}, {0.5f,0.1f,0.0f,1.0f,0.0f}, {0.1f,0.6f,0.3f,-1.0f,0.0f},{0.45f,0.9f,1.0f,-1.0f,0.0f},
        {0.5f,0.1f,0.8f,0.5f,0.0f}, {0.15f,0.6f,0.4f,1.0f,-1.0f},{0.55f,0.8f,0.7f,1.0f,-1.0f},
        {0.15f,0.4f,0.3f,-1.0f,1.0f},{0.55f,0.3f,0.3f,-1.0f,1.0f},
        // 51..66: an en in vn ian uan van uen ang eng ing ong iang uang iong ueng
        {0.1f,0.4f,0.0f,0.0f,0.5f}, {0.5f,0.5f,0.0f,0.0f,0.5f}, {0.95f,0.1f,0.0f,0.0f,0.5f},{0.95f,0.1f,1.0f,0.0f,0.5f},
        {0.25f,0.2f,0.0f,1.0f,0.5f},{0.15f,0.5f,0.3f,-1.0f,0.5f},{0.25f,0.2f,0.7f,0.5f,0.5f},{0.55f,0.5f,0.4f,-1.0f,0.5f},
        {0.05f,0.7f,0.0f,0.0f,-0.5f},{0.45f,0.7f,0.0f,0.0f,-0.5f},{0.95f,0.1f,0.0f,0.0f,-0.5f},{0.65f,1.0f,1.0f,0.0f,-0.5f},
        {0.15f,0.6f,0.0f,1.0f,-0.5f},{0.15f,0.7f,0.3f,-1.0f,-0.5f},{0.65f,0.8f,1.0f,1.0f,-0.5f},{0.45f,0.7f,0.4f,-1.0f,-0.5f},
    };
    for (int f = 0; f < 38; f++) {
        int id = 29 + f;
        art[id][6] = 1.0f; art[id][8] = 1.0f;
        for (int k = 0; k < 5; k++) art[id][19 + k] = FP[f][k];
    }
    for (int i = 0; i < VOCAB; i++) {
        float s = 0; for (int j = 0; j < N_ART; j++) s += art[i][j] * art[i][j];
        float nm = std::sqrt(s);
        if (nm > 1e-6f) for (int j = 0; j < N_ART; j++) art[i][j] /= nm;
    }
}

static void expand_base_dur(const float base[N_BASE], float out[VOCAB]) {
    // Matches BASE_GROUPS in train/zh_phonemes.py
    static const uint8_t MAP[VOCAB] = {
        2, 0, 1, 2, 2, 3, 4, 5,
        6, 7, 17, 12, 6, 7, 18, 19, 6, 7, 13, 10, 11, 14, 8, 9, 15, 20, 8, 9, 16,
        21, 21, 21, 22, 22, 22, 23, 24, 24,
        25, 25, 25, 25, 26, 26, 26, 26, 26, 27, 27, 27, 27,
        28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 31, 31, 31, 31
    };
    for (int i = 0; i < VOCAB; i++) out[i] = base[MAP[i]];
}

static void compute_prosody_v2(const int* ids, const int* tones, int L, float* feat) {
    std::memset(feat, 0, (size_t)L * N_PROS * sizeof(float));
    float is_q = 0.0f;
    for (int i = 0; i < L; i++) if (ids[i] == ID_Q) is_q = 1.0f;

    Vec<int> syl_of; syl_of.resize(L);
    Vec<int> syl_tone;
    for (int i = 0; i < L; i++) syl_of[i] = -1;
    for (int i = 0; i < L; ) {
        int tok = ids[i];
        if (is_break_id(tok)) { i++; continue; }
        if (is_initial_id(tok) && i + 1 < L && is_final_id(ids[i + 1])) {
            int sid = syl_tone.n;
            syl_of[i] = sid; syl_of[i + 1] = sid;
            syl_tone.push(tones[i + 1]);
            i += 2;
        } else {
            int sid = syl_tone.n;
            syl_of[i] = sid;
            syl_tone.push(tones[i]);
            i++;
        }
    }

    for (int i = 0; i < L; ) {
        if (is_break_id(ids[i])) { i++; continue; }
        int ps = i;
        while (i < L && !is_break_id(ids[i])) i++;
        int pe = i, plen = pe - ps;
        for (int idx = 0; idx < plen; idx++) {
            int k = ps + idx;
            feat[k * N_PROS + 8] = (plen > 1) ? (float)idx / (float)(plen - 1) : 0.0f;
            feat[k * N_PROS + 9] = std::exp(-(float)(pe - 1 - k) / 2.0f);
        }
    }

    float denom = (L > 1) ? (float)(L - 1) : 1.0f;
    for (int k = 0; k < L; k++) {
        float* f = feat + k * N_PROS;
        int t = tones[k];
        if (t >= 0 && t <= 5) f[t] = 1.0f;
        f[6] = (float)k / denom;
        f[7] = std::exp(-(float)(L - 1 - k) / 4.0f);
        f[10] = is_q * (0.2f + 0.8f * std::exp(-(float)(L - 1 - k) / 5.0f));
        int tok = ids[k], nxt = (k + 1 < L) ? ids[k + 1] : ID_EOS;
        if (is_final_id(tok)) f[11] = 1.0f;
        else if (is_voiced_init(tok)) f[11] = 0.4f;
        else if (is_break_id(tok)) f[11] = -1.0f;
        else f[11] = 0.0f;
        if (is_final_id(tok) && is_major_break(nxt)) f[12] = 1.0f;
        int sid = syl_of[k];
        if (sid >= 0) {
            if (sid > 0) {
                int pt = syl_tone[sid - 1];
                if (pt == 1 || pt == 2) f[13] = 1.0f;
                else if (pt == 3 || pt == 4) f[13] = -1.0f;
            }
            if (sid + 1 < syl_tone.n) {
                int nt = syl_tone[sid + 1];
                if (nt == 1 || nt == 4) f[14] = 1.0f;
                else if (nt == 2 || nt == 3) f[14] = -1.0f;
            }
        }
        if (is_asp_fric(tok)) f[15] = 1.0f;
        else if (tok == ID_R) f[15] = 0.5f;
    }
}

// ---------------- 0-Byte Analytic Mandarin Physical Spectral Prior (67x64, 67x32) ----------------
static void build_analytic_spectral_prior_raw(double (*sh)[64], double (*sn)[32]) {
    double mel_max = std::log1p(12000.0 / 700.0);
    auto hz_to_mn = [&](double hz) { return std::log1p(hz / 700.0) / mel_max; };
    auto bump = [&](double hz, double c_hz, double bw, double amp) {
        double d = (hz_to_mn(hz) - hz_to_mn(c_hz)) / bw;
        return amp * std::exp(-0.5 * d * d);
    };
    double hz_h[64], mh_n[64], hz_n[32], mn_n[32];
    for (int m = 0; m < 64; m++) { hz_h[m] = 700.0 * std::expm1(mel_max * m / 63.0); mh_n[m] = (double)m / 63.0; }
    for (int m = 0; m < 32; m++) { hz_n[m] = 700.0 * std::expm1(mel_max * m / 31.0); mn_n[m] = (double)m / 31.0; }
    std::memset(sh, 0, sizeof(double) * VOCAB * 64);
    std::memset(sn, 0, sizeof(double) * VOCAB * 32);

    for (int id = 0; id < 8; id++) {
        for (int m = 0; m < 64; m++) sh[id][m] = -5.5;
        for (int m = 0; m < 32; m++) sn[id][m] = -4.5;
    }
    static const double FF[38][3] = {
        {880,1380,2750},{520,920,2650},{560,1280,2650},{320,2600,3300},{350,860,2550},
        {330,2050,2500},{540,1420,1950},{380,1850,2900},{400,1650,2400},
        {760,1750,2750},{460,2250,2900},{740,1120,2650},{470,940,2600},
        {680,1800,2850},{470,2200,2900},{680,1140,2650},{470,910,2600},{450,1920,2550},
        {620,1520,2750},{440,1400,2650},{640,1480,2700},{450,1750,2750},
        {760,1480,2700},{520,1420,2650},{330,2450,3150},{340,1950,2500},
        {540,1950,2800},{660,1240,2650},{500,1850,2550},{460,1280,2600},
        {780,1260,2650},{530,1250,2600},{340,2400,3100},{440,860,2550},
        {640,1650,2750},{650,1080,2650},{410,1450,2550},{490,1150,2600},
    };
    for (int f = 0; f < 38; f++) {
        int id = 29 + f;
        bool is_nas = (id >= 51);
        double tilt_s = is_nas ? 4.0 : 3.6;
        for (int m = 0; m < 64; m++) {
            double nb = is_nas ? bump(hz_h[m], 290.0, 0.08, 0.9) : 0.0;
            sh[id][m] = 1.6 - tilt_s * mh_n[m] + nb + bump(hz_h[m], FF[f][0], 0.070, 2.0) + bump(hz_h[m], FF[f][1], 0.080, 1.6) + bump(hz_h[m], FF[f][2], 0.085, 0.85);
        }
        for (int m = 0; m < 32; m++) sn[id][m] = -1.9 + 0.7 * mn_n[m] + bump(hz_n[m], FF[f][1], 0.13, 0.65);
    }
    static const int NAS_IDS[] = {ID_M, ID_N};
    for (int id : NAS_IDS) {
        for (int m = 0; m < 64; m++) sh[id][m] = 1.0 - 4.8 * mh_n[m] + bump(hz_h[m], 290, 0.08, 2.2) + bump(hz_h[m], 1200, 0.10, 0.8);
        for (int m = 0; m < 32; m++) sn[id][m] = -2.8 - 0.5 * mn_n[m];
    }
    static const int LIQ_IDS[] = {ID_L, ID_R};
    for (int id : LIQ_IDS) {
        double f2 = (id == ID_L) ? 1600.0 : 1550.0;
        for (int m = 0; m < 64; m++) sh[id][m] = 0.8 - 3.8 * mh_n[m] + bump(hz_h[m], 420, 0.09, 1.5) + bump(hz_h[m], f2, 0.11, 1.1);
        for (int m = 0; m < 32; m++) sn[id][m] = -2.2 + 0.3 * mn_n[m] + (id == ID_R ? bump(hz_n[m], 2600, 0.15, 0.9) : 0.0);
    }
    struct SC { int id; double cf, amp, tilt; };
    static const SC UST[6] = {
        {ID_B,1400,1.5,0.0},{ID_D,3200,1.5,0.0},{ID_G,2400,1.5,0.0},
        {ID_P,1600,2.2,0.6},{ID_T,3600,2.2,0.6},{ID_K,2600,2.2,0.6},
    };
    for (const auto& s : UST) {
        for (int m = 0; m < 64; m++) sh[s.id][m] = (s.tilt > 0 ? -4.4 : -4.2);
        for (int m = 0; m < 32; m++) sn[s.id][m] = (s.tilt > 0 ? -1.2 : -1.8) + s.tilt * mn_n[m] + bump(hz_n[m], s.cf, s.tilt > 0 ? 0.17 : 0.16, s.amp);
    }
    static const SC FRICS[11] = {
        {ID_F,2400,1.8,0.9},{ID_H,1800,2.0,0.9},{ID_ZH,2800,2.2,0.9},{ID_CH,2900,2.6,0.9},{ID_SH,2950,2.9,0.9},
        {ID_J,4100,2.2,0.9},{ID_Q_I,4200,2.7,0.9},{ID_X,4300,2.9,0.9},{ID_Z,6200,2.2,0.9},{ID_C,6500,2.7,0.9},{ID_S,6900,3.0,0.9},
    };
    for (const auto& f : FRICS) {
        for (int m = 0; m < 64; m++) sh[f.id][m] = -4.6;
        for (int m = 0; m < 32; m++) sn[f.id][m] = -1.1 + 0.9 * mn_n[m] + bump(hz_n[m], f.cf, 0.15, f.amp);
    }
}

#if !defined(AWA_ONLY_A26) || (AWA_VOCODER_TIER != 3)
static void compute_dct_pinv(int K, int M, double* Bpinv) {
    double B[32 * 64], A[32][64];
    for (int m = 0; m < M; m++) {
        double th = ((double)m / (double)(M - 1)) * PI;
        for (int k = 0; k < K; k++) B[k * M + m] = std::cos((double)k * th);
    }
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++) {
            double s = 0; for (int m = 0; m < M; m++) s += B[i * M + m] * B[j * M + m];
            A[i][j] = s; A[i][K + j] = (i == j) ? 1.0 : 0.0;
        }
    for (int i = 0; i < K; i++) {
        double piv = A[i][i];
        for (int j = 0; j < 2 * K; j++) A[i][j] /= piv;
        for (int r = 0; r < K; r++) if (r != i) {
            double f = A[r][i];
            for (int j = 0; j < 2 * K; j++) A[r][j] -= f * A[i][j];
        }
    }
    for (int i = 0; i < K; i++)
        for (int m = 0; m < M; m++) {
            double s = 0; for (int j = 0; j < K; j++) s += A[i][K + j] * B[j * M + m];
            Bpinv[i * M + m] = s;
        }
}
#endif

static void build_analytic_spectral_prior_raw_dyn(double (*sh_s)[64], double (*sh_e)[64], double (*sn)[32]) {
    double sh_base[VOCAB][64];
    build_analytic_spectral_prior_raw(sh_base, sn);
    double mel_max = std::log1p(12000.0 / 700.0);
    auto hz_to_mn = [&](double hz) { return std::log1p(hz / 700.0) / mel_max; };
    auto bump = [&](double hz, double c_hz, double bw, double amp) {
        double d = (hz_to_mn(hz) - hz_to_mn(c_hz)) / bw;
        return amp * std::exp(-0.5 * d * d);
    };
    double hz_h[64], mh_n[64];
    for (int m = 0; m < 64; m++) { hz_h[m] = 700.0 * std::expm1(mel_max * m / 63.0); mh_n[m] = (double)m / 63.0; }

    // Center sh_base first (matches Python build_analytic_spectral_prior_mel)
    double base_mu[64];
    for (int m = 0; m < 64; m++) {
        double s = 0; for (int id = 0; id < VOCAB; id++) s += sh_base[id][m];
        base_mu[m] = s / (double)VOCAB;
        for (int id = 0; id < VOCAB; id++) {
            sh_base[id][m] -= base_mu[m];
            sh_s[id][m] = sh_base[id][m];
            sh_e[id][m] = sh_base[id][m];
        }
    }

    // Nasal coda end templates (-n alveolar, -ng velar) centered by same base_mu
    double nas_n[64], nas_ng[64];
    for (int m = 0; m < 64; m++) {
        double comm = (1.1 - 5.2 * mh_n[m]) + bump(hz_h[m], 290.0, 0.08, 1.8) - base_mu[m];
        nas_n[m]  = comm + bump(hz_h[m], 320.0, 0.070, 1.5) + bump(hz_h[m], 1550.0, 0.080, 1.1) + bump(hz_h[m], 2600.0, 0.085, 0.55);
        nas_ng[m] = comm + bump(hz_h[m], 340.0, 0.070, 1.5) + bump(hz_h[m], 1050.0, 0.080, 1.1) + bump(hz_h[m], 2500.0, 0.085, 0.55);
    }

    // 13 compound finals (38..50): ai ei ao ou ia ie ua uo ve iao iou uai uei
    struct Pair3 { uint8_t id, v1, v2; };
    static const Pair3 COMPS[13] = {
        {38,ID_A,ID_I}, {39,ID_E,ID_I}, {40,ID_A,ID_U}, {41,ID_O,ID_U},
        {42,ID_I,ID_A}, {43,ID_I,ID_E}, {44,ID_U,ID_A}, {45,ID_U,ID_O}, {46,ID_V,ID_E},
        {47,ID_I,ID_O}, {48,ID_I,ID_U}, {49,ID_U,ID_I}, {50,ID_U,ID_I},
    };
    for (int i = 0; i < 13; i++) {
        int id = COMPS[i].id, v1 = COMPS[i].v1, v2 = COMPS[i].v2;
        for (int m = 0; m < 64; m++) { sh_s[id][m] = sh_base[v1][m]; sh_e[id][m] = sh_base[v2][m]; }
    }

    // 16 nasal finals (51..66): an en in vn ian uan van uen | ang eng ing ong iang uang iong ueng
    struct NasSpec { uint8_t id, v1, is_ng; };
    static const NasSpec NASS[16] = {
        {51,ID_A,0},{52,ID_E,0},{53,ID_I,0},{54,ID_V,0},{55,ID_E,0},{56,ID_A,0},{57,ID_E,0},{58,ID_E,0},
        {59,ID_A,1},{60,ID_E,1},{61,ID_I,1},{62,ID_U,1},{63,ID_A,1},{64,ID_A,1},{65,ID_V,1},{66,ID_E,1},
    };
    for (int i = 0; i < 16; i++) {
        int id = NASS[i].id, v1 = NASS[i].v1;
        const double* end_t = NASS[i].is_ng ? nas_ng : nas_n;
        for (int m = 0; m < 64; m++) { sh_s[id][m] = sh_base[v1][m]; sh_e[id][m] = end_t[m]; }
    }

    // Shared centering across sh_s and sh_e
    for (int m = 0; m < 64; m++) {
        double mu = 0;
        for (int id = 0; id < VOCAB; id++) mu += 0.5 * (sh_s[id][m] + sh_e[id][m]);
        mu /= (double)VOCAB;
        for (int id = 0; id < VOCAB; id++) { sh_s[id][m] -= mu; sh_e[id][m] -= mu; }
    }
}

#ifndef AWA_ONLY_A26
static void build_analytic_spectral_prior_dyn(int ch, int cn, Vec<float>& prior_h_s, Vec<float>& prior_h_e, Vec<float>& prior_n) {
    double Bh_pinv[32 * 64], Bn_pinv[16 * 32];
    compute_dct_pinv(ch, 64, Bh_pinv); compute_dct_pinv(cn, 32, Bn_pinv);
    auto sh_s = (double(*)[64])std::malloc(sizeof(double) * VOCAB * 64);
    auto sh_e = (double(*)[64])std::malloc(sizeof(double) * VOCAB * 64);
    auto sn = (double(*)[32])std::malloc(sizeof(double) * VOCAB * 32);
    build_analytic_spectral_prior_raw_dyn(sh_s, sh_e, sn);
    prior_h_s.resize(VOCAB * ch); prior_h_e.resize(VOCAB * ch); prior_n.resize(VOCAB * cn);
    for (int k = 0; k < ch; k++) {
        double mean = 0;
        for (int id = 0; id < VOCAB; id++) {
            double as = 0, ae = 0;
            for (int m = 0; m < 64; m++) { as += sh_s[id][m] * Bh_pinv[k * 64 + m]; ae += sh_e[id][m] * Bh_pinv[k * 64 + m]; }
            prior_h_s[id * ch + k] = (float)as; prior_h_e[id * ch + k] = (float)ae;
            mean += 0.5 * (as + ae);
        }
        mean /= VOCAB;
        for (int id = 0; id < VOCAB; id++) { prior_h_s[id * ch + k] -= (float)mean; prior_h_e[id * ch + k] -= (float)mean; }
    }
    for (int k = 0; k < cn; k++) {
        double mean = 0;
        for (int id = 0; id < VOCAB; id++) {
            double acc = 0; for (int m = 0; m < 32; m++) acc += sn[id][m] * Bn_pinv[k * 32 + m];
            prior_n[id * cn + k] = (float)acc; mean += acc;
        }
        mean /= VOCAB;
        for (int id = 0; id < VOCAB; id++) prior_n[id * cn + k] -= (float)mean;
    }
    std::free(sh_s); std::free(sh_e); std::free(sn);
}
#endif

static void build_analytic_spectral_prior_mel_dyn(Vec<float>& prior_sh64_s, Vec<float>& prior_sh64_e, Vec<float>& prior_sn32) {
    auto sh_s = (double(*)[64])std::malloc(sizeof(double) * VOCAB * 64);
    auto sh_e = (double(*)[64])std::malloc(sizeof(double) * VOCAB * 64);
    auto sn = (double(*)[32])std::malloc(sizeof(double) * VOCAB * 32);
    build_analytic_spectral_prior_raw_dyn(sh_s, sh_e, sn);
    prior_sh64_s.resize(VOCAB * 64); prior_sh64_e.resize(VOCAB * 64); prior_sn32.resize(VOCAB * 32);
    for (int m = 0; m < 64; m++) {
        for (int id = 0; id < VOCAB; id++) {
            prior_sh64_s[id * 64 + m] = (float)sh_s[id][m];
            prior_sh64_e[id * 64 + m] = (float)sh_e[id][m];
        }
    }
    for (int m = 0; m < 32; m++) {
        double mean = 0; for (int id = 0; id < VOCAB; id++) mean += sn[id][m];
        mean /= (double)VOCAB;
        for (int id = 0; id < VOCAB; id++) prior_sn32[id * 32 + m] = (float)(sn[id][m] - mean);
    }
    std::free(sh_s); std::free(sh_e); std::free(sn);
}

static void apply_vtln_4b_inplace(Vec<float>& tbl, int F_bins, float warp, float tilt, float curve, float fq) {
    float tmp[64];
    double fm1 = (double)(F_bins - 1);
    for (int id = 0; id < VOCAB; id++) {
        float* row = tbl.d + id * F_bins;
        double mu = 0.0;
        for (int m = 0; m < F_bins; m++) {
            double u = (double)m + fm1 * (double)warp * std::sin(((double)m / fm1) * PI);
            if (u < 0.0) u = 0.0; else if (u > fm1 - 1e-4) u = fm1 - 1e-4;
            int i0 = (int)u; int i1 = (i0 + 1 < F_bins) ? (i0 + 1) : (F_bins - 1);
            float fr = (float)(u - (double)i0);
            float wv = row[i0] * (1.0f - fr) + row[i1] * fr;
            tmp[m] = wv; mu += (double)wv;
        }
        float mu_f = (float)(mu / (double)F_bins);
        for (int m = 0; m < F_bins; m++) {
            float tg = (float)((double)m / fm1 - 0.5);
            float cg = tg * tg - (1.0f / 12.0f);
            row[m] = mu_f + fq * (tmp[m] - mu_f) + tilt * tg + curve * cg;
        }
    }
}

static void fold_cheb_film(int nl, int D, const float* film_w, Vec<float>& gb_u, Vec<float>& gb_v) {
    gb_u.resize(nl * 2 * 6); std::memset(gb_u.d, 0, (size_t)(nl * 2 * 6) * sizeof(float));
    gb_v.resize(6 * D);
    for (int l = 0; l < nl; l++) {
        float tv = -1.0f + 2.0f * (float)l / (float)(nl - 1);
        float c0 = 1.0f, c1 = tv, c2 = 2.0f * tv * tv - 1.0f;
        gb_u[l * 6 + 0] = c0; gb_u[l * 6 + 1] = c1; gb_u[l * 6 + 2] = c2;
        gb_u[(nl + l) * 6 + 3] = c0; gb_u[(nl + l) * 6 + 4] = c1; gb_u[(nl + l) * 6 + 5] = c2;
    }
    for (int r = 0; r < 3; r++)
        for (int d = 0; d < D; d++) {
            gb_v[r * D + d] = film_w[r * (2 * D) + d];
            gb_v[(3 + r) * D + d] = film_w[r * (2 * D) + D + d];
        }
}

static void fold_default_dur_prior(float ap1, float bd_out[VOCAB], float dur_lin[N_PROS * 2]) {
    // Matches build_duration_prior() in train/zh_phonemes.py
    for (int i = 0; i < VOCAB; i++) bd_out[i] = 2.0f - 2.25f;
    bd_out[0] = bd_out[3] = bd_out[4] = 1.60f - 2.25f;
    bd_out[1] = bd_out[2] = 2.60f - 2.25f;
    bd_out[5] = bd_out[6] = bd_out[7] = 3.20f - 2.25f;
    bd_out[ID_B] = bd_out[ID_D] = bd_out[ID_G] = 1.65f - 2.25f;
    static const int ASP_FRIC_DUR[] = {ID_P,ID_T,ID_K,ID_F,ID_H,ID_S,ID_SH,ID_X,ID_Z,ID_C,ID_ZH,ID_CH,ID_J,ID_Q_I};
    for (int id : ASP_FRIC_DUR) bd_out[id] = 2.15f - 2.25f;
    static const int NAS_LIQ_DUR[] = {ID_M,ID_N,ID_L,ID_R};
    for (int id : NAS_LIQ_DUR) bd_out[id] = 1.75f - 2.25f;
    for (int id = 29; id <= 37; id++) bd_out[id] = 2.55f - 2.25f;
    for (int id = 38; id <= 50; id++) bd_out[id] = 2.85f - 2.25f;
    for (int id = 51; id <= 66; id++) bd_out[id] = 2.95f - 2.25f;
    std::memset(dur_lin, 0, sizeof(float) * N_PROS * 2);
    dur_lin[12 * 2 + 0] = ap1;
}

static void fold_mcep_ac_dc(int ch, int cn, const float* mcep_ac, const float mcep_dc[2], float* mcep_mean) {
    for (int k = 0; k < ch; k++) {
        float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
        mcep_mean[k] = mcep_ac[k] * sc + (k == 0 ? mcep_dc[0] : 0.0f);
    }
    for (int k = 0; k < cn; k++) {
        float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
        mcep_mean[ch + k] = mcep_ac[ch + k] * sc + (k == 0 ? mcep_dc[1] : 0.0f);
    }
}

static void pack_layer_fast(int D, int H, int ksz, const float* dw_in, const float* w1_in, const float* w2_in,
                            Vec<float>& dw_T, Vec<float>& w1_T, Vec<float>& w2_act, int& H_act) {
    dw_T.resize(ksz * D);
    for (int d = 0; d < D; d++) for (int k = 0; k < ksz; k++) dw_T[k * D + d] = dw_in[d * ksz + k];
    w1_T.n = 0; w2_act.n = 0; H_act = 0;
    for (int j = 0; j < H; j++) {
        bool nz1 = false, nz2 = false;
        for (int d = 0; d < D; d++) {
            if (w1_in[d * H + j] != 0.0f) nz1 = true;
            if (w2_in[j * D + d] != 0.0f) nz2 = true;
        }
        if (nz1 && nz2) {
            for (int d = 0; d < D; d++) w1_T.push(w1_in[d * H + j]);
            for (int d = 0; d < D; d++) w2_act.push(w2_in[j * D + d]);
            H_act++;
        }
    }
}

struct ArchCfg { bool sep; int D, eh, dh, el, dl, ek, dk, gb_r, ch, cn, n_phase; };

struct Model {
    ArchCfg c;
    int eh_act = 0, dh_act = 0;
    bool has_prior = false, has_coart_prior = false, has_spring_prior = false, use_prior_dur_raw = false;
    float durb[2], f0_bias, f0_tau[2], alpha_prior[2], alpha_pros[2];
    float mcep_mean[40], glottal_phase[16], f0_lin[N_PROS * 3], dur_lin[N_PROS * 2];
    float base_dur[N_BASE], bd67[VOCAB], art[VOCAB][N_ART];
    Vec<float> in_proj, dw, w1, w2, gb_u, gb_v, gb, pos, out_v, out_n, dur_w, f0_h, f0_d;
    Vec<float> dw_T, w1_T, w2_act, out_v_T, out_n_T;
    Vec<float> prior_h_s, prior_h_e, prior_n, prior_sh64_s, prior_sh64_e, prior_sn32;
#ifndef AWA_ONLY_A26
    Vec<float> edw, ew1, ew2, ddw, dw1, dw2, edw_T, ew1_T, ew2_act, ddw_T, dw1_T, dw2_act;
#endif
#if AWA_VOCODER_TIER == 3
    Vec<float> Bh64, Bn32;
#ifndef AWA_ONLY_A26
    Vec<float> Bh, Bn;
#endif
    int hi0[N_BINS_H], ni0[N_BINS_N];
    float hfr[N_BINS_H], nfr[N_BINS_N];
#endif

    void finalize_fast_weights() {
        int D = c.D, nl = c.el + c.dl, ch = c.ch, cn = c.cn;
        build_articulatory(art);
        if (!use_prior_dur_raw) expand_base_dur(base_dur, bd67);
        gb.resize(2 * nl * D);
        for (int i = 0; i < 2 * nl; i++)
            for (int d = 0; d < D; d++) {
                float s = 0;
                for (int r = 0; r < c.gb_r; r++) s += gb_u[i * c.gb_r + r] * gb_v[r * D + d];
                gb[i * D + d] = s;
            }
#ifndef AWA_ONLY_A26
        if (c.sep) {
            pack_layer_fast(D, c.eh, c.ek, edw.d, ew1.d, ew2.d, edw_T, ew1_T, ew2_act, eh_act);
            pack_layer_fast(D, c.dh, c.dk, ddw.d, dw1.d, dw2.d, ddw_T, dw1_T, dw2_act, dh_act);
        } else
#endif
        {
            pack_layer_fast(D, c.dh, c.dk, dw.d, w1.d, w2.d, dw_T, w1_T, w2_act, dh_act);
            eh_act = dh_act;
        }
        out_v_T.resize(ch * D);
        for (int k = 0; k < ch; k++) {
            float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
            for (int d = 0; d < D; d++) out_v_T[k * D + d] = out_v[d * ch + k] * sc;
        }
        out_n_T.resize(cn * D);
        for (int k = 0; k < cn; k++) {
            float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
            for (int d = 0; d < D; d++) out_n_T[k * D + d] = out_n[d * cn + k] * sc;
        }
#if AWA_VOCODER_TIER == 3
        double mel_max = std::log1p(12000.0 / 700.0);
#ifndef AWA_ONLY_A26
        if (has_coart_prior)
#endif
        {
            Bh64.resize(ch * 64); Bn32.resize(cn * 32);
            for (int m = 0; m < 64; m++) { double th = ((double)m / 63.0) * PI; for (int k = 0; k < ch; k++) Bh64[k * 64 + m] = (float)std::cos((double)k * th); }
            for (int m = 0; m < 32; m++) { double th = ((double)m / 31.0) * PI; for (int k = 0; k < cn; k++) Bn32[k * 32 + m] = (float)std::cos((double)k * th); }
            for (int b = 0; b < N_BINS_H; b++) {
                double u = (std::log1p((12000.0 * b / (N_BINS_H - 1)) / 700.0) / mel_max) * 63.0;
                int idx = (int)u; if (idx > 62) idx = 62;
                hi0[b] = idx; hfr[b] = (float)(u - (double)idx);
            }
            for (int b = 0; b < N_BINS_N; b++) {
                double u = (std::log1p((12000.0 * b / (N_BINS_N - 1)) / 700.0) / mel_max) * 31.0;
                int idx = (int)u; if (idx > 30) idx = 30;
                ni0[b] = idx; nfr[b] = (float)(u - (double)idx);
            }
        }
#ifndef AWA_ONLY_A26
        else {
            Bh.resize(ch * N_BINS_H); Bn.resize(cn * N_BINS_N);
            for (int b = 0; b < N_BINS_H; b++) {
                double th = (std::log1p((12000.0 * b / (N_BINS_H - 1)) / 700.0) / mel_max) * PI;
                for (int k = 0; k < ch; k++) Bh[k * N_BINS_H + b] = (float)std::cos((double)k * th);
            }
            for (int b = 0; b < N_BINS_N; b++) {
                double th = (std::log1p((12000.0 * b / (N_BINS_N - 1)) / 700.0) / mel_max) * PI;
                for (int k = 0; k < cn; k++) Bn[k * N_BINS_N + b] = (float)std::cos((double)k * th);
            }
        }
#endif
#endif
    }

    bool load_mem(const uint8_t* data, int sz) {
        if (!data || sz < 32) return false;
        has_prior = false; has_coart_prior = false; has_spring_prior = false; use_prior_dur_raw = false;
        alpha_prior[0] = alpha_prior[1] = 0.0f;
        alpha_pros[0] = alpha_pros[1] = 1.0f;

        if (std::memcmp(data, "A26", 3) == 0) {
            int aid = data[3]; if (aid < 0 || aid >= 3) return false;
            bool learn_dw = (aid >= 1), ortho_core = (aid == 2);
            c = {false, 12, 20, 20, 4, 8, 7, 7, 6, 14, 6, 12};
            int D = c.D, H = c.dh, nl = c.el + c.dl, in_r = 2;
            auto u8r = [](uint8_t b, float lo, float hi) { return lo + ((float)b / 255.0f) * (hi - lo); };
            auto u4p = [](uint8_t b, float lo0, float hi0, float lo1, float hi1, float& v0, float& v1) {
                v0 = lo0 + ((float)(b & 0x0F) / 15.0f) * (hi0 - lo0);
                v1 = lo1 + ((float)((b >> 4) & 0x0F) / 15.0f) * (hi1 - lo1);
            };
            int at = 4;
            durb[0] = u8r(data[at++], 0.0f, 3.5f);
            durb[1] = u8r(data[at++], -3.0f, 3.0f);
            f0_bias = u8r(data[at++], A26_F0_BIAS_LO, A26_F0_BIAS_HI);
            float mcep_dc[2] = { u8r(data[at++], -9.0f, 0.0f), u8r(data[at++], -9.0f, 0.0f) };
            float vt_warp = u8r(data[at++], -0.25f, 0.25f);
            float vt_tilt = u8r(data[at++], -3.0f, 3.0f);
            float vt_curve = u8r(data[at++], -2.5f, 2.5f);
            float vt_fq = u8r(data[at++], 0.4f, 1.8f);
            u4p(data[at++], 0.3f, 5.0f, 0.3f, 5.0f, f0_tau[0], f0_tau[1]);
            u4p(data[at++], 0.0f, 1.6f, 0.0f, 1.6f, alpha_prior[0], alpha_prior[1]);
            u4p(data[at++], 0.0f, 2.0f, 0.0f, 2.0f, alpha_pros[0], alpha_pros[1]);
            int8_t gp_a = (int8_t)data[at++]; uint8_t gp_bp = data[at++];
            {
                double ga = (double)gp_a * (8.0 / 127.0);
                double gb = ((double)(gp_bp & 0x0F) / 15.0) * (PI * 0.55);
                double gphi = -PI * 0.5 + ((double)((gp_bp >> 4) & 0x0F) / 15.0) * PI;
                for (int k = 0; k < 12; k++) glottal_phase[k] = (float)(ga * std::cos(gb * (double)k + gphi) * std::exp(-0.20 * (double)k));
            }
            float grp_s[5]; for (int g = 0; g < 5; g++) grp_s[g] = std::exp((float)(int8_t)data[at++] * LOG_STEP_B);
            float outv_slope = u8r(data[at++], -0.8f, 0.8f);
            float c_core = ortho_core ? u8r(data[at++], 0.0f, 0.6f) : 0.0f;
            uint8_t p00 = data[at++], b00 = data[at++], p01 = data[at++], b01 = data[at++];
            int64_t cdf0[N_SYM + 1], cdf1[N_SYM + 1]; build_cdf(p00, b00, cdf0); build_cdf(p01, b01, cdf1);

            Vec<float> mcep_ac, film_w, dw_mix, in_u, in_v;
            mcep_ac.resize(c.ch + c.cn); film_w.resize(3 * 2 * D); pos.resize(4 * D);
            dur_w.resize(D * 2); f0_h.resize(D * 3); f0_d.resize(D);
            if (learn_dw) dw_mix.resize(D * 3);
            in_u.resize((N_ART + N_PROS) * in_r); in_v.resize(in_r * D);
            dw.resize(D * 7); w1.resize(D * H); w2.resize(H * D); out_v.resize(D * c.ch); out_n.resize(D * c.cn);

            struct TD { float* dst; int r, col, sk; float ratio; bool cm, ov; };
            Vec<TD> ts;
            ts.push({mcep_ac.d, c.ch + c.cn, 1, 0, 0.55f, false, false});
            ts.push({f0_lin, N_PROS, 3, 0, 0.45f, true, false});
            ts.push({dur_w.d, D, 2, 0, 0.70f, true, false});
            ts.push({f0_h.d, D, 3, 0, 0.65f, true, false});
            ts.push({f0_d.d, D, 1, 0, 0.50f, false, false});
            ts.push({film_w.d, 3, 2 * D, 1, 1.00f, false, false});
            ts.push({pos.d, 4, D, 1, 1.25f, false, false});
            if (learn_dw) ts.push({dw_mix.d, D, 3, 1, 0.65f, true, false});
            ts.push({in_u.d, N_ART + N_PROS, in_r, 2, 0.75f, true, false});
            ts.push({in_v.d, in_r, D, 2, 1.10f, false, false});
            ts.push({w1.d, D, H, 2, 1.00f, true, false});
            ts.push({out_v.d, D, c.ch, 3, 1.00f, true, true});
            ts.push({out_n.d, D, c.cn, 4, 1.00f, true, false});
            int n_tot = 0; for (int t = 0; t < ts.n; t++) n_tot += ts[t].r * ts[t].col;
            Vec<int16_t> syms; syms.resize(n_tot);
            range_decode_cabac(data + at, sz - at, n_tot, cdf0, cdf1, syms.d);
            int sp = 0;
            for (int t = 0; t < ts.n; t++) {
                const TD& td = ts[t]; float base_s = grp_s[td.sk] * td.ratio;
                if (td.cm && td.col > 1) {
                    for (int cc = 0; cc < td.col; cc++) {
                        float sc = base_s * (td.ov ? std::exp(outv_slope * ((float)cc / (float)(td.col - 1))) : 1.0f);
                        for (int rr = 0; rr < td.r; rr++) td.dst[rr * td.col + cc] = (float)syms[sp++] * sc;
                    }
                } else {
                    for (int idx = 0; idx < td.r * td.col; idx++) td.dst[idx] = (float)syms[sp++] * base_s;
                }
            }
            in_proj.resize((N_ART + N_PROS) * D);
            double sc_in = std::sqrt(2.0 / (double)(N_ART + N_PROS));
            for (int i = 0; i < N_ART + N_PROS; i++)
                for (int d = 0; d < D; d++) {
                    double r_in = std::cos(PI * ((double)i + 0.5) * ((double)d + 0.5) / (double)(N_ART + N_PROS)) * sc_in;
                    float ad = 0; for (int r = 0; r < in_r; r++) ad += in_u[i * in_r + r] * in_v[r * D + d];
                    in_proj[i * D + d] = (float)r_in + ad;
                }
            static const float BI_EMA[12][7] = {
                {0.00f,0.00f,0.00f,0.55f,0.27f,0.12f,0.06f},{0.06f,0.12f,0.27f,0.55f,0.00f,0.00f,0.00f},
                {0.00f,0.00f,0.00f,0.36f,0.28f,0.21f,0.15f},{0.15f,0.21f,0.28f,0.36f,0.00f,0.00f,0.00f},
                {0.05f,0.12f,0.21f,0.24f,0.21f,0.12f,0.05f},{0.00f,0.00f,-0.50f,0.00f,0.50f,0.00f,0.00f},
                {0.00f,0.00f,-0.35f,0.70f,-0.35f,0.00f,0.00f},{0.00f,0.00f,0.20f,0.60f,0.20f,0.00f,0.00f},
                {0.00f,0.00f,0.00f,0.70f,0.30f,0.00f,0.00f},{0.00f,0.00f,0.30f,0.70f,0.00f,0.00f,0.00f},
                {-0.25f,-0.25f,0.00f,0.00f,0.00f,0.25f,0.25f},{0.02f,0.08f,0.20f,0.40f,0.20f,0.08f,0.02f},
            };
            static const float DW_B3[3][7] = {
                {0.00f,0.00f,0.00f,0.35f,0.30f,0.20f,0.15f},{0.15f,0.20f,0.30f,0.35f,0.00f,0.00f,0.00f},
                {0.00f,-0.25f,-0.25f,0.00f,0.25f,0.25f,0.00f},
            };
            for (int d = 0; d < D; d++) for (int k = 0; k < 7; k++) {
                float v = BI_EMA[d][k];
                if (learn_dw) for (int b = 0; b < 3; b++) v += dw_mix[d * 3 + b] * DW_B3[b][k];
                dw[d * 7 + k] = v;
            }
            if (ortho_core) {
                double sc_c = std::sqrt(2.0 / (double)D);
                for (int d = 0; d < D; d++) for (int j = 0; j < H; j++)
                    w1[d * H + j] += c_core * (float)(std::cos(PI * ((double)d + 0.5) * ((double)j + 0.5) / (double)D) * sc_c);
            }
            for (int j = 0; j < H; j++) {
                float sgn = (j < H / 2) ? 1.0f : -1.0f;
                for (int d = 0; d < D; d++) w2[j * D + d] = sgn * w1[d * H + j];
            }
            fold_cheb_film(nl, D, film_w.d, gb_u, gb_v);
            use_prior_dur_raw = true;
            fold_default_dur_prior(alpha_pros[1], bd67, dur_lin);
            fold_mcep_ac_dc(c.ch, c.cn, mcep_ac.d, mcep_dc, mcep_mean);
            build_analytic_spectral_prior_mel_dyn(prior_sh64_s, prior_sh64_e, prior_sn32);
            apply_vtln_4b_inplace(prior_sh64_s, 64, vt_warp, vt_tilt, vt_curve, vt_fq);
            apply_vtln_4b_inplace(prior_sh64_e, 64, vt_warp, vt_tilt, vt_curve, vt_fq);
            apply_vtln_4b_inplace(prior_sn32, 32, vt_warp * 0.6f, vt_tilt * 0.4f, vt_curve * 0.4f, 1.0f + 0.5f * (vt_fq - 1.0f));
            has_coart_prior = true; has_spring_prior = true;
            finalize_fast_weights();
            return true;
        }
#ifdef AWA_ONLY_A26
        return false;
#else
        bool is_fn = (std::memcmp(data, "K2FN", 4) == 0);
        bool is_a5 = (std::memcmp(data, "A5V2", 4) == 0);
        bool is_hf = (std::memcmp(data, "A5HF", 4) == 0);
        if (!is_fn && !is_a5 && !is_hf) return false;
        int aid = data[4]; if (aid < 0 || aid >= 3) return false;

        if (is_hf) {
            struct HfCfg { bool tied; int D, H, art_r, pr_r; };
            static const HfCfg HC[3] = {{true,16,28,5,3},{true,14,24,5,3},{false,12,16,5,3}};
            const HfCfg& hc = HC[aid];
            c = {false, hc.D, hc.H, hc.H, 4, 8, 7, 7, 6, 18, 10, 12};
            int at = 5;
            durb[0] = f16_to_f32(rd_u16(data, at)); durb[1] = f16_to_f32(rd_u16(data, at));
            f0_bias = f16_to_f32(rd_u16(data, at));
            float mcep_dc[2] = { f16_to_f32(rd_u16(data, at)), f16_to_f32(rd_u16(data, at)) };
            f0_tau[0] = (float)(int8_t)data[at++] * (4.0f / 127.0f); f0_tau[1] = (float)(int8_t)data[at++] * (4.0f / 127.0f);
            alpha_prior[0] = (float)(int8_t)data[at++] * (1.5f / 127.0f); alpha_prior[1] = (float)(int8_t)data[at++] * (1.5f / 127.0f);
            if (alpha_prior[0] < -1.5f) alpha_prior[0] = -1.5f; else if (alpha_prior[0] > 1.5f) alpha_prior[0] = 1.5f;
            if (alpha_prior[1] < -1.5f) alpha_prior[1] = -1.5f; else if (alpha_prior[1] > 1.5f) alpha_prior[1] = 1.5f;
            alpha_pros[0] = (float)(int8_t)data[at++] * (2.0f / 127.0f); alpha_pros[1] = (float)(int8_t)data[at++] * (2.0f / 127.0f);
            if (alpha_pros[0] < -2.0f) alpha_pros[0] = -2.0f; else if (alpha_pros[0] > 2.0f) alpha_pros[0] = 2.0f;
            if (alpha_pros[1] < -2.0f) alpha_pros[1] = -2.0f; else if (alpha_pros[1] > 2.0f) alpha_pros[1] = 2.0f;
            float psc = f16_to_f32(rd_u16(data, at));
            for (int i = 0; i < 12; i += 2) {
                uint8_t b = data[at++];
                glottal_phase[i] = (float)((int)(b & 0x0F) - 8) * psc;
                glottal_phase[i + 1] = (float)((int)((b >> 4) & 0x0F) - 8) * psc;
            }
            int D = c.D, H = c.dh, nl = c.el + c.dl, art_r = hc.art_r, pr_r = hc.pr_r;
            Vec<float> mcep_ac, film_w, ffn_s, art_u, art_v, pros_u, pros_v;
            mcep_ac.resize(c.ch + c.cn); dw.resize(D * c.dk); film_w.resize(3 * 2 * D); pos.resize(4 * D);
            dur_w.resize(D * 2); f0_h.resize(D * 3); f0_d.resize(D); if (hc.tied) ffn_s.resize(H);
            art_u.resize(N_ART * art_r); art_v.resize(art_r * D); pros_u.resize(N_PROS * pr_r); pros_v.resize(pr_r * D);
            w1.resize(D * H); w2.resize(H * D); out_v.resize(D * c.ch); out_n.resize(D * c.cn);

            struct TH { float* dst; int d0, d1, d2, grp, dim; }; Vec<TH> ts;
            ts.push({mcep_ac.d,c.ch+c.cn,1,1,0,-1}); ts.push({f0_lin,N_PROS,3,1,0,-1}); ts.push({dw.d,D,1,c.dk,0,-1});
            ts.push({film_w.d,3,2*D,1,0,-1}); ts.push({pos.d,4,D,1,0,-1}); ts.push({dur_w.d,D,2,1,0,-1});
            ts.push({f0_h.d,D,3,1,0,-1}); ts.push({f0_d.d,D,1,1,0,-1}); if (hc.tied) ts.push({ffn_s.d,H,1,1,0,-1});
            ts.push({art_u.d,N_ART,art_r,1,1,-1}); ts.push({art_v.d,art_r,D,1,1,-1});
            ts.push({pros_u.d,N_PROS,pr_r,1,1,-1}); ts.push({pros_v.d,pr_r,D,1,1,-1});
            ts.push({w1.d,D,H,1,1,-1}); if (!hc.tied) ts.push({w2.d,H,D,1,1,-1});
            ts.push({out_v.d,D,c.ch,1,1,0}); ts.push({out_n.d,D,c.cn,1,1,-1});

            Vec<int> sc_off; Vec<float> scales; int n_syms[2] = {0, 0};
            for (int t = 0; t < ts.n; t++) {
                sc_off.push(scales.n);
                if (ts[t].dim < 0) scales.push(std::exp((float)(int8_t)data[at++] * LOG_STEP_B));
                else {
                    int base = (int)(int8_t)data[at++]; int nch = ts[t].d1 * ts[t].d2;
                    for (int i = 0; i < nch; i += 2) {
                        uint8_t b = data[at++];
                        scales.push(std::exp((float)(base + (int)(b & 0x0F) - 8) * LOG_STEP_B));
                        scales.push(std::exp((float)(base + (int)((b >> 4) & 0x0F) - 8) * LOG_STEP_B));
                    }
                }
                n_syms[ts[t].grp] += ts[t].d0 * ts[t].d1 * ts[t].d2;
            }
            uint8_t p0_0 = data[at++], b_0 = data[at++], p0_1 = data[at++], b_1 = data[at++];
            int len0 = (int)rd_u16(data, at);
            int64_t cdf0[N_SYM+1], cdf1[N_SYM+1]; build_cdf(p0_0, b_0, cdf0); build_cdf(p0_1, b_1, cdf1);
            Vec<int16_t> s0, s1; s0.resize(n_syms[0]); s1.resize(n_syms[1]);
            range_decode(data + at, len0, n_syms[0], cdf0, s0.d);
            range_decode(data + at + len0, sz - at - len0, n_syms[1], cdf1, s1.d);
            int sp[2] = {0, 0};
            for (int t = 0; t < ts.n; t++) {
                const TH& td = ts[t]; const float* sc = scales.d + sc_off[t];
                const int16_t* sy = (td.grp == 0) ? s0.d : s1.d;
                int cnt = td.d0 * td.d1 * td.d2;
                for (int idx = 0; idx < cnt; idx++) td.dst[idx] = (float)sy[sp[td.grp]++] * ((td.dim < 0) ? sc[0] : sc[idx % (td.d1 * td.d2)]);
            }
            in_proj.resize((N_ART + N_PROS) * D);
            for (int i = 0; i < N_ART; i++) for (int d = 0; d < D; d++) { float s = 0; for (int r = 0; r < art_r; r++) s += art_u[i*art_r+r]*art_v[r*D+d]; in_proj[i*D+d] = s; }
            for (int i = 0; i < N_PROS; i++) for (int d = 0; d < D; d++) { float s = 0; for (int r = 0; r < pr_r; r++) s += pros_u[i*pr_r+r]*pros_v[r*D+d]; in_proj[(N_ART+i)*D+d] = s; }
            if (hc.tied) for (int j = 0; j < H; j++) for (int d = 0; d < D; d++) w2[j*D+d] = ffn_s[j] * w1[d*H+j];
            fold_cheb_film(nl, D, film_w.d, gb_u, gb_v);
            use_prior_dur_raw = true;
            fold_default_dur_prior(alpha_pros[1], bd67, dur_lin);
            fold_mcep_ac_dc(c.ch, c.cn, mcep_ac.d, mcep_dc, mcep_mean);
            build_analytic_spectral_prior_mel_dyn(prior_sh64_s, prior_sh64_e, prior_sn32);
            has_coart_prior = true;
            finalize_fast_weights();
            return true;
        }

        if (is_a5) {
            static const ArchCfg A5[3] = {
                {false,12,20,20,4,8,7,7,3,18,10,12},{false,14,24,24,4,8,7,7,4,20,10,12},{false,16,28,28,4,8,7,7,4,20,12,12}
            };
            c = A5[aid];
            int at = 5;
            durb[0] = f16_to_f32(rd_u16(data, at)); durb[1] = f16_to_f32(rd_u16(data, at));
            f0_bias = f16_to_f32(rd_u16(data, at));
            float mcep_dc[2] = { f16_to_f32(rd_u16(data, at)), f16_to_f32(rd_u16(data, at)) };
            f0_tau[0] = (float)(int8_t)data[at++] * (4.0f / 127.0f); f0_tau[1] = (float)(int8_t)data[at++] * (4.0f / 127.0f);
            alpha_prior[0] = (float)(int8_t)data[at++] * (1.5f / 127.0f); alpha_prior[1] = (float)(int8_t)data[at++] * (1.5f / 127.0f);
            if (alpha_prior[0] < -1.5f) alpha_prior[0] = -1.5f; else if (alpha_prior[0] > 1.5f) alpha_prior[0] = 1.5f;
            if (alpha_prior[1] < -1.5f) alpha_prior[1] = -1.5f; else if (alpha_prior[1] > 1.5f) alpha_prior[1] = 1.5f;
            float psc = f16_to_f32(rd_u16(data, at));
            for (int i = 0; i < 12; i += 2) {
                uint8_t b = data[at++];
                glottal_phase[i] = (float)((int)(b & 0x0F) - 8) * psc;
                glottal_phase[i + 1] = (float)((int)((b >> 4) & 0x0F) - 8) * psc;
            }
            int D = c.D, H = c.dh, nl = c.el + c.dl, pr_r = 4;
            Vec<float> mcep_ac, art_proj, pros_u, pros_v;
            mcep_ac.resize(c.ch + c.cn); dw.resize(D * c.dk); w1.resize(D * H); w2.resize(H * D);
            gb_u.resize(nl * 2 * c.gb_r); gb_v.resize(c.gb_r * D); pos.resize(4 * D);
            dur_w.resize(D * 2); f0_h.resize(D * 3); f0_d.resize(D);
            art_proj.resize(N_ART * D); pros_u.resize(N_PROS * pr_r); pros_v.resize(pr_r * D);
            out_v.resize(D * c.ch); out_n.resize(D * c.cn);

            struct TA { float* dst; int d0, d1, d2, grp, dim; }; Vec<TA> ts;
            ts.push({mcep_ac.d,c.ch+c.cn,1,1,0,-1}); ts.push({base_dur,N_BASE,1,1,0,-1});
            ts.push({f0_lin,N_PROS,3,1,0,-1}); ts.push({dur_lin,N_PROS,2,1,0,-1});
            ts.push({dw.d,D,1,c.dk,0,-1}); ts.push({gb_u.d,nl*2,c.gb_r,1,0,-1}); ts.push({gb_v.d,c.gb_r,D,1,0,-1});
            ts.push({pos.d,4,D,1,0,-1}); ts.push({dur_w.d,D,2,1,0,-1}); ts.push({f0_h.d,D,3,1,0,-1}); ts.push({f0_d.d,D,1,1,0,-1});
            ts.push({art_proj.d,N_ART,D,1,1,-1}); ts.push({pros_u.d,N_PROS,pr_r,1,1,-1}); ts.push({pros_v.d,pr_r,D,1,1,-1});
            ts.push({w1.d,D,H,1,1,-1}); ts.push({w2.d,H,D,1,1,-1});
            ts.push({out_v.d,D,c.ch,1,1,0}); ts.push({out_n.d,D,c.cn,1,1,-1});
            Vec<int> sc_off; Vec<float> scales; int n_syms[2] = {0, 0};
            for (int t = 0; t < ts.n; t++) {
                sc_off.push(scales.n);
                int nsc = (ts[t].dim < 0) ? 1 : (ts[t].d1 * ts[t].d2);
                for (int k = 0; k < nsc; k++) scales.push(std::exp((float)(int8_t)data[at++] * LOG_STEP_B));
                n_syms[ts[t].grp] += ts[t].d0 * ts[t].d1 * ts[t].d2;
            }
            uint8_t p0_0 = data[at++], b_0 = data[at++], p0_1 = data[at++], b_1 = data[at++];
            int len0 = (int)rd_u16(data, at);
            int64_t cdf0[N_SYM+1], cdf1[N_SYM+1]; build_cdf(p0_0, b_0, cdf0); build_cdf(p0_1, b_1, cdf1);
            Vec<int16_t> s0, s1; s0.resize(n_syms[0]); s1.resize(n_syms[1]);
            range_decode(data + at, len0, n_syms[0], cdf0, s0.d);
            range_decode(data + at + len0, sz - at - len0, n_syms[1], cdf1, s1.d);
            int sp[2] = {0, 0};
            for (int t = 0; t < ts.n; t++) {
                const TA& td = ts[t]; const float* sc = scales.d + sc_off[t];
                const int16_t* sy = (td.grp == 0) ? s0.d : s1.d;
                int cnt = td.d0 * td.d1 * td.d2;
                for (int idx = 0; idx < cnt; idx++) td.dst[idx] = (float)sy[sp[td.grp]++] * ((td.dim < 0) ? sc[0] : sc[idx % (td.d1 * td.d2)]);
            }
            in_proj.resize((N_ART + N_PROS) * D);
            std::memcpy(in_proj.d, art_proj.d, (size_t)(N_ART * D) * sizeof(float));
            for (int i = 0; i < N_PROS; i++) for (int d = 0; d < D; d++) {
                float s = 0; for (int r = 0; r < pr_r; r++) s += pros_u[i*pr_r+r]*pros_v[r*D+d];
                in_proj[(N_ART+i)*D+d] = s;
            }
            fold_mcep_ac_dc(c.ch, c.cn, mcep_ac.d, mcep_dc, mcep_mean);
            build_analytic_spectral_prior_dyn(c.ch, c.cn, prior_h_s, prior_h_e, prior_n);
            has_prior = true;
            finalize_fast_weights();
            return true;
        }

        static const ArchCfg FN[3] = {
            {false,24,52,52,4,8,7,7,6,24,12,16},{true,22,28,48,4,8,5,7,6,24,12,16},{false,22,42,42,4,8,7,7,5,22,12,16}
        };
        c = FN[aid];
        int at = 5;
        durb[0] = f16_to_f32(rd_u16(data, at)); durb[1] = f16_to_f32(rd_u16(data, at));
        f0_bias = f16_to_f32(rd_u16(data, at));
        f0_tau[0] = (float)(int8_t)data[at++] * (4.0f / 127.0f); f0_tau[1] = (float)(int8_t)data[at++] * (4.0f / 127.0f);
        unpack_i8(data, at, mcep_mean, c.ch + c.cn);
        unpack_i8(data, at, glottal_phase, c.n_phase);
        unpack_i8(data, at, f0_lin, N_PROS * 3);
        unpack_i8(data, at, dur_lin, N_PROS * 2);

        struct TD { float* dst; int d0, d1, d2, dim; };
        int D = c.D, eh = c.eh, dh = c.dh, nl = c.el + c.dl;
        in_proj.resize((N_ART + N_PROS) * D); gb_u.resize(nl * 2 * c.gb_r); gb_v.resize(c.gb_r * D); pos.resize(4 * D);
        out_v.resize(D * c.ch); out_n.resize(D * c.cn); dur_w.resize(D * 2); f0_h.resize(D * 3); f0_d.resize(D);
        Vec<TD> ts;
        ts.push({base_dur,N_BASE,1,1,-1}); ts.push({in_proj.d,N_ART+N_PROS,D,1,0});
        if (c.sep) {
            edw.resize(D*c.ek); ew1.resize(D*eh); ew2.resize(eh*D); ddw.resize(D*c.dk); dw1.resize(D*dh); dw2.resize(dh*D);
            ts.push({edw.d,D,1,c.ek,2}); ts.push({ew1.d,D,eh,1,-1}); ts.push({ew2.d,eh,D,1,0});
            ts.push({ddw.d,D,1,c.dk,2}); ts.push({dw1.d,D,dh,1,-1}); ts.push({dw2.d,dh,D,1,0});
        } else {
            dw.resize(D*c.dk); w1.resize(D*dh); w2.resize(dh*D);
            ts.push({dw.d,D,1,c.dk,2}); ts.push({w1.d,D,dh,1,-1}); ts.push({w2.d,dh,D,1,0});
        }
        ts.push({gb_u.d,nl*2,c.gb_r,1,-1}); ts.push({gb_v.d,c.gb_r,D,1,-1}); ts.push({pos.d,4,D,1,-1});
        ts.push({out_v.d,D,c.ch,1,0}); ts.push({out_n.d,D,c.cn,1,0});
        ts.push({dur_w.d,D,2,1,0}); ts.push({f0_h.d,D,3,1,0}); ts.push({f0_d.d,D,1,1,-1});
        Vec<int> sc_off; Vec<float> scales; int n_syms = 0;
        for (int t = 0; t < ts.n; t++) {
            sc_off.push(scales.n);
            int nsc = (ts[t].dim < 0) ? 1 : (ts[t].dim == 0 ? ts[t].d1 * ts[t].d2 : ts[t].d0 * ts[t].d1);
            for (int k = 0; k < nsc; k++) scales.push(std::exp((float)(int8_t)data[at++] * LOG_STEP_B));
            n_syms += ts[t].d0 * ts[t].d1 * ts[t].d2;
        }
        uint8_t p0_b = data[at++], beta_b = data[at++];
        int64_t cdf[N_SYM + 1]; build_cdf(p0_b, beta_b, cdf);
        Vec<int16_t> syms; syms.resize(n_syms);
        range_decode(data + at, sz - at, n_syms, cdf, syms.d);
        int sp = 0;
        for (int t = 0; t < ts.n; t++) {
            const TD& td = ts[t]; const float* sc = scales.d + sc_off[t];
            int cnt = td.d0 * td.d1 * td.d2;
            for (int idx = 0; idx < cnt; idx++) {
                float s = (td.dim < 0) ? sc[0] : (td.dim == 0 ? sc[idx % (td.d1 * td.d2)] : sc[idx / td.d2]);
                td.dst[idx] = (float)syms[sp++] * s;
            }
        }
        finalize_fast_weights();
        return true;
#endif
    }

#if !defined(AWA_WASM) && !defined(AWA_EMBEDDED)
    bool load(const char* path) {
        FILE* fp = std::fopen(path, "rb"); if (!fp) return false;
        std::fseek(fp, 0, SEEK_END); long sz = std::ftell(fp); std::fseek(fp, 0, SEEK_SET);
        Vec<uint8_t> d; d.resize((int)sz);
        if ((long)std::fread(d.d, 1, (size_t)sz, fp) != sz) { std::fclose(fp); return false; }
        std::fclose(fp); return load_mem(d.d, (int)sz);
    }
#endif
};

#if !defined(AWA_WASM) && !defined(AWA_EMBEDDED)
static bool write_wav(const char* path, const float* pcm, int n) {
    FILE* f = std::fopen(path, "wb"); if (!f) return false;
    uint32_t dsz = (uint32_t)n * 2, rsz = 36 + dsz, sr = SR, br = SR * 2, fmt = 16;
    uint16_t pcm_t = 1, ch = 1, ba = 2, bps = 16;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&rsz, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmt, 4, 1, f); std::fwrite(&pcm_t, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&sr, 4, 1, f); std::fwrite(&br, 4, 1, f); std::fwrite(&ba, 2, 1, f); std::fwrite(&bps, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&dsz, 4, 1, f);
    Vec<int16_t> buf; buf.resize(n);
    for (int i = 0; i < n; i++) { float v = pcm[i]; if (v < -1.0f) v = -1.0f; else if (v > 1.0f) v = 1.0f; buf[i] = (int16_t)(v * 32767.0f); }
    std::fwrite(buf.d, 2, (size_t)n, f); std::fclose(f); return true;
}
#endif

static bool synthesize_pcm(const Model& M, const char* text, Vec<float>& pcm) {
    Vec<int> ids, tones;
    if (!pinyin_to_ids_tones(text, ids, tones)) return false;
    int L = ids.n, D = M.c.D, nl = M.c.el + M.c.dl;

    Vec<float> pros; pros.resize(L * N_PROS);
    compute_prosody_v2(ids.d, tones.d, L, pros.d);

    Vec<float> h, r_buf; h.resize(L * D); r_buf.resize(L * D);
    for (int i = 0; i < L; i++) {
        const float* ai = M.art[ids[i]];
        const float* pi = pros.d + i * N_PROS;
        for (int d = 0; d < D; d++) {
            float s = 0;
            for (int j = 0; j < N_ART; j++) s += ai[j] * M.in_proj[j * D + d];
            for (int j = 0; j < N_PROS; j++) s += pi[j] * M.in_proj[(N_ART + j) * D + d];
            h[i * D + d] = s;
        }
    }
    awa_rms_norm(h.d, L, D);
#ifndef AWA_ONLY_A26
    if (M.c.sep) awa_run_stack(h.d, r_buf.d, L, D, M.eh_act, M.c.ek, 0, M.c.el, nl, M.gb.d, M.edw_T.d, M.ew1_T.d, M.ew2_act.d);
    else
#endif
        awa_run_stack(h.d, r_buf.d, L, D, M.dh_act, M.c.dk, 0, M.c.el, nl, M.gb.d, M.dw_T.d, M.w1_T.d, M.w2_act.d);

    Vec<int> dur; dur.resize(L);
    int T = 0;
    for (int i = 0; i < L; i++) {
        float d0 = M.bd67[ids[i]] + M.durb[0], d1 = M.durb[1];
        for (int d = 0; d < D; d++) { d0 += h[i * D + d] * M.dur_w[d * 2]; d1 += h[i * D + d] * M.dur_w[d * 2 + 1]; }
        for (int j = 0; j < N_PROS; j++) { d0 += pros[i * N_PROS + j] * M.dur_lin[j * 2]; d1 += pros[i * N_PROS + j] * M.dur_lin[j * 2 + 1]; }
        bool on = (ids[i] == 1 || ids[i] == 2 || ids[i] == 4 || ids[i] >= 8 || d1 > 0.0f);
        float c0 = d0 < 0.0f ? 0.0f : (d0 > 6.0f ? 6.0f : d0);
        int di = on ? (int)std::llround(std::expm1(c0)) : 0;
        if (on && di < 1) di = 1;
        dur[i] = di; T += di;
    }
    if (T <= 0) return false;

    Vec<int> ix; ix.resize(T);
    Vec<float> hd, f0_macro, x_r0, x_r1;
    hd.resize(T * D); r_buf.resize(T * D); f0_macro.resize(T); x_r0.resize(T); x_r1.resize(T);
    int cur = 0;
    for (int i = 0; i < L; i++) {
        int di = dur[i]; float log_di = (float)std::log1p((double)di) * 0.25f;
        for (int off = 0; off < di; off++, cur++) {
            ix[cur] = i;
            float rel = ((float)off + 0.5f) / (float)di;
            float edge = (float)(off < di - 1 - off ? off : di - 1 - off);
            if (edge > 8.0f) edge = 8.0f;
            float xp[4] = { rel, 1.0f - rel, log_di, edge * 0.125f };
            x_r0[cur] = rel; x_r1[cur] = 1.0f - rel;
            for (int d = 0; d < D; d++) {
                float s = h[i * D + d];
                for (int k = 0; k < 4; k++) s += xp[k] * M.pos[k * D + d];
                hd[cur * D + d] = s;
            }
        }
    }
    awa_rms_norm(hd.d, T, D);
#ifndef AWA_ONLY_A26
    if (M.c.sep) awa_run_stack(hd.d, r_buf.d, T, D, M.dh_act, M.c.dk, M.c.el, M.c.dl, nl, M.gb.d, M.ddw_T.d, M.dw1_T.d, M.dw2_act.d);
    else
#endif
        awa_run_stack(hd.d, r_buf.d, T, D, M.dh_act, M.c.dk, M.c.el, M.c.dl, nl, M.gb.d, M.dw_T.d, M.w1_T.d, M.w2_act.d);

    // Mandarin 5-level Chao tone Bezier F0 prior (BZNSYP calibrated with tone coarticulation)
    Vec<float> f0_q; f0_q.resize(L * 3);
    for (int i = 0; i < L; i++) {
        const float* p = pros.d + i * N_PROS;
        float t1 = p[1], t2 = p[2], t3 = p[3], t4 = p[4], t5 = p[5];
        float pre_p = p[12], prev_hi = p[13], next_hi = p[14];
        float decl = -0.22f * p[6] - 0.08f * pre_p;
        float qr = 0.25f * p[10];
        float ap0 = M.has_coart_prior ? M.alpha_pros[0] : 1.0f;
        float pr0 = decl + 0.16f * t1 - 0.09f * t2 - 0.05f * t3 + 0.17f * t4 - 0.02f * t5 + 0.068f * prev_hi - 0.018f * next_hi;
        float pr1 = decl + 0.24f * t1 - 0.07f * t2 - 0.19f * t3 + 0.16f * t4 + 0.01f * t5 + 0.044f * prev_hi - 0.028f * next_hi + 0.35f * qr;
        float pr2 = decl + 0.27f * t1 + 0.06f * t2 - 0.27f * t3 + 0.07f * t4 + 0.01f * t5 + 0.025f * prev_hi - 0.027f * next_hi + qr;
        float prs[3] = { ap0 * pr0, ap0 * pr1, ap0 * pr2 };
        for (int k = 0; k < 3; k++) {
            float s = prs[k];
            for (int j = 0; j < N_PROS; j++) s += p[j] * M.f0_lin[j * 3 + k];
            for (int d = 0; d < D; d++) s += h[i * D + d] * M.f0_h[d * 3 + k];
            f0_q[i * 3 + k] = s;
        }
    }
    for (int t = 0; t < T; t++) {
        const float* fq = f0_q.d + ix[t] * 3;
        float r0 = x_r0[t], r1 = x_r1[t];
        f0_macro[t] = r1 * r1 * fq[0] + 2.0f * r0 * r1 * fq[1] + r0 * r0 * fq[2];
    }
    auto softplus_clamp = [](float x) {
        float v = (x > 20.0f) ? x : (float)std::log1p(std::exp((double)x));
        return v < 0.15f ? 0.15f : (v > 5.0f ? 5.0f : v);
    };
    float tf = softplus_clamp(M.f0_tau[0]), tb = softplus_clamp(M.f0_tau[1]);
    float kern[11], ksum = 0;
    for (int k = 0; k < 5; k++) { kern[k] = (float)std::exp(-(double)(5 - k) / (double)tf); ksum += kern[k]; }
    kern[5] = 1.0f; ksum += 1.0f;
    for (int k = 0; k < 5; k++) { kern[6 + k] = (float)std::exp(-(double)(k + 1) / (double)tb); ksum += kern[6 + k]; }
    for (int k = 0; k < 11; k++) kern[k] /= ksum;

    Vec<float> f0; f0.resize(T);
    for (int t = 0; t < T; t++) {
        float sm = 0;
        for (int k = 0; k < 11; k++) { int s = t + k - 5; if ((unsigned)s < (unsigned)T) sm += f0_macro[s] * kern[k]; }
        float fd = 0; for (int d = 0; d < D; d++) fd += hd[t * D + d] * M.f0_d[d];
        f0[t] = sm + fd + M.f0_bias;
    }

    int ch = M.c.ch, cn = M.c.cn;
    pcm.resize(T * HOP);
    Vec<float> spec_h, spec_n; spec_h.resize(T * N_BINS_H); spec_n.resize(T * N_BINS_N);
#ifdef AWA_ONLY_A26
    awa_project_spec_coart(hd.d, ids.d, ix.d, x_r0.d, T, D, ch, cn, M.out_v_T.d, M.out_n_T.d, M.mcep_mean,
                           M.prior_sh64_s.d, M.prior_sh64_e.d, M.prior_sn32.d, M.alpha_prior, M.has_spring_prior,
                           M.Bh64.d, M.Bn32.d, M.hi0, M.hfr, M.ni0, M.nfr, spec_h.d, spec_n.d);
#else
    if (M.has_coart_prior) {
        awa_project_spec_coart(hd.d, ids.d, ix.d, x_r0.d, T, D, ch, cn, M.out_v_T.d, M.out_n_T.d, M.mcep_mean,
                               M.prior_sh64_s.d, M.prior_sh64_e.d, M.prior_sn32.d, M.alpha_prior, M.has_spring_prior,
                               M.Bh64.d, M.Bn32.d, M.hi0, M.hfr, M.ni0, M.nfr, spec_h.d, spec_n.d);
    } else {
        awa_project_spec_mcep(hd.d, ids.d, ix.d, x_r0.d, T, D, ch, cn, M.out_v_T.d, M.out_n_T.d, M.mcep_mean,
                              M.prior_h_s.d, M.prior_h_e.d, M.prior_n.d, M.alpha_prior, M.has_prior,
                              M.Bh.d, M.Bn.d, spec_h.d, spec_n.d);
    }
#endif
    awa_vocode_tier3(f0.d, spec_h.d, spec_n.d, T, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], pcm.d);
    return true;
}

#ifdef AWA_WASM
static Model g_wasm_model;
static float* g_wasm_pcm = nullptr;

extern "C" {
__attribute__((export_name("tts_load")))
int tts_load(const uint8_t* data, int len) {
    std::memset((void*)&g_wasm_model, 0, sizeof(Model));
    bool ok = g_wasm_model.load_mem(data, len);
    if (ok) wasm_mark();
    return ok ? 1 : 0;
}

__attribute__((export_name("tts_synth")))
int tts_synth(const char* text) {
    Vec<float> pcm;
    if (!synthesize_pcm(g_wasm_model, text, pcm)) { g_wasm_pcm = nullptr; return 0; }
    g_wasm_pcm = pcm.d; int n = pcm.n;
    pcm.d = nullptr; pcm.n = pcm.cap = 0;
    return n;
}

__attribute__((export_name("tts_pcm_ptr")))
const float* tts_pcm_ptr() { return g_wasm_pcm; }
}
#else
static bool run_g2p_engine(const char* g2p_bin, const char* g2p_model, const char* text, Vec<char>& out) {
    Vec<char> cmd; auto push_s = [&](const char* s) { while (*s) cmd.push(*s++); };
    push_s("'"); push_s(g2p_bin); push_s("' '"); push_s(g2p_model); push_s("' '");
    for (const char* p = text; *p; p++) { if (*p == '\'') push_s("'\\''"); else cmd.push(*p); }
    push_s("'"); cmd.push('\0');
    FILE* pp = AWA_POPEN(cmd.d, "r"); if (!pp) return false;
    char buf[512]; while (size_t n = std::fread(buf, 1, sizeof(buf), pp)) for (size_t i = 0; i < n; i++) out.push(buf[i]);
    int rc = AWA_PCLOSE(pp);
    while (out.n > 0 && (out[out.n - 1] == '\n' || out[out.n - 1] == '\r')) out.n--;
    out.push('\0');
    return rc == 0 && out.n > 1;
}

int main(int argc, char** argv) {
    const char* g2p_bin = nullptr; const char* g2p_model = nullptr; int a = 1;
    if (argc >= 6 && std::strcmp(argv[1], "--g2p") == 0) { g2p_bin = argv[2]; g2p_model = argv[3]; a = 4; }
    if (argc - a < 3) {
        std::fprintf(stderr, "Usage: %s [--g2p <g2p_bin> <model.zg2u>] <model> <text> <out.wav>\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[a]; const char* reading = argv[a + 1]; const char* wav_path = argv[a + 2];
    Vec<char> g2p_out;
    if (g2p_bin && g2p_model && has_hanzi_or_non_pinyin(reading)) {
        if (!run_g2p_engine(g2p_bin, g2p_model, reading, g2p_out)) { std::fprintf(stderr, "G2P engine failed\n"); return 2; }
        reading = g2p_out.d;
    }
    Model M; if (!M.load(model_path)) { std::fprintf(stderr, "Failed to load model: %s\n", model_path); return 3; }
    Vec<float> pcm; if (!synthesize_pcm(M, reading, pcm)) { std::fprintf(stderr, "Synthesis failed\n"); return 4; }
    if (!write_wav(wav_path, pcm.d, pcm.n)) { std::fprintf(stderr, "Failed to write WAV: %s\n", wav_path); return 5; }
    return 0;
}
#endif
