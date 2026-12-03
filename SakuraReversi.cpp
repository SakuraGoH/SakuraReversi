// ============================================================================
//  SakuraReversi - a single-file Othello/Reversi bot for Botzone
//  ---------------------------------------------------------------------------
//  One .cpp contains:
//    * bitboard rules and a fast alpha-beta / PVS engine
//    * transposition table, killers, history, LMR, ProbCut, exact endgame solver
//    * a learned pattern evaluator loaded from data/models/best.srw
//    * the Botzone Reversi JSON protocol
//    * self-play / random game generators and a gatekeeper match mode
//    * the complete Python training loop, embedded as a string (--extract-tools)
//    * a source patcher (--embed-weights) that bakes a new .srw into this file
//
//  Build (judge):  g++ -O2 -std=c++17 SakuraReversi.cpp -o SakuraReversi
//  Build (local) :  see build.ps1 / build.sh, or MSVC:
//                   cl /O2 /std:c++17 /EHsc /utf-8 SakuraReversi.cpp
//
//  Play mode is the default: read one Botzone JSON object per line, print one
//  {"response":{"x":..,"y":..}} line.  Everything else is a local tool mode.
// ============================================================================

#define _CRT_SECURE_NO_WARNINGS
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sakura {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8  = std::uint8_t;
using i8  = std::int8_t;
using i32 = std::int32_t;

// ---------------------------------------------------------------------------
//  Small bit utilities (portable between MSVC and GCC 7.2)
// ---------------------------------------------------------------------------
#if defined(_MSC_VER)
inline int popcount64(u64 x) { return static_cast<int>(__popcnt64(x)); }
inline int ctz64(u64 x) {
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
}
#else
inline int popcount64(u64 x) { return __builtin_popcountll(x); }
inline int ctz64(u64 x) { return __builtin_ctzll(x); }
#endif

constexpr u64 FULL_BOARD = ~0ULL;
constexpr u64 FILE_A = 0x0101010101010101ULL;  // x == 0
constexpr u64 FILE_H = 0x8080808080808080ULL;  // x == 7
constexpr u64 RANK_1 = 0x00000000000000FFULL;  // y == 0
constexpr u64 RANK_8 = 0xFF00000000000000ULL;  // y == 7
constexpr u64 NOT_A = ~FILE_A;
constexpr u64 NOT_H = ~FILE_H;

inline u64 shN(u64 b)  { return b << 8; }
inline u64 shS(u64 b)  { return b >> 8; }
inline u64 shE(u64 b)  { return (b & NOT_H) << 1; }
inline u64 shW(u64 b)  { return (b & NOT_A) >> 1; }
inline u64 shNE(u64 b) { return (b & NOT_H) << 9; }
inline u64 shNW(u64 b) { return (b & NOT_A) << 7; }
inline u64 shSE(u64 b) { return (b & NOT_H) >> 7; }
inline u64 shSW(u64 b) { return (b & NOT_A) >> 9; }

inline u64 adj8(u64 b) {
    return shN(b) | shS(b) | shE(b) | shW(b) |
           shNE(b) | shNW(b) | shSE(b) | shSW(b);
}

// Bit index = y * 8 + x, with (x,y) = (0,0) at the top-left.
constexpr u64 CORNERS = (1ULL << 0) | (1ULL << 7) |
                        (1ULL << 56) | (1ULL << 63);
constexpr u64 X_SQUARES = (1ULL << 9) | (1ULL << 14) |
                          (1ULL << 49) | (1ULL << 54);
constexpr u64 C_SQUARES = (1ULL << 1) | (1ULL << 6) | (1ULL << 8) | (1ULL << 15) |
                          (1ULL << 48) | (1ULL << 55) | (1ULL << 57) | (1ULL << 62);
constexpr u64 XC_SQUARES = X_SQUARES | C_SQUARES;
constexpr u64 EDGE_MASK = RANK_1 | RANK_8 | FILE_A | FILE_H;

constexpr u64 INIT_BLACK = (1ULL << 28) | (1ULL << 35);  // d5, e4
constexpr u64 INIT_WHITE = (1ULL << 27) | (1ULL << 36);  // d4, e5

// ---------------------------------------------------------------------------
//  Rules
// ---------------------------------------------------------------------------
inline u64 generateMoves(u64 P, u64 O) {
    const u64 empty = ~(P | O);
    u64 m = 0;

#define SAKURA_GEN_DIR(SH)                    \
    do {                                      \
        u64 t_ = SH(P) & O;                   \
        t_ |= SH(t_) & O;                     \
        t_ |= SH(t_) & O;                     \
        t_ |= SH(t_) & O;                     \
        t_ |= SH(t_) & O;                     \
        t_ |= SH(t_) & O;                     \
        m |= SH(t_) & empty;                  \
    } while (0)

    SAKURA_GEN_DIR(shN);
    SAKURA_GEN_DIR(shS);
    SAKURA_GEN_DIR(shE);
    SAKURA_GEN_DIR(shW);
    SAKURA_GEN_DIR(shNE);
    SAKURA_GEN_DIR(shNW);
    SAKURA_GEN_DIR(shSE);
    SAKURA_GEN_DIR(shSW);
#undef SAKURA_GEN_DIR
    return m;
}

inline u64 flipsFor(u64 P, u64 O, u64 move) {
    u64 f = 0;

#define SAKURA_FLIP_DIR(SH)                   \
    do {                                      \
        u64 t_ = SH(move) & O;                \
        u64 c_ = 0;                           \
        while (t_) {                          \
            c_ |= t_;                         \
            t_ = SH(t_) & O;                  \
        }                                     \
        if (SH(c_) & P) f |= c_;              \
    } while (0)

    SAKURA_FLIP_DIR(shN);
    SAKURA_FLIP_DIR(shS);
    SAKURA_FLIP_DIR(shE);
    SAKURA_FLIP_DIR(shW);
    SAKURA_FLIP_DIR(shNE);
    SAKURA_FLIP_DIR(shNW);
    SAKURA_FLIP_DIR(shSE);
    SAKURA_FLIP_DIR(shSW);
#undef SAKURA_FLIP_DIR
    return f;
}

inline int terminalScore(u64 P, u64 O) {
    const int d = popcount64(P) - popcount64(O);
    if (d > 0) return 100000 + d;
    if (d < 0) return -100000 + d;
    return 0;
}

inline u64 stableDiscs(u64 P) {
    // Approximate stable discs: corner-anchored edge runs.  Enough for a
    // cheap stability term and for a guaranteed-win cutoff.
    static const int cr[4] = {0, 0, 7, 7};
    static const int cc[4] = {0, 7, 0, 7};
    static const int dr[4][2] = {{0, 1}, {0, 1}, {0, -1}, {0, -1}};
    static const int dc[4][2] = {{1, 0}, {-1, 0}, {1, 0}, {-1, 0}};
    u64 s = 0;
    for (int k = 0; k < 4; ++k) {
        const int r0 = cr[k], c0 = cc[k];
        const u64 corner = 1ULL << (r0 * 8 + c0);
        if (!(P & corner)) continue;
        s |= corner;
        for (int e = 0; e < 2; ++e) {
            int r = r0, c = c0;
            for (int step = 0; step < 7; ++step) {
                r += dr[k][e];
                c += dc[k][e];
                if (r < 0 || r > 7 || c < 0 || c > 7) break;
                const u64 bit = 1ULL << (r * 8 + c);
                if (!(P & bit)) break;
                s |= bit;
            }
        }
    }
    return s;
}

inline u64 pickNth(u64 b, int k) {
    while (k-- > 0) b &= b - 1;
    return b & (0ULL - b);
}

// ---------------------------------------------------------------------------
//  Learned evaluator
//  Features: 3 rotation/reflection-canonical pattern tables + 10 scalars.
//  The tables are linear in the pattern index (sum of per-occurrence int8
//  weights).  This is deliberately lightweight: ~33k parameters and 10 table
//  lookups per evaluation, which keeps the search fast on the judge's CPU.
// ---------------------------------------------------------------------------
constexpr int N_CORNER = 19683;  // 3^9
constexpr int N_EDGE   = 6561;   // 3^8
constexpr int N_DIAG   = 6561;   // 3^8
constexpr int N_SCALAR = 10;

constexpr int POW3[11] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683, 59049};

struct Feature {
    u32 idx[3];
    i8 sc[N_SCALAR];
};

inline i8 clampI8(int v) {
    if (v < -127) return -127;
    if (v > 127) return 127;
    return static_cast<i8>(v);
}

inline int cellValue(u64 P, u64 O, int bit) {
    const u64 m = 1ULL << bit;
    if (P & m) return 1;
    if (O & m) return 2;
    return 0;
}

inline void computeFeatures(u64 P, u64 O, Feature& f) {
    // ---- corner 3x3, canonical under transpose ----
    {
        static const int r0[4] = {0, 0, 7, 7};
        static const int c0[4] = {0, 7, 0, 7};
        static const int dr[4] = {1, 1, -1, -1};
        static const int dc[4] = {1, -1, 1, -1};
        u32 best = 0xFFFFFFFFu;
        for (int k = 0; k < 4; ++k) {
            u32 a = 0, b = 0;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const int bit = (r0[k] + dr[k] * i) * 8 + (c0[k] + dc[k] * j);
                    const int v = cellValue(P, O, bit);
                    a += static_cast<u32>(v) * POW3[i * 3 + j];
                    b += static_cast<u32>(v) * POW3[j * 3 + i];
                }
            }
            if (a < best) best = a;
            if (b < best) best = b;
        }
        f.idx[0] = best;
    }

    // ---- edge 8, canonical under reversal (corner at either end) ----
    {
        static const int r0[4] = {0, 0, 7, 7};
        static const int c0[4] = {0, 7, 7, 0};
        static const int dr[4] = {0, 1, 0, -1};
        static const int dc[4] = {1, 0, -1, 0};
        u32 best = 0xFFFFFFFFu;
        for (int k = 0; k < 4; ++k) {
            u32 a = 0, b = 0;
            for (int i = 0; i < 8; ++i) {
                const int bit = (r0[k] + dr[k] * i) * 8 + (c0[k] + dc[k] * i);
                const int v = cellValue(P, O, bit);
                a += static_cast<u32>(v) * POW3[i];
                b += static_cast<u32>(v) * POW3[7 - i];
            }
            if (a < best) best = a;
            if (b < best) best = b;
        }
        f.idx[1] = best;
    }

    // ---- main diagonals, canonical under reversal ----
    {
        static const int r0[2] = {0, 0};
        static const int c0[2] = {0, 7};
        static const int dr[2] = {1, 1};
        static const int dc[2] = {1, -1};
        u32 best = 0xFFFFFFFFu;
        for (int k = 0; k < 2; ++k) {
            u32 a = 0, b = 0;
            for (int i = 0; i < 8; ++i) {
                const int bit = (r0[k] + dr[k] * i) * 8 + (c0[k] + dc[k] * i);
                const int v = cellValue(P, O, bit);
                a += static_cast<u32>(v) * POW3[i];
                b += static_cast<u32>(v) * POW3[7 - i];
            }
            if (a < best) best = a;
            if (b < best) best = b;
        }
        f.idx[2] = best;
    }

    const u64 empty = ~(P | O);
    const u64 emptyAdj = adj8(empty);
    const u64 pAdj = adj8(P);
    const u64 oAdj = adj8(O);

    const int myDisc = popcount64(P);
    const int opDisc = popcount64(O);
    const int empties = 64 - myDisc - opDisc;
    const int myMob = popcount64(generateMoves(P, O));
    const int opMob = popcount64(generateMoves(O, P));
    const int myFront = popcount64(emptyAdj & P);
    const int opFront = popcount64(emptyAdj & O);
    const int myStable = popcount64(stableDiscs(P));
    const int opStable = popcount64(stableDiscs(O));
    const int myCorners = popcount64(P & CORNERS);
    const int opCorners = popcount64(O & CORNERS);
    const int myPot = popcount64(oAdj & empty);
    const int opPot = popcount64(pAdj & empty);
    const int myXC = popcount64(P & XC_SQUARES);
    const int opXC = popcount64(O & XC_SQUARES);
    const int myEdge = popcount64(P & EDGE_MASK);
    const int opEdge = popcount64(O & EDGE_MASK);

    f.sc[0] = clampI8((myMob - opMob) * 6);
    f.sc[1] = clampI8((myCorners - opCorners) * 20);
    f.sc[2] = clampI8((opFront - myFront) * 3);
    f.sc[3] = clampI8((myStable - opStable) * 4);
    f.sc[4] = (empties & 1) ? i8(15) : i8(-15);
    f.sc[5] = clampI8((myDisc - opDisc) * 2);
    f.sc[6] = clampI8((opPot - myPot) * 3);
    f.sc[7] = clampI8(28 - empties);
    f.sc[8] = clampI8((opXC - myXC) * 4);
    f.sc[9] = clampI8((myEdge - opEdge) * 2);
}

constexpr int EMB_DIM = 80;

struct Weights {
    std::vector<i8> corner;
    std::vector<i8> edge;
    std::vector<i8> diag;
    i8 scalar[N_SCALAR];
    float sc[3];
    float ss;
    float bias;
    bool loaded;

    // Larger low-rank embedding model ("SRE1"):
    // sum(pattern embeddings) + scalar projection, SiLU, output projection.
    int arch = 0;  // 0 = old linear, 2 = embedding
    std::vector<i8> eC, eE, eD, eS, eO;
    float eSc[3] = {1.0f, 1.0f, 1.0f};
    float eSs = 1.0f, eOs = 1.0f, eBias = 0.0f;

    // Three-phase weights ("SRW2"): opening / midgame / endgame scalar sets.
    // Pattern tables stay shared so the model stays small.
    bool phased = false;
    i8 scalarPhase[3][N_SCALAR]{};
    float ssPhase[3] = {1.0f, 1.0f, 1.0f};
    float biasPhase[3] = {0.0f, 0.0f, 0.0f};

    int phaseIndex(int empties) const {
        if (empties > 40) return 0;
        if (empties > 16) return 1;
        return 2;
    }

    Weights() { initZero(); }

    void initZero() {
        corner.assign(N_CORNER, 0);
        edge.assign(N_EDGE, 0);
        diag.assign(N_DIAG, 0);
        for (int i = 0; i < N_SCALAR; ++i) scalar[i] = 0;
        sc[0] = sc[1] = sc[2] = 1.0f;
        ss = 1.0f;
        bias = 0.0f;
        arch = 0;
        eC.clear(); eE.clear(); eD.clear(); eS.clear(); eO.clear();
        phased = false;
        for (int p = 0; p < 3; ++p) {
            for (int i = 0; i < N_SCALAR; ++i) scalarPhase[p][i] = 0;
            ssPhase[p] = 1.0f;
            biasPhase[p] = 0.0f;
        }
        loaded = true;
    }

    bool validate() const {
        if (arch == 3) {
            return static_cast<int>(corner.size()) == N_CORNER &&
                   static_cast<int>(edge.size()) == N_EDGE &&
                   static_cast<int>(diag.size()) == N_DIAG;
        }
        if (arch == 2) {
            return static_cast<int>(eC.size()) == N_CORNER * EMB_DIM &&
                   static_cast<int>(eE.size()) == N_EDGE * EMB_DIM &&
                   static_cast<int>(eD.size()) == N_DIAG * EMB_DIM &&
                   static_cast<int>(eS.size()) == N_SCALAR * EMB_DIM &&
                   static_cast<int>(eO.size()) == EMB_DIM;
        }
        return static_cast<int>(corner.size()) == N_CORNER &&
               static_cast<int>(edge.size()) == N_EDGE &&
               static_cast<int>(diag.size()) == N_DIAG;
    }
};

constexpr u32 WEIGHT_MAGIC = 0x31575253u;  // "SRW1" little endian
constexpr u32 EMB_MAGIC = 0x31455253u;     // "SRE1" little endian
constexpr u32 PHASE_MAGIC = 0x32575253u;   // "SRW2" little endian
constexpr u32 WEIGHT_VERSION = 1u;

static bool readAll(const std::string& path, std::string& out) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    std::streamoff n = in.tellg();
    if (n < 0) return false;
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0) in.read(&out[0], n);
    return static_cast<bool>(in) || in.eof();
}

static bool loadWeightsBlob(const std::vector<unsigned char>& blob, Weights& w) {
    if (blob.size() < 4 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 12) return false;
    const unsigned char* p = blob.data();
    const unsigned char* end = p + blob.size();

    auto rd32 = [&](u32& v) -> bool {
        if (end - p < 4) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };
    auto rdf = [&](float& v) -> bool {
        if (end - p < 4) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };

    u32 magic = 0, ver = 0, nc = 0, ne = 0, nd = 0, ns = 0;
    if (!rd32(magic) || !rd32(ver) || !rd32(nc) || !rd32(ne) ||
        !rd32(nd) || !rd32(ns)) return false;

    if (magic == EMB_MAGIC) {
        u32 dim = 0;
        if (ver != WEIGHT_VERSION || !rd32(dim) || dim != EMB_DIM) return false;
        if (nc != N_CORNER || ne != N_EDGE || nd != N_DIAG || ns != N_SCALAR) return false;
        float sc0, sc1, sc2, ss, so, bb;
        if (!rdf(sc0) || !rdf(sc1) || !rdf(sc2) ||
            !rdf(ss) || !rdf(so) || !rdf(bb)) return false;
        const size_t need = static_cast<size_t>(nc + ne + nd + ns) * EMB_DIM + EMB_DIM;
        if (static_cast<size_t>(end - p) < need) return false;
        auto take = [&](std::vector<i8>& v, size_t n) {
            v.assign(reinterpret_cast<const i8*>(p),
                     reinterpret_cast<const i8*>(p) + n);
            p += n;
        };
        take(w.eC, static_cast<size_t>(nc) * EMB_DIM);
        take(w.eE, static_cast<size_t>(ne) * EMB_DIM);
        take(w.eD, static_cast<size_t>(nd) * EMB_DIM);
        take(w.eS, static_cast<size_t>(ns) * EMB_DIM);
        take(w.eO, EMB_DIM);
        if (p != end) return false;
        w.eSc[0] = sc0; w.eSc[1] = sc1; w.eSc[2] = sc2;
        w.eSs = ss; w.eOs = so; w.eBias = bb;
        w.arch = 2;
        w.loaded = true;
        return w.validate();
    }

    // "SRW2": shared pattern tables + per-phase scalar block.
    if (magic == PHASE_MAGIC) {
        if (ver != WEIGHT_VERSION) return false;
        if (nc != N_CORNER || ne != N_EDGE || nd != N_DIAG || ns != N_SCALAR) return false;
        float s0, s1, s2;
        if (!rdf(s0) || !rdf(s1) || !rdf(s2)) return false;
        float ss[3], bb[3];
        for (int k = 0; k < 3; ++k) if (!rdf(ss[k])) return false;
        for (int k = 0; k < 3; ++k) if (!rdf(bb[k])) return false;
        const size_t need = static_cast<size_t>(nc + ne + nd + ns * 3);
        if (static_cast<size_t>(end - p) < need) return false;
        auto take1 = [&](std::vector<i8>& v, size_t n) {
            v.assign(reinterpret_cast<const i8*>(p), reinterpret_cast<const i8*>(p) + n);
            p += n;
        };
        take1(w.corner, nc);
        take1(w.edge, ne);
        take1(w.diag, nd);
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < N_SCALAR; ++i) w.scalarPhase[k][i] = static_cast<i8>(*p++);
        if (p != end) return false;
        w.sc[0] = s0; w.sc[1] = s1; w.sc[2] = s2;
        for (int k = 0; k < 3; ++k) { w.ssPhase[k] = ss[k]; w.biasPhase[k] = bb[k]; }
        w.phased = true;
        w.arch = 3;
        w.loaded = true;
        return w.validate();
    }

    if (magic != WEIGHT_MAGIC || ver != WEIGHT_VERSION) return false;
    if (nc != N_CORNER || ne != N_EDGE || nd != N_DIAG || ns != N_SCALAR) return false;

    float s0 = 0, s1 = 0, s2 = 0, ss = 0, bias = 0;
    if (!rdf(s0) || !rdf(s1) || !rdf(s2) || !rdf(ss) || !rdf(bias)) return false;

    const size_t need = static_cast<size_t>(nc) + ne + nd + ns;
    if (static_cast<size_t>(end - p) < need) return false;

    w.corner.assign(reinterpret_cast<const i8*>(p), reinterpret_cast<const i8*>(p) + nc);
    p += nc;
    w.edge.assign(reinterpret_cast<const i8*>(p), reinterpret_cast<const i8*>(p) + ne);
    p += ne;
    w.diag.assign(reinterpret_cast<const i8*>(p), reinterpret_cast<const i8*>(p) + nd);
    p += nd;
    for (int i = 0; i < N_SCALAR; ++i) w.scalar[i] = static_cast<i8>(*p++);
    if (p != end) return false;

    w.sc[0] = s0; w.sc[1] = s1; w.sc[2] = s2;
    w.ss = ss; w.bias = bias;
    w.loaded = true;
    return w.validate();
}

static bool loadWeightsFile(const std::string& path, Weights& w) {
    std::string data;
    if (!readAll(path, data)) return false;
    std::vector<unsigned char> blob(data.begin(), data.end());
    return loadWeightsBlob(blob, w);
}

// Embedded int8 pattern weights (single-file Botzone submission).
static const char* kWeightsBase64 = R"B64(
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
JrROp72WJDev
)B64";

static int b64val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static bool base64Decode(const std::string& s, std::vector<unsigned char>& out) {
    out.clear();
    out.reserve(s.size() * 3 / 4 + 4);
    u32 val = 0; int bits = -8;
    for (unsigned char c : s) {
        if (c == '=') break;
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        int d = b64val(c);
        if (d < 0) return false;
        val = (val << 6) | static_cast<u32>(d);
        bits += 6;
        if (bits >= 0) { out.push_back(static_cast<unsigned char>((val >> bits) & 255)); bits -= 8; }
    }
    return true;
}

static bool loadEmbeddedWeights(Weights& w) {
    std::vector<unsigned char> blob;
    if (!base64Decode(kWeightsBase64, blob)) return false;
    return loadWeightsBlob(blob, w);
}

// Botzone gives every bot a writable data/ directory.  The submitted source
// contains no weight blob; it loads data/models/best.srw at startup.
static std::string defaultWeightsPath() {
    if (const char* env = std::getenv("SAKURA_WEIGHTS")) {
        if (env[0]) return std::string(env);
    }
    const char* probes[] = {
        "data/models/best.srw",
        "models/best.srw",
        "best.srw",
    };
    for (const char* p : probes) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) return std::string(p);
    }
    return std::string();
}

static bool loadDefaultWeights(Weights& w) {
    if (const char* env = std::getenv("SAKURA_WEIGHTS")) {
        if (env[0] && loadWeightsFile(env, w)) return true;
    }
    if (loadEmbeddedWeights(w)) return true;
    std::string path = defaultWeightsPath();
    if (!path.empty() && loadWeightsFile(path, w)) return true;
    std::cerr << "weights not found: embedded/device data\n";
    w.initZero();
    return false;
}

static bool writeWeightsFile(const std::string& path, const Weights& w) {
    std::ofstream out(path.c_str(), std::ios::binary);
    if (!out) return false;
    u32 magic = w.arch == 2 ? EMB_MAGIC : (w.phased ? PHASE_MAGIC : WEIGHT_MAGIC);
    u32 ver = WEIGHT_VERSION;
    u32 nc = N_CORNER, ne = N_EDGE, nd = N_DIAG, ns = N_SCALAR;
    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&ver), 4);
    out.write(reinterpret_cast<const char*>(&nc), 4);
    out.write(reinterpret_cast<const char*>(&ne), 4);
    out.write(reinterpret_cast<const char*>(&nd), 4);
    out.write(reinterpret_cast<const char*>(&ns), 4);
    if (w.phased && w.arch != 2) {
        out.write(reinterpret_cast<const char*>(&w.sc[0]), 4);
        out.write(reinterpret_cast<const char*>(&w.sc[1]), 4);
        out.write(reinterpret_cast<const char*>(&w.sc[2]), 4);
        for (int k = 0; k < 3; ++k)
            out.write(reinterpret_cast<const char*>(&w.ssPhase[k]), 4);
        for (int k = 0; k < 3; ++k)
            out.write(reinterpret_cast<const char*>(&w.biasPhase[k]), 4);
        out.write(reinterpret_cast<const char*>(w.corner.data()), N_CORNER);
        out.write(reinterpret_cast<const char*>(w.edge.data()), N_EDGE);
        out.write(reinterpret_cast<const char*>(w.diag.data()), N_DIAG);
        out.write(reinterpret_cast<const char*>(w.scalarPhase), N_SCALAR * 3);
        return static_cast<bool>(out);
    }
    if (w.arch == 2) {
        u32 dim = EMB_DIM;
        out.write(reinterpret_cast<const char*>(&dim), 4);
        out.write(reinterpret_cast<const char*>(&w.eSc[0]), 4);
        out.write(reinterpret_cast<const char*>(&w.eSc[1]), 4);
        out.write(reinterpret_cast<const char*>(&w.eSc[2]), 4);
        out.write(reinterpret_cast<const char*>(&w.eSs), 4);
        out.write(reinterpret_cast<const char*>(&w.eOs), 4);
        out.write(reinterpret_cast<const char*>(&w.eBias), 4);
        out.write(reinterpret_cast<const char*>(w.eC.data()), w.eC.size());
        out.write(reinterpret_cast<const char*>(w.eE.data()), w.eE.size());
        out.write(reinterpret_cast<const char*>(w.eD.data()), w.eD.size());
        out.write(reinterpret_cast<const char*>(w.eS.data()), w.eS.size());
        out.write(reinterpret_cast<const char*>(w.eO.data()), w.eO.size());
        return static_cast<bool>(out);
    }
    out.write(reinterpret_cast<const char*>(&w.sc[0]), 4);
    out.write(reinterpret_cast<const char*>(&w.sc[1]), 4);
    out.write(reinterpret_cast<const char*>(&w.sc[2]), 4);
    out.write(reinterpret_cast<const char*>(&w.ss), 4);
    out.write(reinterpret_cast<const char*>(&w.bias), 4);
    out.write(reinterpret_cast<const char*>(w.corner.data()), N_CORNER);
    out.write(reinterpret_cast<const char*>(w.edge.data()), N_EDGE);
    out.write(reinterpret_cast<const char*>(w.diag.data()), N_DIAG);
    out.write(reinterpret_cast<const char*>(w.scalar), N_SCALAR);
    return static_cast<bool>(out);
}

// ---------------------------------------------------------------------------
//  Evaluation and search
// ---------------------------------------------------------------------------
constexpr int INF = 1000000000;
constexpr int WIN_SCORE = 100000;
constexpr int MAX_PLY = 128;
constexpr int EXACT_LEAF_EMPTIES = 8;   // exact solve when <= this at a leaf
constexpr int EXACT_ROOT_EMPTIES = 12;  // exact solve at the root

inline float fastSilu(float x) {
    static float tab[1025];
    static bool ready = false;
    if (!ready) {
        for (int i = 0; i <= 1024; ++i) {
            float v = -8.0f + 16.0f * i / 1024.0f;
            tab[i] = v / (1.0f + std::exp(-v));
        }
        ready = true;
    }
    if (x <= -8.0f) return 0.0f;
    if (x >= 8.0f) return x;
    float t = (x + 8.0f) * 64.0f;
    int i = static_cast<int>(t);
    float f = t - i;
    return tab[i] * (1.0f - f) + tab[i + 1] * f;
}

inline int evaluate(const Weights& w, u64 P, u64 O) {
    Feature f;
    computeFeatures(P, O, f);
    if (w.arch == 2) {
        float h[EMB_DIM];
        for (int k = 0; k < EMB_DIM; ++k) {
            h[k] = static_cast<float>(w.eC[f.idx[0] * EMB_DIM + k]) * w.eSc[0] +
                   static_cast<float>(w.eE[f.idx[1] * EMB_DIM + k]) * w.eSc[1] +
                   static_cast<float>(w.eD[f.idx[2] * EMB_DIM + k]) * w.eSc[2];
        }
        for (int i = 0; i < N_SCALAR; ++i) {
            float x = static_cast<float>(f.sc[i]) * (1.0f / 32.0f) * w.eSs;
            const int base = i * EMB_DIM;
            for (int k = 0; k < EMB_DIM; ++k)
                h[k] += static_cast<float>(w.eS[base + k]) * x;
        }
        float s = w.eBias;
        for (int k = 0; k < EMB_DIM; ++k)
            s += static_cast<float>(w.eO[k]) * w.eOs * fastSilu(h[k]);
        int v = static_cast<int>(std::lrint(s * 1000.0f));
        if (v > 60000) v = 60000;
        if (v < -60000) v = -60000;
        return v;
    }
    float s = w.bias;
    s += static_cast<float>(w.corner[f.idx[0]]) * w.sc[0];
    s += static_cast<float>(w.edge[f.idx[1]]) * w.sc[1];
    s += static_cast<float>(w.diag[f.idx[2]]) * w.sc[2];
    int acc = 0;
    if (w.phased) {
        const int ph = w.phaseIndex(64 - popcount64(P | O));
        const i8* wts = w.scalarPhase[ph];
        for (int i = 0; i < N_SCALAR; ++i) acc += static_cast<int>(wts[i]) * static_cast<int>(f.sc[i]);
        s += (static_cast<float>(acc) * (1.0f / 32.0f)) * w.ssPhase[ph] + w.biasPhase[ph];
    } else {
        for (int i = 0; i < N_SCALAR; ++i) acc += static_cast<int>(w.scalar[i]) * static_cast<int>(f.sc[i]);
        s += (static_cast<float>(acc) * (1.0f / 32.0f)) * w.ss;
    }
    int v = static_cast<int>(std::lrint(s * 1000.0f));
    if (v > 60000) v = 60000;
    if (v < -60000) v = -60000;
    return v;
}

inline u64 hashPosition(u64 P, u64 O) {
    u64 h = P * 0x9E3779B97F4A7C15ULL + O * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return h;
}

struct TTEntry {
    u32 key;
    i32 value;
    i8 depth;
    u8 flag;   // 0 exact, 1 lower, 2 upper
    u8 move;   // 64 = none
    u8 age;
    u8 pad[3];
};

static_assert(sizeof(TTEntry) == 16, "TT entry should stay compact");

class TransTable {
public:
    TransTable() : mask_(0) {}
    void init(int bits) {
        size_t n = size_t(1) << bits;
        table_.assign(n, TTEntry());
        for (auto& e : table_) { e.key = 0; e.value = 0; e.depth = -1; e.flag = 0; e.move = 64; e.age = 0; }
        mask_ = n - 1;
    }
    void clear() {
        for (auto& e : table_) { e.key = 0; e.value = 0; e.depth = -1; e.flag = 0; e.move = 64; e.age = 0; }
    }
    TTEntry& slot(u64 h) { return table_[size_t(h) & mask_]; }
    bool probe(u64 h, int depth, int alpha, int beta, int& value, int& move) {
        TTEntry& e = slot(h);
        if (e.key != static_cast<u32>(h >> 32)) return false;
        move = e.move;
        if (e.depth >= depth) {
            if (e.flag == 0) { value = e.value; return true; }
            if (e.flag == 1 && e.value >= beta) { value = e.value; return true; }
            if (e.flag == 2 && e.value <= alpha) { value = e.value; return true; }
        }
        return false;
    }
    void store(u64 h, int depth, int value, int flag, int move, u8 age) {
        TTEntry& e = slot(h);
        const u32 k = static_cast<u32>(h >> 32);
        if (e.key == k || depth >= e.depth || e.age != age) {
            e.key = k;
            e.value = value;
            e.depth = static_cast<i8>(depth > 127 ? 127 : depth);
            e.flag = static_cast<u8>(flag);
            e.move = static_cast<u8>(move);
            e.age = age;
        }
    }
private:
    std::vector<TTEntry> table_;
    size_t mask_;
};

struct SearchTimeout {};

// 8-way board symmetries: identity, mirror, transpose, anti-transpose.
static inline u64 mirrorBoard(u64 b) {
    return ((b & 0x0101010101010101ULL) << 7) | ((b & 0x0202020202020202ULL) << 5) |
           ((b & 0x0404040404040404ULL) << 3) | ((b & 0x0808080808080808ULL) << 1) |
           ((b & 0x1010101010101010ULL) >> 1) | ((b & 0x2020202020202020ULL) >> 3) |
           ((b & 0x4040404040404040ULL) >> 5) | ((b & 0x8080808080808080ULL) >> 7);
}

static u64 transposeBoard(u64 b) {
    u64 t = 0;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            if (b & (1ULL << (y * 8 + x))) t |= 1ULL << (x * 8 + y);
    return t;
}

static inline u64 canonBoard(u64 b) {
    u64 best = b, c = mirrorBoard(b);
    if (c < best) best = c;
    c = transposeBoard(b);
    if (c < best) best = c;
    c = transposeBoard(mirrorBoard(b));
    if (c < best) best = c;
    return best;
}

// Exact 8-way equivalence between two *ordered* (side-to-move, opponent) pairs.
static bool symEquivalent(u64 P1, u64 O1, u64 P2, u64 O2) {
    u64 cands[8][2] = {
        {P1, O1}, {mirrorBoard(P1), mirrorBoard(O1)},
        {transposeBoard(P1), transposeBoard(O1)},
        {transposeBoard(mirrorBoard(P1)), transposeBoard(mirrorBoard(O1))},
        {O1, P1}, {mirrorBoard(O1), mirrorBoard(P1)},
        {transposeBoard(O1), transposeBoard(P1)},
        {transposeBoard(mirrorBoard(O1)), transposeBoard(mirrorBoard(P1))}};
    for (auto& c : cands) if (c[0] == P2 && c[1] == O2) return true;
    return false;
}

struct AnalyzedMove {
    int move;
    int score;
};

class Engine {
public:
    Engine() : w_(nullptr), nodes_(0), age_(0), bestMove_(64), bestScore_(0), completedDepth_(0) {
        tt_.init(21);  // ~40 MB
        if (const char* s = std::getenv("SAKURA_DEPTH")) {
            int d = std::atoi(s);
            if (d > 0 && d <= 60) fixedDepth_ = d;
        }
        clearHeuristics();
    }

    void setWeights(const Weights* w) { w_ = w; }
    void setTime(int ms) {
        timeMs_ = ms;
    }
    void setParity(bool on) { parity_ = on; }
    void setProbCut(bool on) { probCut_ = on; }
    void setLMR(bool on) { lmr_ = on; }
    void setSymmetryMerge(bool on) { symMerge_ = on; }
    void setAdaptiveTime(bool on) { adaptiveTime_ = on; }
    u64 nodes() const { return nodes_; }
    int bestMove() const { return bestMove_; }
    int bestScore() const { return bestScore_; }
    int completedDepth() const { return completedDepth_; }

    void clearHeuristics() {
        std::memset(history_, 0, sizeof(history_));
        std::memset(killers_, 64, sizeof(killers_));
        std::memset(prevScore_, 0, sizeof(prevScore_));
        for (int i = 0; i < 64; ++i) prevScore_[i] = -INF;
    }

    // Returns a move 0..63, or 64 if the side to move must pass.
    int think(u64 P, u64 O, int maxDepth = 60) {
        if (!w_) return 64;
        ++age_;
        nodes_ = 0;
        bestMove_ = 64;
        bestScore_ = 0;
        completedDepth_ = 0;
        stop_ = false;
        const bool fixed = fixedDepth_ > 0;
        // Adaptive time: flat eval is cheap to search, so most positions get a
        // shorter budget while the root move count is small, and tactical /
        // high-branching positions get the full one.  Bounded by timeMs_.
        int scaled = timeMs_;
        if (adaptiveTime_ && !fixed) {
            const int n = popcount64(generateMoves(P, O));
            const int empties0 = 64 - popcount64(P | O);
            double f = 0.55 + 0.06 * n;
            if (empties0 < 24) f += 0.25;
            if (f < 0.55) f = 0.55;
            if (f > 1.0) f = 1.0;
            scaled = static_cast<int>(timeMs_ * f);
            if (scaled < 5) scaled = 5;
        }
        const int budget = fixed ? 24 * 3600 * 1000
                                 : (scaled > 100 ? (scaled - 15) : scaled);
        deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(budget);
        for (int i = 0; i < 64; ++i) prevScore_[i] = -INF;

        u64 moves = generateMoves(P, O);
        if (!moves) return 64;

        const int empties = 64 - popcount64(P | O);
        // Solving 11-12 empties exactly can take tens/hundreds of ms.  Only do
        // it when the caller gave us a real budget; low-time self-play should
        // stay near its per-move target.
        const bool allowExactRoot = (empties <= 8) ||
            (empties <= EXACT_ROOT_EMPTIES && (fixed || timeMs_ >= 250));
        if (allowExactRoot) {
            int alpha = -INF, beta = INF;
            int bm = 64;
            solveRoot(P, O, alpha, beta, bm);
            if (bm != 64) {
                bestMove_ = bm;
                bestScore_ = 0;
                completedDepth_ = empties;
            }
            return bestMove_;
        }

        int firstMove = 64;
        {
            MoveList ml;
            orderMoves(P, O, 3, 0, 64, ml);
            if (ml.n > 0) firstMove = ml.m[0];
        }
        bestMove_ = firstMove;

        const int maxD = std::min(fixed ? fixedDepth_ : maxDepth, empties);
        const auto thinkStart = std::chrono::steady_clock::now();
        int lastDepthMs = 0;
        for (int depth = 1; depth <= maxD; ++depth) {
            if (!fixed && depth > 1 && lastDepthMs > 0) {
                const auto now = std::chrono::steady_clock::now();
                const long elapsed = static_cast<long>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - thinkStart).count());
                if (elapsed + lastDepthMs * 5 / 4 > timeMs_) break;
            }
            const auto depthStart = std::chrono::steady_clock::now();
            int alpha = -INF, beta = INF;
            if (completedDepth_ > 0) {
                int prev = bestScore_;
                int delta = 180;
                while (true) {
                    alpha = std::max(-INF, prev - delta);
                    beta = std::min(INF, prev + delta);
                    try {
                        int bm = bestMove_;
                        int v = rootSearch(P, O, depth, alpha, beta, bm);
                        if (v <= alpha && alpha > -INF) { delta *= 4; continue; }
                        if (v >= beta && beta < INF) { delta *= 4; continue; }
                        bestScore_ = v;
                        bestMove_ = bm;
                        completedDepth_ = depth;
                        break;
                    } catch (SearchTimeout&) {
                        stop_ = true;
                        break;
                    }
                }
            } else {
                try {
                    int bm = bestMove_;
                    int v = rootSearch(P, O, depth, alpha, beta, bm);
                    bestScore_ = v;
                    bestMove_ = bm;
                    completedDepth_ = depth;
                } catch (SearchTimeout&) {
                    stop_ = true;
                }
            }
            if (stop_) break;
            lastDepthMs = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - depthStart).count());
            if (bestScore_ > WIN_SCORE - 1000 || bestScore_ < -WIN_SCORE + 1000) break;
        }
        if (bestMove_ == 64) bestMove_ = firstMove;
        return bestMove_;
    }

    // Per-legal-move root scores for the local GUI's win-rate curve.  Each
    // move gets its own full-window search so the returned scores are not
    // alpha-beta bounds.  The budget is for the whole position.
    void analyze(u64 P, u64 O, int depth, int timeMs,
                 std::vector<AnalyzedMove>& out, bool& complete);

private:
    struct MoveList {
        u8 m[64];
        int score[64];
        int n;
        MoveList() : n(0) {}
    };

    const Weights* w_;
    TransTable tt_;
    std::chrono::steady_clock::time_point deadline_;
    int timeMs_ = 800;
    int fixedDepth_ = 0;  // SAKURA_DEPTH > 0: ignore wall clock, search exactly this depth
    bool parity_ = false; // endgame odd-region ordering: measured negative
    bool probCut_ = true;
    bool lmr_ = true;
    bool symMerge_ = true;   // fold 8-way symmetric moves at the root
    bool adaptiveTime_ = true;  // spend more time on complex positions
    u64 nodes_;
    u8 age_;
    int bestMove_;
    int bestScore_;
    int completedDepth_;
    bool stop_;
    int history_[64];
    u8 killers_[MAX_PLY][2];
    int prevScore_[64];

    void checkTime() {
        if ((nodes_ & 1023) == 0) {
            if (std::chrono::steady_clock::now() >= deadline_) throw SearchTimeout();
        }
    }

    int moveScore(u64 P, u64 O, u64 m, int depth, int ply, int ttMove) {
        const int bit = ctz64(m);
        if (bit == ttMove) return 2000000000;
        int s = 0;
        if (m & CORNERS) s += 1000000;
        if (m & XC_SQUARES) {
            // Penalize playing next to an empty corner.
            static const int cr[4] = {0, 0, 7, 7};
            static const int cc[4] = {0, 7, 0, 7};
            for (int k = 0; k < 4; ++k) {
                const int cb = cr[k] * 8 + cc[k];
                if (!((P | O) & (1ULL << cb))) {
                    const int dr = (bit / 8) - cr[k];
                    const int dc = (bit % 8) - cc[k];
                    if (dr >= -1 && dr <= 1 && dc >= -1 && dc <= 1) {
                        s -= 60000;
                        break;
                    }
                }
            }
        }
        if (killers_[ply][0] == bit) s += 50000;
        else if (killers_[ply][1] == bit) s += 30000;
        s += history_[bit] >> 5;

        if (depth >= 4) {
            const u64 f = flipsFor(P, O, m);
            const u64 nP = P | m | f;
            const u64 nO = O & ~f;
            const int oppMob = popcount64(generateMoves(nO, nP));
            const int myMob = popcount64(generateMoves(nP, nO));
            s -= oppMob * 700;
            s += myMob * 30;
        }
        return s;
    }

    static int regionParityBonus(u64 P, u64 O, u64 move) {
        const u64 empty = ~(P | O);
        u64 region = move;
        u64 frontier = move;
        while (frontier) {
            u64 nx = ((frontier & ~FILE_H) << 1) | ((frontier & ~FILE_A) >> 1) |
                     (frontier << 8) | (frontier >> 8);
            nx &= empty & ~region;
            region |= nx;
            frontier = nx;
        }
        return (popcount64(region) & 1) ? 1800 : 0;
    }

    void orderMoves(u64 P, u64 O, int depth, int ply, int ttMove, MoveList& ml) {
        ml.n = 0;
        u64 moves = generateMoves(P, O);
        while (moves) {
            const u64 m = moves & (0ULL - moves);
            moves ^= m;
            const int bit = ctz64(m);
            ml.m[ml.n] = static_cast<u8>(bit);
            ml.score[ml.n] = moveScore(P, O, m, depth, ply, ttMove);
            if (parity_ && 64 - popcount64(P | O) <= 16)
                ml.score[ml.n] += regionParityBonus(P, O, m);
            ++ml.n;
        }
        // insertion sort: n <= 64, and most lists are already nearly ordered
        for (int i = 1; i < ml.n; ++i) {
            const u8 mv = ml.m[i];
            const int sv = ml.score[i];
            int j = i - 1;
            while (j >= 0 && ml.score[j] < sv) {
                ml.m[j + 1] = ml.m[j];
                ml.score[j + 1] = ml.score[j];
                --j;
            }
            ml.m[j + 1] = mv;
            ml.score[j + 1] = sv;
        }
    }

    int negamax(u64 P, u64 O, int alpha, int beta, int depth, int ply, bool passed) {
        ++nodes_;
        checkTime();

        const int empties = 64 - popcount64(P | O);
        if (empties == 0) return terminalScore(P, O);
        if (empties <= EXACT_LEAF_EMPTIES) return solve(P, O, alpha, beta, ply);
        if (depth <= 0) {
            // A leaf can still be a pass position.  Do not evaluate it from the
            // wrong side of the board.
            if (!generateMoves(P, O)) {
                if (passed) return terminalScore(P, O);
                return -negamax(O, P, -beta, -alpha, 0, ply + 1, true);
            }
            return evaluate(*w_, P, O);
        }

        const u64 h = hashPosition(P, O);
        int ttMove = 64, ttValue = 0;
        if (tt_.probe(h, depth, alpha, beta, ttValue, ttMove)) return ttValue;

        u64 moves = generateMoves(P, O);
        if (!moves) {
            if (passed) return terminalScore(P, O);
            return -negamax(O, P, -beta, -alpha, depth, ply + 1, true);
        }

        const int alphaOrig = alpha;
        MoveList ml;
        orderMoves(P, O, depth, ply, ttMove, ml);

        // ProbCut: a shallow null-window search must not fail high.
        if (probCut_ && depth >= 6 && ml.n >= 2) {
            const int pcDepth = depth - 4;
            const int pcBeta = beta + 120;
            for (int i = 0; i < ml.n && i < 4; ++i) {
                const u64 m = 1ULL << ml.m[i];
                if (m & CORNERS) continue;
                const u64 f = flipsFor(P, O, m);
                const u64 nP = P | m | f;
                const u64 nO = O & ~f;
                const int v = -negamax(nO, nP, -pcBeta, -pcBeta + 1, pcDepth, ply + 1, false);
                if (v >= pcBeta) return v;
            }
        }

        int best = -INF;
        int bestMove = ml.n > 0 ? ml.m[0] : 64;
        for (int i = 0; i < ml.n; ++i) {
            const u64 m = 1ULL << ml.m[i];
            const u64 f = flipsFor(P, O, m);
            const u64 nP = P | m | f;
            const u64 nO = O & ~f;
            const int bit = ml.m[i];
            int v;
            if (i == 0) {
                v = -negamax(nO, nP, -beta, -alpha, depth - 1, ply + 1, false);
            } else {
                int reduction = 0;
                if (lmr_ && depth >= 3 && i >= 4 && !(m & CORNERS) && !(m & XC_SQUARES)) {
                    reduction = 1;
                    if (depth >= 8 && i >= 10) reduction = 2;
                }
                v = -negamax(nO, nP, -alpha - 1, -alpha, depth - 1 - reduction, ply + 1, false);
                if (v > alpha && reduction > 0) {
                    v = -negamax(nO, nP, -alpha - 1, -alpha, depth - 1, ply + 1, false);
                }
                if (v > alpha && v < beta) {
                    v = -negamax(nO, nP, -beta, -alpha, depth - 1, ply + 1, false);
                }
            }
            if (v > best) {
                best = v;
                bestMove = bit;
            }
            if (v > alpha) alpha = v;
            if (alpha >= beta) {
                if (killers_[ply][0] != bit) {
                    killers_[ply][1] = killers_[ply][0];
                    killers_[ply][0] = static_cast<u8>(bit);
                }
                history_[bit] += depth * depth;
                if (history_[bit] > (1 << 24)) {
                    for (int k = 0; k < 64; ++k) history_[k] >>= 1;
                }
                break;
            }
        }

        const int flag = best <= alphaOrig ? 2 : (best >= beta ? 1 : 0);
        tt_.store(h, depth, best, flag, bestMove, age_);
        return best;
    }

    int solve(u64 P, u64 O, int alpha, int beta, int ply) {
        ++nodes_;
        checkTime();
        const int empties = 64 - popcount64(P | O);
        if (empties == 0) return terminalScore(P, O);

        const u64 h = hashPosition(P, O);
        int ttMove = 64, ttValue = 0;
        if (tt_.probe(h, 127, alpha, beta, ttValue, ttMove)) return ttValue;

        u64 moves = generateMoves(P, O);
        if (!moves) {
            if (!generateMoves(O, P)) return terminalScore(P, O);
            return -solve(O, P, -beta, -alpha, ply + 1);
        }

        MoveList ml;
        orderMoves(P, O, 6, ply, ttMove, ml);
        const int alphaOrig = alpha;
        int best = -INF;
        int bestMove = ml.n > 0 ? ml.m[0] : 64;
        for (int i = 0; i < ml.n; ++i) {
            const u64 m = 1ULL << ml.m[i];
            const u64 f = flipsFor(P, O, m);
            const u64 nP = P | m | f;
            const u64 nO = O & ~f;
            const int v = -solve(nO, nP, -beta, -alpha, ply + 1);
            if (v > best) { best = v; bestMove = ml.m[i]; }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        const int flag = best <= alphaOrig ? 2 : (best >= beta ? 1 : 0);
        tt_.store(h, 127, best, flag, bestMove, age_);
        return best;
    }

    int solveRoot(u64 P, u64 O, int alpha, int beta, int& bestMove) {
        MoveList ml;
        orderMoves(P, O, 6, 0, 64, ml);
        int best = -INF;
        if (ml.n > 0) bestMove = ml.m[0];
        for (int i = 0; i < ml.n; ++i) {
            const u64 m = 1ULL << ml.m[i];
            const u64 f = flipsFor(P, O, m);
            const u64 nP = P | m | f;
            const u64 nO = O & ~f;
            int v;
            try {
                v = -solve(nO, nP, -beta, -alpha, 1);
            } catch (SearchTimeout&) {
                // Keep the best move found so far; the caller only needs a legal
                // move before the judge's hard deadline.
                break;
            }
            if (v > best) {
                best = v;
                bestMove = ml.m[i];
            }
            if (v > alpha) alpha = v;
        }
        return best;
    }

    int rootSearch(u64 P, u64 O, int depth, int alpha, int beta, int& bestMove) {
        MoveList ml;
        orderMoves(P, O, depth, 0, 64, ml);
        // Put the previous iteration's best moves first.
        for (int i = 0; i < ml.n; ++i) {
            const int bit = ml.m[i];
            if (prevScore_[bit] != -INF) ml.score[i] += prevScore_[bit] * 16;
        }
        for (int i = 1; i < ml.n; ++i) {
            const u8 mv = ml.m[i];
            const int sv = ml.score[i];
            int j = i - 1;
            while (j >= 0 && ml.score[j] < sv) {
                ml.m[j + 1] = ml.m[j];
                ml.score[j + 1] = ml.score[j];
                --j;
            }
            ml.m[j + 1] = mv;
            ml.score[j + 1] = sv;
        }

        int best = -INF;
        int alphaOrig = alpha;
        for (int i = 0; i < ml.n; ++i) {
            if (symMerge_ && prevScore_[ml.m[i]] == -INF) {
                // Fold moves whose resulting position is symmetric to one
                // already searched this iteration.
                const u64 mi = 1ULL << ml.m[i];
                const u64 fi = flipsFor(P, O, mi);
                const u64 nPi = P | mi | fi;
                const u64 nOi = O & ~fi;
                bool dup = false;
                for (int k = 0; k < i && !dup; ++k) {
                    const u64 f2 = flipsFor(P, O, 1ULL << ml.m[k]);
                    if (f2 == fi) { dup = true; continue; }
                    const u64 nPk = P | (1ULL << ml.m[k]) | f2;
                    const u64 nOk = O & ~f2;
                    if (symEquivalent(nPk, nOk, nPi, nOi)) dup = true;
                }
                if (dup) continue;
            }
            const u64 m = 1ULL << ml.m[i];
            const u64 f = flipsFor(P, O, m);
            const u64 nP = P | m | f;
            const u64 nO = O & ~f;
            int v;
            if (i == 0) {
                v = -negamax(nO, nP, -beta, -alpha, depth - 1, 1, false);
            } else {
                v = -negamax(nO, nP, -alpha - 1, -alpha, depth - 1, 1, false);
                if (v > alpha && v < beta) {
                    v = -negamax(nO, nP, -beta, -alpha, depth - 1, 1, false);
                }
            }
            prevScore_[ml.m[i]] = v;
            if (v > best) {
                best = v;
                bestMove = ml.m[i];
            }
            if (v > alpha) alpha = v;
            if (alpha >= beta) break;
        }
        (void)alphaOrig;
        return best;
    }
};

void Engine::analyze(u64 P, u64 O, int depth, int timeMs,
                     std::vector<AnalyzedMove>& out, bool& complete) {
    out.clear();
    complete = true;
    if (!w_) return;
    if (depth < 1) depth = 1;

    nodes_ = 0;
    stop_ = false;
    ++age_;
    clearHeuristics();
    deadline_ = std::chrono::steady_clock::now() +
                std::chrono::milliseconds(std::max(50, timeMs));

    const u64 moves = generateMoves(P, O);
    if (!moves) return;

    MoveList ml;
    orderMoves(P, O, depth, 0, 64, ml);
    for (int i = 0; i < ml.n; ++i) {
        const u64 m = 1ULL << ml.m[i];
        const u64 f = flipsFor(P, O, m);
        const u64 nP = P | m | f;
        const u64 nO = O & ~f;
        try {
            const int v = -negamax(nO, nP, -INF, INF, depth - 1, 1, false);
            out.push_back({static_cast<int>(ml.m[i]), v});
        } catch (SearchTimeout&) {
            complete = false;
            break;
        }
    }
}

// ---------------------------------------------------------------------------
//  Game helpers, protocol, data generation, match mode, CLI tools
// ---------------------------------------------------------------------------
struct JMove {
    int x;
    int y;
};

static bool applyColorMove(u64& black, u64& white, bool isBlack, int x, int y) {
    if (x < 0 || x > 7 || y < 0 || y > 7) return false;
    u64 P = isBlack ? black : white;
    u64 O = isBlack ? white : black;
    const u64 m = 1ULL << (y * 8 + x);
    if ((P | O) & m) return false;
    const u64 f = flipsFor(P, O, m);
    if (!f) return false;
    if (isBlack) {
        black = P | m | f;
        white = O & ~f;
    } else {
        white = P | m | f;
        black = O & ~f;
    }
    return true;
}

static int jsonIntField(const std::string& obj, const char* key, int defVal) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t k = obj.find(pat);
    if (k == std::string::npos) return defVal;
    size_t c = obj.find(':', k + pat.size());
    if (c == std::string::npos) return defVal;
    const char* p = obj.c_str() + c + 1;
    while (*p && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
    char* endp = nullptr;
    long v = std::strtol(p, &endp, 10);
    if (endp == p) return defVal;
    return static_cast<int>(v);
}

static bool parseJsonArray(const std::string& line, const char* key, std::vector<JMove>& out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t k = line.find(pat);
    if (k == std::string::npos) return false;
    size_t lb = line.find('[', k + pat.size());
    if (lb == std::string::npos) return false;
    size_t p = lb + 1;
    while (p < line.size()) {
        size_t rb = line.find(']', p);
        size_t q = line.find('{', p);
        if (q == std::string::npos) break;
        if (rb != std::string::npos && rb < q) break;
        size_t qe = line.find('}', q);
        if (qe == std::string::npos) break;
        JMove m;
        m.x = jsonIntField(line.substr(q, qe - q + 1), "x", -1);
        m.y = jsonIntField(line.substr(q, qe - q + 1), "y", -1);
        out.push_back(m);
        p = qe + 1;
    }
    return true;
}

static int openingBookMove(u64 P, u64 O, int empties) {
    // Tiny book: only the first black move.  The four initial moves are
    // symmetric, so a fixed c4 removes opening eval noise for free.
    if (empties == 60) {
        const int bit = 3 * 8 + 2;  // c4
        if (generateMoves(P, O) & (1ULL << bit)) return bit;
    }
    return -1;
}

static int playProtocol() {
    Weights w;
    loadDefaultWeights(w);
    int ms = 830;
    if (const char* env = std::getenv("SAKURA_TIME_MS")) {
        int v = std::atoi(env);
        if (v > 50) ms = std::min(v, 900);  // never risk the 1s Botzone limit
    }
    Engine engine;
    engine.setWeights(&w);
    engine.setTime(ms);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::vector<JMove> req, resp;
        if (!parseJsonArray(line, "requests", req)) {
            std::cout << "{\"response\":{\"x\":-1,\"y\":-1}}" << std::endl;
            continue;
        }
        parseJsonArray(line, "responses", resp);

        const bool myBlack = (req[0].x < 0);
        u64 black = INIT_BLACK, white = INIT_WHITE;
        applyColorMove(black, white, !myBlack, req[0].x, req[0].y);

        const size_t turnID = resp.size();
        for (size_t i = 0; i < turnID; ++i) {
            applyColorMove(black, white, myBlack, resp[i].x, resp[i].y);
            if (i + 1 < req.size()) {
                applyColorMove(black, white, !myBlack, req[i + 1].x, req[i + 1].y);
            }
        }

        if (turnID == 0) engine.clearHeuristics();

        const u64 P = myBlack ? black : white;
        const u64 O = myBlack ? white : black;
        int mv = openingBookMove(P, O, 64 - popcount64(P | O));
        if (mv < 0) mv = engine.think(P, O);
        const u64 legalNow = generateMoves(P, O);
        if (mv == 64 || !(legalNow & (1ULL << mv))) {
            // Emergency fallback: never pass while a legal move exists.
            mv = legalNow ? ctz64(legalNow) : 64;
        }
        int ox = -1, oy = -1;
        if (mv != 64) {
            ox = mv % 8;
            oy = mv / 8;
        }
        std::cout << "{\"response\":{\"x\":" << ox << ",\"y\":" << oy << "}}" << std::endl;
    }
    return 0;
}

// Analysis protocol used by the local GUI.  It accepts the same
// requests/responses history as playProtocol, but the history is built from
// the side-to-move's perspective, and it returns a score for every legal move.
static int analyzeProtocol() {
    Weights w;
    loadDefaultWeights(w);
    int ms = 300;
    int depth = 6;
    if (const char* env = std::getenv("SAKURA_ANALYZE_MS")) {
        int v = std::atoi(env);
        if (v >= 50 && v <= 5000) ms = v;
    }
    if (const char* env = std::getenv("SAKURA_ANALYZE_DEPTH")) {
        int v = std::atoi(env);
        if (v >= 1 && v <= 12) depth = v;
    }
    Engine engine;
    engine.setWeights(&w);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::vector<JMove> req, resp;
        if (!parseJsonArray(line, "requests", req) || req.empty()) {
            std::cout << "{\"error\":\"bad requests\"}" << std::endl;
            continue;
        }
        parseJsonArray(line, "responses", resp);

        const bool sideBlack = (req[0].x < 0);
        u64 black = INIT_BLACK, white = INIT_WHITE;
        applyColorMove(black, white, !sideBlack, req[0].x, req[0].y);
        const size_t turnID = resp.size();
        for (size_t i = 0; i < turnID; ++i) {
            applyColorMove(black, white, sideBlack, resp[i].x, resp[i].y);
            if (i + 1 < req.size()) {
                applyColorMove(black, white, !sideBlack, req[i + 1].x, req[i + 1].y);
            }
        }

        const u64 P = sideBlack ? black : white;
        const u64 O = sideBlack ? white : black;
        std::vector<AnalyzedMove> moves;
        bool complete = true;
        engine.analyze(P, O, depth, ms, moves, complete);

        std::cout << "{\"side\":\"" << (sideBlack ? "black" : "white")
                  << "\",\"depth\":" << depth
                  << ",\"complete\":" << (complete ? "true" : "false")
                  << ",\"nodes\":" << engine.nodes()
                  << ",\"moves\":[";
        for (size_t i = 0; i < moves.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << "{\"x\":" << (moves[i].move % 8)
                      << ",\"y\":" << (moves[i].move / 8)
                      << ",\"score\":" << moves[i].score << '}';
        }
        std::cout << "]";
        if (moves.empty()) std::cout << ",\"pass\":true";
        std::cout << "}" << std::endl;
    }
    return 0;
}

// ------------------------------ data format --------------------------------
#pragma pack(push, 1)
struct Sample {
    u32 idx[3];
    i8 sc[N_SCALAR];
    i8 res;   // +1 win, 0 draw, -1 loss, from side-to-move's view
    u8 ply;
};
#pragma pack(pop)
static_assert(sizeof(Sample) == 24, "sample packing");

static Sample makeSample(u64 P, u64 O) {
    Sample s;
    Feature f;
    computeFeatures(P, O, f);
    s.idx[0] = f.idx[0];
    s.idx[1] = f.idx[1];
    s.idx[2] = f.idx[2];
    for (int i = 0; i < N_SCALAR; ++i) s.sc[i] = f.sc[i];
    s.res = 0;
    s.ply = static_cast<u8>(60 - popcount64(P | O));
    return s;
}

class DataWriter {
public:
    DataWriter() : count_(0) {}
    bool open(const std::string& path) {
        out_.open(path.c_str(), std::ios::binary | std::ios::trunc);
        if (!out_) return false;
        char magic[4] = {'S', 'R', 'D', '1'};
        u32 ver = 1, count = 0, flags = 0;
        out_.write(magic, 4);
        out_.write(reinterpret_cast<const char*>(&ver), 4);
        out_.write(reinterpret_cast<const char*>(&count), 4);
        out_.write(reinterpret_cast<const char*>(&flags), 4);
        return static_cast<bool>(out_);
    }
    void add(const Sample& s) {
        out_.write(reinterpret_cast<const char*>(&s), sizeof(Sample));
        ++count_;
    }
    bool finish() {
        if (!out_) return false;
        out_.seekp(8, std::ios::beg);
        out_.write(reinterpret_cast<const char*>(&count_), 4);
        out_.flush();
        return static_cast<bool>(out_);
    }
    u32 count() const { return count_; }
private:
    std::ofstream out_;
    u32 count_;
};

static int signOf(int v) { return (v > 0) - (v < 0); }

static void playRandomGame(std::mt19937_64& rng, DataWriter& dw) {
    u64 black = INIT_BLACK, white = INIT_WHITE;
    bool turn = true;
    int passes = 0;
    std::vector<Sample> samples;
    std::vector<char> sides;
    samples.reserve(64);
    sides.reserve(64);

    while (true) {
        const u64 P = turn ? black : white;
        const u64 O = turn ? white : black;
        u64 moves = generateMoves(P, O);
        if (!moves) {
            if (passes) break;
            passes = 1;
            turn = !turn;
            continue;
        }
        passes = 0;
        samples.push_back(makeSample(P, O));
        sides.push_back(turn ? 1 : 0);
        const int n = popcount64(moves);
        const u64 m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(n)));
        const u64 f = flipsFor(P, O, m);
        if (turn) { black = P | m | f; white = O & ~f; }
        else      { white = P | m | f; black = O & ~f; }
        turn = !turn;
    }

    const int diff = popcount64(black) - popcount64(white);
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i].res = static_cast<i8>(signOf(sides[i] ? diff : -diff));
        dw.add(samples[i]);
    }
}

static int genRandomGames(int games, const std::string& out, u64 seed) {
    DataWriter dw;
    if (!dw.open(out)) {
        std::cerr << "cannot write " << out << "\n";
        return 1;
    }
    std::mt19937_64 rng(seed);
    for (int g = 0; g < games; ++g) {
        playRandomGame(rng, dw);
        if ((g + 1) % 5000 == 0) {
            std::cerr << "random games " << (g + 1) << "/" << games
                      << " samples " << dw.count() << "\n";
        }
    }
    dw.finish();
    std::cerr << "wrote " << dw.count() << " samples to " << out << "\n";
    return 0;
}

struct MoveRecord {
    int player;
    int x;
    int y;
    double evalWinrate;
};

static bool parseStartMoves(const std::string& text,
                            std::vector<std::pair<int, int>>& out) {
    std::stringstream ss(text);
    std::string tok;
    while (ss >> tok) {
        const size_t comma = tok.find(',');
        if (comma == std::string::npos) return false;
        char* end = nullptr;
        long x = std::strtol(tok.c_str(), &end, 10);
        if (end != tok.c_str() + comma) return false;
        long y = std::strtol(tok.c_str() + comma + 1, &end, 10);
        if (*end != '\0') return false;
        if (x < -1 || x > 7 || y < -1 || y > 7) return false;
        out.emplace_back(static_cast<int>(x), static_cast<int>(y));
    }
    return true;
}

static double winrateFromScore(int score) {
    double x = static_cast<double>(score) / 1000.0;
    if (x > 60.0) x = 60.0;
    if (x < -60.0) x = -60.0;
    return 1.0 / (1.0 + std::exp(-x));
}

static void writeGameRecord(std::ofstream& out,
                            const std::vector<MoveRecord>& moves,
                            int discDiff, int forkPly) {
    const double blackWin = discDiff > 0 ? 1.0 : (discDiff < 0 ? 0.0 : 0.5);
    out << "{\"disc_diff\":" << discDiff << ",\"fork_ply\":" << forkPly
        << ",\"moves\":[";
    for (size_t i = 0; i < moves.size(); ++i) {
        if (i) out << ',';
        const double wr = moves[i].player == 1 ? blackWin : 1.0 - blackWin;
        out << "{\"player\":" << moves[i].player
            << ",\"x\":" << moves[i].x
            << ",\"y\":" << moves[i].y
            << ",\"winrate\":" << std::fixed << std::setprecision(4) << wr
            << ",\"eval_winrate\":" << std::fixed << std::setprecision(4)
            << moves[i].evalWinrate << '}';
    }
    out << "]}\n";
}

static int genSelfPlayGames(int games, const std::string& out, const std::string& weightsPath,
                            int timeMs, double epsilon, u64 seed, int openingRandom,
                            const std::string& recordFile = "",
                            const std::string& startMoves = "") {
    Weights w;
    if (weightsPath.empty() || weightsPath == "zero") w.initZero();
    else if (!loadWeightsFile(weightsPath, w)) {
        std::cerr << "cannot load weights " << weightsPath << "\n";
        return 1;
    }
    Engine engine;
    engine.setWeights(&w);
    engine.setTime(timeMs);

    DataWriter dw;
    if (!dw.open(out)) {
        std::cerr << "cannot write " << out << "\n";
        return 1;
    }
    std::mt19937_64 rng(seed);
    const u64 eps = static_cast<u64>(std::max(0.0, std::min(1.0, epsilon)) * 1000000.0);

    // Experiment: a small fraction of games deliberately plays the worst
    // static-eval move, to feed "surprising" low-quality trajectories.
    double badFrac = 0.0;
    if (const char* s = std::getenv("SAKURA_BAD_FRACTION")) {
        badFrac = std::atof(s);
        if (badFrac < 0.0) badFrac = 0.0;
        if (badFrac > 1.0) badFrac = 1.0;
    }
    const u64 badCut = static_cast<u64>(badFrac * 1000000.0);
    auto worstMove = [&](u64 P, u64 O, u64 moves) -> u64 {
        u64 bestM = 0;
        int bestV = -INF;
        u64 tmp = moves;
        while (tmp) {
            u64 m = tmp & (0ULL - tmp);
            tmp ^= m;
            u64 f = flipsFor(P, O, m);
            u64 nP = P | m | f, nO = O & ~f;
            if (!generateMoves(nO, nP)) {
                // A move that gives the opponent no reply is actually good;
                // score it low for the "bad move" chooser.
                continue;
            }
            int v = evaluate(w, nO, nP);  // opponent's view
            if (v > bestV) { bestV = v; bestM = m; }
        }
        return bestM ? bestM : pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
    };

    std::ofstream recordOut;
    if (!recordFile.empty()) {
        recordOut.open(recordFile.c_str(), std::ios::app);
        if (!recordOut) {
            std::cerr << "cannot write record file " << recordFile << "\n";
            return 1;
        }
    }

    std::vector<std::pair<int, int>> prefix;
    if (!parseStartMoves(startMoves, prefix)) {
        std::cerr << "bad --start-moves\n";
        return 1;
    }

    for (int g = 0; g < games; ++g) {
        const bool badGame = badCut > 0 && (rng() % 1000000ULL < badCut);
        engine.clearHeuristics();
        u64 black = INIT_BLACK, white = INIT_WHITE;
        bool turn = true;
        int passes = 0;
        int ply = static_cast<int>(prefix.size());
        std::vector<Sample> samples;
        std::vector<char> sides;
        std::vector<MoveRecord> records;
        samples.reserve(64);
        sides.reserve(64);
        records.reserve(80);

        for (const auto& p : prefix) {
            const int player = turn ? 1 : -1;
            if (p.first < 0) {
                records.push_back({player, -1, -1, -1.0});
                turn = !turn;
                continue;
            }
            if (!applyColorMove(black, white, turn, p.first, p.second)) {
                std::cerr << "illegal --start-moves prefix\n";
                return 1;
            }
            records.push_back({player, p.first, p.second, -1.0});
            turn = !turn;
        }

        while (true) {
            const u64 P = turn ? black : white;
            const u64 O = turn ? white : black;
            u64 moves = generateMoves(P, O);
            if (!moves) {
                if (passes) break;
                records.push_back({turn ? 1 : -1, -1, -1, 0.5});
                passes = 1;
                turn = !turn;
                continue;
            }
            passes = 0;
            samples.push_back(makeSample(P, O));
            sides.push_back(turn ? 1 : 0);

            u64 m = 0;
            double evalWr = 0.5;
            const bool explore = (ply < openingRandom) || (rng() % 1000000ULL < eps);
            if (badGame) {
                m = worstMove(P, O, moves);
                evalWr = 0.5;
            } else if (explore) {
                m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
            } else {
                const int mv = engine.think(P, O);
                evalWr = winrateFromScore(engine.bestScore());
                if (mv == 64 || !(moves & (1ULL << mv))) {
                    m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
                } else {
                    m = 1ULL << mv;
                }
            }
            const int bit = ctz64(m);
            records.push_back({turn ? 1 : -1, bit % 8, bit / 8, evalWr});
            const u64 f = flipsFor(P, O, m);
            if (turn) { black = P | m | f; white = O & ~f; }
            else      { white = P | m | f; black = O & ~f; }
            turn = !turn;
            ++ply;
        }

        const int diff = popcount64(black) - popcount64(white);
        for (size_t i = 0; i < samples.size(); ++i) {
            samples[i].res = static_cast<i8>(signOf(sides[i] ? diff : -diff));
            dw.add(samples[i]);
        }
        if (recordOut) {
            writeGameRecord(recordOut, records, diff, static_cast<int>(prefix.size()));
        }
        if ((g + 1) % 200 == 0) {
            std::cerr << "selfplay games " << (g + 1) << "/" << games
                      << " samples " << dw.count() << "\n";
        }
    }
    if (recordOut) recordOut.flush();
    dw.finish();
    std::cerr << "wrote " << dw.count() << " samples to " << out << "\n";
    return 0;
}

static int runMatch(const std::string& waPath, bool randomA,
                    const std::string& wbPath, bool randomB,
                    int games, int timeMs, u64 seed, int openingRandom,
                    const std::string& outPath, bool parityA = true,
                    bool parityB = true, bool probCutA = true,
                    bool probCutB = true, bool lmrA = true, bool lmrB = true) {
    Weights wa, wb;
    if (!randomA) {
        if (waPath.empty() || !loadWeightsFile(waPath, wa)) {
            std::cerr << "cannot load A weights\n";
            return 1;
        }
    }
    if (!randomB) {
        if (wbPath.empty() || !loadWeightsFile(wbPath, wb)) {
            std::cerr << "cannot load B weights\n";
            return 1;
        }
    }
    Engine ea, eb;
    ea.setWeights(&wa);
    eb.setWeights(&wb);
    ea.setParity(parityA);
    eb.setParity(parityB);
    ea.setProbCut(probCutA);
    eb.setProbCut(probCutB);
    ea.setLMR(lmrA);
    eb.setLMR(lmrB);
    ea.setTime(timeMs);
    eb.setTime(timeMs);

    std::mt19937_64 rng(seed);
    int aWins = 0, bWins = 0, draws = 0;
    int aDiscDiff = 0;

    for (int g = 0; g < games; ++g) {
        const bool aIsBlack = (g % 2 == 0);
        u64 black = INIT_BLACK, white = INIT_WHITE;
        bool turn = true;
        int passes = 0;
        int ply = 0;

        while (true) {
            const u64 P = turn ? black : white;
            const u64 O = turn ? white : black;
            u64 moves = generateMoves(P, O);
            if (!moves) {
                if (passes) break;
                passes = 1;
                turn = !turn;
                continue;
            }
            passes = 0;
            const bool aToMove = (turn == aIsBlack);
            u64 m = 0;
            if (ply < openingRandom) {
                m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
            } else if (aToMove && randomA) {
                m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
            } else if (!aToMove && randomB) {
                m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
            } else {
                Engine& eng = aToMove ? ea : eb;
                const int mv = eng.think(P, O);
                if (mv == 64 || !(moves & (1ULL << mv))) {
                    m = pickNth(moves, static_cast<int>(rng() % static_cast<u64>(popcount64(moves))));
                } else {
                    m = 1ULL << mv;
                }
            }
            const u64 f = flipsFor(P, O, m);
            if (turn) { black = P | m | f; white = O & ~f; }
            else      { white = P | m | f; black = O & ~f; }
            turn = !turn;
            ++ply;
        }

        const int diff = popcount64(black) - popcount64(white);  // black - white
        const int aDiff = aIsBlack ? diff : -diff;
        aDiscDiff += aDiff;
        if (aDiff > 0) ++aWins;
        else if (aDiff < 0) ++bWins;
        else ++draws;
        if ((g + 1) % 10 == 0) {
            std::cerr << "match " << (g + 1) << "/" << games
                      << " A " << aWins << " B " << bWins << " D " << draws << "\n";
        }
    }

    std::ostringstream oss;
    oss << "games=" << games << " a_wins=" << aWins << " b_wins=" << bWins
        << " draws=" << draws << " a_disc_sum=" << aDiscDiff << "\n";
    std::cout << oss.str();
    if (!outPath.empty()) {
        std::ofstream o(outPath.c_str());
        o << oss.str();
    }
    return 0;
}

static u64 perft(u64 P, u64 O, int depth) {
    if (depth == 0) return 1;
    u64 moves = generateMoves(P, O);
    if (!moves) {
        if (!generateMoves(O, P)) return 1;
        return perft(O, P, depth);
    }
    u64 n = 0;
    while (moves) {
        const u64 m = moves & (0ULL - moves);
        moves ^= m;
        const u64 f = flipsFor(P, O, m);
        n += perft(O & ~f, P | m | f, depth - 1);
    }
    return n;
}

static int selftest() {
    int fails = 0;
    auto check = [&](bool cond, const char* what) {
        std::cout << (cond ? "PASS " : "FAIL ") << what << "\n";
        if (!cond) ++fails;
    };

    check(popcount64(generateMoves(INIT_BLACK, INIT_WHITE)) == 4, "initial move count");
    const u64 f = flipsFor(INIT_BLACK, INIT_WHITE, 1ULL << (2 * 8 + 3));
    check((f & (1ULL << (3 * 8 + 3))) != 0, "initial flip d4");

    const u64 expected[8] = {1, 4, 12, 56, 244, 1396, 8200, 55092};
    for (int d = 1; d <= 7; ++d) {
        const u64 got = perft(INIT_BLACK, INIT_WHITE, d);
        std::cout << "perft(" << d << ") = " << got << " (expected " << expected[d] << ")\n";
        if (got != expected[d]) ++fails;
    }

    const std::string sample = "{\"requests\":[{\"x\":-1,\"y\":-1}],\"responses\":[]}";
    std::vector<JMove> req, resp;
    check(parseJsonArray(sample, "requests", req) && req.size() == 1 && req[0].x == -1,
          "protocol request parse");
    check(parseJsonArray(sample, "responses", resp) && resp.empty(), "protocol empty response parse");

    const std::string sample2 =
        "{\"requests\":[{\"x\":3,\"y\":2},{\"x\":2,\"y\":2}],\"responses\":[{\"x\":2,\"y\":3}]}";
    req.clear(); resp.clear();
    check(parseJsonArray(sample2, "requests", req) && req.size() == 2, "protocol two requests");
    check(parseJsonArray(sample2, "responses", resp) && resp.size() == 1, "protocol one response");

    Feature feat;
    computeFeatures(INIT_BLACK, INIT_WHITE, feat);
    check(feat.idx[0] < N_CORNER && feat.idx[1] < N_EDGE && feat.idx[2] < N_DIAG, "feature ranges");

    std::cout << (fails == 0 ? "ALL TESTS PASSED\n" : "SOME TESTS FAILED\n");
    return fails == 0 ? 0 : 1;
}

static int bench(const std::string& weightsPath, int timeMs) {
    Weights w;
    if (!weightsPath.empty()) {
        if (!loadWeightsFile(weightsPath, w)) {
            std::cerr << "cannot load weights\n";
            return 1;
        }
    } else {
        loadDefaultWeights(w);
    }
    Engine e;
    e.setWeights(&w);
    e.setTime(timeMs);
    const int mv = e.think(INIT_BLACK, INIT_WHITE);
    std::cout << "move=" << mv << " depth=" << e.completedDepth()
              << " score=" << e.bestScore() << " nodes=" << e.nodes();
    if (timeMs > 0) {
        std::cout << " nps=" << (e.nodes() * 1000.0 / timeMs);
    }
    std::cout << "\n";
    return 0;
}

static std::string base64Encode(const std::vector<unsigned char>& data) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4 + 8);
    size_t i = 0;
    while (i + 3 <= data.size()) {
        u32 v = (u32(data[i]) << 16) | (u32(data[i + 1]) << 8) | u32(data[i + 2]);
        out.push_back(T[(v >> 18) & 63]); out.push_back(T[(v >> 12) & 63]);
        out.push_back(T[(v >> 6) & 63]); out.push_back(T[v & 63]);
        i += 3;
    }
    if (i < data.size()) {
        u32 v = u32(data[i]) << 16;
        if (i + 1 < data.size()) v |= u32(data[i + 1]) << 8;
        out.push_back(T[(v >> 18) & 63]); out.push_back(T[(v >> 12) & 63]);
        out.push_back(i + 1 < data.size() ? T[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

// Training auto-pack: replace the R"B64(...)B64" payload with a new .srw.
static bool embedWeightsIntoSource(const std::string& weightsPath,
                                   const std::string& srcPath,
                                   const std::string& outPath) {
    std::string raw;
    if (!readAll(weightsPath, raw)) {
        std::cerr << "cannot load weights " << weightsPath << "\n";
        return false;
    }
    std::vector<unsigned char> blob(raw.begin(), raw.end());
    const std::string b64 = base64Encode(blob);
    std::string src;
    if (!readAll(srcPath, src)) {
        std::cerr << "cannot read source " << srcPath << "\n";
        return false;
    }
    const std::string beginMark = "R\"B64(";
    const std::string endMark = ")B64\"";
    size_t b = src.find(beginMark);
    if (b == std::string::npos) { std::cerr << "begin marker not found\n"; return false; }
    size_t e = src.find(endMark, b + beginMark.size());
    if (e == std::string::npos) { std::cerr << "end marker not found\n"; return false; }
    std::string repl = beginMark + "\n";
    for (size_t i = 0; i < b64.size(); i += 120) {
        repl.append(b64, i, std::min<size_t>(120, b64.size() - i));
        repl += "\n";
    }
    repl += endMark;
    src.replace(b, e + endMark.size() - b, repl);
    std::ofstream out(outPath.c_str(), std::ios::binary);
    if (!out) { std::cerr << "cannot write " << outPath << "\n"; return false; }
    out.write(src.data(), static_cast<std::streamsize>(src.size()));
    std::cout << "embedded " << blob.size() << " bytes into " << outPath << "\n";
    return static_cast<bool>(out);
}

static void printHelp() {
    std::cout <<
        "SakuraReversi - single-file Reversi bot\n"
        "\n"
        "  (no args)                 Botzone protocol on stdin/stdout\n"
        "  --selftest                rules / perft / parser tests\n"
        "  --analyze                 per-move analysis protocol for the local GUI\n"
        "  --bench [--weights f] [--time-ms n]\n"
        "  --gen-random --games n --out f [--seed s]\n"
        "  --gen-selfplay --games n --out f [--weights f] [--time-ms n] [--epsilon x]\n"
        "  --match --games n [--weights-a f] [--weights-b f] [--random-a|--random-b]\n"
        "          [--time-ms n] [--out f]\n"
        "  --init-weights --out f\n"
        "  --dump-weights --weights f\n"
        "  --embed-weights --weights f [--source f] [--out f]\n"
        "\n"
        "Botzone: compile with G++ 7.2.0 (-O2, C++17), upload this one .cpp.\n";
}

}  // namespace sakura

int main(int argc, char** argv) {
    using namespace sakura;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    if (argc <= 1) return playProtocol();

    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--", 0) == 0) {
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                opt[a] = argv[++i];
            } else {
                opt[a] = "1";
            }
        }
    }
    auto has = [&](const char* k) { return opt.find(k) != opt.end(); };
    auto str = [&](const char* k, const char* def) {
        auto it = opt.find(k);
        return it == opt.end() ? std::string(def) : it->second;
    };
    auto num = [&](const char* k, int def) {
        auto it = opt.find(k);
        if (it == opt.end()) return def;
        return std::atoi(it->second.c_str());
    };
    auto u64num = [&](const char* k, u64 def) {
        auto it = opt.find(k);
        if (it == opt.end()) return def;
        return static_cast<u64>(std::strtoull(it->second.c_str(), nullptr, 10));
    };

    if (has("--help") || has("-h")) { printHelp(); return 0; }
    if (has("--selftest")) return selftest();
    if (has("--analyze")) return analyzeProtocol();
    if (has("--play")) return playProtocol();

    if (has("--gen-random")) {
        return genRandomGames(num("--games", 10000), str("--out", "random.bin"),
                              u64num("--seed", std::random_device{}()));
    }
    if (has("--gen-selfplay")) {
        return genSelfPlayGames(num("--games", 200), str("--out", "selfplay.bin"),
                                str("--weights", ""), num("--time-ms", 8),
                                std::atof(str("--epsilon", "0.04").c_str()),
                                u64num("--seed", std::random_device{}()),
                                num("--opening-random", 2),
                                str("--record-file", ""),
                                str("--start-moves", ""));
    }
    if (has("--match")) {
        return runMatch(str("--weights-a", ""), has("--random-a"),
                        str("--weights-b", ""), has("--random-b"),
                        num("--games", 100), num("--time-ms", 30),
                        u64num("--seed", std::random_device{}()),
                        num("--opening-random", 2), str("--out", ""),
                        !has("--no-parity-a"), !has("--no-parity-b"),
                        !has("--no-probcut-a"), !has("--no-probcut-b"),
                        !has("--no-lmr-a"), !has("--no-lmr-b"));
    }
    if (has("--bench")) {
        return bench(str("--weights", ""), num("--time-ms", 1000));
    }
    if (has("--init-weights")) {
        Weights w;
        w.initZero();
        const std::string out = str("--out", "zero.srw");
        if (!writeWeightsFile(out, w)) { std::cerr << "write failed\n"; return 1; }
        std::cout << "wrote " << out << "\n";
        return 0;
    }
    if (has("--dump-weights")) {
        Weights w;
        if (!loadWeightsFile(str("--weights", ""), w)) { std::cerr << "load failed\n"; return 1; }
        const std::string out = str("--out", "copy.srw");
        if (!writeWeightsFile(out, w)) { std::cerr << "write failed\n"; return 1; }
        std::cout << "wrote " << out << "\n";
        return 0;
    }
    if (has("--embed-weights")) {
        const std::string src = str("--source", "SakuraReversi.cpp");
        const std::string out = str("--out", "SakuraReversi.embedded.cpp");
        return embedWeightsIntoSource(str("--weights", ""), src, out) ? 0 : 1;
    }
    printHelp();
    return 0;
}


