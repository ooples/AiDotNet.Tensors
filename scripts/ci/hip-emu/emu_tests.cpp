// Runs the HIP matrix-core kernels' exact source (as tools/HipSourceDump writes it) on the CPU through hip_emu.h, for the
// target predefined on the compile line, and checks every output against a double-precision reference of the same
// contract (HipMatrixCoreNumerics): decoded inputs, FP32 accumulate, |out - ref| <= (K + 2) 2^-24 (|alpha| sum |a b| +
// |beta c|). beta == 0 runs over a C prefilled with NaN (C must not be read). Exit code 1 on any failure.
#include "hip_emu.h"

#include <algorithm>
#include <random>
#include <string>

#include AIDN_SRC_MFMA
#include AIDN_SRC_TUNED
#include AIDN_SRC_MX
#include AIDN_SRC_WMMA
#ifdef AIDN_SRC_MCORE
#include AIDN_SRC_MCORE
#endif

namespace {

std::mt19937_64 rng(1747);
int g_checks = 0;

double uniform(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); }
unsigned bits(int n) { return (unsigned)(rng() & ((1ull << n) - 1)); }

struct Gemm {
    int M, N, K;
    float alpha, beta;
    std::vector<double> a, b;   // decoded A [M][K], B [K][N]
    std::vector<float> c0;      // C before the call
};

bool check(const std::string& label, const Gemm& g, const std::vector<float>& out)
{
    g_checks++;
    int bad = 0;
    double worst = 0;
    for (int i = 0; i < g.M; i++)
        for (int j = 0; j < g.N; j++) {
            double s = 0, mag = 0;
            for (int k = 0; k < g.K; k++) {
                const double p = g.a[(size_t)i * g.K + k] * g.b[(size_t)k * g.N + j];
                s += p;
                mag += std::fabs(p);
            }
            const double c = g.beta == 0.0f ? 0.0 : (double)g.c0[(size_t)i * g.N + j];
            const double ref = g.alpha * s + g.beta * c;
            const double bound = (g.K + 2) * std::ldexp(1.0, -24) * (std::fabs(g.alpha) * mag + std::fabs(g.beta * c)) + 1e-30;
            const double err = std::fabs((double)out[(size_t)i * g.N + j] - ref);
            if (!(err <= bound)) {
                if (bad++ < 3)
                    std::fprintf(stderr, "  %s: C[%d][%d] = %.9g, reference %.9g, bound %.3g\n", label.c_str(), i, j,
                        (double)out[(size_t)i * g.N + j], ref, bound);
            }
            if (bound > 0) worst = std::max(worst, err / bound);
        }
    if (bad) {
        std::printf("FAIL %s: %d of %d outside the contract\n", label.c_str(), bad, g.M * g.N);
        aidn_emu::g_failures++;
        return false;
    }
    std::printf("ok   %s (max err / bound %.3f)\n", label.c_str(), worst);
    return true;
}

std::vector<float> initial_c(const Gemm& g)
{
    std::vector<float> c((size_t)g.M * g.N);
    for (auto& v : c) v = g.beta == 0.0f ? NAN : (float)uniform(-1, 1);
    return c;
}

const int kShapes[][3] = {{1, 1, 1}, {64, 64, 32}, {67, 45, 37}, {130, 70, 65}, {5, 129, 100}, {257, 131, 200}};
const float kAlphaBeta[][2] = {{1.0f, 0.0f}, {0.75f, -0.5f}};

// ---- step-A baseline MFMA GEMM ---------------------------------------------------------------------------------

void test_baseline()
{
    for (auto& s : kShapes)
        for (auto& ab : kAlphaBeta)
            for (int half = 0; half < 2; half++) {
                Gemm g{s[0], s[1], s[2], ab[0], ab[1], {}, {}, {}};
                std::vector<float> af, bf;
                std::vector<__half> ah, bh;
                for (int i = 0; i < g.M * g.K; i++) {
                    _Float16 h = (_Float16)uniform(-2, 2);
                    float f = half ? (float)h : (float)uniform(-1, 1);
                    af.push_back(f);
                    ah.push_back(__half{__builtin_bit_cast(unsigned short, h)});
                    g.a.push_back(half ? (double)(float)h : f);
                }
                for (int i = 0; i < g.K * g.N; i++) {
                    _Float16 h = (_Float16)uniform(-2, 2);
                    float f = half ? (float)h : (float)uniform(-1, 1);
                    bf.push_back(f);
                    bh.push_back(__half{__builtin_bit_cast(unsigned short, h)});
                    g.b.push_back(half ? (double)(float)h : f);
                }
                g.c0 = initial_c(g);
                auto c = g.c0;
                aidn_emu::launch({(unsigned)((g.M + 63) / 64), (unsigned)((g.N + 63) / 64), 1}, {256, 1, 1}, 64, [&] {
                    if (half) mfma_gemm_f16(ah.data(), bh.data(), c.data(), g.M, g.N, g.K, g.alpha, g.beta);
                    else mfma_gemm_f32(af.data(), bf.data(), c.data(), g.M, g.N, g.K, g.alpha, g.beta);
                });
                check(std::string(half ? "mfma_gemm_f16 " : "mfma_gemm_f32 ") + std::to_string(g.M) + "x" +
                    std::to_string(g.N) + "x" + std::to_string(g.K) + " beta " + std::to_string(g.beta), g, c);
            }
}

// ---- tuned MFMA GEMM -------------------------------------------------------------------------------------------

enum class In { F32, F16, BF16, FP8 };

template <class E>
// mfma: the values decode as an FP16 / BF16 MFMA reads them (aidn_emu::mfma16_input; only gfx90a flushes).
void fill(In type, int count, std::vector<E>& raw, std::vector<double>& dec, bool mfma = false)
{
    const auto read = [mfma](float v, float minNormal) { return mfma ? aidn_emu::mfma16_input(v, minNormal) : v; };
    for (int i = 0; i < count; i++) {
        switch (type) {
        case In::F32: {
            float f = (float)uniform(-1, 1);
            if constexpr (sizeof(E) == 4) raw.push_back(f);
            dec.push_back(f);
            break;
        }
        case In::F16: {
            _Float16 h = (_Float16)uniform(-2, 2);
            if constexpr (sizeof(E) == 2) raw.push_back(__builtin_bit_cast(unsigned short, h));
            // The contract decodes what the MFMA reads: gfx90a flushes a subnormal input (uniform(-2, 2) rounds to
            // one now and then), as HipMatrixCoreNumerics.ReferenceGemm does with its flushInput.
            dec.push_back((double)read((float)h, 0x1p-14f));
            break;
        }
        case In::BF16: {
            unsigned short v = (unsigned short)(__builtin_bit_cast(unsigned, (float)uniform(-2, 2)) >> 16);
            if constexpr (sizeof(E) == 2) raw.push_back(v);
            dec.push_back((double)read(aidn_emu::bf16(v), 0x1p-126f));
            break;
        }
        case In::FP8: {
            unsigned v;
            do v = bits(8); while (std::isnan(aidn_emu::native_fp8(v)));   // every finite code, subnormals included
            if constexpr (sizeof(E) == 1) raw.push_back((unsigned char)v);
            dec.push_back(aidn_emu::native_fp8(v));
            break;
        }
        }
    }
}

template <class E>
void run_tuned(const char* name, In type, int bk, int tile,
    void (*kernel)(const E*, const E*, float*, float*, int, int, int, float, float, int, int))
{
    const int configs[][2] = {{1, 1}, {3, 8}, {1, 8}, {2, 3}};   // (splits, XCDs)
    for (auto& s : kShapes)
        for (auto& cfg : configs) {
            const float* ab = kAlphaBeta[(s[0] + cfg[0]) % 2];
            Gemm g{s[0], s[1], s[2], ab[0], ab[1], {}, {}, {}};
            std::vector<E> a, b;
            fill(type, g.M * g.K, a, g.a, true);
            fill(type, g.K * g.N, b, g.b, true);
            g.c0 = initial_c(g);
            auto c = g.c0;
            const int tilesM = (g.M + tile - 1) / tile, tilesN = (g.N + tile - 1) / tile;
            const int kChunk = ((g.K + cfg[0] - 1) / cfg[0] + bk - 1) / bk * bk;
            const int splits = (g.K + kChunk - 1) / kChunk;
            std::vector<float> w((size_t)splits * g.M * g.N, NAN);
            aidn_emu::launch({(unsigned)(tilesM * tilesN), (unsigned)splits, 1}, {256, 1, 1}, 64, [&] {
                kernel(a.data(), b.data(), c.data(), w.data(), g.M, g.N, g.K, g.alpha, g.beta, kChunk, cfg[1]);
            });
            if (splits > 1) {
                const int total = g.M * g.N;
                aidn_emu::launch({(unsigned)std::min(4, (total + 255) / 256), 1, 1}, {256, 1, 1}, 64, [&] {
                    mfma_splitk_reduce(w.data(), c.data(), g.M, g.N, splits, g.alpha, g.beta);
                });
            }
            check(std::string(name) + " " + std::to_string(g.M) + "x" + std::to_string(g.N) + "x" + std::to_string(g.K) +
                " splits " + std::to_string(splits) + " xcd " + std::to_string(cfg[1]), g, c);
        }
}

void test_tuned()
{
    run_tuned<float>("mfma_tuned_f32_t64", In::F32, 16, 64, mfma_tuned_f32_t64);
    run_tuned<float>("mfma_tuned_f32_t128", In::F32, 16, 128, mfma_tuned_f32_t128);
    run_tuned<unsigned short>("mfma_tuned_f16_t64", In::F16, 32, 64, mfma_tuned_f16_t64);
    run_tuned<unsigned short>("mfma_tuned_f16_t128", In::F16, 32, 128, mfma_tuned_f16_t128);
    run_tuned<unsigned short>("mfma_tuned_bf16_t64", In::BF16, 32, 64, mfma_tuned_bf16_t64);
    run_tuned<unsigned short>("mfma_tuned_bf16_t128", In::BF16, 32, 128, mfma_tuned_bf16_t128);
    run_tuned<unsigned char>("mfma_tuned_fp8_t64", In::FP8, 64, 64, mfma_tuned_fp8_t64);
    run_tuned<unsigned char>("mfma_tuned_fp8_t128", In::FP8, 64, 128, mfma_tuned_fp8_t128);

    // Subnormal FP16 / BF16 inputs: kept everywhere except gfx90a, whose FP16 / BF16 MFMAs flush them
    // (HipMatrixCoreNumerics.FlushesDenormals). A is all subnormal and B scales the products into the normal range, so
    // flushed and kept results differ by far more than the bound.
#if defined(__gfx90a__)
    const bool flushes = true;
#else
    const bool flushes = false;
#endif
    for (int bf = 0; bf < 2; bf++) {
        Gemm g{37, 45, 70, 1.0f, 0.0f, {}, {}, {}};
        std::vector<unsigned short> a, b;
        for (int i = 0; i < g.M * g.K; i++) {
            const int units = 1 + (int)bits(5);
            // FP16: units * 2^-24 (subnormal below 2^-14). BF16: units * 2^-133 (subnormal below 2^-126).
            const float v = bf ? std::ldexp((float)units, -133) : std::ldexp((float)units, -24);
            const unsigned short raw = bf ? (unsigned short)(__builtin_bit_cast(unsigned, v) >> 16)
                                          : __builtin_bit_cast(unsigned short, (_Float16)v);
            a.push_back(raw);
            const double exact = bf ? (double)aidn_emu::bf16(raw) : (double)(float)__builtin_bit_cast(_Float16, raw);
            g.a.push_back(flushes ? 0.0 : exact);
        }
        for (int i = 0; i < g.K * g.N; i++) {
            const float v = bf ? std::ldexp(1.0f, 100) : 1024.0f;
            b.push_back(bf ? (unsigned short)(__builtin_bit_cast(unsigned, v) >> 16) : __builtin_bit_cast(unsigned short, (_Float16)v));
            g.b.push_back(v);
        }
        g.c0.assign((size_t)g.M * g.N, NAN);
        auto c = g.c0;
        auto kernel = bf ? mfma_tuned_bf16_t64 : mfma_tuned_f16_t64;
        aidn_emu::launch({(unsigned)(((g.M + 63) / 64) * ((g.N + 63) / 64)), 1, 1}, {256, 1, 1}, 64, [&] {
            kernel(a.data(), b.data(), c.data(), nullptr, g.M, g.N, g.K, g.alpha, g.beta, 96, 1);
        });
        check(std::string(bf ? "mfma_tuned_bf16" : "mfma_tuned_f16") + " subnormal inputs (" +
            (flushes ? "flushed" : "kept") + ")", g, c);
    }
}

// ---- MX GEMM -------------------------------------------------------------------------------------------------

void pack_rows(int rows, int k, int fmt, std::vector<unsigned>& words, std::vector<unsigned char>& scales,
    std::vector<double>& dec /* [rows][k] */)
{
    const int nb = aidn_emu::mx_bits(fmt), kBlocks = k / 32;
    words.assign((size_t)rows * kBlocks * nb, 0u);
    scales.resize((size_t)rows * kBlocks);
    dec.resize((size_t)rows * k);
    for (int r = 0; r < rows; r++)
        for (int blk = 0; blk < kBlocks; blk++) {
            const unsigned s = (r + blk) % 7 == 0 ? 127u : 118u + bits(5) % 18u;
            scales[(size_t)r * kBlocks + blk] = (unsigned char)s;
            for (int j = 0; j < 32; j++) {
                unsigned v;
                do v = bits(nb); while (!std::isfinite(aidn_emu::mx_decode(fmt, v)));
                const long bit = ((long)r * kBlocks * 32 + (long)blk * 32 + j) * nb;
                words[(size_t)(bit >> 5)] |= v << (bit & 31);
                if ((bit & 31) + nb > 32) words[(size_t)(bit >> 5) + 1] |= v >> (32 - (bit & 31));
                dec[(size_t)r * k + blk * 32 + j] = (double)aidn_emu::mx_decode(fmt, v) * aidn_emu::e8m0(s);
            }
        }
}

void test_mx()
{
    using MxKernel = void (*)(const unsigned*, const unsigned char*, const unsigned*, const unsigned char*, float*, int, int,
        int, float, float);
    const MxKernel kernels[] = {mfma_mx_e4m3, mfma_mx_e5m2, mfma_mx_e2m3, mfma_mx_e3m2, mfma_mx_e2m1};
    const char* names[] = {"mfma_mx_e4m3", "mfma_mx_e5m2", "mfma_mx_e2m3", "mfma_mx_e3m2", "mfma_mx_e2m1"};
    const int shapes[][3] = {{1, 1, 32}, {64, 64, 64}, {67, 45, 96}, {130, 70, 160}, {33, 65, 32}};
    for (int fmt = 0; fmt < 5; fmt++)
        for (auto& s : shapes) {
            const float* ab = kAlphaBeta[(s[0] + fmt) % 2];
            Gemm g{s[0], s[1], s[2], ab[0], ab[1], {}, {}, {}};
            std::vector<unsigned> aw, bw;
            std::vector<unsigned char> sa, sb;
            std::vector<double> bt;
            pack_rows(g.M, g.K, fmt, aw, sa, g.a);
            pack_rows(g.N, g.K, fmt, bw, sb, bt);
            g.b.resize((size_t)g.K * g.N);
            for (int n = 0; n < g.N; n++)
                for (int k = 0; k < g.K; k++) g.b[(size_t)k * g.N + n] = bt[(size_t)n * g.K + k];
            g.c0 = initial_c(g);
            auto c = g.c0;
            aidn_emu::launch({(unsigned)((g.M + 63) / 64), (unsigned)((g.N + 63) / 64), 1}, {256, 1, 1}, 64, [&] {
                kernels[fmt](aw.data(), sa.data(), bw.data(), sb.data(), c.data(), g.M, g.N, g.K, g.alpha, g.beta);
            });
            check(std::string(names[fmt]) + " " + std::to_string(g.M) + "x" + std::to_string(g.N) + "x" +
                std::to_string(g.K), g, c);
        }
}

// ---- WMMA GEMM -----------------------------------------------------------------------------------------------

void test_wmma()
{
    for (int bf = 0; bf < 2; bf++)
        for (auto& s : kShapes)
            for (auto& ab : kAlphaBeta) {
                Gemm g{s[0], s[1], s[2], ab[0], ab[1], {}, {}, {}};
                std::vector<unsigned short> a, b;
                fill(bf ? In::BF16 : In::F16, g.M * g.K, a, g.a);
                fill(bf ? In::BF16 : In::F16, g.K * g.N, b, g.b);
                g.c0 = initial_c(g);
                auto c = g.c0;
                aidn_emu::launch({(unsigned)((g.M + 63) / 64), (unsigned)((g.N + 63) / 64), 1}, {128, 1, 1}, 32, [&] {
                    if (bf) wmma_gemm_bf16(a.data(), b.data(), c.data(), g.M, g.N, g.K, g.alpha, g.beta);
                    else wmma_gemm_f16(a.data(), b.data(), c.data(), g.M, g.N, g.K, g.alpha, g.beta);
                });
                check(std::string(bf ? "wmma_gemm_bf16 " : "wmma_gemm_f16 ") + std::to_string(g.M) + "x" +
                    std::to_string(g.N) + "x" + std::to_string(g.K) + " beta " + std::to_string(g.beta), g, c);
            }
}

} // namespace

#include "emu_tests_mcore.inc"

int main(int argc, char** argv)
{
    const std::string only = argc > 1 ? argv[1] : "all";
    if (only == "all" || only == "baseline") test_baseline();
    if (only == "all" || only == "tuned") test_tuned();
    if (only == "all" || only == "mx") test_mx();
    if (only == "all" || only == "wmma") test_wmma();
    if (only == "all" || only == "mcore") test_mcore();
    std::printf("%d checks, %d failure(s)\n", g_checks, aidn_emu::g_failures);
    return aidn_emu::g_failures ? 1 : 0;
}
