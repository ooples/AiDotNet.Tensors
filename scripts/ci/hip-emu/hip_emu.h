// Host emulation of the HIP device subset the matrix-core kernels use, for running their exact source on a CPU.
//
// Every workgroup thread is a cooperative fiber; __syncthreads is a workgroup barrier; __shared__ variables are function
// statics (one workgroup runs at a time). The matrix-core builtins are emulated per wave: each lane deposits its
// operands, the wave meets at a barrier, and each lane computes its own accumulator items from all lanes' operands
// using ONLY the register layouts AMD documents (AMD Matrix Instruction Calculator; CDNA3 / CDNA4 ISA; RDNA3 / RDNA4
// ISA). A kernel whose loads or stores do not follow those layouts computes the wrong product here.
//
// The target is chosen as on the device, by predefining __gfx942__ (etc.) on the compile line; FP8 decodes as FNUZ on
// gfx940-942 and OCP E4M3FN on gfx950, as the hardware does.
#pragma once

#include <array>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <ucontext.h>
#include <vector>

struct aidn_emu_dim3 {
    unsigned x = 1, y = 1, z = 1;
};

inline aidn_emu_dim3 threadIdx;
inline aidn_emu_dim3 blockIdx;
inline aidn_emu_dim3 blockDim;
inline aidn_emu_dim3 gridDim;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

struct __half {
    unsigned short x;
};
inline float __half2float(__half h) { return (float)__builtin_bit_cast(_Float16, h.x); }

namespace aidn_emu {

constexpr int kSlot = 128;
constexpr size_t kStack = 256 * 1024;

// Workgroup threads are cooperative fibers on one OS thread: a fiber runs until it waits at a barrier, and the
// scheduler resumes it once every member has arrived. Deterministic, and no OS-thread contention.
struct Barrier {
    int count = 0, arrived = 0;
    long gen = 0;
};

struct Fiber {
    ucontext_t ctx;
    std::vector<char> stack;
    int tid = 0;
    bool done = false;
    Barrier* wait = nullptr;
    long waitGen = 0;
};

struct Wave {
    Barrier bar;
    std::vector<unsigned char> slots;
};

struct Block {
    Barrier bar;
    std::vector<Wave> waves;
};

inline Block* g_block = nullptr;
inline int g_wave_size = 64;
inline int g_failures = 0;
inline int t_linear = 0;
inline ucontext_t g_sched;
inline Fiber* g_fiber = nullptr;
inline const std::function<void()>* g_kernel = nullptr;

inline int lane() { return t_linear % g_wave_size; }

inline void wait(Barrier& b)
{
    const long gen = b.gen;
    if (++b.arrived == b.count) {
        b.arrived = 0;
        b.gen++;
        return;
    }
    g_fiber->wait = &b;
    g_fiber->waitGen = gen;
    swapcontext(&g_fiber->ctx, &g_sched);
}

// Every lane's copy of P, after the whole wave has deposited its own.
template <class P>
std::array<P, 64> exchange(const P& mine)
{
    static_assert(sizeof(P) <= kSlot, "operand too large");
    Wave& w = g_block->waves[(size_t)(t_linear / g_wave_size)];
    std::memcpy(&w.slots[(size_t)lane() * kSlot], &mine, sizeof(P));
    wait(w.bar);
    std::array<P, 64> all;
    for (int l = 0; l < g_wave_size; l++) std::memcpy(&all[(size_t)l], &w.slots[(size_t)l * kSlot], sizeof(P));
    wait(w.bar);
    return all;
}

inline void fiber_entry()
{
    (*g_kernel)();
    g_fiber->done = true;
    swapcontext(&g_fiber->ctx, &g_sched);
}

// Runs kernel() over the grid, one workgroup at a time.
inline void launch(aidn_emu_dim3 grid, aidn_emu_dim3 block, int waveSize, const std::function<void()>& kernel)
{
    gridDim = grid;
    blockDim = block;
    g_wave_size = waveSize;
    g_kernel = &kernel;
    const int threads = (int)(block.x * block.y * block.z);
    std::vector<Fiber> fibers((size_t)threads);
    for (auto& f : fibers) f.stack.resize(kStack);
    for (unsigned bz = 0; bz < grid.z; bz++)
        for (unsigned by = 0; by < grid.y; by++)
            for (unsigned bx = 0; bx < grid.x; bx++) {
                Block b;
                b.bar.count = threads;
                for (int w = 0; w < (threads + waveSize - 1) / waveSize; w++) {
                    Wave wave;
                    wave.bar.count = std::min(waveSize, threads - w * waveSize);
                    wave.slots.resize((size_t)waveSize * kSlot);
                    b.waves.push_back(std::move(wave));
                }
                g_block = &b;
                for (int t = 0; t < threads; t++) {
                    Fiber& f = fibers[(size_t)t];
                    f.tid = t;
                    f.done = false;
                    f.wait = nullptr;
                    getcontext(&f.ctx);
                    f.ctx.uc_stack.ss_sp = f.stack.data();
                    f.ctx.uc_stack.ss_size = f.stack.size();
                    f.ctx.uc_link = nullptr;
                    makecontext(&f.ctx, fiber_entry, 0);
                }
                int live = threads;
                while (live > 0) {
                    bool progressed = false;
                    for (auto& f : fibers) {
                        if (f.done || (f.wait && f.wait->gen == f.waitGen)) continue;
                        f.wait = nullptr;
                        g_fiber = &f;
                        t_linear = f.tid;
                        threadIdx.x = (unsigned)f.tid % block.x;
                        threadIdx.y = ((unsigned)f.tid / block.x) % block.y;
                        threadIdx.z = (unsigned)f.tid / (block.x * block.y);
                        blockIdx.x = bx;
                        blockIdx.y = by;
                        blockIdx.z = bz;
                        swapcontext(&g_sched, &f.ctx);
                        progressed = true;
                        if (f.done) live--;
                    }
                    if (!progressed) {
                        std::fprintf(stderr, "FAIL: deadlock (threads wait at barriers others never reach)\n");
                        g_failures++;
                        std::exit(1);
                    }
                }
                g_block = nullptr;
            }
}

// ---- number formats (the decode the hardware applies) ----------------------------------------------------------

// A sign / exponent / mantissa minifloat; subnormals exact.
inline float minifloat(unsigned v, int eb, int mb, int bias)
{
    const unsigned mag = v & ((1u << (eb + mb)) - 1u);
    const bool neg = (v >> (eb + mb)) & 1u;
    const int e = (int)(mag >> mb), m = (int)(mag & ((1u << mb) - 1u));
    const float x = e == 0 ? std::ldexp((float)m, 1 - bias - mb) : std::ldexp((float)((1 << mb) + m), e - bias - mb);
    return neg ? -x : x;
}

inline float fp8_e4m3fn(unsigned v) { return (v & 0x7Fu) == 0x7Fu ? NAN : minifloat(v, 4, 3, 7); }
inline float fp8_e4m3fnuz(unsigned v) { return v == 0x80u ? NAN : minifloat(v, 4, 3, 8); }
inline float fp8_e5m2(unsigned v)
{
    if (((v >> 2) & 31u) == 31u) return (v & 3u) ? NAN : ((v & 0x80u) ? -INFINITY : INFINITY);
    return minifloat(v, 5, 2, 15);
}

// MX element format code (0 E4M3, 1 E5M2, 2 E2M3, 3 E3M2, 4 E2M1).
inline int mx_bits(int fmt) { return fmt <= 1 ? 8 : fmt <= 3 ? 6 : 4; }
inline float mx_decode(int fmt, unsigned v)
{
    switch (fmt) {
    case 0: return fp8_e4m3fn(v);
    case 1: return fp8_e5m2(v);
    case 2: return minifloat(v, 2, 3, 1);
    case 3: return minifloat(v, 3, 2, 3);
    default: return minifloat(v, 2, 1, 1);
    }
}
inline float e8m0(unsigned s) { return s == 255u ? NAN : std::ldexp(1.0f, (int)s - 127); }
inline unsigned field(const unsigned* words, int j, int bits)
{
    const int bit = j * bits, w = bit >> 5, sh = bit & 31;
    unsigned v = words[w] >> sh;
    if (sh + bits > 32) v |= words[w + 1] << (32 - sh);
    return v & ((1u << bits) - 1u);
}

inline float bf16(unsigned short v) { return __builtin_bit_cast(float, (unsigned)v << 16); }

#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
inline float native_fp8(unsigned v) { return fp8_e4m3fnuz(v); }
#else
inline float native_fp8(unsigned v) { return fp8_e4m3fn(v); }
#endif

typedef float v16f __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef short v4s __attribute__((ext_vector_type(4)));
typedef short v8s __attribute__((ext_vector_type(8)));
typedef short v16s __attribute__((ext_vector_type(16)));
typedef int v8i __attribute__((ext_vector_type(8)));

// 32 x 32 MFMA output layout: item i of lane l holds D[8 (i / 4) + 4 (l / 32) + i % 4][l % 32].
template <class GetA, class GetB>
v16f mfma32(v16f c, int k, GetA a, GetB b)
{
    const int l = lane();
    v16f d;
    for (int i = 0; i < 16; i++) {
        const int row = 8 * (i / 4) + 4 * (l / 32) + (i % 4), col = l % 32;
        float s = c[i];
        for (int kk = 0; kk < k; kk++) s += a(row, kk) * b(kk, col);
        d[i] = s;
    }
    return d;
}

inline v16f mfma_f32_32x32x2f32(float a, float b, v16f c, int, int, int)
{
    struct P { float a, b; };
    auto all = exchange(P{a, b});
    return mfma32(c, 2, [&](int i, int k) { return all[i + 32 * k].a; }, [&](int k, int j) { return all[j + 32 * k].b; });
}

// gfx90a's (MI200) FP16 / BF16 MFMAs flush denormal inputs to zero (HipMatrixCoreNumerics.FlushesDenormals); the
// other targets' keep them.
#if defined(__gfx90a__)
constexpr bool kMfma16FlushesDenormals = true;
#else
constexpr bool kMfma16FlushesDenormals = false;
#endif
inline float mfma16_input(float v, float minNormal)
{
    return kMfma16FlushesDenormals && v != 0.0f && __builtin_fabsf(v) < minNormal ? 0.0f * v : v;
}

inline v16f mfma_f32_32x32x8f16(v4h a, v4h b, v16f c, int, int, int)
{
    struct P { v4h a, b; };
    auto all = exchange(P{a, b});
    const float minNormal = 0x1p-14f;
    return mfma32(c, 8, [&](int i, int k) { return mfma16_input((float)all[i + 32 * (k / 4)].a[k % 4], minNormal); },
        [&](int k, int j) { return mfma16_input((float)all[j + 32 * (k / 4)].b[k % 4], minNormal); });
}

inline v16f mfma_f32_32x32x8bf16_1k(v4s a, v4s b, v16f c, int, int, int)
{
    struct P { v4s a, b; };
    auto all = exchange(P{a, b});
    const float minNormal = 0x1p-126f;
    return mfma32(c, 8, [&](int i, int k) { return mfma16_input(bf16((unsigned short)all[i + 32 * (k / 4)].a[k % 4]), minNormal); },
        [&](int k, int j) { return mfma16_input(bf16((unsigned short)all[j + 32 * (k / 4)].b[k % 4]), minNormal); });
}

inline v16f mfma_f32_32x32x16_fp8_fp8(long long a, long long b, v16f c, int, int, int)
{
    struct P { long long a, b; };
    auto all = exchange(P{a, b});
    auto byte = [](long long v, int j) { return (unsigned)(((unsigned long long)v >> (8 * j)) & 0xFFu); };
    return mfma32(c, 16, [&](int i, int k) { return native_fp8(byte(all[i + 32 * (k / 8)].a, k % 8)); },
        [&](int k, int j) { return native_fp8(byte(all[j + 32 * (k / 8)].b, k % 8)); });
}

inline v16f mfma_scale_f32_32x32x64_f8f6f4(v8i a, v8i b, v16f c, int fa, int fb, int opa, int sa, int opb, int sb)
{
    struct P { v8i a, b; int sa, sb; };
    auto all = exchange(P{a, b, sa, sb});
    auto elem = [&](const v8i& words, int j, int fmt) {
        unsigned w[8];
        for (int i = 0; i < 8; i++) w[i] = (unsigned)words[i];
        return mx_decode(fmt, field(w, j, mx_bits(fmt)));
    };
    return mfma32(c, 64,
        [&](int i, int k) {
            const P& p = all[i + 32 * (k / 32)];
            return elem(p.a, k % 32, fa) * e8m0(((unsigned)p.sa >> (8 * opa)) & 0xFFu);
        },
        [&](int k, int j) {
            const P& p = all[j + 32 * (k / 32)];
            return elem(p.b, k % 32, fb) * e8m0(((unsigned)p.sb >> (8 * opb)) & 0xFFu);
        });
}

// RDNA WMMA 16 x 16 x 16, wave32.
template <class GetA, class GetB, class Row>
v8f wmma16(v8f c, GetA a, GetB b, Row row)
{
    const int l = lane();
    v8f d;
    for (int i = 0; i < 8; i++) {
        const int r = row(i, l), col = l % 16;
        float s = c[i];
        for (int k = 0; k < 16; k++) s += a(r, k) * b(k, col);
        d[i] = s;
    }
    return d;
}

// gfx11: lanes 16-31 must carry the same A and B as lanes 0-15 (the hardware reads the low half).
template <class P>
void require_replicated(const std::array<P, 64>& all, const char* what)
{
    if (lane() != 0) return;
    for (int l = 16; l < 32; l++)
        if (std::memcmp(&all[l], &all[l - 16], sizeof(P)) != 0) {
            std::fprintf(stderr, "FAIL %s: lane %d does not replicate lane %d\n", what, l, l - 16);
            g_failures++;
            return;
        }
}

inline v8f wmma_f32_16x16x16_f16_w32(v16h a, v16h b, v8f c)
{
    struct P { v16h a, b; };
    auto all = exchange(P{a, b});
    require_replicated(all, "gfx11 wmma f16");
    return wmma16(c, [&](int i, int k) { return (float)all[i].a[k]; }, [&](int k, int j) { return (float)all[j].b[k]; },
        [](int i, int l) { return 2 * i + l / 16; });
}

inline v8f wmma_f32_16x16x16_bf16_w32(v16s a, v16s b, v8f c)
{
    struct P { v16s a, b; };
    auto all = exchange(P{a, b});
    require_replicated(all, "gfx11 wmma bf16");
    return wmma16(c, [&](int i, int k) { return bf16((unsigned short)all[i].a[k]); },
        [&](int k, int j) { return bf16((unsigned short)all[j].b[k]); }, [](int i, int l) { return 2 * i + l / 16; });
}

inline v8f wmma_f32_16x16x16_f16_w32_gfx12(v8h a, v8h b, v8f c)
{
    struct P { v8h a, b; };
    auto all = exchange(P{a, b});
    return wmma16(c, [&](int i, int k) { return (float)all[i + 16 * (k / 8)].a[k % 8]; },
        [&](int k, int j) { return (float)all[j + 16 * (k / 8)].b[k % 8]; }, [](int i, int l) { return 8 * (l / 16) + i; });
}

inline v8f wmma_f32_16x16x16_bf16_w32_gfx12(v8s a, v8s b, v8f c)
{
    struct P { v8s a, b; };
    auto all = exchange(P{a, b});
    return wmma16(c, [&](int i, int k) { return bf16((unsigned short)all[i + 16 * (k / 8)].a[k % 8]); },
        [&](int k, int j) { return bf16((unsigned short)all[j + 16 * (k / 8)].b[k % 8]); },
        [](int i, int l) { return 8 * (l / 16) + i; });
}

} // namespace aidn_emu

inline void __syncthreads() { aidn_emu::wait(aidn_emu::g_block->bar); }

#define __builtin_amdgcn_mfma_f32_32x32x2f32 aidn_emu::mfma_f32_32x32x2f32
#define __builtin_amdgcn_mfma_f32_32x32x8f16 aidn_emu::mfma_f32_32x32x8f16
#define __builtin_amdgcn_mfma_f32_32x32x8bf16_1k aidn_emu::mfma_f32_32x32x8bf16_1k
#define __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8 aidn_emu::mfma_f32_32x32x16_fp8_fp8
#define __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4 aidn_emu::mfma_scale_f32_32x32x64_f8f6f4
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 aidn_emu::wmma_f32_16x16x16_f16_w32
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 aidn_emu::wmma_f32_16x16x16_bf16_w32
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 aidn_emu::wmma_f32_16x16x16_f16_w32_gfx12
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 aidn_emu::wmma_f32_16x16x16_bf16_w32_gfx12

inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
