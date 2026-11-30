// Matrix-core MoE grouped GEMMs and fused-attention forward (#1747 step F), against double-precision references of
// MoeKernelTemplate.Up / Down and fa_p_lse / fa_p_out.
namespace {

#ifdef AIDN_SRC_MCORE

float silu_gate(float h1, float h3) { return (h1 / (1.0f + std::exp(-h1))) * h3; }

void test_moe()
{
    const int N = 75, TOPK = 2, G = 5, D = 37, F = 29, NK = N * TOPK;
    // Expert row counts (one empty expert), inclusive prefix ends, and a permutation of the slots.
    const int counts[G] = {40, 0, 55, 31, 24};
    std::vector<float> ends(G), perm(NK);
    int run = 0;
    for (int g = 0; g < G; g++) ends[g] = (float)(run += counts[g]);
    std::vector<int> slots(NK);
    for (int i = 0; i < NK; i++) slots[i] = i;
    std::shuffle(slots.begin(), slots.end(), rng);
    for (int i = 0; i < NK; i++) perm[i] = (float)slots[i];
    auto expert = [&](int r) { int g = 0; while (r >= (int)ends[g]) g++; return g; };

    std::vector<float> x((size_t)N * D), w1((size_t)G * D * F), w3((size_t)G * D * F), w2((size_t)G * F * D);
    for (auto* v : {&x, &w1, &w3, &w2})
        for (auto& e : *v) e = (float)uniform(-1, 1);

    // Up: h13 [NK, 2F] = x[token(r)] [w1 | w3][expert(r)].
    std::vector<float> h13((size_t)NK * 2 * F, NAN);
    const int upTilesN = (2 * F + 63) / 64, upTiles = ((NK + 63) / 64) * upTilesN;
    aidn_emu::launch({(unsigned)upTiles, 1, 1}, {256, 1, 1}, 64, [&] {
        moe_up_mfma(x.data(), perm.data(), w1.data(), w3.data(), ends.data(), h13.data(), NK, 2 * F, D, G, upTilesN, 0, TOPK, F);
    });
    Gemm up{NK, 2 * F, D, 1.0f, 0.0f, {}, {}, {}};
    // The reference as one GEMM per row: a = x[token(r)], b = that row's expert weights; checked row by row.
    int bad = 0;
    for (int r = 0; r < NK; r++) {
        Gemm row{1, 2 * F, D, 1.0f, 0.0f, {}, {}, {}};
        const int tok = (int)perm[r] / TOPK, g = expert(r);
        for (int k = 0; k < D; k++) row.a.push_back(x[(size_t)tok * D + k]);
        for (int k = 0; k < D; k++)
            for (int c = 0; c < 2 * F; c++)
                row.b.push_back(c < F ? w1[((size_t)g * D + k) * F + c] : w3[((size_t)g * D + k) * F + c - F]);
        std::vector<float> got(h13.begin() + (size_t)r * 2 * F, h13.begin() + (size_t)(r + 1) * 2 * F);
        if (!check("moe_up_mfma row " + std::to_string(r), row, got)) bad++;
    }
    (void)up;

    // Down: o [NK, D] = (silu(h1) * h3)[r] w2[expert(r)], from the h13 just computed.
    std::vector<float> o((size_t)NK * D, NAN);
    const int dnTilesN = (D + 63) / 64, dnTiles = ((NK + 63) / 64) * dnTilesN;
    aidn_emu::launch({(unsigned)dnTiles, 1, 1}, {256, 1, 1}, 64, [&] {
        moe_down_mfma(h13.data(), w2.data(), ends.data(), o.data(), NK, D, F, G, dnTilesN, 0, TOPK, F);
    });
    for (int r = 0; r < NK; r++) {
        Gemm row{1, D, F, 1.0f, 0.0f, {}, {}, {}};
        const int g = expert(r);
        for (int f = 0; f < F; f++) row.a.push_back(silu_gate(h13[(size_t)r * 2 * F + f], h13[(size_t)r * 2 * F + F + f]));
        for (int f = 0; f < F; f++)
            for (int c = 0; c < D; c++) row.b.push_back(w2[((size_t)g * F + f) * D + c]);
        std::vector<float> got(o.begin() + (size_t)r * D, o.begin() + (size_t)(r + 1) * D);
        if (!check("moe_down_mfma row " + std::to_string(r), row, got)) bad++;
    }
}

using AttentionKernel = void (*)(const float*, const float*, const float*, const int*, float*, float*, int, int, int, int,
    long long, long long, long long, long long, long long, long long, long long, long long, long long, long long, long long,
    long long, long long, long long, long long, long long, float, float, int, int, int);

void test_attention_case(int B, int H, int Sq, int Sk, int D, float cap, int causal, int coff, int hasMask)
{
    // q, k, v, o laid out [B, S, H, D] (heads interleaved: non-trivial strides); mask [Sq, Sk] broadcast over B and H.
    const long long qb = (long long)Sq * H * D, qh = D, qr = (long long)H * D;
    const long long kb = (long long)Sk * H * D, kh = D, kr = (long long)H * D;
    std::vector<float> q((size_t)B * qb), k((size_t)B * kb), v((size_t)B * kb), o((size_t)B * qb, NAN),
        lse((size_t)B * H * Sq, NAN);
    std::vector<int> mask((size_t)Sq * Sk);
    for (auto* t : {&q, &k, &v})
        for (auto& e : *t) e = (float)uniform(-1.5, 1.5);
    for (auto& m : mask) m = (rng() % 4) != 0;
    for (int i = 0; i < Sq; i += 7)
        for (int j = 0; j < Sk; j++) mask[(size_t)i * Sk + j] = 0;   // some rows with no allowed key
    const float scale = 1.0f / std::sqrt((float)D);

    AttentionKernel kernel = D <= 32 ? mfma_attention_fwd_d32 : D <= 64 ? mfma_attention_fwd_d64
        : D <= 96 ? mfma_attention_fwd_d96 : mfma_attention_fwd_d128;
    aidn_emu::launch({(unsigned)((Sq + 31) / 32), (unsigned)(B * H), 1}, {64, 1, 1}, 64, [&] {
        kernel(q.data(), k.data(), v.data(), mask.data(), o.data(), lse.data(), H, Sq, Sk, D, qb, qh, qr, kb, kh, kr, kb, kh,
            kr, qb, qh, qr, 0, 0, Sk, 1, scale, cap, causal, coff, hasMask);
    });

    g_checks++;
    int bad = 0;
    const double u = std::ldexp(1.0, -24);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int i = 0; i < Sq; i++) {
                std::vector<double> s(Sk);
                std::vector<bool> ok(Sk);
                double m = -INFINITY, sumAbs = 0;
                for (int j = 0; j < Sk; j++) {
                    ok[j] = !(causal && j > i + coff) && !(hasMask && mask[(size_t)i * Sk + j] == 0);
                    double dot = 0, mag = 0;
                    for (int d = 0; d < D; d++) {
                        const double p = (double)(q[b * qb + h * qh + i * qr + d] * scale) * k[b * kb + h * kh + j * kr + d];
                        dot += p;
                        mag += std::fabs(p);
                    }
                    if (cap > 0) dot = cap * std::tanh(dot / cap);
                    s[j] = dot;
                    if (ok[j]) { m = std::max(m, dot); sumAbs = std::max(sumAbs, mag); }
                }
                // Score error (D-term FP32 dot) shifts each weight by that relative amount; the softmax and P.V sums add
                // their own length-Sk rounding.
                const double ds = (D + 2) * u * sumAbs + 4 * u * std::fabs(m == -INFINITY ? 0 : m);
                double l = 0;
                for (int j = 0; j < Sk; j++)
                    if (ok[j]) l += std::exp(s[j] - m);
                const float gotL = lse[((size_t)b * H + h) * Sq + i];
                if (l == 0) {
                    if (!(gotL == -INFINITY)) bad++;
                } else {
                    const double refL = m + std::log(l);
                    if (!(std::fabs(gotL - refL) <= 2 * ds + (Sk + 8) * 4 * u * (1 + std::fabs(refL)))) {
                        if (bad++ < 3) std::fprintf(stderr, "  lse[%d,%d,%d] = %.9g, reference %.9g\n", b, h, i, gotL, refL);
                    }
                }
                for (int d = 0; d < D; d++) {
                    double ref = 0, vmax = 0;
                    for (int j = 0; j < Sk; j++)
                        if (ok[j]) {
                            const double vv = v[b * kb + h * kh + j * kr + d];
                            ref += std::exp(s[j] - m) / l * vv;
                            vmax = std::max(vmax, std::fabs(vv));
                        }
                    const float got = o[b * qb + h * qh + i * qr + d];
                    const double bound = l == 0 ? 0 : vmax * (4 * ds + (Sk + 8) * 4 * u);
                    if (!(std::fabs(got - ref) <= bound)) {
                        if (bad++ < 3) std::fprintf(stderr, "  o[%d,%d,%d,%d] = %.9g, reference %.9g, bound %.3g\n", b, h, i, d, got, ref, bound);
                    }
                }
            }
    char label[160];
    std::snprintf(label, sizeof label, "mfma_attention_fwd B%d H%d Sq%d Sk%d D%d cap %.1f causal %d off %d mask %d", B, H,
        Sq, Sk, D, cap, causal, coff, hasMask);
    if (bad) {
        std::printf("FAIL %s: %d outside the bound\n", label, bad);
        aidn_emu::g_failures++;
    } else {
        std::printf("ok   %s\n", label);
    }
}

void test_attention()
{
    test_attention_case(2, 3, 37, 45, 40, 0.0f, 0, 0, 0);
    test_attention_case(1, 2, 33, 70, 16, 0.0f, 1, 0, 0);
    test_attention_case(1, 2, 40, 29, 64, 5.0f, 1, -3, 1);
    test_attention_case(2, 1, 65, 64, 128, 0.0f, 0, 0, 1);
    test_attention_case(1, 1, 9, 100, 96, 2.5f, 1, 50, 0);
    test_attention_case(1, 1, 1, 1, 1, 0.0f, 0, 0, 0);
}

void test_mcore()
{
    test_moe();
    test_attention();
}

#else

void test_mcore() {}

#endif

} // namespace
