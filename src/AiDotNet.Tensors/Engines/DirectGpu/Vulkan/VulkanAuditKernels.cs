namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// GLSL audit kernels (translated from verified CUDA-C). Validated on Vulkan HW later.
public static class VulkanAuditKernels
{
    public static string ReflectPad1d => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float inp[]; };
layout(set=0, binding=1) buffer B1 { float outp[]; };
layout(push_constant) uniform PC {
    int batch;
    int L;
    int Lp;
    int pad;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= batch*Lp) return;
    int j = idx % Lp; int b = idx / Lp; int src;
    if (j < pad) src = pad - j; else if (j < pad + L) src = j - pad; else src = L - 2 - (j - pad - L);
    outp[idx] = inp[b*L + src];

}";

    public static string StftMagPhase => @"#version 450
layout(local_size_x = 256) in;
" + VulkanGlslKernels.IeeeAtan2Function + @"
layout(set=0, binding=0) buffer B0 { float padded[]; };
layout(set=0, binding=1) buffer B1 { float window[]; };
layout(set=0, binding=2) buffer B2 { float mag[]; };
layout(set=0, binding=3) buffer B3 { float phase[]; };
layout(push_constant) uniform PC {
    int batch;
    int Lp;
    int nFft;
    int hop;
    int numFrames;
    int numFreqs;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int total = batch*numFreqs*numFrames; if (idx >= total) return;
    int frame = idx % numFrames; int tmp = idx / numFrames; int k = tmp % numFreqs; int b = tmp / numFreqs;
    int start = frame * hop; int inOff = b * Lp; float re = 0.0, im = 0.0;
    // Twiddle from the integer phase m = k*i mod nFft (#1680): the angle stays in [-pi, pi] and the quarter
    // turns are exact, as an FFT's are. cos/sin of -2*pi*k*i/nFft, with |angle| up to pi*nFft, left the DC and
    // Nyquist bins of a real frame a spurious imaginary part: a wrong phase there, amplified by 1/|C| in its gradient.
    float tw = -2.0 * float(M_PI) / float(nFft); int m = 0;
    for (int i = 0; i < nFft; i++) {
        float x = padded[inOff + start + i] * window[i];
        float c; float s;
        if (m == 0) { c = 1.0; s = 0.0; }
        else if (2 * m == nFft) { c = -1.0; s = 0.0; }
        else if (4 * m == nFft) { c = 0.0; s = -1.0; }
        else if (4 * m == 3 * nFft) { c = 0.0; s = 1.0; }
        else { float a = tw * float((2 * m > nFft ? m - nFft : m)); c = cos(a); s = sin(a); }
        re += x * c; im += x * s;
        m += k; if (m >= nFft) m -= nFft;
    }
    int outOff = b*numFreqs*numFrames + k*numFrames + frame;
    mag[outOff] = sqrt(re*re + im*im); phase[outOff] = ieee_atan2(im, re);

}";

    public static string PhaseVocoder => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float mag[]; };
layout(set=0, binding=1) buffer B1 { float phase[]; };
layout(set=0, binding=2) buffer B2 { float newMag[]; };
layout(set=0, binding=3) buffer B3 { float newPhase[]; };
layout(push_constant) uniform PC {
    int leading;
    int numFrames;
    int numFreqs;
    int outFrames;
    float rate;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    // Layout is [numFreqs, numFrames] — TIME contiguous-inner, matching BuildSpectrum and
    // CpuEngine's vocoder. The old outer-axis reading interpolated across frequency bins.
    //
    // The thread index also used blockIdx/blockDim/threadIdx — CUDA builtins that do not exist in
    // GLSL, so this shader could not have compiled. Uses gl_GlobalInvocationID as the other Vulkan
    // kernels in this file do.
    int idx = int(gl_GlobalInvocationID.x); if (idx >= leading*numFreqs) return;
    int f = idx % numFreqs; int b = idx / numFreqs;
    int row = b*numFreqs*numFrames + f*numFrames;
    int outRow = b*numFreqs*outFrames + f*outFrames;
    float accPhase = 0.0;
    for (int t = 0; t < outFrames; t++) {
        float srcT = float(t) * rate; int t0 = int(floor(srcT));
        if (t0 > numFrames-1) t0 = numFrames-1;
        int t1 = min(t0+1, numFrames-1); float frac = srcT - float(t0);
        float m0 = mag[row + t0]; float m1 = mag[row + t1];
        newMag[outRow + t] = (1.0-frac)*m0 + frac*m1;
        float dp = 0.0;
        if (t0+1 < numFrames) { dp = phase[row + t0 + 1] - phase[row + t0]; dp -= 2.0*float(M_PI) * round(dp/(2.0*float(M_PI))); }
        accPhase += dp; newPhase[outRow + t] = accPhase;
    }

}";

    public static string BuildSpectrum => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float mag[]; };
layout(set=0, binding=1) buffer B1 { float phase[]; };
layout(set=0, binding=2) buffer B2 { float specRe[]; };
layout(set=0, binding=3) buffer B3 { float specIm[]; };
layout(push_constant) uniform PC {
    int batch;
    int numFreqs;
    int numFrames;
    int nFft;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= batch*numFrames) return;
    int frame = idx % numFrames; int b = idx / numFrames; int magOff = b*numFreqs*numFrames; int specOff = idx * nFft;
    for (int k = 0; k < nFft; k++) { specRe[specOff+k] = 0.0; specIm[specOff+k] = 0.0; }
    for (int k = 0; k < numFreqs && k < nFft; k++) { float m = mag[magOff + k*numFrames + frame]; float p = phase[magOff + k*numFrames + frame]; specRe[specOff+k] = m*cos(p); specIm[specOff+k] = m*sin(p); }
    for (int k = 1; k < numFreqs - 1; k++) { int dst = nFft - k; if (dst >= 0 && dst < nFft && k < nFft) { specRe[specOff+dst] = specRe[specOff+k]; specIm[specOff+dst] = -specIm[specOff+k]; } }

}";

    public static string IstftFromSpectrum => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float specRe[]; };
layout(set=0, binding=1) buffer B1 { float specIm[]; };
layout(set=0, binding=2) buffer B2 { float window[]; };
layout(set=0, binding=3) buffer B3 { float result[]; };
layout(set=0, binding=4) buffer B4 { float windowSum[]; };
layout(push_constant) uniform PC {
    int batch;
    int numFrames;
    int nFft;
    int hop;
    int outputLength;
    int center;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int total = batch*outputLength; if (idx >= total) return;
    int outIdx = idx % outputLength; int b = idx / outputLength; float resultAcc = 0.0; float windowAcc = 0.0;
    for (int frame = 0; frame < numFrames; frame++) {
        // No max(0, ..) — see CpuEngine.ISTFT: clamping SHIFTS the frames whose centre precedes sample 0
        // instead of trimming them, wrecking the head and collapsing the window sum to ~1e-8.
        int writeStart = center != 0 ? frame*hop - nFft/2 : frame*hop; int i = outIdx - writeStart;
        if (i >= 0 && i < nFft) {
            int specOff = (b*numFrames + frame) * nFft; float acc = 0.0;
            for (int k = 0; k < nFft; k++) { float a = 2.0*float(M_PI)*float(k)*float(i)/float(nFft); acc += specRe[specOff+k]*cos(a) - specIm[specOff+k]*sin(a); }
            float w = window[i]; resultAcc += acc*(1.0/float(nFft))*w; windowAcc += w*w;
        }
    }
    result[idx] = resultAcc; windowSum[idx] = windowAcc;

}";

    public static string StftBackwardFrames => KernelSourceResources.Read("Spectral.stft_backward_frames.glsl");

    public static string StftBackwardSignal => KernelSourceResources.Read("Spectral.stft_backward_signal.glsl");

    public static string StftBackwardWindow => KernelSourceResources.Read("Spectral.stft_backward_window.glsl");

    public static string IstftNormalize => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float result[]; };
layout(set=0, binding=1) buffer B1 { float windowSum[]; };
layout(push_constant) uniform PC {
    int total;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= total) return;
    float ws = windowSum[idx]; if (ws > 1e-8) result[idx] = result[idx] / ws;

}";

    public static string LogicalOp => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float a[]; };
layout(set=0, binding=1) buffer B1 { float b[]; };
layout(set=0, binding=2) buffer B2 { float outValues[]; };
layout(push_constant) uniform PC {
    int mode;
    int n;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int i = int(gl_GlobalInvocationID.x); if (i >= n) return;
    bool ba = (a[i] != 0.0); bool bb = (b[i] != 0.0);
    bool r = (mode == 0) ? (ba && bb) : (mode == 1) ? (ba || bb) : (ba != bb);
    outValues[i] = r ? 1.0 : 0.0;

}";

    public static string LogicalNot => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float a[]; };
layout(set=0, binding=1) buffer B1 { float outValues[]; };
layout(push_constant) uniform PC {
    int n;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int i = int(gl_GlobalInvocationID.x); if (i >= n) return;
    outValues[i] = (a[i] != 0.0) ? 0.0 : 1.0;

}";

    public static string ShiftedDiff => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float x[]; };
layout(set=0, binding=1) buffer B1 { float mask[]; };
layout(push_constant) uniform PC {
    int n;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int i = int(gl_GlobalInvocationID.x); if (i >= n) return;
    mask[i] = (i == 0 || x[i] != x[i-1]) ? 1.0 : 0.0;

}";

    public static string MasksToBoxes => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float masks[]; };
layout(set=0, binding=1) buffer B1 { float outValues[]; };
layout(push_constant) uniform PC {
    int N;
    int H;
    int W;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int n = int(gl_GlobalInvocationID.x); if (n >= N) return;
    int xMin = W, yMin = H, xMax = -1, yMax = -1; int planeOff = n * H * W;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (masks[planeOff + y*W + x] != 0.0) { if (x<xMin)xMin=x; if (x>xMax)xMax=x; if (y<yMin)yMin=y; if (y>yMax)yMax=y; }
    int o = n * 4;
    if (xMax < 0) { outValues[o]=0.0; outValues[o+1]=0.0; outValues[o+2]=0.0; outValues[o+3]=0.0; }
    else { outValues[o]=float(xMin); outValues[o+1]=float(yMin); outValues[o+2]=float(xMax); outValues[o+3]=float(yMax); }

}";

    public static string PairwiseIou => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float boxes[]; };
layout(set=0, binding=1) buffer B1 { float iou[]; };
layout(push_constant) uniform PC {
    int N;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= N*N) return; int j = idx % N; int i = idx / N;
    float ix1=boxes[i*4],iy1=boxes[i*4+1],ix2=boxes[i*4+2],iy2=boxes[i*4+3];
    float jx1=boxes[j*4],jy1=boxes[j*4+1],jx2=boxes[j*4+2],jy2=boxes[j*4+3];
    float ai=max(0.0,ix2-ix1)*max(0.0,iy2-iy1); float aj=max(0.0,jx2-jx1)*max(0.0,jy2-jy1);
    float iw=max(0.0,min(ix2,jx2)-max(ix1,jx1)); float ih=max(0.0,min(iy2,jy2)-max(iy1,jy1));
    float inter=iw*ih; float uni=ai+aj-inter; iou[idx]=(uni>0.0)?inter/uni:0.0;

}";

    public static string Histogramdd => @"#version 450
layout(local_size_x = 256) in;
// Adds a float to a uint-viewed buffer element with compare-and-swap: portable where float atomics are not.
#define ATOMIC_ADD_FLOAT(buf, index, value) { int aafIndex = (index); float aafValue = (value); uint aafExpected = buf[aafIndex]; while (true) { uint aafActual = atomicCompSwap(buf[aafIndex], aafExpected, floatBitsToUint(uintBitsToFloat(aafExpected) + aafValue)); if (aafActual == aafExpected) break; aafExpected = aafActual; } }
layout(set=0, binding=0) buffer B0 { float samples[]; };
layout(set=0, binding=1) buffer B1 { uint hist[]; };
layout(set=0, binding=2) buffer B2 { int bins[]; };
layout(set=0, binding=3) buffer B3 { float mins[]; };
layout(set=0, binding=4) buffer B4 { float maxs[]; };
layout(push_constant) uniform PC {
    int n;
    int d;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int i = int(gl_GlobalInvocationID.x); if (i >= n) return; int linIdx = 0; int valid = 1;
    for (int k = 0; k < d; k++) { float v = samples[i*d + k]; float mn = mins[k]; float mx = maxs[k]; if (!(v >= mn && v <= mx)) { valid = 0; break; } int kIdx; if (v == mx) { kIdx = bins[k] - 1; } else { float width = (mx - mn) / float(bins[k]); kIdx = int(floor((v - mn) / width)); if (kIdx >= bins[k]) kIdx = bins[k] - 1; if (kIdx < 0) kIdx = 0; } linIdx = linIdx * bins[k] + kIdx; }
    if (valid != 0) ATOMIC_ADD_FLOAT(hist, linIdx, 1.0);

}";

    public static string GridsampleBackwardInput => @"#version 450
layout(local_size_x = 256) in;
// Adds a float to a uint-viewed buffer element with compare-and-swap: portable where float atomics are not.
#define ATOMIC_ADD_FLOAT(buf, index, value) { int aafIndex = (index); float aafValue = (value); uint aafExpected = buf[aafIndex]; while (true) { uint aafActual = atomicCompSwap(buf[aafIndex], aafExpected, floatBitsToUint(uintBitsToFloat(aafExpected) + aafValue)); if (aafActual == aafExpected) break; aafExpected = aafActual; } }
layout(set=0, binding=0) buffer B0 { float gradOut[]; };
layout(set=0, binding=1) buffer B1 { float grid[]; };
layout(set=0, binding=2) buffer B2 { uint gradIn[]; };
layout(push_constant) uniform PC {
    int batch;
    int H;
    int W;
    int C;
    int outH;
    int outW;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int total = batch*outH*outW*C; if (idx >= total) return;
    int ow = idx % outW; int tmp = idx / outW; int oh = tmp % outH; tmp /= outH; int c = tmp % C; int b = tmp / C;
    int gridBase = ((b*outH + oh)*outW + ow)*2; float gx = grid[gridBase]; float gy = grid[gridBase+1];
    float srcH = (gy + 1.0) * 0.5 * float((H - 1)); float srcW = (gx + 1.0) * 0.5 * float((W - 1));
    // #1134: false for a NaN or infinite point, which passes no gradient; the bit test keeps fast math from folding it.
    // At exactly -1 the output is 0 but its derivative is not (the corner at index 0 is in range), so -1 is included.
    if (!(srcH >= -1.0 && srcH < float(H) && srcW >= -1.0 && srcW < float(W) && (floatBitsToUint(srcH) & 0x7FFFFFFFu) < 0x7F800000u && (floatBitsToUint(srcW) & 0x7FFFFFFFu) < 0x7F800000u)) return;
    int h0 = int(floor(srcH)); int h1 = h0 + 1; int w0 = int(floor(srcW)); int w1 = w0 + 1;
    float lh = srcH - float(h0); float lw = srcW - float(w0); float g = gradOut[idx];
    if (h0>=0 && h0<H && w0>=0 && w0<W) ATOMIC_ADD_FLOAT(gradIn, ((b*C+c)*H+h0)*W+w0, g*(1.0-lh)*(1.0-lw));
    if (h0>=0 && h0<H && w1>=0 && w1<W) ATOMIC_ADD_FLOAT(gradIn, ((b*C+c)*H+h0)*W+w1, g*(1.0-lh)*lw);
    if (h1>=0 && h1<H && w0>=0 && w0<W) ATOMIC_ADD_FLOAT(gradIn, ((b*C+c)*H+h1)*W+w0, g*lh*(1.0-lw));
    if (h1>=0 && h1<H && w1>=0 && w1<W) ATOMIC_ADD_FLOAT(gradIn, ((b*C+c)*H+h1)*W+w1, g*lh*lw);

}";

    public static string GridsampleBackwardGrid => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float gradOut[]; };
layout(set=0, binding=1) buffer B1 { float inputValues[]; };
layout(set=0, binding=2) buffer B2 { float grid[]; };
layout(set=0, binding=3) buffer B3 { float gradGrid[]; };
layout(push_constant) uniform PC {
    int batch;
    int H;
    int W;
    int C;
    int outH;
    int outW;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= batch*outH*outW) return;
    int ow = idx % outW; int tmp = idx / outW; int oh = tmp % outH; int b = tmp / outH;
    int gridBase = ((b*outH+oh)*outW+ow)*2; float gx = grid[gridBase]; float gy = grid[gridBase+1];
    float srcH = (gy+1.0)*0.5*float((H-1)); float srcW = (gx+1.0)*0.5*float((W-1));
    float gradGx = 0.0; float gradGy = 0.0;
    // #1134: false for a NaN or infinite point, which passes no gradient; the bit test keeps fast math from folding it.
    // At exactly -1 the output is 0 but its derivative is not (the corner at index 0 is in range), so -1 is included.
    if (srcH >= -1.0 && srcH < float(H) && srcW >= -1.0 && srcW < float(W) && (floatBitsToUint(srcH) & 0x7FFFFFFFu) < 0x7F800000u && (floatBitsToUint(srcW) & 0x7FFFFFFFu) < 0x7F800000u) {
        int h0 = int(floor(srcH)); int h1 = h0+1; int w0 = int(floor(srcW)); int w1 = w0+1;
        float lh = srcH-float(h0); float lw = srcW-float(w0);
        bool in00 = (h0>=0&&h0<H&&w0>=0&&w0<W); bool in01 = (h0>=0&&h0<H&&w1>=0&&w1<W);
        bool in10 = (h1>=0&&h1<H&&w0>=0&&w0<W); bool in11 = (h1>=0&&h1<H&&w1>=0&&w1<W);
        for (int c = 0; c < C; c++) {
            float v00 = in00 ? inputValues[((b*C+c)*H+h0)*W+w0] : 0.0; float v01 = in01 ? inputValues[((b*C+c)*H+h0)*W+w1] : 0.0;
            float v10 = in10 ? inputValues[((b*C+c)*H+h1)*W+w0] : 0.0; float v11 = in11 ? inputValues[((b*C+c)*H+h1)*W+w1] : 0.0;
            float dH = (1.0-lw)*(v10-v00) + lw*(v11-v01); float dW = (1.0-lh)*(v01-v00) + lh*(v11-v10);
            float go = gradOut[((b*C+c)*outH+oh)*outW+ow];
            gradGx += go * dW * float((W-1))*0.5; gradGy += go * dH * float((H-1))*0.5;
        }
    }
    gradGrid[gridBase] = gradGx; gradGrid[gridBase+1] = gradGy;

}";

    public static string TakeAlongDimF => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float inputValues[]; };
layout(set=0, binding=1) buffer B1 { float indices[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int outerSize;
    int axisOut;
    int innerSize;
    int axisIn;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int total = outerSize*axisOut*innerSize; if (idx >= total) return;
    int inner = idx % innerSize; int outer = (idx / innerSize) / axisOut; int srcJ = int(indices[idx]);
    if (srcJ < 0 || srcJ >= axisIn) { outputValues[idx] = 0.0; return; }
    outputValues[idx] = inputValues[(outer * axisIn + srcJ) * innerSize + inner];

}";

    public static string Cross3 => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float a[]; };
layout(set=0, binding=1) buffer B1 { float b[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int outerSize;
    int innerSize;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= outerSize * innerSize) return;
    int inner = idx % innerSize; int outer = idx / innerSize; int p = outer * 3 * innerSize + inner;
    float a0=a[p],a1=a[p+innerSize],a2=a[p+2*innerSize]; float b0=b[p],b1=b[p+innerSize],b2=b[p+2*innerSize];
    outputValues[p]=a1*b2-a2*b1; outputValues[p+innerSize]=a2*b0-a0*b2; outputValues[p+2*innerSize]=a0*b1-a1*b0;

}";

    public static string Ldexp => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float inputValues[]; };
layout(set=0, binding=1) buffer B1 { int exponents[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int size;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= size) return; outputValues[idx] = ldexp(inputValues[idx], exponents[idx]);

}";

    public static string Kron2d => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float a[]; };
layout(set=0, binding=1) buffer B1 { float b[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int am;
    int an;
    int bp;
    int bq;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int outCols = an*bq; int total=(am*bp)*outCols; if (idx>=total) return;
    int oc=idx%outCols; int orow=idx/outCols; int i=orow/bp; int k=orow%bp; int j=oc/bq; int l=oc%bq;
    outputValues[idx] = a[i*an+j] * b[k*bq+l];

}";

    public static string SearchSorted => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float seq[]; };
layout(set=0, binding=1) buffer B1 { float values[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int seqLen;
    int numValues;
    int right;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= numValues) return; float v = values[idx]; int lo=0, hi=seqLen;
    // torch.searchsorted moves right on !(seq[mid] >= v) (!(seq[mid] > v) for right), so every comparison with a NaN
    // moves right; the NaN test reads the bits so the compiler cannot fold it away.
    bool vNan = (floatBitsToUint(v) & 0x7FFFFFFFu) > 0x7F800000u;
    while (lo < hi) { int mid=(lo+hi)>>1; float s=seq[mid]; bool nan=vNan||((floatBitsToUint(s)&0x7FFFFFFFu)>0x7F800000u); bool cond=nan||((right!=0)?(s<=v):(s<v)); if (cond) lo=mid+1; else hi=mid; }
    outputValues[idx] = float(lo);

}";

    public static string NextAfter => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float a[]; };
layout(set=0, binding=1) buffer B1 { float b[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int size;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx >= size) return; float av=a[idx], bv=b[idx];
    uint ua=floatBitsToUint(av), ub=floatBitsToUint(bv);
    bool aNan=(((ua>>23)&0xFFu)==0xFFu)&&((ua&0x7FFFFFu)!=0u); bool bNan=(((ub>>23)&0xFFu)==0xFFu)&&((ub&0x7FFFFFu)!=0u);
    if (aNan||bNan) { outputValues[idx]=uintBitsToFloat(0x7FC00000u); return; }
    if (av==bv) { outputValues[idx]=bv; return; }
    if (av==0.0) { outputValues[idx]=uintBitsToFloat(bv>0.0?0x00000001u:0x80000001u); return; }
    uint r=ua;
    if (bv>av) r=(av>0.0)?(r+1u):(r-1u); else r=(av>0.0)?(r-1u):(r+1u);
    outputValues[idx]=uintBitsToFloat(r);

}";

    public static string IndexWrite => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float outputValues[]; };
layout(set=0, binding=1) buffer B1 { int indices[]; };
layout(set=0, binding=2) buffer B2 { float source[]; };
layout(push_constant) uniform PC {
    float fillValue;
    int mode;
    int outerSize;
    int idxAxis;
    int innerSize;
    int dstAxis;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int total=outerSize*dstAxis*innerSize; if (idx>=total) return;
    int inner=idx%innerSize; int dstJ=(idx/innerSize)%dstAxis; int outer=(idx/innerSize)/dstAxis; int last=-1;
    for (int j=0;j<idxAxis;j++) if (indices[j]==dstJ) last=j;
    if (last<0) return;
    outputValues[idx]=(mode==0)?source[(outer*idxAxis+last)*innerSize+inner]:fillValue;

}";

    public static string Cdist => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float x1[]; };
layout(set=0, binding=1) buffer B1 { float x2[]; };
layout(set=0, binding=2) buffer B2 { float outputValues[]; };
layout(push_constant) uniform PC {
    int m;
    int n;
    int d;
    float p;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx>=m*n) return; int j=idx%n; int i=idx/n; float sum=0.0;
    for (int k=0;k<d;k++){ float diff=abs(x1[i*d+k]-x2[j*d+k]); if (p==1.0) sum+=diff; else if (p==2.0) sum+=diff*diff; else if (p==0.0) sum+=(diff!=0.0)?1.0:0.0; else if (p<0.0) sum=(diff>sum||(floatBitsToUint(diff)&0x7FFFFFFFu)>0x7F800000u)?diff:sum; else sum+=pow(diff,p); }
    outputValues[idx]=(p==1.0||p==0.0||p<0.0)?sum:(p==2.0)?sqrt(sum):pow(sum,1.0/p);

}";

    public static string Pdist => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float inputValues[]; };
layout(set=0, binding=1) buffer B1 { float outputValues[]; };
layout(push_constant) uniform PC {
    int n;
    int d;
    float p;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int flatIndex = int(gl_GlobalInvocationID.x); if (flatIndex>=n*n) return; int j=flatIndex%n; int i=flatIndex/n; if (i>=j) return; float sum=0.0;
    for (int k=0;k<d;k++){ float diff=abs(inputValues[i*d+k]-inputValues[j*d+k]); if (p==1.0) sum+=diff; else if (p==2.0) sum+=diff*diff; else if (p==0.0) sum+=(diff!=0.0)?1.0:0.0; else if (p<0.0) sum=(diff>sum||(floatBitsToUint(diff)&0x7FFFFFFFu)>0x7F800000u)?diff:sum; else sum+=pow(diff,p); }
    float dist=(p==1.0||p==0.0||p<0.0)?sum:(p==2.0)?sqrt(sum):pow(sum,1.0/p); int outIdx=i*n-(i*(i+1))/2+(j-i-1); outputValues[outIdx]=dist;

}";

    public static string Histc => @"#version 450
layout(local_size_x = 256) in;
// Adds a float to a uint-viewed buffer element with compare-and-swap: portable where float atomics are not.
#define ATOMIC_ADD_FLOAT(buf, index, value) { int aafIndex = (index); float aafValue = (value); uint aafExpected = buf[aafIndex]; while (true) { uint aafActual = atomicCompSwap(buf[aafIndex], aafExpected, floatBitsToUint(uintBitsToFloat(aafExpected) + aafValue)); if (aafActual == aafExpected) break; aafExpected = aafActual; } }
layout(set=0, binding=0) buffer B0 { float inputValues[]; };
layout(set=0, binding=1) buffer B1 { uint hist[]; };
layout(push_constant) uniform PC {
    int n;
    int bins;
    float mn;
    float mx;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx>=n) return; float x=inputValues[idx]; if (!(x>=mn&&x<=mx)) return;
    float bw=(mx-mn)/float(bins); int b=int(((x-mn)/bw)); if (b>=bins) b=bins-1; if (b<0) b=0; ATOMIC_ADD_FLOAT(hist, b, 1.0);

}";

    public static string BitonicStep => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float values[]; };
layout(set=0, binding=1) buffer B1 { float indices[]; };
layout(push_constant) uniform PC {
    int rowLen;
    int k;
    int j;
    int numRows;
    int descending;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

// torch's total order, as the CUDA kernel's parity210_sorts_before: padding (index < 0) after every real element; NaN
// after every number ascending and before every number descending; equal values (-0 equals +0) by original index, so
// the sort is stable. Keying NaN as +inf instead tied it with +inf and with the padding of ascending rows.
bool p210_isnan(float x) { uint u = floatBitsToUint(x); return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u; }
bool p210_sorts_before(float va, float ia, float vb, float ib) {
    bool pa = ia < 0.0, pb = ib < 0.0;
    if (pa != pb) return pb;
    if (pa) return false;
    bool na = p210_isnan(va), nb = p210_isnan(vb);
    if (na != nb) return descending != 0 ? na : nb;
    if (!na && va != vb) return descending != 0 ? (va > vb) : (va < vb);
    return ia < ib;
}

void main() {

    int gid = int(gl_GlobalInvocationID.x); if (gid>=numRows*rowLen) return; int i=gid%rowLen; int ixj=i^j; if (ixj<=i) return;
    int base=(gid/rowLen)*rowLen; float a=values[base+i], b=values[base+ixj]; float ia=indices[base+i], ib=indices[base+ixj];
    bool up=((i&k)==0);
    bool doSwap = up ? p210_sorts_before(b, ib, a, ia) : p210_sorts_before(a, ia, b, ib);
    if (doSwap) { values[base+i]=b; values[base+ixj]=a; indices[base+i]=ib; indices[base+ixj]=ia; }

}";

    /// <summary>
    /// Packs split real/imag buffers into one interleaved [re0, im0, re1, im1, ...] buffer.
    /// </summary>
    /// <remarks>
    /// Cannot be composed from CopyRows: that expresses real -> interleaved[2i] (srcRowLen 1, dstRowLen 2)
    /// but has no destination offset, so imag -> interleaved[2i+1] is inexpressible. Hence a shader.
    /// </remarks>
    public static string InterleaveComplex => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float real[]; };
layout(set=0, binding=1) buffer B1 { float imag[]; };
layout(set=0, binding=2) buffer B2 { float interleaved[]; };
layout(push_constant) uniform PC { int n; };

void main() {
    int gid = int(gl_GlobalInvocationID.x); if (gid>=n) return;
    interleaved[2*gid]   = real[gid];
    interleaved[2*gid+1] = imag[gid];
}";

    /// <summary>Splits an interleaved complex buffer into separate real/imag buffers.</summary>
    public static string DeinterleaveComplex => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float interleaved[]; };
layout(set=0, binding=1) buffer B1 { float real[]; };
layout(set=0, binding=2) buffer B2 { float imag[]; };
layout(push_constant) uniform PC { int n; };

void main() {
    int gid = int(gl_GlobalInvocationID.x); if (gid>=n) return;
    real[gid] = interleaved[2*gid];
    imag[gid] = interleaved[2*gid+1];
}";

    public static string CopyRows => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float src[]; };
layout(set=0, binding=1) buffer B1 { float dst[]; };
layout(push_constant) uniform PC {
    int srcRowLen;
    int dstRowLen;
    int numRows;
    int copyLen;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int gid = int(gl_GlobalInvocationID.x); if (gid>=numRows*copyLen) return; int i=gid%copyLen; int r=gid/copyLen; dst[r*dstRowLen+i]=src[r*srcRowLen+i];

}";

    // bf16 -> fp32 (exact): element i is the low (even i) or high (odd i) 16 bits of 32-bit word i / 2.
    public static string Bf16ToFloat => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { uint words[]; };
layout(set=0, binding=1) buffer B1 { float outputValues[]; };
layout(push_constant) uniform PC {
    int n;
};

void main() {
    int gid = int(gl_GlobalInvocationID.x); if (gid >= n) return; uint w = words[gid >> 1];
    outputValues[gid] = uintBitsToFloat((((gid & 1) != 0) ? (w >> 16) : (w & 0xFFFFu)) << 16);
}";

    public static string Int32ToFloat => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { int raw[]; };
layout(set=0, binding=1) buffer B1 { float outputValues[]; };
layout(push_constant) uniform PC {
    int n;
};

void main() {
    int gid = int(gl_GlobalInvocationID.x); if (gid >= n) return; outputValues[gid] = float(raw[gid]);
}";

    public static string ScatterPositions => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float outputValues[]; };
layout(push_constant) uniform PC {
    int srcDim;
    int inner;
    int n;
};

void main() {
    int gid = int(gl_GlobalInvocationID.x); if (gid >= n) return; outputValues[gid] = float((gid / inner) % srcDim);
}";

    public static string IotaPad => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float idx[]; };
layout(push_constant) uniform PC {
    int L;
    int P;
    int numRows;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int gid = int(gl_GlobalInvocationID.x); if (gid>=numRows*P) return; int i=gid%P; idx[gid]=(i<L)?float(i):-1.0;

}";

    public static string HsoftmaxPaths => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float acts[]; };
layout(set=0, binding=1) buffer B1 { float outValues[]; };
layout(push_constant) uniform PC {
    int rows;
    int treeDepth;
    int numClasses;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx>=rows*numClasses) return; int c=idx%numClasses; int r=idx/numClasses; int gbase=r*treeDepth; float prob=1.0; int node=1;
    for (int level=0; level<treeDepth; level++) { int sh=treeDepth-level-1; bool goRight=sh<32 && (c&(1<<sh))!=0; /* a shift >= 32 is undefined (drivers mask it), bits past 31 are 0 */ float g=1.0/(1.0+exp(-acts[gbase+level])); prob*=goRight?g:(1.0-g); node=node*2+(goRight?1:0); if (node>=numClasses) break; }
    outValues[idx]=prob;

}";

    public static string Isin => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float elements[]; };
layout(set=0, binding=1) buffer B1 { float sortedTest[]; };
layout(set=0, binding=2) buffer B2 { float mask[]; };
layout(push_constant) uniform PC {
    int numElements;
    int testLen;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx>=numElements) return; float v=elements[idx]; int lo=0, hi=testLen;
    while (lo<hi) { int mid=(lo+hi)>>1; if (sortedTest[mid]<v) lo=mid+1; else hi=mid; } mask[idx]=(lo<testLen&&sortedTest[lo]==v)?1.0:0.0;

}";

    public static string CopyBlock2d => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float block[]; };
layout(set=0, binding=1) buffer B1 { float outputValues[]; };
layout(push_constant) uniform PC {
    int blockRows;
    int blockCols;
    int totalCols;
    int rowOff;
    int colOff;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx>=blockRows*blockCols) return; int j=idx%blockCols; int i=idx/blockCols; outputValues[(rowOff+i)*totalCols+(colOff+j)]=block[i*blockCols+j];

}";

    public static string ScatterReduce => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { uint outputValues[]; };
layout(set=0, binding=1) buffer B1 { float source[]; };
layout(set=0, binding=2) buffer B2 { int indexb[]; };
layout(push_constant) uniform PC { int outerSize; int srcDim; int dstDim; int innerSize; int mode; };
void main() {
    int idx = int(gl_GlobalInvocationID.x); int total = outerSize*srcDim*innerSize; if (idx>=total) return;
    int inner=idx%innerSize; int tmp=idx/innerSize; int outer=tmp/srcDim; int t=indexb[idx];
    if (t<0||t>=dstDim) return; int dst=(outer*dstDim+t)*innerSize+inner; float val=source[idx];
    uint old=outputValues[dst]; bool ok=false;
    while(!ok){ float pf=uintBitsToFloat(old); float nv=(mode==0)?(pf+val):(mode==1)?(pf*val):(mode==2)?max(pf,val):min(pf,val);
        uint des=floatBitsToUint(nv); uint prev=atomicCompSwap(outputValues[dst], old, des); ok=(prev==old); old=prev; }
}
";

    public static string Unfold => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float src[]; };
layout(set=0, binding=1) buffer B1 { float dst[]; };
layout(push_constant) uniform PC {
    int outerSize;
    int dimSize;
    int innerSize;
    int nWindows;
    int size;
    int step;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); int total=outerSize*nWindows*innerSize*size; if (idx>=total) return; int s=idx%size; int tmp=idx/size; int inner=tmp%innerSize; tmp/=innerSize; int w=tmp%nWindows; int outer=tmp/nWindows;
    dst[idx]=src[(outer*dimSize+(w*step+s))*innerSize+inner];

}";

    public static string ClassifyFloat => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float a[]; };
layout(set=0, binding=1) buffer B1 { float result[]; };
layout(push_constant) uniform PC {
    int mode;
    int size;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}

void main() {

    int idx = int(gl_GlobalInvocationID.x); if (idx>=size) return; uint bits=floatBitsToUint(a[idx]); uint expo=(bits>>23)&0xFFu; uint mant=bits&0x7FFFFFu;
    // GLSL converts no bool to int implicitly, and reserves the old buffer name: both kept this from compiling.
    bool isNan=(expo==0xFFu)&&(mant!=0u); bool isInf=(expo==0xFFu)&&(mant==0u); float r;
    if (mode==0) r=isNan?1.0:0.0; else if (mode==1) r=isInf?1.0:0.0; else r=(!isNan&&!isInf)?1.0:0.0; result[idx]=r;

}";

    public static string Zeta => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float x[]; };
layout(set=0, binding=1) buffer B1 { float q[]; };
layout(set=0, binding=2) buffer B2 { float outValues[]; };
layout(push_constant) uniform PC {
    int size;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}


float p210_zeta_scalar(float x, float q) {
    if (x == 1.0) return P210_INF;
    if (q <= 0.0 && q == floor(q)) return P210_INF;
    float sum = 0.0;
    for (int k = 0; k < 12; k++) sum += pow(q + float(k), -x);
    float Nq = 12.0 + q; float lnNq = log(Nq);
    float cont = exp((1.0 - x) * lnNq) / (x - 1.0);
    float halfTerm = 0.5 * exp(-x * lnNq);
    float[8] b2k = float[8](1.0/6.0, -1.0/30.0, 1.0/42.0, -1.0/30.0, 5.0/66.0, -691.0/2730.0, 7.0/6.0, -3617.0/510.0);
    float[8] fact2k = float[8](2.0, 24.0, 720.0, 40320.0, 3628800.0, 479001600.0, 87178291200.0, 20922789888000.0);
    float corr = 0.0; float xPow = exp(-x * lnNq) / Nq; float invNq2 = 1.0 / (Nq * Nq); float rising = x;
    for (int j = 1; j <= 8; j++) {
        if (j > 1) { rising *= (x + 2.0*float(j-1) - 2.0) * (x + 2.0*float(j-1) - 1.0); xPow *= invNq2; }
        corr += (b2k[j-1] / fact2k[j-1]) * rising * xPow;
    }
    return sum + cont + halfTerm + corr;
}

void main() {

    int i = int(gl_GlobalInvocationID.x); if (i>=size) return; outValues[i]=p210_zeta_scalar(x[i], q[i]);

}";

    public static string Polygamma => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float x[]; };
layout(set=0, binding=1) buffer B1 { float outValues[]; };
layout(push_constant) uniform PC {
    int n;
    int size;
};

#define M_PI 3.14159265358979323846
#define P210_INF (uintBitsToFloat(0x7F800000u))
float p210_lgamma(float x) {
    float[9] c = float[9](0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7);
    float xx = x - 1.0; float a = c[0]; float t = xx + 7.5;
    for (int i = 1; i < 9; i++) a += c[i] / (xx + float(i));
    return 0.5*log(2.0*M_PI) + (xx+0.5)*log(t) - t + log(a);
}


float p210_polygamma_scalar(int n, float x) {
    if (x <= 0.0 && x == floor(x)) return P210_INF;
    float recurrence = 0.0; float xd = x; int signN = (n & 1) == 1 ? 1 : -1;
    while (xd < 10.0) { recurrence += float(signN) * exp(p210_lgamma(float(n+1)) - float(n+1) * log(xd)); xd += 1.0; }
    float lnX = log(xd);
    float asympt = exp(p210_lgamma(float(n)) - float(n) * lnX) + 0.5 * exp(p210_lgamma(float(n+1)) - float(n+1) * lnX);
    float[8] b2k = float[8](1.0/6.0, -1.0/30.0, 1.0/42.0, -1.0/30.0, 5.0/66.0, -691.0/2730.0, 7.0/6.0, -3617.0/510.0);
    float invX2 = 1.0 / (xd * xd); float xPow = exp(-float(n) * lnX);
    for (int k = 1; k <= 8; k++) { xPow *= invX2; asympt += b2k[k-1] * exp(p210_lgamma(float(2*k+n)) - p210_lgamma(float(2*k+1))) * xPow; }
    return recurrence + float(signN) * asympt;
}

void main() {

    int i = int(gl_GlobalInvocationID.x); if (i>=size) return; outValues[i]=p210_polygamma_scalar(n, x[i]);

}";

    // RWKV-7 ""Goose"" generalized delta rule (arXiv:2503.14456 Eq. 17). Sbuf holds, per (b,h), the
    // [d_v, d_k] state followed by the kappaHat / w / a gate vectors (GLSL has no pointers, so the
    // sub-regions are addressed by base index).
    public static string Rwkv7Forward => @"#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer B0 { float R[]; };
layout(set=0, binding=1) buffer B1 { float KAP[]; };
layout(set=0, binding=2) buffer B2 { float KT[]; };
layout(set=0, binding=3) buffer B3 { float V[]; };
layout(set=0, binding=4) buffer B4 { float D[]; };
layout(set=0, binding=5) buffer B5 { float AR[]; };
layout(set=0, binding=6) buffer B6 { float outp[]; };
layout(set=0, binding=7) buffer B7 { float Sbuf[]; };
layout(push_constant) uniform PC {
    int batch;
    int seqLen;
    int modelDim;
    int numHeads;
    int headDim;
};

void main() {

    int bh = int(gl_GlobalInvocationID.x); if (bh>=batch*numHeads) return;
    int b=bh/numHeads; int h=bh%numHeads; int hOff=h*headDim; int hh=headDim*headDim;
    int sB=bh*(hh+3*headDim); int khB=sB+hh; int wB=sB+hh+headDim; int aB=sB+hh+2*headDim;
    for (int i=0;i<hh;i++) Sbuf[sB+i]=0.0;
    for (int t=0;t<seqLen;t++) {
        int baseOff=(b*seqLen+t)*modelDim+hOff;
        float ss=1e-12;
        for (int ki=0;ki<headDim;ki++) { float kp=KAP[baseOff+ki]; ss+=kp*kp; }
        float invN=1.0/sqrt(ss);
        for (int ki=0;ki<headDim;ki++) { Sbuf[khB+ki]=KAP[baseOff+ki]*invN; Sbuf[wB+ki]=exp(-0.60653065971263342/(1.0+exp(-D[baseOff+ki]))); Sbuf[aB+ki]=AR[baseOff+ki]; }
        for (int vi=0;vi<headDim;vi++) {
            int srow=sB+vi*headDim; float p=0.0;
            for (int ki=0;ki<headDim;ki++) p+=Sbuf[srow+ki]*Sbuf[khB+ki];
            float vv=V[baseOff+vi]; float o=0.0;
            for (int ki=0;ki<headDim;ki++) { float sv=Sbuf[srow+ki]*Sbuf[wB+ki]-p*Sbuf[aB+ki]*Sbuf[khB+ki]+vv*KT[baseOff+ki]; Sbuf[srow+ki]=sv; o+=sv*R[baseOff+ki]; }
            outp[baseOff+vi]=o;
        }
    }

}";
}
