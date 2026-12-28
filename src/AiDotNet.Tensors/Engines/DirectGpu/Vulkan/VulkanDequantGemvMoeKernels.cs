namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>
/// Native Vulkan GLSL 450 compute shaders for Block-128 Fast Walsh-Hadamard Transform,
/// Gaussian Lloyd-Max 4/3/2-bit Dequant-GEMV (including 128-bit coalesced INT4 fast path),
/// RMSNorm, SwiGLU, and MoE weighted accumulation. Uses portable 32-bit storage words and unpackHalf2x16.
/// </summary>
internal static class VulkanDequantGemvMoeKernels
{
    private const string CentroidsLm4 = """
const float c_lm4[16] = float[16](
    -2.7326126, -2.0690000, -1.6180000, -1.2562500,
    -0.9424000, -0.6568000, -0.3881000, -0.1284000,
     0.1284000,  0.3881000,  0.6568000,  0.9424000,
     1.2562500,  1.6180000,  2.0690000,  2.7326126);
""";

    private const string CentroidsLm3 = """
const float c_lm3[8] = float[8](
    -2.1519063, -1.3439000, -0.7560000, -0.2450893,
     0.2450893,  0.7560000,  1.3439000,  2.1519063);
""";

    private const string CentroidsLm2 = """
const float c_lm2[4] = float[4](
    -1.5104000, -0.4528000, 0.4528000, 1.5104000);
""";

    private const string HalfLoader = """
float load_scale_f16(uint groupIdx) {
    uint word = scales_u32[groupIdx >> 1u];
    vec2 pair = unpackHalf2x16(word);
    return ((groupIdx & 1u) != 0u) ? pair.y : pair.x;
}
""";

    internal static readonly string BlockRht128Fp32 = """
#version 450
layout(local_size_x = 128) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float signs_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float inv_diag_buf[]; };
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float x_rot_buf[]; };
layout(push_constant) uniform Params { int applyDiagH; int numBlocks; } pm;
shared float smem[128];

void main() {
    uint b = gl_WorkGroupID.x;
    if (int(b) >= pm.numBlocks) return;
    uint t = gl_LocalInvocationID.x;
    uint idx = (b << 7u) + t;
    float v = x_buf[idx] * signs_buf[t];
    if (pm.applyDiagH != 0) v *= inv_diag_buf[idx];
    smem[t] = v;
    barrier();
    for (uint len = 1u; len < 128u; len <<= 1u) {
        uint partner = t ^ len;
        float a = smem[t];
        float p = smem[partner];
        float res = ((t & len) == 0u) ? (a + p) : (p - a);
        barrier();
        smem[t] = res;
        barrier();
    }
    x_rot_buf[idx] = smem[t] * 0.0883883476;
}
""";

    internal static readonly string GemvLm4Rht128 = "#version 450\n" +
        "layout(local_size_x = 128) in;\n" +
        "layout(std430, set = 0, binding = 0) readonly buffer B0 { uint codes_u32[]; };\n" +
        "layout(std430, set = 0, binding = 1) readonly buffer B1 { uint scales_u32[]; };\n" +
        "layout(std430, set = 0, binding = 2) readonly buffer B2 { float x_rot[]; };\n" +
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y_out[]; };\n" +
        "layout(push_constant) uniform Params { int rows; int groupsPerRow; } pm;\n" +
        "shared float smem[128];\n" + CentroidsLm4 + HalfLoader + """
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint subId = tid >> 5u;
    uint lane = tid & 31u;
    int row = int((gl_WorkGroupID.x << 2u) + subId);
    bool rowActive = row < pm.rows;
    float acc = 0.0;
    if (rowActive) {
        uint baseGroup = uint(row) * uint(pm.groupsPerRow);
        for (uint g = 0u; g < uint(pm.groupsPerRow); g++) {
            uint gIdx = baseGroup + g;
            float sc = load_scale_f16(gIdx);
            uint word = codes_u32[(gIdx << 4u) + (lane >> 1u)];
            uint packed = ((lane & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
            uint xBase = (g << 7u) + (lane << 2u);
            float dot = c_lm4[packed & 15u] * x_rot[xBase]
                      + c_lm4[(packed >> 4u) & 15u] * x_rot[xBase + 1u]
                      + c_lm4[(packed >> 8u) & 15u] * x_rot[xBase + 2u]
                      + c_lm4[(packed >> 12u) & 15u] * x_rot[xBase + 3u];
            acc += dot * sc;
        }
    }
    smem[tid] = acc;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier();
    }
    if (rowActive && lane == 0u) y_out[row] = smem[tid];
}
""";

    internal static readonly string GemvLm4Rht128V4 = "#version 450\n" +
        "layout(local_size_x = 128) in;\n" +
        "layout(std430, set = 0, binding = 0) readonly buffer B0 { uvec4 codes_u4[]; };\n" +
        "layout(std430, set = 0, binding = 1) readonly buffer B1 { uint scales_u32[]; };\n" +
        "layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x_rot4[]; };\n" +
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y_out[]; };\n" +
        "layout(push_constant) uniform Params { int rows; int groupsPerRow; } pm;\n" +
        "shared float smem[128];\n" + CentroidsLm4 + HalfLoader + """
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint subId = tid >> 5u;
    uint lane = tid & 31u;
    int row = int((gl_WorkGroupID.x << 2u) + subId);
    bool rowActive = row < pm.rows;
    float acc = 0.0;
    if (rowActive) {
        uint baseGroup = uint(row) * uint(pm.groupsPerRow);
        uint subGroup = lane >> 2u;
        for (uint g = 0u; g < uint(pm.groupsPerRow); g += 8u) {
            float sc = load_scale_f16(baseGroup + g + subGroup);
            uvec4 w4 = codes_u4[((baseGroup + g) << 2u) + lane];
            uint words[4] = uint[4](w4.x, w4.y, w4.z, w4.w);
            uint x4Base = ((g << 5u) + (lane << 3u));
            float dot = 0.0;
            for (uint wi = 0u; wi < 4u; wi++) {
                uint w = words[wi];
                vec4 x0 = x_rot4[x4Base + wi * 2u];
                vec4 x1 = x_rot4[x4Base + wi * 2u + 1u];
                dot += c_lm4[w & 15u] * x0.x + c_lm4[(w >> 4u) & 15u] * x0.y
                     + c_lm4[(w >> 8u) & 15u] * x0.z + c_lm4[(w >> 12u) & 15u] * x0.w
                     + c_lm4[(w >> 16u) & 15u] * x1.x + c_lm4[(w >> 20u) & 15u] * x1.y
                     + c_lm4[(w >> 24u) & 15u] * x1.z + c_lm4[(w >> 28u) & 15u] * x1.w;
            }
            acc += dot * sc;
        }
    }
    smem[tid] = acc;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier();
    }
    if (rowActive && lane == 0u) y_out[row] = smem[tid];
}
""";

    internal static readonly string GemvLm3Rht128 = "#version 450\n" +
        "layout(local_size_x = 128) in;\n" +
        "layout(std430, set = 0, binding = 0) readonly buffer B0 { uint codes_u32[]; };\n" +
        "layout(std430, set = 0, binding = 1) readonly buffer B1 { uint scales_u32[]; };\n" +
        "layout(std430, set = 0, binding = 2) readonly buffer B2 { float x_rot[]; };\n" +
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y_out[]; };\n" +
        "layout(push_constant) uniform Params { int rows; int groupsPerRow; } pm;\n" +
        "shared float smem[128];\n" + CentroidsLm3 + HalfLoader + """
uint load_byte(uint byteOff) {
    return (codes_u32[byteOff >> 2u] >> ((byteOff & 3u) << 3u)) & 0xFFu;
}
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint subId = tid >> 5u;
    uint lane = tid & 31u;
    int row = int((gl_WorkGroupID.x << 2u) + subId);
    bool rowActive = row < pm.rows;
    float acc = 0.0;
    if (rowActive) {
        uint baseGroup = uint(row) * uint(pm.groupsPerRow);
        uint chunkOff = (lane >> 1u) * 3u;
        uint baseShift = (lane & 1u) * 12u;
        for (uint g = 0u; g < uint(pm.groupsPerRow); g++) {
            uint gIdx = baseGroup + g;
            float sc = load_scale_f16(gIdx);
            uint bOff = gIdx * 48u + chunkOff;
            uint packed = (load_byte(bOff) | (load_byte(bOff + 1u) << 8u) | (load_byte(bOff + 2u) << 16u)) >> baseShift;
            uint xBase = (g << 7u) + (lane << 2u);
            float dot = c_lm3[packed & 7u] * x_rot[xBase]
                      + c_lm3[(packed >> 3u) & 7u] * x_rot[xBase + 1u]
                      + c_lm3[(packed >> 6u) & 7u] * x_rot[xBase + 2u]
                      + c_lm3[(packed >> 9u) & 7u] * x_rot[xBase + 3u];
            acc += dot * sc;
        }
    }
    smem[tid] = acc;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier();
    }
    if (rowActive && lane == 0u) y_out[row] = smem[tid];
}
""";

    internal static readonly string GemvLm2Rht128 = "#version 450\n" +
        "layout(local_size_x = 128) in;\n" +
        "layout(std430, set = 0, binding = 0) readonly buffer B0 { uint codes_u32[]; };\n" +
        "layout(std430, set = 0, binding = 1) readonly buffer B1 { uint scales_u32[]; };\n" +
        "layout(std430, set = 0, binding = 2) readonly buffer B2 { float x_rot[]; };\n" +
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { float y_out[]; };\n" +
        "layout(push_constant) uniform Params { int rows; int groupsPerRow; } pm;\n" +
        "shared float smem[128];\n" + CentroidsLm2 + HalfLoader + """
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint subId = tid >> 5u;
    uint lane = tid & 31u;
    int row = int((gl_WorkGroupID.x << 2u) + subId);
    bool rowActive = row < pm.rows;
    float acc = 0.0;
    if (rowActive) {
        uint baseGroup = uint(row) * uint(pm.groupsPerRow);
        for (uint g = 0u; g < uint(pm.groupsPerRow); g++) {
            uint gIdx = baseGroup + g;
            float sc = load_scale_f16(gIdx);
            uint byteOff = (gIdx << 5u) + lane;
            uint packed = (codes_u32[byteOff >> 2u] >> ((byteOff & 3u) << 3u)) & 0xFFu;
            uint xBase = (g << 7u) + (lane << 2u);
            float dot = c_lm2[packed & 3u] * x_rot[xBase]
                      + c_lm2[(packed >> 2u) & 3u] * x_rot[xBase + 1u]
                      + c_lm2[(packed >> 4u) & 3u] * x_rot[xBase + 2u]
                      + c_lm2[(packed >> 6u) & 3u] * x_rot[xBase + 3u];
            acc += dot * sc;
        }
    }
    smem[tid] = acc;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier();
    }
    if (rowActive && lane == 0u) y_out[row] = smem[tid];
}
""";

    internal static readonly string RmsNormFp32 = """
#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float w_buf[]; };
layout(std430, set = 0, binding = 2) writeonly buffer B2 { float y_buf[]; };
layout(push_constant) uniform Params { int dim; uint epsBits; } pm;
shared float smem[256];
shared float sScale;
shared float sInvRms;

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint udim = uint(pm.dim);
    float eps = uintBitsToFloat(pm.epsBits);
    float maxAbs = 0.0;
    for (uint i = tid; i < udim; i += 256u) {
        maxAbs = max(maxAbs, abs(x_buf[i]));
    }
    smem[tid] = maxAbs;
    barrier();
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) smem[tid] = max(smem[tid], smem[tid + off]);
        barrier();
    }
    if (tid == 0u) {
        sScale = max(smem[0], sqrt(eps));
    }
    barrier();
    float scale = sScale;
    float invScale = scale > 0.0 ? (1.0 / scale) : 0.0;
    float sum = 0.0;
    for (uint i = tid; i < udim; i += 256u) {
        float s = x_buf[i] * invScale;
        sum += s * s;
    }
    smem[tid] = sum;
    barrier();
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) smem[tid] += smem[tid + off];
        barrier();
    }
    if (tid == 0u) {
        if (scale > 0.0) {
            float epsScaled = sqrt(eps) * invScale;
            sInvRms = invScale * inversesqrt(smem[0] / float(pm.dim) + epsScaled * epsScaled);
        } else {
            sInvRms = inversesqrt(0.0);
        }
    }
    barrier();
    float invRms = sInvRms;
    for (uint i = tid; i < udim; i += 256u) {
        y_buf[i] = x_buf[i] * invRms * w_buf[i];
    }
}
""";

    internal static readonly string SwiGluFp32 = """
#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float gate_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float up_buf[]; };
layout(std430, set = 0, binding = 2) writeonly buffer B2 { float out_buf[]; };
layout(push_constant) uniform Params { int n; } pm;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (int(idx) >= pm.n) return;
    float g = gate_buf[idx];
    float sig = 1.0 / (1.0 + exp(-g));
    out_buf[idx] = g * sig * up_buf[idx];
}
""";

    internal static readonly string MoeWeightedAccumFp32 = """
#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) buffer B0 { float dst_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float expert_buf[]; };
layout(push_constant) uniform Params { uint weightBits; int n; } pm;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (int(idx) >= pm.n) return;
    dst_buf[idx] += uintBitsToFloat(pm.weightBits) * expert_buf[idx];
}
""";

    internal static (string Shader, int Bindings, int PushInts)[] GetAllSpecs() => new[]
    {
        (BlockRht128Fp32, 4, 2),
        (GemvLm4Rht128, 4, 2),
        (GemvLm4Rht128V4, 4, 2),
        (GemvLm3Rht128, 4, 2),
        (GemvLm2Rht128, 4, 2),
        (RmsNormFp32, 3, 2),
        (SwiGluFp32, 3, 1),
        (MoeWeightedAccumFp32, 2, 2)
    };
}
