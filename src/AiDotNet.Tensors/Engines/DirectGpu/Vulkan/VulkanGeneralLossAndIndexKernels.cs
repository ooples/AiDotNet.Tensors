// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>
/// GLSL 450 compute shaders for fused soft-target softmax cross-entropy, mean-squared-error loss,
/// class-index gather/scatter, and float-ID embedding lookup/backward.
/// Exposed as static string fields in the Vulkan namespace so VulkanGlslCompileGateTests compiles every shader.
/// </summary>
internal static class VulkanGeneralLossAndIndexKernels
{
    public const int GroupSize = 256;

    internal static readonly string SoftmaxXentRows = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float z_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float t_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float st_buf[]; };
layout(push_constant) uniform Params { int rows; int cols; } pm;
shared float sm[256];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint grp = tid >> 5u;
    uint lane = tid & 31u;
    uint baseSlot = grp << 5u;
    int totalGroups = (pm.rows + 7) >> 3;
    float negInf = uintBitsToFloat(0xff800000u);

    for (int g = int(gl_WorkGroupID.x); g < totalGroups; g += int(gl_NumWorkGroups.x)) {
        int row = (g << 3) + int(grp);
        bool isRowValid = row < pm.rows;
        uint rowOff = isRowValid ? uint(row) * uint(pm.cols) : 0u;

        float m = negInf;
        if (isRowValid) {
            for (int c = int(lane); c < pm.cols; c += 32) {
                m = max(m, z_buf[rowOff + uint(c)]);
            }
        }
        sm[tid] = m;
        memoryBarrierShared();
        barrier();
        for (uint o = 16u; o > 0u; o >>= 1u) {
            if (lane < o) sm[tid] = max(sm[tid], sm[tid + o]);
            memoryBarrierShared();
            barrier();
        }
        float rowMax = sm[baseSlot];
        memoryBarrierShared();
        barrier();

        float s = 0.0;
        if (isRowValid) {
            for (int c = int(lane); c < pm.cols; c += 32) {
                s += exp(z_buf[rowOff + uint(c)] - rowMax);
            }
        }
        sm[tid] = s;
        memoryBarrierShared();
        barrier();
        for (uint o = 16u; o > 0u; o >>= 1u) {
            if (lane < o) sm[tid] += sm[tid + o];
            memoryBarrierShared();
            barrier();
        }
        float lse = rowMax + log(sm[baseSlot]);
        memoryBarrierShared();
        barrier();

        float tsum = 0.0;
        float dotv = 0.0;
        float mass = 0.0;
        if (isRowValid) {
            for (int c = int(lane); c < pm.cols; c += 32) {
                float tv = t_buf[rowOff + uint(c)];
                tsum += tv;
                dotv += tv * (z_buf[rowOff + uint(c)] - lse);
                mass += abs(tv);
            }
        }
        sm[tid] = tsum;
        memoryBarrierShared();
        barrier();
        for (uint o = 16u; o > 0u; o >>= 1u) {
            if (lane < o) sm[tid] += sm[tid + o];
            memoryBarrierShared();
            barrier();
        }
        float rowSum = sm[baseSlot];
        memoryBarrierShared();
        barrier();

        sm[tid] = dotv;
        memoryBarrierShared();
        barrier();
        for (uint o = 16u; o > 0u; o >>= 1u) {
            if (lane < o) sm[tid] += sm[tid + o];
            memoryBarrierShared();
            barrier();
        }
        float rowDot = sm[baseSlot];
        memoryBarrierShared();
        barrier();

        sm[tid] = mass;
        memoryBarrierShared();
        barrier();
        for (uint o = 16u; o > 0u; o >>= 1u) {
            if (lane < o) sm[tid] += sm[tid + o];
            memoryBarrierShared();
            barrier();
        }
        float rowMass = sm[baseSlot];
        memoryBarrierShared();
        barrier();

        if (isRowValid && lane == 0u) {
            uint ur = uint(row);
            uint urows = uint(pm.rows);
            st_buf[ur] = lse;
            st_buf[urows + ur] = rowSum;
            st_buf[2u * urows + ur] = rowDot;
            st_buf[3u * urows + ur] = rowMass > 0.0 ? 1.0 : 0.0;
        }
    }
}
";

    internal static readonly string SoftmaxXentTotal = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float st_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { float loss_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float cnt_buf[]; };
layout(push_constant) uniform Params { int rows; } pm;
shared float sd[256];
shared float ss[256];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint urows = uint(pm.rows);
    float d = 0.0;
    float s = 0.0;
    for (uint r = tid; r < urows; r += 256u) {
        d += st_buf[2u * urows + r];
        s += st_buf[3u * urows + r];
    }
    sd[tid] = d;
    ss[tid] = s;
    memoryBarrierShared();
    barrier();
    for (uint w = 128u; w > 0u; w >>= 1u) {
        if (tid < w) {
            sd[tid] += sd[tid + w];
            ss[tid] += ss[tid + w];
        }
        memoryBarrierShared();
        barrier();
    }
    if (tid == 0u) {
        float cnt = max(ss[0], 1.0);
        cnt_buf[0] = cnt;
        loss_buf[0] = -(sd[0] / cnt);
    }
}
";

    internal static readonly string SoftmaxXentBackward = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float z_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float t_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float st_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float cnt_buf[]; };
layout(std430, set = 0, binding = 4) readonly buffer B4 { float go_buf[]; };
layout(std430, set = 0, binding = 5) buffer B5 { float dz_buf[]; };
layout(push_constant) uniform Params { int rows; int cols; int addFlag; } pm;
void main() {
    uint urows = uint(pm.rows);
    uint ucols = uint(pm.cols);
    uint n = urows * ucols;
    uint stride = gl_NumWorkGroups.x * 256u;
    float g = go_buf[0] / cnt_buf[0];
    for (uint i = gl_GlobalInvocationID.x; i < n; i += stride) {
        uint row = i / ucols;
        float v = g * (exp(z_buf[i] - st_buf[row]) * st_buf[urows + row] - t_buf[i]);
        dz_buf[i] = pm.addFlag != 0 ? (dz_buf[i] + v) : v;
    }
}
";

    internal static readonly string MseLossMean = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float p_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float y_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float loss_buf[]; };
layout(push_constant) uniform Params { int count; } pm;
shared float sm[256];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint n = uint(pm.count);
    float sum = 0.0;
    for (uint i = tid; i < n; i += 256u) {
        float d = p_buf[i] - y_buf[i];
        sum += d * d;
    }
    sm[tid] = sum;
    memoryBarrierShared();
    barrier();
    for (uint w = 128u; w > 0u; w >>= 1u) {
        if (tid < w) sm[tid] += sm[tid + w];
        memoryBarrierShared();
        barrier();
    }
    if (tid == 0u) {
        loss_buf[0] = sm[0] / float(pm.count);
    }
}
";

    internal static readonly string MseLossBackward = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float p_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float y_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float go_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float dp_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float dy_buf[]; };
layout(push_constant) uniform Params { int count; int hasDy; } pm;
void main() {
    uint n = uint(pm.count);
    uint stride = gl_NumWorkGroups.x * 256u;
    float scale = 2.0 * go_buf[0] / float(pm.count);
    for (uint i = gl_GlobalInvocationID.x; i < n; i += stride) {
        float g = scale * (p_buf[i] - y_buf[i]);
        dp_buf[i] = g;
        if (pm.hasDy != 0) dy_buf[i] = -g;
    }
}
";

    internal static readonly string GatherClassValues = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float v_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float cls_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float out_buf[]; };
layout(push_constant) uniform Params { int rows; int numClasses; } pm;
int gli_idx(float f, int bound) {
    if (isnan(f) || f < -0.5 || f >= 2147483520.0) return -1;
    int idx = int(roundEven(f));
    return (idx >= 0 && idx < bound) ? idx : -1;
}
void main() {
    uint urows = uint(pm.rows);
    uint ucls = uint(pm.numClasses);
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint r = gl_GlobalInvocationID.x; r < urows; r += stride) {
        int c = gli_idx(cls_buf[r], pm.numClasses);
        out_buf[r] = c >= 0 ? v_buf[r * ucls + uint(c)] : 0.0;
    }
}
";

    internal static readonly string ScatterClassGrad = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float go_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float cls_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float g_buf[]; };
layout(push_constant) uniform Params { int rows; int numClasses; } pm;
int gli_idx(float f, int bound) {
    if (isnan(f) || f < -0.5 || f >= 2147483520.0) return -1;
    int idx = int(roundEven(f));
    return (idx >= 0 && idx < bound) ? idx : -1;
}
void main() {
    uint ucls = uint(pm.numClasses);
    uint total = uint(pm.rows) * ucls;
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint i = gl_GlobalInvocationID.x; i < total; i += stride) {
        uint r = i / ucls;
        int c = int(i - r * ucls);
        int t = gli_idx(cls_buf[r], pm.numClasses);
        g_buf[i] = (t == c) ? go_buf[r] : 0.0;
    }
}
";

    internal static readonly string EmbeddingForwardFloatIds = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float ids_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float tbl_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float out_buf[]; };
layout(push_constant) uniform Params { int numIndices; int embDim; int vocabSize; } pm;
int gli_idx(float f, int bound) {
    if (isnan(f) || f < -0.5 || f >= 2147483520.0) return -1;
    int idx = int(roundEven(f));
    return (idx >= 0 && idx < bound) ? idx : -1;
}
void main() {
    uint udim = uint(pm.embDim);
    uint total = uint(pm.numIndices) * udim;
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint i = gl_GlobalInvocationID.x; i < total; i += stride) {
        uint row = i / udim;
        uint d = i - row * udim;
        int id = gli_idx(ids_buf[row], pm.vocabSize);
        out_buf[i] = id >= 0 ? tbl_buf[uint(id) * udim + d] : 0.0;
    }
}
";

    internal static readonly string EmbeddingBackwardFloatIds = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float go_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float ids_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { uint gt_buf[]; };
layout(push_constant) uniform Params { int numIndices; int embDim; int vocabSize; } pm;
int gli_idx(float f, int bound) {
    if (isnan(f) || f < -0.5 || f >= 2147483520.0) return -1;
    int idx = int(roundEven(f));
    return (idx >= 0 && idx < bound) ? idx : -1;
}
void main() {
    uint udim = uint(pm.embDim);
    uint total = uint(pm.numIndices) * udim;
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint i = gl_GlobalInvocationID.x; i < total; i += stride) {
        uint row = i / udim;
        uint d = i - row * udim;
        int id = gli_idx(ids_buf[row], pm.vocabSize);
        if (id >= 0) {
            uint dst = uint(id) * udim + d;
            float val = go_buf[i];
            uint oldBits = gt_buf[dst];
            uint assumed;
            do {
                assumed = oldBits;
                uint desired = floatBitsToUint(uintBitsToFloat(assumed) + val);
                oldBits = atomicCompSwap(gt_buf[dst], assumed, desired);
            } while (oldBits != assumed);
        }
    }
}
";

    internal static readonly string EmbeddingFloatIdsLinks = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float ids_buf[]; };
layout(std430, set = 0, binding = 1) buffer B1 { int lnk_buf[]; };
layout(push_constant) uniform Params { int numIndices; } pm;
int gli_id(float f) {
    if (isnan(f) || f < -0.5 || f >= 2147483520.0) return -1;
    return int(roundEven(f));
}
void main() {
    uint n = uint(pm.numIndices);
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint i = gl_GlobalInvocationID.x; i < n; i += stride) {
        int id = gli_id(ids_buf[i]);
        int nextPos = -1;
        int firstFlag = 1;
        for (uint j = 0u; j < n; j++) {
            int other = gli_id(ids_buf[j]);
            if (other != id) continue;
            if (j < i) firstFlag = 0;
            else if (j > i) { nextPos = int(j); break; }
        }
        lnk_buf[i] = nextPos;
        lnk_buf[n + i] = firstFlag;
    }
}
";

    internal static readonly string EmbeddingBackwardFloatIdsDet = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float go_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float ids_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { int lnk_buf[]; };
layout(std430, set = 0, binding = 3) buffer B3 { float gt_buf[]; };
layout(push_constant) uniform Params { int numIndices; int embDim; int vocabSize; } pm;
int gli_idx(float f, int bound) {
    if (isnan(f) || f < -0.5 || f >= 2147483520.0) return -1;
    int idx = int(roundEven(f));
    return (idx >= 0 && idx < bound) ? idx : -1;
}
void main() {
    uint n = uint(pm.numIndices);
    uint udim = uint(pm.embDim);
    uint total = n * udim;
    uint stride = gl_NumWorkGroups.x * 256u;
    for (uint t = gl_GlobalInvocationID.x; t < total; t += stride) {
        uint i = t / udim;
        uint d = t - i * udim;
        if (lnk_buf[n + i] == 0) continue;
        int id = gli_idx(ids_buf[i], pm.vocabSize);
        if (id < 0) continue;
        float sum = 0.0;
        for (int j = int(i); j >= 0; j = lnk_buf[uint(j)]) {
            sum += go_buf[uint(j) * udim + d];
        }
        gt_buf[uint(id) * udim + d] = sum;
    }
}
";

    internal static (string Shader, int Bindings, int PushInts)[] GetAllSpecs() => new[]
    {
        (SoftmaxXentRows, 3, 2),
        (SoftmaxXentTotal, 3, 1),
        (SoftmaxXentBackward, 6, 3),
        (MseLossMean, 3, 1),
        (MseLossBackward, 5, 2),
        (GatherClassValues, 3, 2),
        (ScatterClassGrad, 3, 2),
        (EmbeddingForwardFloatIds, 3, 3),
        (EmbeddingBackwardFloatIds, 3, 3),
        (EmbeddingFloatIdsLinks, 2, 1),
        (EmbeddingBackwardFloatIdsDet, 4, 3),
    };
}
