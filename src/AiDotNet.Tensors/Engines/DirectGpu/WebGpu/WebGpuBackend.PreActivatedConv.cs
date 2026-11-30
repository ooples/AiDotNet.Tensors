#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// The WGSL instance of PreActivatedConvKernelTemplate, restated operation for operation. Each kernel is its own module: the
// storage buffers in the template's binding order (the written one at 1), then the ints in a uniform struct padded to 16
// bytes. The ReLU passes a NaN, tested by its bits (WGSL lets an implementation assume v == v).
internal static class WebGpuPreActivatedConvKernels
{
    private static readonly string Im2ColSource = @"
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read_write> colout: array<f32>;
@group(0) @binding(2) var<storage, read> scl: array<f32>;
@group(0) @binding(3) var<storage, read> shf: array<f32>;
struct Params {
    count: i32, offset: i32, batch: i32, channels: i32, height: i32, width: i32, kH: i32, kW: i32,
    strideH: i32, strideW: i32, padH: i32, padW: i32, dilationH: i32, dilationW: i32, outH: i32, outW: i32,
}
@group(0) @binding(4) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn " + PreActivatedConvKernelTemplate.Im2Col + @"(@builtin(global_invocation_id) gidv: vec3<u32>) {
    let gid = i32(gidv.x);
    if (gid < pm.count) {
        let i = pm.offset + gid;
        let l = pm.outH * pm.outW;
        let bl = pm.batch * l;
        let row = i / bl;
        let rem = i - row * bl;
        let b = rem / l;
        let s = rem - b * l;
        let oh = s / pm.outW;
        let ow = s - oh * pm.outW;
        let kw = row % pm.kW;
        let t = row / pm.kW;
        let kh = t % pm.kH;
        let c = t / pm.kH;
        let ih = oh * pm.strideH - pm.padH + kh * pm.dilationH;
        let iw = ow * pm.strideW - pm.padW + kw * pm.dilationW;
        var v: f32 = 0.0;
        if (ih >= 0 && ih < pm.height && iw >= 0 && iw < pm.width) {
            v = fma(xin[((b * pm.channels + c) * pm.height + ih) * pm.width + iw], scl[c], shf[c]);
            v = select(select(0.0, v, v > 0.0), v, (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u);
        }
        colout[i] = v;
    }
}
";

    private static readonly string ConcatSource = @"
@group(0) @binding(0) var<storage, read> ain: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> bin: array<f32>;
struct Params { count: i32, offset: i32, colsA: i32, colsB: i32, }
@group(0) @binding(3) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn " + PreActivatedConvKernelTemplate.ConcatRows2 + @"(@builtin(global_invocation_id) gidv: vec3<u32>) {
    let gid = i32(gidv.x);
    if (gid < pm.count) {
        let i = pm.offset + gid;
        let w = pm.colsA + pm.colsB;
        let r = i / w;
        let c = i - r * w;
        if (c < pm.colsA) { dst[i] = ain[r * pm.colsA + c]; } else { dst[i] = bin[r * pm.colsB + c - pm.colsA]; }
    }
}
";

    private static readonly string GemmEpilogueSource = @"
@group(0) @binding(0) var<storage, read> gin: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
struct Params { count: i32, offset: i32, cout: i32, batch: i32, plane: i32, epi: i32, pad0: i32, pad1: i32, }
@group(0) @binding(3) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn " + PreActivatedConvKernelTemplate.GemmEpilogue + @"(@builtin(global_invocation_id) gidv: vec3<u32>) {
    let gid = i32(gidv.x);
    if (gid < pm.count) {
        let i = pm.offset + gid;
        let p = i % pm.plane;
        let bc = i / pm.plane;
        let c = bc % pm.cout;
        let b = bc / pm.cout;
        var v: f32 = gin[(c * pm.batch + b) * pm.plane + p];
        if ((pm.epi & 1) != 0) { v = v + bias[c]; }
        if ((pm.epi & 2) != 0) { v = select(select(0.0, v, v > 0.0), v, (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u); }
        outp[i] = v;
    }
}
";

    private static readonly string NchwEpilogueSource = @"
@group(0) @binding(0) var<storage, read> bias: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
struct Params { count: i32, offset: i32, cout: i32, plane: i32, epi: i32, pad0: i32, pad1: i32, pad2: i32, }
@group(0) @binding(2) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn " + PreActivatedConvKernelTemplate.NchwEpilogue + @"(@builtin(global_invocation_id) gidv: vec3<u32>) {
    let gid = i32(gidv.x);
    if (gid < pm.count) {
        let i = pm.offset + gid;
        var v: f32 = outp[i];
        if ((pm.epi & 1) != 0) { v = v + bias[(i / pm.plane) % pm.cout]; }
        if ((pm.epi & 2) != 0) { v = select(select(0.0, v, v > 0.0), v, (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u); }
        outp[i] = v;
    }
}
";

    internal static string SourceFor(string name) => name switch
    {
        PreActivatedConvKernelTemplate.Im2Col => Im2ColSource,
        PreActivatedConvKernelTemplate.ConcatRows2 => ConcatSource,
        PreActivatedConvKernelTemplate.GemmEpilogue => GemmEpilogueSource,
        PreActivatedConvKernelTemplate.NchwEpilogue => NchwEpilogueSource,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Not a pre-activated convolution kernel."),
    };
}

// The pre-activated convolution (inference batch norm and ReLU applied as the column matrix is read from the input, never
// written on their own) and the two-input row concatenation, built on first need (#1749).
public sealed partial class WebGpuBackend : IConvPreActivationBackend, IRowConcatBackend
{
    private const string PreActivatedConvModulePrefix = "PreActivatedConv_";
    private bool? _preActivatedConvReady;

    // Both pipelines, built once; a module the implementation rejects leaves the engine's base path serving, and says why.
    private bool PreActivatedConvReady
    {
        get
        {
            if (_preActivatedConvReady is { } ready) return ready;
            lock (_tunedSlotsLock)
            {
                if (_preActivatedConvReady is null)
                {
                    bool ok = IsAvailable;
                    if (ok)
                    {
                        try
                        {
                            foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
                                GetOrCreatePipelineAsync(PreActivatedConvModulePrefix + name,
                                    WebGpuPreActivatedConvKernels.SourceFor(name), name).GetAwaiter().GetResult();
                        }
                        catch (Exception ex)
                        {
                            System.Diagnostics.Trace.TraceWarning($"WebGPU pre-activated convolution kernels unavailable: {ex.Message}");
                            ok = false;
                        }
                    }
                    _preActivatedConvReady = ok;
                }
                return _preActivatedConvReady.Value;
            }
        }
    }

    private void LaunchPreActivatedConv(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        // The uniform struct holds the ints (bit-cast); both structs are a multiple of 16 bytes.
        var uniforms = new float[ints.Length];
        for (int i = 0; i < ints.Length; i++) uniforms[i] = BitConverter.Int32BitsToSingle(ints[i]);
        DispatchNBufferAsync(PreActivatedConvModulePrefix + kernelName, WebGpuPreActivatedConvKernels.SourceFor(kernelName),
            kernelName, buffers, uniforms, groups * PreActivatedConvKernelTemplate.GroupSize).GetAwaiter().GetResult();
    }

    // Where the convolution slot runs im2col + GEMM for the shape (PortablePreActivatedConv.ResolvesToIm2ColGemm).
    private bool PreActivatedRouteAdmits(in TunedConv2DArgs a)
        => PortablePreActivatedConv.ResolvesToIm2ColGemm(Conv2DForwardSlot, a, "webgpu.conv2d.im2col_gemm");

    // The GEMM from the pre-activated columns, then the bias and ReLU (as the im2col + GEMM route).
    private void PreActivatedColumnsConvolution(in TunedConv2DArgs a, IGpuBuffer col)
    {
        if (!Conv2DColumnsGemm(a, col)) ConvEpilogue.RunPasses(this, a);
    }

    // The im2col + GEMM convolution's layout, bias and ReLU in one pass, through this module's epilogue kernels.
    private bool TryFusedConvEpilogue(IGpuBuffer gemmOutput, in TunedConv2DArgs a)
        => PreActivatedConvReady && PortablePreActivatedConv.TryGemmEpilogue(LaunchPreActivatedConv, gemmOutput, a);

    /// <inheritdoc/>
    bool IConvPreActivationBackend.TryConv2DPreActivatedBiasActivation(IGpuBuffer input, IGpuBuffer scale, IGpuBuffer shift,
        IGpuBuffer kernel, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW, FusedActivationType activation)
        => PreActivatedConvReady
           && PortablePreActivatedConv.TryForward(this, LaunchPreActivatedConv, PreActivatedRouteAdmits,
                PreActivatedColumnsConvolution, input, scale,
               shift, kernel, bias, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth,
               kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, activation);

    /// <inheritdoc/>
    bool IRowConcatBackend.TryConcatRows2(IGpuBuffer a, int colsA, IGpuBuffer b, int colsB, IGpuBuffer destination, int rows)
        => PreActivatedConvReady
           && PortablePreActivatedConv.TryConcatRows2(LaunchPreActivatedConv, a, colsA, b, colsB, destination, rows);
}
#endif
