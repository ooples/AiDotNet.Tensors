using AiDotNet.Tensors.Engines.Optimization;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// Single source of truth for "should this op go through cuDNN / cuBLAS
/// or through the generic CUDA kernel?" on the CUDA backend. Combines
/// runtime availability of the vendor library with the user-controlled
/// opt-out flag on <see cref="TensorCodecOptions.Current"/>.
///
/// <para>Consumers call <see cref="Scope"/> at the top of their op impl
/// (Conv2D, BatchNorm, MatMul) so <see cref="PerformanceProfiler"/>
/// records the dispatched path — e.g. <c>"Conv2D.cuDNN"</c> vs
/// <c>"Conv2D.generic"</c>. A test can then verify via
/// <c>PerformanceProfiler.Instance.GetStats("Conv2D.cuDNN")</c> that the
/// vendor path actually ran.</para>
///
/// <para>Dispatch status (verified against CudaBackend on an NVIDIA + cuDNN
/// host, AiDotNet#1159):
/// <list type="bullet">
/// <item><b>Conv2D</b> — routes to cuDNN (<c>cudnnConvolutionForward</c> on GPU
/// buffers via <c>CuDnnConvolution.Conv2DForwardGpu</c>) when
/// <see cref="UseCudnnForConv"/>; otherwise the generic Winograd/tiled/im2col
/// kernel.</item>
/// <item><b>MatMul / GEMM</b> — always routes to cuBLAS (<c>cublasSgemm</c>);
/// the scope is labelled <c>"MatMul.cuBLAS"</c> unconditionally.</item>
/// <item><b>BatchNorm</b> — routes to cuDNN
/// (<c>cudnnBatchNormalizationForwardTraining</c> in training,
/// <c>...ForwardInference</c> in eval, on GPU buffers via
/// <c>CuDnnBatchNorm.ForwardTrainingGpu</c>/<c>ForwardInferenceGpu</c>) when
/// <see cref="UseCudnnForBatchNorm"/>; otherwise the hand-written
/// <c>batchnorm_forward</c> kernel. The declared training program and the
/// Direct PTX specialization are tried first and serve every shape they take,
/// so this choice covers only the shapes they decline. Both paths accumulate the UNBIASED
/// (Bessel-corrected) running variance — the paper-faithful estimator
/// (Ioffe &amp; Szegedy 2015 §3.1) — while normalizing the current batch with the
/// biased variance; the CUDA/HIP/OpenCL hand-written kernels were aligned to
/// cuDNN so the two dispatch paths agree.</item>
/// </list></para>
/// </summary>
internal static class CudaDispatchPolicy
{
    /// <summary>
    /// Returns true when Conv2D should run through cuDNN: user hasn't
    /// set <see cref="TensorCodecOptions.UseCudnn"/> to false and the
    /// cuDNN library is loadable on this host.
    /// </summary>
    public static bool UseCudnnForConv
        => TensorCodecOptions.Current.UseCudnn && CuDnnConvolution.IsAvailable;

    /// <summary>
    /// Returns true when BatchNorm should run through cuDNN: user hasn't
    /// set <see cref="TensorCodecOptions.UseCudnnBatchNorm"/> to false
    /// and the cuDNN library is loadable on this host.
    /// </summary>
    public static bool UseCudnnForBatchNorm
        => TensorCodecOptions.Current.UseCudnnBatchNorm && CuDnnContext.IsAvailable;

    /// <summary>
    /// The user's leg of whether a GEMM calls cuBLAS: <see cref="TensorCodecOptions.UseCublas"/>. The backend
    /// combines it with whether cuBLAS is loadable at all (<see cref="CudaBackend.IsCublasAvailable"/>; cuBLAS is
    /// optional, #1265); otherwise the generated GEMM kernels run.
    /// </summary>
    public static bool UseCublasForMatMul
        => TensorCodecOptions.Current.UseCublas;

    /// <summary>
    /// Returns true when fp32 cuBLAS GEMMs should use TF32 (TensorFloat-32)
    /// accumulation on Ampere+ (compute capability ≥ 8.0). TF32 rounds the
    /// 23-bit fp32 mantissa to 10 bits for the multiply, accumulates at full
    /// fp32, and runs on the Tensor Cores. The result is ~5× the throughput
    /// of strict fp32 with bit-comparable training-loss curves on every
    /// published benchmark (NVIDIA: BERT, ResNet-50, Mask-R-CNN, T5).
    /// The fused mixture-of-experts GEMMs (<c>MixtureOfExperts.SwiGluExperts</c>) follow the same policy, read at each
    /// launch: their TF32 tensor-core kernels run on Ampere+ while it is true, fp32 FMA otherwise.
    /// </summary>
    /// <remarks>
    /// <para>Default: true. Opt out by:
    /// <list type="bullet">
    /// <item>setting <c>AIDOTNET_DISABLE_TF32</c> to any non-empty value
    /// before process startup (checked at <see cref="CudaBackend"/> init time), or</item>
    /// <item>setting <see cref="AllowTF32"/> at runtime. Fused MoE dispatch reads it on each launch.
    /// cuBLAS handles retain their math mode until a new <see cref="CudaBackend"/> is created.</item>
    /// </list></para>
    /// <para>When to disable: numerical-reproducibility runs that need bit-exact
    /// fp32 arithmetic (regression tests pinned to a reference output), Volta or
    /// older hardware (the property short-circuits via compute-capability check
    /// in <see cref="CudaBackend"/>, so this is for forcing the legacy path on
    /// Ampere+ rather than relaxing it on older hardware).</para>
    /// </remarks>
    public static bool AllowTF32
    {
        get
        {
            if (Compilation.ModelCompilationPolicy.Current is { AllowTf32: false }) return false;
            if (_allowTF32Override.HasValue) return _allowTF32Override.Value;
            return AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.AllowTf32;
        }
        set => _allowTF32Override = value;
    }

    private static bool? _allowTF32Override;

    /// <summary>
    /// Plain TF32 (10-bit mantissa products, fp32 accumulate) in the implicit-GEMM convolution engine on Ampere+ (#1335,
    /// #2561). Default true, as PyTorch's <c>torch.backends.cudnn.allow_tf32</c>: its convolutions run TF32 by default,
    /// and with FP32 FMA as our default DenseNet-121's 1x1 convolutions ran ~35% slower than cuDNN's. The engine's TF32
    /// mainloop is then the slot's reference and FP32 FMA / 3xTF32 / Winograd compete as tuned candidates. Set
    /// <c>AIDOTNET_CONV_TF32=0</c> before startup, or this property to false before creating a backend, for fp32-exact
    /// convolutions (FP32 FMA first, 3xTF32 a candidate).
    /// </summary>
    public static bool ConvReducedPrecisionTF32
    {
        get => Compilation.ModelCompilationPolicy.Current is not { AllowTf32: false }
            && (_convTF32Override ?? AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.ConvTf32);
        set => _convTF32Override = value;
    }

    private static bool? _convTF32Override;

    /// <summary>
    /// Explicit opt-in to Winograd F(4x4, 3x3) convolution candidates (#1335): 4x fewer multiplies than the direct sum on
    /// 3x3 stride-1 layers, but about 2e-6 of sum|terms| fp32 error against F(2x2, 3x3)'s 1e-7. Default false; F(2x2) is
    /// the default Winograd. A reduced-precision choice: set <c>AIDOTNET_CONV_WINOGRAD_F4=1</c> before startup or this
    /// property before creating a backend (the tuned slots read it when they are built).
    /// </summary>
    public static bool ConvWinogradF4
    {
        get => _convWinogradF4Override ?? AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.ConvWinogradF4;
        set => _convWinogradF4Override = value;
    }

    private static bool? _convWinogradF4Override;

    /// <summary>
    /// Push a <see cref="PerformanceProfiler"/> scope with a kernel-path
    /// label so downstream telemetry can distinguish vendor vs generic
    /// kernel runs.
    /// </summary>
    /// <param name="op">Op name — typically <c>"Conv2D"</c>, <c>"BatchNorm"</c>,
    /// or <c>"MatMul"</c>.</param>
    /// <param name="useVendor">True iff the vendor path (cuDNN/cuBLAS) ran.</param>
    /// <returns>A scope that records the op timing on Dispose.</returns>
    public static IDisposable Scope(string op, bool useVendor)
    {
        string label = useVendor ? $"{op}.cuDNN" : $"{op}.generic";
        // Special case: MatMul + useVendor == true is cuBLAS, not cuDNN.
        if (useVendor && op == "MatMul") label = "MatMul.cuBLAS";
        return PerformanceProfiler.Current.Profile(label);
    }
}
