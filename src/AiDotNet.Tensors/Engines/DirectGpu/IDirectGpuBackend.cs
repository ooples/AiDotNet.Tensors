using AiDotNet.Tensors.Helpers;
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Describes the outcome of a direct GPU backend's initialization attempt.
/// </summary>
public enum GpuBackendInitializationState
{
    /// <summary>The required runtime or device is not available, so initialization was not attempted.</summary>
    Unavailable = 0,

    /// <summary>The backend initialized successfully and was ready to serve work.</summary>
    Succeeded = 1,

    /// <summary>The runtime or device was detected, but backend initialization failed.</summary>
    Failed = 2
}

/// <summary>
/// Interface for direct GPU backend implementations (OpenCL, CUDA, etc.).
/// The core surface is float32; backends that ship cuDNN-equivalent
/// half/bfloat16 paths expose them through the
/// <see cref="MixedPrecisionConv"/> escape hatch (Issue #337).
/// </summary>
/// <remarks>
/// <para><b>Design Philosophy:</b></para>
/// <para>
/// This interface abstracts vendor-specific GPU implementations. The
/// core method surface (Conv2D, BatchNorm, GEMM, etc.) is float32 for
/// maximum portable performance — every backend implements it. Generic
/// type conversion happens at a higher level (DirectGpuEngine), keeping
/// backends simple and fast.
/// </para>
/// <para><b>Mixed precision (Issue #337):</b></para>
/// <para>
/// Backends are no longer strictly float32-only. The
/// <see cref="MixedPrecisionConv"/> property returns a typed accessor
/// to the <see cref="AiDotNet.Tensors.Engines.Gpu.IGpuMixedPrecisionConvBackend"/>
/// surface when the backend ships half/bfloat16 convolution kernels
/// (CUDA + cuDNN), and <c>null</c> otherwise (Vulkan, WebGpu, Metal,
/// HIP, OpenCL today). Consumers null-check the accessor and skip
/// mixed-precision dispatch when it's absent.
/// </para>
/// <para><b>Performance Targets:</b></para>
/// <list type="bullet">
/// <item>GEMM: 10,000+ GFLOPS (10-100x faster than CLBlast)</item>
/// <item>Fused ops: 20-50% faster than separate operations</item>
/// <item>Memory: GPU-resident buffers to eliminate transfer overhead</item>
/// </list>
/// </remarks>
public interface IDirectGpuBackend : IGpuDevice
{
    #region Memory Management

    /// <summary>
    /// Downloads GPU buffer contents to CPU.
    /// </summary>
    /// <param name="buffer">GPU buffer to download.</param>
    /// <returns>CPU array with buffer contents.</returns>
    float[] DownloadBuffer(IGpuBuffer buffer);

    /// <summary>
    /// Downloads GPU buffer contents to existing CPU array.
    /// </summary>
    /// <param name="buffer">GPU buffer to download.</param>
    /// <param name="destination">Destination CPU array.</param>
    void DownloadBuffer(IGpuBuffer buffer, float[] destination);

    /// <summary>
    /// Downloads raw bytes from a GPU byte buffer to CPU.
    /// </summary>
    /// <param name="buffer">GPU byte buffer to download.</param>
    /// <param name="byteCount">Number of bytes to download.</param>
    /// <returns>CPU byte array with the requested buffer contents.</returns>
    byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount);

    /// <summary>
    /// Uploads raw bytes into an existing GPU byte buffer.
    /// </summary>
    /// <param name="buffer">GPU byte buffer to update.</param>
    /// <param name="data">Raw bytes to upload.</param>
    void UploadByteBuffer(IGpuBuffer buffer, byte[] data);

    /// <summary>
    /// Copies data between GPU buffers.
    /// </summary>
    /// <param name="source">Source buffer.</param>
    /// <param name="srcOffset">Source offset in elements.</param>
    /// <param name="destination">Destination buffer.</param>
    /// <param name="destOffset">Destination offset in elements.</param>
    /// <param name="size">Number of elements to copy.</param>
    void Copy(IGpuBuffer source, int srcOffset, IGpuBuffer destination, int destOffset, int size);

    #endregion

    #region GEMM Operations

    /// <summary>
    /// General matrix multiplication: C = alpha * A * B + beta * C
    /// </summary>
    /// <param name="A">GPU buffer for matrix A (M x K).</param>
    /// <param name="B">GPU buffer for matrix B (K x N).</param>
    /// <param name="C">GPU buffer for matrix C (M x N), also output.</param>
    /// <param name="M">Rows of A and C.</param>
    /// <param name="N">Columns of B and C.</param>
    /// <param name="K">Columns of A and rows of B.</param>
    /// <param name="alpha">Scalar multiplier for A*B.</param>
    /// <param name="beta">Scalar multiplier for C.</param>
    void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f);

    /// <summary>
    /// Matrix multiplication with new output buffer: C = A * B
    /// </summary>
    /// <param name="A">GPU buffer for matrix A (M x K).</param>
    /// <param name="B">GPU buffer for matrix B (K x N).</param>
    /// <param name="M">Rows of A.</param>
    /// <param name="N">Columns of B.</param>
    /// <param name="K">Columns of A and rows of B.</param>
    /// <returns>GPU buffer containing result C (M x N).</returns>
    IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K);

    /// <summary>
    /// Matrix multiplication where the right operand is treated as transposed:
    /// <c>C = A · Bᵀ</c>. <paramref name="A"/> is [M, K] row-major, <paramref name="B"/>
    /// is stored as [N, K] row-major (rows are the contracted K dim), and
    /// <paramref name="C"/> is [M, N]. Skips the materialized transpose copy
    /// the user-pattern would otherwise do (Q · Kᵀ in attention is the
    /// canonical case). Backends route through their native BLAS's transB
    /// flag (cuBLAS / rocBLAS / MPS / CLBlast) or a custom kernel
    /// (Vulkan / WebGPU).
    /// </summary>
    /// <param name="A">GPU buffer for matrix A (M x K).</param>
    /// <param name="B">GPU buffer for matrix B stored as (N x K) row-major.</param>
    /// <param name="C">GPU buffer for output matrix C (M x N).</param>
    /// <param name="M">Rows of A and C.</param>
    /// <param name="N">Rows of B and columns of C.</param>
    /// <param name="K">Columns of A and columns of B (the contracted dim).</param>
    /// <param name="alpha">Scalar multiplier for A·Bᵀ.</param>
    /// <param name="beta">Scalar multiplier for C (existing contents).</param>
    void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f);

    /// <summary>
    /// Batched matrix multiplication for many small matrices: C[i] = alpha * A[i] * B[i] + beta * C[i]
    /// </summary>
    /// <remarks>
    /// <para>Uses work-stealing persistent kernel for efficient processing of many small matrix multiplications.</para>
    /// <para>All matrices within a batch must have the same dimensions (M x K for A, K x N for B).</para>
    /// <para>Matrices are stored concatenated in memory: A[0], A[1], ..., A[batchCount-1].</para>
    /// </remarks>
    /// <param name="A">GPU buffer containing all A matrices concatenated (batchCount * M * K elements).</param>
    /// <param name="B">GPU buffer containing all B matrices concatenated (batchCount * K * N elements).</param>
    /// <param name="C">GPU buffer for output C matrices concatenated (batchCount * M * N elements).</param>
    /// <param name="M">Rows of each A matrix and each C matrix.</param>
    /// <param name="N">Columns of each B matrix and each C matrix.</param>
    /// <param name="K">Columns of each A matrix and rows of each B matrix.</param>
    /// <param name="batchCount">Number of matrix multiplication operations to perform.</param>
    /// <param name="alpha">Scalar multiplier for A*B (default 1.0).</param>
    /// <param name="beta">Scalar multiplier for C (default 0.0).</param>
    void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1.0f, float beta = 0.0f);

    #endregion

    #region Fused Operations (Eliminates Memory Round-Trips)

    /// <summary>
    /// Fused GEMM + Bias + ReLU: output = ReLU(A * B + bias)
    /// </summary>
    /// <param name="A">Input matrix (M x K).</param>
    /// <param name="B">Weight matrix (K x N).</param>
    /// <param name="bias">Bias vector (N elements).</param>
    /// <param name="M">Batch size / rows.</param>
    /// <param name="N">Output features.</param>
    /// <param name="K">Input features.</param>
    /// <returns>Output buffer (M x N).</returns>
    IGpuBuffer GemmBiasRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K);

    /// <summary>
    /// Fused GEMM + Bias + GELU: output = GELU(A * B + bias)
    /// </summary>
    IGpuBuffer GemmBiasGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K);

    /// <summary>
    /// Fused GEMM + Bias + Sigmoid: output = Sigmoid(A * B + bias)
    /// </summary>
    IGpuBuffer GemmBiasSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K);

    /// <summary>
    /// Fused GEMM + Bias + Tanh: output = Tanh(A * B + bias)
    /// </summary>
    IGpuBuffer GemmBiasTanh(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K);

    /// <summary>
    /// Fused GEMM + Bias (no activation): output = A * B + bias
    /// </summary>
    /// <param name="A">Input matrix (M x K).</param>
    /// <param name="B">Weight matrix (K x N).</param>
    /// <param name="bias">Bias vector (N elements), broadcast across all M rows.</param>
    /// <param name="M">Batch size / rows.</param>
    /// <param name="N">Output features.</param>
    /// <param name="K">Input features.</param>
    /// <returns>Output buffer (M x N).</returns>
    IGpuBuffer GemmBias(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K);

    /// <summary>
    /// Fused GEMM + Bias + Swish: output = Swish(A * B + bias) = x * sigmoid(x)
    /// </summary>
    IGpuBuffer GemmBiasSwish(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K);

    /// <summary>
    /// Fused GEMM + Bias + LeakyReLU: output = LeakyReLU(A * B + bias, alpha)
    /// </summary>
    IGpuBuffer GemmBiasLeakyRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, float alpha = 0.01f);

    #endregion

    #region Broadcast Operations

    /// <summary>
    /// Adds a bias vector to each row of a matrix: C[i,j] = A[i,j] + bias[j]
    /// </summary>
    /// <param name="A">Input matrix (M x N).</param>
    /// <param name="bias">Bias vector (N elements).</param>
    /// <param name="C">Output matrix (M x N).</param>
    /// <param name="M">Number of rows (batch size).</param>
    /// <param name="N">Number of columns (features).</param>
    void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N);

    /// <summary>
    /// Adds bias to Conv2D output in NCHW format.
    /// Operation: output[b, c, h, w] += bias[c]
    /// </summary>
    /// <param name="output">Output buffer to modify in-place [batch, channels, height, width].</param>
    /// <param name="bias">Bias vector [channels].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="spatialSize">Height * Width (spatial dimensions).</param>
    void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize);

    /// <summary>
    /// Broadcast multiply along last axis: C[i,j] = A[i,j] * B[j]
    /// where A has shape (outerSize, innerSize) and B has shape (innerSize).
    /// </summary>
    /// <param name="A">Input buffer (outerSize * innerSize elements).</param>
    /// <param name="B">Broadcast buffer (innerSize elements).</param>
    /// <param name="C">Output buffer (outerSize * innerSize elements).</param>
    /// <param name="outerSize">Number of outer elements (rows).</param>
    /// <param name="innerSize">Number of inner elements (columns / broadcast dimension).</param>
    void BroadcastMultiplyLastAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize);

    /// <summary>
    /// Broadcast multiply along first axis: C[i,j] = A[i,j] * B[i]
    /// where A has shape (outerSize, innerSize) and B has shape (outerSize).
    /// </summary>
    /// <param name="A">Input buffer (outerSize * innerSize elements).</param>
    /// <param name="B">Broadcast buffer (outerSize elements).</param>
    /// <param name="C">Output buffer (outerSize * innerSize elements).</param>
    /// <param name="outerSize">Number of outer elements (rows / broadcast dimension).</param>
    /// <param name="innerSize">Number of inner elements (columns).</param>
    void BroadcastMultiplyFirstAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize);

    #endregion

    #region Element-wise Operations

    /// <summary>
    /// Element-wise addition: C = A + B
    /// </summary>
    void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Fused Add + ReLU: C = max(0, A + B). Saves one full memory round-trip.
    /// </summary>
    void AddRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Fused Add + Sigmoid: C = sigmoid(A + B). Saves one full memory round-trip.
    /// </summary>
    void AddSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Fused Add + GELU: C = GELU(A + B). Saves one full memory round-trip.
    /// </summary>
    void AddGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Element-wise subtraction: C = A - B
    /// </summary>
    void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Element-wise multiplication: C = A * B
    /// </summary>
    void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Element-wise division: C = A / B
    /// </summary>
    void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Element-wise minimum: C = min(A, B)
    /// </summary>
    void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Element-wise maximum: C = max(A, B)
    /// </summary>
    void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// Scalar multiplication: B = A * scalar
    /// </summary>
    void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size);

    /// <summary>
    /// Strided gather: dst[i] = src[offset + i * stride] for i = 0..count-1.
    /// Each GPU thread handles one output element.
    /// </summary>
    void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count);

    /// <summary>
    /// Strided scatter: dst[offset + i * stride] = src[i] for i = 0..count-1.
    /// Each GPU thread handles one source element.
    /// </summary>
    void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count);

    /// <summary>
    /// Power with scalar exponent: B = A ^ exponent
    /// </summary>
    void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size);

    /// <summary>
    /// Absolute value: B = abs(A)
    /// </summary>
    void Abs(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Exponential: B = exp(A)
    /// </summary>
    void Exp(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Base-2 exponential: B = 2^A
    /// </summary>
    void Exp2(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Base-10 exponential: B = 10^A
    /// </summary>
    void Exp10(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Expm1: B = exp(A) - 1
    /// </summary>
    void ExpM1(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Natural log: B = log(A)
    /// </summary>
    void Log(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Base-2 log: B = log2(A)
    /// </summary>
    void Log2(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Log1p: B = log(1 + A)
    /// </summary>
    void Log1P(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Square root: B = sqrt(A)
    /// </summary>
    void Sqrt(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Sign: B = sign(A)
    /// </summary>
    void Sign(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// ReLU activation: B = max(0, A)
    /// </summary>
    void Relu(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Sigmoid activation: B = 1 / (1 + exp(-A))
    /// </summary>
    void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Tanh activation: B = tanh(A)
    /// </summary>
    void Tanh(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// GELU activation: B = 0.5 * A * (1 + tanh(sqrt(2/pi) * (A + 0.044715 * A^3)))
    /// </summary>
    void Gelu(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Softmax activation along last dimension.
    /// </summary>
    void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features);

    /// <summary>
    /// Squash activation for capsule networks: output = ||v||² / (1 + ||v||²) × v / ||v||
    /// </summary>
    void Squash(IGpuBuffer input, IGpuBuffer output, int numCapsules, int capsuleDim, float epsilon);

    /// <summary>
    /// Backward pass for squash activation.
    /// </summary>
    void SquashBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int numCapsules, int capsuleDim, float epsilon);

    /// <summary>
    /// Capsule prediction transform for DigitCapsuleLayer.
    /// Computes: pred[b,i,c,d] = sum_k(input[b,i,k] * weights[i,c,k,d])
    /// </summary>
    /// <param name="input">Input [batchSize, inputCapsules, inputDim].</param>
    /// <param name="weights">Weights [inputCapsules, outputCapsules, inputDim, outputDim].</param>
    /// <param name="output">Output [batchSize, inputCapsules, outputCapsules, outputDim].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputCapsules">Number of input capsules.</param>
    /// <param name="inputDim">Dimension of each input capsule.</param>
    /// <param name="outputCapsules">Number of output capsules.</param>
    /// <param name="outputDim">Dimension of each output capsule.</param>
    void CapsulePredictions(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int outputCapsules, int outputDim);

    /// <summary>
    /// Capsule transform for CapsuleLayer.
    /// Computes: transformed[b,i,j,d] = sum_k(input[b,i,k] * weights[i,k,j,d])
    /// </summary>
    /// <param name="input">Input [batchSize, inputCapsules, inputDim].</param>
    /// <param name="weights">Weights [inputCapsules, inputDim, numCapsules, capsuleDim].</param>
    /// <param name="output">Output [batchSize, inputCapsules, numCapsules, capsuleDim].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputCapsules">Number of input capsules.</param>
    /// <param name="inputDim">Dimension of each input capsule.</param>
    /// <param name="numCapsules">Number of output capsules.</param>
    /// <param name="capsuleDim">Dimension of each output capsule.</param>
    void CapsuleTransform(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int numCapsules, int capsuleDim);

    /// <summary>
    /// Dynamic routing weighted sum for capsule networks.
    /// Computes: output[b,c,d] = sum_i(coupling[b,i,c] * predictions[b,i,c,d])
    /// </summary>
    /// <param name="coupling">Coupling coefficients [batchSize, inputCapsules, outputCapsules].</param>
    /// <param name="predictions">Predictions [batchSize, inputCapsules, outputCapsules, capsuleDim].</param>
    /// <param name="output">Output [batchSize, outputCapsules, capsuleDim].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputCapsules">Number of input capsules.</param>
    /// <param name="outputCapsules">Number of output capsules.</param>
    /// <param name="capsuleDim">Dimension of each capsule.</param>
    void CapsuleWeightedSum(IGpuBuffer coupling, IGpuBuffer predictions, IGpuBuffer output,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim);

    /// <summary>
    /// Dynamic routing agreement computation for capsule networks.
    /// Computes: agreement[b,i,c] = sum_d(predictions[b,i,c,d] * output[b,c,d])
    /// </summary>
    /// <param name="predictions">Predictions [batchSize, inputCapsules, outputCapsules, capsuleDim].</param>
    /// <param name="output">Current output [batchSize, outputCapsules, capsuleDim].</param>
    /// <param name="agreement">Agreement scores [batchSize, inputCapsules, outputCapsules].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputCapsules">Number of input capsules.</param>
    /// <param name="outputCapsules">Number of output capsules.</param>
    /// <param name="capsuleDim">Dimension of each capsule.</param>
    void CapsuleAgreement(IGpuBuffer predictions, IGpuBuffer output, IGpuBuffer agreement,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim);

    /// <summary>
    /// Tile tensor along batch dimension (axis 0).
    /// Input: [1, innerSize], Output: [repeats, innerSize]
    /// </summary>
    void TileBatch(IGpuBuffer input, IGpuBuffer output, int repeats, int innerSize);

    /// <summary>
    /// Tile tensor along any axis.
    /// outerSize = product of dimensions before axis
    /// axisSize = dimension at axis (original)
    /// innerSize = product of dimensions after axis
    /// </summary>
    void TileAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int repeats);

    #endregion

    #region Trigonometric Operations

    /// <summary>
    /// Sine: B = sin(A)
    /// </summary>
    void Sin(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Cosine: B = cos(A)
    /// </summary>
    void Cos(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Tangent: B = tan(A)
    /// </summary>
    void Tan(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Arc sine: B = asin(A)
    /// </summary>
    void Asin(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Arc cosine: B = acos(A)
    /// </summary>
    void Acos(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Arc tangent: B = atan(A)
    /// </summary>
    void Atan(IGpuBuffer A, IGpuBuffer B, int size);

    #endregion

    #region Hyperbolic Operations

    /// <summary>
    /// Hyperbolic sine: B = sinh(A)
    /// </summary>
    void Sinh(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Hyperbolic cosine: B = cosh(A)
    /// </summary>
    void Cosh(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Inverse hyperbolic sine: B = asinh(A)
    /// </summary>
    void Asinh(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Inverse hyperbolic cosine: B = acosh(A)
    /// </summary>
    void Acosh(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Inverse hyperbolic tangent: B = atanh(A)
    /// </summary>
    void Atanh(IGpuBuffer A, IGpuBuffer B, int size);

    #endregion

    #region Additional Unary Operations

    /// <summary>
    /// Reciprocal: B = 1/A
    /// </summary>
    void Reciprocal(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Cube root: B = cbrt(A)
    /// </summary>
    void Cbrt(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Base-10 logarithm: B = log10(A)
    /// </summary>
    void Log10(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Negate: B = -A
    /// </summary>
    void Negate(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Floor: B = floor(A)
    /// </summary>
    void Floor(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Ceiling: B = ceil(A)
    /// </summary>
    void Ceiling(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Round: B = round(A)
    /// </summary>
    void Round(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>
    /// Truncate: B = trunc(A)
    /// </summary>
    void Truncate(IGpuBuffer A, IGpuBuffer B, int size);

    #endregion

    #region Sparse Operations (2:4 Structured Sparsity)

    /// <summary>
    /// Enforces 2:4 structured sparsity on a dense matrix.
    /// Every group of 4 consecutive elements will have exactly 2 zeros (the smallest magnitude values).
    /// </summary>
    /// <param name="denseInput">Dense input matrix (M x K).</param>
    /// <param name="sparseValues">Output buffer for compressed values (M x K/2).</param>
    /// <param name="sparseIndices">Output buffer for packed indices (M x K/4 bytes).</param>
    /// <param name="M">Number of rows.</param>
    /// <param name="K">Number of columns (must be divisible by 4).</param>
    void Enforce2x4Sparsity(IGpuBuffer denseInput, IGpuBuffer sparseValues, IGpuBuffer sparseIndices, int M, int K);

    /// <summary>
    /// Decompresses a 2:4 sparse matrix back to dense format.
    /// </summary>
    /// <param name="sparseValues">Compressed values (M x K/2).</param>
    /// <param name="sparseIndices">Packed indices (M x K/4 bytes).</param>
    /// <param name="denseOutput">Output dense matrix (M x K).</param>
    /// <param name="M">Number of rows.</param>
    /// <param name="K">Number of columns.</param>
    void Decompress2x4Sparse(IGpuBuffer sparseValues, IGpuBuffer sparseIndices, IGpuBuffer denseOutput, int M, int K);

    /// <summary>
    /// Sparse GEMM with 2:4 structured sparsity: C = alpha * A_sparse * B + beta * C
    /// Provides up to 2x speedup over dense GEMM for 50% sparse matrices.
    /// </summary>
    /// <param name="sparseAValues">Compressed A values (M x K/2).</param>
    /// <param name="sparseAIndices">Packed A indices (M x K/4 bytes).</param>
    /// <param name="B">Dense B matrix (K x N).</param>
    /// <param name="C">Output C matrix (M x N).</param>
    /// <param name="M">Rows of A and C.</param>
    /// <param name="N">Columns of B and C.</param>
    /// <param name="K">Columns of A and rows of B (original dense dimension).</param>
    /// <param name="alpha">Scalar for A*B.</param>
    /// <param name="beta">Scalar for C.</param>
    void SparseGemm(
        IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices,
        IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K,
        float alpha = 1.0f, float beta = 0.0f);

    /// <summary>
    /// Fused sparse GEMM with bias and ReLU: output = ReLU(A_sparse * B + bias)
    /// </summary>
    IGpuBuffer SparseGemmBiasRelu(
        IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices,
        IGpuBuffer B, IGpuBuffer bias,
        int M, int N, int K);

    /// <summary>
    /// Allocates a byte buffer for sparse indices (1 byte per group of 4 elements).
    /// </summary>
    /// <param name="size">Number of bytes.</param>
    /// <returns>GPU buffer for byte data.</returns>
    IGpuBuffer AllocateByteBuffer(int size);

    #endregion

    #region CSR Sparse Operations (General Sparsity)

    /// <summary>
    /// Sparse Matrix-Dense Matrix multiplication (SpMM) in CSR format: C = A_csr * B
    /// Efficient for general sparse matrices like graph adjacency matrices.
    /// </summary>
    /// <param name="csrValues">Non-zero values of sparse A [nnz].</param>
    /// <param name="csrColIndices">Column indices for each value [nnz] (int32).</param>
    /// <param name="csrRowPointers">Row pointers [M+1] (int32).</param>
    /// <param name="denseB">Dense matrix B [K x N].</param>
    /// <param name="output">Output matrix C [M x N].</param>
    /// <param name="M">Rows of A and C.</param>
    /// <param name="K">Columns of A (rows of B).</param>
    /// <param name="N">Columns of B and C.</param>
    /// <param name="nnz">Number of non-zero elements in A.</param>
    void CsrSpMM(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer output,
        int M, int K, int N, int nnz);

    /// <summary>
    /// Fused CSR SpMM with bias addition: C = A_csr * B + bias
    /// </summary>
    /// <param name="csrValues">Non-zero values of sparse A [nnz].</param>
    /// <param name="csrColIndices">Column indices for each value [nnz] (int32).</param>
    /// <param name="csrRowPointers">Row pointers [M+1] (int32).</param>
    /// <param name="denseB">Dense matrix B [K x N].</param>
    /// <param name="bias">Bias vector [N] to add to each row.</param>
    /// <param name="output">Output matrix C [M x N].</param>
    /// <param name="M">Rows of A and C.</param>
    /// <param name="K">Columns of A (rows of B).</param>
    /// <param name="N">Columns of B and C.</param>
    /// <param name="nnz">Number of non-zero elements in A.</param>
    void CsrSpMMBias(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer bias,
        IGpuBuffer output,
        int M, int K, int N, int nnz);

    /// <summary>
    /// Scatter-add operation for graph aggregation: output[target[i]] += values[i] * input[source[i]]
    /// Efficient for edge-based message passing in GNNs.
    /// </summary>
    /// <param name="input">Input node features [numNodes x features].</param>
    /// <param name="sourceIndices">Source node indices [numEdges] (int32).</param>
    /// <param name="targetIndices">Target node indices [numEdges] (int32).</param>
    /// <param name="edgeValues">Edge weights [numEdges]. Can be null for unweighted graphs.</param>
    /// <param name="output">Output aggregated features [numNodes x features]. Must be zero-initialized.</param>
    /// <param name="numNodes">Number of nodes.</param>
    /// <param name="numEdges">Number of edges.</param>
    /// <param name="features">Number of features per node.</param>
    void ScatterAddEdges(
        IGpuBuffer input,
        IGpuBuffer sourceIndices,
        IGpuBuffer targetIndices,
        IGpuBuffer? edgeValues,
        IGpuBuffer output,
        int numNodes, int numEdges, int features);

    /// <summary>
    /// CSR-based max aggregation: output[i, f] = max over neighbors j of input[j, f]
    /// Used for graph neural network max pooling over neighbors.
    /// </summary>
    /// <param name="csrColIndices">Column indices (neighbor indices) [nnz] (int32).</param>
    /// <param name="csrRowPointers">Row pointers [M+1] (int32).</param>
    /// <param name="input">Input features [K x N] where K is number of source nodes.</param>
    /// <param name="output">Output features [M x N].</param>
    /// <param name="M">Number of target nodes (rows).</param>
    /// <param name="K">Number of source nodes.</param>
    /// <param name="N">Number of features.</param>
    void CsrSegmentedMax(
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer input,
        IGpuBuffer output,
        int M, int K, int N);

    /// <summary>
    /// CSR-based min aggregation: output[i, f] = min over neighbors j of input[j, f]
    /// Used for graph neural network min pooling over neighbors.
    /// </summary>
    /// <param name="csrColIndices">Column indices (neighbor indices) [nnz] (int32).</param>
    /// <param name="csrRowPointers">Row pointers [M+1] (int32).</param>
    /// <param name="input">Input features [K x N] where K is number of source nodes.</param>
    /// <param name="output">Output features [M x N].</param>
    /// <param name="M">Number of target nodes (rows).</param>
    /// <param name="K">Number of source nodes.</param>
    /// <param name="N">Number of features.</param>
    void CsrSegmentedMin(
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer input,
        IGpuBuffer output,
        int M, int K, int N);

    /// <summary>
    /// CSR-based standard deviation aggregation: output[i, f] = stddev over neighbors j of input[j, f]
    /// Computes sqrt(variance) per segment for graph neural networks.
    /// </summary>
    /// <param name="csrColIndices">Column indices (neighbor indices) [nnz] (int32).</param>
    /// <param name="csrRowPointers">Row pointers [M+1] (int32).</param>
    /// <param name="input">Input features [K x N] where K is number of source nodes.</param>
    /// <param name="output">Output features [M x N].</param>
    /// <param name="M">Number of target nodes (rows).</param>
    /// <param name="K">Number of source nodes.</param>
    /// <param name="N">Number of features.</param>
    /// <param name="epsilon">Small value for numerical stability (default 1e-8).</param>
    void CsrSegmentedStdDev(
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer input,
        IGpuBuffer output,
        int M, int K, int N,
        float epsilon = 1e-8f);

    #endregion

    #region Reduction Operations

    /// <summary>
    /// Sum all elements in buffer.
    /// </summary>
    float Sum(IGpuBuffer A, int size);

    /// <summary>
    /// Find maximum element in buffer.
    /// </summary>
    float Max(IGpuBuffer A, int size);

    /// <summary>
    /// Find minimum element in buffer.
    /// </summary>
    float Min(IGpuBuffer A, int size);

    /// <summary>
    /// Sum along axis for batched data.
    /// </summary>
    void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize);

    #endregion

    #region Synchronization

    /// <summary>
    /// Waits for all GPU operations to complete.
    /// </summary>
    void Synchronize();

    #endregion

    #region Convolution Operations

    void Conv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW);

    void Conv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW);

    void Conv2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW);

    void Conv3D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inDepth, int inHeight, int inWidth,
        int outChannels, int outDepth, int outHeight, int outWidth,
        int kernelD, int kernelH, int kernelW,
        int strideD, int strideH, int strideW,
        int padD, int padH, int padW,
        int dilationD, int dilationH, int dilationW);

    /// <summary>1D convolution: [batch, inCh, length] x [outCh, inCh, kernelLen] -> [batch, outCh, outLen]</summary>
    void Conv1D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation);

    /// <summary>1D convolution backward w.r.t. input</summary>
    void Conv1DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation);

    /// <summary>1D convolution backward w.r.t. kernel</summary>
    void Conv1DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation);

    /// <summary>
    /// Im2col: extract sliding patches from 4D input into column matrix.
    /// Input layout: [batch, channels, height, width] (NCHW, row-major contiguous).
    /// Output layout: [batch, channels * kernelH * kernelW, outH * outW] where
    /// outH = (height + 2*padH - kernelH) / strideH + 1, outW = (width + 2*padW - kernelW) / strideW + 1.
    /// Dilation is fixed at 1. Padded positions are filled with zero.
    /// </summary>
    void Unfold(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int height, int width,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW);

    /// <summary>
    /// Col2im: fold column matrix back into 4D spatial tensor.
    /// Inverse of <see cref="Unfold"/>. Overlapping regions are summed (accumulated).
    /// Implementations MUST zero the output buffer before accumulation.
    /// Input layout: [batch, channels * kernelH * kernelW, L].
    /// Output layout: [batch, channels, outputH, outputW] (NCHW, row-major contiguous).
    /// </summary>
    void Fold(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int outputH, int outputW,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW);

    void DepthwiseConv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW);

    void ConvTranspose2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW);

    /// <summary>
    /// Computes the gradient of ConvTranspose2D w.r.t. input.
    /// </summary>
    void ConvTranspose2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW);

    /// <summary>
    /// Computes the gradient of ConvTranspose2D w.r.t. kernel.
    /// </summary>
    void ConvTranspose2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW);

    /// <summary>
    /// Performs locally connected 2D convolution where each spatial position has unique weights.
    /// </summary>
    /// <param name="input">Input tensor [batch, inChannels, inHeight, inWidth].</param>
    /// <param name="weights">Weights tensor [outH, outW, outChannels, inChannels, kernelH, kernelW].</param>
    /// <param name="bias">Optional bias tensor [outChannels].</param>
    /// <param name="output">Output tensor [batch, outChannels, outHeight, outWidth].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inChannels">Number of input channels.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="outChannels">Number of output channels.</param>
    /// <param name="outHeight">Output height.</param>
    /// <param name="outWidth">Output width.</param>
    /// <param name="kernelH">Kernel height.</param>
    /// <param name="kernelW">Kernel width.</param>
    /// <param name="strideH">Stride in height dimension.</param>
    /// <param name="strideW">Stride in width dimension.</param>
    void LocallyConnectedConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW);

    /// <summary>
    /// Backward pass for locally connected conv2d - computes input gradients.
    /// </summary>
    void LocallyConnectedConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW);

    /// <summary>
    /// Backward pass for locally connected conv2d - computes weight gradients.
    /// </summary>
    void LocallyConnectedConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW);

    /// <summary>
    /// Backward pass for locally connected conv2d - computes bias gradients.
    /// </summary>
    void LocallyConnectedConv2DBackwardBias(IGpuBuffer gradOutput, IGpuBuffer gradBias,
        int batch, int outChannels, int outHeight, int outWidth);

    /// <summary>
    /// Performs deformable 2D convolution with learnable offsets (DCNv1/v2).
    /// </summary>
    /// <param name="input">Input tensor [batch, inChannels, inHeight, inWidth].</param>
    /// <param name="weights">Weights tensor [outChannels, inChannels/groups, kernelH, kernelW].</param>
    /// <param name="offsets">Offsets tensor [batch, 2*kernelH*kernelW*deformGroups, outH, outW].</param>
    /// <param name="mask">Optional modulation mask [batch, kernelH*kernelW*deformGroups, outH, outW] (for DCNv2).</param>
    /// <param name="output">Output tensor [batch, outChannels, outHeight, outWidth].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inChannels">Number of input channels.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="outChannels">Number of output channels.</param>
    /// <param name="outHeight">Output height.</param>
    /// <param name="outWidth">Output width.</param>
    /// <param name="kernelH">Kernel height.</param>
    /// <param name="kernelW">Kernel width.</param>
    /// <param name="strideH">Stride in height dimension.</param>
    /// <param name="strideW">Stride in width dimension.</param>
    /// <param name="padH">Padding in height dimension.</param>
    /// <param name="padW">Padding in width dimension.</param>
    /// <param name="dilationH">Dilation in height dimension.</param>
    /// <param name="dilationW">Dilation in width dimension.</param>
    /// <param name="groups">Number of convolution groups.</param>
    /// <param name="deformGroups">Number of deformable groups.</param>
    void DeformableConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups);

    /// <summary>
    /// Backward pass for deformable conv2d - computes input gradients.
    /// </summary>
    void DeformableConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups);

    /// <summary>
    /// Backward pass for deformable conv2d - computes weight gradients.
    /// </summary>
    void DeformableConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups);

    /// <summary>
    /// Backward pass for deformable conv2d - computes offset gradients.
    /// </summary>
    void DeformableConv2DBackwardOffset(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradOffsets,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups);

    /// <summary>
    /// Backward pass for deformable conv2d - computes mask gradients (for DCNv2).
    /// </summary>
    void DeformableConv2DBackwardMask(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer gradMask,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups);

    #endregion

    #region Pooling Operations

    void MaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW);

    void MaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW);

    void AvgPool2D(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        bool countIncludePad);

    void AvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        bool countIncludePad);

    /// <summary>
    /// Global average pooling - reduces each spatial plane to a single value by averaging.
    /// </summary>
    void GlobalAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width);

    /// <summary>
    /// Global max pooling - reduces each spatial plane to a single value by taking the maximum.
    /// Note: For backward pass with GlobalMaxPool2DBackward, use the overload that outputs indices.
    /// </summary>
    void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width);

    /// <summary>
    /// Global max pooling with index output for backward pass.
    /// Indices are stored as flattened position (h * width + w) for each (batch, channel).
    /// </summary>
    /// <param name="input">Input buffer [batch * channels * height * width].</param>
    /// <param name="output">Output buffer [batch * channels].</param>
    /// <param name="indices">Index buffer [batch * channels] - stores position of max value for backward pass.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="height">Input height.</param>
    /// <param name="width">Input width.</param>
    void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer indices, int batch, int channels, int height, int width);

    /// <summary>
    /// Backward pass for global average pooling.
    /// Broadcasts gradient to all spatial positions and scales by 1/(height*width).
    /// gradInput[b,c,h,w] = gradOutput[b,c] / (height * width)
    /// </summary>
    void GlobalAvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int height, int width);

    /// <summary>
    /// Backward pass for global max pooling.
    /// Scatters gradient to the positions that had maximum values.
    /// Requires indices from GlobalMaxPool2D(input, output, indices, ...) forward pass.
    /// gradInput[b,c,h,w] = gradOutput[b,c] if (h,w) was max position, else 0
    /// </summary>
    void GlobalMaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput, int batch, int channels, int height, int width);
    void AdaptiveAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth);

    /// <summary>
    /// Performs 3D max pooling on volumetric input data.
    /// Input/output are in NCDHW format (batch, channels, depth, height, width).
    /// </summary>
    /// <param name="input">Input buffer [batch * channels * inDepth * inHeight * inWidth].</param>
    /// <param name="output">Output buffer [batch * channels * outDepth * outHeight * outWidth].</param>
    /// <param name="indices">Optional output buffer for max indices [batch * channels * outDepth * outHeight * outWidth * 3] for backprop.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="inDepth">Input depth.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="outDepth">Output depth.</param>
    /// <param name="outHeight">Output height.</param>
    /// <param name="outWidth">Output width.</param>
    /// <param name="kernelD">Pooling kernel depth.</param>
    /// <param name="kernelH">Pooling kernel height.</param>
    /// <param name="kernelW">Pooling kernel width.</param>
    /// <param name="strideD">Stride in depth dimension.</param>
    /// <param name="strideH">Stride in height dimension.</param>
    /// <param name="strideW">Stride in width dimension.</param>
    void MaxPool3D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int outDepth, int outHeight, int outWidth,
        int kernelD, int kernelH, int kernelW,
        int strideD, int strideH, int strideW);

    /// <summary>
    /// Backward pass for 3D max pooling (NCDHW format).
    /// Routes gradients back to the positions that had max values in the forward pass.
    /// </summary>
    /// <param name="gradOutput">Gradient of loss w.r.t. output [batch * channels * outDepth * outHeight * outWidth].</param>
    /// <param name="indices">Flat indices from forward pass [batch * channels * outDepth * outHeight * outWidth].</param>
    /// <param name="gradInput">Gradient w.r.t. input (output) [batch * channels * inDepth * inHeight * inWidth].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="inDepth">Input depth.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="outDepth">Output depth.</param>
    /// <param name="outHeight">Output height.</param>
    /// <param name="outWidth">Output width.</param>
    void MaxPool3DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int outDepth, int outHeight, int outWidth);

    #endregion

    #region Spatial Transformer Operations

    /// <summary>
    /// Generates an affine sampling grid for spatial transformation.
    /// Given a batch of 2x3 affine transformation matrices (theta), generates a grid of
    /// normalized coordinates [-1, 1] that can be used with GridSample.
    /// </summary>
    /// <param name="theta">Affine transformation matrices [batch, 2, 3] = [batch * 6] in row-major.</param>
    /// <param name="grid">Output sampling grid [batch, outputHeight, outputWidth, 2] = [batch * outputHeight * outputWidth * 2].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="outputHeight">Height of the output grid.</param>
    /// <param name="outputWidth">Width of the output grid.</param>
    void AffineGrid(IGpuBuffer theta, IGpuBuffer grid, int batch, int outputHeight, int outputWidth);

    /// <summary>
    /// Samples from input using a sampling grid with bilinear interpolation.
    /// Given an input tensor and a grid of sampling locations, produces an output by
    /// sampling the input at the specified grid locations using bilinear interpolation.
    /// </summary>
    /// <param name="input">Input tensor [batch, channels, inHeight, inWidth] in NCHW format.</param>
    /// <param name="grid">Sampling grid [batch, outHeight, outWidth, 2] with (x, y) coordinates in [-1, 1].</param>
    /// <param name="output">Output tensor [batch, channels, outHeight, outWidth].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="outHeight">Output height.</param>
    /// <param name="outWidth">Output width.</param>
    /// <param name="paddingMode">Padding mode: 0=zeros, 1=border, 2=reflection.</param>
    /// <param name="alignCorners">If true, [-1, 1] maps to corner pixels; otherwise to edge pixels.</param>
    void GridSample(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
        int paddingMode = 0, bool alignCorners = false);

    /// <summary>
    /// Backward pass for GridSample - computes gradients for input and grid.
    /// </summary>
    /// <param name="gradOutput">Gradient from upstream [batch, channels, outHeight, outWidth].</param>
    /// <param name="input">Original input from forward pass [batch, channels, inHeight, inWidth].</param>
    /// <param name="grid">Sampling grid from forward pass [batch, outHeight, outWidth, 2].</param>
    /// <param name="gradInput">Gradient with respect to input [batch, channels, inHeight, inWidth].</param>
    /// <param name="gradGrid">Gradient with respect to grid [batch, outHeight, outWidth, 2].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="outHeight">Output height.</param>
    /// <param name="outWidth">Output width.</param>
    /// <param name="paddingMode">Padding mode: 0=zeros, 1=border, 2=reflection.</param>
    /// <param name="alignCorners">If true, [-1, 1] maps to corner pixels.</param>
    void GridSampleBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid,
        IGpuBuffer gradInput, IGpuBuffer gradGrid,
        int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
        int paddingMode = 0, bool alignCorners = false);

    #endregion

    #region Normalization Operations

    void BatchNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        int batch, int channels, int spatialSize, float epsilon, float momentum, bool training);

    /// <summary>
    /// Attempts to execute a fused BatchNorm + Activation kernel in a single pass.
    /// Returns false if the backend does not support the requested activation fusion,
    /// in which case the caller should fall back to separate BatchNorm + Activation calls.
    /// </summary>
    bool TryFusedBatchNormActivation(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        int batch, int channels, int spatialSize, float epsilon, float momentum, bool training,
        FusedActivationType activation);

    void BatchNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batch, int channels, int spatialSize, float epsilon);

    void LayerNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batchSize, int normalizedSize, float epsilon);

    void LayerNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batchSize, int normalizedSize, float epsilon);

    void GroupNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int numGroups, int channels, int spatialSize, float epsilon);

    void InstanceNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int channels, int spatialSize, float epsilon);

    /// <summary>
    /// Computes the backward pass for Instance Normalization.
    /// </summary>
    /// <param name="gradOutput">Gradient from the next layer [batch, channels, spatialSize].</param>
    /// <param name="input">Original input from forward pass [batch, channels, spatialSize].</param>
    /// <param name="gamma">Scale parameters [channels].</param>
    /// <param name="saveMean">Saved mean from forward pass [batch, channels].</param>
    /// <param name="saveInvVar">Saved inverse variance from forward pass [batch, channels].</param>
    /// <param name="gradInput">Output gradient with respect to input [batch, channels, spatialSize].</param>
    /// <param name="gradGamma">Output gradient with respect to gamma [channels].</param>
    /// <param name="gradBeta">Output gradient with respect to beta [channels].</param>
    /// <param name="batch">Number of samples in the batch.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="spatialSize">Spatial size (H * W for 4D input).</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    void InstanceNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batch, int channels, int spatialSize, float epsilon);

    void RmsNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer saveRms,
        int batchSize, int normalizedSize, float epsilon);

    /// <summary>
    /// Computes the backward pass for RMS normalization.
    /// </summary>
    /// <param name="gradOutput">Gradient from the next layer (batchSize x normalizedSize).</param>
    /// <param name="input">Original input from forward pass (batchSize x normalizedSize).</param>
    /// <param name="gamma">Scale parameters (normalizedSize).</param>
    /// <param name="saveRms">Saved RMS values from forward pass (batchSize).</param>
    /// <param name="gradInput">Output gradient with respect to input (batchSize x normalizedSize).</param>
    /// <param name="gradGamma">Output gradient with respect to gamma (normalizedSize).</param>
    /// <param name="batchSize">Number of samples in the batch.</param>
    /// <param name="normalizedSize">Size of the normalized dimension.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    void RmsNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer saveRms,
        IGpuBuffer gradInput, IGpuBuffer gradGamma, int batchSize, int normalizedSize, float epsilon);

    #endregion

    #region Dropout and Regularization

    void Dropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer mask, int size, float dropoutRate, ulong seed, bool training);
    void DropoutBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size, float dropoutRate);

    /// <summary>
    /// Attempts a fused BiasAdd + Dropout in a single kernel launch, eliminating one
    /// global memory round-trip. Returns false if the backend doesn't support fusion,
    /// in which case the caller should fall back to separate BiasAdd + Dropout calls.
    /// </summary>
    /// <param name="input">Input buffer [rows x cols].</param>
    /// <param name="output">Output buffer [rows x cols].</param>
    /// <param name="bias">Bias vector [cols].</param>
    /// <param name="mask">Dropout mask buffer [rows x cols] (0 = dropped, nonzero = kept).</param>
    /// <param name="rows">Number of rows (batch * sequence length, etc.).</param>
    /// <param name="cols">Number of columns (feature dimension).</param>
    /// <param name="dropoutRate">Probability of dropping each element.</param>
    /// <param name="scale">Scale factor for kept elements (typically 1/(1-dropoutRate)).</param>
    bool TryFusedBiasDropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer bias, IGpuBuffer mask,
        int rows, int cols, float dropoutRate, float scale);

    #endregion

    #region Embedding Operations

    void Embedding(IGpuBuffer indices, IGpuBuffer embeddingTable, IGpuBuffer output, int numIndices, int embeddingDim);
    void EmbeddingBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradEmbedding, int numIndices, int embeddingDim, int vocabSize);
    IGpuBuffer AllocateIntBuffer(int size);
    IGpuBuffer AllocateIntBuffer(int[] data);

    /// <summary>In-place int upload (no allocation) — refreshes a stable embedding-index buffer each step.
    /// Used to refresh device-resident embedding indices without replacing the buffer object.</summary>
    void UploadIntBufferInPlace(int[] data, IGpuBuffer buffer);

    /// <summary>
    /// Writes <paramref name="data"/> into the existing <paramref name="buffer"/> (same device address, no
    /// reallocation), as <see cref="UploadIntBufferInPlace"/> does for int data. A captured graph or a resident binding
    /// that recorded the address reads the fresh values.
    /// </summary>
    void UploadBufferInPlace([ReadOnlyOperand] float[] data, IGpuBuffer buffer);

    #endregion

    #region Dot Product Operations

    /// <summary>
    /// Computes dot product of two GPU buffers: result = sum(a[i] * b[i]).
    /// </summary>
    void DotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result, int size);

    /// <summary>
    /// Computes strided dot product: result = sum(a[i] * b[bOffset + i * bStride]).
    /// </summary>
    void StridedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
        int aSize, int bSize, int bOffset, int bStride);

    /// <summary>
    /// Computes batched dot products for multiple vector pairs.
    /// a and b are [batchSize, vecSize], result is [batchSize].
    /// </summary>
    void BatchedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
        int batchSize, int vecSize);

    #endregion

    #region Attention Operations

    /// <param name="softcap">Optional attention-logit soft-cap (Gemma-2): when &gt; 0, each scaled score
    /// is passed through <c>softcap · tanh(score / softcap)</c> before the softmax. 0 disables it.</param>
    /// <param name="numKVHeads">Grouped-Query Attention: number of key/value heads, each shared by
    /// <c>numHeads / numKVHeads</c> query heads. When &lt;= 0 it defaults to <paramref name="numHeads"/> (standard
    /// multi-head attention). When &gt; 0 the key/value buffers are sized [batch * numKVHeads * seqK * headDim] and
    /// the shared K/V heads are broadcast internally — the caller never materializes the expanded K/V.</param>
    void ScaledDotProductAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? attentionWeights, IGpuBuffer? mask,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal, float softcap = 0.0f,
        int numKVHeads = 0);

    void ScaledDotProductAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer attentionWeights, IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal);

    /// <summary>
    /// Fused interleaved Rotary Position Embedding (RoPE), the GPT-NeoX / LLaMA / GGML variant that rotates each
    /// adjacent dim pair (2i, 2i+1). Operates on a row-major [rows, headDim] view (rows = leading * seqLen) and
    /// writes the rotated result to <paramref name="output"/> (may alias <paramref name="input"/>). The cos/sin
    /// caches are precomputed host-side as [maxSeq, headDim/2] and indexed by absolute position
    /// (startPosition + rowWithinSequence).
    /// </summary>
    /// <param name="input">Q or K activations, [rows * headDim] row-major, GPU-resident.</param>
    /// <param name="cos">Cosine cache [maxSeq * (headDim/2)], GPU-resident.</param>
    /// <param name="sin">Sine cache [maxSeq * (headDim/2)], GPU-resident.</param>
    /// <param name="output">Rotated output [rows * headDim], GPU-resident.</param>
    /// <param name="rows">Number of (leading × seq) rows.</param>
    /// <param name="headDim">Per-head dimension (must be even).</param>
    /// <param name="seqLen">Sequence length, used to recover the position of each row.</param>
    /// <param name="startPosition">Absolute position of the first sequence element (for incremental decode).</param>
    void RopeInterleaved(IGpuBuffer input, IGpuBuffer cos, IGpuBuffer sin, IGpuBuffer output,
        int rows, int headDim, int seqLen, int startPosition);

    void FlashAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? mask, int batch, int numHeads, int seqLen, int headDim, float scale, bool isCausal);

    /// <summary>
    /// Memory-efficient FlashAttention with log-sum-exp statistics for backward pass.
    /// </summary>
    /// <param name="query">Query tensor buffer [batch * heads * seqQ * headDim].</param>
    /// <param name="key">Key tensor buffer [batch * heads * seqK * headDim].</param>
    /// <param name="value">Value tensor buffer [batch * heads * seqK * headDim].</param>
    /// <param name="output">Output buffer [batch * heads * seqQ * headDim].</param>
    /// <param name="softmaxStats">Log-sum-exp statistics [batch * heads * seqQ].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="seqQ">Query sequence length.</param>
    /// <param name="seqK">Key sequence length.</param>
    /// <param name="headDim">Dimension per head.</param>
    /// <param name="scale">Scaling factor (typically 1/sqrt(headDim)).</param>
    /// <param name="isCausal">If true, applies causal masking.</param>
    /// <param name="attentionBias">Optional additive attention bias buffer [batch * heads * seqQ * seqK] or [heads * seqQ * seqK] for ALiBi/relative position bias. Added after QK^T * scale, before softmax.</param>
    /// <param name="biasBatchStride">Batch stride for bias indexing. Set to numHeads * seqQ * seqK for 4D bias, or 0 for 3D (batch-broadcast).</param>
    /// <param name="dropoutRate">Attention dropout fused into the kernel, in [0, 1); 0 disables it. Weight (i, j) of slice
    /// b * numHeads + h is dropped by the counter-based hash of AttentionDropoutMask, and kept weights are scaled by
    /// 1 / (1 - rate), so every backend and the CPU draw the same mask.</param>
    /// <param name="dropoutSeed">Seed of the dropout mask.</param>
    void FlashAttentionV2(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer softmaxStats,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
        IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0);

    /// <summary>
    /// Backward pass for FlashAttention using recomputation for memory efficiency.
    /// Bias parameters are passed through to the GPU kernel for score recomputation during backward.
    /// </summary>
    /// <param name="attentionBias">Optional additive attention bias buffer, must match what was used in the forward pass. Used for score recomputation; no bias gradient is produced.</param>
    /// <param name="biasBatchStride">Batch stride for bias indexing, must match the forward pass.</param>
    /// <param name="dropoutRate">The forward's attention dropout rate; the kernel regenerates its mask.</param>
    /// <param name="dropoutSeed">The forward's dropout seed.</param>
    void FlashAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer softmaxStats,
        IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
        IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0);

    /// <summary>
    /// Grouped Query Attention - multiple query heads share same KV heads.
    /// </summary>
    /// <param name="query">Query buffer [batch * numQHeads * seqQ * headDim].</param>
    /// <param name="key">Key buffer [batch * numKVHeads * seqK * headDim].</param>
    /// <param name="value">Value buffer [batch * numKVHeads * seqK * headDim].</param>
    /// <param name="output">Output buffer [batch * numQHeads * seqQ * headDim].</param>
    /// <param name="attentionWeights">Optional attention weights [batch * numQHeads * seqQ * seqK].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="numQHeads">Number of query heads.</param>
    /// <param name="numKVHeads">Number of key-value heads (numQHeads must be divisible by numKVHeads).</param>
    /// <param name="seqQ">Query sequence length.</param>
    /// <param name="seqK">Key sequence length.</param>
    /// <param name="headDim">Dimension per head.</param>
    /// <param name="scale">Scaling factor.</param>
    /// <param name="isCausal">If true, applies causal masking.</param>
    void GroupedQueryAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? attentionWeights,
        int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal);

    /// <summary>
    /// Backward pass for Grouped Query Attention.
    /// </summary>
    void GroupedQueryAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer attentionWeights,
        IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale,
        int numQueriesPerKV);

    #endregion

    #region Transpose and Reshape

    void Transpose(IGpuBuffer A, IGpuBuffer B, int rows, int cols);
    void BatchedTranspose(IGpuBuffer A, IGpuBuffer B, int batch, int rows, int cols);
    void Permute(IGpuBuffer input, IGpuBuffer output, int[] shape, int[] permutation);
    void Copy(IGpuBuffer source, IGpuBuffer destination, int size);
    void Fill(IGpuBuffer buffer, float value, int size);

    /// <summary>
    /// Copies a 2D region from source to destination with different strides.
    /// Useful for concatenating features: dest[row, destColOffset:destColOffset+srcCols] = src[row, :]
    /// </summary>
    /// <param name="source">Source buffer [numRows x srcCols].</param>
    /// <param name="destination">Destination buffer [numRows x destTotalCols].</param>
    /// <param name="numRows">Number of rows to copy.</param>
    /// <param name="srcCols">Number of columns in source.</param>
    /// <param name="destTotalCols">Total columns in destination.</param>
    /// <param name="destColOffset">Column offset in destination where source data is copied.</param>
    void Copy2DStrided(IGpuBuffer source, IGpuBuffer destination, int numRows, int srcCols, int destTotalCols, int destColOffset);

    /// <summary>
    /// Performs nearest-neighbor upsampling on 2D spatial data.
    /// Each input pixel is replicated scaleFactor x scaleFactor times in the output.
    /// </summary>
    /// <param name="input">Input buffer [batchChannels x height x width].</param>
    /// <param name="output">Output buffer [batchChannels x (height*scaleFactor) x (width*scaleFactor)].</param>
    /// <param name="batchChannels">Combined batch and channel dimensions.</param>
    /// <param name="height">Input height.</param>
    /// <param name="width">Input width.</param>
    /// <param name="scaleFactor">Upsampling scale factor (applied to both height and width).</param>
    void NearestNeighborUpsample(IGpuBuffer input, IGpuBuffer output, int batchChannels, int height, int width, int scaleFactor);

    /// <summary>
    /// Backward pass for 2D nearest neighbor upsampling.
    /// Accumulates gradients from each output pixel in a scale block back to the corresponding input pixel.
    /// </summary>
    /// <param name="gradOutput">Gradient w.r.t. output [batchChannels x (height*scaleFactor) x (width*scaleFactor)].</param>
    /// <param name="gradInput">Gradient w.r.t. input (output) [batchChannels x height x width].</param>
    /// <param name="batchChannels">Combined batch and channel dimensions.</param>
    /// <param name="height">Input height.</param>
    /// <param name="width">Input width.</param>
    /// <param name="scaleFactor">Upsampling scale factor (applied to both height and width).</param>
    void NearestNeighborUpsampleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batchChannels, int height, int width, int scaleFactor);

    /// <summary>
    /// Performs 3D nearest-neighbor upsampling on volumetric data.
    /// Each voxel is replicated to fill a [scaleD x scaleH x scaleW] block.
    /// </summary>
    /// <param name="input">Input buffer in NCDHW format [batch * channels * inDepth * inHeight * inWidth].</param>
    /// <param name="output">Output buffer in NCDHW format [batch * channels * outDepth * outHeight * outWidth].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="inDepth">Input depth.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="scaleD">Upsampling factor for depth dimension.</param>
    /// <param name="scaleH">Upsampling factor for height dimension.</param>
    /// <param name="scaleW">Upsampling factor for width dimension.</param>
    void NearestNeighborUpsample3D(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int scaleD, int scaleH, int scaleW);

    /// <summary>
    /// Backward pass for 3D nearest neighbor upsampling.
    /// Accumulates gradients from each output voxel in a scale block back to the corresponding input voxel.
    /// </summary>
    /// <param name="gradOutput">Gradient w.r.t. output [batch * channels * outDepth * outHeight * outWidth].</param>
    /// <param name="gradInput">Gradient w.r.t. input (output) [batch * channels * inDepth * inHeight * inWidth].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="inDepth">Input depth.</param>
    /// <param name="inHeight">Input height.</param>
    /// <param name="inWidth">Input width.</param>
    /// <param name="scaleD">Upsampling factor for depth dimension.</param>
    /// <param name="scaleH">Upsampling factor for height dimension.</param>
    /// <param name="scaleW">Upsampling factor for width dimension.</param>
    void NearestNeighborUpsample3DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int scaleD, int scaleH, int scaleW);

    #endregion

    #region Activation Gradients

    void ReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void SigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size);
    void TanhBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size);
    void GeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void SoftmaxBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int batchSize, int features);
    void LeakyRelu(IGpuBuffer A, IGpuBuffer B, float alpha, int size);
    void LeakyReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, int size);
    void Elu(IGpuBuffer A, IGpuBuffer B, float alpha, int size);
    void EluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer output, IGpuBuffer gradInput, float alpha, int size);
    void Swish(IGpuBuffer A, IGpuBuffer B, int size);
    void SwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void Silu(IGpuBuffer A, IGpuBuffer B, int size);
    void SiluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void Mish(IGpuBuffer A, IGpuBuffer B, int size);
    void MishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void Softplus(IGpuBuffer A, IGpuBuffer B, int size);
    void SoftplusBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void Hardswish(IGpuBuffer A, IGpuBuffer B, int size);
    void HardswishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void Selu(IGpuBuffer A, IGpuBuffer B, float alpha, float scale, int size);
    void SeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, float scale, int size);
    void Hardsigmoid(IGpuBuffer A, IGpuBuffer B, int size);
    void HardsigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void Hardtanh(IGpuBuffer A, IGpuBuffer B, float minVal, float maxVal, int size);
    void HardtanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float minVal, float maxVal, int size);
    void Relu6(IGpuBuffer A, IGpuBuffer B, int size);
    void Relu6Backward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);
    void PRelu(IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer output, int size, int alphaSize);
    void PReluBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer gradInput, int size, int alphaSize);
    void PReluBackwardAlpha(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradAlpha, int size, int alphaSize);
    void RRelu(IGpuBuffer input, IGpuBuffer noise, IGpuBuffer output, int size);
    void RReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer noise, IGpuBuffer gradInput, int size);
    void Threshold(IGpuBuffer input, IGpuBuffer output, float threshold, float value, int size);
    /// <summary>Soft shrinkage: <c>output = input - clamp(input, -lambda, lambda)</c> (0 where |input| &lt;= lambda).</summary>
    void SoftShrink(IGpuBuffer input, IGpuBuffer output, float lambda, int size);
    void ThresholdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float threshold, int size);
    /// <summary>
    /// Backward of the reciprocal: gradInput = -gradOutput * y * y, where <paramref name="input"/> holds the forward
    /// OUTPUT y = 1/x (not x), as <see cref="IEngine.ReciprocalBackward{T}"/> passes it. Every backend reads it so:
    /// CUDA, HIP, OpenCL and Vulkan always have, and Metal and WebGPU, which divided by x * x, do since #1680.
    /// </summary>
    void ReciprocalBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size);

    /// <summary>Backward for variance: dx = gradOutput * 2*(x - mean)/n</summary>
    void VarBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer gradInput, int outerSize, int reduceSize);

    /// <summary>Backward for standard deviation: dx = gradOutput * (x - mean)/(n * std)</summary>
    void StdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer std, IGpuBuffer gradInput, int outerSize, int reduceSize);

    /// <summary>Backward for masked fill: zero where mask is true, pass gradient through where false</summary>
    void MaskedFillBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size);

    /// <summary>Backward for where: route gradient to x where condition is true, to y where false</summary>
    void WhereBackward(IGpuBuffer gradOutput, IGpuBuffer condition, IGpuBuffer gradX, IGpuBuffer gradY, int size);

    /// <summary>Backward for L2 norm reduction: dx = gradOutput * x / norm</summary>
    void NormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer norm, IGpuBuffer gradInput, int outerSize, int reduceSize);

    /// <summary>Backward for log-sum-exp: dx = gradOutput * softmax(x)</summary>
    void LogSumExpBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer lse, IGpuBuffer gradInput, int outerSize, int reduceSize);

    /// <summary>1D average pooling: [batch, channels, length] -> [batch, channels, outLength]</summary>
    void AvgPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride);

    /// <summary>1D max pooling: [batch, channels, length] -> [batch, channels, outLength]</summary>
    void MaxPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride);

    /// <summary>Bilinear upsampling for 2D spatial data: [batch, channels, inH, inW] -> [batch, channels, outH, outW]</summary>
    void BilinearUpsample2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int outH, int outW);

    /// <summary>Fused scatter-mean: accumulates values by index and divides by count</summary>
    void ScatterMean(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, IGpuBuffer counts, int sourceSize, int outputSize, int featureSize);

    #endregion

    #region Loss Functions

    // ============================================================================
    // LOSS FUNCTION REDUCTION CONVENTION:
    // All loss functions in this API use MEAN reduction by default.
    // Forward pass: Returns mean loss = sum(element_losses) / batch_size
    // Backward pass: Gradients are scaled by 1/batch_size to match mean reduction.
    // ============================================================================

    /// <summary>
    /// Cross-entropy loss for multi-class classification. Reduction: MEAN.
    /// </summary>
    float CrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int batchSize, int numClasses);

    /// <summary>
    /// Backward pass for cross-entropy loss. Gradients scaled by 1/batchSize (mean reduction).
    /// </summary>
    void CrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int batchSize, int numClasses);

    /// <summary>
    /// Binary cross-entropy loss. Reduction: MEAN.
    /// </summary>
    float BinaryCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);

    /// <summary>
    /// Backward pass for binary cross-entropy loss. Gradients scaled by 1/size (mean reduction).
    /// </summary>
    void BinaryCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    /// <summary>
    /// Mean squared error loss. Reduction: MEAN.
    /// </summary>
    float MseLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);

    /// <summary>
    /// Backward pass for MSE loss. Gradients scaled by 2/size (derivative of mean reduction).
    /// </summary>
    void MseBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    /// <summary>
    /// Smooth L1 (Huber) loss. Reduction: MEAN.
    /// </summary>
    float SmoothL1Loss(IGpuBuffer predictions, IGpuBuffer targets, int size, float beta);

    /// <summary>
    /// Backward pass for Smooth L1 loss. Gradients scaled by 1/size (mean reduction).
    /// </summary>
    void SmoothL1Backward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float beta);

    /// <summary>
    /// Computes triplet loss for metric learning.
    /// Formula: loss = max(0, ||anchor - positive||² - ||anchor - negative||² + margin)
    /// </summary>
    /// <param name="anchor">Anchor embeddings [batchSize x embeddingDim].</param>
    /// <param name="positive">Positive embeddings [batchSize x embeddingDim].</param>
    /// <param name="negative">Negative embeddings [batchSize x embeddingDim].</param>
    /// <param name="batchSize">Number of triplets in the batch.</param>
    /// <param name="embeddingDim">Dimension of each embedding vector.</param>
    /// <param name="margin">Margin for triplet loss (typically 1.0).</param>
    /// <returns>Mean triplet loss across the batch.</returns>
    float TripletLoss(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative, int batchSize, int embeddingDim, float margin);

    /// <summary>
    /// Computes gradients for triplet loss.
    /// </summary>
    /// <param name="anchor">Anchor embeddings [batchSize x embeddingDim].</param>
    /// <param name="positive">Positive embeddings [batchSize x embeddingDim].</param>
    /// <param name="negative">Negative embeddings [batchSize x embeddingDim].</param>
    /// <param name="gradAnchor">Output gradient for anchor [batchSize x embeddingDim].</param>
    /// <param name="gradPositive">Output gradient for positive [batchSize x embeddingDim].</param>
    /// <param name="gradNegative">Output gradient for negative [batchSize x embeddingDim].</param>
    /// <param name="batchSize">Number of triplets in the batch.</param>
    /// <param name="embeddingDim">Dimension of each embedding vector.</param>
    /// <param name="margin">Margin for triplet loss (typically 1.0).</param>
    void TripletLossBackward(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative,
        IGpuBuffer gradAnchor, IGpuBuffer gradPositive, IGpuBuffer gradNegative,
        int batchSize, int embeddingDim, float margin);

    // Huber Loss (robust regression)
    float HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float delta);
    void HuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float delta);

    // Focal Loss (class imbalance)
    float FocalLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float alpha, float gamma);
    void FocalBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float alpha, float gamma);

    // Mean Absolute Error Loss
    float MaeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void MaeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Log-Cosh Loss
    float LogCoshLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void LogCoshBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Quantile Loss
    float QuantileLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float quantile);
    void QuantileBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float quantile);

    // Hinge Loss
    float HingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void HingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Squared Hinge Loss
    float SquaredHingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void SquaredHingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Poisson Loss
    float PoissonLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void PoissonBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Exponential Loss
    float ExponentialLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void ExponentialBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Modified Huber Loss
    float ModifiedHuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void ModifiedHuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Categorical Cross-Entropy Loss
    float CategoricalCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size);
    void CategoricalCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size);

    // Charbonnier Loss
    float CharbonnierLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float epsilon);
    void CharbonnierBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float epsilon);

    // Elastic Net Loss
    float ElasticNetLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float l1Weight, float l2Weight);
    void ElasticNetBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float l1Weight, float l2Weight);

    // Contrastive Loss
    /// <summary>
    /// Computes contrastive loss for similarity learning with paired embeddings.
    /// </summary>
    /// <param name="output1">First output embeddings [batchSize x embeddingDim].</param>
    /// <param name="output2">Second output embeddings [batchSize x embeddingDim].</param>
    /// <param name="labels">Similarity labels (0 for similar pairs to minimize distance, 1 for dissimilar pairs to push apart) [batchSize].</param>
    /// <param name="batchSize">Number of pairs in the batch.</param>
    /// <param name="embeddingDim">Dimension of each embedding vector.</param>
    /// <param name="margin">Margin for dissimilar pairs (typically 1.0).</param>
    /// <returns>Mean contrastive loss across the batch.</returns>
    float ContrastiveLoss(IGpuBuffer output1, IGpuBuffer output2, IGpuBuffer labels, int batchSize, int embeddingDim, float margin);

    /// <summary>
    /// Computes gradients for contrastive loss.
    /// </summary>
    /// <param name="output1">First output embeddings [batchSize x embeddingDim].</param>
    /// <param name="output2">Second output embeddings [batchSize x embeddingDim].</param>
    /// <param name="labels">Similarity labels (0 for similar pairs to minimize distance, 1 for dissimilar pairs to push apart) [batchSize].</param>
    /// <param name="gradOutput1">Output gradient for first embeddings [batchSize x embeddingDim].</param>
    /// <param name="gradOutput2">Output gradient for second embeddings [batchSize x embeddingDim].</param>
    /// <param name="batchSize">Number of pairs in the batch.</param>
    /// <param name="embeddingDim">Dimension of each embedding vector.</param>
    /// <param name="margin">Margin for dissimilar pairs (typically 1.0).</param>
    void ContrastiveBackward(IGpuBuffer output1, IGpuBuffer output2, IGpuBuffer labels,
        IGpuBuffer gradOutput1, IGpuBuffer gradOutput2,
        int batchSize, int embeddingDim, float margin);

    #endregion

    #region Gradient Clipping and Utility

    void Clamp(IGpuBuffer A, IGpuBuffer B, float min, float max, int size);
    float L2Norm(IGpuBuffer A, int size);
    void ClipByValue(IGpuBuffer A, IGpuBuffer B, float clipValue, int size);
    void ClipByNorm(IGpuBuffer A, IGpuBuffer B, float maxNorm, int size);
    void Fma(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, IGpuBuffer D, int size);
    void ScatterAdd(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer destination, int sourceSize, int destSize);

    /// <summary>
    /// Fused linear interpolation: output[i] = (1 - t) * a[i] + t * b[i].
    /// Single kernel launch, zero intermediate allocations.
    /// </summary>
    /// <param name="a">Start values buffer.</param>
    /// <param name="b">End values buffer.</param>
    /// <param name="output">Output buffer.</param>
    /// <param name="t">Interpolation factor (0 = a, 1 = b).</param>
    /// <param name="size">Number of elements.</param>
    void Lerp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float t, int size);

    /// <summary>
    /// Fused scaled addition: output[i] = scaleA * a[i] + scaleB * b[i].
    /// Single kernel launch for diffusion noise mixing (alpha * signal + sigma * noise).
    /// </summary>
    /// <param name="a">First input buffer.</param>
    /// <param name="b">Second input buffer.</param>
    /// <param name="output">Output buffer.</param>
    /// <param name="scaleA">Scale factor for first buffer.</param>
    /// <param name="scaleB">Scale factor for second buffer.</param>
    /// <param name="size">Number of elements.</param>
    void AddScaled(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float scaleA, float scaleB, int size);

    /// <summary>
    /// Computes standard deviation across elements: sqrt(variance).
    /// Uses a two-pass approach: first computes the mean via GPU reduction,
    /// then computes variance as the mean of squared deviations.
    /// </summary>
    /// <param name="input">Input buffer.</param>
    /// <param name="size">Number of elements.</param>
    /// <returns>Standard deviation of the buffer elements.</returns>
    float StdDev(IGpuBuffer input, int size);

    #endregion

    #region Mixed Precision

    /// <summary>
    /// Convert FP32 buffer to FP16 for mixed precision training.
    /// </summary>
    /// <remarks>
    /// <para><b>Buffer allocation:</b></para>
    /// <list type="bullet">
    /// <item>Input: Allocate(elementCount) - FP32 buffer with 4 bytes per element</item>
    /// <item>Output: AllocateByteBuffer(elementCount * 2) - FP16 buffer with 2 bytes per element</item>
    /// </list>
    /// <para>The 'size' parameter is always the element count, not byte count.</para>
    /// </remarks>
    /// <param name="input">Input buffer containing FP32 (float) elements [elementCount floats].</param>
    /// <param name="output">Output buffer for FP16 elements. Allocate with AllocateByteBuffer(elementCount * 2).</param>
    /// <param name="size">Number of elements to convert (element count, not bytes).</param>
    void ConvertToFp16(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>
    /// Convert FP16 buffer to FP32 for mixed precision training.
    /// </summary>
    /// <remarks>
    /// <para><b>Buffer allocation:</b></para>
    /// <list type="bullet">
    /// <item>Input: AllocateByteBuffer(elementCount * 2) - FP16 buffer with 2 bytes per element</item>
    /// <item>Output: Allocate(elementCount) - FP32 buffer with 4 bytes per element</item>
    /// </list>
    /// <para><b>Important note on buffer sizes:</b></para>
    /// <para>The 'size' parameter to this method is always the <b>element count</b>, not the byte count.
    /// When using AllocateByteBuffer, the IGpuBuffer.Size property returns the byte count (elementCount * 2),
    /// so callers must track element count separately or divide IGpuBuffer.Size by 2 when passing to this method.</para>
    /// <para>Example: If you have 1000 FP16 elements, allocate with AllocateByteBuffer(2000), but pass size=1000 here.</para>
    /// </remarks>
    /// <param name="input">Input buffer containing FP16 elements. Allocated with AllocateByteBuffer(elementCount * 2).
    /// Note: IGpuBuffer.Size returns byte count (elementCount * 2), not element count.</param>
    /// <param name="output">Output buffer for FP32 (float) elements [elementCount floats].</param>
    /// <param name="size">Number of elements to convert (element count, not bytes). If using IGpuBuffer.Size from a byte buffer, divide by 2.</param>
    void ConvertToFp32(IGpuBuffer input, IGpuBuffer output, int size);

    #endregion

    /// <summary>
    /// Computes the backward pass for scatter-add operation.
    /// The gradient of scatter-add is a gather operation that collects gradients from destination
    /// positions back to source positions.
    /// </summary>
    /// <param name="gradDestination">Gradient from the next layer at destination positions.</param>
    /// <param name="indices">Indices that were used in the forward scatter-add (same as forward).</param>
    /// <param name="gradSource">Output gradient with respect to source.</param>
    /// <param name="numIndices">Number of indices/source elements.</param>
    /// <param name="featureSize">Size of each feature vector being scattered.</param>
    void ScatterAddBackward(IGpuBuffer gradDestination, IGpuBuffer indices, IGpuBuffer gradSource,
        int numIndices, int featureSize);

    void Gather(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, int numIndices, int featureSize);

    /// <summary>
    /// Gather along one axis (torch.take_along_dim / gather): output[outer, j, inner] =
    /// input[outer, indices[outer, j, inner], inner]. The tensor is viewed as [outerSize, axisIn,
    /// innerSize]; the index tensor (and the output) as [outerSize, axisOut, innerSize]; indices select
    /// positions along the axis (each must be in [0, axisIn)).
    /// </summary>
    void TakeAlongDim(IGpuBuffer input, IGpuBuffer indices, IGpuBuffer output,
        int outerSize, int axisOut, int innerSize, int axisIn);

    /// <summary>
    /// 3-vector cross product along an axis of size 3. a/b/output viewed as [outerSize, 3, innerSize];
    /// out[o,:,i] = a[o,:,i] × b[o,:,i].
    /// </summary>
    void Cross3(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);

    /// <summary>
    /// Ldexp: output[i] = input[i] * 2^exponents[i], where <paramref name="exponents"/> is an INT buffer.
    /// </summary>
    void Ldexp(IGpuBuffer input, IGpuBuffer exponents, IGpuBuffer output, int size);

    /// <summary>
    /// 2-D Kronecker product: a is [am, an], b is [bp, bq], output is [am*bp, an*bq] with
    /// output[i*bp+k, j*bq+l] = a[i,j] * b[k,l].
    /// </summary>
    void Kron2D(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int am, int an, int bp, int bq);

    /// <summary>
    /// searchsorted/bucketize: per value, binary-search its insertion index into the 1-D sorted
    /// sequence. <paramref name="right"/>=0 is lower_bound (seq[i-1] &lt; v &lt;= seq[i]); =1 is
    /// upper_bound (seq[i-1] &lt;= v &lt; seq[i]). The index is written as a float (exact for the small
    /// index range).
    /// </summary>
    void SearchSorted(IGpuBuffer sortedSeq, IGpuBuffer values, IGpuBuffer output, int seqLen, int numValues, int right);

    /// <summary>
    /// IEEE nextafter: output[i] = the next representable float after a[i] in the direction of b[i].
    /// Implementations MUST detect NaN via the bit pattern (fast-math hazard) and manipulate the float
    /// bits directly.
    /// </summary>
    void NextAfter(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>
    /// index_copy / index_fill scatter-write along an axis. <paramref name="output"/> must already hold
    /// the original tensor. Viewing output as [outerSize, dstAxis, innerSize] and the 1-D index list of
    /// length idxAxis: for each (outer, j, inner), output[outer, indices[j], inner] = mode==0 ?
    /// source[outer, j, inner] : fillValue. Out-of-range index entries are skipped. (Duplicate indices
    /// in copy-mode are unspecified, matching torch.index_copy.)
    /// </summary>
    void IndexWrite(IGpuBuffer output, IGpuBuffer indices, IGpuBuffer source, float fillValue, int mode,
        int outerSize, int idxAxis, int innerSize, int dstAxis);

    /// <summary>
    /// Cross pairwise p-norm distance: x1 is [m, d], x2 is [n, d], output is [m, n] with
    /// output[i,j] = ‖x1[i] − x2[j]‖_p.
    /// </summary>
    void CDist(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int m, int n, int d, float p);

    /// <summary>
    /// Condensed pairwise p-norm distance over the n rows of input [n, d]. Output is 1-D of length
    /// n*(n-1)/2 in row-major upper-triangle order (0,1),(0,2),...,(1,2),...
    /// </summary>
    void PDist(IGpuBuffer input, IGpuBuffer output, int n, int d, float p);

    /// <summary>
    /// Histogram of <paramref name="input"/> into <paramref name="bins"/> equal-width bins over
    /// [mn, mx]; values outside the range are dropped, mx falls in the last bin. <paramref name="hist"/>
    /// must be pre-zeroed (length bins). Counts accumulate via an atomic float add.
    /// </summary>
    void Histc(IGpuBuffer input, IGpuBuffer hist, int n, int bins, float mn, float mx);

    /// <summary>
    /// One bitonic compare-exchange step over numRows rows of length rowLen (a power of two). k is the
    /// current bitonic sequence size, j the compare distance; the host drives the (k, j) schedule.
    /// values and indices are co-permuted; NaN sorts as +inf (torch.sort order).
    /// </summary>
    void BitonicStep(IGpuBuffer values, IGpuBuffer indices, int rowLen, int k, int j, int numRows, int descending);

    /// <summary>Copy the first copyLen elements of each row (src stride srcRowLen → dst stride dstRowLen).</summary>
    void CopyRows(IGpuBuffer src, IGpuBuffer dst, int srcRowLen, int dstRowLen, int numRows, int copyLen);

    /// <summary>Initialize padded index rows: idx[r*P + i] = (i &lt; L) ? i : -1.</summary>
    void IotaPad(IGpuBuffer idx, int l, int p, int numRows);

    /// <summary>
    /// RWKV-7 "Goose" generalized-delta-rule sequence forward (arXiv:2503.14456, Eq. 17), parallel over
    /// (batch, head):
    /// <c>S_t = S_{t-1}(diag(w_t) - kappaHat_t^T(a_t (*) kappaHat_t)) + v_t^T kTilde_t</c>,
    /// <c>o_t = S_t . r_t</c>, with <c>w = exp(-e^(-1/2) sigmoid(decayLogit))</c> and
    /// <c>kappaHat = kappa/||kappa||_2</c> per head, both applied internally. <paramref name="iclRate"/>
    /// is already post-sigmoid.
    /// </summary>
    /// <param name="sbuf">Per-(b,h) scratch of size <c>batch*numHeads*(headDim^2 + 3*headDim)</c>: the
    /// <c>[headDim,headDim]</c> state followed by the kappaHat / w / a gate vectors.</param>
    void Rwkv7Forward(IGpuBuffer r, IGpuBuffer kappa, IGpuBuffer kTilde, IGpuBuffer v,
        IGpuBuffer decayLogit, IGpuBuffer iclRate, IGpuBuffer output,
        IGpuBuffer sbuf, int batch, int seqLen, int modelDim, int numHeads, int headDim);

    /// <summary>
    /// Hierarchical-softmax leaf probabilities from raw per-level node activations `acts` [rows, treeDepth]
    /// (sigmoid applied internally). Output is [rows, numClasses].
    /// </summary>
    void HierarchicalSoftmaxPaths(IGpuBuffer acts, IGpuBuffer output, int rows, int treeDepth, int numClasses);

    /// <summary>isin membership mask: mask[i] = elements[i] ∈ ascending sortedTest ? 1 : 0.</summary>
    void IsIn(IGpuBuffer elements, IGpuBuffer sortedTest, IGpuBuffer mask, int numElements, int testLen);

    /// <summary>Place a [blockRows, blockCols] block at (rowOff, colOff) in a totalCols-wide output matrix.</summary>
    void CopyBlock2D(IGpuBuffer block, IGpuBuffer output, int blockRows, int blockCols, int totalCols, int rowOff, int colOff);

    /// <summary>Elementwise Hurwitz zeta zeta(x[i], q[i]).</summary>
    void Zeta(IGpuBuffer x, IGpuBuffer q, IGpuBuffer output, int size);

    /// <summary>Elementwise polygamma psi^(n)(x[i]) for n>=1.</summary>
    void Polygamma(IGpuBuffer x, IGpuBuffer output, int n, int size);

    /// <summary>mask[i] = (i==0 || x[i] != x[i-1]) ? 1 : 0 (consecutive-unique keep mask).</summary>
    void ShiftedDiff(IGpuBuffer x, IGpuBuffer mask, int n);

    /// <summary>Reflect-pad the last axis by `pad` each side (numpy reflect, edge excluded).</summary>
    void ReflectPad1d(IGpuBuffer input, IGpuBuffer output, int batch, int l, int lp, int pad);

    /// <summary>STFT magnitude+phase: per (b,k,frame) DFT bin of the windowed frame. out [b][k*numFrames+frame].</summary>
    void StftMagPhase(IGpuBuffer padded, IGpuBuffer window, IGpuBuffer mag, IGpuBuffer phase, int batch, int lp, int nFft, int hop, int numFrames, int numFreqs);

    /// <summary>
    /// Phase vocoder over a <c>[leading, numFreqs, numFrames]</c> magnitude/phase pair — the STFT's
    /// layout, with TIME as the contiguous inner axis. Interpolates along time and accumulates phase
    /// per frequency bin, writing <c>[leading, numFreqs, outFrames]</c>.
    /// </summary>
    /// <remarks>
    /// The <c>numFrames</c>/<c>numFreqs</c> parameters were previously named nFramesV/nFreqV and
    /// carried the OPPOSITE meaning: callers passed numFreqs as the "frames" slot to reproduce a CPU
    /// defect that interpolated across frequency bins. Both the kernels and the callers now use the
    /// natural meaning.
    /// </remarks>
    void PhaseVocoder(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer newMag, IGpuBuffer newPhase, int leading, int numFrames, int numFreqs, int outFrames, float rate);

    /// <summary>Build the full conj-symmetric spectrum (two CPU passes in order) from mag/phase.</summary>
    void BuildSpectrum(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer specRe, IGpuBuffer specIm, int batch, int numFreqs, int numFrames, int nFft);

    /// <summary>Inverse STFT from the full spectrum: deterministic frame-ordered overlap-add into result + windowSum.</summary>
    void IstftFromSpectrum(IGpuBuffer specRe, IGpuBuffer specIm, IGpuBuffer window, IGpuBuffer result, IGpuBuffer windowSum, int batch, int numFrames, int nFft, int hop, int outputLength, int center);

    /// <summary>ISTFT normalize: result /= windowSum where windowSum &gt; 1e-8.</summary>
    void IstftNormalize(IGpuBuffer result, IGpuBuffer windowSum, int total);

    /// <summary>
    /// First stage of the STFT analysis adjoint: per <c>(b, frame, i)</c>, the unnormalised one-sided inverse DFT
    /// <c>frameGrad[(b*numFrames + frame)*nFft + i] = Σ_{k&lt;numFreqs} Re(c[k] e^(+2πi k i/nFft))</c> of the per-bin seed,
    /// read from the STFT layout <c>[b][k*numFrames + frame]</c>.
    /// </summary>
    /// <remarks>
    /// The seed is <c>g·e^(i·phase)</c> for the magnitude output (<paramref name="phaseTarget"/> = 0) and
    /// <c>(g/|C|)·i·e^(i·phase)</c> for the phase output (1), zero where <c>|C| ≤ 1e-12</c>, where the phase is not
    /// differentiable. <paramref name="magnitude"/> is read for the phase output only.
    /// </remarks>
    void StftBackwardFrames(IGpuBuffer grad, IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer frameGrad, int batch, int nFft, int numFrames, int numFreqs, int phaseTarget);

    /// <summary>
    /// Second stage of the STFT analysis adjoint: the waveform gradient <c>[batch, length]</c>. Each padded sample
    /// gathers <c>frameGrad·window</c> from the frames that read it (overlap-add), and each waveform sample gathers the
    /// padded samples that were copies of it under reflection padding by <paramref name="pad"/> (0 for
    /// <c>center: false</c>).
    /// </summary>
    void StftBackwardSignal(IGpuBuffer frameGrad, IGpuBuffer window, IGpuBuffer gradSignal, int batch, int length, int pad, int nFft, int hop, int numFrames);

    /// <summary>
    /// Window gradient of the STFT: <c>gradWindow[i] = Σ_b Σ_frame frameGrad[b, frame, i] · xPadded[b, frame*hop + i]</c>,
    /// with <c>xPadded</c> the reflection padding by <paramref name="pad"/> of <paramref name="signal"/> <c>[batch, length]</c>.
    /// </summary>
    void StftBackwardWindow(IGpuBuffer frameGrad, IGpuBuffer signal, IGpuBuffer gradWindow, int batch, int length, int pad, int nFft, int hop, int numFrames);

    /// <summary>D-dim histogram (atomic). bins int[D], mins/maxs float[D]; hist pre-zeroed length prod(bins).</summary>
    void HistogramDD(IGpuBuffer samples, IGpuBuffer hist, IGpuBuffer bins, IGpuBuffer mins, IGpuBuffer maxs, int n, int d);

    /// <summary>Per-mask bounding box (xMin,yMin,xMax,yMax of nonzero pixels) for masks [N,H,W] -> out [N,4].</summary>
    void MasksToBoxes(IGpuBuffer masks, IGpuBuffer output, int n, int h, int w);

    /// <summary>Pairwise IoU matrix iou[i*N+j] for boxes [N,4] (x1,y1,x2,y2).</summary>
    void PairwiseIou(IGpuBuffer boxes, IGpuBuffer iou, int n);

    /// <summary>Boolean op on float-0/1 masks. mode 0=and,1=or,2=xor.</summary>
    void LogicalOp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int mode, int n);

    /// <summary>Logical NOT on a float-0/1 mask.</summary>
    void LogicalNot(IGpuBuffer a, IGpuBuffer output, int n);

    /// <summary>GridSample bilinear backward-to-input, zeros pad. gradOut and gradIn are NCHW despite the historical Nhwc suffix. gradIn pre-zeroed.</summary>
    void GridSampleBackwardInputNhwc(IGpuBuffer gradOut, IGpuBuffer grid, IGpuBuffer gradIn, int batch, int h, int w, int c, int outH, int outW);

    /// <summary>GridSample bilinear backward-to-grid. gradOut and input are NCHW despite the historical Nhwc suffix; gradGrid is [batch,outH,outW,2].</summary>
    void GridSampleBackwardGridNhwc(IGpuBuffer gradOut, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid, int batch, int h, int w, int c, int outH, int outW);

    /// <summary>
    /// scatter_reduce along a dim with atomic reduction (mode 0=sum,1=prod,2=amax,3=amin). output is
    /// pre-seeded with the original tensor (includeSelf); source/index viewed [outerSize, srcDim, innerSize].
    /// </summary>
    void ScatterReduce(IGpuBuffer output, IGpuBuffer source, IGpuBuffer index, int outerSize, int srcDim, int dstDim, int innerSize, int mode);

    /// <summary>
    /// Sliding-window unfold along a dim. src viewed [outerSize, dimSize, innerSize]; output
    /// [outerSize, nWindows, innerSize, size] with out[o,w,i,s] = src[o, w*step+s, i].
    /// </summary>
    void Unfold(IGpuBuffer src, IGpuBuffer dst, int outerSize, int dimSize, int innerSize, int nWindows, int size, int step);

    #region Comparison Operations

    // The comparisons, Where, Min/Max, Clamp, Sign, Abs, Negate and the arg / max reductions must give the CPU engine's
    // answer for EVERY float (subnormals, signed zeros, infinities, NaN) whatever fast-math flags a backend compiles
    // with: implementations decide and select on the IEEE-754 bit patterns (see ExactFloatKernels).

    /// <summary>C[i] = A[i] &gt; B[i] ? 1 : 0, IEEE-ordered (false when either is NaN; -0 and +0 are equal).</summary>
    void GreaterThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);
    /// <summary>C[i] = A[i] &lt; B[i] ? 1 : 0, IEEE-ordered.</summary>
    void LessThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);
    void Equal(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);
    /// <summary>
    /// C[i] = condition[i] != 0 ? A[i] : B[i], as the CPU engine: a negative or NaN condition selects A, either zero
    /// selects B, and the selected value is copied bit for bit.
    /// </summary>
    void Where(IGpuBuffer condition, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>
    /// IEEE-754 classification predicate: C[i] = predicate(A[i]) ? 1.0 : 0.0. The predicate is selected
    /// by <paramref name="mode"/>: 0 = isnan, 1 = isinf, 2 = isfinite. Implementations MUST use the
    /// float's bit pattern (exponent == 0xFF; mantissa != 0 for NaN, == 0 for Inf), NOT the language
    /// <c>!=</c>/<c>isnan</c> built-ins, because GPU compilers under fast/finite-math fold those away.
    /// </summary>
    void ClassifyFloat(IGpuBuffer A, IGpuBuffer C, int mode, int size);

    /// <summary>
    /// Element-wise not-equal comparison against a scalar: C[i] = (A[i] != scalar) ? 1.0f : 0.0f
    /// </summary>
    /// <param name="A">Input buffer.</param>
    /// <param name="C">Output buffer with 1.0f where not equal, 0.0f where equal.</param>
    /// <param name="scalar">Scalar value to compare against.</param>
    /// <param name="size">Number of elements.</param>
    void NotEqualScalar(IGpuBuffer A, IGpuBuffer C, float scalar, int size);

    #endregion

    #region Statistics

    void MeanAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize);
    void VarAxis(IGpuBuffer A, IGpuBuffer mean, IGpuBuffer variance, int outerSize, int reduceSize);
    void ArgMax(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize);
    void ArgMin(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize);

    /// <summary>
    /// Selects the top K largest values and their indices along the last axis.
    /// </summary>
    /// <param name="A">Input buffer with shape [outerSize, reduceSize] in row-major order.</param>
    /// <param name="values">Output buffer for top K values [outerSize, K].</param>
    /// <param name="indices">Output buffer for top K indices [outerSize, K], written as raw int32 bits (not one float
    /// value per index).</param>
    /// <param name="outerSize">Number of rows (batch dimension).</param>
    /// <param name="reduceSize">Size of the axis to select from (columns).</param>
    /// <param name="k">Number of top elements to select.</param>
    /// <param name="sorted">If true, output is sorted in descending order.</param>
    void TopK(IGpuBuffer A, IGpuBuffer values, IGpuBuffer indices, int outerSize, int reduceSize, int k, bool sorted = true);

    /// <summary>
    /// Maximum reduction along axis: B[i] = max(A[i, :]).
    /// </summary>
    /// <param name="A">Input buffer with shape [outerSize, reduceSize] in row-major order.</param>
    /// <param name="B">Output buffer with shape [outerSize].</param>
    /// <param name="outerSize">Number of output elements (rows).</param>
    /// <param name="reduceSize">Size of the axis to reduce (columns).</param>
    void MaxAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize);

    /// <summary>
    /// ArgMax reduction along axis: B[i] = argmax(A[i, :]).
    /// Returns indices as floats.
    /// </summary>
    /// <param name="A">Input buffer with shape [outerSize, reduceSize].</param>
    /// <param name="indices">Output buffer with shape [outerSize].</param>
    /// <param name="outerSize">Number of rows.</param>
    /// <param name="reduceSize">Number of columns.</param>
    void ArgMaxAxis(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize);

    /// <summary>
    /// True iff <see cref="ArgMaxAxis"/> writes indices into the float
    /// output buffer as raw int32 bit patterns (e.g. WebGPU's
    /// <c>bitcast&lt;f32&gt;(i32(idx))</c>, Vulkan's
    /// <c>Int32BitsToSingleCompat</c>). False when indices are written
    /// with a value cast (<c>(float)idx</c>) — the case for CUDA, HIP,
    /// OpenCL, and Metal kernels. The host-side reader must use the
    /// matching deserialization or every index above ~16M is corrupted.
    /// </summary>
    bool ArgMaxIndicesAreBitReinterpreted { get; }

    #endregion

    #region Optimizer Operations

    void SgdMomentumUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, int size);

    void AdamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size);

    void AdamWUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size);

    /// <summary>
    /// RMSprop optimizer update: maintains moving average of squared gradients.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="squaredAvg">Moving average of squared gradients (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="rho">Decay rate for moving average (typically 0.9).</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="size">Number of parameters.</param>
    void RmspropUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer squaredAvg,
        float learningRate, float rho, float epsilon, float weightDecay, int size);

    /// <summary>
    /// Adagrad optimizer update: accumulates squared gradients over time.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="accumulatedGrad">Accumulated squared gradients (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="size">Number of parameters.</param>
    void AdagradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumulatedGrad,
        float learningRate, float epsilon, float weightDecay, int size);

    /// <summary>
    /// Nesterov Accelerated Gradient (NAG) optimizer update with lookahead.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="velocity">Momentum velocity (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="momentum">Momentum coefficient.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="size">Number of parameters.</param>
    void NagUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, int size);

    /// <summary>
    /// LARS (Layer-wise Adaptive Rate Scaling) optimizer update.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="velocity">Momentum velocity (state).</param>
    /// <param name="learningRate">Global learning rate.</param>
    /// <param name="momentum">Momentum coefficient.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="trustCoeff">Trust coefficient (eta): the local rate is
    /// <c>learningRate * eta * ||w|| / (||g|| + weightDecay * ||w|| + epsilon)</c>.</param>
    /// <param name="epsilon">Added to the local rate's denominator; below it either norm counts as zero and the
    /// learning rate is used unscaled.</param>
    /// <param name="size">Number of parameters.</param>
    /// <remarks>The velocity holds the rate-scaled step: <c>v = momentum v + localRate (g + weightDecay w)</c>,
    /// <c>w = w - v</c>.</remarks>
    void LarsUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, float trustCoeff, float epsilon, int size);

    /// <summary>
    /// LAMB (Layer-wise Adaptive Moments) optimizer update.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="m">First moment estimate (state).</param>
    /// <param name="v">Second moment estimate (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="beta1">Exponential decay rate for first moment.</param>
    /// <param name="beta2">Exponential decay rate for second moment.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">Weight decay coefficient.</param>
    /// <param name="step">Current optimization step (for bias correction).</param>
    /// <param name="size">Number of parameters.</param>
    /// <param name="maxTrustRatio">Upper clip of the layer-wise trust ratio; 0 (default) disables it.</param>
    /// <param name="biasCorrection">Divide the moments by <c>1 - beta^t</c> (default <c>true</c>, as in the paper).</param>
    void LambUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size,
        float maxTrustRatio = 0f, bool biasCorrection = true);

    /// <summary>
    /// Vanilla SGD optimizer update (no momentum).
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="size">Number of parameters.</param>
    void SgdUpdate(IGpuBuffer param, IGpuBuffer gradient,
        float learningRate, float weightDecay, int size);

    /// <summary>
    /// AdaDelta optimizer update: uses adaptive learning rate based on accumulated gradients and updates.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="accumGrad">Accumulated squared gradients (state).</param>
    /// <param name="accumUpdate">Accumulated squared updates (state).</param>
    /// <param name="rho">Decay rate for exponential averages (typically 0.95).</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="size">Number of parameters.</param>
    void AdadeltaUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumGrad, IGpuBuffer accumUpdate,
        float rho, float epsilon, float weightDecay, int size);

    /// <summary>
    /// AMSGrad optimizer update: Adam variant with max of second moment for stability.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="m">First moment estimate (state).</param>
    /// <param name="v">Second moment estimate (state).</param>
    /// <param name="vMax">Max of second moment estimate (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="beta1">Exponential decay rate for first moment.</param>
    /// <param name="beta2">Exponential decay rate for second moment.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="step">Current optimization step (for bias correction).</param>
    /// <param name="size">Number of parameters.</param>
    void AmsgradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v, IGpuBuffer vMax,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size);

    /// <summary>
    /// AdaMax optimizer update: Adam variant using infinity norm instead of L2 norm.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="m">First moment estimate (state).</param>
    /// <param name="u">Infinity norm of gradients (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="beta1">Exponential decay rate for first moment.</param>
    /// <param name="beta2">Exponential decay rate for infinity norm.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="step">Current optimization step (for bias correction).</param>
    /// <param name="size">Number of parameters.</param>
    void AdamaxUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer u,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size);

    /// <summary>
    /// Lion optimizer update: uses sign of interpolated momentum for efficient updates.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="m">Momentum state.</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="beta1">Interpolation weight for update computation.</param>
    /// <param name="beta2">Exponential decay rate for momentum.</param>
    /// <param name="weightDecay">Decoupled weight decay coefficient.</param>
    /// <param name="size">Number of parameters.</param>
    void LionUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m,
        float learningRate, float beta1, float beta2, float weightDecay, int size);

    /// <summary>
    /// Nadam optimizer update: Nesterov-accelerated Adam optimizer.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="m">First moment estimate (state).</param>
    /// <param name="v">Second moment estimate (state).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="beta1">Exponential decay rate for first moment.</param>
    /// <param name="beta2">Exponential decay rate for second moment.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="weightDecay">L2 regularization coefficient.</param>
    /// <param name="step">Current optimization step (for bias correction).</param>
    /// <param name="size">Number of parameters.</param>
    void NadamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size);

    /// <summary>
    /// FTRL (Follow The Regularized Leader) optimizer update: efficient for sparse data.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="z">Accumulated sum state.</param>
    /// <param name="n">Accumulated squared gradient state.</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="l1Reg">L1 regularization coefficient.</param>
    /// <param name="l2Reg">L2 regularization coefficient.</param>
    /// <param name="beta">Learning rate power parameter.</param>
    /// <param name="size">Number of parameters.</param>
    void FtrlUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer z, IGpuBuffer n,
        float learningRate, float l1Reg, float l2Reg, float beta, int size);

    /// <summary>
    /// Proximal gradient (ISTA) step with L1 soft-thresholding.
    /// </summary>
    /// <param name="param">Parameters to update (in-place).</param>
    /// <param name="gradient">Gradient values.</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="l1Strength">L1 regularization strength; shrinkage threshold is learningRate * l1Strength.</param>
    /// <param name="size">Number of parameters.</param>
    void ProximalL1Update(IGpuBuffer param, IGpuBuffer gradient,
        float learningRate, float l1Strength, int size);

    // --------------------------------------------------------------
    // PR #567 — Sparse counterparts of the dense optimizer steps above.
    // Each method performs a GPU sparse scatter update with one thread or
    // staged update per non-zero gradient (nnz). Only (param[idx], state[idx])
    // entries are read/written; the other (N − nnz) entries are never touched.
    // Native scatter backends provide O(nnz) device work and memory traffic
    // vs. the dense path's O(N). Staged correctness fallback backends may
    // transfer full param/state buffers and must document that behavior.
    //
    // sparseIndices and sparseValues are GPU-resident buffers of length
    // >= nnz. sparseIndices[0..nnz) must be in range, unique, and
    // pre-aggregated before dispatch; native kernels use non-atomic scatter
    // writes and duplicate-index order is intentionally undefined. The dense
    // state buffers (m, v, accum, ...) keep their full shape and are mutated
    // in place at the touched indices only.
    // --------------------------------------------------------------

    /// <summary>Sparse SGD scatter-update on GPU. See SgdUpdate for the dense counterpart.</summary>
    void SparseSgdUpdate(IGpuBuffer param,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float weightDecay);

    /// <summary>Sparse SGD-with-momentum scatter-update on GPU.</summary>
    void SparseSgdMomentumUpdate(IGpuBuffer param, IGpuBuffer velocity,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float momentum, float weightDecay);

    /// <summary>Sparse Adam scatter-update on GPU.</summary>
    void SparseAdamUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float beta1, float beta2, float epsilon,
        float weightDecay, int step);

    /// <summary>Sparse AdamW scatter-update on GPU (decoupled weight decay).</summary>
    void SparseAdamWUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float beta1, float beta2, float epsilon,
        float weightDecay, int step);

    /// <summary>Sparse RMSProp scatter-update on GPU.</summary>
    void SparseRmspropUpdate(IGpuBuffer param, IGpuBuffer squaredAvg,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float rho, float epsilon, float weightDecay);

    /// <summary>Sparse Adagrad scatter-update on GPU.</summary>
    void SparseAdagradUpdate(IGpuBuffer param, IGpuBuffer accumulatedGrad,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float epsilon, float weightDecay);

    /// <summary>Sparse NAG (Nesterov-accelerated SGD with momentum) scatter-update on GPU.</summary>
    void SparseNagUpdate(IGpuBuffer param, IGpuBuffer velocity,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float momentum, float weightDecay);

    /// <summary>Sparse AdaDelta scatter-update on GPU.</summary>
    void SparseAdadeltaUpdate(IGpuBuffer param, IGpuBuffer accumGrad, IGpuBuffer accumUpdate,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float rho, float epsilon, float weightDecay);

    /// <summary>Sparse AMSGrad scatter-update on GPU.</summary>
    void SparseAmsgradUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v, IGpuBuffer vMax,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float beta1, float beta2, float epsilon,
        float weightDecay, int step);

    /// <summary>Sparse Adamax scatter-update on GPU.</summary>
    void SparseAdamaxUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer u,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float beta1, float beta2, float epsilon,
        float weightDecay, int step);

    /// <summary>Sparse Lion scatter-update on GPU.</summary>
    void SparseLionUpdate(IGpuBuffer param, IGpuBuffer m,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float beta1, float beta2, float weightDecay);

    /// <summary>Sparse Nadam scatter-update on GPU.</summary>
    void SparseNadamUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float beta1, float beta2, float epsilon,
        float weightDecay, int step);

    /// <summary>Sparse FTRL scatter-update on GPU.</summary>
    void SparseFtrlUpdate(IGpuBuffer param, IGpuBuffer z, IGpuBuffer n,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float l1Reg, float l2Reg, float beta);

    /// <summary>Sparse proximal-L1 scatter-update on GPU.</summary>
    void SparseProximalL1Update(IGpuBuffer param,
        IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz,
        float learningRate, float l1Strength);

    #endregion

    #region FFT and Signal Processing

    /// <summary>
    /// Computes 1D complex-to-complex FFT on GPU.
    /// </summary>
    /// <param name="inputReal">Real part of input [n elements].</param>
    /// <param name="inputImag">Imaginary part of input [n elements].</param>
    /// <param name="outputReal">Real part of output [n elements].</param>
    /// <param name="outputImag">Imaginary part of output [n elements].</param>
    /// <param name="n">FFT size (must be power of 2).</param>
    /// <param name="inverse">If true, compute inverse FFT.</param>
    void FFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int n, bool inverse);

    /// <summary>
    /// Computes 1D real-to-complex FFT (RFFT) on GPU.
    /// </summary>
    /// <param name="input">Real input [n elements].</param>
    /// <param name="outputReal">Real part of output [n/2+1 elements].</param>
    /// <param name="outputImag">Imaginary part of output [n/2+1 elements].</param>
    /// <param name="n">Input size (must be power of 2).</param>
    void RFFT(IGpuBuffer input, IGpuBuffer outputReal, IGpuBuffer outputImag, int n);

    /// <summary>
    /// Computes 1D complex-to-real inverse FFT (IRFFT) on GPU.
    /// </summary>
    /// <param name="inputReal">Real part of input [n/2+1 elements].</param>
    /// <param name="inputImag">Imaginary part of input [n/2+1 elements].</param>
    /// <param name="output">Real output [n elements].</param>
    /// <param name="n">Output size (must be power of 2).</param>
    void IRFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer output, int n);

    /// <summary>
    /// Computes batched 1D FFT for multiple signals.
    /// </summary>
    /// <param name="inputReal">Real parts [batch * n elements].</param>
    /// <param name="inputImag">Imaginary parts [batch * n elements].</param>
    /// <param name="outputReal">Real parts of output [batch * n elements].</param>
    /// <param name="outputImag">Imaginary parts of output [batch * n elements].</param>
    /// <param name="batch">Number of signals.</param>
    /// <param name="n">FFT size per signal.</param>
    /// <param name="inverse">If true, compute inverse FFT.</param>
    void BatchedFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag,
        int batch, int n, bool inverse);

    /// <summary>
    /// Computes 2D FFT on GPU.
    /// </summary>
    /// <param name="inputReal">Real part of input [height * width elements].</param>
    /// <param name="inputImag">Imaginary part of input [height * width elements].</param>
    /// <param name="outputReal">Real part of output [height * width elements].</param>
    /// <param name="outputImag">Imaginary part of output [height * width elements].</param>
    /// <param name="height">Height dimension.</param>
    /// <param name="width">Width dimension.</param>
    /// <param name="inverse">If true, compute inverse 2D FFT.</param>
    void FFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag,
        int height, int width, bool inverse);

    /// <summary>
    /// Batched 2D FFT using split real/imag buffers. Processes all batch slices
    /// GPU-resident — no CPU round-trips between slices. Each buffer contains
    /// batch * height * width floats laid out as batch contiguous [H, W] images.
    /// Implementation: allocates reusable temp slice buffers, extracts each slice
    /// via GPU-to-GPU Copy with offset, runs FFT2D per slice, copies result back.
    /// All operations stay on GPU.
    /// </summary>
    /// <param name="inputReal">Real part [batch * height * width].</param>
    /// <param name="inputImag">Imaginary part [batch * height * width].</param>
    /// <param name="outputReal">Real part output [batch * height * width].</param>
    /// <param name="outputImag">Imaginary part output [batch * height * width].</param>
    /// <param name="batch">Number of 2D images to transform.</param>
    /// <param name="height">Height of each image (must be power of 2).</param>
    /// <param name="width">Width of each image (must be power of 2).</param>
    /// <param name="inverse">If true, compute inverse 2D FFT.</param>
    void BatchedFFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag,
        IGpuBuffer outputReal, IGpuBuffer outputImag,
        int batch, int height, int width, bool inverse);

    /// <summary>
    /// Applies a window function element-wise.
    /// </summary>
    /// <param name="input">Input signal.</param>
    /// <param name="window">Window function coefficients.</param>
    /// <param name="output">Windowed output.</param>
    /// <param name="n">Signal length.</param>
    void ApplyWindow(IGpuBuffer input, IGpuBuffer window, IGpuBuffer output, int n);

    /// <summary>
    /// Computes magnitude from complex values: sqrt(real² + imag²).
    /// </summary>
    /// <param name="real">Real part.</param>
    /// <param name="imag">Imaginary part.</param>
    /// <param name="magnitude">Output magnitude.</param>
    /// <param name="n">Number of elements.</param>
    void ComplexMagnitude(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer magnitude, int n);

    /// <summary>
    /// Computes phase from complex values: atan2(imag, real).
    /// </summary>
    /// <param name="real">Real part.</param>
    /// <param name="imag">Imaginary part.</param>
    /// <param name="phase">Output phase in radians.</param>
    /// <param name="n">Number of elements.</param>
    void ComplexPhase(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer phase, int n);

    /// <summary>
    /// Converts polar coordinates (magnitude, phase) to complex (real, imag).
    /// </summary>
    /// <param name="magnitude">Magnitude values.</param>
    /// <param name="phase">Phase values in radians.</param>
    /// <param name="real">Output real part.</param>
    /// <param name="imag">Output imaginary part.</param>
    /// <param name="n">Number of elements.</param>
    void PolarToComplex(IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer real, IGpuBuffer imag, int n);

    /// <summary>
    /// Applies Mel filterbank to power spectrogram.
    /// </summary>
    /// <param name="powerSpec">Power spectrogram [numFrames * numFreqs].</param>
    /// <param name="filterbank">Mel filterbank matrix [nMels * numFreqs].</param>
    /// <param name="melSpec">Output Mel spectrogram [numFrames * nMels].</param>
    /// <param name="numFrames">Number of time frames.</param>
    /// <param name="numFreqs">Number of frequency bins (nFft/2+1).</param>
    /// <param name="nMels">Number of Mel bands.</param>
    void ApplyMelFilterbank(IGpuBuffer powerSpec, IGpuBuffer filterbank, IGpuBuffer melSpec,
        int numFrames, int numFreqs, int nMels);

    /// <summary>
    /// Converts power spectrogram to decibel scale: <c>db = max(10 log10(max(power, 1e-10) / refValue), minDb)</c>.
    /// </summary>
    /// <param name="power">Power spectrogram.</param>
    /// <param name="db">Output in decibels.</param>
    /// <param name="n">Number of elements.</param>
    /// <param name="refValue">The power that maps to 0 dB. It is on the power scale, like the input (the
    /// convention of librosa <c>power_to_db</c> and torchaudio), so it is not squared.</param>
    /// <param name="minDb">Minimum dB value (floor).</param>
    void PowerToDb(IGpuBuffer power, IGpuBuffer db, int n, float refValue, float minDb);

    /// <summary>
    /// Converts decibel values back to power: <c>power = refValue * 10^(db / 10)</c>, the inverse of
    /// <see cref="PowerToDb"/> above its floors.
    /// </summary>
    /// <param name="db">Input in decibels.</param>
    /// <param name="power">Output power spectrogram.</param>
    /// <param name="n">Number of elements.</param>
    /// <param name="refValue">The power reference that was used for 0 dB.</param>
    void DbToPower(IGpuBuffer db, IGpuBuffer power, int n, float refValue);

    #endregion

    #region Random Number Generation

    /// <summary>
    /// Generates uniformly distributed random numbers on GPU.
    /// </summary>
    /// <param name="output">Output buffer [size].</param>
    /// <param name="size">Number of elements.</param>
    /// <param name="min">Minimum value (inclusive).</param>
    /// <param name="max">Maximum value (exclusive).</param>
    /// <param name="seed">Random seed.</param>
    void GenerateRandomUniform(IGpuBuffer output, int size, float min, float max, ulong seed);

    /// <summary>
    /// Generates a seeded dropout mask with the shared integer-only CPU/GPU random contract.
    /// Each output is exactly zero when the unsigned sample is below <paramref name="threshold"/>,
    /// otherwise exactly <paramref name="scale"/>.
    /// </summary>
    void GenerateStatelessDropoutMask(IGpuBuffer output, int size, uint threshold, float scale, uint seed);

    /// <summary>
    /// Generates normally distributed (Gaussian) random numbers on GPU using Box-Muller transform.
    /// </summary>
    /// <param name="output">Output buffer [size].</param>
    /// <param name="size">Number of elements.</param>
    /// <param name="mean">Mean of the distribution.</param>
    /// <param name="stdDev">Standard deviation of the distribution.</param>
    /// <param name="seed">Random seed.</param>
    void GenerateRandomNormal(IGpuBuffer output, int size, float mean, float stdDev, ulong seed);

    /// <summary>
    /// Generates cryptographically secure uniform random floats in [min, max).
    /// Entropy is generated on the host via RandomNumberGenerator + SIMD conversion,
    /// scaled to [min, max) on the host, then uploaded to the GPU output buffer.
    /// Output is GPU-resident after the call (no download needed).
    /// </summary>
    /// <param name="output">Output buffer [size].</param>
    /// <param name="size">Number of elements.</param>
    /// <param name="min">Minimum value (inclusive).</param>
    /// <param name="max">Maximum value (exclusive).</param>
    void GenerateSecureRandomUniform(IGpuBuffer output, int size, float min, float max);

    #endregion

    #region Specialized Layer Operations

    /// <summary>
    /// Computes RBF kernel: exp(-epsilon * ||x - c||^2)
    /// </summary>
    /// <param name="input">Input buffer [batch * inputDim].</param>
    /// <param name="centers">Centers buffer [numCenters * inputDim].</param>
    /// <param name="epsilons">Epsilons buffer [numCenters].</param>
    /// <param name="output">Output buffer [batch * numCenters].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="numCenters">Number of centers.</param>
    /// <param name="inputDim">Input dimension.</param>
    void RbfForward(IGpuBuffer input, IGpuBuffer centers, IGpuBuffer epsilons, IGpuBuffer output,
        int batchSize, int numCenters, int inputDim);

    /// <summary>
    /// Updates weights using STDP learning rule.
    /// </summary>
    /// <param name="weights">Weights buffer [numPre * numPost].</param>
    /// <param name="preTrace">Presynaptic trace buffer [numPre].</param>
    /// <param name="postTrace">Postsynaptic trace buffer [numPost].</param>
    /// <param name="preSpike">Presynaptic spike buffer [numPre].</param>
    /// <param name="postSpike">Postsynaptic spike buffer [numPost].</param>
    /// <param name="ltpRate">LTP learning rate.</param>
    /// <param name="ltdRate">LTD learning rate.</param>
    /// <param name="homeostasisRate">Homeostasis rate.</param>
    /// <param name="minWeight">Minimum weight.</param>
    /// <param name="maxWeight">Maximum weight.</param>
    /// <param name="numPre">Number of presynaptic neurons.</param>
    /// <param name="numPost">Number of postsynaptic neurons.</param>
    void StdpUpdate(IGpuBuffer weights, IGpuBuffer preTrace, IGpuBuffer postTrace,
        IGpuBuffer preSpike, IGpuBuffer postSpike,
        float ltpRate, float ltdRate, float homeostasisRate,
        float minWeight, float maxWeight,
        int numPre, int numPost);

    /// <summary>
    /// Updates traces and detects spikes on GPU.
    /// </summary>
    /// <param name="traces">Traces buffer (in/out) [size].</param>
    /// <param name="spikes">Spikes buffer (out) [size].</param>
    /// <param name="input">Input buffer [size].</param>
    /// <param name="decay">Trace decay factor.</param>
    /// <param name="threshold">Spike threshold.</param>
    /// <param name="size">Number of neurons.</param>
    void UpdateTraces(IGpuBuffer traces, IGpuBuffer spikes, IGpuBuffer input,
        float decay, float threshold, int size);

    #endregion

    #region Hyperbolic Geometry Operations (Poincare Ball Model)

    /// <summary>
    /// Projects points to be inside the Poincare ball (ensures ||x|| &lt; 1/sqrt(c)).
    /// </summary>
    /// <param name="input">Input buffer [batchSize * dim].</param>
    /// <param name="output">Output buffer [batchSize * dim].</param>
    /// <param name="batchSize">Number of points.</param>
    /// <param name="dim">Dimension of each point.</param>
    /// <param name="curvature">Curvature parameter c (typically 1.0).</param>
    /// <param name="epsilon">Small epsilon for boundary (default 1e-5).</param>
    void PoincareProject(IGpuBuffer input, IGpuBuffer output, int batchSize, int dim, float curvature, float epsilon = 1e-5f);

    /// <summary>
    /// Mobius addition in Poincare ball: x (+) y.
    /// </summary>
    /// <param name="x">First operand [batchSize * dim].</param>
    /// <param name="y">Second operand [batchSize * dim].</param>
    /// <param name="output">Output buffer [batchSize * dim].</param>
    /// <param name="batchSize">Number of operations.</param>
    /// <param name="dim">Dimension of each point.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    void MobiusAdd(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature);

    /// <summary>
    /// Poincare exponential map: exp_x(v) maps tangent vector v at point x to manifold.
    /// </summary>
    /// <param name="basePoint">Base point on manifold [batchSize * dim].</param>
    /// <param name="tangentVec">Tangent vector [batchSize * dim].</param>
    /// <param name="output">Output point on manifold [batchSize * dim].</param>
    /// <param name="batchSize">Number of operations.</param>
    /// <param name="dim">Dimension of each point.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    void PoincareExpMap(IGpuBuffer basePoint, IGpuBuffer tangentVec, IGpuBuffer output, int batchSize, int dim, float curvature);

    /// <summary>
    /// Computes Poincare distance between points.
    /// </summary>
    /// <param name="x">First points [batchSize * dim].</param>
    /// <param name="y">Second points [batchSize * dim].</param>
    /// <param name="output">Output distances [batchSize].</param>
    /// <param name="batchSize">Number of distance computations.</param>
    /// <param name="dim">Dimension of each point.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    void PoincareDistance(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature);

    /// <summary>
    /// Hyperbolic linear layer forward pass on GPU.
    /// </summary>
    /// <param name="input">Input [batchSize * inputFeatures].</param>
    /// <param name="weights">Weights [outputFeatures * inputFeatures].</param>
    /// <param name="biases">Biases [outputFeatures].</param>
    /// <param name="output">Output [batchSize * outputFeatures].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    /// <param name="epsilon">Epsilon for projection.</param>
    void HyperbolicLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon);

    /// <summary>
    /// Backward pass for hyperbolic linear layer - computes input gradients.
    /// </summary>
    /// <param name="gradOutput">Output gradient [batchSize, outputFeatures].</param>
    /// <param name="input">Input from forward pass [batchSize, inputFeatures].</param>
    /// <param name="weights">Weights [outputFeatures, inputFeatures].</param>
    /// <param name="gradInput">Output: input gradient [batchSize, inputFeatures].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    void HyperbolicLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
        int batchSize, int inputFeatures, int outputFeatures, float curvature);

    /// <summary>
    /// Backward pass for hyperbolic linear layer - computes weight gradients.
    /// </summary>
    /// <param name="gradOutput">Output gradient [batchSize, outputFeatures].</param>
    /// <param name="input">Input from forward pass [batchSize, inputFeatures].</param>
    /// <param name="gradWeights">Output: weight gradient [outputFeatures, inputFeatures].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    void HyperbolicLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batchSize, int inputFeatures, int outputFeatures, float curvature);

    /// <summary>
    /// Backward pass for hyperbolic linear layer - computes bias gradients.
    /// </summary>
    /// <param name="gradOutput">Output gradient [batchSize, outputFeatures].</param>
    /// <param name="input">Input from forward pass [batchSize, inputFeatures].</param>
    /// <param name="gradBiases">Output: bias gradient [outputFeatures].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    /// <param name="curvature">Curvature parameter c.</param>
    void HyperbolicLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradBiases,
        int batchSize, int inputFeatures, int outputFeatures, float curvature);

    #endregion

    #region Octonion Algebra Operations

    /// <summary>
    /// Octonion multiplication: a * b where a, b are 8-component octonions.
    /// Uses Cayley-Dickson construction multiplication rules.
    /// </summary>
    /// <param name="a">First operand [count * 8].</param>
    /// <param name="b">Second operand [count * 8].</param>
    /// <param name="output">Output [count * 8].</param>
    /// <param name="count">Number of octonion multiplications.</param>
    void OctonionMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count);

    /// <summary>
    /// Octonion addition: a + b.
    /// </summary>
    /// <param name="a">First operand [count * 8].</param>
    /// <param name="b">Second operand [count * 8].</param>
    /// <param name="output">Output [count * 8].</param>
    /// <param name="count">Number of octonion additions.</param>
    void OctonionAdd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count);

    /// <summary>
    /// Octonion linear layer forward pass on GPU.
    /// output[o] = sum_i(weights[o,i] * input[i]) + biases[o] where * is octonion multiplication.
    /// </summary>
    /// <param name="input">Input [batchSize * inputFeatures * 8].</param>
    /// <param name="weights">Weights [outputFeatures * inputFeatures * 8].</param>
    /// <param name="biases">Biases [outputFeatures * 8].</param>
    /// <param name="output">Output [batchSize * outputFeatures * 8].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    void OctonionLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures);

    /// <summary>
    /// Backward pass for octonion linear layer - compute input gradient.
    /// Uses Jacobian of octonion multiplication for proper gradient flow.
    /// </summary>
    /// <param name="gradOutput">Gradient from next layer [batchSize * outputFeatures * 8].</param>
    /// <param name="input">Cached input from forward pass [batchSize * inputFeatures * 8].</param>
    /// <param name="weights">Weight octonions [outputFeatures * inputFeatures * 8].</param>
    /// <param name="gradInput">Output gradient for previous layer [batchSize * inputFeatures * 8].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    void OctonionLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
        int batchSize, int inputFeatures, int outputFeatures);

    /// <summary>
    /// Backward pass for octonion linear layer - compute weight gradient.
    /// Accumulates gradients over the batch dimension.
    /// </summary>
    /// <param name="gradOutput">Gradient from next layer [batchSize * outputFeatures * 8].</param>
    /// <param name="input">Cached input from forward pass [batchSize * inputFeatures * 8].</param>
    /// <param name="gradWeights">Output weight gradient [outputFeatures * inputFeatures * 8].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="inputFeatures">Input features.</param>
    /// <param name="outputFeatures">Output features.</param>
    void OctonionLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batchSize, int inputFeatures, int outputFeatures);

    /// <summary>
    /// Backward pass for octonion linear layer - compute bias gradient.
    /// Sums output gradients over the batch dimension.
    /// </summary>
    /// <param name="gradOutput">Gradient from next layer [batchSize * outputFeatures * 8].</param>
    /// <param name="gradBiases">Output bias gradient [outputFeatures * 8].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="outputFeatures">Output features.</param>
    void OctonionLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer gradBiases, int batchSize, int outputFeatures);

    #endregion

    #region Fused Kernel Operations

    /// <summary>
    /// Fused hyperbolic linear: matmul + bias + Poincaré projection with no intermediate buffer allocation.
    /// Uses 2 kernel passes (matmul+bias, then projection) but eliminates the temp buffer of the non-fused version.
    /// </summary>
    void HyperbolicLinearForwardFused(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon);

    /// <summary>
    /// Fused octonion linear forward + ReLU: matmul + bias + ReLU activation in a single kernel.
    /// ReLU is applied component-wise to each of the 8 octonion components.
    /// </summary>
    void OctonionLinearForwardFusedReLU(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures);

    #endregion

    #region Quantum Computing Operations

    /// <summary>
    /// Compute probabilities from complex amplitudes: |amplitude|^2.
    /// </summary>
    /// <param name="realPart">Real part of amplitudes [batchSize * stateSize].</param>
    /// <param name="imagPart">Imaginary part of amplitudes [batchSize * stateSize].</param>
    /// <param name="probabilities">Output probabilities [batchSize * stateSize].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="stateSize">Number of quantum states.</param>
    void QuantumMeasurement(IGpuBuffer realPart, IGpuBuffer imagPart, IGpuBuffer probabilities, int batchSize, int stateSize);

    /// <summary>
    /// Normalize probabilities to sum to 1 per batch.
    /// </summary>
    /// <param name="probabilities">Probabilities [batchSize * stateSize] (in/out).</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="stateSize">Number of states per batch.</param>
    void NormalizeProbabilities(IGpuBuffer probabilities, int batchSize, int stateSize);

    /// <summary>
    /// Complex matrix-vector multiply for quantum circuit: y = A * x.
    /// </summary>
    /// <param name="matReal">Real part of matrix [dim * dim].</param>
    /// <param name="matImag">Imaginary part of matrix [dim * dim].</param>
    /// <param name="vecReal">Real part of vector [batchSize * dim].</param>
    /// <param name="vecImag">Imaginary part of vector [batchSize * dim].</param>
    /// <param name="outReal">Real part of output [batchSize * dim].</param>
    /// <param name="outImag">Imaginary part of output [batchSize * dim].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="dim">Dimension of matrix and vectors.</param>
    void ComplexMatVec(IGpuBuffer matReal, IGpuBuffer matImag, IGpuBuffer vecReal, IGpuBuffer vecImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int batchSize, int dim);

    /// <summary>
    /// Applies quantum rotation gates (Ry rotation) to quantum state.
    /// </summary>
    /// <param name="stateReal">Real part of state [batchSize * dim].</param>
    /// <param name="stateImag">Imaginary part of state [batchSize * dim].</param>
    /// <param name="outReal">Real part of output [batchSize * dim].</param>
    /// <param name="outImag">Imaginary part of output [batchSize * dim].</param>
    /// <param name="angles">Rotation angles [numQubits].</param>
    /// <param name="numQubits">Number of qubits (dim = 2^numQubits).</param>
    /// <param name="batchSize">Batch size.</param>
    void QuantumRotation(IGpuBuffer stateReal, IGpuBuffer stateImag, IGpuBuffer outReal, IGpuBuffer outImag,
        IGpuBuffer angles, int numQubits, int batchSize);

    /// <summary>
    /// Combined measurement layer forward: |z|^2 and normalize.
    /// Input is interleaved real/imag format.
    /// </summary>
    /// <param name="input">Input [batchSize * stateSize * 2] interleaved real/imag.</param>
    /// <param name="output">Output probabilities [batchSize * stateSize].</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="stateSize">Number of quantum states.</param>
    void MeasurementForward(IGpuBuffer input, IGpuBuffer output, int batchSize, int stateSize);

    #endregion

    #region RNN (LSTM/GRU) Sequence Operations

    /// <summary>
    /// Forward pass for LSTM sequence - processes all timesteps in a single kernel launch.
    /// Efficient for BPTT training with minimal kernel launch overhead.
    /// </summary>
    /// <param name="input">Input sequence [seqLen * batch * inputSize].</param>
    /// <param name="hInit">Initial hidden state [batch * hiddenSize].</param>
    /// <param name="cInit">Initial cell state [batch * hiddenSize].</param>
    /// <param name="weightsIh">Input-to-hidden weights [4 * hiddenSize * inputSize] (gates: i, f, g, o).</param>
    /// <param name="weightsHh">Hidden-to-hidden weights [4 * hiddenSize * hiddenSize].</param>
    /// <param name="biasIh">Input-to-hidden bias [4 * hiddenSize].</param>
    /// <param name="biasHh">Hidden-to-hidden bias [4 * hiddenSize].</param>
    /// <param name="output">Output sequence [seqLen * batch * hiddenSize].</param>
    /// <param name="hFinal">Final hidden state [batch * hiddenSize].</param>
    /// <param name="cFinal">Final cell state [batch * hiddenSize].</param>
    /// <param name="allH">All hidden states cache [(seqLen + 1) * batch * hiddenSize] for backward.</param>
    /// <param name="allC">All cell states cache [(seqLen + 1) * batch * hiddenSize] for backward.</param>
    /// <param name="cacheGates">Gate cache [seqLen * batch * hiddenSize * 4] for backward.</param>
    /// <param name="seqLen">Sequence length.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inputSize">Input feature size.</param>
    /// <param name="hiddenSize">Hidden state size.</param>
    void LstmForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer cFinal,
        IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize);

    /// <summary>
    /// Fused Gated Linear Attention scan forward (#1464). q/k/v: [batch, seqLen, modelDim];
    /// gate: [batch, seqLen, numHeads]; output: [batch, seqLen, modelDim].
    /// </summary>
    void GlaScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim);

    /// <summary>
    /// Fused Gated Linear Attention scan BPTT backward (#1464). dQ/dK/dV: [batch, seqLen, modelDim];
    /// dG: [batch, seqLen, numHeads]. The gradient buffers must be pre-zeroed (atomic accumulation).
    /// </summary>
    void GlaScanBackward(
        IGpuBuffer dOut, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate,
        IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, IGpuBuffer dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim);

    /// <summary>
    /// Fused xLSTM (mLSTM) matrix-memory scan forward (#1464). q/k/v: [batch, seqLen, modelDim];
    /// i/f/o gates: [batch, seqLen, numHeads]; output: [batch, seqLen, modelDim]. Inference fast
    /// path; the differentiable backward runs through the CpuEngine tape.
    /// </summary>
    void XLstmScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
        IGpuBuffer iGate, IGpuBuffer fGate, IGpuBuffer oGate, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim);

    /// <summary>
    /// Fused Gated DeltaNet (delta-rule) scan forward (#1464). q/k/v: [batch, seqLen, modelDim];
    /// alpha/beta gates: [batch, seqLen, numHeads]; output: [batch, seqLen, modelDim].
    /// </summary>
    void GatedDeltaNetScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim);

    /// <summary>
    /// Fused RG-LRU (real-gated linear recurrent unit) scan forward (#1464).
    /// value/recGate/inpGate: [batch, seqLen, recDim]; decay: [recDim]; output: [batch, seqLen, recDim].
    /// </summary>
    void RgLruScanForward(
        IGpuBuffer value, IGpuBuffer recGate, IGpuBuffer inpGate, IGpuBuffer decay, IGpuBuffer output,
        int batch, int seqLen, int recDim);

    /// <summary>
    /// Fused RWKV-4 time-mixing WKV scan forward (#1464). r/k/v: [batch, seqLen, modelDim];
    /// timeDecay/timeFirst: [modelDim]; output: [batch, seqLen, modelDim].
    /// </summary>
    void Rwkv4WkvForward(
        IGpuBuffer r, IGpuBuffer k, IGpuBuffer v, IGpuBuffer timeDecay, IGpuBuffer timeFirst, IGpuBuffer output,
        int batch, int seqLen, int modelDim);

    /// <summary>
    /// Fused Mamba selective scan forward (#1464). x/delta: [batch, seqLen, innerDim];
    /// aLog: [innerDim, stateDim]; bParam/cParam: [batch, seqLen, stateDim]; dParam: [innerDim];
    /// output: [batch, seqLen, innerDim].
    /// </summary>
    void MambaSelectiveScanForward(
        IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
        IGpuBuffer output, int batch, int seqLen, int innerDim, int stateDim);

    /// <summary>Grouped complex diagonal state-space scan with device-resident inputs and output.</summary>
    void ComplexDiagonalSsmScanForward(
        IGpuBuffer input, IGpuBuffer transitionReal, IGpuBuffer transitionImag,
        IGpuBuffer inputMapReal, IGpuBuffer inputMapImag,
        IGpuBuffer outputMapReal, IGpuBuffer outputMapImag, IGpuBuffer skip,
        IGpuBuffer output, int batch, int time, int groups, int width, int state);

    /// <summary>
    /// Fused Mesa online least-squares scan. q/k/v: [batch,time,model]; initialWeights:
    /// [heads,headDim,headDim]; regularization: one scalar; output: [batch,time,model].
    /// The final two buffers are backend-owned scratch with shape
    /// [batch,heads,headDim,headDim].
    /// <para>
    /// regularization is a device buffer holding exactly one float, read as
    /// regularization[0]. It is deliberately not a plain float parameter: all six
    /// backend kernels take it as a buffer, so narrowing it to a scalar is a
    /// six-kernel ABI change rather than a signature tidy-up.
    /// </para>
    /// </summary>
    void MesaScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer initialWeights,
        IGpuBuffer regularization, IGpuBuffer output,
        IGpuBuffer workWeights, IGpuBuffer covariance,
        int batch, int time, int model, int heads, int headDim);

    /// <summary>Sparse routed diagonal SSM scan with backend-owned [batch,experts,state] scratch.</summary>
    void RoutedDiagonalSsmScanForward(
        IGpuBuffer input, IGpuBuffer activeMask, IGpuBuffer transition,
        IGpuBuffer inputMap, IGpuBuffer outputMap, IGpuBuffer skip,
        IGpuBuffer output, IGpuBuffer stateScratch,
        int batch, int time, int model, int experts, int state);

    /// <summary>
    /// Fused Mamba-2 SSD scan forward (#1464). x: [batch, seqLen, innerDim];
    /// delta: [batch, seqLen, numHeads]; aLog/dParam: [numHeads]; bParam/cParam: [batch, seqLen, stateDim];
    /// output: [batch, seqLen, innerDim].
    /// </summary>
    void Mamba2SsdScanForward(
        IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
        IGpuBuffer output, int batch, int seqLen, int innerDim, int numHeads, int headDim, int stateDim);

    /// <summary>
    /// Fused linear (LM head) + cross-entropy with int class-id targets (#1464). hidden: [N, d];
    /// weight: [d, vocab]; bias: [vocab]; targetIds: [N] (ids stored as floats). Returns mean CE.
    /// </summary>
    float FusedLinearCrossEntropyIndex(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds, int n, int d, int vocab);

    /// <summary>Resident-output variant. Writes the mean CE to <paramref name="meanLoss"/>.</summary>
    void FusedLinearCrossEntropyIndex(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds,
        IGpuBuffer meanLoss, int n, int d, int vocab);

    /// <summary>
    /// Fused linear (LM head) + cross-entropy with dense [N, vocab] soft targets (#1464). Returns mean CE.
    /// </summary>
    float FusedLinearCrossEntropyDense(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target, int n, int d, int vocab);

    /// <summary>Resident-output variant. Writes the mean CE to <paramref name="meanLoss"/>.</summary>
    void FusedLinearCrossEntropyDense(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target,
        IGpuBuffer meanLoss, int n, int d, int vocab);

    /// <summary>
    /// Backward pass for LSTM sequence - computes gradients via BPTT.
    /// </summary>
    /// <param name="gradOutput">Gradient from next layer [seqLen * batch * hiddenSize].</param>
    /// <param name="allH">All hidden states from forward [(seqLen + 1) * batch * hiddenSize].</param>
    /// <param name="allC">All cell states from forward [(seqLen + 1) * batch * hiddenSize].</param>
    /// <param name="cacheGates">Gate cache from forward [seqLen * batch * hiddenSize * 4].</param>
    /// <param name="hInit">Initial hidden state from forward pass [batch * hiddenSize].</param>
    /// <param name="cInit">Initial cell state from forward pass [batch * hiddenSize].</param>
    /// <param name="weightsIh">Input-to-hidden weights [4 * hiddenSize * inputSize].</param>
    /// <param name="weightsHh">Hidden-to-hidden weights [4 * hiddenSize * hiddenSize].</param>
    /// <param name="input">Original input sequence [seqLen * batch * inputSize].</param>
    /// <param name="gradInput">Output: gradient for input [seqLen * batch * inputSize].</param>
    /// <param name="gradHInit">Output: gradient for initial hidden [batch * hiddenSize].</param>
    /// <param name="gradCInit">Output: gradient for initial cell [batch * hiddenSize].</param>
    /// <param name="gradWeightsIh">Output: gradient for weightsIh [4 * hiddenSize * inputSize].</param>
    /// <param name="gradWeightsHh">Output: gradient for weightsHh [4 * hiddenSize * hiddenSize].</param>
    /// <param name="gradBiasIh">Output: gradient for biasIh [4 * hiddenSize].</param>
    /// <param name="gradBiasHh">Output: gradient for biasHh [4 * hiddenSize].</param>
    /// <param name="seqLen">Sequence length.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inputSize">Input feature size.</param>
    /// <param name="hiddenSize">Hidden state size.</param>
    void LstmBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer gradCInit,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize);

    /// <summary>
    /// Forward pass for GRU sequence - processes all timesteps in a single kernel launch.
    /// Efficient for BPTT training with minimal kernel launch overhead.
    /// </summary>
    /// <param name="input">Input sequence [seqLen * batch * inputSize].</param>
    /// <param name="hInit">Initial hidden state [batch * hiddenSize].</param>
    /// <param name="weightsIh">Input-to-hidden weights [3 * hiddenSize * inputSize] (gates: r, z, n).</param>
    /// <param name="weightsHh">Hidden-to-hidden weights [3 * hiddenSize * hiddenSize].</param>
    /// <param name="biasIh">Input-to-hidden bias [3 * hiddenSize].</param>
    /// <param name="biasHh">Hidden-to-hidden bias [3 * hiddenSize].</param>
    /// <param name="output">Output sequence [seqLen * batch * hiddenSize].</param>
    /// <param name="hFinal">Final hidden state [batch * hiddenSize].</param>
    /// <param name="allH">All hidden states cache [(seqLen + 1) * batch * hiddenSize] for backward.</param>
    /// <param name="cacheGates">Gate cache [seqLen * batch * hiddenSize * 3] for backward.</param>
    /// <param name="seqLen">Sequence length.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inputSize">Input feature size.</param>
    /// <param name="hiddenSize">Hidden state size.</param>
    void GruForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer allH, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize);

    /// <summary>
    /// Backward pass for GRU sequence - computes gradients via BPTT.
    /// </summary>
    /// <param name="gradOutput">Gradient from next layer [seqLen * batch * hiddenSize].</param>
    /// <param name="allH">All hidden states from forward [(seqLen + 1) * batch * hiddenSize].</param>
    /// <param name="cacheGates">Gate cache from forward [seqLen * batch * hiddenSize * 3].</param>
    /// <param name="weightsIh">Input-to-hidden weights [3 * hiddenSize * inputSize].</param>
    /// <param name="weightsHh">Hidden-to-hidden weights [3 * hiddenSize * hiddenSize].</param>
    /// <param name="input">Original input sequence [seqLen * batch * inputSize].</param>
    /// <param name="gradInput">Output: gradient for input [seqLen * batch * inputSize].</param>
    /// <param name="gradHInit">Output: gradient for initial hidden [batch * hiddenSize].</param>
    /// <param name="dHBuffer">Temporary buffer for cross-block intermediate hidden-state gradients during BPTT [batch * hiddenSize].</param>
    /// <param name="gradWeightsIh">Output: gradient for weightsIh [3 * hiddenSize * inputSize].</param>
    /// <param name="gradWeightsHh">Output: gradient for weightsHh [3 * hiddenSize * hiddenSize].</param>
    /// <param name="gradBiasIh">Output: gradient for biasIh [3 * hiddenSize].</param>
    /// <param name="gradBiasHh">Output: gradient for biasHh [3 * hiddenSize].</param>
    /// <param name="seqLen">Sequence length.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inputSize">Input feature size.</param>
    /// <param name="hiddenSize">Hidden state size.</param>
    void GruBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer cacheGates,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer dHBuffer,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize);

    /// <summary>
    /// Backward pass for a single GRU cell - computes gate gradients and gradient to previous hidden state.
    /// This method internally calls gru_cell_backward followed by gru_backward_prevh to ensure
    /// the full gradient computation including contributions from all hidden positions.
    /// </summary>
    /// <param name="gradH">Gradient from next layer [batch * hiddenSize].</param>
    /// <param name="gateR">Cached reset gate values from forward [batch * hiddenSize].</param>
    /// <param name="gateZ">Cached update gate values from forward [batch * hiddenSize].</param>
    /// <param name="gateN">Cached candidate values from forward [batch * hiddenSize].</param>
    /// <param name="prevH">Previous hidden state [batch * hiddenSize].</param>
    /// <param name="weightsHh">Hidden-to-hidden weights [3 * hiddenSize * hiddenSize].</param>
    /// <param name="gradPrevH">Output: gradient for previous hidden state [batch * hiddenSize].</param>
    /// <param name="gradGateR">Output: gradient for reset gate [batch * hiddenSize].</param>
    /// <param name="gradGateZ">Output: gradient for update gate [batch * hiddenSize].</param>
    /// <param name="gradGateN">Output: gradient for candidate [batch * hiddenSize].</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="hiddenSize">Hidden state size.</param>
    void GruCellBackward(
        IGpuBuffer gradH, IGpuBuffer gateR, IGpuBuffer gateZ, IGpuBuffer gateN, IGpuBuffer prevH,
        IGpuBuffer weightsHh,
        IGpuBuffer gradPrevH, IGpuBuffer gradGateR, IGpuBuffer gradGateZ, IGpuBuffer gradGateN,
        int batch, int hiddenSize);

    #endregion

    #region GPU Graph Execution and Workspace

    /// <summary>
    /// Allocates a single contiguous GPU buffer to serve as a workspace for all
    /// intermediate tensors during graph execution. Sub-regions are addressed via
    /// offset+length into this buffer, eliminating per-operation GPU allocation.
    /// </summary>
    /// <param name="totalElements">Total number of float elements needed.</param>
    /// <returns>A single GPU buffer large enough for all slots.</returns>
    #endregion
    // Fused kernel methods for DirectGpuTensorEngine wiring
    void ReduceMean(IGpuBuffer input, IGpuBuffer output, int size);
    void ClipKernel(IGpuBuffer input, IGpuBuffer output, float min, float max, int size);
    void PowScalar(IGpuBuffer input, IGpuBuffer output, float exponent, int size);
    void FracKernel(IGpuBuffer input, IGpuBuffer output, int size);
    void EyeKernel(IGpuBuffer output, int n);
    void OneHotKernel(IGpuBuffer indices, IGpuBuffer output, int batchSize, int numClasses);
    void MaskedFillKernel(IGpuBuffer input, IGpuBuffer mask, IGpuBuffer output, float fillValue, int size);
    void EqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);
    void NotEqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);
    void OuterProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int M, int N);
    void BatchDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int batchSize, int dim);
    void GluForward(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim);
    void GeGluForward(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim);
    void ReGluForward(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim);
    void SwiGluForward(IGpuBuffer input, IGpuBuffer output, int outerSize, int halfDim);
    void BceLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int size);
    void BroadcastAddLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);
    void BroadcastSubLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);
    void BroadcastMulLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);
    void BroadcastDivLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);
    void AddScalar(IGpuBuffer input, IGpuBuffer output, float scalar, int size);
    void SubScalar(IGpuBuffer input, IGpuBuffer output, float scalar, int size);

    // =====================================================================
    // Differentiable Loss Functions (forward + backward)
    // =====================================================================
    void L1Loss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures);
    void HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures, float delta);
    void BceWithLogitsLoss(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer loss, int size);
    void NllLoss(IGpuBuffer logProbs, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numClasses);
    void KlDivLoss(IGpuBuffer input, IGpuBuffer target, IGpuBuffer loss, int size);
    void MseLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN);
    void L1LossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN);
    void HuberLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN, float delta);
    void BceWithLogitsBackward(IGpuBuffer gradOutput, IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN);

    // ══════════════════════════════════════════════════════════════
    // StopGradient: device-to-device copy without tape recording
    // ══════════════════════════════════════════════════════════════

    /// <summary>Device-to-device buffer copy for StopGradient.</summary>
    void CopyBuffer(IGpuBuffer source, IGpuBuffer destination, int size);

    // ══════════════════════════════════════════════════════════════
    // Fused Linear + Activation GPU kernels
    // Single kernel: output = activation(input @ weight + bias)
    // ══════════════════════════════════════════════════════════════

    /// <summary>output = ReLU(input @ weight + bias) in a single kernel.</summary>
    void FusedLinearReLU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>output = Sigmoid(input @ weight + bias) in a single kernel.</summary>
    void FusedLinearSigmoid(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>output = Tanh(input @ weight + bias) in a single kernel.</summary>
    void FusedLinearTanh(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>output = GELU(input @ weight + bias) in a single kernel.</summary>
    void FusedLinearGELU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>output = Swish(input @ weight + bias) in a single kernel.</summary>
    void FusedLinearSwish(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output,
        int batchSize, int inFeatures, int outFeatures);

    // ══════════════════════════════════════════════════════════════
    // Fused Linear + Activation backward GPU kernels
    // Single kernel: computes activation backward + MatMul backward + bias grad
    // ══════════════════════════════════════════════════════════════

    /// <summary>Fused backward for ReLU(input @ weight + bias).</summary>
    void FusedLinearReLUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight,
        IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>Fused backward for Sigmoid(input @ weight + bias).</summary>
    void FusedLinearSigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight,
        IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>Fused backward for Tanh(input @ weight + bias).</summary>
    void FusedLinearTanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight,
        IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>Fused backward for GELU(input @ weight + bias).</summary>
    void FusedLinearGELUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight,
        IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias,
        int batchSize, int inFeatures, int outFeatures);

    /// <summary>Fused backward for Swish(input @ weight + bias).</summary>
    void FusedLinearSwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight,
        IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias,
        int batchSize, int inFeatures, int outFeatures);

    // ══════════════════════════════════════════════════════════════
    // IoU Loss GPU kernels
    // ══════════════════════════════════════════════════════════════

    /// <summary>IoU loss: loss[i] = 1 - IoU(predicted[i], target[i]) for [N,4] XYXY boxes.</summary>
    void IoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes);

    /// <summary>GIoU loss per box. Rezatofighi et al. CVPR 2019.</summary>
    void GIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes);

    /// <summary>DIoU loss per box. Zheng et al. AAAI 2020.</summary>
    void DIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes);

    /// <summary>CIoU loss per box. Zheng et al. AAAI 2020.</summary>
    void CIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes);

    /// <summary>IoU loss backward: gradients w.r.t. predicted box coordinates.</summary>
    void IoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target,
        IGpuBuffer gradPredicted, int numBoxes);

    /// <summary>GIoU loss backward.</summary>
    void GIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target,
        IGpuBuffer gradPredicted, int numBoxes);

    /// <summary>DIoU loss backward.</summary>
    void DIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target,
        IGpuBuffer gradPredicted, int numBoxes);

    /// <summary>CIoU loss backward.</summary>
    void CIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target,
        IGpuBuffer gradPredicted, int numBoxes);

    #region Complex Tensor Operations

    /// <summary>Element-wise complex multiply on interleaved re/im buffers. Length = numPairs*2.</summary>
    void ComplexMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int numPairs);

    /// <summary>Complex conjugate — negate odd indices. Length = numPairs*2.</summary>
    void ComplexConjugate(IGpuBuffer input, IGpuBuffer output, int numPairs);

    /// <summary>Complex magnitude — sqrt(re^2+im^2) per pair. Output length = numPairs.</summary>
    void ComplexMagnitude(IGpuBuffer input, IGpuBuffer output, int numPairs);

    // --- Split-buffer complex operations ---
    // These use separate real/imag GPU buffers (struct-of-arrays layout) for
    // coalesced GPU memory access. The IEngine layer auto-converts between
    // Tensor<Complex<T>> (array-of-structs) and split buffers at the GPU boundary.
    // Callers of IEngine never see the split format — it's an internal GPU optimization.

    /// <summary>
    /// Packs split real/imag buffers into one interleaved [re0, im0, re1, im1, ...] buffer.
    /// </summary>
    /// <param name="real">Real parts, n elements.</param>
    /// <param name="imag">Imaginary parts, n elements.</param>
    /// <param name="interleaved">Destination, 2*n elements.</param>
    /// <param name="n">Number of complex values.</param>
    /// <remarks>
    /// The GPU keeps complex data SPLIT (hence the SplitComplex* family below); interleaved is the layout
    /// IEngine.RFFT's tensor contract requires. Without this primitive the dispatch layer bridged the two by
    /// issuing two Copy calls PER FREQUENCY BIN — at numFreqs=129 and batch=4096 that is ~1.06 million
    /// device-to-device copies for a single RFFT, which dominated the operation completely. One kernel with a
    /// stride-2 write replaces all of them.
    /// </remarks>
    void InterleaveComplex(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n);

    /// <summary>
    /// Splits an interleaved [re0, im0, ...] buffer into separate real/imag buffers. Inverse of
    /// <see cref="InterleaveComplex"/>; used by IRFFT, whose input arrives interleaved.
    /// </summary>
    /// <param name="interleaved">Source, 2*n elements.</param>
    /// <param name="real">Real destination, n elements.</param>
    /// <param name="imag">Imaginary destination, n elements.</param>
    /// <param name="n">Number of complex values.</param>
    void DeinterleaveComplex(IGpuBuffer interleaved, IGpuBuffer real, IGpuBuffer imag, int n);

    /// <summary>Element-wise complex multiply with split real/imag buffers.</summary>
    void SplitComplexMultiply(IGpuBuffer aReal, IGpuBuffer aImag, IGpuBuffer bReal, IGpuBuffer bImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int n);

    /// <summary>Complex conjugate with split buffers: (re, -im).</summary>
    void SplitComplexConjugate(IGpuBuffer inReal, IGpuBuffer inImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int n);

    /// <summary>Complex magnitude with split buffers: sqrt(re^2 + im^2).</summary>
    void SplitComplexMagnitude(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outMag, int n);

    /// <summary>Complex magnitude squared with split buffers: re^2 + im^2 (no sqrt).</summary>
    void SplitComplexMagnitudeSquared(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outMagSq, int n);

    /// <summary>Complex phase with split buffers: atan2(im, re).</summary>
    void SplitComplexPhase(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outPhase, int n);

    /// <summary>Construct complex from polar with split buffers.</summary>
    void SplitComplexFromPolar(IGpuBuffer mag, IGpuBuffer phase,
        IGpuBuffer outReal, IGpuBuffer outImag, int n);

    /// <summary>Scale complex by real scalar with split buffers.</summary>
    void SplitComplexScale(IGpuBuffer inReal, IGpuBuffer inImag,
        IGpuBuffer outReal, IGpuBuffer outImag, float scalar, int n);

    /// <summary>Element-wise complex addition with split buffers.</summary>
    void SplitComplexAdd(IGpuBuffer aReal, IGpuBuffer aImag, IGpuBuffer bReal, IGpuBuffer bImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int n);

    /// <summary>Cross-spectral density: X * conj(Y) with split buffers (fused for performance).</summary>
    void SplitComplexCrossSpectral(IGpuBuffer xReal, IGpuBuffer xImag, IGpuBuffer yReal, IGpuBuffer yImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int n);

    /// <summary>
    /// Top-K by magnitude: retain exactly min(k,n) input indices and zero the rest. Magnitudes are
    /// ordered descending, equal magnitudes use the lower input index first, and NaN magnitudes sort
    /// after numeric magnitudes. Output elements remain at their original indices.
    /// </summary>
    void SplitComplexTopK(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n, int k);

    /// <summary>Per-row softmax on a 2D buffer: output[r][c] = exp(input[r][c]-max) / sum(exp).</summary>
    void SoftmaxRows(IGpuBuffer input, IGpuBuffer output, int rows, int cols);

    // ─── HRR binding primitives (issue #248) ─────────────────────────────
    // Backend-native kernels for the HRR ops the engine exposes through
    // NativeUnitPhaseCodebook<T>, NativeComplexPhaseCoherenceDecode<T>,
    // NativeHRRBindAccumulate<T>. Split Re/Im, fp32 (matches the rest of
    // the GPU surface). Per-cell deterministic phase generation uses the
    // same 32-bit hash as the CPU reference so different threads produce
    // independent phases from (seed, v, d) without sharing state or
    // changing the phase sequence across backends.

    /// <summary>
    /// Fill a V×D codebook of unit-phase complex numbers: every entry
    /// <c>exp(iθ)</c> for a uniformly-random phase derived from
    /// <paramref name="seed"/> and the cell index. Split into real
    /// (<paramref name="outReal"/>) and imaginary (<paramref name="outImag"/>)
    /// GPU buffers, row-major with stride <c>D</c>. Optional K-PSK
    /// quantization snaps phases to multiples of <c>2π/k</c>.
    /// </summary>
    /// <param name="outReal">Output buffer for cos θ, size V·D.</param>
    /// <param name="outImag">Output buffer for sin θ, size V·D.</param>
    /// <param name="seed">PRNG seed; same seed → same codebook.</param>
    /// <param name="V">Vocabulary size.</param>
    /// <param name="D">Dimensionality.</param>
    /// <param name="kPsk">When true, quantize to K-PSK lattice.</param>
    /// <param name="k">Number of PSK lattice points; must be positive when
    /// <paramref name="kPsk"/> is true.</param>
    void SplitComplexUnitPhaseCodebook(
        IGpuBuffer outReal, IGpuBuffer outImag,
        int seed, int V, int D, bool kPsk, int k);

    /// <summary>
    /// Full-vocabulary phase-coherence decode: for each candidate
    /// <c>v ∈ [0, V)</c>, compute
    /// <c>scores[v] = Σ_d (queryR·codesR[v,d] + queryI·codesI[v,d])</c>.
    /// Equivalent to <c>Re(Σ_d query · conj(code[v]))</c> on split buffers;
    /// the per-row reduction uses a block-level tree sum.
    /// </summary>
    /// <param name="codesReal">Row-major codebook [V·D] real.</param>
    /// <param name="codesImag">Row-major codebook [V·D] imag.</param>
    /// <param name="queryReal">Query [D] real.</param>
    /// <param name="queryImag">Query [D] imag.</param>
    /// <param name="outScores">Output [V].</param>
    /// <param name="V">Number of candidates.</param>
    /// <param name="D">Dimensionality.</param>
    void SplitComplexPhaseCoherenceDecode(
        IGpuBuffer codesReal, IGpuBuffer codesImag,
        IGpuBuffer queryReal, IGpuBuffer queryImag,
        IGpuBuffer outScores,
        int V, int D);

    /// <summary>
    /// Fused HRR bind-and-accumulate across N training pairs:
    /// <c>memory += key[keyIds[n]] · valPerm[valIds[n]]</c> (split
    /// complex multiply) for each n. One kernel per D lane iterates
    /// through all N pairs so no atomic operations are needed —
    /// accumulation is per-thread local.
    /// </summary>
    /// <param name="keyCodeReal">Key codebook [nKeys·D] real.</param>
    /// <param name="keyCodeImag">Key codebook [nKeys·D] imag.</param>
    /// <param name="valPermCodeReal">Permuted value codebook [nVals·D] real.</param>
    /// <param name="valPermCodeImag">Permuted value codebook [nVals·D] imag.</param>
    /// <param name="keyIds">Per-pair key indices, int[N].</param>
    /// <param name="valIds">Per-pair val indices, int[N].</param>
    /// <param name="memoryReal">Accumulator [D] real (read-modify-write).</param>
    /// <param name="memoryImag">Accumulator [D] imag (read-modify-write).</param>
    /// <param name="N">Number of training pairs.</param>
    /// <param name="D">Dimensionality.</param>
    void SplitComplexHrrBindAccumulate(
        IGpuBuffer keyCodeReal, IGpuBuffer keyCodeImag,
        IGpuBuffer valPermCodeReal, IGpuBuffer valPermCodeImag,
        IGpuBuffer keyIds, IGpuBuffer valIds,
        IGpuBuffer memoryReal, IGpuBuffer memoryImag,
        int N, int D);

    /// <summary>
    /// Fused spectral filter: FFT2D → pointwise complex multiply → IFFT2D, entirely GPU-resident.
    /// Input and output are real-valued split buffers. Filter is complex split (real/imag).
    /// All intermediate FFT results stay on GPU — zero CPU round-trips.
    /// </summary>
    /// <param name="inputReal">Real-valued input [batch * height * width].</param>
    /// <param name="filterReal">Filter real part. Length = filterSliceSize * filterSliceCount where
    /// filterSliceCount is 1 for shared filter or batch for per-slice (1:1 match).</param>
    /// <param name="filterImag">Filter imaginary part (same size as filterReal).</param>
    /// <param name="outputReal">Real-valued output [batch * height * width].</param>
    /// <param name="batch">Number of 2D slices (B*C for 4D input).</param>
    /// <param name="height">Height (must be power of 2).</param>
    /// <param name="width">Width (must be power of 2).</param>
    /// <param name="filterSliceCount">Number of filter slices (must be >= 1). Backends use
    /// (b % filterSliceCount) for indexing, so: 1 = shared across all slices, batch = per-slice,
    /// or any divisor for repeating patterns. Throws <see cref="ArgumentOutOfRangeException"/> if 0.</param>
    void SpectralFilter(IGpuBuffer inputReal, IGpuBuffer filterReal, IGpuBuffer filterImag,
        IGpuBuffer outputReal, int batch, int height, int width, int filterSliceCount);

    /// <summary>Element-wise atan2: output[i] = atan2(imag[i], real[i]). Parameter order matches
    /// <see cref="ComplexPhase"/> / <see cref="SplitComplexPhase"/> (real, imag). All buffers length n.</summary>
    void Atan2Elementwise(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer output, int n);

    /// <summary>Per-row L2 normalize. Single fused kernel: per-row sum-of-squares + rsqrt + multiply.
    /// One block per row, threads cooperate on shared-memory reduction.</summary>
    void NormalizeRowsFused(IGpuBuffer input, IGpuBuffer output, int rows, int cols);

    /// <summary>Apply Hilbert mask (analytic-signal frequency-domain weights) to a complex spectrum.
    /// One thread per (batch, bin) pair. Mask gain is 0/1/2 based on bin index and band limits.</summary>
    void AnalyticSignalMask(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag,
        int batch, int fftSize, int binLow, int binHigh);

    /// <summary>Bispectrum gather kernel: B(f1,f2) = X(f1)*X(f2)*conj(X(f1+f2)). One thread per output.</summary>
    void BispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2);

    /// <summary>Trispectrum gather kernel: T(f1,f2,f3) = X(f1)*X(f2)*X(f3)*conj(X(f1+f2+f3)).</summary>
    void TrispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2, int maxF3);

    /// <summary>In-place cavity bounce: scale real by 1/N, apply tanh, zero imaginary.</summary>
    void CavityBounceInplace(IGpuBuffer workReal, IGpuBuffer workImag, int total, float invN);

    /// <summary>Wideband log-bin pooling: per (batch,segment), pool magnitudes into numBins
    /// logarithmically-spaced bins, take log(1+avg).</summary>
    void WidebandLogBinPool(IGpuBuffer magBuf, IGpuBuffer output,
        int totalSegBatch, int fftSize, int numBins, int usable);

    /// <summary>Mel filterbank apply: melEnergy[seg,m] = sum_i powerSpec[seg,i] * melFilters[m,i].</summary>
    void MelFilterbankApply(IGpuBuffer powerSpec, IGpuBuffer melFilters, IGpuBuffer melEnergy,
        int totalSegBatch, int specBins, int melBins);

    /// <summary>log(1 + e) compression for MFCC mel-energy.</summary>
    void MfccLog1p(IGpuBuffer input, IGpuBuffer output, int n);

    /// <summary>PAC phase-binned KL modulation index. One block per batch sample.</summary>
    void PacPhaseBinMi(IGpuBuffer thetaPhase, IGpuBuffer gammaAmp, IGpuBuffer output,
        int batch, int numSamples, int numGammaBands, int gammaIdx);

    /// <summary>
    /// Dequantizes symmetric packed signed INT4 weights (2 signed nibbles/byte in [-7..+7], low nibble even)
    /// with per-group FP32 scales directly into <paramref name="outFp32"/>.
    /// </summary>
    void DequantInt4ToFp32(IGpuBuffer weightsInt4Packed, IGpuBuffer scalesFp32, IGpuBuffer outFp32,
        int numElements, int groupSize);

    /// <summary>
    /// Dequantizes exact OCP FP8 E4M3FN weights (including subnormals) with 2D block FP32 scales
    /// directly into <paramref name="outFp32"/>.
    /// </summary>
    void DequantFp8E4M3Scaled2DToFp32(IGpuBuffer weightsFp8, IGpuBuffer scales2DFp32, IGpuBuffer outFp32,
        int rows, int cols, int blockRows, int blockCols);

    /// <summary>
    /// Computes zero-padded left causal depthwise 1D convolution fused with SiLU activation.
    /// <paramref name="input"/> and <paramref name="output"/> are <c>[batch, seqLen, channels]</c>;
    /// <paramref name="weight"/> is <c>[channels, kernelSize]</c> with tap 0 oldest.
    /// </summary>
    void CausalDepthwiseConv1dSilu(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output,
        int batch, int seqLen, int channels, int kernelSize);

    /// <summary>
    /// Applies a normalized Block-128 Fast Walsh-Hadamard Transform (<c>block_rht128_fp32</c>) to
    /// <paramref name="x"/> using <paramref name="signs"/> and optional diagonal scaling <paramref name="invDiagH"/>,
    /// writing the rotated vector to <paramref name="xRot"/>.
    /// </summary>
    void BlockRht128Fp32(IGpuBuffer x, IGpuBuffer signs, IGpuBuffer? invDiagH, IGpuBuffer xRot, int cols);

    /// <summary>
    /// Computes fused Gaussian Lloyd-Max 4-, 3-, or 2-bit Dequant-GEMV (<c>y = W_quant * xRot</c>) over
    /// 128-element groups with per-group FP16 scales (<c>gemv_lm4_rht128</c> / <c>gemv_lm4_rht128_v4</c>,
    /// <c>gemv_lm3_rht128</c>, <c>gemv_lm2_rht128</c>).
    /// </summary>
    void DequantGemvLloydMaxRht128(int bits, IGpuBuffer codes, IGpuBuffer scalesFp16, IGpuBuffer xRot,
        IGpuBuffer y, int rows, int cols);

    /// <summary>
    /// Computes single-vector FP32 RMSNorm (<c>rmsnorm_fp32</c>):
    /// <c>y[i] = x[i] * weight[i] / sqrt(mean(x^2) + epsilon)</c>.
    /// </summary>
    void RmsNormVectorFp32(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y, int dim, float epsilon = 1e-6f);

    /// <summary>
    /// Computes fused paired FP32 SwiGLU (<c>swiglu_fp32</c>): <c>output[i] = SiLU(gate[i]) * up[i]</c>.
    /// </summary>
    void SwiGluPairFp32(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int length);

    /// <summary>
    /// Computes in-place MoE weighted expert accumulation (<c>moe_weighted_accum_fp32</c>):
    /// <c>dst[i] += weight * expertOut[i]</c>.
    /// </summary>
    void MoeWeightedAccumFp32(IGpuBuffer dst, IGpuBuffer expertOut, float weight, int length);

    #endregion

    #region Mixed-Precision Capability Discovery (Issue #337)

    /// <summary>
    /// Typed accessor to this backend's mixed-precision convolution
    /// surface, when supported. Returns <c>null</c> for backends that
    /// don't ship cuDNN-equivalent half/bfloat16 conv (Vulkan, WebGpu,
    /// Metal MPSGraph, HIP, OpenCL).
    /// <para>
    /// Folds the capability into the engine contract instead of forcing
    /// consumers to <c>backend as IGpuMixedPrecisionConvBackend</c>
    /// downcasts — matches the established engine-extension pattern
    /// used for stream-scheduler access in PR #344.
    /// </para>
    /// </summary>
    AiDotNet.Tensors.Engines.Gpu.IGpuMixedPrecisionConvBackend? MixedPrecisionConv { get; }

    #endregion

    #region Paged Attention (P1)

    /// <summary>Single-query paged-attention decode over a vLLM-style paged KV cache (see DevicePagedKVCache):
    /// <c>out[h] = softmax(scale · Q[h]·K[.,h]) · V[.,h]</c>, gathering K/V through the block table. All six
    /// backends implement this; higher layers (inference/serving) invoke it via the engine's backend.</summary>
    IGpuBuffer PagedAttentionDecode(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int seqLen, float scale);

    /// <summary>Multi-query paged-attention prefill with causal masking: query <c>qi</c> attends to key
    /// positions <c>0..(startPos+qi)</c>.</summary>
    IGpuBuffer PagedAttentionPrefill(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int numQueries, int startPos, float scale);

    /// <summary>Grouped-query variant of <see cref="PagedAttentionDecode"/> (<paramref name="kvHeads"/> &lt; heads).</summary>
    IGpuBuffer PagedAttentionDecodeGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int seqLen, float scale);

    /// <summary>Grouped-query variant of <see cref="PagedAttentionPrefill"/> (<paramref name="kvHeads"/> &lt; heads).</summary>
    IGpuBuffer PagedAttentionPrefillGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int numQueries, int startPos, float scale);

    #endregion
}

/// <summary>
/// Extension interface for GPU backends that support batch execution and multi-stream.
/// Separate from IDirectGpuBackend to avoid default interface members (not supported on net471).
/// </summary>
public interface IGpuBatchExecution : IDirectGpuBackend
{
    /// <summary>Allocates a single contiguous GPU buffer for workspace slots.</summary>
    IGpuBuffer AllocateWorkspaceBuffer(int totalElements);

    /// <summary>Begins recording a batch of GPU operations into a single command buffer.</summary>
    void BeginBatch();

    /// <summary>Ends batch recording and submits all operations as a single GPU submission.</summary>
    void EndBatch();

    /// <summary>Gets whether this backend supports batch recording.</summary>
    bool SupportsBatchExecution { get; }

    /// <summary>Begins a secondary stream for concurrent execution.</summary>
    void BeginSecondaryStream();

    /// <summary>Ends the secondary stream and synchronizes with primary.</summary>
    void EndSecondaryStream();

    /// <summary>Inserts a memory barrier for data dependency in batched execution.</summary>
    void InsertBarrier(IGpuBuffer buffer);

    // =====================================================================
    // Fused Reduction Kernels
    // =====================================================================
    void ReduceProduct(IGpuBuffer input, IGpuBuffer output, int size);
    void ReduceNormL2(IGpuBuffer input, IGpuBuffer output, int size);
    void ReduceSumOfSquares(IGpuBuffer input, IGpuBuffer output, int size);
    void ReduceMaxMagnitude(IGpuBuffer input, IGpuBuffer output, int size);
    void ReduceMinMagnitude(IGpuBuffer input, IGpuBuffer output, int size);
    void ReduceLogSumExp(IGpuBuffer input, IGpuBuffer output, float maxVal, int size);
    void VarianceAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int reduceSize);
    void StdAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int reduceSize);
    void ProductAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int reduceSize);
    void NormAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int reduceSize);
    void LogSumExpAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int reduceSize);
    void CumSumAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize);
    void ScalarMinusTensor(IGpuBuffer input, IGpuBuffer output, float scalar, int size);
    void NormalizeL2(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize);
    /// <summary>Row-wise v*g/sqrt(sum(v*v)+epsilon), with gain indexed by the first dimension.</summary>
    void WeightNorm(IGpuBuffer direction, IGpuBuffer gain, IGpuBuffer output, int rows, int columns, float epsilon);
    /// <summary>Writes [rows,2] inverse-norm/dot(upstream,v) scratch for the direct weight-norm VJP.</summary>
    void WeightNormStats(IGpuBuffer gradOutput, IGpuBuffer direction, IGpuBuffer stats, int rows, int columns, float epsilon);
    void WeightNormDirectionGradient(IGpuBuffer gradOutput, IGpuBuffer direction, IGpuBuffer gain, IGpuBuffer stats,
        IGpuBuffer gradDirection, int rows, int columns, bool accumulate);
    void WeightNormGainGradient(IGpuBuffer stats, IGpuBuffer gradGain, int rows, bool accumulate);

    void ReduceSumBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int outerSize, int reduceSize);
    void ReduceMaxBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer maxValues, IGpuBuffer gradInput, int outerSize, int reduceSize);
    void ReduceVarianceBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer means, IGpuBuffer gradInput, int outerSize, int reduceSize);
    void ReduceLogVariance(IGpuBuffer input, IGpuBuffer output, int outerSize, int reduceSize);
    void ReduceLogVarianceBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer means, IGpuBuffer variances, IGpuBuffer gradInput, int outerSize, int reduceSize);

    // =====================================================================
    // Fused Broadcast / Scalar Kernels
    // =====================================================================
    /// <summary>Computes <c>output[i, j] = a[i] + b[i, j]</c> for vector <paramref name="a"/> of length <paramref name="outerSize"/> and matrix <paramref name="b"/> of shape <c>[outerSize, innerSize]</c>.</summary>
    void BroadcastAddFirst(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);
    /// <summary>Computes <c>output[i, j] = a[i] * b[i, j]</c> for vector <paramref name="a"/> of length <paramref name="outerSize"/> and matrix <paramref name="b"/> of shape <c>[outerSize, innerSize]</c>.</summary>
    void BroadcastMulFirst(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize);
    void DivScalar(IGpuBuffer input, IGpuBuffer output, float scalar, int size);
    void RsqrtKernel(IGpuBuffer input, IGpuBuffer output, int size);
    void SinCosKernel(IGpuBuffer input, IGpuBuffer sinOutput, IGpuBuffer cosOutput, int size);

    // =====================================================================
    // Fused Gated Activation Kernels
    // =====================================================================
    void GluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int outerSize, int halfDim);
    void GeGluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int outerSize, int halfDim);
    void ReGluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int outerSize, int halfDim);
    void SwiGluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int outerSize, int halfDim);
    void ReluDerivative(IGpuBuffer input, IGpuBuffer output, int size);
    void SigmoidDerivative(IGpuBuffer sigmoidOutput, IGpuBuffer output, int size);
    void TanhDerivative(IGpuBuffer tanhOutput, IGpuBuffer output, int size);

    // =====================================================================
    // Fused Shape / Layout Kernels
    // =====================================================================
    void ConcatAxis(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int aInnerSize, int bInnerSize);
    void SliceLastAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int inputInnerSize, int start, int sliceSize);
    void SetSliceLastAxis(IGpuBuffer output, IGpuBuffer values, int outerSize, int outputInnerSize, int start, int sliceSize);

    /// <summary>
    /// Slices a tensor along any axis by selecting a single index.
    /// </summary>
    void SliceAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int stride, int index);

    /// <summary>
    /// Sets a slice of a tensor along any axis. Inverse of SliceAxis.
    /// </summary>
    void SetSliceAxis(IGpuBuffer output, IGpuBuffer values, int outerSize, int axisSize, int stride, int index);
    void Stack2(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);
    void Pad2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int outH, int outW, int padTop, int padLeft, float padValue);
    void Pad2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int inH, int inW, int outH, int outW, int padTop, int padLeft);
    void TileLastAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize, int repeats);
    void RepeatElements(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize, int repeats);
    void PixelShuffle(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int scale);
    void PixelShuffleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int inH, int inW, int scale);
    void Crop2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int outH, int outW, int offsetH, int offsetW);
    void Crop2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int inH, int inW, int outH, int outW, int offsetH, int offsetW);
    void LinspaceKernel(IGpuBuffer output, float start, float step, int size);
    void DiagKernel(IGpuBuffer input, IGpuBuffer output, int n);
    void ExtractDiagKernel(IGpuBuffer input, IGpuBuffer output, int n, int cols);
    void TriangularMask(IGpuBuffer output, int rows, int cols, int diagonal, float maskValue);
    void IndexSelect(IGpuBuffer input, IGpuBuffer indices, IGpuBuffer output, int numIndices, int innerSize);

    // =====================================================================
    // Fused Loss Forward Kernels
    // =====================================================================
    void CrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numClasses);
    void MseLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures);
    void DropoutMask(IGpuBuffer mask, int size, float keepProb, ulong seed);
    void GaussianNoise(IGpuBuffer output, int size, float mean, float stdDev, ulong seed);

    // =====================================================================
    // Fused Softmax Variant + Distance Kernels
    // =====================================================================
    void LogSoftmax(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize);
    void GumbelSoftmax(IGpuBuffer logits, IGpuBuffer output, int outerSize, int innerSize, float temperature, ulong seed);
    void Sparsemax(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize);
    void TaylorSoftmax(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize);
    void SphericalSoftmax(IGpuBuffer input, IGpuBuffer output, int outerSize, int innerSize);
    void BatchOuterProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int batchSize, int M, int N);
    void CosineSimilarity(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int batchSize, int dim);
    void PairwiseDistance(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int M, int N, int dim);
    void PairwiseDistanceSquared(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int M, int N, int dim);
}

/// <summary>
/// Cross-backend pixel-shuffle capability. Kept separate from batch execution because pixel
/// shuffle is a layout transform available on every native backend, including OpenCL and Metal.
/// </summary>
public interface IPixelShuffleBackend
{
    void PixelShuffle(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int inH, int inW, int scale);
    void PixelShuffleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels, int inH, int inW, int scale);
}

/// <summary>
/// Handle to a GPU memory buffer.
/// </summary>
public interface IGpuBuffer : IDisposable
{
    /// <summary>
    /// Gets the number of elements in the buffer.
    /// For standard buffers allocated via AllocateBuffer(), this represents float elements.
    /// For mixed-precision FP16 buffers, this still represents the element count (not bytes),
    /// but each element is 2 bytes instead of 4.
    /// </summary>
    /// <remarks>
    /// When using ConvertToFp16/ConvertToFp32, the 'size' parameter is always the element count.
    /// The caller must ensure buffer allocation accounts for the correct byte size:
    /// - FP32 (float): size * 4 bytes
    /// - FP16 (half): size * 2 bytes
    /// </remarks>
    int Size { get; }

    /// <summary>
    /// Gets the total size in bytes.
    /// For standard float buffers: Size * 4.
    /// For FP16 buffers: Size * 2.
    /// </summary>
    long SizeInBytes { get; }

    /// <summary>
    /// Gets the element type the buffer holds. <see cref="Size"/> counts elements of this type;
    /// <see cref="GpuElementType.Unspecified"/> marks raw bytes whose reader decides the interpretation.
    /// </summary>
    GpuElementType ElementType { get; }

    /// <summary>
    /// Gets the native handle (IntPtr to OpenCL cl_mem or CUDA CUdeviceptr).
    /// </summary>
    IntPtr Handle { get; }
}
