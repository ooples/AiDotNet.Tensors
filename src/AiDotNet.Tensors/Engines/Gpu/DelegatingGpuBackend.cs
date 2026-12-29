using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Engines.Gpu;

/// <summary>
/// Base class that delegates all IDirectGpuBackend calls to an inner backend.
/// Subclasses can override specific methods to add behavior (e.g., recording, profiling).
/// </summary>
/// <remarks>
/// This implements the Decorator pattern, allowing transparent interception of GPU operations
/// without modifying the underlying backend implementations.
/// </remarks>
public class DelegatingGpuBackend : IDirectGpuBackend, IIndexConversionBackend, DirectGpu.IGatedDeltaRuleForwardBackend
{
    /// <summary>
    /// The inner backend that performs actual GPU operations.
    /// </summary>
    protected readonly IDirectGpuBackend Inner;

    /// <summary>
    /// The wrapped backend, for engine caches that must key and release device buffers on the physical backend rather
    /// than on a short-lived wrapper such as a <see cref="DeferredScope"/>'s recording backend.
    /// </summary>
    internal IDirectGpuBackend InnerBackend => Inner;

    /// <summary>
    /// Creates a new delegating backend wrapper.
    /// </summary>
    /// <param name="inner">The backend to delegate to.</param>
    public DelegatingGpuBackend(IDirectGpuBackend inner)
    {
        Inner = inner ?? throw new ArgumentNullException(nameof(inner));
    }

    #region Properties

    /// <inheritdoc/>
    public virtual bool IsAvailable => Inner.IsAvailable;

    /// <inheritdoc/>
    public virtual IGpuMixedPrecisionConvBackend? MixedPrecisionConv => Inner.MixedPrecisionConv;

    /// <inheritdoc/>
    public virtual string BackendName => Inner.BackendName;
    public virtual TensorDevice DeviceType => Inner.DeviceType;

    /// <inheritdoc/>
    public virtual string DeviceName => Inner.DeviceName;

    /// <inheritdoc/>
    public virtual string DeviceVendor => Inner.DeviceVendor;

    /// <inheritdoc/>
    public virtual int ComputeUnits => Inner.ComputeUnits;

    /// <inheritdoc/>
    public virtual long GlobalMemoryBytes => Inner.GlobalMemoryBytes;

    /// <inheritdoc/>
    public virtual long LocalMemoryBytes => Inner.LocalMemoryBytes;

    /// <inheritdoc/>
    public virtual long MaxBufferAllocBytes => Inner.MaxBufferAllocBytes;

    /// <inheritdoc/>
    public virtual double TheoreticalGflops => Inner.TheoreticalGflops;

    #endregion

    #region Memory Management

    /// <inheritdoc/>
    public virtual IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data) => Inner.AllocateBuffer(data);

    /// <inheritdoc/>
    public virtual IGpuBuffer AllocateBuffer(int size) => Inner.AllocateBuffer(size);

    /// <inheritdoc/>
    public virtual bool SupportsElementType(AiDotNet.Tensors.Engines.DirectGpu.GpuElementType type) => Inner.SupportsElementType(type);

    /// <inheritdoc/>
    public virtual IGpuBuffer AllocateBuffer(int size, AiDotNet.Tensors.Engines.DirectGpu.GpuElementType type) => Inner.AllocateBuffer(size, type);

    /// <inheritdoc/>
    public virtual float[] DownloadBuffer(IGpuBuffer buffer) => Inner.DownloadBuffer(buffer);

    /// <inheritdoc/>
    public virtual void DownloadBuffer(IGpuBuffer buffer, float[] destination) => Inner.DownloadBuffer(buffer, destination);

    /// <inheritdoc/>
    public virtual byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount) => Inner.DownloadByteBuffer(buffer, byteCount);

    /// <inheritdoc/>
    public virtual void UploadByteBuffer(IGpuBuffer buffer, byte[] data) => Inner.UploadByteBuffer(buffer, data);

    #endregion

    #region GEMM Operations

    /// <inheritdoc/>
    public virtual void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        => Inner.Gemm(A, B, C, M, N, K, alpha, beta);

    /// <inheritdoc/>
    public virtual IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
        => Inner.MatMul(A, B, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer PagedAttentionDecode(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int seqLen, float scale)
        => Inner.PagedAttentionDecode(q, kcache, vcache, blockTable, heads, headDim, blockSize, seqLen, scale);

    /// <inheritdoc/>
    public virtual IGpuBuffer PagedAttentionPrefill(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int numQueries, int startPos, float scale)
        => Inner.PagedAttentionPrefill(q, kcache, vcache, blockTable, heads, headDim, blockSize, numQueries, startPos, scale);

    /// <inheritdoc/>
    public virtual IGpuBuffer PagedAttentionDecodeGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int seqLen, float scale)
        => Inner.PagedAttentionDecodeGqa(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, seqLen, scale);

    /// <inheritdoc/>
    public virtual IGpuBuffer PagedAttentionPrefillGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int numQueries, int startPos, float scale)
        => Inner.PagedAttentionPrefillGqa(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, numQueries, startPos, scale);

    /// <inheritdoc/>
    public virtual void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        => Inner.MatMulTransposed(A, B, C, M, N, K, alpha, beta);

    /// <inheritdoc/>
    public virtual bool ArgMaxIndicesAreBitReinterpreted => Inner.ArgMaxIndicesAreBitReinterpreted;

    /// <inheritdoc/>
    public virtual void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1.0f, float beta = 0.0f)
        => Inner.BatchedGemm(A, B, C, M, N, K, batchCount, alpha, beta);

    #endregion

    #region Fused Operations

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBiasRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.GemmBiasRelu(A, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBiasGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.GemmBiasGelu(A, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBiasSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.GemmBiasSigmoid(A, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBiasTanh(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.GemmBiasTanh(A, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBias(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.GemmBias(A, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBiasSwish(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.GemmBiasSwish(A, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual IGpuBuffer GemmBiasLeakyRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, float alpha = 0.01f)
        => Inner.GemmBiasLeakyRelu(A, B, bias, M, N, K, alpha);

    #endregion

    #region Broadcast Operations

    /// <inheritdoc/>
    public virtual void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N)
        => Inner.BiasAdd(A, bias, C, M, N);

    public virtual void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize)
        => Inner.Conv2DBiasAdd(output, bias, batch, channels, spatialSize);

    #endregion

    #region Element-wise Operations

    /// <inheritdoc/>
    public virtual void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Add(A, B, C, size);
    public virtual void AddRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.AddRelu(A, B, C, size);
    public virtual void AddSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.AddSigmoid(A, B, C, size);
    public virtual void AddGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.AddGelu(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Subtract(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Multiply(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Divide(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Min(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Max(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size) => Inner.Scale(A, B, scalar, size);

    /// <inheritdoc/>
    public virtual void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count) => Inner.StridedGather(src, dst, offset, stride, count);

    /// <inheritdoc/>
    public virtual void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count) => Inner.StridedScatter(src, dst, offset, stride, count);

    /// <inheritdoc/>
    public virtual void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size) => Inner.Power(A, B, exponent, size);

    /// <inheritdoc/>
    public virtual void Abs(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Abs(A, B, size);

    /// <inheritdoc/>
    public virtual void Exp(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Exp(A, B, size);

    /// <inheritdoc/>
    public virtual void Exp2(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Exp2(A, B, size);

    /// <inheritdoc/>
    public virtual void Exp10(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Exp10(A, B, size);

    /// <inheritdoc/>
    public virtual void ExpM1(IGpuBuffer A, IGpuBuffer B, int size) => Inner.ExpM1(A, B, size);

    /// <inheritdoc/>
    public virtual void Log(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Log(A, B, size);

    /// <inheritdoc/>
    public virtual void Log2(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Log2(A, B, size);

    /// <inheritdoc/>
    public virtual void Log1P(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Log1P(A, B, size);

    /// <inheritdoc/>
    public virtual void Sqrt(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Sqrt(A, B, size);

    /// <inheritdoc/>
    public virtual void Sign(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Sign(A, B, size);

    /// <inheritdoc/>
    public virtual void Relu(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Relu(A, B, size);

    /// <inheritdoc/>
    public virtual void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Sigmoid(A, B, size);

    /// <inheritdoc/>
    public virtual void Tanh(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Tanh(A, B, size);

    /// <inheritdoc/>
    public virtual void Gelu(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Gelu(A, B, size);

    /// <inheritdoc/>
    public virtual void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features) => Inner.Softmax(A, B, batchSize, features);

    /// <inheritdoc/>
    public virtual void Squash(IGpuBuffer input, IGpuBuffer output, int numCapsules, int capsuleDim, float epsilon)
        => Inner.Squash(input, output, numCapsules, capsuleDim, epsilon);

    /// <inheritdoc/>
    public virtual void SquashBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int numCapsules, int capsuleDim, float epsilon)
        => Inner.SquashBackward(gradOutput, input, gradInput, numCapsules, capsuleDim, epsilon);

    /// <inheritdoc/>
    public virtual void CapsulePredictions(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int outputCapsules, int outputDim)
        => Inner.CapsulePredictions(input, weights, output, batchSize, inputCapsules, inputDim, outputCapsules, outputDim);

    /// <inheritdoc/>
    public virtual void CapsuleTransform(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int numCapsules, int capsuleDim)
        => Inner.CapsuleTransform(input, weights, output, batchSize, inputCapsules, inputDim, numCapsules, capsuleDim);

    /// <inheritdoc/>
    public virtual void CapsuleWeightedSum(IGpuBuffer coupling, IGpuBuffer predictions, IGpuBuffer output,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
        => Inner.CapsuleWeightedSum(coupling, predictions, output, batchSize, inputCapsules, outputCapsules, capsuleDim);

    /// <inheritdoc/>
    public virtual void CapsuleAgreement(IGpuBuffer predictions, IGpuBuffer output, IGpuBuffer agreement,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
        => Inner.CapsuleAgreement(predictions, output, agreement, batchSize, inputCapsules, outputCapsules, capsuleDim);

    /// <inheritdoc/>
    public virtual void TileBatch(IGpuBuffer input, IGpuBuffer output, int repeats, int innerSize)
        => Inner.TileBatch(input, output, repeats, innerSize);

    /// <inheritdoc/>
    public virtual void TileAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int repeats)
        => Inner.TileAxis(input, output, outerSize, axisSize, innerSize, repeats);

    #endregion

    #region Trigonometric Operations

    /// <inheritdoc/>
    public virtual void Sin(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Sin(A, B, size);

    /// <inheritdoc/>
    public virtual void Cos(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Cos(A, B, size);

    /// <inheritdoc/>
    public virtual void Tan(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Tan(A, B, size);

    /// <inheritdoc/>
    public virtual void Asin(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Asin(A, B, size);

    /// <inheritdoc/>
    public virtual void Acos(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Acos(A, B, size);

    /// <inheritdoc/>
    public virtual void Atan(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Atan(A, B, size);

    #endregion

    #region Hyperbolic Operations

    /// <inheritdoc/>
    public virtual void Sinh(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Sinh(A, B, size);

    /// <inheritdoc/>
    public virtual void Cosh(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Cosh(A, B, size);

    /// <inheritdoc/>
    public virtual void Asinh(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Asinh(A, B, size);

    /// <inheritdoc/>
    public virtual void Acosh(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Acosh(A, B, size);

    /// <inheritdoc/>
    public virtual void Atanh(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Atanh(A, B, size);

    #endregion

    #region Additional Unary Operations

    /// <inheritdoc/>
    public virtual void Reciprocal(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Reciprocal(A, B, size);

    /// <inheritdoc/>
    public virtual void Cbrt(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Cbrt(A, B, size);

    /// <inheritdoc/>
    public virtual void Log10(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Log10(A, B, size);

    /// <inheritdoc/>
    public virtual void Negate(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Negate(A, B, size);

    /// <inheritdoc/>
    public virtual void Floor(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Floor(A, B, size);

    /// <inheritdoc/>
    public virtual void Ceiling(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Ceiling(A, B, size);

    /// <inheritdoc/>
    public virtual void Round(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Round(A, B, size);

    /// <inheritdoc/>
    public virtual void Truncate(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Truncate(A, B, size);

    #endregion

    #region Sparse Operations

    /// <inheritdoc/>
    public virtual void Enforce2x4Sparsity(IGpuBuffer denseInput, IGpuBuffer sparseValues, IGpuBuffer sparseIndices, int M, int K)
        => Inner.Enforce2x4Sparsity(denseInput, sparseValues, sparseIndices, M, K);

    /// <inheritdoc/>
    public virtual void Decompress2x4Sparse(IGpuBuffer sparseValues, IGpuBuffer sparseIndices, IGpuBuffer denseOutput, int M, int K)
        => Inner.Decompress2x4Sparse(sparseValues, sparseIndices, denseOutput, M, K);

    /// <inheritdoc/>
    public virtual void SparseGemm(IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        => Inner.SparseGemm(sparseAValues, sparseAIndices, B, C, M, N, K, alpha, beta);

    /// <inheritdoc/>
    public virtual IGpuBuffer SparseGemmBiasRelu(IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => Inner.SparseGemmBiasRelu(sparseAValues, sparseAIndices, B, bias, M, N, K);

    /// <inheritdoc/>
    public virtual void CsrSpMM(IGpuBuffer csrValues, IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers, IGpuBuffer denseB, IGpuBuffer output, int M, int K, int N, int nnz)
        => Inner.CsrSpMM(csrValues, csrColIndices, csrRowPointers, denseB, output, M, K, N, nnz);

    /// <inheritdoc/>
    public virtual void CsrSpMMBias(IGpuBuffer csrValues, IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers, IGpuBuffer denseB, IGpuBuffer bias, IGpuBuffer output, int M, int K, int N, int nnz)
        => Inner.CsrSpMMBias(csrValues, csrColIndices, csrRowPointers, denseB, bias, output, M, K, N, nnz);

    /// <inheritdoc/>
    public virtual void ScatterAddEdges(IGpuBuffer input, IGpuBuffer sourceIndices, IGpuBuffer targetIndices, IGpuBuffer? edgeValues, IGpuBuffer output, int numNodes, int numEdges, int features)
        => Inner.ScatterAddEdges(input, sourceIndices, targetIndices, edgeValues, output, numNodes, numEdges, features);

    /// <inheritdoc/>
    public virtual IGpuBuffer AllocateByteBuffer(int size) => Inner.AllocateByteBuffer(size);

    /// <inheritdoc/>
    public virtual void CsrSegmentedMax(IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer input, IGpuBuffer output, int M, int K, int N)
        => Inner.CsrSegmentedMax(csrColIndices, csrRowPointers, input, output, M, K, N);

    /// <inheritdoc/>
    public virtual void CsrSegmentedMin(IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer input, IGpuBuffer output, int M, int K, int N)
        => Inner.CsrSegmentedMin(csrColIndices, csrRowPointers, input, output, M, K, N);

    /// <inheritdoc/>
    public virtual void CsrSegmentedStdDev(IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer input, IGpuBuffer output, int M, int K, int N, float epsilon = 1e-8f)
        => Inner.CsrSegmentedStdDev(csrColIndices, csrRowPointers, input, output, M, K, N, epsilon);

    #endregion

    #region Reduction Operations

    /// <inheritdoc/>
    public virtual float Sum(IGpuBuffer A, int size) => Inner.Sum(A, size);

    /// <inheritdoc/>
    public virtual float Max(IGpuBuffer A, int size) => Inner.Max(A, size);

    /// <inheritdoc/>
    public virtual float Min(IGpuBuffer A, int size) => Inner.Min(A, size);

    /// <inheritdoc/>
    public virtual void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
        => Inner.SumAxis(A, B, outerSize, reduceSize);

    #endregion

    #region Synchronization

    /// <inheritdoc/>
    public virtual void Synchronize() => Inner.Synchronize();

    #endregion

    #region Convolution Operations

    /// <inheritdoc/>
    public virtual void Conv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW)
        => Inner.Conv2D(input, kernel, output, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);

    /// <inheritdoc/>
    public virtual void Conv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW)
        => Inner.Conv2DBackwardInput(gradOutput, kernel, gradInput, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);

    /// <inheritdoc/>
    public virtual void Conv2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW)
        => Inner.Conv2DBackwardKernel(input, gradOutput, gradKernel, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);

    /// <inheritdoc/>
    public virtual void Conv3D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inDepth, int inHeight, int inWidth,
        int outChannels, int outDepth, int outHeight, int outWidth,
        int kernelD, int kernelH, int kernelW,
        int strideD, int strideH, int strideW,
        int padD, int padH, int padW,
        int dilationD, int dilationH, int dilationW)
        => Inner.Conv3D(input, kernel, output, batch, inChannels, inDepth, inHeight, inWidth,
            outChannels, outDepth, outHeight, outWidth, kernelD, kernelH, kernelW,
            strideD, strideH, strideW, padD, padH, padW, dilationD, dilationH, dilationW);

    /// <inheritdoc/>
    public virtual void Conv1D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation)
        => Inner.Conv1D(input, kernel, output, batch, inChannels, inLength,
            outChannels, outLength, kernelLength, stride, padding, dilation);

    /// <inheritdoc/>
    public virtual void Conv1DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation)
        => Inner.Conv1DBackwardInput(gradOutput, kernel, gradInput, batch, inChannels, inLength,
            outChannels, outLength, kernelLength, stride, padding, dilation);

    /// <inheritdoc/>
    public virtual void Conv1DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation)
        => Inner.Conv1DBackwardKernel(input, gradOutput, gradKernel, batch, inChannels, inLength,
            outChannels, outLength, kernelLength, stride, padding, dilation);

    /// <inheritdoc/>
    public virtual void Unfold(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int height, int width,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
        => Inner.Unfold(input, output, batch, channels, height, width,
            kernelH, kernelW, strideH, strideW, padH, padW);

    /// <inheritdoc/>
    public virtual void Fold(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int outputH, int outputW,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
        => Inner.Fold(input, output, batch, channels, outputH, outputW,
            kernelH, kernelW, strideH, strideW, padH, padW);

    /// <inheritdoc/>
    public virtual void DepthwiseConv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW)
        => Inner.DepthwiseConv2D(input, kernel, output, batch, channels, inHeight, inWidth,
            outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW);

    /// <inheritdoc/>
    public virtual void ConvTranspose2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW)
        => Inner.ConvTranspose2D(input, kernel, output, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, outputPadH, outputPadW);

    /// <inheritdoc/>
    public virtual void ConvTranspose2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW)
        => Inner.ConvTranspose2DBackwardInput(gradOutput, kernel, gradInput, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, outputPadH, outputPadW);

    /// <inheritdoc/>
    public virtual void ConvTranspose2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW)
        => Inner.ConvTranspose2DBackwardKernel(input, gradOutput, gradKernel, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, outputPadH, outputPadW);

    /// <inheritdoc/>
    public virtual void LocallyConnectedConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW)
        => Inner.LocallyConnectedConv2D(input, weights, bias, output, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW);

    /// <inheritdoc/>
    public virtual void LocallyConnectedConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW)
        => Inner.LocallyConnectedConv2DBackwardInput(gradOutput, weights, gradInput, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW);

    /// <inheritdoc/>
    public virtual void LocallyConnectedConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW)
        => Inner.LocallyConnectedConv2DBackwardWeights(gradOutput, input, gradWeights, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW);

    /// <inheritdoc/>
    public virtual void LocallyConnectedConv2DBackwardBias(IGpuBuffer gradOutput, IGpuBuffer gradBias,
        int batch, int outChannels, int outHeight, int outWidth)
        => Inner.LocallyConnectedConv2DBackwardBias(gradOutput, gradBias, batch, outChannels, outHeight, outWidth);

    /// <inheritdoc/>
    public virtual void DeformableConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => Inner.DeformableConv2D(input, weights, offsets, mask, output, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW,
            dilationH, dilationW, groups, deformGroups);

    /// <inheritdoc/>
    public virtual void DeformableConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => Inner.DeformableConv2DBackwardInput(gradOutput, weights, offsets, mask, gradInput, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW,
            dilationH, dilationW, groups, deformGroups);

    /// <inheritdoc/>
    public virtual void DeformableConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => Inner.DeformableConv2DBackwardWeights(gradOutput, input, offsets, mask, gradWeights, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW,
            dilationH, dilationW, groups, deformGroups);

    /// <inheritdoc/>
    public virtual void DeformableConv2DBackwardOffset(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradOffsets,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => Inner.DeformableConv2DBackwardOffset(gradOutput, input, weights, offsets, mask, gradOffsets, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW,
            dilationH, dilationW, groups, deformGroups);

    /// <inheritdoc/>
    public virtual void DeformableConv2DBackwardMask(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer gradMask,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => Inner.DeformableConv2DBackwardMask(gradOutput, input, weights, offsets, gradMask, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW,
            dilationH, dilationW, groups, deformGroups);

    #endregion

    #region Pooling Operations

    /// <inheritdoc/>
    public virtual void MaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW)
        => Inner.MaxPool2D(input, output, indices, batch, channels, inHeight, inWidth,
            outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW);

    /// <inheritdoc/>
    public virtual void MaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW)
        => Inner.MaxPool2DBackward(gradOutput, indices, gradInput, batch, channels, inHeight, inWidth,
            outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW);

    /// <inheritdoc/>
    public virtual void AvgPool2D(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        bool countIncludePad)
        => Inner.AvgPool2D(input, output, batch, channels, inHeight, inWidth,
            outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, countIncludePad);

    /// <inheritdoc/>
    public virtual void AvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        bool countIncludePad)
        => Inner.AvgPool2DBackward(gradOutput, gradInput, batch, channels, inHeight, inWidth,
            outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, countIncludePad);

    /// <inheritdoc/>
    public virtual void GlobalAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width)
        => Inner.GlobalAvgPool2D(input, output, batch, channels, height, width);

    /// <inheritdoc/>
    public virtual void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width)
        => Inner.GlobalMaxPool2D(input, output, batch, channels, height, width);

    /// <inheritdoc/>
    public virtual void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer indices, int batch, int channels, int height, int width)
        => Inner.GlobalMaxPool2D(input, output, indices, batch, channels, height, width);

    /// <inheritdoc/>
    public virtual void GlobalAvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int height, int width)
        => Inner.GlobalAvgPool2DBackward(gradOutput, gradInput, batch, channels, height, width);

    /// <inheritdoc/>
    public virtual void GlobalMaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput, int batch, int channels, int height, int width)
        => Inner.GlobalMaxPool2DBackward(gradOutput, indices, gradInput, batch, channels, height, width);

    /// <inheritdoc/>
    public virtual void AdaptiveAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
        => Inner.AdaptiveAvgPool2D(input, output, batch, channels, inHeight, inWidth, outHeight, outWidth);

    /// <inheritdoc/>
    public virtual void MaxPool3D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int outDepth, int outHeight, int outWidth,
        int kernelD, int kernelH, int kernelW,
        int strideD, int strideH, int strideW)
        => Inner.MaxPool3D(input, output, indices, batch, channels, inDepth, inHeight, inWidth,
            outDepth, outHeight, outWidth, kernelD, kernelH, kernelW, strideD, strideH, strideW);

    /// <inheritdoc/>
    public virtual void MaxPool3DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int outDepth, int outHeight, int outWidth)
        => Inner.MaxPool3DBackward(gradOutput, indices, gradInput, batch, channels,
            inDepth, inHeight, inWidth, outDepth, outHeight, outWidth);

    /// <inheritdoc/>
    public virtual void NearestNeighborUpsample3D(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int scaleD, int scaleH, int scaleW)
        => Inner.NearestNeighborUpsample3D(input, output, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW);

    /// <inheritdoc/>
    public virtual void NearestNeighborUpsample3DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int scaleD, int scaleH, int scaleW)
        => Inner.NearestNeighborUpsample3DBackward(gradOutput, gradInput, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW);

    #endregion

    #region Spatial Transformer Operations

    /// <inheritdoc/>
    public virtual void AffineGrid(IGpuBuffer theta, IGpuBuffer grid, int batch, int outputHeight, int outputWidth)
        => Inner.AffineGrid(theta, grid, batch, outputHeight, outputWidth);

    /// <inheritdoc/>
    public virtual void GridSample(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
        int paddingMode = 0, bool alignCorners = false)
        => Inner.GridSample(input, grid, output, batch, channels, inHeight, inWidth, outHeight, outWidth, paddingMode, alignCorners);

    /// <inheritdoc/>
    public virtual void GridSampleBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid,
        IGpuBuffer gradInput, IGpuBuffer gradGrid,
        int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
        int paddingMode = 0, bool alignCorners = false)
        => Inner.GridSampleBackward(gradOutput, input, grid, gradInput, gradGrid, batch, channels, inHeight, inWidth, outHeight, outWidth, paddingMode, alignCorners);

    #endregion

    #region Normalization Operations

    /// <inheritdoc/>
    public virtual void BatchNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        int batch, int channels, int spatialSize, float epsilon, float momentum, bool training)
        => Inner.BatchNorm(input, output, gamma, beta, runningMean, runningVar, saveMean, saveInvVar,
            batch, channels, spatialSize, epsilon, momentum, training);

    /// <inheritdoc/>
    public virtual bool TryFusedBatchNormActivation(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        int batch, int channels, int spatialSize, float epsilon, float momentum, bool training,
        FusedActivationType activation)
        => Inner.TryFusedBatchNormActivation(input, output, gamma, beta, runningMean, runningVar, saveMean, saveInvVar,
            batch, channels, spatialSize, epsilon, momentum, training, activation);

    /// <inheritdoc/>
    public virtual void BatchNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batch, int channels, int spatialSize, float epsilon)
        => Inner.BatchNormBackward(gradOutput, input, gamma, saveMean, saveInvVar, gradInput, gradGamma, gradBeta,
            batch, channels, spatialSize, epsilon);

    /// <inheritdoc/>
    public virtual void LayerNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batchSize, int normalizedSize, float epsilon)
        => Inner.LayerNorm(input, output, gamma, beta, saveMean, saveInvVar, batchSize, normalizedSize, epsilon);

    /// <inheritdoc/>
    public virtual void LayerNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batchSize, int normalizedSize, float epsilon)
        => Inner.LayerNormBackward(gradOutput, input, gamma, saveMean, saveInvVar, gradInput, gradGamma, gradBeta,
            batchSize, normalizedSize, epsilon);

    /// <inheritdoc/>
    public virtual void GroupNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int numGroups, int channels, int spatialSize, float epsilon)
        => Inner.GroupNorm(input, output, gamma, beta, saveMean, saveInvVar, batch, numGroups, channels, spatialSize, epsilon);

    /// <inheritdoc/>
    public virtual void InstanceNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int channels, int spatialSize, float epsilon)
        => Inner.InstanceNorm(input, output, gamma, beta, saveMean, saveInvVar, batch, channels, spatialSize, epsilon);

    /// <inheritdoc/>
    public virtual void InstanceNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batch, int channels, int spatialSize, float epsilon)
        => Inner.InstanceNormBackward(gradOutput, input, gamma, saveMean, saveInvVar, gradInput, gradGamma, gradBeta, batch, channels, spatialSize, epsilon);

    /// <inheritdoc/>
    public virtual void RmsNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer saveRms,
        int batchSize, int normalizedSize, float epsilon)
        => Inner.RmsNorm(input, output, gamma, saveRms, batchSize, normalizedSize, epsilon);

    /// <inheritdoc/>
    public virtual void RmsNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer saveRms,
        IGpuBuffer gradInput, IGpuBuffer gradGamma, int batchSize, int normalizedSize, float epsilon)
        => Inner.RmsNormBackward(gradOutput, input, gamma, saveRms, gradInput, gradGamma, batchSize, normalizedSize, epsilon);

    #endregion

    #region Dropout and Regularization

    /// <inheritdoc/>
    public virtual void Dropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer mask, int size, float dropoutRate, ulong seed, bool training)
        => Inner.Dropout(input, output, mask, size, dropoutRate, seed, training);

    /// <inheritdoc/>
    public virtual void DropoutBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size, float dropoutRate)
        => Inner.DropoutBackward(gradOutput, mask, gradInput, size, dropoutRate);

    /// <inheritdoc/>
    public virtual bool TryFusedBiasDropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer bias, IGpuBuffer mask,
        int rows, int cols, float dropoutRate, float scale)
        => Inner.TryFusedBiasDropout(input, output, bias, mask, rows, cols, dropoutRate, scale);

    #endregion

    #region Embedding Operations

    /// <inheritdoc/>
    public virtual void Embedding(IGpuBuffer indices, IGpuBuffer embeddingTable, IGpuBuffer output, int numIndices, int embeddingDim)
        => Inner.Embedding(indices, embeddingTable, output, numIndices, embeddingDim);

    /// <inheritdoc/>
    public virtual void EmbeddingBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradEmbedding, int numIndices, int embeddingDim, int vocabSize)
        => Inner.EmbeddingBackward(gradOutput, indices, gradEmbedding, numIndices, embeddingDim, vocabSize);

    /// <inheritdoc/>
    public virtual IGpuBuffer AllocateIntBuffer(int size) => Inner.AllocateIntBuffer(size);

    /// <inheritdoc/>
    public virtual IGpuBuffer AllocateIntBuffer(int[] data) => Inner.AllocateIntBuffer(data);

    /// <inheritdoc/>
    public virtual void UploadIntBufferInPlace(int[] data, IGpuBuffer buffer) => Inner.UploadIntBufferInPlace(data, buffer);
    public virtual void UploadBufferInPlace([ReadOnlyOperand] float[] data, IGpuBuffer buffer) => Inner.UploadBufferInPlace(data, buffer);

    #endregion

    #region Attention Operations

    /// <inheritdoc/>
    public virtual void ScaledDotProductAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? attentionWeights, IGpuBuffer? mask,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal, float softcap = 0.0f,
        int numKVHeads = 0)
        => Inner.ScaledDotProductAttention(query, key, value, output, attentionWeights, mask,
            batch, numHeads, seqQ, seqK, headDim, scale, isCausal, softcap, numKVHeads);

    /// <inheritdoc/>
    public virtual void RopeInterleaved(IGpuBuffer input, IGpuBuffer cos, IGpuBuffer sin, IGpuBuffer output,
        int rows, int headDim, int seqLen, int startPosition)
        => Inner.RopeInterleaved(input, cos, sin, output, rows, headDim, seqLen, startPosition);

    /// <inheritdoc/>
    public virtual void ScaledDotProductAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer attentionWeights, IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal)
        => Inner.ScaledDotProductAttentionBackward(gradOutput, query, key, value, attentionWeights,
            gradQuery, gradKey, gradValue, batch, numHeads, seqQ, seqK, headDim, scale, isCausal);

    /// <inheritdoc/>
    public virtual void FlashAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? mask, int batch, int numHeads, int seqLen, int headDim, float scale, bool isCausal)
        => Inner.FlashAttention(query, key, value, output, mask, batch, numHeads, seqLen, headDim, scale, isCausal);

    /// <inheritdoc/>
    public virtual void FlashAttentionV2(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer softmaxStats,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
        IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0)
        => Inner.FlashAttentionV2(query, key, value, output, softmaxStats, batch, numHeads, seqQ, seqK, headDim, scale, isCausal, attentionBias, biasBatchStride, dropoutRate, dropoutSeed);

    /// <inheritdoc/>
    public virtual void FlashAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer softmaxStats,
        IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
        IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0)
        => Inner.FlashAttentionBackward(gradOutput, query, key, value, output, softmaxStats,
            gradQuery, gradKey, gradValue, batch, numHeads, seqQ, seqK, headDim, scale, isCausal, attentionBias, biasBatchStride, dropoutRate, dropoutSeed);

    /// <inheritdoc/>
    public virtual void GroupedQueryAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? attentionWeights,
        int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal)
        => Inner.GroupedQueryAttention(query, key, value, output, attentionWeights,
            batch, numQHeads, numKVHeads, seqQ, seqK, headDim, scale, isCausal);

    /// <inheritdoc/>
    public virtual void GroupedQueryAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer attentionWeights,
        IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale,
        int numQueriesPerKV)
        => Inner.GroupedQueryAttentionBackward(gradOutput, query, key, value, attentionWeights,
            gradQuery, gradKey, gradValue, batch, numQHeads, numKVHeads, seqQ, seqK, headDim, scale,
            numQueriesPerKV);

    #endregion

    #region Transpose and Reshape

    /// <inheritdoc/>
    public virtual void Transpose(IGpuBuffer A, IGpuBuffer B, int rows, int cols) => Inner.Transpose(A, B, rows, cols);

    /// <inheritdoc/>
    public virtual void BatchedTranspose(IGpuBuffer A, IGpuBuffer B, int batch, int rows, int cols)
        => Inner.BatchedTranspose(A, B, batch, rows, cols);

    /// <inheritdoc/>
    public virtual void Permute(IGpuBuffer input, IGpuBuffer output, int[] shape, int[] permutation)
        => Inner.Permute(input, output, shape, permutation);

    /// <inheritdoc/>
    public virtual void Copy(IGpuBuffer source, IGpuBuffer destination, int size) => Inner.Copy(source, destination, size);

    /// <inheritdoc/>
    public virtual void Copy(IGpuBuffer source, int sourceOffset, IGpuBuffer destination, int destinationOffset, int length)
        => Inner.Copy(source, sourceOffset, destination, destinationOffset, length);

    /// <inheritdoc/>
    public virtual void Copy2DStrided(IGpuBuffer source, IGpuBuffer destination, int numRows,
        int srcCols, int destTotalCols, int destColOffset)
        => Inner.Copy2DStrided(source, destination, numRows, srcCols, destTotalCols, destColOffset);

    /// <inheritdoc/>
    public virtual void NearestNeighborUpsample(IGpuBuffer input, IGpuBuffer output, int batchChannels, int height, int width, int scaleFactor)
        => Inner.NearestNeighborUpsample(input, output, batchChannels, height, width, scaleFactor);

    /// <inheritdoc/>
    public virtual void NearestNeighborUpsampleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batchChannels, int height, int width, int scaleFactor)
        => Inner.NearestNeighborUpsampleBackward(gradOutput, gradInput, batchChannels, height, width, scaleFactor);

    /// <inheritdoc/>
    public virtual void Fill(IGpuBuffer buffer, float value, int size) => Inner.Fill(buffer, value, size);

    #endregion

    #region Random Number Generation

    /// <inheritdoc/>
    public virtual void GenerateRandomUniform(IGpuBuffer output, int size, float min, float max, ulong seed)
        => Inner.GenerateRandomUniform(output, size, min, max, seed);

    /// <inheritdoc/>
    public virtual void GenerateStatelessDropoutMask(IGpuBuffer output, int size, uint threshold, float scale, uint seed)
        => Inner.GenerateStatelessDropoutMask(output, size, threshold, scale, seed);

    /// <inheritdoc/>
    public virtual void GenerateRandomNormal(IGpuBuffer output, int size, float mean, float stdDev, ulong seed)
        => Inner.GenerateRandomNormal(output, size, mean, stdDev, seed);

    /// <inheritdoc/>
    public virtual void GenerateSecureRandomUniform(IGpuBuffer output, int size, float min, float max)
        => Inner.GenerateSecureRandomUniform(output, size, min, max);

    #endregion

    #region Specialized Layer Operations

    /// <inheritdoc/>
    public virtual void RbfForward(IGpuBuffer input, IGpuBuffer centers, IGpuBuffer epsilons, IGpuBuffer output, int batchSize, int numCenters, int inputDim)
        => Inner.RbfForward(input, centers, epsilons, output, batchSize, numCenters, inputDim);

    /// <inheritdoc/>
    public virtual void StdpUpdate(IGpuBuffer weights, IGpuBuffer preTrace, IGpuBuffer postTrace, IGpuBuffer preSpike, IGpuBuffer postSpike,
        float ltpRate, float ltdRate, float homeostasisRate, float minWeight, float maxWeight, int numPre, int numPost)
        => Inner.StdpUpdate(weights, preTrace, postTrace, preSpike, postSpike, ltpRate, ltdRate, homeostasisRate, minWeight, maxWeight, numPre, numPost);

    /// <inheritdoc/>
    public virtual void UpdateTraces(IGpuBuffer traces, IGpuBuffer spikes, IGpuBuffer input, float decay, float threshold, int size)
        => Inner.UpdateTraces(traces, spikes, input, decay, threshold, size);

    #endregion

    #region Hyperbolic Geometry Operations

    /// <inheritdoc/>
    public virtual void PoincareProject(IGpuBuffer input, IGpuBuffer output, int batchSize, int dim, float curvature, float epsilon = 1e-5f)
        => Inner.PoincareProject(input, output, batchSize, dim, curvature, epsilon);

    /// <inheritdoc/>
    public virtual void MobiusAdd(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature)
        => Inner.MobiusAdd(x, y, output, batchSize, dim, curvature);

    /// <inheritdoc/>
    public virtual void PoincareExpMap(IGpuBuffer basePoint, IGpuBuffer tangentVec, IGpuBuffer output, int batchSize, int dim, float curvature)
        => Inner.PoincareExpMap(basePoint, tangentVec, output, batchSize, dim, curvature);

    /// <inheritdoc/>
    public virtual void PoincareDistance(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature)
        => Inner.PoincareDistance(x, y, output, batchSize, dim, curvature);

    /// <inheritdoc/>
    public virtual void HyperbolicLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon)
        => Inner.HyperbolicLinearForward(input, weights, biases, output, batchSize, inputFeatures, outputFeatures, curvature, epsilon);

    /// <inheritdoc/>
    public virtual void HyperbolicLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
        int batchSize, int inputFeatures, int outputFeatures, float curvature)
        => Inner.HyperbolicLinearBackwardInput(gradOutput, input, weights, gradInput, batchSize, inputFeatures, outputFeatures, curvature);

    /// <inheritdoc/>
    public virtual void HyperbolicLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batchSize, int inputFeatures, int outputFeatures, float curvature)
        => Inner.HyperbolicLinearBackwardWeights(gradOutput, input, gradWeights, batchSize, inputFeatures, outputFeatures, curvature);

    /// <inheritdoc/>
    public virtual void HyperbolicLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradBiases,
        int batchSize, int inputFeatures, int outputFeatures, float curvature)
        => Inner.HyperbolicLinearBackwardBiases(gradOutput, input, gradBiases, batchSize, inputFeatures, outputFeatures, curvature);

    #endregion

    #region Octonion Algebra Operations

    /// <inheritdoc/>
    public virtual void OctonionMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count)
        => Inner.OctonionMultiply(a, b, output, count);

    /// <inheritdoc/>
    public virtual void OctonionAdd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count)
        => Inner.OctonionAdd(a, b, output, count);

    /// <inheritdoc/>
    public virtual void OctonionLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures)
        => Inner.OctonionLinearForward(input, weights, biases, output, batchSize, inputFeatures, outputFeatures);

    /// <inheritdoc/>
    public virtual void OctonionLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
        int batchSize, int inputFeatures, int outputFeatures)
        => Inner.OctonionLinearBackwardInput(gradOutput, input, weights, gradInput, batchSize, inputFeatures, outputFeatures);

    /// <inheritdoc/>
    public virtual void OctonionLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batchSize, int inputFeatures, int outputFeatures)
        => Inner.OctonionLinearBackwardWeights(gradOutput, input, gradWeights, batchSize, inputFeatures, outputFeatures);

    /// <inheritdoc/>
    public virtual void OctonionLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer gradBiases, int batchSize, int outputFeatures)
        => Inner.OctonionLinearBackwardBiases(gradOutput, gradBiases, batchSize, outputFeatures);

    #endregion

    #region Fused Kernel Operations

    /// <inheritdoc/>
    public virtual void HyperbolicLinearForwardFused(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon)
        => Inner.HyperbolicLinearForwardFused(input, weights, biases, output, batchSize, inputFeatures, outputFeatures, curvature, epsilon);

    /// <inheritdoc/>
    public virtual void OctonionLinearForwardFusedReLU(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures)
        => Inner.OctonionLinearForwardFusedReLU(input, weights, biases, output, batchSize, inputFeatures, outputFeatures);

    #endregion

    #region Complex Tensor Operations

    public virtual void ComplexMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int numPairs)
        => Inner.ComplexMultiply(a, b, output, numPairs);

    public virtual void ComplexConjugate(IGpuBuffer input, IGpuBuffer output, int numPairs)
        => Inner.ComplexConjugate(input, output, numPairs);

    public virtual void ComplexMagnitude(IGpuBuffer input, IGpuBuffer output, int numPairs)
        => Inner.ComplexMagnitude(input, output, numPairs);

    #endregion

    #region Quantum Computing Operations

    /// <inheritdoc/>
    public virtual void QuantumMeasurement(IGpuBuffer realPart, IGpuBuffer imagPart, IGpuBuffer probabilities, int batchSize, int stateSize)
        => Inner.QuantumMeasurement(realPart, imagPart, probabilities, batchSize, stateSize);

    /// <inheritdoc/>
    public virtual void NormalizeProbabilities(IGpuBuffer probabilities, int batchSize, int stateSize)
        => Inner.NormalizeProbabilities(probabilities, batchSize, stateSize);

    /// <inheritdoc/>
    public virtual void ComplexMatVec(IGpuBuffer matReal, IGpuBuffer matImag, IGpuBuffer vecReal, IGpuBuffer vecImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int batchSize, int dim)
        => Inner.ComplexMatVec(matReal, matImag, vecReal, vecImag, outReal, outImag, batchSize, dim);

    /// <inheritdoc/>
    public virtual void QuantumRotation(IGpuBuffer stateReal, IGpuBuffer stateImag, IGpuBuffer outReal, IGpuBuffer outImag,
        IGpuBuffer angles, int numQubits, int batchSize)
        => Inner.QuantumRotation(stateReal, stateImag, outReal, outImag, angles, numQubits, batchSize);

    /// <inheritdoc/>
    public virtual void MeasurementForward(IGpuBuffer input, IGpuBuffer output, int batchSize, int stateSize)
        => Inner.MeasurementForward(input, output, batchSize, stateSize);

    #endregion

    #region Activation Gradients

    /// <inheritdoc/>
    public virtual void ReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.ReluBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void SigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size)
        => Inner.SigmoidBackward(gradOutput, output, gradInput, size);

    /// <inheritdoc/>
    public virtual void TanhBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size)
        => Inner.TanhBackward(gradOutput, output, gradInput, size);

    /// <inheritdoc/>
    public virtual void GeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.GeluBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void SoftmaxBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int batchSize, int features)
        => Inner.SoftmaxBackward(gradOutput, output, gradInput, batchSize, features);

    /// <inheritdoc/>
    public virtual void LeakyRelu(IGpuBuffer A, IGpuBuffer B, float alpha, int size) => Inner.LeakyRelu(A, B, alpha, size);

    /// <inheritdoc/>
    public virtual void LeakyReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, int size)
        => Inner.LeakyReluBackward(gradOutput, input, gradInput, alpha, size);

    /// <inheritdoc/>
    public virtual void Elu(IGpuBuffer A, IGpuBuffer B, float alpha, int size) => Inner.Elu(A, B, alpha, size);

    /// <inheritdoc/>
    public virtual void EluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer output, IGpuBuffer gradInput, float alpha, int size)
        => Inner.EluBackward(gradOutput, input, output, gradInput, alpha, size);

    /// <inheritdoc/>
    public virtual void Swish(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Swish(A, B, size);

    /// <inheritdoc/>
    public virtual void SwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.SwishBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void Silu(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Silu(A, B, size);

    /// <inheritdoc/>
    public virtual void Mish(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Mish(A, B, size);

    /// <inheritdoc/>
    public virtual void Softplus(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Softplus(A, B, size);

    /// <inheritdoc/>
    public virtual void Hardswish(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Hardswish(A, B, size);

    /// <inheritdoc/>
    public virtual void Selu(IGpuBuffer A, IGpuBuffer B, float alpha, float scale, int size) => Inner.Selu(A, B, alpha, scale, size);

    /// <inheritdoc/>
    public virtual void Hardsigmoid(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Hardsigmoid(A, B, size);

    /// <inheritdoc/>
    public virtual void Hardtanh(IGpuBuffer A, IGpuBuffer B, float minVal, float maxVal, int size)
        => Inner.Hardtanh(A, B, minVal, maxVal, size);

    /// <inheritdoc/>
    public virtual void SiluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.SiluBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void MishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.MishBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void SoftplusBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.SoftplusBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void HardswishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.HardswishBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void SeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, float scale, int size)
        => Inner.SeluBackward(gradOutput, input, gradInput, alpha, scale, size);

    /// <inheritdoc/>
    public virtual void HardsigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        => Inner.HardsigmoidBackward(gradOutput, input, gradInput, size);

    /// <inheritdoc/>
    public virtual void HardtanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float minVal, float maxVal, int size)
        => Inner.HardtanhBackward(gradOutput, input, gradInput, minVal, maxVal, size);
    public virtual void Relu6(IGpuBuffer A, IGpuBuffer B, int size) => Inner.Relu6(A, B, size);
    public virtual void Relu6Backward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size) => Inner.Relu6Backward(gradOutput, input, gradInput, size);
    public virtual void PRelu(IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer output, int size, int alphaSize) => Inner.PRelu(input, alpha, output, size, alphaSize);
    public virtual void PReluBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer gradInput, int size, int alphaSize) => Inner.PReluBackwardInput(gradOutput, input, alpha, gradInput, size, alphaSize);
    public virtual void PReluBackwardAlpha(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradAlpha, int size, int alphaSize) => Inner.PReluBackwardAlpha(gradOutput, input, gradAlpha, size, alphaSize);
    public virtual void RRelu(IGpuBuffer input, IGpuBuffer noise, IGpuBuffer output, int size) => Inner.RRelu(input, noise, output, size);
    public virtual void RReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer noise, IGpuBuffer gradInput, int size) => Inner.RReluBackward(gradOutput, input, noise, gradInput, size);
    public virtual void Threshold(IGpuBuffer input, IGpuBuffer output, float threshold, float value, int size) => Inner.Threshold(input, output, threshold, value, size);
    public virtual void SoftShrink(IGpuBuffer input, IGpuBuffer output, float lambda, int size) => Inner.SoftShrink(input, output, lambda, size);
    public virtual void ThresholdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float threshold, int size) => Inner.ThresholdBackward(gradOutput, input, gradInput, threshold, size);
    public virtual void ReciprocalBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size) => Inner.ReciprocalBackward(gradOutput, input, gradInput, size);
    public virtual void VarBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer gradInput, int outerSize, int reduceSize) => Inner.VarBackward(gradOutput, input, mean, gradInput, outerSize, reduceSize);
    public virtual void StdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer std, IGpuBuffer gradInput, int outerSize, int reduceSize) => Inner.StdBackward(gradOutput, input, mean, std, gradInput, outerSize, reduceSize);
    public virtual void MaskedFillBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size) => Inner.MaskedFillBackward(gradOutput, mask, gradInput, size);
    public virtual void WhereBackward(IGpuBuffer gradOutput, IGpuBuffer condition, IGpuBuffer gradX, IGpuBuffer gradY, int size) => Inner.WhereBackward(gradOutput, condition, gradX, gradY, size);
    public virtual void NormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer norm, IGpuBuffer gradInput, int outerSize, int reduceSize) => Inner.NormBackward(gradOutput, input, norm, gradInput, outerSize, reduceSize);
    public virtual void LogSumExpBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer lse, IGpuBuffer gradInput, int outerSize, int reduceSize) => Inner.LogSumExpBackward(gradOutput, input, lse, gradInput, outerSize, reduceSize);
    public virtual void AvgPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride) => Inner.AvgPool1D(input, output, batch, channels, inLength, outLength, kernelSize, stride);
    public virtual void MaxPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride) => Inner.MaxPool1D(input, output, batch, channels, inLength, outLength, kernelSize, stride);
    public virtual void BilinearUpsample2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int outH, int outW) => Inner.BilinearUpsample2D(input, output, batch, channels, inH, inW, outH, outW);
    public virtual void ScatterMean(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, IGpuBuffer counts, int sourceSize, int outputSize, int featureSize) => Inner.ScatterMean(source, indices, output, counts, sourceSize, outputSize, featureSize);
    public virtual void L1Loss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures) => Inner.L1Loss(predictions, targets, loss, batchSize, numFeatures);
    public virtual void HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures, float delta) => Inner.HuberLoss(predictions, targets, loss, batchSize, numFeatures, delta);
    public virtual void BceWithLogitsLoss(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer loss, int size) => Inner.BceWithLogitsLoss(logits, targets, loss, size);
    public virtual void NllLoss(IGpuBuffer logProbs, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numClasses) => Inner.NllLoss(logProbs, targets, loss, batchSize, numClasses);
    public virtual void KlDivLoss(IGpuBuffer input, IGpuBuffer target, IGpuBuffer loss, int size) => Inner.KlDivLoss(input, target, loss, size);
    public virtual void MseLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN) => Inner.MseLossBackward(gradOutput, predictions, targets, gradInput, size, invN);
    public virtual void L1LossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN) => Inner.L1LossBackward(gradOutput, predictions, targets, gradInput, size, invN);
    public virtual void HuberLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN, float delta) => Inner.HuberLossBackward(gradOutput, predictions, targets, gradInput, size, invN, delta);
    public virtual void BceWithLogitsBackward(IGpuBuffer gradOutput, IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN) => Inner.BceWithLogitsBackward(gradOutput, logits, targets, gradInput, size, invN);

    #endregion

    #region Loss Functions

    /// <inheritdoc/>
    public virtual float CrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int batchSize, int numClasses)
        => Inner.CrossEntropyLoss(predictions, targets, batchSize, numClasses);

    /// <inheritdoc/>
    public virtual void CrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int batchSize, int numClasses)
        => Inner.CrossEntropyBackward(predictions, targets, gradInput, batchSize, numClasses);

    /// <inheritdoc/>
    public virtual float BinaryCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.BinaryCrossEntropyLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void BinaryCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.BinaryCrossEntropyBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float MseLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.MseLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void MseBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.MseBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float SmoothL1Loss(IGpuBuffer predictions, IGpuBuffer targets, int size, float beta)
        => Inner.SmoothL1Loss(predictions, targets, size, beta);

    /// <inheritdoc/>
    public virtual void SmoothL1Backward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float beta)
        => Inner.SmoothL1Backward(predictions, targets, gradInput, size, beta);

    /// <inheritdoc/>
    public virtual float TripletLoss(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative, int batchSize, int embeddingDim, float margin)
        => Inner.TripletLoss(anchor, positive, negative, batchSize, embeddingDim, margin);

    /// <inheritdoc/>
    public virtual void TripletLossBackward(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative,
        IGpuBuffer gradAnchor, IGpuBuffer gradPositive, IGpuBuffer gradNegative,
        int batchSize, int embeddingDim, float margin)
        => Inner.TripletLossBackward(anchor, positive, negative, gradAnchor, gradPositive, gradNegative, batchSize, embeddingDim, margin);

    /// <inheritdoc/>
    public virtual float HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float delta)
        => Inner.HuberLoss(predictions, targets, size, delta);

    /// <inheritdoc/>
    public virtual void HuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float delta)
        => Inner.HuberBackward(predictions, targets, gradInput, size, delta);

    /// <inheritdoc/>
    public virtual float FocalLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float alpha, float gamma)
        => Inner.FocalLoss(predictions, targets, size, alpha, gamma);

    /// <inheritdoc/>
    public virtual void FocalBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float alpha, float gamma)
        => Inner.FocalBackward(predictions, targets, gradInput, size, alpha, gamma);

    /// <inheritdoc/>
    public virtual float MaeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.MaeLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void MaeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.MaeBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float LogCoshLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.LogCoshLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void LogCoshBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.LogCoshBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float QuantileLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float quantile)
        => Inner.QuantileLoss(predictions, targets, size, quantile);

    /// <inheritdoc/>
    public virtual void QuantileBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float quantile)
        => Inner.QuantileBackward(predictions, targets, gradInput, size, quantile);

    /// <inheritdoc/>
    public virtual float HingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.HingeLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void HingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.HingeBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float SquaredHingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.SquaredHingeLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void SquaredHingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.SquaredHingeBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float PoissonLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.PoissonLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void PoissonBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.PoissonBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float ExponentialLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.ExponentialLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void ExponentialBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.ExponentialBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float ModifiedHuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.ModifiedHuberLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void ModifiedHuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.ModifiedHuberBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float CategoricalCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        => Inner.CategoricalCrossEntropyLoss(predictions, targets, size);

    /// <inheritdoc/>
    public virtual void CategoricalCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        => Inner.CategoricalCrossEntropyBackward(predictions, targets, gradInput, size);

    /// <inheritdoc/>
    public virtual float CharbonnierLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float epsilon)
        => Inner.CharbonnierLoss(predictions, targets, size, epsilon);

    /// <inheritdoc/>
    public virtual void CharbonnierBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float epsilon)
        => Inner.CharbonnierBackward(predictions, targets, gradInput, size, epsilon);

    /// <inheritdoc/>
    public virtual float ElasticNetLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float l1Weight, float l2Weight)
        => Inner.ElasticNetLoss(predictions, targets, size, l1Weight, l2Weight);

    /// <inheritdoc/>
    public virtual void ElasticNetBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float l1Weight, float l2Weight)
        => Inner.ElasticNetBackward(predictions, targets, gradInput, size, l1Weight, l2Weight);

    /// <inheritdoc/>
    public virtual float ContrastiveLoss(IGpuBuffer output1, IGpuBuffer output2, IGpuBuffer labels, int batchSize, int embeddingDim, float margin)
        => Inner.ContrastiveLoss(output1, output2, labels, batchSize, embeddingDim, margin);

    /// <inheritdoc/>
    public virtual void ContrastiveBackward(IGpuBuffer output1, IGpuBuffer output2, IGpuBuffer labels,
        IGpuBuffer gradOutput1, IGpuBuffer gradOutput2,
        int batchSize, int embeddingDim, float margin)
        => Inner.ContrastiveBackward(output1, output2, labels, gradOutput1, gradOutput2, batchSize, embeddingDim, margin);

    #endregion

    #region Gradient Clipping and Utility

    /// <inheritdoc/>
    public virtual void Clamp(IGpuBuffer A, IGpuBuffer B, float min, float max, int size) => Inner.Clamp(A, B, min, max, size);

    /// <inheritdoc/>
    public virtual float L2Norm(IGpuBuffer A, int size) => Inner.L2Norm(A, size);

    /// <inheritdoc/>
    public virtual void ClipByValue(IGpuBuffer A, IGpuBuffer B, float clipValue, int size)
        => Inner.ClipByValue(A, B, clipValue, size);

    /// <inheritdoc/>
    public virtual void ClipByNorm(IGpuBuffer A, IGpuBuffer B, float maxNorm, int size)
        => Inner.ClipByNorm(A, B, maxNorm, size);

    /// <inheritdoc/>
    public virtual void Fma(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, IGpuBuffer D, int size)
        => Inner.Fma(A, B, C, D, size);

    /// <inheritdoc/>
    public virtual void Lerp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float t, int size)
        => Inner.Lerp(a, b, output, t, size);

    /// <inheritdoc/>
    public virtual void AddScaled(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float scaleA, float scaleB, int size)
        => Inner.AddScaled(a, b, output, scaleA, scaleB, size);

    /// <inheritdoc/>
    public virtual float StdDev(IGpuBuffer input, int size)
        => Inner.StdDev(input, size);

    /// <inheritdoc/>
    public virtual void ScatterAdd(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer destination, int sourceSize, int destSize)
        => Inner.ScatterAdd(source, indices, destination, sourceSize, destSize);

    /// <inheritdoc/>
    public virtual void ScatterAddBackward(IGpuBuffer gradDestination, IGpuBuffer indices, IGpuBuffer gradSource, int numIndices, int featureSize)
        => Inner.ScatterAddBackward(gradDestination, indices, gradSource, numIndices, featureSize);

    /// <inheritdoc/>
    public virtual void Gather(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, int numIndices, int featureSize)
        => Inner.Gather(source, indices, output, numIndices, featureSize);

    #endregion

    #region Comparison Operations

    /// <inheritdoc/>
    public virtual void GreaterThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.GreaterThan(A, B, C, size);

    /// <inheritdoc/>
    public virtual void LessThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.LessThan(A, B, C, size);

    /// <inheritdoc/>
    public virtual void Equal(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => Inner.Equal(A, B, C, size);
    /// <inheritdoc/>
    public virtual void ClassifyFloat(IGpuBuffer A, IGpuBuffer C, int mode, int size) => Inner.ClassifyFloat(A, C, mode, size);
    /// <inheritdoc/>
    public virtual void TakeAlongDim(IGpuBuffer input, IGpuBuffer indices, IGpuBuffer output, int outerSize, int axisOut, int innerSize, int axisIn) => Inner.TakeAlongDim(input, indices, output, outerSize, axisOut, innerSize, axisIn);
    /// <inheritdoc/>
    public virtual void Cross3(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize) => Inner.Cross3(a, b, output, outerSize, innerSize);
    /// <inheritdoc/>
    public virtual void Ldexp(IGpuBuffer input, IGpuBuffer exponents, IGpuBuffer output, int size) => Inner.Ldexp(input, exponents, output, size);
    /// <inheritdoc/>
    public virtual void Kron2D(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int am, int an, int bp, int bq) => Inner.Kron2D(a, b, output, am, an, bp, bq);
    /// <inheritdoc/>
    public virtual void SearchSorted(IGpuBuffer sortedSeq, IGpuBuffer values, IGpuBuffer output, int seqLen, int numValues, int right) => Inner.SearchSorted(sortedSeq, values, output, seqLen, numValues, right);
    /// <inheritdoc/>
    public virtual void NextAfter(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Inner.NextAfter(a, b, output, size);
    /// <inheritdoc/>
    public virtual void IndexWrite(IGpuBuffer output, IGpuBuffer indices, IGpuBuffer source, float fillValue, int mode, int outerSize, int idxAxis, int innerSize, int dstAxis) => Inner.IndexWrite(output, indices, source, fillValue, mode, outerSize, idxAxis, innerSize, dstAxis);
    /// <inheritdoc/>
    public virtual void CDist(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int m, int n, int d, float p) => Inner.CDist(x1, x2, output, m, n, d, p);
    /// <inheritdoc/>
    public virtual void PDist(IGpuBuffer input, IGpuBuffer output, int n, int d, float p) => Inner.PDist(input, output, n, d, p);
    /// <inheritdoc/>
    public virtual void Histc(IGpuBuffer input, IGpuBuffer hist, int n, int bins, float mn, float mx) => Inner.Histc(input, hist, n, bins, mn, mx);
    /// <inheritdoc/>
    public virtual void BitonicStep(IGpuBuffer values, IGpuBuffer indices, int rowLen, int k, int j, int numRows, int descending) => Inner.BitonicStep(values, indices, rowLen, k, j, numRows, descending);
    /// <inheritdoc/>
    public virtual void CopyRows(IGpuBuffer src, IGpuBuffer dst, int srcRowLen, int dstRowLen, int numRows, int copyLen) => Inner.CopyRows(src, dst, srcRowLen, dstRowLen, numRows, copyLen);
    /// <inheritdoc/>
    public virtual void IotaPad(IGpuBuffer idx, int l, int p, int numRows) => Inner.IotaPad(idx, l, p, numRows);
    /// <inheritdoc/>
    public virtual void Int32ToFloat(IGpuBuffer raw, IGpuBuffer output, int n) => IndexConversion.Of(Inner).Int32ToFloat(raw, output, n);
    public virtual void ScatterPositions(IGpuBuffer output, int srcDim, int inner, int n) => IndexConversion.Of(Inner).ScatterPositions(output, srcDim, inner, n);
    /// <inheritdoc/>
    public virtual void Rwkv7Forward(IGpuBuffer r, IGpuBuffer kappa, IGpuBuffer kTilde, IGpuBuffer v, IGpuBuffer decayLogit, IGpuBuffer iclRate, IGpuBuffer output, IGpuBuffer sbuf, int batch, int seqLen, int modelDim, int numHeads, int headDim) => Inner.Rwkv7Forward(r, kappa, kTilde, v, decayLogit, iclRate, output, sbuf, batch, seqLen, modelDim, numHeads, headDim);
    /// <inheritdoc/>
    public virtual void HierarchicalSoftmaxPaths(IGpuBuffer acts, IGpuBuffer output, int rows, int treeDepth, int numClasses) => Inner.HierarchicalSoftmaxPaths(acts, output, rows, treeDepth, numClasses);
    /// <inheritdoc/>
    public virtual void IsIn(IGpuBuffer elements, IGpuBuffer sortedTest, IGpuBuffer mask, int numElements, int testLen) => Inner.IsIn(elements, sortedTest, mask, numElements, testLen);
    /// <inheritdoc/>
    public virtual void CopyBlock2D(IGpuBuffer block, IGpuBuffer output, int blockRows, int blockCols, int totalCols, int rowOff, int colOff) => Inner.CopyBlock2D(block, output, blockRows, blockCols, totalCols, rowOff, colOff);
    /// <inheritdoc/>
    public virtual void Zeta(IGpuBuffer x, IGpuBuffer q, IGpuBuffer output, int size) => Inner.Zeta(x, q, output, size);
    /// <inheritdoc/>
    public virtual void Polygamma(IGpuBuffer x, IGpuBuffer output, int n, int size) => Inner.Polygamma(x, output, n, size);
    /// <inheritdoc/>
    public virtual void ShiftedDiff(IGpuBuffer x, IGpuBuffer mask, int n) => Inner.ShiftedDiff(x, mask, n);
    /// <inheritdoc/>
    public virtual void ReflectPad1d(IGpuBuffer input, IGpuBuffer output, int batch, int l, int lp, int pad) => Inner.ReflectPad1d(input, output, batch, l, lp, pad);
    /// <inheritdoc/>
    public virtual void StftMagPhase(IGpuBuffer padded, IGpuBuffer window, IGpuBuffer mag, IGpuBuffer phase, int batch, int lp, int nFft, int hop, int numFrames, int numFreqs) => Inner.StftMagPhase(padded, window, mag, phase, batch, lp, nFft, hop, numFrames, numFreqs);
    /// <inheritdoc/>
    public virtual void PhaseVocoder(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer newMag, IGpuBuffer newPhase, int leading, int nFramesV, int nFreqV, int outFrames, float rate) => Inner.PhaseVocoder(mag, phase, newMag, newPhase, leading, nFramesV, nFreqV, outFrames, rate);
    /// <inheritdoc/>
    public virtual void BuildSpectrum(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer specRe, IGpuBuffer specIm, int batch, int numFreqs, int numFrames, int nFft) => Inner.BuildSpectrum(mag, phase, specRe, specIm, batch, numFreqs, numFrames, nFft);
    /// <inheritdoc/>
    public virtual void IstftFromSpectrum(IGpuBuffer specRe, IGpuBuffer specIm, IGpuBuffer window, IGpuBuffer result, IGpuBuffer windowSum, int batch, int numFrames, int nFft, int hop, int outputLength, int center) => Inner.IstftFromSpectrum(specRe, specIm, window, result, windowSum, batch, numFrames, nFft, hop, outputLength, center);
    /// <inheritdoc/>
    public virtual void StftBackwardFrames(IGpuBuffer grad, IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer frameGrad, int batch, int nFft, int numFrames, int numFreqs, int phaseTarget) => Inner.StftBackwardFrames(grad, magnitude, phase, frameGrad, batch, nFft, numFrames, numFreqs, phaseTarget);
    /// <inheritdoc/>
    public virtual void StftBackwardSignal(IGpuBuffer frameGrad, IGpuBuffer window, IGpuBuffer gradSignal, int batch, int length, int pad, int nFft, int hop, int numFrames) => Inner.StftBackwardSignal(frameGrad, window, gradSignal, batch, length, pad, nFft, hop, numFrames);
    /// <inheritdoc/>
    public virtual void StftBackwardWindow(IGpuBuffer frameGrad, IGpuBuffer signal, IGpuBuffer gradWindow, int batch, int length, int pad, int nFft, int hop, int numFrames) => Inner.StftBackwardWindow(frameGrad, signal, gradWindow, batch, length, pad, nFft, hop, numFrames);
    /// <inheritdoc/>
    public virtual void IstftNormalize(IGpuBuffer result, IGpuBuffer windowSum, int total) => Inner.IstftNormalize(result, windowSum, total);
    /// <inheritdoc/>
    public virtual void HistogramDD(IGpuBuffer samples, IGpuBuffer hist, IGpuBuffer bins, IGpuBuffer mins, IGpuBuffer maxs, int n, int d) => Inner.HistogramDD(samples, hist, bins, mins, maxs, n, d);
    /// <inheritdoc/>
    public virtual void MasksToBoxes(IGpuBuffer masks, IGpuBuffer output, int n, int h, int w) => Inner.MasksToBoxes(masks, output, n, h, w);
    /// <inheritdoc/>
    public virtual void PairwiseIou(IGpuBuffer boxes, IGpuBuffer iou, int n) => Inner.PairwiseIou(boxes, iou, n);
    /// <inheritdoc/>
    public virtual void LogicalOp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int mode, int n) => Inner.LogicalOp(a, b, output, mode, n);
    /// <inheritdoc/>
    public virtual void LogicalNot(IGpuBuffer a, IGpuBuffer output, int n) => Inner.LogicalNot(a, output, n);
    /// <inheritdoc/>
    public virtual void GridSampleBackwardInputNhwc(IGpuBuffer gradOut, IGpuBuffer grid, IGpuBuffer gradIn, int batch, int h, int w, int c, int outH, int outW) => Inner.GridSampleBackwardInputNhwc(gradOut, grid, gradIn, batch, h, w, c, outH, outW);
    /// <inheritdoc/>
    public virtual void GridSampleBackwardGridNhwc(IGpuBuffer gradOut, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid, int batch, int h, int w, int c, int outH, int outW) => Inner.GridSampleBackwardGridNhwc(gradOut, input, grid, gradGrid, batch, h, w, c, outH, outW);
    /// <inheritdoc/>
    public virtual void ScatterReduce(IGpuBuffer output, IGpuBuffer source, IGpuBuffer index, int outerSize, int srcDim, int dstDim, int innerSize, int mode) => Inner.ScatterReduce(output, source, index, outerSize, srcDim, dstDim, innerSize, mode);
    /// <inheritdoc/>
    public virtual void Unfold(IGpuBuffer src, IGpuBuffer dst, int outerSize, int dimSize, int innerSize, int nWindows, int size, int step) => Inner.Unfold(src, dst, outerSize, dimSize, innerSize, nWindows, size, step);

    /// <inheritdoc/>
    public virtual void Where(IGpuBuffer condition, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => Inner.Where(condition, A, B, C, size);

    /// <inheritdoc/>
    public virtual void NotEqualScalar(IGpuBuffer A, IGpuBuffer C, float scalar, int size)
        => Inner.NotEqualScalar(A, C, scalar, size);

    #endregion

    #region Statistics

    /// <inheritdoc/>
    public virtual void MeanAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
        => Inner.MeanAxis(A, B, outerSize, reduceSize);

    /// <inheritdoc/>
    public virtual void VarAxis(IGpuBuffer A, IGpuBuffer mean, IGpuBuffer variance, int outerSize, int reduceSize)
        => Inner.VarAxis(A, mean, variance, outerSize, reduceSize);

    /// <inheritdoc/>
    public virtual void ArgMax(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        => Inner.ArgMax(A, indices, outerSize, reduceSize);

    /// <inheritdoc/>
    public virtual void ArgMaxAxis(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        => Inner.ArgMaxAxis(A, indices, outerSize, reduceSize);

    /// <inheritdoc/>
    public virtual void ArgMin(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        => Inner.ArgMin(A, indices, outerSize, reduceSize);

    /// <inheritdoc/>
    public virtual void MaxAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
        => Inner.MaxAxis(A, B, outerSize, reduceSize);

    /// <inheritdoc/>
    public virtual void TopK(IGpuBuffer A, IGpuBuffer values, IGpuBuffer indices, int outerSize, int reduceSize, int k, bool sorted = true)
        => Inner.TopK(A, values, indices, outerSize, reduceSize, k, sorted);

    /// <inheritdoc/>
    public virtual void BroadcastMultiplyLastAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
        => Inner.BroadcastMultiplyLastAxis(A, B, C, outerSize, innerSize);

    /// <inheritdoc/>
    public virtual void BroadcastMultiplyFirstAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
        => Inner.BroadcastMultiplyFirstAxis(A, B, C, outerSize, innerSize);

    #endregion

    #region Optimizer Operations

    /// <inheritdoc/>
    public virtual void SgdMomentumUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, int size)
        => Inner.SgdMomentumUpdate(param, gradient, velocity, learningRate, momentum, weightDecay, size);

    /// <inheritdoc/>
    public virtual void AdamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        => Inner.AdamUpdate(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, size);

    /// <inheritdoc/>
    public virtual void AdamWUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        => Inner.AdamWUpdate(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, size);

    /// <inheritdoc/>
    public virtual void RmspropUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer squaredAvg,
        float learningRate, float rho, float epsilon, float weightDecay, int size)
        => Inner.RmspropUpdate(param, gradient, squaredAvg, learningRate, rho, epsilon, weightDecay, size);

    /// <inheritdoc/>
    public virtual void AdagradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumulatedGrad,
        float learningRate, float epsilon, float weightDecay, int size)
        => Inner.AdagradUpdate(param, gradient, accumulatedGrad, learningRate, epsilon, weightDecay, size);

    /// <inheritdoc/>
    public virtual void NagUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, int size)
        => Inner.NagUpdate(param, gradient, velocity, learningRate, momentum, weightDecay, size);

    /// <inheritdoc/>
    public virtual void LarsUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, float trustCoeff, float epsilon, int size)
        => Inner.LarsUpdate(param, gradient, velocity, learningRate, momentum, weightDecay, trustCoeff, epsilon, size);

    /// <inheritdoc/>
    public void LambUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size,
        float maxTrustRatio = 0f, bool biasCorrection = true)
        => Inner.LambUpdate(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, size,
            maxTrustRatio, biasCorrection);

    /// <inheritdoc/>
    public virtual void SgdUpdate(IGpuBuffer param, IGpuBuffer gradient,
        float learningRate, float weightDecay, int size)
        => Inner.SgdUpdate(param, gradient, learningRate, weightDecay, size);

    /// <inheritdoc/>
    public virtual void AdadeltaUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumGrad, IGpuBuffer accumUpdate,
        float rho, float epsilon, float weightDecay, int size)
        => Inner.AdadeltaUpdate(param, gradient, accumGrad, accumUpdate, rho, epsilon, weightDecay, size);

    /// <inheritdoc/>
    public virtual void AmsgradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v, IGpuBuffer vMax,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        => Inner.AmsgradUpdate(param, gradient, m, v, vMax, learningRate, beta1, beta2, epsilon, weightDecay, step, size);

    /// <inheritdoc/>
    public virtual void AdamaxUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer u,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        => Inner.AdamaxUpdate(param, gradient, m, u, learningRate, beta1, beta2, epsilon, weightDecay, step, size);

    /// <inheritdoc/>
    public virtual void LionUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m,
        float learningRate, float beta1, float beta2, float weightDecay, int size)
        => Inner.LionUpdate(param, gradient, m, learningRate, beta1, beta2, weightDecay, size);

    /// <inheritdoc/>
    public virtual void NadamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        => Inner.NadamUpdate(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, size);

    /// <inheritdoc/>
    public virtual void FtrlUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer z, IGpuBuffer n,
        float learningRate, float l1Reg, float l2Reg, float beta, int size)
        => Inner.FtrlUpdate(param, gradient, z, n, learningRate, l1Reg, l2Reg, beta, size);

    /// <inheritdoc/>
    public virtual void ProximalL1Update(IGpuBuffer param, IGpuBuffer gradient,
        float learningRate, float l1Strength, int size)
        => Inner.ProximalL1Update(param, gradient, learningRate, l1Strength, size);

    /// <inheritdoc/>
    public virtual void SparseSgdUpdate(IGpuBuffer param, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float weightDecay)
        => Inner.SparseSgdUpdate(param, sparseIndices, sparseValues, nnz, learningRate, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseSgdMomentumUpdate(IGpuBuffer param, IGpuBuffer velocity, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float momentum, float weightDecay)
        => Inner.SparseSgdMomentumUpdate(param, velocity, sparseIndices, sparseValues, nnz, learningRate, momentum, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseAdamUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step)
        => Inner.SparseAdamUpdate(param, m, v, sparseIndices, sparseValues, nnz, learningRate, beta1, beta2, epsilon, weightDecay, step);

    /// <inheritdoc/>
    public virtual void SparseAdamWUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step)
        => Inner.SparseAdamWUpdate(param, m, v, sparseIndices, sparseValues, nnz, learningRate, beta1, beta2, epsilon, weightDecay, step);

    /// <inheritdoc/>
    public virtual void SparseRmspropUpdate(IGpuBuffer param, IGpuBuffer squaredAvg, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float rho, float epsilon, float weightDecay)
        => Inner.SparseRmspropUpdate(param, squaredAvg, sparseIndices, sparseValues, nnz, learningRate, rho, epsilon, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseAdagradUpdate(IGpuBuffer param, IGpuBuffer accumulatedGrad, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float epsilon, float weightDecay)
        => Inner.SparseAdagradUpdate(param, accumulatedGrad, sparseIndices, sparseValues, nnz, learningRate, epsilon, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseNagUpdate(IGpuBuffer param, IGpuBuffer velocity, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float momentum, float weightDecay)
        => Inner.SparseNagUpdate(param, velocity, sparseIndices, sparseValues, nnz, learningRate, momentum, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseAdadeltaUpdate(IGpuBuffer param, IGpuBuffer accumGrad, IGpuBuffer accumUpdate, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float rho, float epsilon, float weightDecay)
        => Inner.SparseAdadeltaUpdate(param, accumGrad, accumUpdate, sparseIndices, sparseValues, nnz, rho, epsilon, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseAmsgradUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v, IGpuBuffer vMax, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step)
        => Inner.SparseAmsgradUpdate(param, m, v, vMax, sparseIndices, sparseValues, nnz, learningRate, beta1, beta2, epsilon, weightDecay, step);

    /// <inheritdoc/>
    public virtual void SparseAdamaxUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer u, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step)
        => Inner.SparseAdamaxUpdate(param, m, u, sparseIndices, sparseValues, nnz, learningRate, beta1, beta2, epsilon, weightDecay, step);

    /// <inheritdoc/>
    public virtual void SparseLionUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float beta1, float beta2, float weightDecay)
        => Inner.SparseLionUpdate(param, m, sparseIndices, sparseValues, nnz, learningRate, beta1, beta2, weightDecay);

    /// <inheritdoc/>
    public virtual void SparseNadamUpdate(IGpuBuffer param, IGpuBuffer m, IGpuBuffer v, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step)
        => Inner.SparseNadamUpdate(param, m, v, sparseIndices, sparseValues, nnz, learningRate, beta1, beta2, epsilon, weightDecay, step);

    /// <inheritdoc/>
    public virtual void SparseFtrlUpdate(IGpuBuffer param, IGpuBuffer z, IGpuBuffer n, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float l1Reg, float l2Reg, float beta)
        => Inner.SparseFtrlUpdate(param, z, n, sparseIndices, sparseValues, nnz, learningRate, l1Reg, l2Reg, beta);

    /// <inheritdoc/>
    public virtual void SparseProximalL1Update(IGpuBuffer param, IGpuBuffer sparseIndices, IGpuBuffer sparseValues, int nnz, float learningRate, float l1Strength)
        => Inner.SparseProximalL1Update(param, sparseIndices, sparseValues, nnz, learningRate, l1Strength);

    /// <inheritdoc/>
    public virtual void ConvertToFp16(IGpuBuffer input, IGpuBuffer output, int size)
        => Inner.ConvertToFp16(input, output, size);

    /// <inheritdoc/>
    public virtual void ConvertToFp32(IGpuBuffer input, IGpuBuffer output, int size)
        => Inner.ConvertToFp32(input, output, size);

    #endregion

    #region FFT and Signal Processing

    /// <inheritdoc/>
    public virtual void FFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int n, bool inverse)
        => Inner.FFT(inputReal, inputImag, outputReal, outputImag, n, inverse);

    /// <inheritdoc/>
    public virtual void RFFT(IGpuBuffer input, IGpuBuffer outputReal, IGpuBuffer outputImag, int n)
        => Inner.RFFT(input, outputReal, outputImag, n);

    /// <inheritdoc/>
    public virtual void IRFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer output, int n)
        => Inner.IRFFT(inputReal, inputImag, output, n);

    /// <inheritdoc/>
    public virtual void BatchedFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag,
        int batch, int n, bool inverse)
        => Inner.BatchedFFT(inputReal, inputImag, outputReal, outputImag, batch, n, inverse);

    /// <inheritdoc/>
    public virtual void FFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag,
        int height, int width, bool inverse)
        => Inner.FFT2D(inputReal, inputImag, outputReal, outputImag, height, width, inverse);

    /// <inheritdoc/>
    public virtual void BatchedFFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag,
        IGpuBuffer outputReal, IGpuBuffer outputImag,
        int batch, int height, int width, bool inverse)
        => Inner.BatchedFFT2D(inputReal, inputImag, outputReal, outputImag, batch, height, width, inverse);

    /// <inheritdoc/>
    public virtual void ApplyWindow(IGpuBuffer input, IGpuBuffer window, IGpuBuffer output, int n)
        => Inner.ApplyWindow(input, window, output, n);

    /// <inheritdoc/>
    public virtual void ComplexMagnitude(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer magnitude, int n)
        => Inner.ComplexMagnitude(real, imag, magnitude, n);

    /// <inheritdoc/>
    public virtual void ComplexPhase(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer phase, int n)
        => Inner.ComplexPhase(real, imag, phase, n);

    /// <inheritdoc/>
    public virtual void PolarToComplex(IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer real, IGpuBuffer imag, int n)
        => Inner.PolarToComplex(magnitude, phase, real, imag, n);

    /// <inheritdoc/>
    public virtual void ApplyMelFilterbank(IGpuBuffer powerSpec, IGpuBuffer filterbank, IGpuBuffer melSpec,
        int numFrames, int numFreqs, int nMels)
        => Inner.ApplyMelFilterbank(powerSpec, filterbank, melSpec, numFrames, numFreqs, nMels);

    /// <inheritdoc/>
    public virtual void PowerToDb(IGpuBuffer power, IGpuBuffer db, int n, float refValue, float minDb)
        => Inner.PowerToDb(power, db, n, refValue, minDb);

    /// <inheritdoc/>
    public virtual void DbToPower(IGpuBuffer db, IGpuBuffer power, int n, float refValue)
        => Inner.DbToPower(db, power, n, refValue);

    #endregion

    #region RNN (LSTM/GRU) Sequence Operations

    /// <inheritdoc/>
    public virtual void LstmForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer cFinal,
        IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize)
        => Inner.LstmForwardSequence(input, hInit, cInit, weightsIh, weightsHh, biasIh, biasHh,
            output, hFinal, cFinal, allH, allC, cacheGates, seqLen, batch, inputSize, hiddenSize);

    /// <inheritdoc/>
    public virtual void GlaScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => Inner.GlaScanForward(q, k, v, gate, output, batch, seqLen, modelDim, numHeads, headDim);

    /// <inheritdoc/>
    public virtual void GlaScanBackward(
        IGpuBuffer dOut, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate,
        IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, IGpuBuffer dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => Inner.GlaScanBackward(dOut, q, k, v, gate, dQ, dK, dV, dG, batch, seqLen, modelDim, numHeads, headDim);

    /// <inheritdoc/>
    public virtual void XLstmScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
        IGpuBuffer iGate, IGpuBuffer fGate, IGpuBuffer oGate, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => Inner.XLstmScanForward(q, k, v, iGate, fGate, oGate, output, batch, seqLen, modelDim, numHeads, headDim);

    /// <inheritdoc/>
    public virtual void GatedDeltaNetScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => Inner.GatedDeltaNetScanForward(q, k, v, alpha, beta, output, batch, seqLen, modelDim, numHeads, headDim);

    // The rule-aware scan forward (internal capability) passes through to the wrapped backend like the public one.
    void DirectGpu.IGatedDeltaRuleForwardBackend.GatedDeltaNetScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim, float keyScale, bool decayFirst)
    {
        if (Inner is not DirectGpu.IGatedDeltaRuleForwardBackend inner)
            throw new NotSupportedException("The wrapped GPU backend has no rule-aware Gated DeltaNet scan.");
        inner.GatedDeltaNetScanForward(q, k, v, alpha, beta, output, batch, seqLen, modelDim, numHeads, headDim, keyScale, decayFirst);
    }

    /// <inheritdoc/>
    public virtual void RgLruScanForward(
        IGpuBuffer value, IGpuBuffer recGate, IGpuBuffer inpGate, IGpuBuffer decay, IGpuBuffer output,
        int batch, int seqLen, int recDim)
        => Inner.RgLruScanForward(value, recGate, inpGate, decay, output, batch, seqLen, recDim);

    /// <inheritdoc/>
    public virtual void Rwkv4WkvForward(
        IGpuBuffer r, IGpuBuffer k, IGpuBuffer v, IGpuBuffer timeDecay, IGpuBuffer timeFirst, IGpuBuffer output,
        int batch, int seqLen, int modelDim)
        => Inner.Rwkv4WkvForward(r, k, v, timeDecay, timeFirst, output, batch, seqLen, modelDim);

    /// <inheritdoc/>
    public virtual void MambaSelectiveScanForward(
        IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
        IGpuBuffer output, int batch, int seqLen, int innerDim, int stateDim)
        => Inner.MambaSelectiveScanForward(x, delta, aLog, bParam, cParam, dParam, output, batch, seqLen, innerDim, stateDim);

    /// <inheritdoc/>
    public virtual void ComplexDiagonalSsmScanForward(
        IGpuBuffer input, IGpuBuffer transitionReal, IGpuBuffer transitionImag,
        IGpuBuffer inputMapReal, IGpuBuffer inputMapImag,
        IGpuBuffer outputMapReal, IGpuBuffer outputMapImag, IGpuBuffer skip,
        IGpuBuffer output, int batch, int time, int groups, int width, int state)
        => Inner.ComplexDiagonalSsmScanForward(
            input, transitionReal, transitionImag, inputMapReal, inputMapImag,
            outputMapReal, outputMapImag, skip, output, batch, time, groups, width, state);

    /// <inheritdoc/>
    public virtual void MesaScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer initialWeights,
        IGpuBuffer regularization, IGpuBuffer output,
        IGpuBuffer workWeights, IGpuBuffer covariance,
        int batch, int time, int model, int heads, int headDim)
        => Inner.MesaScanForward(
            q, k, v, initialWeights, regularization, output, workWeights, covariance,
            batch, time, model, heads, headDim);

    /// <inheritdoc/>
    public virtual void RoutedDiagonalSsmScanForward(
        IGpuBuffer input, IGpuBuffer activeMask, IGpuBuffer transition,
        IGpuBuffer inputMap, IGpuBuffer outputMap, IGpuBuffer skip,
        IGpuBuffer output, IGpuBuffer stateScratch,
        int batch, int time, int model, int experts, int state)
        => Inner.RoutedDiagonalSsmScanForward(
            input, activeMask, transition, inputMap, outputMap, skip, output, stateScratch,
            batch, time, model, experts, state);

    /// <inheritdoc/>
    public virtual void Mamba2SsdScanForward(
        IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
        IGpuBuffer output, int batch, int seqLen, int innerDim, int numHeads, int headDim, int stateDim)
        => Inner.Mamba2SsdScanForward(x, delta, aLog, bParam, cParam, dParam, output, batch, seqLen, innerDim, numHeads, headDim, stateDim);

    /// <inheritdoc/>
    public virtual float FusedLinearCrossEntropyIndex(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds, int n, int d, int vocab)
        => Inner.FusedLinearCrossEntropyIndex(hidden, weight, bias, targetIds, n, d, vocab);

    /// <inheritdoc/>
    public virtual void FusedLinearCrossEntropyIndex(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds,
        IGpuBuffer meanLoss, int n, int d, int vocab)
        => Inner.FusedLinearCrossEntropyIndex(hidden, weight, bias, targetIds, meanLoss, n, d, vocab);

    /// <inheritdoc/>
    public virtual float FusedLinearCrossEntropyDense(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target, int n, int d, int vocab)
        => Inner.FusedLinearCrossEntropyDense(hidden, weight, bias, target, n, d, vocab);

    /// <inheritdoc/>
    public virtual void FusedLinearCrossEntropyDense(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target,
        IGpuBuffer meanLoss, int n, int d, int vocab)
        => Inner.FusedLinearCrossEntropyDense(hidden, weight, bias, target, meanLoss, n, d, vocab);

    /// <inheritdoc/>
    public virtual void LstmBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer gradCInit,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize)
        => Inner.LstmBackwardSequence(gradOutput, allH, allC, cacheGates, hInit, cInit, weightsIh, weightsHh, input,
            gradInput, gradHInit, gradCInit, gradWeightsIh, gradWeightsHh, gradBiasIh, gradBiasHh,
            seqLen, batch, inputSize, hiddenSize);

    /// <inheritdoc/>
    public virtual void GruForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer allH, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize)
        => Inner.GruForwardSequence(input, hInit, weightsIh, weightsHh, biasIh, biasHh,
            output, hFinal, allH, cacheGates, seqLen, batch, inputSize, hiddenSize);

    /// <inheritdoc/>
    public virtual void GruBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer cacheGates,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer dHBuffer,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize)
        => Inner.GruBackwardSequence(gradOutput, allH, cacheGates, weightsIh, weightsHh, input,
            gradInput, gradHInit, dHBuffer, gradWeightsIh, gradWeightsHh, gradBiasIh, gradBiasHh,
            seqLen, batch, inputSize, hiddenSize);

    /// <inheritdoc/>
    public virtual void GruCellBackward(
        IGpuBuffer gradH, IGpuBuffer gateR, IGpuBuffer gateZ, IGpuBuffer gateN, IGpuBuffer prevH,
        IGpuBuffer weightsHh,
        IGpuBuffer gradPrevH, IGpuBuffer gradGateR, IGpuBuffer gradGateZ, IGpuBuffer gradGateN,
        int batch, int hiddenSize)
        => Inner.GruCellBackward(gradH, gateR, gateZ, gateN, prevH, weightsHh,
            gradPrevH, gradGateR, gradGateZ, gradGateN, batch, hiddenSize);

    #endregion

    #region IDisposable

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Disposes resources.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;

        if (disposing)
        {
            // Note: We don't dispose Inner by default - the creator owns it
            // Subclasses can override to dispose if they own the inner backend
        }

        _disposed = true;
    }

    #endregion

    // Fused kernel delegation
    public virtual void ReduceMean(IGpuBuffer i, IGpuBuffer o, int sz) => Inner.ReduceMean(i, o, sz);
    public virtual void ClipKernel(IGpuBuffer i, IGpuBuffer o, float mn, float mx, int sz) => Inner.ClipKernel(i, o, mn, mx, sz);
    public virtual void PowScalar(IGpuBuffer i, IGpuBuffer o, float ex, int sz) => Inner.PowScalar(i, o, ex, sz);
    public virtual void FracKernel(IGpuBuffer i, IGpuBuffer o, int sz) => Inner.FracKernel(i, o, sz);
    public virtual void EyeKernel(IGpuBuffer o, int n) => Inner.EyeKernel(o, n);
    public virtual void OneHotKernel(IGpuBuffer idx, IGpuBuffer o, int bs, int nc) => Inner.OneHotKernel(idx, o, bs, nc);
    public virtual void MaskedFillKernel(IGpuBuffer i, IGpuBuffer m, IGpuBuffer o, float fv, int sz) => Inner.MaskedFillKernel(i, m, o, fv, sz);
    public virtual void EqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) => Inner.EqualsKernel(a, b, o, sz);
    public virtual void NotEqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) => Inner.NotEqualsKernel(a, b, o, sz);
    public virtual void OuterProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int M, int N) => Inner.OuterProduct(a, b, o, M, N);
    public virtual void BatchDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int bs, int dim) => Inner.BatchDotProduct(a, b, o, bs, dim);
    public virtual void GluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => Inner.GluForward(i, o, os, hd);
    public virtual void GeGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => Inner.GeGluForward(i, o, os, hd);
    public virtual void ReGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => Inner.ReGluForward(i, o, os, hd);
    public virtual void SwiGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => Inner.SwiGluForward(i, o, os, hd);
    public virtual void BceLoss(IGpuBuffer p, IGpuBuffer t, IGpuBuffer l, int sz) => Inner.BceLoss(p, t, l, sz);


    public virtual void AddScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) => Inner.AddScalar(i, o, sc, sz);
    public virtual void SubScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) => Inner.SubScalar(i, o, sc, sz);
    public virtual void BroadcastAddLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => Inner.BroadcastAddLast(a, b, o, os, isz);
    public virtual void BroadcastSubLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => Inner.BroadcastSubLast(a, b, o, os, isz);
    public virtual void BroadcastMulLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => Inner.BroadcastMulLast(a, b, o, os, isz);
    public virtual void BroadcastDivLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => Inner.BroadcastDivLast(a, b, o, os, isz);


    public virtual void DotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) => Inner.DotProduct(a, b, o, sz);
    public virtual void StridedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result, int aSize, int bSize, int bOffset, int bStride) => Inner.StridedDotProduct(a, b, result, aSize, bSize, bOffset, bStride);

    public virtual void BatchedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int bs, int dim) => Inner.BatchedDotProduct(a, b, o, bs, dim);

    // StopGradient, Fused Linear, and IoU Operations — delegate to inner backend
    public virtual void CopyBuffer(IGpuBuffer source, IGpuBuffer destination, int size) => Inner.CopyBuffer(source, destination, size);
    public virtual void FusedLinearReLU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearReLU(input, weight, bias, output, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearSigmoid(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearSigmoid(input, weight, bias, output, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearTanh(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearTanh(input, weight, bias, output, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearGELU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearGELU(input, weight, bias, output, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearSwish(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearSwish(input, weight, bias, output, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearReLUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearReLUBackward(gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearSigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearSigmoidBackward(gradOutput, input, weight, output, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearTanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearTanhBackward(gradOutput, input, weight, output, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearGELUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearGELUBackward(gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures);
    public virtual void FusedLinearSwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) => Inner.FusedLinearSwishBackward(gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures);
    public virtual void IoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) => Inner.IoULoss(predicted, target, loss, numBoxes);
    public virtual void GIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) => Inner.GIoULoss(predicted, target, loss, numBoxes);
    public virtual void DIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) => Inner.DIoULoss(predicted, target, loss, numBoxes);
    public virtual void CIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) => Inner.CIoULoss(predicted, target, loss, numBoxes);
    public virtual void IoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) => Inner.IoULossBackward(gradOutput, predicted, target, gradPredicted, numBoxes);
    public virtual void GIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) => Inner.GIoULossBackward(gradOutput, predicted, target, gradPredicted, numBoxes);
    public virtual void DIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) => Inner.DIoULossBackward(gradOutput, predicted, target, gradPredicted, numBoxes);
    public virtual void CIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) => Inner.CIoULossBackward(gradOutput, predicted, target, gradPredicted, numBoxes);

    // --- Split-buffer native Complex<T> operations ---
    public virtual void SplitComplexMultiply(IGpuBuffer aReal, IGpuBuffer aImag, IGpuBuffer bReal, IGpuBuffer bImag, IGpuBuffer outReal, IGpuBuffer outImag, int n) => Inner.SplitComplexMultiply(aReal, aImag, bReal, bImag, outReal, outImag, n);
    public virtual void InterleaveComplex(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n) => Inner.InterleaveComplex(real, imag, interleaved, n);
    public virtual void DeinterleaveComplex(IGpuBuffer interleaved, IGpuBuffer real, IGpuBuffer imag, int n) => Inner.DeinterleaveComplex(interleaved, real, imag, n);
    public virtual void SplitComplexConjugate(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n) => Inner.SplitComplexConjugate(inReal, inImag, outReal, outImag, n);
    public virtual void SplitComplexMagnitude(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outMag, int n) => Inner.SplitComplexMagnitude(inReal, inImag, outMag, n);
    public virtual void SplitComplexMagnitudeSquared(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outMagSq, int n) => Inner.SplitComplexMagnitudeSquared(inReal, inImag, outMagSq, n);
    public virtual void SplitComplexPhase(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outPhase, int n) => Inner.SplitComplexPhase(inReal, inImag, outPhase, n);
    public virtual void SplitComplexFromPolar(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer outReal, IGpuBuffer outImag, int n) => Inner.SplitComplexFromPolar(mag, phase, outReal, outImag, n);
    public virtual void SplitComplexScale(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, float scalar, int n) => Inner.SplitComplexScale(inReal, inImag, outReal, outImag, scalar, n);
    public virtual void SplitComplexAdd(IGpuBuffer aReal, IGpuBuffer aImag, IGpuBuffer bReal, IGpuBuffer bImag, IGpuBuffer outReal, IGpuBuffer outImag, int n) => Inner.SplitComplexAdd(aReal, aImag, bReal, bImag, outReal, outImag, n);
    public virtual void SplitComplexCrossSpectral(IGpuBuffer xReal, IGpuBuffer xImag, IGpuBuffer yReal, IGpuBuffer yImag, IGpuBuffer outReal, IGpuBuffer outImag, int n) => Inner.SplitComplexCrossSpectral(xReal, xImag, yReal, yImag, outReal, outImag, n);

    public virtual void SplitComplexTopK(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n, int k) => Inner.SplitComplexTopK(inReal, inImag, outReal, outImag, n, k);
    public virtual void SoftmaxRows(IGpuBuffer input, IGpuBuffer output, int rows, int cols) => Inner.SoftmaxRows(input, output, rows, cols);

    // ─── HRR binding primitives (issue #248) ────────────────────────
    public virtual void SplitComplexUnitPhaseCodebook(IGpuBuffer outReal, IGpuBuffer outImag, int seed, int V, int D, bool kPsk, int k) => Inner.SplitComplexUnitPhaseCodebook(outReal, outImag, seed, V, D, kPsk, k);
    public virtual void SplitComplexPhaseCoherenceDecode(IGpuBuffer codesReal, IGpuBuffer codesImag, IGpuBuffer queryReal, IGpuBuffer queryImag, IGpuBuffer outScores, int V, int D) => Inner.SplitComplexPhaseCoherenceDecode(codesReal, codesImag, queryReal, queryImag, outScores, V, D);
    public virtual void SplitComplexHrrBindAccumulate(IGpuBuffer keyCodeReal, IGpuBuffer keyCodeImag, IGpuBuffer valPermCodeReal, IGpuBuffer valPermCodeImag, IGpuBuffer keyIds, IGpuBuffer valIds, IGpuBuffer memoryReal, IGpuBuffer memoryImag, int N, int D) => Inner.SplitComplexHrrBindAccumulate(keyCodeReal, keyCodeImag, valPermCodeReal, valPermCodeImag, keyIds, valIds, memoryReal, memoryImag, N, D);

    /// <inheritdoc/>
    public virtual void SpectralFilter(IGpuBuffer inputReal, IGpuBuffer filterReal, IGpuBuffer filterImag,
        IGpuBuffer outputReal, int batch, int height, int width, int filterSliceCount)
        => Inner.SpectralFilter(inputReal, filterReal, filterImag, outputReal, batch, height, width, filterSliceCount);

    public virtual void Atan2Elementwise(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer output, int n)
        => Inner.Atan2Elementwise(real, imag, output, n);

    public virtual void NormalizeRowsFused(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
        => Inner.NormalizeRowsFused(input, output, rows, cols);

    public virtual void AnalyticSignalMask(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int batch, int fftSize, int binLow, int binHigh)
        => Inner.AnalyticSignalMask(specReal, specImag, outReal, outImag, batch, fftSize, binLow, binHigh);

    public virtual void BispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2)
        => Inner.BispectrumGather(specReal, specImag, outReal, outImag, maxF1, maxF2);

    public virtual void TrispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2, int maxF3)
        => Inner.TrispectrumGather(specReal, specImag, outReal, outImag, maxF1, maxF2, maxF3);

    public virtual void CavityBounceInplace(IGpuBuffer workReal, IGpuBuffer workImag, int total, float invN)
        => Inner.CavityBounceInplace(workReal, workImag, total, invN);

    public virtual void WidebandLogBinPool(IGpuBuffer magBuf, IGpuBuffer output,
        int totalSegBatch, int fftSize, int numBins, int usable)
        => Inner.WidebandLogBinPool(magBuf, output, totalSegBatch, fftSize, numBins, usable);

    public virtual void MelFilterbankApply(IGpuBuffer powerSpec, IGpuBuffer melFilters, IGpuBuffer melEnergy,
        int totalSegBatch, int specBins, int melBins)
        => Inner.MelFilterbankApply(powerSpec, melFilters, melEnergy, totalSegBatch, specBins, melBins);

    public virtual void MfccLog1p(IGpuBuffer input, IGpuBuffer output, int n)
        => Inner.MfccLog1p(input, output, n);

    public virtual void PacPhaseBinMi(IGpuBuffer thetaPhase, IGpuBuffer gammaAmp, IGpuBuffer output,
        int batch, int numSamples, int numGammaBands, int gammaIdx)
        => Inner.PacPhaseBinMi(thetaPhase, gammaAmp, output, batch, numSamples, numGammaBands, gammaIdx);

    /// <inheritdoc />
    public virtual void DequantInt4ToFp32(IGpuBuffer weightsInt4Packed, IGpuBuffer scalesFp32, IGpuBuffer outFp32,
        int numElements, int groupSize)
        => DispatchDequantInt4ToFp32(weightsInt4Packed, scalesFp32, outFp32, numElements, groupSize);

    internal virtual void DispatchDequantInt4ToFp32(IGpuBuffer weightsInt4Packed, IGpuBuffer scalesFp32, IGpuBuffer outFp32,
        int numElements, int groupSize)
        => Inner.DequantInt4ToFp32(weightsInt4Packed, scalesFp32, outFp32, numElements, groupSize);

    /// <inheritdoc />
    public virtual void DequantFp8E4M3Scaled2DToFp32(IGpuBuffer weightsFp8, IGpuBuffer scales2DFp32, IGpuBuffer outFp32,
        int rows, int cols, int blockRows, int blockCols)
        => DispatchDequantFp8E4M3Scaled2DToFp32(weightsFp8, scales2DFp32, outFp32, rows, cols, blockRows, blockCols);

    internal virtual void DispatchDequantFp8E4M3Scaled2DToFp32(IGpuBuffer weightsFp8, IGpuBuffer scales2DFp32, IGpuBuffer outFp32,
        int rows, int cols, int blockRows, int blockCols)
        => Inner.DequantFp8E4M3Scaled2DToFp32(weightsFp8, scales2DFp32, outFp32, rows, cols, blockRows, blockCols);

    /// <inheritdoc />
    public virtual void CausalDepthwiseConv1dSilu(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output,
        int batch, int seqLen, int channels, int kernelSize)
        => DispatchCausalDepthwiseConv1dSilu(input, weight, output, batch, seqLen, channels, kernelSize);

    internal virtual void DispatchCausalDepthwiseConv1dSilu(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output,
        int batch, int seqLen, int channels, int kernelSize)
        => Inner.CausalDepthwiseConv1dSilu(input, weight, output, batch, seqLen, channels, kernelSize);

    /// <inheritdoc />
    public virtual void BlockRht128Fp32(IGpuBuffer x, IGpuBuffer signs, IGpuBuffer? invDiagH, IGpuBuffer xRot, int cols)
        => DispatchBlockRht128Fp32(x, signs, invDiagH, xRot, cols);

    internal virtual void DispatchBlockRht128Fp32(IGpuBuffer x, IGpuBuffer signs, IGpuBuffer? invDiagH, IGpuBuffer xRot, int cols)
        => Inner.BlockRht128Fp32(x, signs, invDiagH, xRot, cols);

    /// <inheritdoc />
    public virtual void DequantGemvLloydMaxRht128(int bits, IGpuBuffer codes, IGpuBuffer scalesFp16, IGpuBuffer xRot, IGpuBuffer y, int rows, int cols)
        => DispatchDequantGemvLloydMaxRht128(bits, codes, scalesFp16, xRot, y, rows, cols);

    internal virtual void DispatchDequantGemvLloydMaxRht128(int bits, IGpuBuffer codes, IGpuBuffer scalesFp16, IGpuBuffer xRot, IGpuBuffer y, int rows, int cols)
        => Inner.DequantGemvLloydMaxRht128(bits, codes, scalesFp16, xRot, y, rows, cols);

    /// <inheritdoc />
    public virtual void RmsNormVectorFp32(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y, int dim, float epsilon = 1e-6f)
        => DispatchRmsNormVectorFp32(x, weight, y, dim, epsilon);

    internal virtual void DispatchRmsNormVectorFp32(IGpuBuffer x, IGpuBuffer weight, IGpuBuffer y, int dim, float epsilon = 1e-6f)
        => Inner.RmsNormVectorFp32(x, weight, y, dim, epsilon);

    /// <inheritdoc />
    public virtual void SwiGluPairFp32(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int length)
        => DispatchSwiGluPairFp32(gate, up, output, length);

    internal virtual void DispatchSwiGluPairFp32(IGpuBuffer gate, IGpuBuffer up, IGpuBuffer output, int length)
        => Inner.SwiGluPairFp32(gate, up, output, length);

    /// <inheritdoc />
    public virtual void MoeWeightedAccumFp32(IGpuBuffer dst, IGpuBuffer expertOut, float weight, int length)
        => DispatchMoeWeightedAccumFp32(dst, expertOut, weight, length);

    internal virtual void DispatchMoeWeightedAccumFp32(IGpuBuffer dst, IGpuBuffer expertOut, float weight, int length)
        => Inner.MoeWeightedAccumFp32(dst, expertOut, weight, length);
}
