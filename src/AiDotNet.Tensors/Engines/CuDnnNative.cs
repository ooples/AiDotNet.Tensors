using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// cuDNN P/Invoke bindings for high-performance deep learning primitives.
/// Target: Match PyTorch/TensorFlow performance for convolutions, pooling, batch norm, attention.
/// </summary>
/// <remarks>
/// <para><b>Performance Targets:</b></para>
/// <list type="bullet">
/// <item>Convolution: ~15,000 GFLOPS (cuDNN optimized algorithms)</item>
/// <item>BatchNorm: Near memory-bandwidth limited</item>
/// <item>Pooling: Near memory-bandwidth limited</item>
/// <item>Attention: Tensor core accelerated (Volta+)</item>
/// </list>
/// <para><b>cuDNN Frontend Reference:</b> https://github.com/NVIDIA/cudnn-frontend</para>
/// </remarks>
public static partial class CuDnnNative
{
    // cuDNN library name - try newer version first, fall back to older
    private const string CudnnLibrary = "cudnn64_9.dll";
    private const string CudnnLibraryFallback = "cudnn64_8.dll";

    #region Enums

    /// <summary>cuDNN status codes.</summary>
    public enum CudnnStatus
    {
        Success = 0,
        NotInitialized = 1,
        AllocFailed = 2,
        BadParam = 3,
        InternalError = 4,
        InvalidValue = 5,
        ArchMismatch = 6,
        MappingError = 7,
        ExecutionFailed = 8,
        NotSupported = 9,
        LicenseError = 10,
        RuntimePrerequisiteMissing = 11,
        RuntimeInProgress = 12,
        RuntimeFpOverflow = 13,
        VersionMismatch = 14
    }

    /// <summary>cuDNN data types.</summary>
    public enum CudnnDataType
    {
        Float = 0,
        Double = 1,
        Half = 2,
        Int8 = 3,
        Int32 = 4,
        Int8x4 = 5,
        Uint8 = 6,
        Uint8x4 = 7,
        Int8x32 = 8,
        BFloat16 = 9,
        Int64 = 10,
        Boolean = 11,
        Fp8E4M3 = 12,
        Fp8E5M2 = 13,
        FastFloatForFp8 = 14
    }

    /// <summary>cuDNN tensor formats.</summary>
    public enum CudnnTensorFormat
    {
        NCHW = 0,      // Row major (image, feature maps, rows, columns)
        NHWC = 1,      // Feature maps interleaved
        NCHWVectC = 2  // Vectorized for int8
    }

    /// <summary>cuDNN convolution modes.</summary>
    public enum CudnnConvolutionMode
    {
        Convolution = 0,
        CrossCorrelation = 1
    }

    /// <summary>cuDNN convolution forward algorithms.</summary>
    public enum CudnnConvolutionFwdAlgo
    {
        ImplicitGemm = 0,
        ImplicitPrecompGemm = 1,
        Gemm = 2,
        Direct = 3,
        Fft = 4,
        FftTiling = 5,
        Winograd = 6,
        WinogradNonfused = 7,
        Count = 8
    }

    /// <summary>cuDNN convolution backward data algorithms.</summary>
    public enum CudnnConvolutionBwdDataAlgo
    {
        Algo0 = 0,
        Algo1 = 1,
        Fft = 2,
        FftTiling = 3,
        Winograd = 4,
        WinogradNonfused = 5,
        Count = 6
    }

    /// <summary>cuDNN convolution backward filter algorithms.</summary>
    public enum CudnnConvolutionBwdFilterAlgo
    {
        Algo0 = 0,
        Algo1 = 1,
        Fft = 2,
        Algo3 = 3,
        Winograd = 4,
        WinogradNonfused = 5,
        FftTiling = 6,
        Count = 7
    }

    /// <summary>cuDNN pooling modes.</summary>
    public enum CudnnPoolingMode
    {
        Max = 0,
        AverageCountIncludePadding = 1,
        AverageCountExcludePadding = 2,
        MaxDeterministic = 3
    }

    /// <summary>cuDNN activation modes.</summary>
    public enum CudnnActivationMode
    {
        Sigmoid = 0,
        ReLU = 1,
        Tanh = 2,
        ClippedReLU = 3,
        Elu = 4,
        Identity = 5,
        Swish = 6
    }

    /// <summary>cuDNN softmax algorithms.</summary>
    public enum CudnnSoftmaxAlgorithm
    {
        Fast = 0,
        Accurate = 1,
        Log = 2
    }

    /// <summary>cuDNN softmax modes.</summary>
    public enum CudnnSoftmaxMode
    {
        Instance = 0,  // Compute softmax over all C, H, W for each N
        Channel = 1    // Compute softmax over all C for each N, H, W
    }

    /// <summary>cuDNN batch normalization modes.</summary>
    public enum CudnnBatchNormMode
    {
        PerActivation = 0,  // Normalize per activation (C*H*W elements)
        Spatial = 1,        // Normalize per channel (recommended for conv layers)
        SpatialPersistent = 2  // Faster spatial mode with reduced workspace
    }

    /// <summary>cuDNN NaN propagation.</summary>
    public enum CudnnNanPropagation
    {
        NotPropagateNan = 0,
        PropagateNan = 1
    }

    /// <summary>cuDNN reduce tensor operations.</summary>
    public enum CudnnReduceTensorOp
    {
        Add = 0,
        Mul = 1,
        Min = 2,
        Max = 3,
        AMax = 4,
        Avg = 5,
        Norm1 = 6,
        Norm2 = 7,
        MulNoZeros = 8
    }

    /// <summary>cuDNN math types for tensor cores.</summary>
    public enum CudnnMathType
    {
        Default = 0,
        TensorOp = 1,           // Allow tensor core operations
        TensorOpAllowConversion = 2,  // Allow data type conversion for tensor cores
        Fma = 3                 // Force FMA operations
    }

    /// <summary>cuDNN RNN modes.</summary>
    public enum CudnnRnnMode
    {
        ReLU = 0,
        Tanh = 1,
        LSTM = 2,
        GRU = 3
    }

    /// <summary>cuDNN RNN directions.</summary>
    public enum CudnnDirectionMode
    {
        Unidirectional = 0,
        Bidirectional = 1
    }

    /// <summary>cuDNN RNN input modes.</summary>
    public enum CudnnRnnInputMode
    {
        LinearInput = 0,
        SkipInput = 1
    }

    /// <summary>cuDNN attention query map modes.</summary>
    public enum CudnnMultiHeadAttnWeightKind
    {
        QWeights = 0,
        KWeights = 1,
        VWeights = 2,
        OWeights = 3,
        QBiases = 4,
        KBiases = 5,
        VBiases = 6,
        OBiases = 7
    }

    #endregion

    #region Handle Management

    /// <summary>Creates a cuDNN handle.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreate")]
    public static extern CudnnStatus cudnnCreate(out IntPtr handle);

    /// <summary>Destroys a cuDNN handle.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroy")]
    public static extern CudnnStatus cudnnDestroy(IntPtr handle);

    /// <summary>Sets the CUDA stream for cuDNN operations.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetStream")]
    public static extern CudnnStatus cudnnSetStream(IntPtr handle, IntPtr stream);

    /// <summary>Gets the cuDNN version.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetVersion")]
    public static extern ulong cudnnGetVersion();

    /// <summary>The CUDA runtime version cuDNN was built against (12080 for 12.8); names the cuBLASLt it loads.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetCudartVersion")]
    internal static extern UIntPtr cudnnGetCudartVersion();

    /// <summary>Gets error string for status code.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetErrorString")]
    public static extern IntPtr cudnnGetErrorString(CudnnStatus status);

    #endregion

    #region Tensor Descriptors

    /// <summary>Creates a tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateTensorDescriptor")]
    public static extern CudnnStatus cudnnCreateTensorDescriptor(out IntPtr tensorDesc);

    /// <summary>Destroys a tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyTensorDescriptor")]
    public static extern CudnnStatus cudnnDestroyTensorDescriptor(IntPtr tensorDesc);

    /// <summary>Sets a 4D tensor descriptor (NCHW).</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetTensor4dDescriptor")]
    public static extern CudnnStatus cudnnSetTensor4dDescriptor(
        IntPtr tensorDesc,
        CudnnTensorFormat format,
        CudnnDataType dataType,
        int n, int c, int h, int w);

    /// <summary>Sets a 4D tensor descriptor with explicit strides.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetTensor4dDescriptorEx")]
    public static extern CudnnStatus cudnnSetTensor4dDescriptorEx(
        IntPtr tensorDesc,
        CudnnDataType dataType,
        int n, int c, int h, int w,
        int nStride, int cStride, int hStride, int wStride);

    /// <summary>Sets an N-dimensional tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetTensorNdDescriptor")]
    public static extern CudnnStatus cudnnSetTensorNdDescriptor(
        IntPtr tensorDesc,
        CudnnDataType dataType,
        int nbDims,
        int[] dimA,
        int[] strideA);

    /// <summary>Adds a tensor to another tensor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnAddTensor")]
    public static extern CudnnStatus cudnnAddTensor(
        IntPtr handle,
        ref float alpha,
        IntPtr aDesc, IntPtr A,
        ref float beta,
        IntPtr cDesc, IntPtr C);

    /// <summary>Sets all elements of a tensor to a scalar value.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetTensor")]
    public static extern CudnnStatus cudnnSetTensor(
        IntPtr handle,
        IntPtr yDesc,
        IntPtr y,
        IntPtr valuePtr);

    /// <summary>Scales a tensor by a scalar value.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnScaleTensor")]
    public static extern CudnnStatus cudnnScaleTensor(
        IntPtr handle,
        IntPtr yDesc,
        IntPtr y,
        ref float alpha);

    #endregion

    #region Filter Descriptors

    /// <summary>Creates a filter descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateFilterDescriptor")]
    public static extern CudnnStatus cudnnCreateFilterDescriptor(out IntPtr filterDesc);

    /// <summary>Destroys a filter descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyFilterDescriptor")]
    public static extern CudnnStatus cudnnDestroyFilterDescriptor(IntPtr filterDesc);

    /// <summary>Sets a 4D filter descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetFilter4dDescriptor")]
    public static extern CudnnStatus cudnnSetFilter4dDescriptor(
        IntPtr filterDesc,
        CudnnDataType dataType,
        CudnnTensorFormat format,
        int k, int c, int h, int w);

    /// <summary>Sets an N-dimensional filter descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetFilterNdDescriptor")]
    public static extern CudnnStatus cudnnSetFilterNdDescriptor(
        IntPtr filterDesc,
        CudnnDataType dataType,
        CudnnTensorFormat format,
        int nbDims,
        int[] filterDimA);

    #endregion

    #region Convolution Descriptors

    /// <summary>Creates a convolution descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateConvolutionDescriptor")]
    public static extern CudnnStatus cudnnCreateConvolutionDescriptor(out IntPtr convDesc);

    /// <summary>Destroys a convolution descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyConvolutionDescriptor")]
    public static extern CudnnStatus cudnnDestroyConvolutionDescriptor(IntPtr convDesc);

    /// <summary>Sets a 2D convolution descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetConvolution2dDescriptor")]
    public static extern CudnnStatus cudnnSetConvolution2dDescriptor(
        IntPtr convDesc,
        int padH, int padW,
        int strideH, int strideW,
        int dilationH, int dilationW,
        CudnnConvolutionMode mode,
        CudnnDataType computeType);

    /// <summary>Sets an N-dimensional convolution descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetConvolutionNdDescriptor")]
    public static extern CudnnStatus cudnnSetConvolutionNdDescriptor(
        IntPtr convDesc,
        int arrayLength,
        int[] padA,
        int[] strideA,
        int[] dilationA,
        CudnnConvolutionMode mode,
        CudnnDataType computeType);

    /// <summary>Sets the math type for convolution operations (enables tensor cores).</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetConvolutionMathType")]
    public static extern CudnnStatus cudnnSetConvolutionMathType(
        IntPtr convDesc,
        CudnnMathType mathType);

    /// <summary>Sets the group count for grouped convolutions.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetConvolutionGroupCount")]
    public static extern CudnnStatus cudnnSetConvolutionGroupCount(
        IntPtr convDesc,
        int groupCount);

    /// <summary>Gets the output dimensions for a convolution.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetConvolution2dForwardOutputDim")]
    public static extern CudnnStatus cudnnGetConvolution2dForwardOutputDim(
        IntPtr convDesc,
        IntPtr inputTensorDesc,
        IntPtr filterDesc,
        out int n, out int c, out int h, out int w);

    #endregion

    #region Convolution Forward

    /// <summary>Finds the best convolution forward algorithm.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetConvolutionForwardAlgorithm_v7")]
    public static extern CudnnStatus cudnnGetConvolutionForwardAlgorithm_v7(
        IntPtr handle,
        IntPtr xDesc,
        IntPtr wDesc,
        IntPtr convDesc,
        IntPtr yDesc,
        int requestedAlgoCount,
        out int returnedAlgoCount,
        IntPtr perfResults);

    /// <summary>
    /// One result of <see cref="cudnnGetConvolutionForwardAlgorithm_v7"/>: cudnnConvolutionFwdAlgoPerf_t, 48 bytes
    /// (algo, status, time, then size_t memory at offset 16, determinism, mathType, three reserved ints).
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct CudnnConvolutionFwdAlgoPerf
    {
        public CudnnConvolutionFwdAlgo Algo;
        public CudnnStatus Status;
        public float Time;
        public UIntPtr Memory;
        public int Determinism;
        public CudnnMathType MathType;
        private int _reserved0, _reserved1, _reserved2;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct CudnnConvolutionBwdDataAlgoPerf
    {
        public CudnnConvolutionBwdDataAlgo Algo;
        public CudnnStatus Status;
        public float Time;
        public UIntPtr Memory;
        public int Determinism;
        public CudnnMathType MathType;
        private int _reserved0, _reserved1, _reserved2;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct CudnnConvolutionBwdFilterAlgoPerf
    {
        public CudnnConvolutionBwdFilterAlgo Algo;
        public CudnnStatus Status;
        public float Time;
        public UIntPtr Memory;
        public int Determinism;
        public CudnnMathType MathType;
        private int _reserved0, _reserved1, _reserved2;
    }

    /// <summary>Gets workspace size for convolution forward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetConvolutionForwardWorkspaceSize")]
    public static extern CudnnStatus cudnnGetConvolutionForwardWorkspaceSize(
        IntPtr handle,
        IntPtr xDesc,
        IntPtr wDesc,
        IntPtr convDesc,
        IntPtr yDesc,
        CudnnConvolutionFwdAlgo algo,
        out ulong sizeInBytes);

    /// <summary>Executes the convolution forward operation.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnConvolutionForward")]
    public static extern CudnnStatus cudnnConvolutionForward(
        IntPtr handle,
        ref float alpha,
        IntPtr xDesc, IntPtr x,
        IntPtr wDesc, IntPtr w,
        IntPtr convDesc,
        CudnnConvolutionFwdAlgo algo,
        IntPtr workSpace, ulong workSpaceSizeInBytes,
        ref float beta,
        IntPtr yDesc, IntPtr y);

    /// <summary>Executes convolution forward with double precision.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnConvolutionForward")]
    public static extern CudnnStatus cudnnConvolutionForwardDouble(
        IntPtr handle,
        ref double alpha,
        IntPtr xDesc, IntPtr x,
        IntPtr wDesc, IntPtr w,
        IntPtr convDesc,
        CudnnConvolutionFwdAlgo algo,
        IntPtr workSpace, ulong workSpaceSizeInBytes,
        ref double beta,
        IntPtr yDesc, IntPtr y);

    #endregion

    #region Convolution Backward

    /// <summary>Gets workspace size for backward data.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetConvolutionBackwardDataWorkspaceSize")]
    public static extern CudnnStatus cudnnGetConvolutionBackwardDataWorkspaceSize(
        IntPtr handle,
        IntPtr wDesc,
        IntPtr dyDesc,
        IntPtr convDesc,
        IntPtr dxDesc,
        CudnnConvolutionBwdDataAlgo algo,
        out ulong sizeInBytes);

    /// <summary>Executes backward data convolution.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnConvolutionBackwardData")]
    public static extern CudnnStatus cudnnConvolutionBackwardData(
        IntPtr handle,
        ref float alpha,
        IntPtr wDesc, IntPtr w,
        IntPtr dyDesc, IntPtr dy,
        IntPtr convDesc,
        CudnnConvolutionBwdDataAlgo algo,
        IntPtr workSpace, ulong workSpaceSizeInBytes,
        ref float beta,
        IntPtr dxDesc, IntPtr dx);

    /// <summary>Gets workspace size for backward filter.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetConvolutionBackwardFilterWorkspaceSize")]
    public static extern CudnnStatus cudnnGetConvolutionBackwardFilterWorkspaceSize(
        IntPtr handle,
        IntPtr xDesc,
        IntPtr dyDesc,
        IntPtr convDesc,
        IntPtr dwDesc,
        CudnnConvolutionBwdFilterAlgo algo,
        out ulong sizeInBytes);

    /// <summary>Executes backward filter convolution.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnConvolutionBackwardFilter")]
    public static extern CudnnStatus cudnnConvolutionBackwardFilter(
        IntPtr handle,
        ref float alpha,
        IntPtr xDesc, IntPtr x,
        IntPtr dyDesc, IntPtr dy,
        IntPtr convDesc,
        CudnnConvolutionBwdFilterAlgo algo,
        IntPtr workSpace, ulong workSpaceSizeInBytes,
        ref float beta,
        IntPtr dwDesc, IntPtr dw);

    /// <summary>Computes bias gradients.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnConvolutionBackwardBias")]
    public static extern CudnnStatus cudnnConvolutionBackwardBias(
        IntPtr handle,
        ref float alpha,
        IntPtr dyDesc, IntPtr dy,
        ref float beta,
        IntPtr dbDesc, IntPtr db);

    #endregion

    #region Pooling

    /// <summary>Creates a pooling descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreatePoolingDescriptor")]
    public static extern CudnnStatus cudnnCreatePoolingDescriptor(out IntPtr poolingDesc);

    /// <summary>Destroys a pooling descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyPoolingDescriptor")]
    public static extern CudnnStatus cudnnDestroyPoolingDescriptor(IntPtr poolingDesc);

    /// <summary>Sets a 2D pooling descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetPooling2dDescriptor")]
    public static extern CudnnStatus cudnnSetPooling2dDescriptor(
        IntPtr poolingDesc,
        CudnnPoolingMode mode,
        CudnnNanPropagation maxPoolNanOpt,
        int windowHeight, int windowWidth,
        int verticalPadding, int horizontalPadding,
        int verticalStride, int horizontalStride);

    /// <summary>Sets an N-dimensional pooling descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetPoolingNdDescriptor")]
    public static extern CudnnStatus cudnnSetPoolingNdDescriptor(
        IntPtr poolingDesc,
        CudnnPoolingMode mode,
        CudnnNanPropagation maxPoolNanOpt,
        int nbDims,
        int[] windowDimA,
        int[] paddingA,
        int[] strideA);

    /// <summary>Gets the output dimensions for pooling.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetPooling2dForwardOutputDim")]
    public static extern CudnnStatus cudnnGetPooling2dForwardOutputDim(
        IntPtr poolingDesc,
        IntPtr inputTensorDesc,
        out int n, out int c, out int h, out int w);

    /// <summary>Executes pooling forward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnPoolingForward")]
    public static extern CudnnStatus cudnnPoolingForward(
        IntPtr handle,
        IntPtr poolingDesc,
        ref float alpha,
        IntPtr xDesc, IntPtr x,
        ref float beta,
        IntPtr yDesc, IntPtr y);

    /// <summary>Executes pooling backward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnPoolingBackward")]
    public static extern CudnnStatus cudnnPoolingBackward(
        IntPtr handle,
        IntPtr poolingDesc,
        ref float alpha,
        IntPtr yDesc, IntPtr y,
        IntPtr dyDesc, IntPtr dy,
        IntPtr xDesc, IntPtr x,
        ref float beta,
        IntPtr dxDesc, IntPtr dx);

    #endregion

    #region Activation

    /// <summary>Creates an activation descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateActivationDescriptor")]
    public static extern CudnnStatus cudnnCreateActivationDescriptor(out IntPtr activationDesc);

    /// <summary>Destroys an activation descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyActivationDescriptor")]
    public static extern CudnnStatus cudnnDestroyActivationDescriptor(IntPtr activationDesc);

    /// <summary>Sets an activation descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetActivationDescriptor")]
    public static extern CudnnStatus cudnnSetActivationDescriptor(
        IntPtr activationDesc,
        CudnnActivationMode mode,
        CudnnNanPropagation reluNanOpt,
        double coef);  // For clipped ReLU, this is the ceiling

    /// <summary>Executes activation forward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnActivationForward")]
    public static extern CudnnStatus cudnnActivationForward(
        IntPtr handle,
        IntPtr activationDesc,
        ref float alpha,
        IntPtr xDesc, IntPtr x,
        ref float beta,
        IntPtr yDesc, IntPtr y);

    /// <summary>Executes activation backward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnActivationBackward")]
    public static extern CudnnStatus cudnnActivationBackward(
        IntPtr handle,
        IntPtr activationDesc,
        ref float alpha,
        IntPtr yDesc, IntPtr y,
        IntPtr dyDesc, IntPtr dy,
        IntPtr xDesc, IntPtr x,
        ref float beta,
        IntPtr dxDesc, IntPtr dx);

    #endregion

    #region Softmax

    /// <summary>Executes softmax forward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSoftmaxForward")]
    public static extern CudnnStatus cudnnSoftmaxForward(
        IntPtr handle,
        CudnnSoftmaxAlgorithm algo,
        CudnnSoftmaxMode mode,
        ref float alpha,
        IntPtr xDesc, IntPtr x,
        ref float beta,
        IntPtr yDesc, IntPtr y);

    /// <summary>Executes softmax backward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSoftmaxBackward")]
    public static extern CudnnStatus cudnnSoftmaxBackward(
        IntPtr handle,
        CudnnSoftmaxAlgorithm algo,
        CudnnSoftmaxMode mode,
        ref float alpha,
        IntPtr yDesc, IntPtr y,
        IntPtr dyDesc, IntPtr dy,
        ref float beta,
        IntPtr dxDesc, IntPtr dx);

    #endregion

    #region Batch Normalization

    /// <summary>Derives batch normalization parameters tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDeriveBNTensorDescriptor")]
    public static extern CudnnStatus cudnnDeriveBNTensorDescriptor(
        IntPtr derivedBnDesc,
        IntPtr xDesc,
        CudnnBatchNormMode mode);

    /// <summary>Executes batch normalization forward during training.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnBatchNormalizationForwardTraining")]
    public static extern CudnnStatus cudnnBatchNormalizationForwardTraining(
        IntPtr handle,
        CudnnBatchNormMode mode,
        ref float alpha,
        ref float beta,
        IntPtr xDesc, IntPtr x,
        IntPtr yDesc, IntPtr y,
        IntPtr bnScaleBiasMeanVarDesc,
        IntPtr bnScale,
        IntPtr bnBias,
        double exponentialAverageFactor,
        IntPtr resultRunningMean,
        IntPtr resultRunningVariance,
        double epsilon,
        IntPtr resultSaveMean,
        IntPtr resultSaveInvVariance);

    /// <summary>Executes batch normalization forward during inference.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnBatchNormalizationForwardInference")]
    public static extern CudnnStatus cudnnBatchNormalizationForwardInference(
        IntPtr handle,
        CudnnBatchNormMode mode,
        ref float alpha,
        ref float beta,
        IntPtr xDesc, IntPtr x,
        IntPtr yDesc, IntPtr y,
        IntPtr bnScaleBiasMeanVarDesc,
        IntPtr bnScale,
        IntPtr bnBias,
        IntPtr estimatedMean,
        IntPtr estimatedVariance,
        double epsilon);

    /// <summary>Executes batch normalization backward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnBatchNormalizationBackward")]
    public static extern CudnnStatus cudnnBatchNormalizationBackward(
        IntPtr handle,
        CudnnBatchNormMode mode,
        ref float alphaDataDiff,
        ref float betaDataDiff,
        ref float alphaParamDiff,
        ref float betaParamDiff,
        IntPtr xDesc, IntPtr x,
        IntPtr dyDesc, IntPtr dy,
        IntPtr dxDesc, IntPtr dx,
        IntPtr bnScaleBiasDiffDesc,
        IntPtr bnScale,
        IntPtr resultBnScaleDiff,
        IntPtr resultBnBiasDiff,
        double epsilon,
        IntPtr savedMean,
        IntPtr savedInvVariance);

    #endregion

    #region Dropout

    /// <summary>Creates a dropout descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateDropoutDescriptor")]
    public static extern CudnnStatus cudnnCreateDropoutDescriptor(out IntPtr dropoutDesc);

    /// <summary>Destroys a dropout descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyDropoutDescriptor")]
    public static extern CudnnStatus cudnnDestroyDropoutDescriptor(IntPtr dropoutDesc);

    /// <summary>Gets the size of dropout state.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDropoutGetStatesSize")]
    public static extern CudnnStatus cudnnDropoutGetStatesSize(
        IntPtr handle,
        out ulong sizeInBytes);

    /// <summary>Gets the size of dropout reserve space.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDropoutGetReserveSpaceSize")]
    public static extern CudnnStatus cudnnDropoutGetReserveSpaceSize(
        IntPtr xDesc,
        out ulong sizeInBytes);

    /// <summary>Sets the dropout descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetDropoutDescriptor")]
    public static extern CudnnStatus cudnnSetDropoutDescriptor(
        IntPtr dropoutDesc,
        IntPtr handle,
        float dropout,
        IntPtr states,
        ulong stateSizeInBytes,
        ulong seed);

    /// <summary>Executes dropout forward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDropoutForward")]
    public static extern CudnnStatus cudnnDropoutForward(
        IntPtr handle,
        IntPtr dropoutDesc,
        IntPtr xDesc, IntPtr x,
        IntPtr yDesc, IntPtr y,
        IntPtr reserveSpace,
        ulong reserveSpaceSizeInBytes);

    /// <summary>Executes dropout backward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDropoutBackward")]
    public static extern CudnnStatus cudnnDropoutBackward(
        IntPtr handle,
        IntPtr dropoutDesc,
        IntPtr dyDesc, IntPtr dy,
        IntPtr dxDesc, IntPtr dx,
        IntPtr reserveSpace,
        ulong reserveSpaceSizeInBytes);

    #endregion

    #region Reduce Tensor

    /// <summary>Creates a reduce tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateReduceTensorDescriptor")]
    public static extern CudnnStatus cudnnCreateReduceTensorDescriptor(out IntPtr reduceTensorDesc);

    /// <summary>Destroys a reduce tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyReduceTensorDescriptor")]
    public static extern CudnnStatus cudnnDestroyReduceTensorDescriptor(IntPtr reduceTensorDesc);

    /// <summary>Sets a reduce tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetReduceTensorDescriptor")]
    public static extern CudnnStatus cudnnSetReduceTensorDescriptor(
        IntPtr reduceTensorDesc,
        CudnnReduceTensorOp reduceTensorOp,
        CudnnDataType reduceTensorCompType,
        CudnnNanPropagation reduceTensorNanOpt,
        int reduceTensorIndices,  // CUDNN_REDUCE_TENSOR_NO_INDICES = 0
        int reduceTensorIndicesType);  // CUDNN_32BIT_INDICES = 0

    /// <summary>Gets the workspace size for reduce tensor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetReductionWorkspaceSize")]
    public static extern CudnnStatus cudnnGetReductionWorkspaceSize(
        IntPtr handle,
        IntPtr reduceTensorDesc,
        IntPtr aDesc,
        IntPtr cDesc,
        out ulong sizeInBytes);

    /// <summary>Executes reduce tensor operation.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnReduceTensor")]
    public static extern CudnnStatus cudnnReduceTensor(
        IntPtr handle,
        IntPtr reduceTensorDesc,
        IntPtr indices, ulong indicesSizeInBytes,
        IntPtr workspace, ulong workspaceSizeInBytes,
        ref float alpha,
        IntPtr aDesc, IntPtr A,
        ref float beta,
        IntPtr cDesc, IntPtr C);

    #endregion

    #region RNN

    /// <summary>Creates an RNN descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateRNNDescriptor")]
    public static extern CudnnStatus cudnnCreateRNNDescriptor(out IntPtr rnnDesc);

    /// <summary>Destroys an RNN descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyRNNDescriptor")]
    public static extern CudnnStatus cudnnDestroyRNNDescriptor(IntPtr rnnDesc);

    /// <summary>Sets RNN descriptor (v8 API).</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetRNNDescriptor_v8")]
    public static extern CudnnStatus cudnnSetRNNDescriptor_v8(
        IntPtr rnnDesc,
        int algo,       // CUDNN_RNN_ALGO_STANDARD = 0
        CudnnRnnMode cellMode,
        int biasMode,   // CUDNN_RNN_DOUBLE_BIAS = 0
        CudnnDirectionMode dirMode,
        CudnnRnnInputMode inputMode,
        CudnnDataType dataType,
        CudnnDataType mathPrec,
        CudnnMathType mathType,
        int inputSize,
        int hiddenSize,
        int projSize,
        int numLayers,
        IntPtr dropoutDesc,  // Can be IntPtr.Zero
        int auxFlags);

    /// <summary>Gets RNN workspace and reserve space sizes.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetRNNTempSpaceSizes")]
    public static extern CudnnStatus cudnnGetRNNTempSpaceSizes(
        IntPtr handle,
        IntPtr rnnDesc,
        int fMode,  // CUDNN_FWD_MODE_TRAINING = 1
        IntPtr xDesc,
        out ulong workSpaceSize,
        out ulong reserveSpaceSize);

    /// <summary>Gets RNN weight space size.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetRNNWeightSpaceSize")]
    public static extern CudnnStatus cudnnGetRNNWeightSpaceSize(
        IntPtr handle,
        IntPtr rnnDesc,
        out ulong weightSpaceSize);

    #endregion

    #region Multi-Head Attention

    /// <summary>Creates an attention descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateAttnDescriptor")]
    public static extern CudnnStatus cudnnCreateAttnDescriptor(out IntPtr attnDesc);

    /// <summary>Destroys an attention descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyAttnDescriptor")]
    public static extern CudnnStatus cudnnDestroyAttnDescriptor(IntPtr attnDesc);

    /// <summary>Sets an attention descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnSetAttnDescriptor")]
    public static extern CudnnStatus cudnnSetAttnDescriptor(
        IntPtr attnDesc,
        uint attnMode,   // CUDNN_ATTN_QUERYMAP_ALL_TO_ONE, etc.
        int nHeads,
        double smScaler,
        CudnnDataType dataType,
        CudnnDataType computePrec,
        CudnnMathType mathType,
        IntPtr attnDropoutDesc,  // Can be IntPtr.Zero
        IntPtr postDropoutDesc,  // Can be IntPtr.Zero
        int qSize, int kSize, int vSize,
        int qProjSize, int kProjSize, int vProjSize, int oProjSize,
        int qoMaxSeqLength, int kvMaxSeqLength,
        int maxBatchSize,
        int maxBeamSize);

    /// <summary>Gets attention buffer sizes.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetMultiHeadAttnBuffers")]
    public static extern CudnnStatus cudnnGetMultiHeadAttnBuffers(
        IntPtr handle,
        IntPtr attnDesc,
        out ulong weightSizeInBytes,
        out ulong workSpaceSizeInBytes,
        out ulong reserveSpaceSizeInBytes);

    /// <summary>Gets attention weight pointers.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetMultiHeadAttnWeights")]
    public static extern CudnnStatus cudnnGetMultiHeadAttnWeights(
        IntPtr handle,
        IntPtr attnDesc,
        CudnnMultiHeadAttnWeightKind wKind,
        ulong weightSizeInBytes,
        IntPtr weights,
        IntPtr wDesc,
        out IntPtr wAddr);

    /// <summary>Executes multi-head attention forward.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnMultiHeadAttnForward")]
    public static extern CudnnStatus cudnnMultiHeadAttnForward(
        IntPtr handle,
        IntPtr attnDesc,
        int currIdx,
        int[] loWinIdx,
        int[] hiWinIdx,
        int[] devSeqLengthsQO,
        int[] devSeqLengthsKV,
        IntPtr qDesc, IntPtr queries, IntPtr residuals,
        IntPtr kDesc, IntPtr keys,
        IntPtr vDesc, IntPtr values,
        IntPtr oDesc, IntPtr output,
        ulong weightSizeInBytes, IntPtr weights,
        ulong workSpaceSizeInBytes, IntPtr workSpace,
        ulong reserveSpaceSizeInBytes, IntPtr reserveSpace);

    #endregion

    #region Op Tensor

    /// <summary>Creates an op tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnCreateOpTensorDescriptor")]
    public static extern CudnnStatus cudnnCreateOpTensorDescriptor(out IntPtr opTensorDesc);

    /// <summary>Destroys an op tensor descriptor.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnDestroyOpTensorDescriptor")]
    public static extern CudnnStatus cudnnDestroyOpTensorDescriptor(IntPtr opTensorDesc);

    /// <summary>Executes element-wise tensor operation.</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnOpTensor")]
    public static extern CudnnStatus cudnnOpTensor(
        IntPtr handle,
        IntPtr opTensorDesc,
        ref float alpha1,
        IntPtr aDesc, IntPtr A,
        ref float alpha2,
        IntPtr bDesc, IntPtr B,
        ref float beta,
        IntPtr cDesc, IntPtr C);

    #endregion

    #region Transform Tensor

    /// <summary>Transforms tensor format (e.g., NCHW to NHWC).</summary>
    [DllImport(CudnnLibrary, EntryPoint = "cudnnTransformTensor")]
    public static extern CudnnStatus cudnnTransformTensor(
        IntPtr handle,
        ref float alpha,
        IntPtr xDesc, IntPtr x,
        ref float beta,
        IntPtr yDesc, IntPtr y);

    #endregion
}

/// <summary>
/// High-level cuDNN context wrapper with automatic resource management.
/// Provides simplified access to cuDNN operations for neural network layers.
/// </summary>
public sealed class CuDnnContext : IDisposable
{
    // The handle created with the context, and the one the current launch uses (BindStream selects it).
    private IntPtr _primaryHandle;
    private IntPtr _cudnnHandle;
    // One handle per stream, each bound to its stream once (see BindStream).
    private readonly System.Collections.Generic.Dictionary<IntPtr, IntPtr> _handleByStream =
        new System.Collections.Generic.Dictionary<IntPtr, IntPtr>();
    private CudaBlasContext? _blasContext;
    private bool _disposed;
    private static bool _isAvailable;
    private static bool _checkedAvailability;
    private static readonly object _lock = new object();

    /// <summary>
    /// Held from <c>cudnnSetStream</c> through the launch it binds. The stream is a property of the shared handle, so
    /// without this another thread can rebind it in between and the launch lands on that thread's stream — inside its
    /// graph capture (CUDA 900 "operation not permitted when stream is capturing", then 901 for the capturer).
    /// </summary>
    internal object StreamBindingLock { get; } = new object();

    /// <summary>
    /// Makes <see cref="Handle"/> the handle dedicated to <paramref name="stream"/>, creating and binding it on the
    /// stream's first use. Call it holding <see cref="StreamBindingLock"/>, through the launch. A handle is never
    /// rebound: cudnnSetStream records an event on the handle's previous stream to order its internal work, and when
    /// that stream was another thread's graph-capture stream the record joined that capture or, while the capturer was
    /// in cuGraphInstantiate, faulted inside the driver (cudnnSetStream -> cuEventRecord access violation on the CUDA
    /// lane, CudnnStreamBindingRaceTests).
    /// </summary>
    internal void BindStream(IntPtr stream)
    {
        lock (StreamBindingLock)
        {
            if (_handleByStream.TryGetValue(stream, out var handle))
            {
                _cudnnHandle = handle;
                return;
            }
            bool created = _handleByStream.Count > 0;
            if (created)
                CheckStatus(CuDnnNative.cudnnCreate(out handle), "cudnnCreate");
            else
                handle = _primaryHandle;
            var status = CuDnnNative.cudnnSetStream(handle, stream);
            if (status != CuDnnNative.CudnnStatus.Success)
            {
                if (created) CuDnnNative.cudnnDestroy(handle);
                CheckStatus(status, "cudnnSetStream");
            }
            _handleByStream[stream] = handle;
            _cudnnHandle = handle;
        }
    }

    /// <summary>
    /// Creates <paramref name="stream"/>'s handle now without selecting it. A graph capture calls this before it begins:
    /// cudnnCreate is not capture-safe, so the capture stream's handle cannot be created inside the capture.
    /// </summary>
    internal void PrepareStream(IntPtr stream)
    {
        lock (StreamBindingLock)
        {
            var current = _cudnnHandle;
            BindStream(stream);
            _cudnnHandle = current;
        }
    }

    /// <summary>Gets whether cuDNN is available on this system.</summary>
    public static bool IsAvailable
    {
        get
        {
            if (!_checkedAvailability)
            {
                lock (_lock)
                {
                    if (!_checkedAvailability)
                    {
                        _isAvailable = CheckAvailability();
                        _checkedAvailability = true;
                    }
                }
            }
            return _isAvailable;
        }
    }

    /// <summary>Gets the cuDNN version number.</summary>
    public static ulong Version
    {
        get
        {
            try
            {
                return CuDnnNative.cudnnGetVersion();
            }
            catch
            {
                return 0;
            }
        }
    }

    /// <summary>Gets the native cuDNN handle.</summary>
    public IntPtr Handle => _cudnnHandle;

    /// <summary>Gets the CUDA/cuBLAS context for memory operations.</summary>
    public CudaBlasContext BlasContext => _blasContext ?? throw new ObjectDisposedException(nameof(CuDnnContext));

    /// <summary>Creates a new cuDNN context.</summary>
    public CuDnnContext()
    {
        if (!IsAvailable)
            throw new InvalidOperationException("cuDNN is not available on this system.");

        // Create CudaBlasContext which handles CUDA initialization
        _blasContext = new CudaBlasContext();

        // Create cuDNN handle
        var status = CuDnnNative.cudnnCreate(out _primaryHandle);
        _cudnnHandle = _primaryHandle;
        if (status != CuDnnNative.CudnnStatus.Success)
        {
            _blasContext.Dispose();
            _blasContext = null;
            throw new InvalidOperationException($"Failed to create cuDNN handle: {status}");
        }
    }

    // Discriminator ctor for ForCurrentContext (see below). The bool is only
    // there to distinguish this from the public parameterless ctor.
    private CuDnnContext(bool bindToCurrentContext)
    {
        if (!IsAvailable)
            throw new InvalidOperationException("cuDNN is not available on this system.");

        // Bind the handle to the CUDA context ALREADY current on this thread
        // instead of spinning up our own CudaBlasContext. cudnnCreate binds to
        // whatever context is current; if we created a CudaBlasContext first it
        // would switch the current context and the handle would bind to the
        // wrong one — which then fails cudnnSetStream with
        // CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH when the caller hands us its
        // own stream, and would leave cuDNN unable to address the caller's
        // device pointers (device memory is per-context). _blasContext stays
        // null: only the GPU-pointer op variants (Conv2DForwardGpu /
        // ForwardTrainingGpu / ForwardInferenceGpu / BackwardGpu) are valid on
        // such an instance — the host-array helpers that need _blasContext are
        // not.
        _blasContext = null;
        var status = CuDnnNative.cudnnCreate(out _primaryHandle);
        _cudnnHandle = _primaryHandle;
        if (status != CuDnnNative.CudnnStatus.Success)
            throw new InvalidOperationException($"Failed to create cuDNN handle: {status}");
    }

    /// <summary>
    /// Creates a cuDNN context whose handle binds to the CUDA context already
    /// current on the calling thread (e.g. a <c>CudaBackend</c> context pushed
    /// via <c>cuCtxPushCurrent</c>). The handle, the caller's stream, and the
    /// caller's device buffers then share one context — required for
    /// <c>cudnnSetStream</c> and for cuDNN to operate on the caller's device
    /// pointers. Only the GPU-pointer op variants are valid on the result.
    /// </summary>
    public static CuDnnContext ForCurrentContext() => new CuDnnContext(bindToCurrentContext: true);

    /// <summary>Allocates device memory.</summary>
    public CudaDeviceMemory<T> Allocate<T>(long count) where T : unmanaged
    {
        return BlasContext.Allocate<T>(count);
    }

    /// <summary>Copies data from host to device.</summary>
    public void CopyToDevice<T>(CudaDeviceMemory<T> dst, T[] src) where T : unmanaged
    {
        BlasContext.CopyToDevice(dst, src);
    }

    /// <summary>Copies data from device to host.</summary>
    public void CopyToHost<T>(T[] dst, CudaDeviceMemory<T> src) where T : unmanaged
    {
        BlasContext.CopyToHost(dst, src);
    }

    private static bool CheckAvailability()
    {
        try
        {
            if (!CudnnSublibrariesResolvable())
                return false;
            // Try to get version to check if library is loaded
            var version = CuDnnNative.cudnnGetVersion();
            return version > 0;
        }
        catch (DllNotFoundException)
        {
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch
        {
            return false;
        }
    }

    // cuDNN 9's cudnn64_9.dll is a shim: every call, cudnnGetVersion included, loads cudnn_graph64_9.dll and the other
    // sub-libraries with a bare-name LoadLibrary, which searches the application directory and PATH, not the directory
    // the shim came from. When the shim is resolved from runtimes/<rid>/native (a NuGet layout) and the sub-libraries
    // are not on that search path, cuDNN prints "Could not locate cudnn_graph64_9.dll" and terminates the process
    // (exit code 9) -- no exception reaches a catch. So before the first call, on Windows: find the shim's directory and
    // load the sub-libraries from it by full path (a bare-name LoadLibrary then returns the module already loaded); if
    // a required one is in neither that directory nor on the search path, report cuDNN unavailable.
    private static readonly string[] Cudnn9RequiredSublibraries =
        { "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll", "cudnn_heuristic64_9.dll", "cudnn_engines_precompiled64_9.dll" };
    private static readonly string[] Cudnn9OptionalSublibraries =
        { "cudnn_adv64_9.dll", "cudnn_engines_runtime_compiled64_9.dll" };

    [System.Runtime.InteropServices.DllImport("kernel32", CharSet = System.Runtime.InteropServices.CharSet.Unicode, SetLastError = true)]
    private static extern uint GetModuleFileNameW(IntPtr module, System.Text.StringBuilder fileName, uint size);

    private static bool CudnnSublibrariesResolvable()
    {
#if NET5_0_OR_GREATER
        if (!System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
            return true;
        var assembly = typeof(CuDnnNative).Assembly;
        if (!System.Runtime.InteropServices.NativeLibrary.TryLoad("cudnn64_9.dll", assembly, null, out IntPtr shim))
            return true;   // no cuDNN 9: the version probe reports it (DllNotFoundException)
        var path = new System.Text.StringBuilder(1024);
        string? dir = GetModuleFileNameW(shim, path, (uint)path.Capacity) > 0
            ? System.IO.Path.GetDirectoryName(path.ToString())
            : null;
        foreach (string name in Cudnn9RequiredSublibraries)
            if (!LoadBeside(dir, name, assembly))
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"cuDNN 9 at {dir ?? "(unknown directory)"} is missing {name}; cuDNN is reported unavailable instead of letting it terminate the process.");
                return false;
            }
        // cuDNN's engines call cuBLASLt for the CUDA it was built against (cublasLt64_12.dll for a CUDA 12 build), loaded
        // by the same bare name: a NuGet layout ships it beside the shim, off the search path, and a machine with only
        // the CUDA 13 toolkit has no cublasLt64_12 at all. Either way cuDNN printed "Could not locate cublasLt64_12.dll"
        // and terminated the process at the first convolution whose engine needed it. The sub-libraries are loaded, so
        // asking cuDNN its CUDA version is safe here.
        ulong cudart = (ulong)CuDnnNative.cudnnGetCudartVersion();
        if (cudart >= 1000)
        {
            string cublasLt = "cublasLt64_" + (cudart / 1000).ToString(System.Globalization.CultureInfo.InvariantCulture) + ".dll";
            if (!LoadBeside(dir, cublasLt, assembly))
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"cuDNN 9 at {dir ?? "(unknown directory)"} needs {cublasLt}, which is neither beside it nor on the search path; cuDNN is reported unavailable instead of letting it terminate the process.");
                return false;
            }
        }
        // The optional ones are large and loaded by cuDNN only when an API needs them; preload them only where cuDNN's own
        // bare-name load would miss them, i.e. when the shim's directory is neither the application's nor on PATH.
        if (dir is not null && !OnLoaderSearchPath(dir))
            foreach (string name in Cudnn9OptionalSublibraries)
            {
                string full = System.IO.Path.Combine(dir, name);
                if (System.IO.File.Exists(full)) System.Runtime.InteropServices.NativeLibrary.TryLoad(full, out _);
            }
        return true;
#else
        return true;
#endif
    }

#if NET5_0_OR_GREATER
    private static bool OnLoaderSearchPath(string dir)
    {
        static string Norm(string p) => System.IO.Path.GetFullPath(p).TrimEnd(System.IO.Path.DirectorySeparatorChar, System.IO.Path.AltDirectorySeparatorChar);
        string target = Norm(dir);
        if (string.Equals(target, Norm(AppContext.BaseDirectory), StringComparison.OrdinalIgnoreCase)) return true;
        foreach (string entry in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(System.IO.Path.PathSeparator))
        {
            if (string.IsNullOrWhiteSpace(entry)) continue;
            try { if (string.Equals(target, Norm(entry.Trim()), StringComparison.OrdinalIgnoreCase)) return true; }
            catch (ArgumentException) { }
            catch (NotSupportedException) { }
        }
        return false;
    }

    private static bool LoadBeside(string? dir, string name, System.Reflection.Assembly assembly)
    {
        if (dir is not null)
        {
            string full = System.IO.Path.Combine(dir, name);
            if (System.IO.File.Exists(full) && System.Runtime.InteropServices.NativeLibrary.TryLoad(full, out _))
                return true;
        }
        return System.Runtime.InteropServices.NativeLibrary.TryLoad(name, assembly, null, out _);
    }
#endif

    /// <summary>Gets error message for cuDNN status.</summary>
    public static string GetErrorString(CuDnnNative.CudnnStatus status)
    {
        try
        {
            var ptr = CuDnnNative.cudnnGetErrorString(status);
            return ptr != IntPtr.Zero ? Marshal.PtrToStringAnsi(ptr) ?? status.ToString() : status.ToString();
        }
        catch
        {
            return status.ToString();
        }
    }

    /// <summary>Throws if status indicates an error.</summary>
    public static void CheckStatus(CuDnnNative.CudnnStatus status, string operation)
    {
        if (status != CuDnnNative.CudnnStatus.Success)
        {
            throw new InvalidOperationException($"cuDNN {operation} failed: {GetErrorString(status)}");
        }
    }

    /// <summary>Disposes the cuDNN context.</summary>
    public void Dispose()
    {
        if (_disposed) return;

        foreach (var handle in _handleByStream.Values.Where(handle => handle != _primaryHandle))
            CuDnnNative.cudnnDestroy(handle);
        _handleByStream.Clear();
        if (_primaryHandle != IntPtr.Zero)
        {
            CuDnnNative.cudnnDestroy(_primaryHandle);
            _primaryHandle = IntPtr.Zero;
        }
        _cudnnHandle = IntPtr.Zero;

        _blasContext?.Dispose();
        _blasContext = null;

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnContext()
    {
        Dispose();
    }
}

/// <summary>
/// cuDNN tensor descriptor wrapper with automatic resource management.
/// </summary>
public sealed class CuDnnTensorDescriptor : IDisposable
{
    private IntPtr _descriptor;
    private bool _disposed;

    /// <summary>Gets the native descriptor handle.</summary>
    public IntPtr Handle => _descriptor;

    /// <summary>Creates a new tensor descriptor.</summary>
    public CuDnnTensorDescriptor()
    {
        var status = CuDnnNative.cudnnCreateTensorDescriptor(out _descriptor);
        CuDnnContext.CheckStatus(status, "CreateTensorDescriptor");
    }

    /// <summary>Sets the descriptor for a 4D tensor in NCHW format.</summary>
    public void Set4D(CuDnnNative.CudnnDataType dataType, int n, int c, int h, int w)
    {
        var status = CuDnnNative.cudnnSetTensor4dDescriptor(
            _descriptor,
            CuDnnNative.CudnnTensorFormat.NCHW,
            dataType,
            n, c, h, w);
        CuDnnContext.CheckStatus(status, "SetTensor4dDescriptor");
    }

    /// <summary>Sets the descriptor for a 4D tensor with specific format.</summary>
    public void Set4D(CuDnnNative.CudnnTensorFormat format, CuDnnNative.CudnnDataType dataType, int n, int c, int h, int w)
    {
        var status = CuDnnNative.cudnnSetTensor4dDescriptor(
            _descriptor,
            format,
            dataType,
            n, c, h, w);
        CuDnnContext.CheckStatus(status, "SetTensor4dDescriptor");
    }

    /// <summary>Sets the descriptor for an N-dimensional tensor.</summary>
    public void SetNd(CuDnnNative.CudnnDataType dataType, int[] dims, int[] strides)
    {
        var status = CuDnnNative.cudnnSetTensorNdDescriptor(
            _descriptor,
            dataType,
            dims.Length,
            dims,
            strides);
        CuDnnContext.CheckStatus(status, "SetTensorNdDescriptor");
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_descriptor != IntPtr.Zero)
        {
            CuDnnNative.cudnnDestroyTensorDescriptor(_descriptor);
            _descriptor = IntPtr.Zero;
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnTensorDescriptor()
    {
        Dispose();
    }
}

/// <summary>
/// cuDNN filter descriptor wrapper with automatic resource management.
/// </summary>
public sealed class CuDnnFilterDescriptor : IDisposable
{
    private IntPtr _descriptor;
    private bool _disposed;

    /// <summary>Gets the native descriptor handle.</summary>
    public IntPtr Handle => _descriptor;

    /// <summary>Creates a new filter descriptor.</summary>
    public CuDnnFilterDescriptor()
    {
        var status = CuDnnNative.cudnnCreateFilterDescriptor(out _descriptor);
        CuDnnContext.CheckStatus(status, "CreateFilterDescriptor");
    }

    /// <summary>Sets the descriptor for a 4D filter (K output channels, C input channels, H, W).</summary>
    public void Set4D(CuDnnNative.CudnnDataType dataType, int k, int c, int h, int w)
        => Set4D(dataType, k, c, h, w, CuDnnNative.CudnnTensorFormat.NCHW);

    /// <summary>As <see cref="Set4D(CuDnnNative.CudnnDataType, int, int, int, int)"/>, the filter stored in
    /// <paramref name="format"/> (NHWC: [K, H, W, C]).</summary>
    internal void Set4D(CuDnnNative.CudnnDataType dataType, int k, int c, int h, int w, CuDnnNative.CudnnTensorFormat format)
    {
        var status = CuDnnNative.cudnnSetFilter4dDescriptor(
            _descriptor,
            dataType,
            format,
            k, c, h, w);
        CuDnnContext.CheckStatus(status, "SetFilter4dDescriptor");
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_descriptor != IntPtr.Zero)
        {
            CuDnnNative.cudnnDestroyFilterDescriptor(_descriptor);
            _descriptor = IntPtr.Zero;
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnFilterDescriptor()
    {
        Dispose();
    }
}

/// <summary>
/// cuDNN convolution descriptor wrapper with automatic resource management.
/// </summary>
public sealed class CuDnnConvolutionDescriptor : IDisposable
{
    private IntPtr _descriptor;
    private bool _disposed;

    /// <summary>Gets the native descriptor handle.</summary>
    public IntPtr Handle => _descriptor;

    /// <summary>Creates a new convolution descriptor.</summary>
    public CuDnnConvolutionDescriptor()
    {
        var status = CuDnnNative.cudnnCreateConvolutionDescriptor(out _descriptor);
        CuDnnContext.CheckStatus(status, "CreateConvolutionDescriptor");
    }

    /// <summary>Sets the descriptor for a 2D convolution.</summary>
    public void Set2D(int padH, int padW, int strideH, int strideW, int dilationH, int dilationW,
        CuDnnNative.CudnnDataType computeType, bool useTensorCores = true)
    {
        var status = CuDnnNative.cudnnSetConvolution2dDescriptor(
            _descriptor,
            padH, padW,
            strideH, strideW,
            dilationH, dilationW,
            CuDnnNative.CudnnConvolutionMode.CrossCorrelation,
            computeType);
        CuDnnContext.CheckStatus(status, "SetConvolution2dDescriptor");

        // Enable tensor cores if requested
        if (useTensorCores)
        {
            status = CuDnnNative.cudnnSetConvolutionMathType(
                _descriptor,
                CuDnnNative.CudnnMathType.TensorOp);
            // Ignore failure - tensor cores may not be available
        }
    }

    /// <summary>Sets the group count for grouped/depthwise convolutions.</summary>
    public void SetGroupCount(int groupCount)
    {
        var status = CuDnnNative.cudnnSetConvolutionGroupCount(_descriptor, groupCount);
        CuDnnContext.CheckStatus(status, "SetConvolutionGroupCount");
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_descriptor != IntPtr.Zero)
        {
            CuDnnNative.cudnnDestroyConvolutionDescriptor(_descriptor);
            _descriptor = IntPtr.Zero;
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnConvolutionDescriptor()
    {
        Dispose();
    }
}

/// <summary>
/// cuDNN pooling descriptor wrapper with automatic resource management.
/// </summary>
public sealed class CuDnnPoolingDescriptor : IDisposable
{
    private IntPtr _descriptor;
    private bool _disposed;

    /// <summary>Gets the native descriptor handle.</summary>
    public IntPtr Handle => _descriptor;

    /// <summary>Creates a new pooling descriptor.</summary>
    public CuDnnPoolingDescriptor()
    {
        var status = CuDnnNative.cudnnCreatePoolingDescriptor(out _descriptor);
        CuDnnContext.CheckStatus(status, "CreatePoolingDescriptor");
    }

    /// <summary>Sets the descriptor for 2D pooling.</summary>
    public void Set2D(CuDnnNative.CudnnPoolingMode mode, int windowH, int windowW,
        int padH, int padW, int strideH, int strideW)
    {
        var status = CuDnnNative.cudnnSetPooling2dDescriptor(
            _descriptor,
            mode,
            CuDnnNative.CudnnNanPropagation.NotPropagateNan,
            windowH, windowW,
            padH, padW,
            strideH, strideW);
        CuDnnContext.CheckStatus(status, "SetPooling2dDescriptor");
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_descriptor != IntPtr.Zero)
        {
            CuDnnNative.cudnnDestroyPoolingDescriptor(_descriptor);
            _descriptor = IntPtr.Zero;
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnPoolingDescriptor()
    {
        Dispose();
    }
}

/// <summary>
/// cuDNN activation descriptor wrapper with automatic resource management.
/// </summary>
public sealed class CuDnnActivationDescriptor : IDisposable
{
    private IntPtr _descriptor;
    private bool _disposed;

    /// <summary>Gets the native descriptor handle.</summary>
    public IntPtr Handle => _descriptor;

    /// <summary>Creates a new activation descriptor.</summary>
    public CuDnnActivationDescriptor()
    {
        var status = CuDnnNative.cudnnCreateActivationDescriptor(out _descriptor);
        CuDnnContext.CheckStatus(status, "CreateActivationDescriptor");
    }

    /// <summary>Sets the activation mode.</summary>
    public void Set(CuDnnNative.CudnnActivationMode mode, double coef = 0.0)
    {
        var status = CuDnnNative.cudnnSetActivationDescriptor(
            _descriptor,
            mode,
            CuDnnNative.CudnnNanPropagation.NotPropagateNan,
            coef);
        CuDnnContext.CheckStatus(status, "SetActivationDescriptor");
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_descriptor != IntPtr.Zero)
        {
            CuDnnNative.cudnnDestroyActivationDescriptor(_descriptor);
            _descriptor = IntPtr.Zero;
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnActivationDescriptor()
    {
        Dispose();
    }
}

/// <summary>
/// High-level cuDNN activation operations helper. Provides FP16/BF16
/// GPU-pointer entry points for ReLU / Sigmoid / Tanh / Clipped-ReLU
/// activations. Closes the activation gap in #337's mixed-precision
/// coverage — the other ops (Conv2D, BatchNorm, Softmax, Pool2D) all
/// have dtype-parameterised helpers; activations now do too.
/// </summary>
public sealed class CuDnnActivation : IDisposable
{
    private readonly CuDnnContext _context;
    private readonly bool _ownsContext;
    private bool _disposed;

    public CuDnnActivation(CuDnnContext context)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _ownsContext = false;
    }

    public CuDnnActivation()
    {
        _context = new CuDnnContext();
        _ownsContext = true;
    }

    public static bool IsAvailable => CuDnnContext.IsAvailable;

    /// <summary>
    /// Activation forward y = act(x). Operates element-wise; input and
    /// output tensors share shape. Uses fp32 compute for half / bfloat16
    /// data — cuDNN's accuracy-preserving mixed-precision convention.
    /// </summary>
    public void ForwardGpu(
        IntPtr inputDevPtr, IntPtr outputDevPtr,
        int n, int c, int h, int w,
        CuDnnNative.CudnnActivationMode mode,
        double coef = 0.0,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnActivation));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();
        using var actDesc = new CuDnnActivationDescriptor();

        inputDesc.Set4D(dataType, n, c, h, w);
        outputDesc.Set4D(dataType, n, c, h, w);
        actDesc.Set(mode, coef);

        float alpha = 1.0f;
        float beta = 0.0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnActivationForward(
                _context.Handle, actDesc.Handle,
                ref alpha,
                inputDesc.Handle, inputDevPtr,
                ref beta,
                outputDesc.Handle, outputDevPtr);
        CuDnnContext.CheckStatus(status, "ActivationForwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    /// <summary>
    /// Activation backward dX = dY * act'(x). Takes the forward output Y,
    /// dY, and the original input X — cuDNN's signature requires all
    /// three for most activation modes' gradient computation.
    /// </summary>
    public void BackwardGpu(
        IntPtr outputDevPtr, IntPtr gradOutputDevPtr,
        IntPtr inputDevPtr, IntPtr gradInputDevPtr,
        int n, int c, int h, int w,
        CuDnnNative.CudnnActivationMode mode,
        double coef = 0.0,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnActivation));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();
        using var actDesc = new CuDnnActivationDescriptor();

        inputDesc.Set4D(dataType, n, c, h, w);
        outputDesc.Set4D(dataType, n, c, h, w);
        actDesc.Set(mode, coef);

        float alpha = 1.0f;
        float beta = 0.0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnActivationBackward(
                _context.Handle, actDesc.Handle,
                ref alpha,
                outputDesc.Handle, outputDevPtr,
                outputDesc.Handle, gradOutputDevPtr,
                inputDesc.Handle, inputDevPtr,
                ref beta,
                inputDesc.Handle, gradInputDevPtr);
        CuDnnContext.CheckStatus(status, "ActivationBackwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    public void Dispose()
    {
        if (_disposed) return;
        if (_ownsContext) _context.Dispose();
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnActivation()
    {
        Dispose();
    }
}

/// <summary>
/// High-level cuDNN convolution operations helper.
/// Provides simplified API for neural network convolutional layers.
/// </summary>
public sealed partial class CuDnnConvolution : IDisposable
{
    private readonly CuDnnContext _context;
    private readonly bool _ownsContext;
    // Workspace is shared across all Forward/Backward calls on this instance
    // and is resized in-place when a larger size is needed. Serialize the
    // "ensure-workspace + launch-kernel" critical section so a concurrent
    // call can't reallocate the device buffer while another call still has
    // the pointer in flight inside cudnnConvolutionForward.
    private readonly object _workspaceLock = new();

    // cuDNN's heuristic forward algorithm per (n, c, h, w, k, r, s, pads, strides, dilations, groups, data type, math type).
    private readonly System.Collections.Concurrent.ConcurrentDictionary<
        (int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int), CuDnnNative.CudnnConvolutionFwdAlgo>
        _heuristicForward = new();

    // AIDOTNET_CUDNN_FWD_HEURISTIC=0 restores the fixed implicit-precomp GEMM default. Settable for tests.
    internal static bool HeuristicForwardEnabled { get; set; } =
        AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.CudnnForwardHeuristic;

    /// <summary>
    /// The algorithm <see cref="Conv2DForwardGpu"/> runs for this shape when no algorithm is given (a host-side query;
    /// no device memory is touched).
    /// </summary>
    internal CuDnnNative.CudnnConvolutionFwdAlgo DefaultForwardAlgorithm(int n, int c, int h, int w, int k, int filterH,
        int filterW, int padH, int padW, int strideH, int strideW, int dilationH, int dilationW,
        CuDnnNative.CudnnDataType dataType, CuDnnNative.CudnnMathType mathType)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnConvolution));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var filterDesc = new CuDnnFilterDescriptor();
        using var convDesc = new CuDnnConvolutionDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();
        inputDesc.Set4D(dataType, n, c, h, w);
        filterDesc.Set4D(dataType, k, c, filterH, filterW);
        SetConvolution(convDesc, padH, padW, strideH, strideW, dilationH, dilationW, mathType);
        CuDnnContext.CheckStatus(CuDnnNative.cudnnGetConvolution2dForwardOutputDim(convDesc.Handle, inputDesc.Handle,
            filterDesc.Handle, out int on, out int oc, out int oh, out int ow), "GetConvolution2dForwardOutputDim");
        outputDesc.Set4D(dataType, on, oc, oh, ow);
        return HeuristicForwardAlgorithm(inputDesc.Handle, filterDesc.Handle, convDesc.Handle, outputDesc.Handle, mathType,
            (n, c, h, w, k, filterH, filterW, padH, padW, strideH, strideW, dilationH, dilationW, 1, (int)dataType, (int)mathType));
    }

    // The bound the backend's convolution slots put on a cuDNN algorithm's workspace (CudnnCandidateMaxWorkspace).
    internal const ulong HeuristicMaxWorkspace = 256UL << 20;

    /// <summary>
    /// True when cuDNN's <paramref name="algorithm"/> for <paramref name="pass"/> (0 forward, 1 backward data, 2 backward
    /// filter) computes each result as a sum of products over that result's own receptive field: the GEMM, implicit-GEMM
    /// and direct algorithms. The transform-domain ones (FFT, FFT tiling, Winograd fused and non-fused) multiply every
    /// element of a tile by transform coefficients and sum them, so one NaN or infinity reaches results outside its
    /// receptive field (an FFT spreads it to the whole map; a NaN times a zero coefficient is still NaN), and an infinity
    /// can meet its negation (NaN where the direct sum is infinite). The CPU engine's convolution keeps a NaN within its
    /// receptive field, so neither the heuristic default nor a tuned slot may run one of those.
    /// </summary>
    internal static bool KeepsNonFiniteLocal(int pass, int algorithm) => pass switch
    {
        0 => algorithm is (int)CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitGemm
            or (int)CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm
            or (int)CuDnnNative.CudnnConvolutionFwdAlgo.Gemm
            or (int)CuDnnNative.CudnnConvolutionFwdAlgo.Direct,
        1 => algorithm is (int)CuDnnNative.CudnnConvolutionBwdDataAlgo.Algo0
            or (int)CuDnnNative.CudnnConvolutionBwdDataAlgo.Algo1,
        _ => algorithm is (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo0
            or (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo1
            or (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo3,
    };

    /// <summary>
    /// cuDNN's ranked heuristic for the shape (cudnnGetConvolutionForwardAlgorithm_v7, a host-side query): the first
    /// supported result in the requested math type within <see cref="HeuristicMaxWorkspace"/>. Under FMA (strict fp32)
    /// a tensor-op result is never taken. Falls back to implicit-precomp GEMM, the previous fixed default.
    /// </summary>
    private CuDnnNative.CudnnConvolutionFwdAlgo HeuristicForwardAlgorithm(IntPtr x, IntPtr wDesc, IntPtr conv, IntPtr y,
        CuDnnNative.CudnnMathType mathType,
        (int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int) key)
    {
        if (!HeuristicForwardEnabled) return CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm;
        if (_heuristicForward.TryGetValue(key, out var cached)) return cached;
        var chosen = CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm;
        const int requested = (int)CuDnnNative.CudnnConvolutionFwdAlgo.Count * 2;
        int size = Marshal.SizeOf<CuDnnNative.CudnnConvolutionFwdAlgoPerf>();
        IntPtr results = Marshal.AllocHGlobal(size * requested);
        try
        {
            CuDnnNative.CudnnStatus status;
            int returned;
            lock (_context.StreamBindingLock)
                status = CuDnnNative.cudnnGetConvolutionForwardAlgorithm_v7(_context.Handle, x, wDesc, conv, y, requested,
                    out returned, results);
            if (status == CuDnnNative.CudnnStatus.Success)
                for (int i = 0; i < Math.Min(returned, requested); i++)
                {
                    var perf = Marshal.PtrToStructure<CuDnnNative.CudnnConvolutionFwdAlgoPerf>(results + i * size);
                    if (perf.Status != CuDnnNative.CudnnStatus.Success) continue;
                    if (!KeepsNonFiniteLocal(0, (int)perf.Algo)) continue;
                    if ((ulong)perf.Memory > HeuristicMaxWorkspace) continue;
                    bool tensorOp = perf.MathType == CuDnnNative.CudnnMathType.TensorOp
                        || perf.MathType == CuDnnNative.CudnnMathType.TensorOpAllowConversion;
                    if (tensorOp && mathType != CuDnnNative.CudnnMathType.TensorOp
                        && mathType != CuDnnNative.CudnnMathType.TensorOpAllowConversion) continue;
                    chosen = perf.Algo;
                    break;
                }
        }
        catch (EntryPointNotFoundException)
        {
            // A cuDNN without the v7 heuristic: keep the fixed default.
        }
        finally
        {
            Marshal.FreeHGlobal(results);
        }
        lock (_heuristicForward)
        {
            // Keep streams of distinct shapes bounded, including concurrent insertions.
            const int MaxHeuristicForwardEntries = 4096;
            if (_heuristicForward.Count >= MaxHeuristicForwardEntries) _heuristicForward.Clear();
            _heuristicForward[key] = chosen;
        }
        return chosen;
    }
    private readonly List<(IntPtr Pointer, DevicePrimitives.DeviceMemoryHold Memory)> _retiredWorkspaces = new();
    private IntPtr _workspace;
    private ulong _workspaceSize;
    // CudaBackend.CaptureEpoch when the live workspace was allocated.
    private long _workspaceEpoch;
    private bool _disposed;

    /// <summary>Creates a new cuDNN convolution helper with shared context.</summary>
    public CuDnnConvolution(CuDnnContext context)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _ownsContext = false;
    }

    /// <summary>Creates a new cuDNN convolution helper with its own context.</summary>
    public CuDnnConvolution()
    {
        _context = new CuDnnContext();
        _ownsContext = true;
    }

    /// <summary>Gets whether cuDNN convolution is available.</summary>
    public static bool IsAvailable => CuDnnContext.IsAvailable;

    /// <summary>
    /// Performs 2D convolution forward pass.
    /// </summary>
    /// <param name="input">Input tensor [N, C, H, W]</param>
    /// <param name="filter">Filter tensor [K, C, FH, FW]</param>
    /// <param name="n">Batch size</param>
    /// <param name="c">Input channels</param>
    /// <param name="h">Input height</param>
    /// <param name="w">Input width</param>
    /// <param name="k">Output channels (number of filters)</param>
    /// <param name="filterH">Filter height</param>
    /// <param name="filterW">Filter width</param>
    /// <param name="padH">Padding height</param>
    /// <param name="padW">Padding width</param>
    /// <param name="strideH">Stride height</param>
    /// <param name="strideW">Stride width</param>
    /// <returns>Output tensor [N, K, outH, outW]</returns>
    public float[]? Conv2DForward(
        float[] input, float[] filter,
        int n, int c, int h, int w,
        int k, int filterH, int filterW,
        int padH = 0, int padW = 0,
        int strideH = 1, int strideW = 1)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnConvolution));

        try
        {
            // Create descriptors
            using var inputDesc = new CuDnnTensorDescriptor();
            using var filterDesc = new CuDnnFilterDescriptor();
            using var convDesc = new CuDnnConvolutionDescriptor();
            using var outputDesc = new CuDnnTensorDescriptor();

            inputDesc.Set4D(CuDnnNative.CudnnDataType.Float, n, c, h, w);
            filterDesc.Set4D(CuDnnNative.CudnnDataType.Float, k, c, filterH, filterW);
            convDesc.Set2D(padH, padW, strideH, strideW, 1, 1, CuDnnNative.CudnnDataType.Float);

            // Get output dimensions
            int outN, outC, outH, outW;
            var status = CuDnnNative.cudnnGetConvolution2dForwardOutputDim(
                convDesc.Handle, inputDesc.Handle, filterDesc.Handle,
                out outN, out outC, out outH, out outW);
            CuDnnContext.CheckStatus(status, "GetConvolution2dForwardOutputDim");

            outputDesc.Set4D(CuDnnNative.CudnnDataType.Float, outN, outC, outH, outW);

            // Get workspace size (use implicit GEMM algorithm)
            var algo = CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm;
            ulong workspaceSize;
            status = CuDnnNative.cudnnGetConvolutionForwardWorkspaceSize(
                _context.Handle, inputDesc.Handle, filterDesc.Handle,
                convDesc.Handle, outputDesc.Handle, algo, out workspaceSize);

            if (status != CuDnnNative.CudnnStatus.Success)
            {
                // Fall back to GEMM algorithm
                algo = CuDnnNative.CudnnConvolutionFwdAlgo.Gemm;
                status = CuDnnNative.cudnnGetConvolutionForwardWorkspaceSize(
                    _context.Handle, inputDesc.Handle, filterDesc.Handle,
                    convDesc.Handle, outputDesc.Handle, algo, out workspaceSize);
                CuDnnContext.CheckStatus(status, "GetConvolutionForwardWorkspaceSize");
            }

            // Allocate GPU memory
            int inputSize = n * c * h * w;
            int filterSize = k * c * filterH * filterW;
            int outputSize = outN * outC * outH * outW;

            using var gpuInput = _context.Allocate<float>(inputSize);
            using var gpuFilter = _context.Allocate<float>(filterSize);
            using var gpuOutput = _context.Allocate<float>(outputSize);

            _context.CopyToDevice(gpuInput, input);
            _context.CopyToDevice(gpuFilter, filter);

            // Serialize workspace acquisition and the forward launch —
            // same rationale as the GPU-pointer Forward overload below.
            // Without this, a concurrent Forward call on the same
            // CuDnnConvolution instance can realloc the workspace mid-
            // kernel and invalidate our workspace pointer.
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                IntPtr workspace = IntPtr.Zero;
                if (workspaceSize > 0)
                {
                    EnsureWorkspaceUnlocked(workspaceSize);
                    workspace = _workspace;
                }

                // Execute convolution
                float alpha = 1.0f;
                float beta = 0.0f;

                status = CuDnnNative.cudnnConvolutionForward(
                    _context.Handle,
                    ref alpha,
                    inputDesc.Handle, gpuInput.DevicePtr,
                    filterDesc.Handle, gpuFilter.DevicePtr,
                    convDesc.Handle,
                    algo,
                    workspace, workspaceSize,
                    ref beta,
                    outputDesc.Handle, gpuOutput.DevicePtr);
                CuDnnContext.CheckStatus(status, "ConvolutionForward");
            }

            // Copy result back
            var output = new float[outputSize];
            _context.CopyToHost(output, gpuOutput);

            return output;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// GPU-pointer variant of <see cref="Conv2DForward(float[], float[], int, int, int, int, int, int, int, int, int, int, int)"/>:
    /// accepts device pointers + output pointer directly, so no host
    /// round-trip. This is the hot path for
    /// <see cref="Engines.DirectGpu.CUDA.CudaBackend.Conv2D"/> when the
    /// cuDNN auto-dispatch is enabled (issue #201). Caller owns the
    /// device memory and sizing — we only set descriptors, pick an
    /// algorithm, and launch.
    /// </summary>
    /// <param name="inputDevPtr">Device pointer to NCHW input [n, c, h, w] in <paramref name="dataType"/> elements.</param>
    /// <param name="filterDevPtr">Device pointer to NCHW filter [k, c, fh, fw] in <paramref name="dataType"/> elements.</param>
    /// <param name="outputDevPtr">Device pointer to NCHW output [n, k, oh, ow] in <paramref name="dataType"/> elements — caller allocates.</param>
    /// <param name="outputHeight">Expected output height; used to sanity-check against cuDNN's shape calc.</param>
    /// <param name="outputWidth">Expected output width.</param>
    /// <param name="dataType">cuDNN tensor element type for input / filter / output buffers.
    /// Defaults to <see cref="CuDnnNative.CudnnDataType.Float"/> for source compatibility.
    /// <list type="bullet">
    ///   <item><see cref="CuDnnNative.CudnnDataType.Float"/> — fp32 data, fp32 compute. Original behaviour.</item>
    ///   <item><see cref="CuDnnNative.CudnnDataType.Half"/> — fp16 data, fp32 compute (mixed-precision via tensor cores on Volta+, ~2× over fp32 on Ampere+).</item>
    ///   <item><see cref="CuDnnNative.CudnnDataType.BFloat16"/> — bf16 data, fp32 compute (mixed-precision, no loss scaling needed; Ampere+).</item>
    /// </list>
    /// Compute type is always fp32 — matches cuDNN's accuracy-preserving mixed-precision convention.
    /// Closes #337's "FP16/BF16 kernel variants" requirement for Conv2D forward.</param>
    public void Conv2DForwardGpu(
        IntPtr inputDevPtr, IntPtr filterDevPtr, IntPtr outputDevPtr,
        int n, int c, int h, int w,
        int k, int filterH, int filterW,
        int outputHeight, int outputWidth,
        int padH = 0, int padW = 0,
        int strideH = 1, int strideW = 1,
        int dilationH = 1, int dilationW = 1,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float,
        int algorithm = -1, CuDnnNative.CudnnMathType mathType = CuDnnNative.CudnnMathType.TensorOp)
        => Conv2DForwardGpu(inputDevPtr, filterDevPtr, outputDevPtr, n, c, h, w, k, filterH, filterW, outputHeight,
            outputWidth, padH, padW, strideH, strideW, dilationH, dilationW, dataType, algorithm, mathType, outputNhwc: false);

    private readonly struct ConvPlanKey : IEquatable<ConvPlanKey>
    {
        public readonly int Pass; // 0 = fwd, 1 = bwdData, 2 = bwdFilter
        public readonly int N, C, H, W, K, FilterH, FilterW, OutH, OutW;
        public readonly int PadH, PadW, StrideH, StrideW, DilH, DilW;
        public readonly int Flags; // dataType | (outputNhwc << 16) | (deterministic << 17)
        public readonly int Algorithm;
        public readonly int MathType;

        public ConvPlanKey(int pass, int n, int c, int h, int w, int k, int fh, int fw, int oh, int ow,
            int ph, int pw, int sh, int sw, int dh, int dw, int flags, int algorithm, int mathType)
        {
            Pass = pass; N = n; C = c; H = h; W = w; K = k; FilterH = fh; FilterW = fw; OutH = oh; OutW = ow;
            PadH = ph; PadW = pw; StrideH = sh; StrideW = sw; DilH = dh; DilW = dw;
            Flags = flags; Algorithm = algorithm; MathType = mathType;
        }

        public bool Equals(ConvPlanKey o) =>
            Pass == o.Pass && N == o.N && C == o.C && H == o.H && W == o.W && K == o.K &&
            FilterH == o.FilterH && FilterW == o.FilterW && OutH == o.OutH && OutW == o.OutW &&
            PadH == o.PadH && PadW == o.PadW && StrideH == o.StrideH && StrideW == o.StrideW &&
            DilH == o.DilH && DilW == o.DilW && Flags == o.Flags && Algorithm == o.Algorithm && MathType == o.MathType;

        public override bool Equals(object? obj) => obj is ConvPlanKey other && Equals(other);

        public override int GetHashCode()
        {
            unchecked
            {
                int h = Pass;
                h = (h * 397) ^ N; h = (h * 397) ^ C; h = (h * 397) ^ H; h = (h * 397) ^ W;
                h = (h * 397) ^ K; h = (h * 397) ^ FilterH; h = (h * 397) ^ FilterW;
                h = (h * 397) ^ OutH; h = (h * 397) ^ OutW;
                h = (h * 397) ^ PadH; h = (h * 397) ^ PadW;
                h = (h * 397) ^ StrideH; h = (h * 397) ^ StrideW;
                h = (h * 397) ^ DilH; h = (h * 397) ^ DilW;
                h = (h * 397) ^ Flags; h = (h * 397) ^ Algorithm; h = (h * 397) ^ MathType;
                return h;
            }
        }
    }

    private sealed class CachedConvPlan : IDisposable
    {
        public readonly CuDnnTensorDescriptor TensorDesc1;
        public readonly CuDnnFilterDescriptor FilterDesc;
        public readonly CuDnnConvolutionDescriptor ConvDesc;
        public readonly CuDnnTensorDescriptor TensorDesc2;
        public int Algo;
        public ulong WorkspaceSize;

        public CachedConvPlan(CuDnnTensorDescriptor t1, CuDnnFilterDescriptor f, CuDnnConvolutionDescriptor c,
            CuDnnTensorDescriptor t2, int algo, ulong workspaceSize)
        {
            TensorDesc1 = t1; FilterDesc = f; ConvDesc = c; TensorDesc2 = t2;
            Algo = algo; WorkspaceSize = workspaceSize;
        }

        public void Dispose()
        {
            TensorDesc2.Dispose();
            ConvDesc.Dispose();
            FilterDesc.Dispose();
            TensorDesc1.Dispose();
        }
    }

    private readonly System.Collections.Concurrent.ConcurrentDictionary<ConvPlanKey, CachedConvPlan> _convPlanCache = new();
    private const int MaxCachedConvPlans = 2048;

    private bool IsContextStreamCapturing()
    {
        if (CuDnnNative.cudnnGetStream(_context.Handle, out IntPtr stream) != CuDnnNative.CudnnStatus.Success)
            return true;
        return DirectGpu.CUDA.CudaNativeBindings.cuStreamIsCapturing(stream, out int capturing) != CudaResult.Success
            || capturing != 0;
    }

    private CuDnnNative.CudnnConvolutionFwdAlgo FindOrHeuristicForwardAlgorithm(
        IntPtr xDesc, IntPtr xPtr, IntPtr wDesc, IntPtr wPtr, IntPtr convDesc, IntPtr yDesc, IntPtr yPtr,
        CuDnnNative.CudnnMathType mathType,
        (int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int) key)
    {
        if (!HeuristicForwardEnabled) return CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm;
        if (_heuristicForward.TryGetValue(key, out var cached)) return cached;
        if (IsContextStreamCapturing() || DirectGpu.GpuDeterminism.IsActive)
            return HeuristicForwardAlgorithm(xDesc, wDesc, convDesc, yDesc, mathType, key);

        var chosen = CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm;
        const int requested = (int)CuDnnNative.CudnnConvolutionFwdAlgo.Count * 2;
        int size = Marshal.SizeOf<CuDnnNative.CudnnConvolutionFwdAlgoPerf>();
        IntPtr results = Marshal.AllocHGlobal(size * requested);
        bool foundByBenchmark = false;
        try
        {
            // Benchmark on the actual device buffers (like PyTorch cudnn.benchmark=True) when not capturing.
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                const ulong FindWorkspaceBytes = 32UL << 20;
                ulong wsSize = _workspaceSize;
                if (wsSize < FindWorkspaceBytes)
                {
                    try { EnsureWorkspaceUnlocked(FindWorkspaceBytes); wsSize = _workspaceSize; }
                    catch { wsSize = _workspaceSize; }
                }
                var status = CuDnnNative.cudnnFindConvolutionForwardAlgorithmEx(
                    _context.Handle, xDesc, xPtr, wDesc, wPtr, convDesc, yDesc, yPtr,
                    requested, out int returned, results, _workspace, wsSize);
                if (status == CuDnnNative.CudnnStatus.Success)
                {
                    for (int i = 0; i < Math.Min(returned, requested); i++)
                    {
                        var perf = Marshal.PtrToStructure<CuDnnNative.CudnnConvolutionFwdAlgoPerf>(results + i * size);
                        if (perf.Status != CuDnnNative.CudnnStatus.Success) continue;
                        if (!KeepsNonFiniteLocal(0, (int)perf.Algo)) continue;
                        if ((ulong)perf.Memory > HeuristicMaxWorkspace) continue;
                        bool tensorOp = perf.MathType == CuDnnNative.CudnnMathType.TensorOp
                            || perf.MathType == CuDnnNative.CudnnMathType.TensorOpAllowConversion;
                        if (tensorOp && mathType != CuDnnNative.CudnnMathType.TensorOp
                            && mathType != CuDnnNative.CudnnMathType.TensorOpAllowConversion) continue;
                        chosen = perf.Algo;
                        foundByBenchmark = true;
                        break;
                    }
                }
            }
        }
        catch (EntryPointNotFoundException)
        {
            // Fall through to v7 heuristic below.
        }
        finally
        {
            Marshal.FreeHGlobal(results);
        }

        if (!foundByBenchmark)
            return HeuristicForwardAlgorithm(xDesc, wDesc, convDesc, yDesc, mathType, key);

        lock (_heuristicForward)
        {
            const int MaxHeuristicForwardEntries = 4096;
            if (_heuristicForward.Count >= MaxHeuristicForwardEntries) _heuristicForward.Clear();
            _heuristicForward[key] = chosen;
        }
        return chosen;
    }

    private CuDnnNative.CudnnConvolutionBwdDataAlgo FindOrHeuristicBackwardDataAlgorithm(
        IntPtr wDesc, IntPtr wPtr, IntPtr dyDesc, IntPtr dyPtr, IntPtr convDesc, IntPtr dxDesc, IntPtr dxPtr,
        CuDnnNative.CudnnMathType mathType, bool deterministic, bool allowFind = true)
    {
        var chosen = CuDnnNative.CudnnConvolutionBwdDataAlgo.Algo1;
        const int requested = (int)CuDnnNative.CudnnConvolutionBwdDataAlgo.Count * 2;
        int size = Marshal.SizeOf<CuDnnNative.CudnnConvolutionBwdDataAlgoPerf>();
        IntPtr results = Marshal.AllocHGlobal(size * requested);
        try
        {
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                const ulong FindWorkspaceBytes = 32UL << 20;
                ulong wsSize = _workspaceSize;
                CuDnnNative.CudnnStatus status;
                int returned;
                if (allowFind && !IsContextStreamCapturing())
                {
                    if (wsSize < FindWorkspaceBytes)
                    {
                        try { EnsureWorkspaceUnlocked(FindWorkspaceBytes); wsSize = _workspaceSize; }
                        catch { wsSize = _workspaceSize; }
                    }
                    status = CuDnnNative.cudnnFindConvolutionBackwardDataAlgorithmEx(
                        _context.Handle, wDesc, wPtr, dyDesc, dyPtr, convDesc, dxDesc, dxPtr,
                        requested, out returned, results, _workspace, wsSize);
                }
                else
                {
                    status = CuDnnNative.CudnnStatus.NotSupported;
                    returned = 0;
                }
                if (status != CuDnnNative.CudnnStatus.Success)
                {
                    status = CuDnnNative.cudnnGetConvolutionBackwardDataAlgorithm_v7(
                        _context.Handle, wDesc, dyDesc, convDesc, dxDesc, requested, out returned, results);
                }
                if (status == CuDnnNative.CudnnStatus.Success)
                {
                    for (int i = 0; i < Math.Min(returned, requested); i++)
                    {
                        var perf = Marshal.PtrToStructure<CuDnnNative.CudnnConvolutionBwdDataAlgoPerf>(results + i * size);
                        if (perf.Status != CuDnnNative.CudnnStatus.Success) continue;
                        if (!KeepsNonFiniteLocal(1, (int)perf.Algo)) continue;
                        if (deterministic && perf.Algo == CuDnnNative.CudnnConvolutionBwdDataAlgo.Algo0) continue;
                        if ((ulong)perf.Memory > HeuristicMaxWorkspace) continue;
                        bool tensorOp = perf.MathType == CuDnnNative.CudnnMathType.TensorOp
                            || perf.MathType == CuDnnNative.CudnnMathType.TensorOpAllowConversion;
                        if (tensorOp && mathType != CuDnnNative.CudnnMathType.TensorOp
                            && mathType != CuDnnNative.CudnnMathType.TensorOpAllowConversion) continue;
                        chosen = perf.Algo;
                        break;
                    }
                }
            }
        }
        catch (EntryPointNotFoundException)
        {
            // Keep default Algo1.
        }
        finally
        {
            Marshal.FreeHGlobal(results);
        }
        return chosen;
    }

    private CuDnnNative.CudnnConvolutionBwdFilterAlgo FindOrHeuristicBackwardFilterAlgorithm(
        IntPtr xDesc, IntPtr xPtr, IntPtr dyDesc, IntPtr dyPtr, IntPtr convDesc, IntPtr dwDesc, IntPtr dwPtr,
        CuDnnNative.CudnnMathType mathType, bool deterministic, bool allowFind = true)
    {
        var chosen = CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo1;
        const int requested = (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Count * 2;
        int size = Marshal.SizeOf<CuDnnNative.CudnnConvolutionBwdFilterAlgoPerf>();
        IntPtr results = Marshal.AllocHGlobal(size * requested);
        try
        {
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                const ulong FindWorkspaceBytes = 32UL << 20;
                ulong wsSize = _workspaceSize;
                CuDnnNative.CudnnStatus status;
                int returned;
                if (allowFind && !IsContextStreamCapturing())
                {
                    if (wsSize < FindWorkspaceBytes)
                    {
                        try { EnsureWorkspaceUnlocked(FindWorkspaceBytes); wsSize = _workspaceSize; }
                        catch { wsSize = _workspaceSize; }
                    }
                    status = CuDnnNative.cudnnFindConvolutionBackwardFilterAlgorithmEx(
                        _context.Handle, xDesc, xPtr, dyDesc, dyPtr, convDesc, dwDesc, dwPtr,
                        requested, out returned, results, _workspace, wsSize);
                }
                else
                {
                    status = CuDnnNative.CudnnStatus.NotSupported;
                    returned = 0;
                }
                if (status != CuDnnNative.CudnnStatus.Success)
                {
                    status = CuDnnNative.cudnnGetConvolutionBackwardFilterAlgorithm_v7(
                        _context.Handle, xDesc, dyDesc, convDesc, dwDesc, requested, out returned, results);
                }
                if (status == CuDnnNative.CudnnStatus.Success)
                {
                    for (int i = 0; i < Math.Min(returned, requested); i++)
                    {
                        var perf = Marshal.PtrToStructure<CuDnnNative.CudnnConvolutionBwdFilterAlgoPerf>(results + i * size);
                        if (perf.Status != CuDnnNative.CudnnStatus.Success) continue;
                        if (!KeepsNonFiniteLocal(2, (int)perf.Algo)) continue;
                        if (deterministic && (perf.Algo == CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo0
                            || perf.Algo == CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo3)) continue;
                        if ((ulong)perf.Memory > HeuristicMaxWorkspace) continue;
                        bool tensorOp = perf.MathType == CuDnnNative.CudnnMathType.TensorOp
                            || perf.MathType == CuDnnNative.CudnnMathType.TensorOpAllowConversion;
                        if (tensorOp && mathType != CuDnnNative.CudnnMathType.TensorOp
                            && mathType != CuDnnNative.CudnnMathType.TensorOpAllowConversion) continue;
                        chosen = perf.Algo;
                        break;
                    }
                }
            }
        }
        catch (EntryPointNotFoundException)
        {
            // Keep default Algo1.
        }
        finally
        {
            Marshal.FreeHGlobal(results);
        }
        return chosen;
    }

    /// <summary>As the public overload; with <paramref name="outputNhwc"/> the result is written channels-last.</summary>
    internal void Conv2DForwardGpu(
        IntPtr inputDevPtr, IntPtr filterDevPtr, IntPtr outputDevPtr,
        int n, int c, int h, int w,
        int k, int filterH, int filterW,
        int outputHeight, int outputWidth,
        int padH, int padW,
        int strideH, int strideW,
        int dilationH, int dilationW,
        CuDnnNative.CudnnDataType dataType,
        int algorithm, CuDnnNative.CudnnMathType mathType,
        bool outputNhwc)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnConvolution));

        int flags = (int)dataType | (outputNhwc ? 1 << 16 : 0) | (DirectGpu.GpuDeterminism.IsActive ? 1 << 17 : 0);
        var planKey = new ConvPlanKey(0, n, c, h, w, k, filterH, filterW, outputHeight, outputWidth,
            padH, padW, strideH, strideW, dilationH, dilationW, flags, algorithm, (int)mathType);

        CachedConvPlan? plan;
        bool ownedLocally = false;
        if (!_convPlanCache.TryGetValue(planKey, out plan))
        {
            var inputDesc = new CuDnnTensorDescriptor();
            var filterDesc = new CuDnnFilterDescriptor();
            var convDesc = new CuDnnConvolutionDescriptor();
            var outputDesc = new CuDnnTensorDescriptor();
            try
            {
                inputDesc.Set4D(dataType, n, c, h, w);
                filterDesc.Set4D(dataType, k, c, filterH, filterW);
                SetConvolution(convDesc, padH, padW, strideH, strideW, dilationH, dilationW, mathType);

                int cudnnOutN, cudnnOutC, cudnnOutH, cudnnOutW;
                var status = CuDnnNative.cudnnGetConvolution2dForwardOutputDim(
                    convDesc.Handle, inputDesc.Handle, filterDesc.Handle,
                    out cudnnOutN, out cudnnOutC, out cudnnOutH, out cudnnOutW);
                CuDnnContext.CheckStatus(status, "GetConvolution2dForwardOutputDim");
                if (cudnnOutH != outputHeight || cudnnOutW != outputWidth)
                    throw new InvalidOperationException(
                        $"cuDNN output shape {cudnnOutN}x{cudnnOutC}x{cudnnOutH}x{cudnnOutW} " +
                        $"disagrees with caller's expected {n}x{k}x{outputHeight}x{outputWidth}.");

                if (outputNhwc)
                    outputDesc.Set4D(CuDnnNative.CudnnTensorFormat.NHWC, dataType, cudnnOutN, cudnnOutC, cudnnOutH, cudnnOutW);
                else
                    outputDesc.Set4D(dataType, cudnnOutN, cudnnOutC, cudnnOutH, cudnnOutW);

                var algo = algorithm >= 0
                    ? (CuDnnNative.CudnnConvolutionFwdAlgo)algorithm
                    : FindOrHeuristicForwardAlgorithm(inputDesc.Handle, inputDevPtr, filterDesc.Handle, filterDevPtr,
                        convDesc.Handle, outputDesc.Handle, outputDevPtr, mathType,
                        (n, c, h, w, k, filterH, filterW, padH, padW, strideH, strideW, dilationH, dilationW, 1,
                            flags, (int)mathType));
                ulong workspaceSize;
                status = CuDnnNative.cudnnGetConvolutionForwardWorkspaceSize(
                    _context.Handle, inputDesc.Handle, filterDesc.Handle,
                    convDesc.Handle, outputDesc.Handle, algo, out workspaceSize);
                if (status != CuDnnNative.CudnnStatus.Success && algorithm >= 0)
                    throw new NotSupportedException("cuDNN forward algorithm " + algo + " does not support this convolution: " + status);
                if (status != CuDnnNative.CudnnStatus.Success)
                {
                    algo = CuDnnNative.CudnnConvolutionFwdAlgo.Gemm;
                    status = CuDnnNative.cudnnGetConvolutionForwardWorkspaceSize(
                        _context.Handle, inputDesc.Handle, filterDesc.Handle,
                        convDesc.Handle, outputDesc.Handle, algo, out workspaceSize);
                    CuDnnContext.CheckStatus(status, "GetConvolutionForwardWorkspaceSize");
                }

                plan = new CachedConvPlan(inputDesc, filterDesc, convDesc, outputDesc, (int)algo, workspaceSize);
                if (_convPlanCache.Count < MaxCachedConvPlans && _convPlanCache.TryAdd(planKey, plan))
                {
                    ownedLocally = false;
                }
                else if (_convPlanCache.TryGetValue(planKey, out var existing))
                {
                    plan.Dispose();
                    plan = existing;
                }
                else
                {
                    ownedLocally = true;
                }
            }
            catch
            {
                outputDesc.Dispose();
                convDesc.Dispose();
                filterDesc.Dispose();
                inputDesc.Dispose();
                throw;
            }
        }

        try
        {
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                var algo = (CuDnnNative.CudnnConvolutionFwdAlgo)plan.Algo;
                ulong workspaceSize = plan.WorkspaceSize;
                IntPtr workspace = IntPtr.Zero;
                if (workspaceSize > 0)
                {
                    try
                    {
                        EnsureWorkspaceUnlocked(workspaceSize);
                    }
                    catch (InvalidOperationException) when (algorithm < 0 && algo != CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm)
                    {
                        algo = CuDnnNative.CudnnConvolutionFwdAlgo.ImplicitPrecompGemm;
                        var wsStatus = CuDnnNative.cudnnGetConvolutionForwardWorkspaceSize(
                            _context.Handle, plan.TensorDesc1.Handle, plan.FilterDesc.Handle,
                            plan.ConvDesc.Handle, plan.TensorDesc2.Handle, algo, out workspaceSize);
                        CuDnnContext.CheckStatus(wsStatus, "GetConvolutionForwardWorkspaceSize");
                        EnsureWorkspaceUnlocked(workspaceSize, exactSize: true);
                        plan.Algo = (int)algo;
                        plan.WorkspaceSize = workspaceSize;
                    }
                    workspace = workspaceSize > 0 ? _workspace : IntPtr.Zero;
                }

                float alpha = 1.0f;
                float beta = 0.0f;
                var status = CuDnnNative.cudnnConvolutionForward(
                    _context.Handle,
                    ref alpha,
                    plan.TensorDesc1.Handle, inputDevPtr,
                    plan.FilterDesc.Handle, filterDevPtr,
                    plan.ConvDesc.Handle,
                    algo,
                    workspace, workspaceSize,
                    ref beta,
                    plan.TensorDesc2.Handle, outputDevPtr);
                CuDnnContext.CheckStatus(status, "ConvolutionForward");
                DirectGpu.GpuLaunchProbe.OnLaunch();
            }
        }
        finally
        {
            if (ownedLocally) plan.Dispose();
        }
    }

    /// <summary>
    /// GPU-pointer Conv2D backward-data: computes the gradient with respect to
    /// the input, given the gradient with respect to the output and the
    /// filter. Mirrors <see cref="Conv2DForwardGpu"/>'s descriptor + workspace
    /// pattern; produces dX[n, c, h, w].
    /// </summary>
    /// <param name="filterDevPtr">Filter tensor [k, c, fh, fw] in <paramref name="dataType"/> elements.</param>
    /// <param name="gradOutputDevPtr">dY tensor [n, k, oh, ow] in <paramref name="dataType"/> elements.</param>
    /// <param name="gradInputDevPtr">dX tensor [n, c, h, w] — caller allocates.</param>
    /// <param name="dataType">cuDNN element type for filter / dY / dX buffers.
    /// Compute type stays fp32 — accuracy-preserving mixed-precision convention.</param>
    public void Conv2DBackwardDataGpu(
        IntPtr filterDevPtr, IntPtr gradOutputDevPtr, IntPtr gradInputDevPtr,
        int n, int c, int h, int w,
        int k, int filterH, int filterW,
        int outputHeight, int outputWidth,
        int padH = 0, int padW = 0,
        int strideH = 1, int strideW = 1,
        int dilationH = 1, int dilationW = 1,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float,
        int algorithm = -1, CuDnnNative.CudnnMathType mathType = CuDnnNative.CudnnMathType.TensorOp)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnConvolution));

        bool deterministic = DirectGpu.GpuDeterminism.IsActive;
        int flags = (int)dataType | (deterministic ? 1 << 17 : 0);
        var planKey = new ConvPlanKey(1, n, c, h, w, k, filterH, filterW, outputHeight, outputWidth,
            padH, padW, strideH, strideW, dilationH, dilationW, flags, algorithm, (int)mathType);

        CachedConvPlan? plan;
        bool ownedLocally = false;
        if (!_convPlanCache.TryGetValue(planKey, out plan))
        {
            var gradOutputDesc = new CuDnnTensorDescriptor();
            var filterDesc = new CuDnnFilterDescriptor();
            var convDesc = new CuDnnConvolutionDescriptor();
            var gradInputDesc = new CuDnnTensorDescriptor();
            try
            {
                filterDesc.Set4D(dataType, k, c, filterH, filterW);
                gradOutputDesc.Set4D(dataType, n, k, outputHeight, outputWidth);
                gradInputDesc.Set4D(dataType, n, c, h, w);
                SetConvolution(convDesc, padH, padW, strideH, strideW, dilationH, dilationW, mathType);

                var algo = algorithm >= 0
                    ? (CuDnnNative.CudnnConvolutionBwdDataAlgo)algorithm
                    : FindOrHeuristicBackwardDataAlgorithm(filterDesc.Handle, filterDevPtr,
                        gradOutputDesc.Handle, gradOutputDevPtr, convDesc.Handle,
                        gradInputDesc.Handle, gradInputDevPtr, mathType, deterministic,
                        allowFind: _convPlanCache.Count < MaxCachedConvPlans);
                ulong workspaceSize;
                var status = CuDnnNative.cudnnGetConvolutionBackwardDataWorkspaceSize(
                    _context.Handle, filterDesc.Handle, gradOutputDesc.Handle,
                    convDesc.Handle, gradInputDesc.Handle, algo, out workspaceSize);
                if (status != CuDnnNative.CudnnStatus.Success && algorithm >= 0)
                    throw new NotSupportedException("cuDNN backward-data algorithm " + algo + " does not support this convolution: " + status);
                if (status != CuDnnNative.CudnnStatus.Success)
                {
                    algo = CuDnnNative.CudnnConvolutionBwdDataAlgo.Algo0;
                    status = CuDnnNative.cudnnGetConvolutionBackwardDataWorkspaceSize(
                        _context.Handle, filterDesc.Handle, gradOutputDesc.Handle,
                        convDesc.Handle, gradInputDesc.Handle, algo, out workspaceSize);
                    CuDnnContext.CheckStatus(status, "GetConvolutionBackwardDataWorkspaceSize");
                }

                plan = new CachedConvPlan(gradOutputDesc, filterDesc, convDesc, gradInputDesc, (int)algo, workspaceSize);
                if (_convPlanCache.Count < MaxCachedConvPlans && _convPlanCache.TryAdd(planKey, plan))
                {
                    ownedLocally = false;
                }
                else if (_convPlanCache.TryGetValue(planKey, out var existing))
                {
                    plan.Dispose();
                    plan = existing;
                }
                else
                {
                    ownedLocally = true;
                }
            }
            catch
            {
                gradInputDesc.Dispose();
                convDesc.Dispose();
                filterDesc.Dispose();
                gradOutputDesc.Dispose();
                throw;
            }
        }

        try
        {
            var algo = (CuDnnNative.CudnnConvolutionBwdDataAlgo)plan.Algo;
            ulong workspaceSize = plan.WorkspaceSize;
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                IntPtr workspace = IntPtr.Zero;
                if (workspaceSize > 0)
                {
                    EnsureWorkspaceUnlocked(workspaceSize);
                    workspace = _workspace;
                }

                float alpha = 1.0f;
                float beta = 0.0f;
                var status = CuDnnNative.cudnnConvolutionBackwardData(
                    _context.Handle,
                    ref alpha,
                    plan.FilterDesc.Handle, filterDevPtr,
                    plan.TensorDesc1.Handle, gradOutputDevPtr,
                    plan.ConvDesc.Handle,
                    algo,
                    workspace, workspaceSize,
                    ref beta,
                    plan.TensorDesc2.Handle, gradInputDevPtr);
                CuDnnContext.CheckStatus(status, "ConvolutionBackwardData");
                DirectGpu.GpuLaunchProbe.OnLaunch();
            }
        }
        finally
        {
            if (ownedLocally) plan.Dispose();
        }
    }

    /// <summary>
    /// GPU-pointer Conv2D backward-filter: computes the gradient with respect
    /// to the filter, given the input and the gradient with respect to the
    /// output. Produces dW[k, c, fh, fw].
    /// </summary>
    /// <param name="inputDevPtr">Input tensor [n, c, h, w] in <paramref name="dataType"/> elements.</param>
    /// <param name="gradOutputDevPtr">dY tensor [n, k, oh, ow] in <paramref name="dataType"/> elements.</param>
    /// <param name="gradFilterDevPtr">dW tensor [k, c, fh, fw] — caller allocates.</param>
    /// <param name="dataType">cuDNN element type for input / dY / dW buffers.
    /// Compute type stays fp32.</param>
    public void Conv2DBackwardFilterGpu(
        IntPtr inputDevPtr, IntPtr gradOutputDevPtr, IntPtr gradFilterDevPtr,
        int n, int c, int h, int w,
        int k, int filterH, int filterW,
        int outputHeight, int outputWidth,
        int padH = 0, int padW = 0,
        int strideH = 1, int strideW = 1,
        int dilationH = 1, int dilationW = 1,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float,
        int algorithm = -1, CuDnnNative.CudnnMathType mathType = CuDnnNative.CudnnMathType.TensorOp)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnConvolution));

        bool deterministic = DirectGpu.GpuDeterminism.IsActive;
        int flags = (int)dataType | (deterministic ? 1 << 17 : 0);
        var planKey = new ConvPlanKey(2, n, c, h, w, k, filterH, filterW, outputHeight, outputWidth,
            padH, padW, strideH, strideW, dilationH, dilationW, flags, algorithm, (int)mathType);

        CachedConvPlan? plan;
        bool ownedLocally = false;
        if (!_convPlanCache.TryGetValue(planKey, out plan))
        {
            var inputDesc = new CuDnnTensorDescriptor();
            var gradFilterDesc = new CuDnnFilterDescriptor();
            var convDesc = new CuDnnConvolutionDescriptor();
            var gradOutputDesc = new CuDnnTensorDescriptor();
            try
            {
                inputDesc.Set4D(dataType, n, c, h, w);
                gradOutputDesc.Set4D(dataType, n, k, outputHeight, outputWidth);
                gradFilterDesc.Set4D(dataType, k, c, filterH, filterW);
                SetConvolution(convDesc, padH, padW, strideH, strideW, dilationH, dilationW, mathType);

                var algo = algorithm >= 0
                    ? (CuDnnNative.CudnnConvolutionBwdFilterAlgo)algorithm
                    : FindOrHeuristicBackwardFilterAlgorithm(inputDesc.Handle, inputDevPtr,
                        gradOutputDesc.Handle, gradOutputDevPtr, convDesc.Handle,
                        gradFilterDesc.Handle, gradFilterDevPtr, mathType, deterministic,
                        allowFind: _convPlanCache.Count < MaxCachedConvPlans);
                ulong workspaceSize;
                var status = CuDnnNative.cudnnGetConvolutionBackwardFilterWorkspaceSize(
                    _context.Handle, inputDesc.Handle, gradOutputDesc.Handle,
                    convDesc.Handle, gradFilterDesc.Handle, algo, out workspaceSize);
                if (status != CuDnnNative.CudnnStatus.Success && algorithm >= 0)
                    throw new NotSupportedException("cuDNN backward-filter algorithm " + algo + " does not support this convolution: " + status);
                if (status != CuDnnNative.CudnnStatus.Success)
                {
                    algo = CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo0;
                    status = CuDnnNative.cudnnGetConvolutionBackwardFilterWorkspaceSize(
                        _context.Handle, inputDesc.Handle, gradOutputDesc.Handle,
                        convDesc.Handle, gradFilterDesc.Handle, algo, out workspaceSize);
                    CuDnnContext.CheckStatus(status, "GetConvolutionBackwardFilterWorkspaceSize");
                }

                plan = new CachedConvPlan(inputDesc, gradFilterDesc, convDesc, gradOutputDesc, (int)algo, workspaceSize);
                if (_convPlanCache.Count < MaxCachedConvPlans && _convPlanCache.TryAdd(planKey, plan))
                {
                    ownedLocally = false;
                }
                else if (_convPlanCache.TryGetValue(planKey, out var existing))
                {
                    plan.Dispose();
                    plan = existing;
                }
                else
                {
                    ownedLocally = true;
                }
            }
            catch
            {
                gradOutputDesc.Dispose();
                convDesc.Dispose();
                gradFilterDesc.Dispose();
                inputDesc.Dispose();
                throw;
            }
        }

        try
        {
            var algo = (CuDnnNative.CudnnConvolutionBwdFilterAlgo)plan.Algo;
            ulong workspaceSize = plan.WorkspaceSize;
            lock (_context.StreamBindingLock)
            lock (_workspaceLock)
            {
                IntPtr workspace = IntPtr.Zero;
                if (workspaceSize > 0)
                {
                    EnsureWorkspaceUnlocked(workspaceSize);
                    workspace = _workspace;
                }

                float alpha = 1.0f;
                float beta = 0.0f;
                var status = CuDnnNative.cudnnConvolutionBackwardFilter(
                    _context.Handle,
                    ref alpha,
                    plan.TensorDesc1.Handle, inputDevPtr,
                    plan.TensorDesc2.Handle, gradOutputDevPtr,
                    plan.ConvDesc.Handle,
                    algo,
                    workspace, workspaceSize,
                    ref beta,
                    plan.FilterDesc.Handle, gradFilterDevPtr);
                CuDnnContext.CheckStatus(status, "ConvolutionBackwardFilter");
                DirectGpu.GpuLaunchProbe.OnLaunch();
            }
        }
        finally
        {
            if (ownedLocally) plan.Dispose();
        }
    }

    /// <summary>
    /// Grows the workspace if needed. Caller MUST hold <see cref="_workspaceLock"/>;
    /// that invariant is how we serialize resize-vs-in-flight-kernel across
    /// concurrent convolution calls.
    /// </summary>
    // TensorOp is the descriptor's long-standing default (tensor cores where the hardware has them); Fma forces strict
    // fp32 arithmetic, as the backend's precision policy wants for fp32 data outside the explicit TF32 opt-in.
    private static void SetConvolution(CuDnnConvolutionDescriptor convDesc, int padH, int padW, int strideH, int strideW,
        int dilationH, int dilationW, CuDnnNative.CudnnMathType mathType)
    {
        convDesc.Set2D(padH, padW, strideH, strideW, dilationH, dilationW, CuDnnNative.CudnnDataType.Float,
            useTensorCores: mathType == CuDnnNative.CudnnMathType.TensorOp);
        if (mathType != CuDnnNative.CudnnMathType.TensorOp)
            CuDnnContext.CheckStatus(CuDnnNative.cudnnSetConvolutionMathType(convDesc.Handle, mathType),
                "SetConvolutionMathType");
    }

    /// <summary>
    /// The workspace one algorithm needs for a convolution pass (0 forward, 1 backward data, 2 backward filter), or
    /// null when the algorithm does not support it. Builds the descriptors and asks; launches nothing.
    /// </summary>
    public ulong? AlgorithmWorkspace(int pass, int algorithm, int n, int c, int h, int w, int k, int filterH,
        int filterW, int outputHeight, int outputWidth, int padH, int padW, int strideH, int strideW, int dilationH,
        int dilationW, CuDnnNative.CudnnMathType mathType)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnConvolution));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var filterDesc = new CuDnnFilterDescriptor();
        using var convDesc = new CuDnnConvolutionDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();
        var dataType = CuDnnNative.CudnnDataType.Float;
        inputDesc.Set4D(dataType, n, c, h, w);
        filterDesc.Set4D(dataType, k, c, filterH, filterW);
        outputDesc.Set4D(dataType, n, k, outputHeight, outputWidth);
        SetConvolution(convDesc, padH, padW, strideH, strideW, dilationH, dilationW, mathType);
        ulong size;
        var status = pass switch
        {
            0 => CuDnnNative.cudnnGetConvolutionForwardWorkspaceSize(_context.Handle, inputDesc.Handle, filterDesc.Handle,
                convDesc.Handle, outputDesc.Handle, (CuDnnNative.CudnnConvolutionFwdAlgo)algorithm, out size),
            1 => CuDnnNative.cudnnGetConvolutionBackwardDataWorkspaceSize(_context.Handle, filterDesc.Handle,
                outputDesc.Handle, convDesc.Handle, inputDesc.Handle, (CuDnnNative.CudnnConvolutionBwdDataAlgo)algorithm,
                out size),
            _ => CuDnnNative.cudnnGetConvolutionBackwardFilterWorkspaceSize(_context.Handle, inputDesc.Handle,
                outputDesc.Handle, convDesc.Handle, filterDesc.Handle, (CuDnnNative.CudnnConvolutionBwdFilterAlgo)algorithm,
                out size),
        };
        return status == CuDnnNative.CudnnStatus.Success ? size : null;
    }

    /// <summary>The device's memory counters, which count the workspace (PyTorch counts cuDNN's as allocated).</summary>
    internal DevicePrimitives.DeviceMemoryAccount? MemoryAccount { get; set; }

    /// <summary>The release the device's budget runs before refusing workspace growth: the owning backend's, which
    /// frees pooled and unreachable memory as a driver out-of-memory does (and nothing inside a stream capture).</summary>
    internal Action? BudgetReclaim { get; set; }

    private bool WithinBudget(ulong bytes) => MemoryAccount is not { } account || account.TryAdmit((long)bytes, BudgetReclaim, out _);
    private DevicePrimitives.DeviceMemoryHold _workspaceMemory;

    private void EnsureWorkspaceUnlocked(ulong requiredSize, bool exactSize = false)
    {
        if (!TryEnsureWorkspaceUnlocked(requiredSize, exactSize, out var result))
            throw new InvalidOperationException($"Failed to allocate cuDNN workspace: {result}");
    }

    /// <summary>Grows the workspace, retrying at the exact size; returns false (and keeps the current workspace) when even that fails.</summary>
    private bool TryEnsureWorkspaceUnlocked(ulong requiredSize, bool exactSize, out CudaResult result)
    {
        result = CudaResult.Success;
        if (_workspaceSize >= requiredSize) return true;

        // The old workspace is freed when no capture began since it was allocated (below); then the new one is the size
        // required (a twofold growth had DCGAN hold 117 MB for a 61 MB need). Only when the old one must be retired does it
        // grow at least twofold, so the retired workspaces add up to less than the live one. A low-memory fallback
        // requests only its required size.
        bool oldIsFreeable = _workspace == IntPtr.Zero || DirectGpu.CUDA.CudaBackend.CaptureEpoch == _workspaceEpoch;
        ulong size = exactSize || oldIsFreeable ? requiredSize : Math.Max(requiredSize, _workspaceSize * 2);
        // Past this process's GpuMemoryBudget a request is refused as the driver refuses one: out of memory.
        IntPtr grown = IntPtr.Zero;
        AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
        result = WithinBudget(size) ? CuBlasNative.cuMemAlloc(out grown, size) : CudaResult.OutOfMemory;
        if (result == CudaResult.OutOfMemory && size > requiredSize)
        {
            size = requiredSize;
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
            result = WithinBudget(size) ? CuBlasNative.cuMemAlloc(out grown, size) : CudaResult.OutOfMemory;
        }
        if (result != CudaResult.Success)
        {
            DevicePrimitives.DeviceMemoryAccount.SettleAdmission();
            return false;
        }
        DirectGpu.BufferAllocationDiagnostics.RecordCudnnWorkspaceAllocation((long)size);

        // Once a stream capture has begun since the old workspace was allocated, it is retired, not freed: a captured CUDA
        // graph keeps the pointer of every convolution it recorded, so freeing it would have the graph's replays write
        // into memory reused by something else, and a cuMemFree on a capturing thread is itself not permitted during the
        // capture. It stays allocated, keeping its charge until Dispose frees it. With no capture since, no graph can name
        // it: it is freed (cuMemFree waits for the work already queued that uses it). The workspace grows mostly while
        // the autotuner times candidates, before any step is captured; retiring those sizes kept every one of them
        // (a DCGAN step held 211 MiB of cuDNN workspaces, 102 MiB of them outgrown).
        if (_workspace != IntPtr.Zero)
        {
            if (DirectGpu.CUDA.CudaBackend.CaptureEpoch == _workspaceEpoch
                && CuBlasNative.cuMemFree(_workspace) == CudaResult.Success)
                _workspaceMemory.OnFreed();
            else
                _retiredWorkspaces.Add((_workspace, _workspaceMemory));
        }
        _workspaceEpoch = DirectGpu.CUDA.CudaBackend.CaptureEpoch;
        _workspace = grown;
        _workspaceSize = size;
        _workspaceMemory = default;
        _workspaceMemory.OnAllocated(MemoryAccount, (long)size);
        DevicePrimitives.DeviceMemoryAccount.SettleAdmission();
        return true;
    }

    public void Dispose()
    {
        if (_disposed) return;

        foreach (var kv in _convPlanCache)
        {
            try { kv.Value.Dispose(); } catch { }
        }
        _convPlanCache.Clear();
        DisposeChannelsLastPlans();
        if (_workspace != IntPtr.Zero)
        {
            CuBlasNative.cuMemFree(_workspace);
            _workspaceMemory.OnFreed();
            _workspace = IntPtr.Zero;
        }
        foreach (var retired in _retiredWorkspaces)
        {
            CuBlasNative.cuMemFree(retired.Pointer);
            retired.Memory.OnFreed();
        }
        _retiredWorkspaces.Clear();

        if (_ownsContext)
        {
            _context.Dispose();
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnConvolution()
    {
        Dispose();
    }
}

/// <summary>
/// High-level cuDNN pooling operations helper.
/// </summary>
public sealed class CuDnnPooling : IDisposable
{
    private readonly CuDnnContext _context;
    private readonly bool _ownsContext;
    private bool _disposed;

    public CuDnnPooling(CuDnnContext context)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _ownsContext = false;
    }

    public CuDnnPooling()
    {
        _context = new CuDnnContext();
        _ownsContext = true;
    }

    public static bool IsAvailable => CuDnnContext.IsAvailable;

    /// <summary>
    /// Performs 2D max pooling forward pass.
    /// </summary>
    public float[]? MaxPool2DForward(
        float[] input,
        int n, int c, int h, int w,
        int windowH, int windowW,
        int padH = 0, int padW = 0,
        int strideH = 2, int strideW = 2)
    {
        return Pool2DForward(input, n, c, h, w, windowH, windowW, padH, padW, strideH, strideW,
            CuDnnNative.CudnnPoolingMode.Max);
    }

    /// <summary>
    /// Performs 2D average pooling forward pass.
    /// </summary>
    public float[]? AvgPool2DForward(
        float[] input,
        int n, int c, int h, int w,
        int windowH, int windowW,
        int padH = 0, int padW = 0,
        int strideH = 2, int strideW = 2)
    {
        return Pool2DForward(input, n, c, h, w, windowH, windowW, padH, padW, strideH, strideW,
            CuDnnNative.CudnnPoolingMode.AverageCountExcludePadding);
    }

    private float[]? Pool2DForward(
        float[] input,
        int n, int c, int h, int w,
        int windowH, int windowW,
        int padH, int padW,
        int strideH, int strideW,
        CuDnnNative.CudnnPoolingMode mode)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnPooling));

        try
        {
            using var inputDesc = new CuDnnTensorDescriptor();
            using var poolDesc = new CuDnnPoolingDescriptor();
            using var outputDesc = new CuDnnTensorDescriptor();

            inputDesc.Set4D(CuDnnNative.CudnnDataType.Float, n, c, h, w);
            poolDesc.Set2D(mode, windowH, windowW, padH, padW, strideH, strideW);

            // Get output dimensions
            int outN, outC, outH, outW;
            var status = CuDnnNative.cudnnGetPooling2dForwardOutputDim(
                poolDesc.Handle, inputDesc.Handle,
                out outN, out outC, out outH, out outW);
            CuDnnContext.CheckStatus(status, "GetPooling2dForwardOutputDim");

            outputDesc.Set4D(CuDnnNative.CudnnDataType.Float, outN, outC, outH, outW);

            // Allocate GPU memory
            int inputSize = n * c * h * w;
            int outputSize = outN * outC * outH * outW;

            using var gpuInput = _context.Allocate<float>(inputSize);
            using var gpuOutput = _context.Allocate<float>(outputSize);

            _context.CopyToDevice(gpuInput, input);

            float alpha = 1.0f;
            float beta = 0.0f;

            lock (_context.StreamBindingLock)
                status = CuDnnNative.cudnnPoolingForward(
                    _context.Handle,
                    poolDesc.Handle,
                    ref alpha,
                    inputDesc.Handle, gpuInput.DevicePtr,
                    ref beta,
                    outputDesc.Handle, gpuOutput.DevicePtr);
            CuDnnContext.CheckStatus(status, "PoolingForward");

            var output = new float[outputSize];
            _context.CopyToHost(output, gpuOutput);

            return output;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// GPU-pointer Pool2D forward. Mirrors the host-array
    /// <see cref="MaxPool2DForward"/> / <see cref="AvgPool2DForward"/> but
    /// takes device pointers directly. Defaults to fp32; pass
    /// <see cref="CuDnnNative.CudnnDataType.Half"/> /
    /// <see cref="CuDnnNative.CudnnDataType.BFloat16"/> for mixed-precision.
    /// </summary>
    public void ForwardGpu(
        IntPtr inputDevPtr, IntPtr outputDevPtr,
        int n, int c, int h, int w,
        int outputH, int outputW,
        int windowH, int windowW,
        int padH, int padW,
        int strideH, int strideW,
        CuDnnNative.CudnnPoolingMode mode,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnPooling));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();
        using var poolDesc = new CuDnnPoolingDescriptor();

        inputDesc.Set4D(dataType, n, c, h, w);
        outputDesc.Set4D(dataType, n, c, outputH, outputW);
        poolDesc.Set2D(mode, windowH, windowW, padH, padW, strideH, strideW);

        float alpha = 1.0f;
        float beta = 0.0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnPoolingForward(
                _context.Handle,
                poolDesc.Handle,
                ref alpha,
                inputDesc.Handle, inputDevPtr,
                ref beta,
                outputDesc.Handle, outputDevPtr);
        CuDnnContext.CheckStatus(status, "PoolingForwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    /// <summary>
    /// GPU-pointer Pool2D backward. Produces dX from the forward output Y,
    /// dY, and the original input X (cuDNN's pooling-backward signature
    /// needs all three because of MaxPool's argmax tracking).
    /// </summary>
    public void BackwardGpu(
        IntPtr outputDevPtr, IntPtr gradOutputDevPtr,
        IntPtr inputDevPtr, IntPtr gradInputDevPtr,
        int n, int c, int h, int w,
        int outputH, int outputW,
        int windowH, int windowW,
        int padH, int padW,
        int strideH, int strideW,
        CuDnnNative.CudnnPoolingMode mode,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnPooling));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();
        using var poolDesc = new CuDnnPoolingDescriptor();

        inputDesc.Set4D(dataType, n, c, h, w);
        outputDesc.Set4D(dataType, n, c, outputH, outputW);
        poolDesc.Set2D(mode, windowH, windowW, padH, padW, strideH, strideW);

        float alpha = 1.0f;
        float beta = 0.0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnPoolingBackward(
                _context.Handle,
                poolDesc.Handle,
                ref alpha,
                outputDesc.Handle, outputDevPtr,
                outputDesc.Handle, gradOutputDevPtr,
                inputDesc.Handle, inputDevPtr,
                ref beta,
                inputDesc.Handle, gradInputDevPtr);
        CuDnnContext.CheckStatus(status, "PoolingBackwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_ownsContext)
        {
            _context.Dispose();
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnPooling()
    {
        Dispose();
    }
}

/// <summary>
/// High-level cuDNN batch normalization operations helper.
/// </summary>
public sealed class CuDnnBatchNorm : IDisposable
{
    private readonly CuDnnContext _context;
    private readonly bool _ownsContext;
    private bool _disposed;

    public CuDnnBatchNorm(CuDnnContext context)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _ownsContext = false;
    }

    public CuDnnBatchNorm()
    {
        _context = new CuDnnContext();
        _ownsContext = true;
    }

    public static bool IsAvailable => CuDnnContext.IsAvailable;

    /// <summary>
    /// Performs batch normalization inference (no running statistics update).
    /// </summary>
    public float[]? ForwardInference(
        float[] input,
        float[] scale, float[] bias,
        float[] runningMean, float[] runningVariance,
        int n, int c, int h, int w,
        double epsilon = 1e-5)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnBatchNorm));

        try
        {
            using var inputDesc = new CuDnnTensorDescriptor();
            using var outputDesc = new CuDnnTensorDescriptor();
            using var bnDesc = new CuDnnTensorDescriptor();

            inputDesc.Set4D(CuDnnNative.CudnnDataType.Float, n, c, h, w);
            outputDesc.Set4D(CuDnnNative.CudnnDataType.Float, n, c, h, w);

            // Derive BN tensor descriptor
            var status = CuDnnNative.cudnnDeriveBNTensorDescriptor(
                bnDesc.Handle, inputDesc.Handle,
                CuDnnNative.CudnnBatchNormMode.Spatial);
            CuDnnContext.CheckStatus(status, "DeriveBNTensorDescriptor");

            int tensorSize = n * c * h * w;

            using var gpuInput = _context.Allocate<float>(tensorSize);
            using var gpuOutput = _context.Allocate<float>(tensorSize);
            using var gpuScale = _context.Allocate<float>(c);
            using var gpuBias = _context.Allocate<float>(c);
            using var gpuMean = _context.Allocate<float>(c);
            using var gpuVariance = _context.Allocate<float>(c);

            _context.CopyToDevice(gpuInput, input);
            _context.CopyToDevice(gpuScale, scale);
            _context.CopyToDevice(gpuBias, bias);
            _context.CopyToDevice(gpuMean, runningMean);
            _context.CopyToDevice(gpuVariance, runningVariance);

            float alpha = 1.0f;
            float beta = 0.0f;

            lock (_context.StreamBindingLock)
                status = CuDnnNative.cudnnBatchNormalizationForwardInference(
                    _context.Handle,
                    CuDnnNative.CudnnBatchNormMode.Spatial,
                    ref alpha,
                    ref beta,
                    inputDesc.Handle, gpuInput.DevicePtr,
                    outputDesc.Handle, gpuOutput.DevicePtr,
                    bnDesc.Handle,
                    gpuScale.DevicePtr,
                    gpuBias.DevicePtr,
                    gpuMean.DevicePtr,
                    gpuVariance.DevicePtr,
                    epsilon);
            CuDnnContext.CheckStatus(status, "BatchNormalizationForwardInference");

            var output = new float[tensorSize];
            _context.CopyToHost(output, gpuOutput);

            return output;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// GPU-pointer variant of <see cref="ForwardInference"/>. No host
    /// round-trip — all tensors are already resident on the device and
    /// the caller owns output allocation. Called from
    /// <c>CudaBackend.BatchNorm</c> when the cuDNN dispatch is enabled.
    /// </summary>
    public void ForwardInferenceGpu(
        IntPtr inputDevPtr, IntPtr outputDevPtr,
        IntPtr scaleDevPtr, IntPtr biasDevPtr,
        IntPtr runningMeanDevPtr, IntPtr runningVarDevPtr,
        int n, int c, int h, int w, double epsilon = 1e-5,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnBatchNorm));
        using var xDesc = new CuDnnTensorDescriptor();
        using var bnDesc = new CuDnnTensorDescriptor();

        xDesc.Set4D(dataType, n, c, h, w);
        var dStatus = CuDnnNative.cudnnDeriveBNTensorDescriptor(
            bnDesc.Handle, xDesc.Handle, CuDnnNative.CudnnBatchNormMode.Spatial);
        CuDnnContext.CheckStatus(dStatus, "DeriveBNTensorDescriptor");

        float alpha = 1f, beta = 0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnBatchNormalizationForwardInference(
                _context.Handle,
                CuDnnNative.CudnnBatchNormMode.Spatial,
                ref alpha, ref beta,
                xDesc.Handle, inputDevPtr,
                xDesc.Handle, outputDevPtr,
                bnDesc.Handle,
                scaleDevPtr, biasDevPtr,
                runningMeanDevPtr, runningVarDevPtr,
                epsilon);
        CuDnnContext.CheckStatus(status, "BatchNormalizationForwardInferenceGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    /// <summary>
    /// GPU-pointer training-mode BatchNorm. Writes saved mean / inv-var
    /// for the backward pass and updates running stats in place.
    /// Pass <paramref name="dataType"/> = <see cref="CuDnnNative.CudnnDataType.Half"/>
    /// or <see cref="CuDnnNative.CudnnDataType.BFloat16"/> for mixed-precision
    /// training; scale/bias/running-stats remain fp32 per
    /// <see cref="CuDnnNative.cudnnDeriveBNTensorDescriptor"/>'s convention.
    /// </summary>
    public void ForwardTrainingGpu(
        IntPtr inputDevPtr, IntPtr outputDevPtr,
        IntPtr scaleDevPtr, IntPtr biasDevPtr,
        IntPtr runningMeanDevPtr, IntPtr runningVarDevPtr,
        IntPtr saveMeanDevPtr, IntPtr saveInvVarDevPtr,
        int n, int c, int h, int w, double epsilon = 1e-5, double momentum = 0.1,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnBatchNorm));
        using var xDesc = new CuDnnTensorDescriptor();
        using var bnDesc = new CuDnnTensorDescriptor();

        xDesc.Set4D(dataType, n, c, h, w);
        var dStatus = CuDnnNative.cudnnDeriveBNTensorDescriptor(
            bnDesc.Handle, xDesc.Handle, CuDnnNative.CudnnBatchNormMode.Spatial);
        CuDnnContext.CheckStatus(dStatus, "DeriveBNTensorDescriptor");

        float alpha = 1f, beta = 0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnBatchNormalizationForwardTraining(
                _context.Handle,
                CuDnnNative.CudnnBatchNormMode.Spatial,
                ref alpha, ref beta,
                xDesc.Handle, inputDevPtr,
                xDesc.Handle, outputDevPtr,
                bnDesc.Handle,
                scaleDevPtr, biasDevPtr,
                momentum,
                runningMeanDevPtr, runningVarDevPtr,
                epsilon,
                saveMeanDevPtr, saveInvVarDevPtr);
        CuDnnContext.CheckStatus(status, "BatchNormalizationForwardTrainingGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    /// <summary>
    /// GPU-pointer BatchNorm backward. Produces dX / dScale / dBias
    /// given dY and the saved forward stats.
    /// </summary>
    public void BackwardGpu(
        IntPtr inputDevPtr, IntPtr gradOutputDevPtr, IntPtr gradInputDevPtr,
        IntPtr scaleDevPtr, IntPtr gradScaleDevPtr, IntPtr gradBiasDevPtr,
        IntPtr savedMeanDevPtr, IntPtr savedInvVarDevPtr,
        int n, int c, int h, int w, double epsilon = 1e-5,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnBatchNorm));
        using var xDesc = new CuDnnTensorDescriptor();
        using var bnDesc = new CuDnnTensorDescriptor();

        xDesc.Set4D(dataType, n, c, h, w);
        var dStatus = CuDnnNative.cudnnDeriveBNTensorDescriptor(
            bnDesc.Handle, xDesc.Handle, CuDnnNative.CudnnBatchNormMode.Spatial);
        CuDnnContext.CheckStatus(dStatus, "DeriveBNTensorDescriptor");

        float alphaD = 1f, betaD = 0f, alphaP = 1f, betaP = 0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnBatchNormalizationBackward(
                _context.Handle,
                CuDnnNative.CudnnBatchNormMode.Spatial,
                ref alphaD, ref betaD, ref alphaP, ref betaP,
                xDesc.Handle, inputDevPtr,
                xDesc.Handle, gradOutputDevPtr,
                xDesc.Handle, gradInputDevPtr,
                bnDesc.Handle,
                scaleDevPtr,
                gradScaleDevPtr, gradBiasDevPtr,
                epsilon,
                savedMeanDevPtr, savedInvVarDevPtr);
        CuDnnContext.CheckStatus(status, "BatchNormalizationBackwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_ownsContext)
        {
            _context.Dispose();
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnBatchNorm()
    {
        Dispose();
    }
}

/// <summary>
/// High-level cuDNN softmax operations helper.
/// </summary>
public sealed class CuDnnSoftmax : IDisposable
{
    private readonly CuDnnContext _context;
    private readonly bool _ownsContext;
    private bool _disposed;

    public CuDnnSoftmax(CuDnnContext context)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _ownsContext = false;
    }

    public CuDnnSoftmax()
    {
        _context = new CuDnnContext();
        _ownsContext = true;
    }

    public static bool IsAvailable => CuDnnContext.IsAvailable;

    /// <summary>
    /// Performs softmax forward pass over the channel dimension.
    /// </summary>
    public float[]? Forward(float[] input, int n, int c, int h = 1, int w = 1)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnSoftmax));

        try
        {
            using var inputDesc = new CuDnnTensorDescriptor();
            using var outputDesc = new CuDnnTensorDescriptor();

            inputDesc.Set4D(CuDnnNative.CudnnDataType.Float, n, c, h, w);
            outputDesc.Set4D(CuDnnNative.CudnnDataType.Float, n, c, h, w);

            int tensorSize = n * c * h * w;

            using var gpuInput = _context.Allocate<float>(tensorSize);
            using var gpuOutput = _context.Allocate<float>(tensorSize);

            _context.CopyToDevice(gpuInput, input);

            float alpha = 1.0f;
            float beta = 0.0f;

            CuDnnNative.CudnnStatus status;
            lock (_context.StreamBindingLock)
                status = CuDnnNative.cudnnSoftmaxForward(
                    _context.Handle,
                    CuDnnNative.CudnnSoftmaxAlgorithm.Accurate,
                    CuDnnNative.CudnnSoftmaxMode.Channel,
                    ref alpha,
                    inputDesc.Handle, gpuInput.DevicePtr,
                    ref beta,
                    outputDesc.Handle, gpuOutput.DevicePtr);
            CuDnnContext.CheckStatus(status, "SoftmaxForward");

            var output = new float[tensorSize];
            _context.CopyToHost(output, gpuOutput);

            return output;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// GPU-pointer Softmax forward (channel-mode, accurate algorithm).
    /// Mirrors <see cref="Forward(float[], int, int, int, int)"/> but
    /// takes device pointers directly — no host round-trip.
    /// </summary>
    /// <param name="inputDevPtr">Input [n, c, h, w] in <paramref name="dataType"/> elements.</param>
    /// <param name="outputDevPtr">Output [n, c, h, w] — caller allocates.</param>
    /// <param name="dataType">cuDNN element type. Compute is implicit per cuDNN's
    /// Softmax contract (fp32 accumulators for fp16 inputs).</param>
    public void ForwardGpu(
        IntPtr inputDevPtr, IntPtr outputDevPtr,
        int n, int c, int h = 1, int w = 1,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnSoftmax));
        using var inputDesc = new CuDnnTensorDescriptor();
        using var outputDesc = new CuDnnTensorDescriptor();

        inputDesc.Set4D(dataType, n, c, h, w);
        outputDesc.Set4D(dataType, n, c, h, w);

        float alpha = 1.0f;
        float beta = 0.0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnSoftmaxForward(
                _context.Handle,
                CuDnnNative.CudnnSoftmaxAlgorithm.Accurate,
                CuDnnNative.CudnnSoftmaxMode.Channel,
                ref alpha,
                inputDesc.Handle, inputDevPtr,
                ref beta,
                outputDesc.Handle, outputDevPtr);
        CuDnnContext.CheckStatus(status, "SoftmaxForwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    /// <summary>
    /// GPU-pointer Softmax backward: computes dX given the forward output Y
    /// and dY. cuDNN's softmax-backward takes Y (not X) per its API contract.
    /// </summary>
    /// <param name="outputDevPtr">Forward output Y [n, c, h, w].</param>
    /// <param name="gradOutputDevPtr">dY [n, c, h, w].</param>
    /// <param name="gradInputDevPtr">dX [n, c, h, w] — caller allocates.</param>
    public void BackwardGpu(
        IntPtr outputDevPtr, IntPtr gradOutputDevPtr, IntPtr gradInputDevPtr,
        int n, int c, int h = 1, int w = 1,
        CuDnnNative.CudnnDataType dataType = CuDnnNative.CudnnDataType.Float)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CuDnnSoftmax));
        using var yDesc = new CuDnnTensorDescriptor();
        using var dyDesc = new CuDnnTensorDescriptor();
        using var dxDesc = new CuDnnTensorDescriptor();

        yDesc.Set4D(dataType, n, c, h, w);
        dyDesc.Set4D(dataType, n, c, h, w);
        dxDesc.Set4D(dataType, n, c, h, w);

        float alpha = 1.0f;
        float beta = 0.0f;
        CuDnnNative.CudnnStatus status;
        lock (_context.StreamBindingLock)
            status = CuDnnNative.cudnnSoftmaxBackward(
                _context.Handle,
                CuDnnNative.CudnnSoftmaxAlgorithm.Accurate,
                CuDnnNative.CudnnSoftmaxMode.Channel,
                ref alpha,
                yDesc.Handle, outputDevPtr,
                dyDesc.Handle, gradOutputDevPtr,
                ref beta,
                dxDesc.Handle, gradInputDevPtr);
        CuDnnContext.CheckStatus(status, "SoftmaxBackwardGpu");
        DirectGpu.GpuLaunchProbe.OnLaunch();   // a cuDNN dispatch is GPU work: count it, as the residency probe expects
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_ownsContext)
        {
            _context.Dispose();
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuDnnSoftmax()
    {
        Dispose();
    }
}
