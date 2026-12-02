// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Channels-last 16-bit convolutions through cuDNN's backend (graph) API: the engines its heuristics rank, each timed
// on the pass's first call, as PyTorch's benchmark mode does through cudnn_frontend (#1751).
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;

namespace AiDotNet.Tensors.Engines;

public static partial class CuDnnNative
{
    // cudnn_graph.h (cuDNN 9; the same values in cuDNN 8's cudnn_backend.h).
    internal const int BackendConvolutionDescriptor = 1, BackendEngineDescriptor = 2, BackendEngineCfgDescriptor = 3,
        BackendEngineHeurDescriptor = 4, BackendExecutionPlanDescriptor = 5, BackendConvolutionForwardDescriptor = 10,
        BackendConvolutionBackwardFilterDescriptor = 11, BackendConvolutionBackwardDataDescriptor = 12,
        BackendOperationGraphDescriptor = 15, BackendVariantPackDescriptor = 16, BackendTensorDescriptor = 17;

    internal const int TypeHandle = 0, TypeDataType = 1, TypeInt64 = 3, TypeFloat = 4, TypeVoidPtr = 6,
        TypeConvolutionMode = 7, TypeHeurMode = 8, TypeNumericalNote = 11, TypeBackendDescriptor = 15;

    internal const int AttrConvCompType = 100, AttrConvMode = 101, AttrConvDilations = 102, AttrConvFilterStrides = 103,
        AttrConvPostPaddings = 104, AttrConvPrePaddings = 105, AttrConvSpatialDims = 106,
        AttrEngineHeurMode = 200, AttrEngineHeurOperationGraph = 201, AttrEngineHeurResults = 202,
        AttrEngineCfgEngine = 300, AttrPlanHandle = 400, AttrPlanEngineConfig = 401, AttrPlanWorkspaceSize = 402,
        AttrOpConvForwardAlpha = 700, AttrOpConvBwdDataAlpha = 706, AttrOpConvBwdFilterAlpha = 712,
        AttrOpGraphHandle = 800, AttrOpGraphOps = 801,
        AttrTensorByteAlignment = 900, AttrTensorDataType = 901, AttrTensorDimensions = 902, AttrTensorStrides = 903,
        AttrTensorUniqueId = 906,
        AttrVariantPackUniqueIds = 1000, AttrVariantPackDataPointers = 1001, AttrVariantPackWorkspace = 1003,
        AttrEngineNumericalNote = 1303;

    internal const long HeurModeInstant = 0, HeurModeFallback = 2;
    internal const int NoteTensorCore = 0, NoteDownConvertInputs = 1, NoteReducedPrecisionReduction = 2,
        NoteFft = 3, NoteNondeterministic = 4, NoteWinograd = 5, NoteWinogradTile4x4 = 6, NoteWinogradTile6x6 = 7,
        NoteWinogradTile13x13 = 8;

    [DllImport(CudnnLibrary, EntryPoint = "cudnnBackendCreateDescriptor")]
    internal static extern CudnnStatus cudnnBackendCreateDescriptor(int descriptorType, out IntPtr descriptor);

    [DllImport(CudnnLibrary, EntryPoint = "cudnnBackendDestroyDescriptor")]
    internal static extern CudnnStatus cudnnBackendDestroyDescriptor(IntPtr descriptor);

    [DllImport(CudnnLibrary, EntryPoint = "cudnnBackendFinalize")]
    internal static extern CudnnStatus cudnnBackendFinalize(IntPtr descriptor);

    [DllImport(CudnnLibrary, EntryPoint = "cudnnBackendSetAttribute")]
    internal static extern CudnnStatus cudnnBackendSetAttribute(IntPtr descriptor, int attributeName, int attributeType,
        long elementCount, IntPtr arrayOfElements);

    [DllImport(CudnnLibrary, EntryPoint = "cudnnBackendGetAttribute")]
    internal static extern CudnnStatus cudnnBackendGetAttribute(IntPtr descriptor, int attributeName, int attributeType,
        long requestedElementCount, out long elementCount, IntPtr arrayOfElements);

    [DllImport(CudnnLibrary, EntryPoint = "cudnnBackendExecute")]
    internal static extern CudnnStatus cudnnBackendExecute(IntPtr handle, IntPtr executionPlan, IntPtr variantPack);

    [DllImport(CudnnLibrary, EntryPoint = "cudnnGetStream")]
    internal static extern CudnnStatus cudnnGetStream(IntPtr handle, out IntPtr stream);
}

public sealed partial class CuDnnConvolution
{
    /// <summary>
    /// Tests and A/B measurement: false runs 16-bit channels-last passes on the legacy API's measured algorithm only.
    /// </summary>
    internal static bool ChannelsLastEnginePlans { get; set; } = true;

    /// <summary>Engine plans timed for channels-last passes (tests).</summary>
    internal static long ChannelsLastEnginePlansBuilt => System.Threading.Interlocked.Read(ref s_channelsLastEnginePlansBuilt);
    private static long s_channelsLastEnginePlansBuilt;

    private static void CountEnginePlanBuilt() => System.Threading.Interlocked.Increment(ref s_channelsLastEnginePlansBuilt);

    /// <summary>Channels-last passes offered to the backend API's engines (tests): each is either built into a timed plan
    /// (<see cref="ChannelsLastEnginePlansBuilt"/>) or left to the legacy algorithm.</summary>
    internal static long ChannelsLastEnginePlansTried => System.Threading.Interlocked.Read(ref s_channelsLastEnginePlansTried);
    private static long s_channelsLastEnginePlansTried;

    private static void CountEnginePlanTried() => System.Threading.Interlocked.Increment(ref s_channelsLastEnginePlansTried);

    // Heuristic and fallback engine configurations timed per pass: the instant heuristic's leaders cover the fastest
    // kernels (cuDNN's CUTLASS and xmma implicit GEMMs), the fallback list the engines it does not rank.
    private const int HeuristicCandidates = 64, FallbackCandidates = 16;

    // The byte alignment the plans are built for; a launch whose buffers are not aligned so runs the legacy algorithm.
    private const long EngineAlignment = 16;

    // Tensor unique ids in the graphs: the input-side (x or dx), the filter (w or dw) and the output-side (y or dy).
    private const long UidInput = 'x', UidFilter = 'w', UidOutput = 'y';

    /// <summary>
    /// A finalized execution plan of one pass and the descriptors it was built from, with the variant pack of the last
    /// buffers it ran (a compiled step replays the same ones, so it is built once there).
    /// </summary>
    private sealed class ChannelsLastEnginePlan : IDisposable
    {
        internal readonly List<IntPtr> Descriptors = new();
        internal IntPtr Plan;
        internal ulong Workspace;
        internal IntPtr VariantPack;
        internal IntPtr PackA, PackB, PackC, PackWorkspace;
        internal float Milliseconds;

        public void Dispose()
        {
            DestroyVariantPack();
            if (Plan != IntPtr.Zero) CuDnnNative.cudnnBackendDestroyDescriptor(Plan);
            Plan = IntPtr.Zero;
            for (int i = Descriptors.Count - 1; i >= 0; i--) CuDnnNative.cudnnBackendDestroyDescriptor(Descriptors[i]);
            Descriptors.Clear();
        }

        internal void DestroyVariantPack()
        {
            if (VariantPack != IntPtr.Zero) CuDnnNative.cudnnBackendDestroyDescriptor(VariantPack);
            VariantPack = IntPtr.Zero;
        }
    }

    private static bool Aligned(IntPtr pointer) => (pointer.ToInt64() & (EngineAlignment - 1)) == 0;

    private static unsafe void SetAttribute(IntPtr descriptor, int name, int type, long count, void* values)
    {
        var status = CuDnnNative.cudnnBackendSetAttribute(descriptor, name, type, count, (IntPtr)values);
        if (status != CuDnnNative.CudnnStatus.Success)
            throw new InvalidOperationException($"cudnnBackendSetAttribute({name}) failed: {status}");
    }

    private static IntPtr CreateDescriptor(int type, List<IntPtr> owned)
    {
        var status = CuDnnNative.cudnnBackendCreateDescriptor(type, out var descriptor);
        if (status != CuDnnNative.CudnnStatus.Success)
            throw new InvalidOperationException($"cudnnBackendCreateDescriptor({type}) failed: {status}");
        owned.Add(descriptor);
        return descriptor;
    }

    private static void FinalizeDescriptor(IntPtr descriptor, string what)
    {
        var status = CuDnnNative.cudnnBackendFinalize(descriptor);
        if (status != CuDnnNative.CudnnStatus.Success)
            throw new InvalidOperationException($"cudnnBackendFinalize({what}) failed: {status}");
    }

    // A 4-D tensor in the logical (n, c, h, w) order with the strides of its layout.
    private static unsafe IntPtr BackendTensor(long uid, CuDnnNative.CudnnDataType dataType, int n, int c, int h, int w,
        bool nhwc, List<IntPtr> owned)
    {
        var tensor = CreateDescriptor(CuDnnNative.BackendTensorDescriptor, owned);
        long* dims = stackalloc long[] { n, c, h, w };
        long* strides = stackalloc long[4];
        if (nhwc) { strides[0] = (long)h * w * c; strides[1] = 1; strides[2] = (long)w * c; strides[3] = c; }
        else { strides[0] = (long)c * h * w; strides[1] = (long)h * w; strides[2] = w; strides[3] = 1; }
        int type = (int)dataType;
        long alignment = EngineAlignment;
        SetAttribute(tensor, CuDnnNative.AttrTensorDataType, CuDnnNative.TypeDataType, 1, &type);
        SetAttribute(tensor, CuDnnNative.AttrTensorDimensions, CuDnnNative.TypeInt64, 4, dims);
        SetAttribute(tensor, CuDnnNative.AttrTensorStrides, CuDnnNative.TypeInt64, 4, strides);
        SetAttribute(tensor, CuDnnNative.AttrTensorUniqueId, CuDnnNative.TypeInt64, 1, &uid);
        SetAttribute(tensor, CuDnnNative.AttrTensorByteAlignment, CuDnnNative.TypeInt64, 1, &alignment);
        FinalizeDescriptor(tensor, "tensor");
        return tensor;
    }

    /// <summary>
    /// The pass's operation graph (one convolution, alpha 1 and beta 0 as the legacy launch), or null when cuDNN's
    /// backend API cannot describe it.
    /// </summary>
    private unsafe IntPtr BuildConvolutionGraph(int pass, int n, int channels, int h, int w, int k, int filterH,
        int filterW, int outputHeight, int outputWidth, int padH, int padW, int strideH, int strideW, int dilationH,
        int dilationW, bool inputNhwc, bool outputNhwc, bool filterNhwc, CuDnnNative.CudnnDataType dataType,
        List<IntPtr> owned)
    {
        var x = BackendTensor(UidInput, dataType, n, channels, h, w, inputNhwc, owned);
        var filter = BackendTensor(UidFilter, dataType, k, channels, filterH, filterW, filterNhwc, owned);
        var y = BackendTensor(UidOutput, dataType, n, k, outputHeight, outputWidth, outputNhwc, owned);

        var conv = CreateDescriptor(CuDnnNative.BackendConvolutionDescriptor, owned);
        int computeType = (int)CuDnnNative.CudnnDataType.Float;
        int mode = (int)CuDnnNative.CudnnConvolutionMode.CrossCorrelation;
        long spatial = 2;
        long* dilations = stackalloc long[] { dilationH, dilationW };
        long* strides = stackalloc long[] { strideH, strideW };
        long* paddings = stackalloc long[] { padH, padW };
        SetAttribute(conv, CuDnnNative.AttrConvCompType, CuDnnNative.TypeDataType, 1, &computeType);
        SetAttribute(conv, CuDnnNative.AttrConvMode, CuDnnNative.TypeConvolutionMode, 1, &mode);
        SetAttribute(conv, CuDnnNative.AttrConvSpatialDims, CuDnnNative.TypeInt64, 1, &spatial);
        SetAttribute(conv, CuDnnNative.AttrConvDilations, CuDnnNative.TypeInt64, 2, dilations);
        SetAttribute(conv, CuDnnNative.AttrConvFilterStrides, CuDnnNative.TypeInt64, 2, strides);
        SetAttribute(conv, CuDnnNative.AttrConvPrePaddings, CuDnnNative.TypeInt64, 2, paddings);
        SetAttribute(conv, CuDnnNative.AttrConvPostPaddings, CuDnnNative.TypeInt64, 2, paddings);
        FinalizeDescriptor(conv, "convolution");

        // Each operation's attributes run alpha, beta, conv, then its three tensors in the header's order.
        int opType, alphaAttr;
        IntPtr first, second, third;
        switch (pass)
        {
            case 0: opType = CuDnnNative.BackendConvolutionForwardDescriptor; alphaAttr = CuDnnNative.AttrOpConvForwardAlpha;
                first = filter; second = x; third = y; break;        // W, X, Y
            case 1: opType = CuDnnNative.BackendConvolutionBackwardDataDescriptor; alphaAttr = CuDnnNative.AttrOpConvBwdDataAlpha;
                first = filter; second = x; third = y; break;        // W, DX, DY
            default: opType = CuDnnNative.BackendConvolutionBackwardFilterDescriptor; alphaAttr = CuDnnNative.AttrOpConvBwdFilterAlpha;
                first = filter; second = x; third = y; break;        // DW, X, DY
        }
        var op = CreateDescriptor(opType, owned);
        float alpha = 1f, beta = 0f;
        SetAttribute(op, alphaAttr, CuDnnNative.TypeFloat, 1, &alpha);
        SetAttribute(op, alphaAttr + 1, CuDnnNative.TypeFloat, 1, &beta);
        SetAttribute(op, alphaAttr + 2, CuDnnNative.TypeBackendDescriptor, 1, &conv);
        SetAttribute(op, alphaAttr + 3, CuDnnNative.TypeBackendDescriptor, 1, &first);
        SetAttribute(op, alphaAttr + 4, CuDnnNative.TypeBackendDescriptor, 1, &second);
        SetAttribute(op, alphaAttr + 5, CuDnnNative.TypeBackendDescriptor, 1, &third);
        FinalizeDescriptor(op, "convolution operation");

        var graph = CreateDescriptor(CuDnnNative.BackendOperationGraphDescriptor, owned);
        IntPtr handle = _context.Handle;
        SetAttribute(graph, CuDnnNative.AttrOpGraphOps, CuDnnNative.TypeBackendDescriptor, 1, &op);
        SetAttribute(graph, CuDnnNative.AttrOpGraphHandle, CuDnnNative.TypeHandle, 1, &handle);
        FinalizeDescriptor(graph, "operation graph");
        return graph;
    }

    // Up to max engine configurations the heuristic of the mode ranks for the graph (created into owned).
    private static unsafe List<IntPtr> RankedConfigs(IntPtr graph, long mode, int max, List<IntPtr> owned)
    {
        var configs = new List<IntPtr>();
        var heur = CreateDescriptor(CuDnnNative.BackendEngineHeurDescriptor, owned);
        SetAttribute(heur, CuDnnNative.AttrEngineHeurOperationGraph, CuDnnNative.TypeBackendDescriptor, 1, &graph);
        SetAttribute(heur, CuDnnNative.AttrEngineHeurMode, CuDnnNative.TypeHeurMode, 1, &mode);
        if (CuDnnNative.cudnnBackendFinalize(heur) != CuDnnNative.CudnnStatus.Success) return configs;
        if (CuDnnNative.cudnnBackendGetAttribute(heur, CuDnnNative.AttrEngineHeurResults,
                CuDnnNative.TypeBackendDescriptor, 0, out long available, IntPtr.Zero) != CuDnnNative.CudnnStatus.Success)
            return configs;
        int count = (int)Math.Min(available, max);
        if (count <= 0) return configs;
        var array = new IntPtr[count];
        for (int i = 0; i < count; i++) array[i] = CreateDescriptor(CuDnnNative.BackendEngineCfgDescriptor, owned);
        fixed (IntPtr* p = array)
        {
            if (CuDnnNative.cudnnBackendGetAttribute(heur, CuDnnNative.AttrEngineHeurResults,
                    CuDnnNative.TypeBackendDescriptor, count, out long returned, (IntPtr)p) != CuDnnNative.CudnnStatus.Success)
                return configs;
            for (int i = 0; i < Math.Min(returned, count); i++) configs.Add(array[i]);
        }
        return configs;
    }

    // Whether the configuration's engine computes the pass as asked: FP32 accumulation of unconverted inputs, without
    // atomics when deterministic, on tensor cores only where the math type allows them, and not through an FFT or
    // Winograd transform, which spreads a non-finite input past its receptive field (the legacy algorithms are held to
    // the same rule by KeepsNonFiniteLocal).
    private static unsafe bool Admissible(IntPtr config, bool deterministic, bool tensorOpAllowed, List<IntPtr> owned)
    {
        var engine = CreateDescriptor(CuDnnNative.BackendEngineDescriptor, owned);
        if (CuDnnNative.cudnnBackendGetAttribute(config, CuDnnNative.AttrEngineCfgEngine,
                CuDnnNative.TypeBackendDescriptor, 1, out _, (IntPtr)(&engine)) != CuDnnNative.CudnnStatus.Success)
            return false;
        int* notes = stackalloc int[32];
        if (CuDnnNative.cudnnBackendGetAttribute(engine, CuDnnNative.AttrEngineNumericalNote,
                CuDnnNative.TypeNumericalNote, 32, out long count, (IntPtr)notes) != CuDnnNative.CudnnStatus.Success)
            return false;
        for (int i = 0; i < Math.Min(count, 32); i++)
        {
            switch (notes[i])
            {
                case CuDnnNative.NoteDownConvertInputs:
                case CuDnnNative.NoteReducedPrecisionReduction:
                case CuDnnNative.NoteFft:
                case CuDnnNative.NoteWinograd:
                case CuDnnNative.NoteWinogradTile4x4:
                case CuDnnNative.NoteWinogradTile6x6:
                case CuDnnNative.NoteWinogradTile13x13:
                    return false;
                case CuDnnNative.NoteNondeterministic when deterministic:
                    return false;
                case CuDnnNative.NoteTensorCore when !tensorOpAllowed:
                    return false;
            }
        }
        return true;
    }

    /// <summary>
    /// The fastest execution plan of the pass among the engines cuDNN's heuristics rank, each timed on the call's own
    /// buffers (it writes the pass's output, which the launch after it overwrites); null when the backend API offers
    /// none for it or the buffers are not aligned for it. Not during a capture.
    /// </summary>
    private unsafe ChannelsLastEnginePlan? BuildChannelsLastEnginePlan(int pass, IntPtr a, IntPtr b, IntPtr c, int n,
        int channels, int h, int w, int k, int filterH, int filterW, int outputHeight, int outputWidth, int padH,
        int padW, int strideH, int strideW, int dilationH, int dilationW, bool inputNhwc, bool outputNhwc,
        bool filterNhwc, CuDnnNative.CudnnMathType mathType, bool deterministic, CuDnnNative.CudnnDataType dataType)
    {
        if (!Aligned(a) || !Aligned(b) || !Aligned(c)) return null;
        var shared = new List<IntPtr>();
        var candidates = new List<ChannelsLastEnginePlan>();
        IntPtr scratch = IntPtr.Zero, start = IntPtr.Zero, stop = IntPtr.Zero;
        ChannelsLastEnginePlan? best = null;
        try
        {
            IntPtr graph;
            lock (_context.StreamBindingLock)
            {
                graph = BuildConvolutionGraph(pass, n, channels, h, w, k, filterH, filterW, outputHeight, outputWidth,
                    padH, padW, strideH, strideW, dilationH, dilationW, inputNhwc, outputNhwc, filterNhwc, dataType,
                    shared);
            }
            bool tensorOpAllowed = mathType is CuDnnNative.CudnnMathType.TensorOp
                or CuDnnNative.CudnnMathType.TensorOpAllowConversion;
            var configs = RankedConfigs(graph, CuDnnNative.HeurModeInstant, HeuristicCandidates, shared);
            configs.AddRange(RankedConfigs(graph, CuDnnNative.HeurModeFallback, FallbackCandidates, shared));
            IntPtr handle = _context.Handle;
            foreach (var config in configs)
            {
                if (!Admissible(config, deterministic, tensorOpAllowed, shared)) continue;
                // The candidate owns its descriptors until it joins `candidates`; a configuration the backend rejects
                // at any step is disposed here and the next one tried.
                var candidate = new ChannelsLastEnginePlan();
                bool kept = false;
                try
                {
                    var plan = CreateDescriptor(CuDnnNative.BackendExecutionPlanDescriptor, candidate.Descriptors);
                    IntPtr cfg = config;
                    SetAttribute(plan, CuDnnNative.AttrPlanHandle, CuDnnNative.TypeHandle, 1, &handle);
                    SetAttribute(plan, CuDnnNative.AttrPlanEngineConfig, CuDnnNative.TypeBackendDescriptor, 1, &cfg);
                    long workspace = 0;
                    if (CuDnnNative.cudnnBackendFinalize(plan) != CuDnnNative.CudnnStatus.Success
                        || CuDnnNative.cudnnBackendGetAttribute(plan, CuDnnNative.AttrPlanWorkspaceSize,
                            CuDnnNative.TypeInt64, 1, out _, (IntPtr)(&workspace)) != CuDnnNative.CudnnStatus.Success
                        || workspace < 0 || (ulong)workspace > ChannelsLastMaxWorkspace)
                        continue;
                    candidate.Descriptors.Remove(plan);
                    candidate.Plan = plan;
                    candidate.Workspace = (ulong)workspace;
                    candidates.Add(candidate);
                    kept = true;
                }
                catch (InvalidOperationException)
                {
                    // Rejected configuration: try the next one.
                }
                finally
                {
                    if (!kept) candidate.Dispose();
                }
            }
            if (candidates.Count == 0) return null;

            ulong scratchSize = 0;
            foreach (var candidate in candidates) scratchSize = Math.Max(scratchSize, candidate.Workspace);
            if (scratchSize > 0 && CuBlasNative.cuMemAlloc(out scratch, scratchSize) != CudaResult.Success)
            {
                scratch = IntPtr.Zero;
                candidates.RemoveAll(p => { if (p.Workspace > 0) { p.Dispose(); return true; } return false; });
                if (candidates.Count == 0) return null;
            }
            if (CudaNativeBindings.cuEventCreate(out start, 0) != CudaResult.Success
                || CudaNativeBindings.cuEventCreate(out stop, 0) != CudaResult.Success)
                return null;

            // Each candidate runs once to warm up, then keeps its fastest of three timed runs: one stall on a shared
            // GPU must not make a slow engine win for the whole run.
            const int timedRuns = 3;
            foreach (var candidate in candidates)
            {
                candidate.Milliseconds = float.MaxValue;
                lock (_context.StreamBindingLock)
                {
                    IntPtr bound = _context.Handle;
                    if (CuDnnNative.cudnnGetStream(bound, out var stream) != CuDnnNative.CudnnStatus.Success) continue;
                    if (!ExecuteEnginePlan(pass, candidate, a, b, c, scratch, bound)) continue;
                    for (int run = 0; run < timedRuns; run++)
                    {
                        CudaNativeBindings.cuEventRecord(start, stream);
                        if (!ExecuteEnginePlan(pass, candidate, a, b, c, scratch, bound)) break;
                        CudaNativeBindings.cuEventRecord(stop, stream);
                        if (CudaNativeBindings.cuEventSynchronize(stop) != CudaResult.Success) break;
                        if (CudaNativeBindings.cuEventElapsedTime(out float ms, start, stop) == CudaResult.Success)
                            candidate.Milliseconds = Math.Min(candidate.Milliseconds, ms);
                    }
                }
                candidate.DestroyVariantPack();   // it names the search scratch, freed below
            }
            float fastest = float.MaxValue;
            foreach (var candidate in candidates) fastest = Math.Min(fastest, candidate.Milliseconds);
            if (fastest == float.MaxValue) return null;
            // Among the plans within 3% of the fastest, the one asking the least workspace (the shared workspace grows
            // to what the chosen plan asks).
            foreach (var candidate in candidates)
            {
                if (candidate.Milliseconds > fastest * 1.03f) continue;
                if (best is null || candidate.Workspace < best.Workspace) best = candidate;
            }
            if (best is not null)
            {
                best.Descriptors.AddRange(shared);   // the plan's graph, operation and tensors live as long as it
                shared.Clear();
                CountEnginePlanBuilt();
            }
            return best;
        }
        catch (Exception ex) when (ex is InvalidOperationException or EntryPointNotFoundException)
        {
            best = null;
            return null;
        }
        finally
        {
            foreach (var candidate in candidates)
                if (!ReferenceEquals(candidate, best)) candidate.Dispose();
            for (int i = shared.Count - 1; i >= 0; i--) CuDnnNative.cudnnBackendDestroyDescriptor(shared[i]);
            if (start != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(start);
            if (stop != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(stop);
            if (scratch != IntPtr.Zero) CuBlasNative.cuMemFree(scratch);
        }
    }

    // Runs the plan on (a, b, c) with the workspace through the bound handle; the variant pack is rebuilt only when
    // the buffers change. Call it holding the stream binding lock.
    private static unsafe bool ExecuteEnginePlan(int pass, ChannelsLastEnginePlan plan, IntPtr a, IntPtr b, IntPtr c,
        IntPtr workspace, IntPtr handle)
    {
        if (plan.VariantPack == IntPtr.Zero || plan.PackA != a || plan.PackB != b || plan.PackC != c
            || plan.PackWorkspace != workspace)
        {
            plan.DestroyVariantPack();
            // The pass's operands by tensor: forward (x, w, y), backward data (w, dy, dx), backward filter (x, dy, dw).
            long* uids = stackalloc long[3];
            IntPtr* pointers = stackalloc IntPtr[] { a, b, c };
            switch (pass)
            {
                case 0: uids[0] = UidInput; uids[1] = UidFilter; uids[2] = UidOutput; break;
                case 1: uids[0] = UidFilter; uids[1] = UidOutput; uids[2] = UidInput; break;
                default: uids[0] = UidInput; uids[1] = UidOutput; uids[2] = UidFilter; break;
            }
            if (CuDnnNative.cudnnBackendCreateDescriptor(CuDnnNative.BackendVariantPackDescriptor, out var pack)
                != CuDnnNative.CudnnStatus.Success)
                return false;
            IntPtr ws = workspace;
            if (CuDnnNative.cudnnBackendSetAttribute(pack, CuDnnNative.AttrVariantPackUniqueIds, CuDnnNative.TypeInt64, 3,
                    (IntPtr)uids) != CuDnnNative.CudnnStatus.Success
                || CuDnnNative.cudnnBackendSetAttribute(pack, CuDnnNative.AttrVariantPackDataPointers,
                    CuDnnNative.TypeVoidPtr, 3, (IntPtr)pointers) != CuDnnNative.CudnnStatus.Success
                || CuDnnNative.cudnnBackendSetAttribute(pack, CuDnnNative.AttrVariantPackWorkspace,
                    CuDnnNative.TypeVoidPtr, 1, (IntPtr)(&ws)) != CuDnnNative.CudnnStatus.Success
                || CuDnnNative.cudnnBackendFinalize(pack) != CuDnnNative.CudnnStatus.Success)
            {
                CuDnnNative.cudnnBackendDestroyDescriptor(pack);
                return false;
            }
            plan.VariantPack = pack;
            plan.PackA = a;
            plan.PackB = b;
            plan.PackC = c;
            plan.PackWorkspace = workspace;
        }
        return CuDnnNative.cudnnBackendExecute(handle, plan.Plan, plan.VariantPack) == CuDnnNative.CudnnStatus.Success;
    }
}
