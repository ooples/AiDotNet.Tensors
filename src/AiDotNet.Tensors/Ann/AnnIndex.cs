// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Ann
{
    /// <summary>The ANN index family. All are backed by <see cref="AnnPrimitives"/> (managed CPU) and,
    /// when a GPU <see cref="AiDotNet.Tensors.Engines.DirectGpu.IAnnBackend"/> is present, the fused kernels.</summary>
    public enum AnnIndexType
    {
        /// <summary>Exact brute-force scan.</summary>
        Flat = 0,
        /// <summary>Inverted file (coarse k-means) — probe the nearest lists only.</summary>
        Ivf = 1,
        /// <summary>Product quantization — compressed codes + ADC search.</summary>
        Pq = 2,
        /// <summary>IVF over PQ-compressed residuals — FAISS's workhorse index.</summary>
        IvfPq = 3,
    }

    /// <summary>
    /// A self-contained, dependency-free approximate-nearest-neighbour index (Flat / IVF / PQ / IVFPQ)
    /// running entirely on the AiDotNet stack — no FAISS / MKL. Compute is delegated to
    /// <see cref="AnnPrimitives"/> (the managed CPU reference and correctness oracle); the same calls map to
    /// the fused GPU kernels via <see cref="AiDotNet.Tensors.Engines.DirectGpu.IAnnBackend"/> when available.
    /// This is the replacement for the external FaissNet backend whose IVF/PQ path was blocked by an
    /// incomplete native MKL redistribution.
    /// </summary>
    public sealed class AnnIndex
    {
        private readonly AnnIndexType _type;
        private readonly int _dim;
        private readonly int _metric;
        private readonly int _nlist;      // IVF coarse lists
        private readonly int _nprobe;     // IVF lists probed at query time
        private readonly int _m;          // PQ subspaces
        private readonly int _ksub;       // PQ sub-centroids per subspace
        private readonly int _dsub;       // PQ subspace dimensionality
        private readonly int _seed;

        private float[]? _coarse;                 // [nlist * dim] IVF centroids
        private float[]? _pqCodebooks;            // [m * ksub * dsub]
        private float[]? _flatBuffer;             // Flat/IVF: contiguous [capacity * dim] storage
        private readonly List<long> _ids = new();
        private readonly List<int> _listOf = new();          // IVF: coarse list per stored vector
        private byte[]? _codes;                              // PQ/IVFPQ: [count * m]
        private readonly int[] _singleAssign = new int[1];
        private int _count;
        private bool _trained;
        private IDirectGpuBackend? _gpu;                     // optional GPU backend for fused ANN kernels

        public AnnIndexType IndexType => _type;
        public int Dimension => _dim;
        public int Count => _count;
        public bool IsTrained => _trained;

        public AnnIndex(AnnIndexType type, int dim, int metric = AnnPrimitives.MetricL2,
            int nlist = 64, int nprobe = 8, int m = 8, int ksub = 256, int seed = 42)
        {
            if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
            if ((type == AnnIndexType.Pq || type == AnnIndexType.IvfPq) && dim % m != 0)
                throw new ArgumentException($"dim ({dim}) must be divisible by m ({m}) for PQ.", nameof(m));
            _type = type; _dim = dim; _metric = metric;
            _nlist = Math.Max(1, nlist); _nprobe = Math.Max(1, Math.Min(nprobe, _nlist));
            _m = m; _ksub = ksub; _dsub = dim / Math.Max(1, m); _seed = seed;
            _trained = type == AnnIndexType.Flat; // Flat needs no training
        }

        /// <summary>
        /// Attaches a GPU backend so training and search dispatch to the fused ANN kernels
        /// (<see cref="IAnnBackend"/>) when the backend implements them and the problem is large enough;
        /// otherwise, or on any GPU failure, compute falls back to the managed CPU reference. Pass the backend
        /// from <see cref="DirectGpuBackendFactory"/>.Create(); pass <c>null</c> to force the CPU path.
        /// </summary>
        public void AttachGpu(IDirectGpuBackend? backend) => _gpu = backend;

        /// <summary>Trains the coarse quantizer (IVF) and/or PQ codebooks on a representative sample.</summary>
        public void Train(float[] trainingVectors, int numVectors)
        {
            if (_type == AnnIndexType.Flat) { _trained = true; return; }
            if (numVectors < 1) throw new ArgumentException("Need training vectors", nameof(numVectors));

            if (_type == AnnIndexType.Ivf || _type == AnnIndexType.IvfPq)
                // The coarse quantizer is trained, and vectors are assigned to lists, by L2 whatever the search
                // metric (Lloyd's mean update minimises L2); queries probe the lists that score best under the
                // search metric.
                _coarse = KMeans(trainingVectors, numVectors, _dim, Math.Min(_nlist, numVectors), AnnPrimitives.MetricL2, _seed, _gpu);

            if (_type == AnnIndexType.Pq || _type == AnnIndexType.IvfPq)
            {
                // For IVFPQ, PQ is trained on residuals (vector - nearest coarse centroid).
                float[] pqTrain = trainingVectors;
                if (_type == AnnIndexType.IvfPq)
                    pqTrain = ResidualsOf(trainingVectors, numVectors);
                _pqCodebooks = TrainPq(pqTrain, numVectors);
            }
            _trained = true;
        }

        /// <summary>Test hook: makes the next <see cref="Add"/> fail after its storage work and before it commits.</summary>
        internal bool FailNextAddBeforeCommitForTesting { get; set; }

        /// <summary>Adds one vector (must already be trained for IVF/PQ/IVFPQ).</summary>
        /// <remarks>
        /// Every fallible step (list-capacity reservation, storage growth, coarse assignment, PQ encoding)
        /// runs before any metadata changes. Vector and code slots at index <c>Count</c> are invisible until
        /// <c>_count</c> advances, so a failed add leaves ids, list assignments, storage and count consistent.
        /// </remarks>
        public void Add(long id, float[] vector)
        {
            if (vector is null) throw new ArgumentNullException(nameof(vector));
            if (vector.Length != _dim) throw new ArgumentException("dim mismatch", nameof(vector));
            if (!_trained) throw new InvalidOperationException("Index must be trained before Add.");

            bool usesLists = _type == AnnIndexType.Ivf || _type == AnnIndexType.IvfPq;
            ReserveOneMore(_ids);
            if (usesLists) ReserveOneMore(_listOf);

            int list = -1;
            if (_type == AnnIndexType.Flat)
            {
                AppendFlatVector(vector);
            }
            else if (_type == AnnIndexType.Ivf)
            {
                list = NearestCoarse(vector);
                AppendFlatVector(vector);
            }
            else if (_type == AnnIndexType.Pq)
            {
                EncodeAndAppendPq(vector);
            }
            else // IVFPQ
            {
                list = NearestCoarse(vector);
                float[] coarse = _coarse ?? throw new InvalidOperationException("Coarse quantizer not initialized.");
                var residual = ArrayPool<float>.Shared.Rent(_dim);
                try
                {
                    SubtractInto(vector, coarse, list * _dim, residual, _dim);
                    EncodeAndAppendPq(residual);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(residual);
                }
            }

            if (FailNextAddBeforeCommitForTesting)
            {
                FailNextAddBeforeCommitForTesting = false;
                throw new InvalidOperationException("Injected AnnIndex.Add failure before commit.");
            }

            // Commit: capacity was reserved above, so these cannot allocate or fail.
            _ids.Add(id);
            if (usesLists) _listOf.Add(list);
            _count++;
        }

        private static void ReserveOneMore<TItem>(List<TItem> list)
        {
            if (list.Count < list.Capacity) return;
            int grown = list.Capacity == 0 ? 4 : (int)Math.Min(int.MaxValue - 64, (long)list.Capacity * 2);
            list.Capacity = Math.Max(grown, checked(list.Count + 1));
        }

        private void AppendFlatVector(float[] vector)
        {
            int required = checked((_count + 1) * _dim);
            if (_flatBuffer is null || _flatBuffer.Length < required)
            {
                long preferred = Math.Max((long)_dim * 16, (long)(_flatBuffer?.Length ?? 0) * 2);
                int newCap = (int)Math.Max(required, Math.Min(preferred, int.MaxValue - 64));
                var grown = new float[newCap];
                if (_flatBuffer is not null) Array.Copy(_flatBuffer, grown, _count * _dim);
                _flatBuffer = grown;
            }
            Array.Copy(vector, 0, _flatBuffer, _count * _dim, _dim);
        }

        /// <summary>Searches for the <paramref name="k"/> nearest ids to <paramref name="query"/>.</summary>
        public (long[] ids, float[] distances) Search(float[] query, int k)
        {
            if (query.Length != _dim) throw new ArgumentException("dim mismatch", nameof(query));
            k = Math.Min(k, _count);
            if (k <= 0) return (Array.Empty<long>(), Array.Empty<float>());

            switch (_type)
            {
                case AnnIndexType.Flat: return SearchFlat(query, k);
                case AnnIndexType.Ivf: return SearchIvf(query, k);
                case AnnIndexType.Pq: return SearchPq(query, k);
                default: return SearchIvfPq(query, k);
            }
        }

        // ---------------- Flat ----------------
        private (long[], float[]) SearchFlat(float[] query, int k)
        {
            var db = _flatBuffer ?? Array.Empty<float>();
            var dist = ArrayPool<float>.Shared.Rent(_count);
            try
            {
                AnnGpuDispatch.ComputeDistances(_gpu, query, db, dist, 1, _count, _dim, _metric);
                return TopK(dist, _count, k);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(dist);
            }
        }

        // ---------------- IVF ----------------
        private (long[], float[]) SearchIvf(float[] query, int k)
        {
            var coarseDist = ArrayPool<float>.Shared.Rent(_nlist);
            var listMask = ArrayPool<bool>.Shared.Rent(_nlist);
            var cand = ArrayPool<int>.Shared.Rent(_count);
            try
            {
                FillNearestCoarseMask(query, _nprobe, coarseDist, listMask);
                int candCount = 0;
                for (int i = 0; i < _count; i++)
                    if (listMask[_listOf[i]]) cand[candCount++] = i;
                if (candCount == 0) return SearchFlat(query, k); // fall back if lists empty

                var flat = _flatBuffer ?? Array.Empty<float>();
                var db = ArrayPool<float>.Shared.Rent(candCount * _dim);
                var dist = ArrayPool<float>.Shared.Rent(candCount);
                try
                {
                    for (int c = 0; c < candCount; c++)
                        Array.Copy(flat, cand[c] * _dim, db, c * _dim, _dim);
                    AnnGpuDispatch.ComputeDistances(_gpu, query, db, dist, 1, candCount, _dim, _metric);
                    return TopKIndexed(dist, cand, candCount, Math.Min(k, candCount));
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(db);
                    ArrayPool<float>.Shared.Return(dist);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(coarseDist);
                ArrayPool<bool>.Shared.Return(listMask);
                ArrayPool<int>.Shared.Return(cand);
            }
        }

        // ---------------- PQ ----------------
        private (long[], float[]) SearchPq(float[] query, int k)
        {
            float[] codebooks = _pqCodebooks ?? throw new InvalidOperationException("PQ codebooks not initialized.");
            byte[] codes = _codes ?? Array.Empty<byte>();
            var tables = ArrayPool<float>.Shared.Rent(_m * _ksub);
            var dist = ArrayPool<float>.Shared.Rent(_count);
            try
            {
                AnnGpuDispatch.PqComputeDistanceTables(_gpu, query, codebooks, tables, 1, _m, _ksub, _dsub, _metric);
                AnnGpuDispatch.PqAdcScan(_gpu, codes, tables, dist, 1, _count, _m, _ksub);
                return TopK(dist, _count, k);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tables);
                ArrayPool<float>.Shared.Return(dist);
            }
        }

        // ---------------- IVFPQ ----------------
        private (long[], float[]) SearchIvfPq(float[] query, int k)
        {
            float[] codebooks = _pqCodebooks ?? throw new InvalidOperationException("PQ codebooks not initialized.");
            float[] coarse = _coarse ?? throw new InvalidOperationException("Coarse quantizer not initialized.");
            byte[] codes = _codes ?? Array.Empty<byte>();
            var coarseScores = ArrayPool<float>.Shared.Rent(_nlist);
            var listMask = ArrayPool<bool>.Shared.Rent(_nlist);
            var cand = ArrayPool<int>.Shared.Rent(_count);
            try
            {
                FillNearestCoarseMask(query, _nprobe, coarseScores, listMask);
                int candCount = 0;
                for (int i = 0; i < _count; i++)
                    if (listMask[_listOf[i]]) cand[candCount++] = i;
                if (candCount == 0) return (Array.Empty<long>(), Array.Empty<float>());

                var dist = ArrayPool<float>.Shared.Rent(candCount);
                try
                {
                    if (_metric == AnnPrimitives.MetricInnerProduct)
                    {
                        var table = ArrayPool<float>.Shared.Rent(_m * _ksub);
                        try
                        {
                            AnnGpuDispatch.PqComputeDistanceTables(_gpu, query, codebooks, table, 1, _m, _ksub, _dsub, _metric);
                            for (int c = 0; c < candCount; c++)
                            {
                                int idx = cand[c];
                                float sum = coarseScores[_listOf[idx]];
                                int codeOff = idx * _m;
                                for (int s = 0; s < _m; s++) sum += table[s * _ksub + codes[codeOff + s]];
                                dist[c] = sum;
                            }
                            return TopKIndexed(dist, cand, candCount, Math.Min(k, candCount));
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(table);
                        }
                    }

                    // L2: ADC on residual space, table computed per non-empty probed list.
                    int tableSize = _m * _ksub;
                    var listTableSlots = ArrayPool<int>.Shared.Rent(_nlist);
                    float[] tablesBuf = Array.Empty<float>();
                    var qres = ArrayPool<float>.Shared.Rent(_dim);
                    var singleTbl = ArrayPool<float>.Shared.Rent(tableSize);
                    try
                    {
                        listTableSlots.AsSpan(0, _nlist).Fill(-1);
                        int distinctLists = 0;
                        for (int c = 0; c < candCount; c++)
                        {
                            int list = _listOf[cand[c]];
                            if (listTableSlots[list] == -1)
                            {
                                listTableSlots[list] = -2;
                                distinctLists++;
                            }
                        }
                        tablesBuf = ArrayPool<float>.Shared.Rent(distinctLists * tableSize);
                        int nextSlot = 0;
                        for (int c = 0; c < candCount; c++)
                        {
                            int idx = cand[c];
                            int list = _listOf[idx];
                            int slot = listTableSlots[list];
                            if (slot < 0)
                            {
                                slot = nextSlot++;
                                listTableSlots[list] = slot;
                                SubtractInto(query, coarse, list * _dim, qres, _dim);
                                AnnGpuDispatch.PqComputeDistanceTables(_gpu, qres, codebooks, singleTbl, 1, _m, _ksub, _dsub, _metric);
                                Array.Copy(singleTbl, 0, tablesBuf, slot * tableSize, tableSize);
                            }
                            int tblOff = slot * tableSize;
                            float sum = 0f;
                            int codeOff = idx * _m;
                            for (int s = 0; s < _m; s++) sum += tablesBuf[tblOff + s * _ksub + codes[codeOff + s]];
                            dist[c] = sum;
                        }
                        return TopKIndexed(dist, cand, candCount, Math.Min(k, candCount));
                    }
                    finally
                    {
                        ArrayPool<int>.Shared.Return(listTableSlots);
                        if (tablesBuf.Length > 0) ArrayPool<float>.Shared.Return(tablesBuf);
                        ArrayPool<float>.Shared.Return(qres);
                        ArrayPool<float>.Shared.Return(singleTbl);
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(dist);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(coarseScores);
                ArrayPool<bool>.Shared.Return(listMask);
                ArrayPool<int>.Shared.Return(cand);
            }
        }

        // ---------------- helpers ----------------
        private (long[], float[]) TopK(float[] dist, int count, int k)
        {
            var keys = ArrayPool<float>.Shared.Rent(count);
            var idx = ArrayPool<int>.Shared.Rent(count);
            try
            {
                if (_metric == AnnPrimitives.MetricInnerProduct)
                {
                    for (int i = 0; i < count; i++) idx[i] = i;
                    Array.Sort(idx, 0, count, Comparer<int>.Create((a, b) => dist[b].CompareTo(dist[a])));
                }
                else
                {
                    for (int i = 0; i < count; i++) { keys[i] = dist[i]; idx[i] = i; }
                    Array.Sort(keys, idx, 0, count);
                }
                var ids = new long[k];
                var ds = new float[k];
                for (int i = 0; i < k; i++)
                {
                    int j = idx[i];
                    ids[i] = _ids[j];
                    ds[i] = dist[j];
                }
                return (ids, ds);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(keys);
                ArrayPool<int>.Shared.Return(idx);
            }
        }

        private (long[], float[]) TopKIndexed(float[] dist, int[] cand, int count, int k)
        {
            var keys = ArrayPool<float>.Shared.Rent(count);
            var idx = ArrayPool<int>.Shared.Rent(count);
            try
            {
                if (_metric == AnnPrimitives.MetricInnerProduct)
                {
                    for (int i = 0; i < count; i++) idx[i] = i;
                    Array.Sort(idx, 0, count, Comparer<int>.Create((a, b) => dist[b].CompareTo(dist[a])));
                }
                else
                {
                    for (int i = 0; i < count; i++) { keys[i] = dist[i]; idx[i] = i; }
                    Array.Sort(keys, idx, 0, count);
                }
                var ids = new long[k];
                var ds = new float[k];
                for (int i = 0; i < k; i++)
                {
                    int j = idx[i];
                    ids[i] = _ids[cand[j]];
                    ds[i] = dist[j];
                }
                return (ids, ds);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(keys);
                ArrayPool<int>.Shared.Return(idx);
            }
        }

        private int NearestCoarse(float[] v)
        {
            float[] coarse = _coarse ?? throw new InvalidOperationException("Coarse quantizer not initialized.");
            AnnGpuDispatch.IvfAssign(_gpu, v, coarse, _singleAssign, 1, _nlist, _dim, AnnPrimitives.MetricL2);
            return _singleAssign[0];
        }

        // dist receives the query's score against every coarse centroid (distance for L2, <q, c> for IP).
        private void FillNearestCoarseMask(float[] query, int nprobe, float[] dist, bool[] mask)
        {
            float[] coarse = _coarse ?? throw new InvalidOperationException("Coarse quantizer not initialized.");
            AnnGpuDispatch.ComputeDistances(_gpu, query, coarse, dist, 1, _nlist, _dim, _metric);
            var keys = ArrayPool<float>.Shared.Rent(_nlist);
            var order = ArrayPool<int>.Shared.Rent(_nlist);
            try
            {
                Array.Clear(mask, 0, _nlist);
                if (_metric == AnnPrimitives.MetricInnerProduct)
                {
                    for (int i = 0; i < _nlist; i++) order[i] = i;
                    Array.Sort(order, 0, _nlist, Comparer<int>.Create((a, b) => dist[b].CompareTo(dist[a])));
                }
                else
                {
                    for (int i = 0; i < _nlist; i++) { keys[i] = dist[i]; order[i] = i; }
                    Array.Sort(keys, order, 0, _nlist);
                }
                int take = Math.Min(nprobe, _nlist);
                for (int i = 0; i < take; i++) mask[order[i]] = true;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(keys);
                ArrayPool<int>.Shared.Return(order);
            }
        }

        private float[] ResidualsOf(float[] vectors, int n)
        {
            float[] coarse = _coarse ?? throw new InvalidOperationException("Coarse quantizer not initialized.");
            var res = new float[n * _dim];
            var a = ArrayPool<int>.Shared.Rent(n);
            try
            {
                AnnGpuDispatch.IvfAssign(_gpu, vectors, coarse, a, n, _nlist, _dim, AnnPrimitives.MetricL2);
                for (int i = 0; i < n; i++)
                {
                    int vOff = i * _dim;
                    int cOff = a[i] * _dim;
                    for (int d = 0; d < _dim; d++)
                        res[vOff + d] = vectors[vOff + d] - coarse[cOff + d];
                }
                return res;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(a);
            }
        }

        private static void SubtractInto(float[] v, float[] baseArr, int baseOff, float[] dst, int len)
        {
            for (int i = 0; i < len; i++) dst[i] = v[i] - baseArr[baseOff + i];
        }

        private void EncodeAndAppendPq(float[] vector)
        {
            float[] codebooks = _pqCodebooks ?? throw new InvalidOperationException("PQ codebooks not initialized.");
            int newLen = checked((_count + 1) * _m);
            if (_codes == null || _codes.Length < newLen)
            {
                var grown = new byte[(int)Math.Max(newLen, Math.Min((long)(_codes?.Length ?? 0) * 2, int.MaxValue - 64))];
                if (_codes != null) Array.Copy(_codes, grown, _count * _m);
                _codes = grown;
            }
            int dstOff = _count * _m;
            for (int s = 0; s < _m; s++)
            {
                int best = 0;
                float bestScore = AnnPrimitives.WorstScore(AnnPrimitives.MetricL2);
                int cbOff = s * _ksub * _dsub;
                int vOff = s * _dsub;
                for (int c = 0; c < _ksub; c++)
                {
                    float score = AnnPrimitives.Distance(vector, vOff, codebooks, cbOff + c * _dsub, _dsub, AnnPrimitives.MetricL2);
                    if (AnnPrimitives.IsBetter(score, bestScore, AnnPrimitives.MetricL2)) { bestScore = score; best = c; }
                }
                _codes[dstOff + s] = (byte)best;
            }
        }

        private float[] TrainPq(float[] vectors, int n)
        {
            var cb = new float[_m * _ksub * _dsub];
            for (int s = 0; s < _m; s++)
            {
                // Extract subspace s into a contiguous [n * dsub] buffer, then k-means it.
                var sub = new float[n * _dsub];
                for (int i = 0; i < n; i++)
                    Array.Copy(vectors, i * _dim + s * _dsub, sub, i * _dsub, _dsub);
                // Codebooks always minimise L2 reconstruction error (faiss's ProductQuantizer), whatever the
                // search metric: under inner product, Lloyd's mean update does not optimise an IP assignment,
                // so IP-trained codebooks degenerate. Only the query-time tables use the search metric.
                var centroids = KMeans(sub, n, _dsub, Math.Min(_ksub, n), AnnPrimitives.MetricL2, _seed + s, _gpu);
                // Pad to ksub centroids if fewer training points than ksub.
                Array.Copy(centroids, 0, cb, s * _ksub * _dsub, Math.Min(centroids.Length, _ksub * _dsub));
            }
            return cb;
        }

        /// <summary>Lloyd's k-means (seeded, fixed iterations) using the ANN assignment primitive.</summary>
        private static float[] KMeans(float[] vectors, int n, int dim, int kRaw, int metric, int seed,
            IDirectGpuBackend? gpu = null)
        {
            int k = Math.Max(1, Math.Min(kRaw, n));
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
            var centroids = new float[k * dim];
            // Init: distinct random samples.
            var picked = new HashSet<int>();
            for (int c = 0; c < k; c++)
            {
                int idx; do { idx = rng.Next(n); } while (!picked.Add(idx) && picked.Count < n);
                Array.Copy(vectors, idx * dim, centroids, c * dim, dim);
            }
            var assign = ArrayPool<int>.Shared.Rent(n);
            var sums = ArrayPool<float>.Shared.Rent(k * dim);
            var counts = ArrayPool<int>.Shared.Rent(k);
            try
            {
                for (int iter = 0; iter < 12; iter++)
                {
                    AnnGpuDispatch.IvfAssign(gpu, vectors, centroids, assign, n, k, dim, metric);
                    Array.Clear(sums, 0, k * dim);
                    Array.Clear(counts, 0, k);
                    for (int i = 0; i < n; i++)
                    {
                        int a = assign[i]; counts[a]++;
                        int sOff = a * dim, vOff = i * dim;
                        for (int d = 0; d < dim; d++) sums[sOff + d] += vectors[vOff + d];
                    }
                    for (int c = 0; c < k; c++)
                    {
                        if (counts[c] == 0) continue; // keep empty centroid as-is
                        int cOff = c * dim;
                        float inv = 1f / counts[c];
                        for (int d = 0; d < dim; d++) centroids[cOff + d] = sums[cOff + d] * inv;
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(assign);
                ArrayPool<float>.Shared.Return(sums);
                ArrayPool<int>.Shared.Return(counts);
            }
            return centroids;
        }
    }
}
