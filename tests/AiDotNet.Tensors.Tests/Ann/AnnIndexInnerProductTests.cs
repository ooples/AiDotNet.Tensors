// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Ann;
using Xunit;

namespace AiDotNet.Tensors.Tests.Ann
{
    /// <summary>
    /// Inner-product PQ / IVF-PQ recall against faiss (ooples/AiDotNet#2976). With the search metric driving k-means,
    /// PQ encoding and the IVF-PQ residual table, recall@10 was 0.22 (PQ) and 0.008 (IVF-PQ) where faiss reaches
    /// 0.62. faiss trains and encodes PQ with L2 and only scores queries by inner product; IVF-PQ scores
    /// x = c_list + r as &lt;q, c_list&gt; + &lt;q, r_hat&gt;.
    /// </summary>
    public class AnnIndexInnerProductTests
    {
        private const int Dim = 32;
        private const int Count = 3000;
        private const int Queries = 60;
        private const int ClusterCount = 30;
        private const int K = 10;

        // 64-bit LCG (Knuth's MMIX constants) with Box-Muller normals; the faiss reference script draws the same data.
        private sealed class Lcg
        {
            private ulong _state;
            public Lcg(ulong seed) => _state = seed;

            public double Uniform()
            {
                unchecked { _state = _state * 6364136223846793005UL + 1442695040888963407UL; }
                return ((_state >> 11) + 0.5) / 9007199254740992.0;
            }

            public double Normal()
            {
                double u1 = Uniform();
                double u2 = Uniform();
                return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            }
        }

        // 30 centers 0.5 N(0, I); each vector picks a center (floor(30 u)) and adds N(0, I) + 0.5.
        private static (float[][] data, float[][] queries) MakeData()
        {
            var rng = new Lcg(2976);
            var centers = new double[ClusterCount][];
            for (int c = 0; c < ClusterCount; c++)
            {
                centers[c] = new double[Dim];
                for (int d = 0; d < Dim; d++) centers[c][d] = 0.5 * rng.Normal();
            }

            float[] Sample()
            {
                var center = centers[Math.Min((int)(rng.Uniform() * ClusterCount), ClusterCount - 1)];
                var v = new float[Dim];
                for (int d = 0; d < Dim; d++) v[d] = (float)(center[d] + rng.Normal() + 0.5);
                return v;
            }

            var data = new float[Count][];
            for (int i = 0; i < Count; i++) data[i] = Sample();
            var queries = new float[Queries][];
            for (int i = 0; i < Queries; i++) queries[i] = Sample();
            return (data, queries);
        }

        private static double Dot(float[] a, float[] b)
        {
            double s = 0.0;
            for (int i = 0; i < a.Length; i++) s += (double)a[i] * b[i];
            return s;
        }

        // faiss-cpu 1.16.1 on this exact data (float32, one thread): IndexPQ(32, M=8, nbits=8, METRIC_INNER_PRODUCT)
        // recall@10 = 0.6483; IndexIVFPQ(IndexFlatIP, 32, nlist=32, M=8, nbits=8, METRIC_INNER_PRODUCT), nprobe 8,
        // recall@10 = 0.6200.
        [Theory]
        [InlineData(AnnIndexType.Pq, 0.6483)]
        [InlineData(AnnIndexType.IvfPq, 0.6200)]
        public void InnerProductRecall_IsInLineWithFaiss(AnnIndexType type, double faissRecall)
        {
            var (data, queries) = MakeData();
            var index = new AnnIndex(type, Dim, AnnPrimitives.MetricInnerProduct, nlist: 32, nprobe: 8, m: 8, ksub: 256, seed: 42);
            var flat = new float[Count * Dim];
            for (int i = 0; i < Count; i++) Array.Copy(data[i], 0, flat, i * Dim, Dim);
            index.Train(flat, Count);
            for (int i = 0; i < Count; i++) index.Add(i, data[i]);

            double hits = 0;
            foreach (var q in queries)
            {
                var truth = new HashSet<long>(Enumerable.Range(0, Count)
                    .OrderByDescending(i => Dot(q, data[i])).ThenBy(i => i).Take(K).Select(i => (long)i));
                var (ids, scores) = index.Search(q, K);
                Assert.Equal(K, ids.Length);
                for (int r = 1; r < scores.Length; r++) Assert.True(scores[r - 1] >= scores[r]);
                hits += ids.Count(truth.Contains);
            }

            double recall = hits / (Queries * K);
            Assert.True(recall >= faissRecall - 0.05,
                $"{type} inner-product recall@10 = {recall:F3}, faiss reaches {faissRecall:F4}.");
        }
    }
}
