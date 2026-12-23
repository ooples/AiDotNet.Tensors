using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Operators;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave58Tests
{
#if NET8_0_OR_GREATER
    [Fact]
    public void AbsOperator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        float[] fVals = { -100f, -1.5f, -0.0f, 0.0f, 1.5f, 100f, float.NegativeInfinity, float.PositiveInfinity,
                          -1e-38f, 1e-38f, -1e38f, 1e38f, -0.5f, 0.5f, -3.14f, 3.14f };
        var absF = new AbsOperatorFloat();
        for (int i = 0; i < fVals.Length; i += 8)
        {
            var v = Vector256.Create(fVals, i);
            var r = absF.Invoke(v);
            for (int j = 0; j < 8; j++) Assert.Equal(MathF.Abs(v.GetElement(j)), r.GetElement(j));
        }
        var r512F = absF.Invoke(Vector512.Create(fVals, 0));
        for (int j = 0; j < 16; j++) Assert.Equal(MathF.Abs(fVals[j]), r512F.GetElement(j));
        Assert.True(float.IsNaN(absF.Invoke(Vector128.Create(float.NaN, -1f, 0f, 1f)).GetElement(0)));

        double[] dVals = { -1e200, -1.5, -0.0, 0.0, 1.5, 1e200, double.NegativeInfinity, double.PositiveInfinity };
        var absD = new AbsOperatorDouble();
        for (int i = 0; i < dVals.Length; i += 4)
        {
            var v = Vector256.Create(dVals, i);
            var r = absD.Invoke(v);
            for (int j = 0; j < 4; j++) Assert.Equal(Math.Abs(v.GetElement(j)), r.GetElement(j));
        }
        var r512D = absD.Invoke(Vector512.Create(dVals, 0));
        for (int j = 0; j < 8; j++) Assert.Equal(Math.Abs(dVals[j]), r512D.GetElement(j));
    }

    [Fact]
    public void MultiplyOperator_ByteAndSByte_SimdMatchesScalarAcrossWidths()
    {
        byte[] bx = new byte[64];
        byte[] by = new byte[64];
        sbyte[] sx = new sbyte[64];
        sbyte[] sy = new sbyte[64];
        for (int i = 0; i < 64; i++)
        {
            bx[i] = (byte)(i * 7 + 3);
            by[i] = (byte)(255 - i * 3);
            sx[i] = (sbyte)(i * 5 - 128);
            sy[i] = (sbyte)(127 - i * 4);
        }
        var mulB = new MultiplyOperatorByte();
        var rb256 = mulB.Invoke(Vector256.Create(bx, 0), Vector256.Create(by, 0));
        for (int i = 0; i < 32; i++) Assert.Equal((byte)(bx[i] * by[i]), rb256.GetElement(i));
        var rb512 = mulB.Invoke(Vector512.Create(bx, 0), Vector512.Create(by, 0));
        for (int i = 0; i < 64; i++) Assert.Equal((byte)(bx[i] * by[i]), rb512.GetElement(i));

        var mulS = new MultiplyOperatorSByte();
        var rs256 = mulS.Invoke(Vector256.Create(sx, 0), Vector256.Create(sy, 0));
        for (int i = 0; i < 32; i++) Assert.Equal((sbyte)(sx[i] * sy[i]), rs256.GetElement(i));
        var rs512 = mulS.Invoke(Vector512.Create(sx, 0), Vector512.Create(sy, 0));
        for (int i = 0; i < 64; i++) Assert.Equal((sbyte)(sx[i] * sy[i]), rs512.GetElement(i));
    }

    [Fact]
    public void DivideOperator_SmallInts_SimdMatchesScalarBitExactAndThrowsOnZero()
    {
        short[] sx = { short.MinValue, -32767, -100, -7, -1, 0, 1, 7, 100, 32766, 32767, -500, 500, -13, 13, 255 };
        short[] sy = { -1, 32767, 3, 2, -2, 5, 2, -2, -3, 32767, 32766, 7, -7, 4, -4, 16 };
        var divS = new DivideOperatorShort();
        var rs256 = divS.Invoke(Vector256.Create(sx, 0), Vector256.Create(sy, 0));
        for (int i = 0; i < 16; i++) Assert.Equal((short)(sx[i] / sy[i]), rs256.GetElement(i));
        Assert.Throws<DivideByZeroException>(() => divS.Invoke(Vector128.Create((short)10), Vector128.Create((short)0)));

        ushort[] ux = { 0, 1, 7, 100, 65534, 65535, 65535, 12345, 50000, 40000, 30000, 20000, 10000, 500, 255, 16 };
        ushort[] uy = { 1, 2, 2, 3, 65535, 65534, 1, 7, 3, 17, 13, 11, 9, 7, 16, 3 };
        var divU = new DivideOperatorUShort();
        var ru256 = divU.Invoke(Vector256.Create(ux, 0), Vector256.Create(uy, 0));
        for (int i = 0; i < 16; i++) Assert.Equal((ushort)(ux[i] / uy[i]), ru256.GetElement(i));
        Assert.Throws<DivideByZeroException>(() => divU.Invoke(Vector128.Create((ushort)10), Vector128.Create((ushort)0)));

        byte[] bx = new byte[32];
        byte[] by = new byte[32];
        sbyte[] sbx = new sbyte[32];
        sbyte[] sby = new sbyte[32];
        for (int i = 0; i < 32; i++)
        {
            bx[i] = (byte)(i * 8 + 1);
            by[i] = (byte)(i + 1);
            sbx[i] = (sbyte)(i * 7 - 128);
            sby[i] = (sbyte)((i % 2 == 0 ? 1 : -1) * ((i % 15) + 1));
        }
        var divB = new DivideOperatorByte();
        var rb256 = divB.Invoke(Vector256.Create(bx, 0), Vector256.Create(by, 0));
        for (int i = 0; i < 32; i++) Assert.Equal((byte)(bx[i] / by[i]), rb256.GetElement(i));

        var divSB = new DivideOperatorSByte();
        var rsb256 = divSB.Invoke(Vector256.Create(sbx, 0), Vector256.Create(sby, 0));
        for (int i = 0; i < 32; i++) Assert.Equal((sbyte)(sbx[i] / sby[i]), rsb256.GetElement(i));
    }
#endif

    [Fact]
    public void KernelTuningPairedEvidence_PooledStatsMatchReference()
    {
        var samples = new KernelTuningPairedSample[15];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = new KernelTuningPairedSample(
                TimeSpan.FromTicks((long)((1.0 + i * 0.1) * TimeSpan.TicksPerMillisecond)),
                TimeSpan.FromTicks((long)((2.0 + i * 0.25) * TimeSpan.TicksPerMillisecond)));
        }
        var ev = new KernelTuningPairedEvidence(samples, 1.05);
        Assert.Equal(15, ev.Samples.Count);
        Assert.True(ev.MedianSpeedup > 2.0);
        Assert.True(ev.LowerSpeedupBound >= 2.0);
        Assert.Equal(1.05, ev.CalibratedNoiseRatio);
    }

    [Fact]
    public void TensorProgram_TraceAndReplay_ProducesExactOutput()
    {
        var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f }, new[] { 2, 4 });
        var w = new Tensor<float>(new float[] { 2f, 2f, 2f, 2f, 3f, 3f, 3f, 3f }, new[] { 2, 4 });
        var prog = TensorProgram.Trace<float>(t => AiDotNetEngine.Current.TensorAdd(AiDotNetEngine.Current.TensorMultiply(t, w), t), x);
        var y1 = prog.Run(x);
        var y2 = prog.Run(AiDotNetEngine.Current, new[] { x })[0];
        for (int i = 0; i < 8; i++)
        {
            float expected = x[i] * w[i] + x[i];
            Assert.Equal(expected, y1[i], 5);
            Assert.Equal(expected, y2[i], 5);
        }
    }
}
