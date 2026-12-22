using System;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Export;

/// <summary>
/// Programs saved by the released 0.156.0 (program format 1) still load and give the results that version gave. The files
/// and the expected values below were written by the 0.156.0 package, not by this code.
/// </summary>
[Collection("CompilationGlobalState")]
public class ProgramPackageVersion1Tests : IDisposable
{
    // x => reshape(tanh(x * w), [batch * 3]) with a dynamic batch, so its reshape target is a symbolic argument.
    private const string Mlp =
        "QVROUAIAAQAAAAFTAgAABWZsb2F0EDQ0ODFjZTBlZjE0MGZhY2YFAAAAAAIkVAZUZW5zb3ICAAAABQAAAAQAAAACeDACAiRUBlRlbnNvcgIAAA" +
        "AEAAAAAwAAAAADAiRUBlRlbnNvcgIAAAAFAAAAAwAAAAADAiRUBlRlbnNvcgIAAAAFAAAAAwAAAAADAiRUBlRlbnNvcgEAAAAPAAAAAAEAAAAA" +
        "AAAAAQAAAAQAAAABAAAAAnMwAQAAAAIAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAP////8AAAAAAAAAAAQAAAAAAAAAAwAAAGVUZW5zb3JNYXRNdW" +
        "xgMShBaURvdE5ldC5UZW5zb3JzLkxpbmVhckFsZ2VicmEuVGVuc29yPCEhMD4sQWlEb3ROZXQuVGVuc29ycy5MaW5lYXJBbGdlYnJhLlRlbnNv" +
        "cjwhITA+KQEAAAACJFQCAAAAAWEAAQAAAAAAAAABYgABAAAAAQAAAAEAAAACAAAA/////zJUYW5oYDEoQWlEb3ROZXQuVGVuc29ycy5MaW5lYX" +
        "JBbGdlYnJhLlRlbnNvcjwhITA+KQEAAAACJFQBAAAABnRlbnNvcgABAAAAAgAAAAEAAAADAAAA/////ztSZXNoYXBlYDEoQWlEb3ROZXQuVGVu" +
        "c29ycy5MaW5lYXJBbGdlYnJhLlRlbnNvcjwhITA+LGludFtdKQEAAAACJFQCAAAABnRlbnNvcgABAAAAAwAAAAhuZXdTaGFwZQMBAQAAAAAAAA" +
        "ADAAAAAAAAAAAAAAAAAAAAAQAAAAQAAAD/////AAAAAAJPAAAAAQAAAAEAAAAFZmxvYXQCAAAABAAAAAMAAAABMAAAAAAAQL8AAAC/AACAvgAA" +
        "AAAAAIA+AAAAPwAAQD8AAEC/AAAAvwAAgL4AAAAAAACAPkHiIZHNVb3o";

    // x => FlashAttention(x, x, x): recorded before the op had its dropout parameters.
    private const string Attention =
        "QVROUAIAAQAAAAFuAgAABWZsb2F0EDQ0ODFjZTBlZjE0MGZhY2YDAAAAAAIkVAZUZW5zb3IEAAAAAQAAAAEAAAADAAAABAAAAAJ4MAMCJFQGVG" +
        "Vuc29yBAAAAAEAAAABAAAAAwAAAAQAAAAAAwIkVAZUZW5zb3IDAAAAAQAAAAEAAAADAAAAAAEAAAAAAAAAAQAAAAEAAAAAAAAAAQAAAAQAAAD/" +
        "////AAAAAAAAAAABAAAAAAAAAP////8AAAAAAAAAAAEAAAAAAAAA/////wAAAAAAAAAAAwAAAAAAAAD/////AAAAAAAAAAAEAAAAAAAAAAEAAA" +
        "CJAkZsYXNoQXR0ZW50aW9uYDEoQWlEb3ROZXQuVGVuc29ycy5MaW5lYXJBbGdlYnJhLlRlbnNvcjwhITA+LEFpRG90TmV0LlRlbnNvcnMuTGlu" +
        "ZWFyQWxnZWJyYS5UZW5zb3I8ISEwPixBaURvdE5ldC5UZW5zb3JzLkxpbmVhckFsZ2VicmEuVGVuc29yPCEhMD4sU3lzdGVtLk51bGxhYmxlPG" +
        "RvdWJsZT4sYm9vbCxvdXQgQWlEb3ROZXQuVGVuc29ycy5MaW5lYXJBbGdlYnJhLlRlbnNvcjwhITA+LEFpRG90TmV0LlRlbnNvcnMuTGluZWFy" +
        "QWxnZWJyYS5UZW5zb3I8ISEwPikBAAAAAiRUBwAAAAVxdWVyeQABAAAAAAAAAANrZXkAAQAAAAAAAAAFdmFsdWUAAQAAAAAAAAAFc2NhbGUECG" +
        "lzQ2F1c2FsAgEADHNvZnRtYXhTdGF0cwUNYXR0ZW50aW9uQmlhcwQCAAAAAQAAAAIAAAD/////AAAAAAIEAAAAAAAAAIjot+PI8NoU";

    private readonly IEngine _prior = AiDotNetEngine.Current;
    public ProgramPackageVersion1Tests() { AiDotNetEngine.Current = new CpuEngine(); }
    public void Dispose() { AiDotNetEngine.Current = _prior; }

    private static Tensor<float> Ramp(params int[] shape)
    {
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (i % 7 - 3) * 0.25f;
        return t;
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6f, $"[{i}] expected {expected[i]}, got {actual[i]}");
    }

    private static ProgramPackage Load(string file) => ProgramPackage.Load(new MemoryStream(Convert.FromBase64String(file)));

    [Fact]
    public void AProgramWithASymbolicArgument_LoadsAndGivesTheSameResult()
    {
        // Traced at batch 5 and run at batch 2: the symbolic argument must still follow the batch.
        AssertClose(
            new[] { 0.3583574f, 0.41157004f, 0.062418748f, 0.50983f, -0.50983f, -0.3583574f },
            Load(Mlp).Program.Run(Ramp(2, 4)).ToArray());
    }

    [Fact]
    public void AnAttentionCallRecordedWithoutDropout_LoadsAndGivesTheSameResult()
    {
        AssertClose(
            new[] { -0.4546906f, -0.20469058f, 0.045309417f, -0.06388193f, -0.12196981f, 0.12803021f, 0.3780302f, -0.37301856f, -0.4144947f, -0.1644947f, 0.08550532f, -0.091410026f },
            Load(Attention).Program.Run(Ramp(1, 1, 3, 4)).ToArray());
    }

    [Fact]
    public void AVersion1Program_SavesInTheCurrentFormat()
    {
        using var saved = new MemoryStream();
        Load(Attention).Save(saved);
        saved.Position = 0;
        var x = Ramp(1, 1, 3, 4);
        Assert.Equal(Load(Attention).Program.Run(x).ToArray(), ProgramPackage.Load(saved).Program.Run(x).ToArray());
    }
}
