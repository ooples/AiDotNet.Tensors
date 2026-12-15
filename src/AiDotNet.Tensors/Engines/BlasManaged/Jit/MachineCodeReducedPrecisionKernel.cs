#if NET5_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.BlasManaged.Jit;

/// <summary>
/// Machine-code microkernels for the reduced-precision CPU GEMM (<see cref="ReducedPrecisionGemm"/>).
/// .NET exposes no intrinsic for VDPBF16PS, F16C, AMX or XGETBV, so each kernel is emitted as raw x86-64
/// and run from executable memory, like the FP32/FP64 machine kernels.
/// </summary>
/// <remarks>
/// Every GEMM kernel has the signature <c>void k(void* aPack, void* bPack, float* cTile, nint kIters)</c>,
/// with Windows x64 arguments in rcx/rdx/r8/r9. The System V form moves rdi/rsi/rdx/rcx into those registers
/// first. Each kernel loads its FP32 C tile, accumulates <c>kIters</c> packed K steps in FP32 and stores the tile.
/// The accumulation order over K is sequential, so every kernel that multiplies exactly (BF16 and FP16
/// products are exact in FP32) yields the same bits as a scalar FP32 FMA chain.
/// </remarks>
internal static class MachineCodeReducedPrecisionKernel
{
    private const int RAX = 0, RCX = 1, RDX = 2, RSP = 4, RSI = 6, RDI = 7, R8 = 8, R9 = 9, R10 = 10, R11 = 11;

    /// <summary>Rows and columns of the AVX2 tile: 6 rows × 16 FP32 columns in twelve ymm accumulators.</summary>
    internal const int Avx2Mr = 6, Avx2Nr = 16;
    /// <summary>Rows and columns of the AVX-512 tile: 6 rows × 32 FP32 columns in twelve zmm accumulators.</summary>
    internal const int Avx512Mr = 6, Avx512Nr = 32;
    /// <summary>Rows, columns and K depth of the AMX block: 2 × 2 tiles of 16 × 16 FP32, 32 BF16 deep per step.</summary>
    internal const int AmxMr = 32, AmxNr = 32, AmxK = 32;
    /// <summary>K steps each AVX2 / AVX-512 loop iteration runs; <c>kIters</c> counts iterations and the driver
    /// zero-pads K to a multiple.</summary>
    internal const int Unroll = 4;
    /// <summary>Bytes of the AMX tile configuration that precede the C block.</summary>
    internal const int AmxConfigBytes = 64;
    /// <summary>Rows of every AMX tile, FP32 columns of a C tile, and bytes per tile row (the palette-1 maximum).</summary>
    internal const int AmxTileRows = 16, AmxTileCols = 16, AmxTileRowBytes = 64;
    /// <summary>Bytes of one A or B tile, and of one packed A or B step (two tiles).</summary>
    internal const int AmxTileBytes = AmxTileRows * AmxTileRowBytes, AmxPanelStepBytes = 2 * AmxTileBytes;
    // Tile registers: C in tmm0-3, A halves in tmm4-5, B halves in tmm6-7.
    private const int AmxA0 = 4, AmxB0 = 6;

    private static void SysVPrologue(X64Assembler asm)
    {
        asm.MovRegReg(R8, RDX);
        asm.MovRegReg(R9, RCX);
        asm.MovRegReg(RCX, RDI);
        asm.MovRegReg(RDX, RSI);
    }

    /// <summary>
    /// AVX2 + FMA 6×16 kernel over BF16 (<paramref name="fp16"/> false) or FP16 B panels. A is packed FP32
    /// <c>[k][6]</c>; B is packed 16-bit <c>[k][16]</c> and widened in registers. BF16 words interleave columns
    /// (word 2i = column i, word 2i+1 = column 8+i), so one 32-byte load yields columns 8-15 by masking the high
    /// halves and columns 0-7 by a 16-bit shift. FP16 columns are in order and widen with F16C <c>vcvtph2ps</c>.
    /// </summary>
    internal static byte[] EmitAvx2(bool fp16, bool windows)
    {
        var asm = new X64Assembler();
        const int saveBytes = 168; // xmm6-15 (Windows non-volatile) + 8 to keep rsp 16-byte aligned
        if (windows)
        {
            asm.SubRsp(saveBytes);
            for (int i = 0; i < 10; i++) asm.VmovupsXmmStoreD32(RSP, i * 16, 6 + i);
        }
        else SysVPrologue(asm);

        for (int m = 0; m < Avx2Mr; m++)
        {
            asm.VmovupsLoadD32(2 * m, R8, m * 64);
            asm.VmovupsLoadD32(2 * m + 1, R8, m * 64 + 32);
        }
        if (!fp16)
        {
            asm.Vpcmpeqd(15, 15, 15);
            asm.Vpslld(15, 15, 16); // ymm15 = 0xFFFF0000 per lane
        }
        int loop = asm.NewLabel();
        asm.MarkLabel(loop);
        for (int u = 0; u < Unroll; u++)
        {
            int bOffset = u * Avx2Nr * 2, aOffset = u * Avx2Mr * 4;
            if (fp16)
            {
                asm.Vcvtph2psLoadD32(12, RDX, bOffset);
                asm.Vcvtph2psLoadD32(13, RDX, bOffset + 16);
            }
            else
            {
                asm.VmovupsLoadD32(12, RDX, bOffset);
                asm.Vpand(13, 12, 15);   // columns 8-15
                asm.Vpslld(12, 12, 16);  // columns 0-7
            }
            for (int m = 0; m < Avx2Mr; m++)
            {
                asm.VbroadcastSsD32(14, RCX, aOffset + m * 4);
                asm.Vfmadd231ps(2 * m, 14, 12);
                asm.Vfmadd231ps(2 * m + 1, 14, 13);
            }
        }
        asm.AddRegImm32(RCX, Unroll * Avx2Mr * 4);
        asm.AddRegImm32(RDX, Unroll * Avx2Nr * 2);
        asm.DecReg(R9);
        asm.JnzLabel32(loop);

        for (int m = 0; m < Avx2Mr; m++)
        {
            asm.VmovupsStoreD32(R8, m * 64, 2 * m);
            asm.VmovupsStoreD32(R8, m * 64 + 32, 2 * m + 1);
        }
        if (windows)
        {
            for (int i = 0; i < 10; i++) asm.VmovupsXmmLoadD32(6 + i, RSP, i * 16);
            asm.AddRsp(saveBytes);
        }
        asm.Vzeroupper();
        asm.Ret();
        return asm.ToArray();
    }

    /// <summary>
    /// AVX-512 6×32 kernel in zmm16-31 (volatile on both ABIs, so nothing is saved). BF16: A is packed
    /// <c>[k/2][6]</c> K-pairs and B <c>[k/2][32]</c> K-pairs, each pair with K-step k in the high half and k+1
    /// in the low half, so <c>vdpbf16ps</c> (which adds the high product first) accumulates in K order.
    /// FP16: A is packed FP32 <c>[k][6]</c>, B FP16 <c>[k][32]</c> widened by AVX-512F <c>vcvtph2ps</c>.
    /// </summary>
    internal static byte[] EmitAvx512(bool fp16, bool windows)
    {
        var asm = new X64Assembler();
        if (!windows) SysVPrologue(asm);
        const int acc = 16, b0 = 28, b1 = 29, a = 30;
        for (int m = 0; m < Avx512Mr; m++)
        {
            asm.VmovupsLoadZ(acc + 2 * m, R8, m * 128);
            asm.VmovupsLoadZ(acc + 2 * m + 1, R8, m * 128 + 64);
        }
        int loop = asm.NewLabel();
        asm.MarkLabel(loop);
        int bStep = fp16 ? Avx512Nr * 2 : Avx512Nr * 4;
        for (int u = 0; u < Unroll; u++)
        {
            int bOffset = u * bStep, aOffset = u * Avx512Mr * 4;
            if (fp16)
            {
                asm.Vcvtph2psLoadZ(b0, RDX, bOffset);
                asm.Vcvtph2psLoadZ(b1, RDX, bOffset + 32);
            }
            else
            {
                asm.VmovupsLoadZ(b0, RDX, bOffset);
                asm.VmovupsLoadZ(b1, RDX, bOffset + 64);
            }
            for (int m = 0; m < Avx512Mr; m++)
            {
                asm.VbroadcastSsZ(a, RCX, aOffset + m * 4);
                if (fp16)
                {
                    asm.Vfmadd231psZ(acc + 2 * m, a, b0);
                    asm.Vfmadd231psZ(acc + 2 * m + 1, a, b1);
                }
                else
                {
                    asm.Vdpbf16psZ(acc + 2 * m, a, b0);
                    asm.Vdpbf16psZ(acc + 2 * m + 1, a, b1);
                }
            }
        }
        asm.AddRegImm32(RCX, Unroll * Avx512Mr * 4);
        asm.AddRegImm32(RDX, Unroll * bStep);
        asm.DecReg(R9);
        asm.JnzLabel32(loop);
        for (int m = 0; m < Avx512Mr; m++)
        {
            asm.VmovupsStoreZ(R8, m * 128, acc + 2 * m);
            asm.VmovupsStoreZ(R8, m * 128 + 64, acc + 2 * m + 1);
        }
        asm.Vzeroupper();
        asm.Ret();
        return asm.ToArray();
    }

    /// <summary>
    /// AMX-BF16 32×32 kernel: four C tiles (tmm0-3) stay resident while each step loads two A tiles (tmm4-5,
    /// <see cref="AmxTileRows"/> rows × <see cref="AmxK"/> BF16) and two VNNI B tiles (tmm6-7, <see cref="AmxTileRows"/>
    /// K-pairs × <see cref="AmxTileCols"/> columns × 2) and issues four <c>tdpbf16ps</c>. <c>cTile</c> points at the
    /// <see cref="AmxConfigBytes"/>-byte tile configuration, followed by the 32×32 FP32 block. A step packs A as
    /// <c>[32 rows][32 k]</c> (<see cref="AmxPanelStepBytes"/> bytes) and B as two <c>[16 pairs][16 cols][2]</c> halves
    /// of <see cref="AmxTileBytes"/> bytes each (<see cref="AmxPanelStepBytes"/> bytes per step).
    /// </summary>
    internal static byte[] EmitAmx(bool windows)
    {
        var asm = new X64Assembler();
        if (!windows) SysVPrologue(asm);
        asm.Ldtilecfg(R8);
        asm.MovRegImm32(RAX, AmxNr * sizeof(float));
        EmitCTiles(asm, load: true);
        asm.MovRegImm32(R10, AmxTileRowBytes);
        int loop = asm.NewLabel();
        asm.MarkLabel(loop);
        asm.TileloadD(AmxA0, RCX, R10);
        asm.MovRegReg(R11, RCX);
        asm.AddRegImm32(R11, AmxTileBytes);
        asm.TileloadD(AmxA0 + 1, R11, R10);
        asm.TileloadD(AmxB0, RDX, R10);
        asm.MovRegReg(R11, RDX);
        asm.AddRegImm32(R11, AmxTileBytes);
        asm.TileloadD(AmxB0 + 1, R11, R10);
        for (int row = 0; row < 2; row++)
            for (int col = 0; col < 2; col++)
                asm.Tdpbf16ps(2 * row + col, AmxB0 + col, AmxA0 + row);
        asm.AddRegImm32(RCX, AmxPanelStepBytes);
        asm.AddRegImm32(RDX, AmxPanelStepBytes);
        asm.DecReg(R9);
        asm.JnzLabel32(loop);
        EmitCTiles(asm, load: false);
        asm.Tilerelease();
        asm.Ret();
        return asm.ToArray();
    }

    // C tiles: tmm0 = rows 0-15 cols 0-15, tmm1 = rows 0-15 cols 16-31, tmm2/tmm3 = rows 16-31. Row stride in rax.
    private static void EmitCTiles(X64Assembler asm, bool load)
    {
        const int cRowBytes = AmxNr * sizeof(float);
        asm.MovRegReg(R10, R8);
        asm.AddRegImm8(R10, AmxConfigBytes);
        asm.MovRegReg(R11, R10);
        asm.AddRegImm8(R11, AmxTileCols * sizeof(float));
        Tile(0, R10);
        Tile(1, R11);
        asm.AddRegImm32(R10, AmxTileRows * cRowBytes);
        asm.AddRegImm32(R11, AmxTileRows * cRowBytes);
        Tile(2, R10);
        Tile(3, R11);

        void Tile(int tmm, int baseReg)
        {
            if (load) asm.TileloadD(tmm, baseReg, RAX);
            else asm.Tilestored(baseReg, RAX, tmm);
        }
    }

    /// <summary>The AMX tile configuration: palette 1, eight tiles of <see cref="AmxTileRows"/> rows × <see cref="AmxTileRowBytes"/> bytes.</summary>
    internal static byte[] AmxTileConfig()
    {
        var tiles = new (int rows, int colsb)[8];
        for (int t = 0; t < tiles.Length; t++) tiles[t] = (AmxTileRows, AmxTileRowBytes);
        return MachineCodeAmxKernel.BuildTileConfig(tiles);
    }

    /// <summary>
    /// F16C converter <c>void cvt(float* src, ushort* dst, nint blocks)</c>: eight FP32 to eight FP16 per block,
    /// round to nearest even (<c>vcvtps2ph</c> imm 0).
    /// </summary>
    internal static byte[] EmitF16cConvert(bool windows)
    {
        var asm = new X64Assembler();
        if (!windows)
        {
            // System V: rdi=src, rsi=dst, rdx=blocks -> rcx, rdx, r8.
            asm.MovRegReg(R8, RDX);
            asm.MovRegReg(RCX, RDI);
            asm.MovRegReg(RDX, RSI);
        }
        int loop = asm.NewLabel();
        asm.MarkLabel(loop);
        asm.VmovupsLoadD32(0, RCX, 0);
        asm.Vcvtps2phStoreD32(RDX, 0, 0, 0);
        asm.AddRegImm8(RCX, 32);
        asm.AddRegImm8(RDX, 16);
        asm.DecReg(R8);
        asm.JnzLabel32(loop);
        asm.Vzeroupper();
        asm.Ret();
        return asm.ToArray();
    }

    /// <summary><c>uint xcr0()</c>: XGETBV with ecx = 0, returning the low 32 bits of XCR0 in eax.</summary>
    internal static byte[] EmitXgetbv0()
    {
        var asm = new X64Assembler();
        asm.XorEcxEcx();
        asm.Xgetbv();
        asm.Ret();
        return asm.ToArray();
    }
}
#endif
