// Copyright (c) CrowdTrainer LLC. All rights reserved.
// VK_KHR_cooperative_matrix: the device feature, the (M, N, K, type) shapes the device reports, and the subgroup size the
// cooperative-matrix MoE GEMMs (MatrixCoreMoeKernels.GetVulkanSource) are tiled for.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>VkPhysicalDeviceCooperativeMatrixFeaturesKHR.</summary>
internal unsafe struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR
{
    public int sType;
    public void* pNext;
    public uint cooperativeMatrix;
    public uint cooperativeMatrixRobustBufferAccess;
}

/// <summary>VkPhysicalDeviceShaderFloat16Int8Features (Vulkan 1.2 / VK_KHR_shader_float16_int8).</summary>
internal unsafe struct VkPhysicalDeviceShaderFloat16Int8Features
{
    public int sType;
    public void* pNext;
    public uint shaderFloat16;
    public uint shaderInt8;
}

/// <summary>VkCooperativeMatrixPropertiesKHR: one supported shape.</summary>
internal unsafe struct VkCooperativeMatrixPropertiesKHR
{
    public int sType;
    public void* pNext;
    public uint MSize;
    public uint NSize;
    public uint KSize;
    public int AType;
    public int BType;
    public int CType;
    public int ResultType;
    public uint saturatingAccumulation;
    public int scope;
}

/// <summary>VkPhysicalDeviceSubgroupSizeControlFeaturesEXT (VK_EXT_subgroup_size_control).</summary>
internal unsafe struct VkPhysicalDeviceSubgroupSizeControlFeatures
{
    public int sType;
    public void* pNext;
    public uint subgroupSizeControl;
    public uint computeFullSubgroups;
}

/// <summary>VkPhysicalDeviceSubgroupProperties (Vulkan 1.1).</summary>
internal unsafe struct VkPhysicalDeviceSubgroupProperties
{
    public int sType;
    public void* pNext;
    public uint subgroupSize;
    public uint supportedStages;
    public uint supportedOperations;
    public uint quadOperationsInAllStages;
}

/// <summary>One cooperative-matrix shape a device reports (VkCooperativeMatrixPropertiesKHR).</summary>
internal readonly struct VulkanCooperativeMatrixShape
{
    internal VulkanCooperativeMatrixShape(int m, int n, int k, int aType, int bType, int cType, int resultType,
        bool saturating, int scope)
    {
        M = m; N = n; K = k; AType = aType; BType = bType; CType = cType; ResultType = resultType;
        Saturating = saturating; Scope = scope;
    }

    internal int M { get; }
    internal int N { get; }
    internal int K { get; }
    internal int AType { get; }
    internal int BType { get; }
    internal int CType { get; }
    internal int ResultType { get; }
    internal bool Saturating { get; }
    internal int Scope { get; }

    public override string ToString() => $"{M}x{N}x{K} A{AType} B{BType} C{CType} R{ResultType} scope {Scope}";
}

/// <summary>The constants and the instance-level query of VK_KHR_cooperative_matrix.</summary>
internal static unsafe class VulkanCooperativeMatrix
{
    internal const string Extension = "VK_KHR_cooperative_matrix";
    internal const string Float16Int8Extension = "VK_KHR_shader_float16_int8";
    internal const int StructureTypeFeatures = 1000506000;
    internal const int StructureTypeProperties = 1000506001;
    internal const int StructureTypeFloat16Int8Features = 1000082000;
    internal const int StructureTypeSubgroupProperties = 1000094000;
    // A pipeline with cooperative-matrix instructions must run full subgroups: a SPIR-V 1.6 module (Vulkan 1.3, beyond
    // the 1.1 instance this device uses), or VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT on its stage,
    // which needs VK_EXT_subgroup_size_control's computeFullSubgroups feature enabled.
    internal const string SubgroupSizeControlExtension = "VK_EXT_subgroup_size_control";
    internal const int StructureTypeSubgroupSizeControlFeatures = 1000225002;
    internal const uint StageRequireFullSubgroups = 0x2;
    internal const int ComponentFloat16 = 0;
    internal const int ComponentFloat32 = 1;
    internal const int ScopeSubgroup = 3;
    internal const uint ShaderStageCompute = 0x20;
    internal const uint SubgroupFeatureBasic = 0x1;

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int GetPropertiesDelegate(IntPtr physicalDevice, uint* count, VkCooperativeMatrixPropertiesKHR* properties);

    [DllImport("vulkan-1.dll", EntryPoint = "vkGetInstanceProcAddr")]
    private static extern IntPtr vkGetInstanceProcAddr_Windows(IntPtr instance, [MarshalAs(UnmanagedType.LPStr)] string name);

    [DllImport("libvulkan.so.1", EntryPoint = "vkGetInstanceProcAddr")]
    private static extern IntPtr vkGetInstanceProcAddr_Linux(IntPtr instance, [MarshalAs(UnmanagedType.LPStr)] string name);

    private static IntPtr GetInstanceProcAddr(IntPtr instance, string name) =>
        RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? vkGetInstanceProcAddr_Windows(instance, name)
            : vkGetInstanceProcAddr_Linux(instance, name);

    /// <summary>
    /// The shapes vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR reports for <paramref name="physicalDevice"/>
    /// (empty when the loader has no such function).
    /// </summary>
    internal static List<VulkanCooperativeMatrixShape> QueryShapes(IntPtr instance, IntPtr physicalDevice)
    {
        var shapes = new List<VulkanCooperativeMatrixShape>();
        IntPtr fn = GetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (fn == IntPtr.Zero) return shapes;
        var query = Marshal.GetDelegateForFunctionPointer<GetPropertiesDelegate>(fn);
        uint count = 0;
        if (query(physicalDevice, &count, null) != VulkanNativeBindings.VK_SUCCESS || count == 0) return shapes;
        var properties = new VkCooperativeMatrixPropertiesKHR[count];
        for (int i = 0; i < properties.Length; i++) properties[i].sType = StructureTypeProperties;
        fixed (VkCooperativeMatrixPropertiesKHR* p = properties)
        {
            int result = query(physicalDevice, &count, p);
            if (result != VulkanNativeBindings.VK_SUCCESS && result != VulkanNativeBindings.VK_INCOMPLETE) return shapes;
        }
        for (int i = 0; i < count && i < properties.Length; i++)
        {
            var c = properties[i];
            shapes.Add(new VulkanCooperativeMatrixShape((int)c.MSize, (int)c.NSize, (int)c.KSize, c.AType, c.BType, c.CType,
                c.ResultType, c.saturatingAccumulation != 0, c.scope));
        }
        return shapes;
    }

    /// <summary>
    /// The cooperative-matrix shape the MoE GEMMs tile with at <paramref name="fp16Inputs"/>: subgroup scope, fp32
    /// accumulator and result, A and B fp16 or fp32, not saturating, usable by the 64 x 64 tile and within the shared
    /// memory limit; 16 x 16 x 16 when reported, else the largest. Null when the device reports none.
    /// </summary>
    internal static MatrixCoreMoeKernels.CoopShape? SelectShape(IReadOnlyList<VulkanCooperativeMatrixShape> shapes,
        bool fp16Inputs, int subgroupSize, uint maxSharedBytes)
    {
        int input = fp16Inputs ? ComponentFloat16 : ComponentFloat32;
        MatrixCoreMoeKernels.CoopShape? best = null;
        int bestScore = -1;
        foreach (var s in shapes)
        {
            if (s.Scope != ScopeSubgroup || s.Saturating || s.AType != input || s.BType != input
                || s.CType != ComponentFloat32 || s.ResultType != ComponentFloat32)
                continue;
            var candidate = new MatrixCoreMoeKernels.CoopShape(s.M, s.N, s.K, fp16Inputs, subgroupSize);
            if (!candidate.Usable || candidate.SharedBytes > maxSharedBytes) continue;
            int score = s.M == 16 && s.N == 16 && s.K == 16 ? int.MaxValue : s.M * s.N * s.K;
            if (score > bestScore)
            {
                best = candidate;
                bestScore = score;
            }
        }
        return best;
    }
}
