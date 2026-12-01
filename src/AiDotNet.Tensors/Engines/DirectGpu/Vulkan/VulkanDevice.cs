// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Vulkan device initialization and management for GPU compute.

using System;
using System.Collections.Concurrent;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>
/// Manages Vulkan device initialization and provides access to GPU resources.
/// </summary>
/// <remarks>
/// <para><b>Initialization Sequence:</b></para>
/// <list type="number">
/// <item>Create Vulkan instance with application info</item>
/// <item>Enumerate physical devices and select best GPU</item>
/// <item>Find compute queue family</item>
/// <item>Create logical device with compute queue</item>
/// <item>Create command pool for command buffer allocation</item>
/// </list>
/// <para><b>Device Selection:</b></para>
/// <para>
/// Prefers discrete GPUs over integrated GPUs. Falls back to any available device.
/// </para>
/// </remarks>
public sealed unsafe partial class VulkanDevice : IDisposable
{
    private static VulkanDevice? _instance;
    private static readonly object _lock = new();

    private IntPtr _instance_vk;
    private IntPtr _physicalDevice;
    private IntPtr _device;
    private IntPtr _computeQueue;
    private IntPtr _commandPool;
    private IntPtr _fence;
    private uint _computeQueueFamily;
    private bool _initialized;
    private bool _disposed;

    private readonly object _submitLock = new();

    // Per-thread command resources for concurrent Vulkan operations.
    // Vulkan command pools are NOT thread-safe - each thread needs its own pool.
    private readonly ConcurrentDictionary<int, ThreadCommandResources> _threadResources = new();

    private string _deviceName = string.Empty;
    private string _vendorName = string.Empty;
    private VkPhysicalDeviceLimits _limits;
    private bool _shaderFloat64;
    private bool _shaderInt64;
    private VkPhysicalDeviceMemoryProperties _memoryProperties;

    /// <summary>
    /// Gets the singleton device instance.
    /// </summary>
    public static VulkanDevice Instance
    {
        get
        {
            if (_instance is null)
            {
                lock (_lock)
                {
                    _instance ??= new VulkanDevice();
                }
            }
            return _instance;
        }
    }

    /// <summary>
    /// Gets whether the device is initialized and ready.
    /// </summary>
    public bool IsInitialized => _initialized && !_disposed;

    /// <summary>
    /// Why the last <see cref="Initialize"/> failed: the stage and its VkResult, or the exception.
    /// Empty after a successful initialize. Initialization is lazy, so without this a caller that sees
    /// <see cref="IsInitialized"/> false cannot tell a missing driver from a transient failure.
    /// </summary>
    public string InitializationFailure { get; private set; } = string.Empty;

    private int _lastVkResult;

    /// <summary>Marks a stage that failed without a Vulkan call failing (e.g. no compute-capable device).</summary>
    private const int NoVkResult = int.MinValue;

    private string DescribeLastVkResult() =>
        _lastVkResult == NoVkResult ? "no failing Vulkan call; no suitable device or queue" : $"VkResult {_lastVkResult}";

    /// <summary>
    /// Gets the Vulkan logical device handle.
    /// </summary>
    public IntPtr Device => _device;

    /// <summary>
    /// Gets the compute queue handle.
    /// </summary>
    public IntPtr ComputeQueue => _computeQueue;

    /// <summary>
    /// Gets the command pool handle.
    /// </summary>
    public IntPtr CommandPool => _commandPool;

    /// <summary>
    /// Gets the reusable fence for synchronization.
    /// </summary>
    public IntPtr Fence => _fence;

    /// <summary>
    /// Gets the compute queue family index.
    /// </summary>
    public uint ComputeQueueFamily => _computeQueueFamily;

    /// <summary>
    /// Gets the device name.
    /// </summary>
    public string DeviceName => _deviceName;

    /// <summary>
    /// Gets the vendor name.
    /// </summary>
    public string VendorName => _vendorName;

    /// <summary>
    /// Gets the physical device limits.
    /// </summary>
    public VkPhysicalDeviceLimits Limits => _limits;

    /// <summary>
    /// Gets the memory properties.
    /// </summary>
    public VkPhysicalDeviceMemoryProperties MemoryProperties => _memoryProperties;

    /// <summary>
    /// Gets the maximum compute workgroup size.
    /// </summary>
    public uint MaxWorkgroupSize => Math.Min(_limits.maxComputeWorkGroupSizeX,
        Math.Min(_limits.maxComputeWorkGroupSizeY, _limits.maxComputeWorkGroupSizeZ));

    /// <summary>
    /// Gets the maximum compute shared memory size.
    /// </summary>
    public uint MaxSharedMemorySize => _limits.maxComputeSharedMemorySize;

    /// <summary>
    /// Gets the maximum storage buffer range.
    /// </summary>
    public uint MaxStorageBufferRange => _limits.maxStorageBufferRange;

    /// <summary>
    /// True when the device supports 64-bit floats in shaders (shaderFloat64) and the feature is enabled.
    /// </summary>
    public bool SupportsShaderFloat64 => _shaderFloat64;

    /// <summary>
    /// True when the device supports 64-bit integers in shaders (shaderInt64) and the feature is enabled.
    /// </summary>
    public bool SupportsShaderInt64 => _shaderInt64;

    /// <summary>
    /// Gets the total device-local memory in bytes by summing all device-local heaps.
    /// </summary>
    public long TotalDeviceLocalMemoryBytes
    {
        get
        {
            long total = 0;
            for (int i = 0; i < _memoryProperties.memoryHeapCount; i++)
            {
                var heap = _memoryProperties.GetMemoryHeap(i);
                // VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x1
                if ((heap.flags & 0x1) != 0)
                {
                    total += (long)heap.size;
                }
            }
            return total;
        }
    }

    private VulkanDevice()
    {
    }

    /// <summary>
    /// Initializes the Vulkan device.
    /// </summary>
    /// <returns>True if initialization succeeded.</returns>
    public bool Initialize()
    {
        if (_initialized && !_disposed)
        {
            return true;
        }

        if (_disposed)
        {
            InitializationFailure = "The Vulkan device was disposed.";
            return false;
        }

        if (!VulkanNativeBindings.IsPlatformSupported)
        {
            InitializationFailure = "The Vulkan loader (vulkan-1) could not be loaded.";
            return false;
        }

        try
        {
            // On macOS, set VK_ICD_FILENAMES so the Vulkan loader can discover MoltenVK.
            // The MoltenVK_icd.json file is copied to the output directory by the
            // AiDotNet.Native.MoltenVK NuGet package build targets.
            if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
            {
                SetMoltenVKIcdPath();
            }

            _lastVkResult = NoVkResult;
            if (!CreateInstance())
            {
                InitializationFailure = $"CreateInstance failed ({DescribeLastVkResult()}).";
                return false;
            }

            _lastVkResult = NoVkResult;
            if (!SelectPhysicalDevice())
            {
                InitializationFailure = $"SelectPhysicalDevice failed ({DescribeLastVkResult()}).";
                Cleanup();
                return false;
            }

            _lastVkResult = NoVkResult;
            if (!CreateLogicalDevice())
            {
                InitializationFailure = $"CreateLogicalDevice failed ({DescribeLastVkResult()}).";
                Cleanup();
                return false;
            }

            _lastVkResult = NoVkResult;
            if (!CreateCommandPool())
            {
                InitializationFailure = $"CreateCommandPool failed ({DescribeLastVkResult()}).";
                Cleanup();
                return false;
            }

            _lastVkResult = NoVkResult;
            if (!CreateFence())
            {
                InitializationFailure = $"CreateFence failed ({DescribeLastVkResult()}).";
                Cleanup();
                return false;
            }

            _initialized = true;
            InitializationFailure = string.Empty;
            return true;
        }
        catch (Exception ex)
        {
            InitializationFailure = $"{ex.GetType().Name}: {ex.Message}";
            Cleanup();
            return false;
        }
    }

    /// <summary>
    /// Sets VK_ICD_FILENAMES to point to MoltenVK_icd.json in the application output directory,
    /// enabling the Vulkan loader to discover MoltenVK as an installable client driver on macOS.
    /// Only sets the variable if MoltenVK_icd.json exists and VK_ICD_FILENAMES is not already set.
    /// </summary>
    private static void SetMoltenVKIcdPath()
    {
        // Don't override if the user has already configured ICD discovery
        if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("VK_ICD_FILENAMES")))
        {
            return;
        }

        // Look for MoltenVK_icd.json next to the executing assembly (output directory)
        string baseDir = AppContext.BaseDirectory;
        string icdPath = Path.Combine(baseDir, "MoltenVK_icd.json");

        if (File.Exists(icdPath))
        {
            Environment.SetEnvironmentVariable("VK_ICD_FILENAMES", icdPath);
        }
    }

    // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR — required for MoltenVK on macOS
    private const uint VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR = 0x00000001;

    private bool CreateInstance()
    {
        var appNameBytes = Encoding.UTF8.GetBytes("AiDotNet.Tensors\0");
        var engineNameBytes = Encoding.UTF8.GetBytes("DirectGpu\0");

        // MoltenVK on macOS requires the portability enumeration extension
        bool isMacOS = RuntimeInformation.IsOSPlatform(OSPlatform.OSX);

        fixed (byte* pAppName = appNameBytes)
        fixed (byte* pEngineName = engineNameBytes)
        {
            var appInfo = new VkApplicationInfo
            {
                sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_APPLICATION_INFO,
                pNext = null,
                pApplicationName = pAppName,
                applicationVersion = 1,
                pEngineName = pEngineName,
                engineVersion = 1,
                apiVersion = _instanceApiVersion = SelectInstanceApiVersion()
            };

            uint instanceFlags = 0;
            uint extensionCount = 0;
            byte** ppExtensions = null;

            // For MoltenVK, enable portability enumeration
            var portabilityExtName = Encoding.UTF8.GetBytes("VK_KHR_portability_enumeration\0");
            fixed (byte* pPortabilityExt = portabilityExtName)
            {
                byte*[] extensions = [pPortabilityExt];
                if (isMacOS)
                {
                    instanceFlags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
                    extensionCount = 1;
                    fixed (byte** pExtensions = extensions)
                    {
                        ppExtensions = pExtensions;

                        var createInfo = new VkInstanceCreateInfo
                        {
                            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                            pNext = null,
                            flags = instanceFlags,
                            pApplicationInfo = &appInfo,
                            enabledLayerCount = 0,
                            ppEnabledLayerNames = null,
                            enabledExtensionCount = extensionCount,
                            ppEnabledExtensionNames = ppExtensions
                        };

                        var result = VulkanNativeBindings.vkCreateInstance(&createInfo, IntPtr.Zero, out _instance_vk);
                        _lastVkResult = result;
                        if (result == VulkanNativeBindings.VK_SUCCESS && _instance_vk != IntPtr.Zero)
                        {
                            return true;
                        }

                        // Fall through to try without portability extension
                    }
                }

                // Non-macOS or macOS fallback without portability extension
                var fallbackCreateInfo = new VkInstanceCreateInfo
                {
                    sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                    pNext = null,
                    flags = 0,
                    pApplicationInfo = &appInfo,
                    enabledLayerCount = 0,
                    ppEnabledLayerNames = null,
                    enabledExtensionCount = 0,
                    ppEnabledExtensionNames = null
                };

                var fallbackResult = VulkanNativeBindings.vkCreateInstance(&fallbackCreateInfo, IntPtr.Zero, out _instance_vk);
                _lastVkResult = fallbackResult;
                return fallbackResult == VulkanNativeBindings.VK_SUCCESS && _instance_vk != IntPtr.Zero;
            }
        }
    }

    private bool SelectPhysicalDevice()
    {
        // Guard: never call vkEnumeratePhysicalDevices with an invalid instance.
        // The Vulkan loader will crash the process (VUID-vkEnumeratePhysicalDevices-instance-parameter).
        if (_instance_vk == IntPtr.Zero)
        {
            return false;
        }

        uint deviceCount = 0;
        var result = VulkanNativeBindings.vkEnumeratePhysicalDevices(_instance_vk, ref deviceCount, null);
        if (result != VulkanNativeBindings.VK_SUCCESS || deviceCount == 0)
        {
            return false;
        }

        var devices = stackalloc IntPtr[(int)deviceCount];
        result = VulkanNativeBindings.vkEnumeratePhysicalDevices(_instance_vk, ref deviceCount, devices);
        if (result != VulkanNativeBindings.VK_SUCCESS)
        {
            return false;
        }

        // Find best device - prefer discrete GPU
        IntPtr bestDevice = IntPtr.Zero;
        int bestScore = -1;

        for (int i = 0; i < deviceCount; i++)
        {
            var device = devices[i];
            VkPhysicalDeviceProperties props;
            VulkanNativeBindings.vkGetPhysicalDeviceProperties(device, &props);

            // Check for compute queue
            if (!HasComputeQueue(device))
            {
                continue;
            }

            // An NVIDIA GPU CUDA_VISIBLE_DEVICES hides: Vulkan enumerates every GPU, and creating a device on a hidden
            // one opened a context on a GPU the process was told not to use.
            if (props.vendorID == CudaVisibleDevices.NvidiaVendorId && !IsCudaVisible(device, props.apiVersion))
            {
                continue;
            }

            int score = 0;
            switch (props.deviceType)
            {
                case VkPhysicalDeviceType.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                    score = 1000;
                    break;
                case VkPhysicalDeviceType.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                    score = 100;
                    break;
                case VkPhysicalDeviceType.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                    score = 50;
                    break;
                default:
                    score = 10;
                    break;
            }

            // Add score based on limits
            score += (int)(props.limits.maxComputeWorkGroupInvocations / 256);

            if (score > bestScore)
            {
                bestScore = score;
                bestDevice = device;
            }
        }

        if (bestDevice == IntPtr.Zero)
        {
            return false;
        }

        _physicalDevice = bestDevice;

        // Get device properties
        VkPhysicalDeviceProperties deviceProps;
        VulkanNativeBindings.vkGetPhysicalDeviceProperties(_physicalDevice, &deviceProps);
        _limits = deviceProps.limits;

        // Extract device name
        _deviceName = GetDeviceName(&deviceProps);
        _vendorName = GetVendorName(deviceProps.vendorID);

        // Get memory properties
        fixed (VkPhysicalDeviceMemoryProperties* pMemProps = &_memoryProperties)
        {
            VulkanNativeBindings.vkGetPhysicalDeviceMemoryProperties(_physicalDevice, pMemProps);
        }

        // Find compute queue family
        _computeQueueFamily = FindComputeQueueFamily(_physicalDevice);

        return true;
    }

    private static string GetDeviceName(VkPhysicalDeviceProperties* props)
    {
        // Find null terminator
        int length = 0;
        for (int i = 0; i < 256; i++)
        {
            if (props->deviceName[i] == 0)
            {
                break;
            }
            length++;
        }

        if (length == 0)
        {
            return string.Empty;
        }

        // Copy to managed array for .NET Framework compatibility
        var nameBytes = new byte[length];
        for (int i = 0; i < length; i++)
        {
            nameBytes[i] = props->deviceName[i];
        }

        return Encoding.UTF8.GetString(nameBytes);
    }

    private static string GetVendorName(uint vendorId) => vendorId switch
    {
        0x1002 => "AMD",
        0x1010 => "ImgTec",
        0x10DE => "NVIDIA",
        0x13B5 => "ARM",
        0x5143 => "Qualcomm",
        0x8086 => "Intel",
        _ => $"Unknown (0x{vendorId:X4})"
    };

    private bool HasComputeQueue(IntPtr device)
    {
        uint queueFamilyCount = 0;
        VulkanNativeBindings.vkGetPhysicalDeviceQueueFamilyProperties(device, ref queueFamilyCount, null);
        if (queueFamilyCount == 0)
        {
            return false;
        }

        var queueFamilies = stackalloc VkQueueFamilyProperties[(int)queueFamilyCount];
        VulkanNativeBindings.vkGetPhysicalDeviceQueueFamilyProperties(device, ref queueFamilyCount, queueFamilies);

        for (int i = 0; i < queueFamilyCount; i++)
        {
            if ((queueFamilies[i].queueFlags & VulkanNativeBindings.VK_QUEUE_COMPUTE_BIT) != 0)
            {
                return true;
            }
        }

        return false;
    }

    private uint FindComputeQueueFamily(IntPtr device)
    {
        uint queueFamilyCount = 0;
        VulkanNativeBindings.vkGetPhysicalDeviceQueueFamilyProperties(device, ref queueFamilyCount, null);

        var queueFamilies = stackalloc VkQueueFamilyProperties[(int)queueFamilyCount];
        VulkanNativeBindings.vkGetPhysicalDeviceQueueFamilyProperties(device, ref queueFamilyCount, queueFamilies);

        // Prefer dedicated compute queue (no graphics)
        for (uint i = 0; i < queueFamilyCount; i++)
        {
            if ((queueFamilies[i].queueFlags & VulkanNativeBindings.VK_QUEUE_COMPUTE_BIT) != 0 &&
                (queueFamilies[i].queueFlags & VulkanNativeBindings.VK_QUEUE_GRAPHICS_BIT) == 0)
            {
                return i;
            }
        }

        // Fall back to any compute queue
        for (uint i = 0; i < queueFamilyCount; i++)
        {
            if ((queueFamilies[i].queueFlags & VulkanNativeBindings.VK_QUEUE_COMPUTE_BIT) != 0)
            {
                return i;
            }
        }

        return 0;
    }

    // The instance API version requested: 1.1 when the loader supports it (vkGetPhysicalDeviceFeatures2 needs it), else 1.0.
    private uint _instanceApiVersion = (uint)VulkanNativeBindings.VK_API_VERSION_1_0;

    /// <summary>Whether the physical device supports shaderFloat64.</summary>
    public bool Float64Supported { get; private set; }

    /// <summary>Whether the physical device supports shaderInt64.</summary>
    public bool Int64Supported { get; private set; }

    /// <summary>Whether the device was created with shaderFloat64 enabled (double arithmetic in shaders).</summary>
    public bool Float64Enabled { get; private set; }

    /// <summary>Whether the device was created with shaderInt64 enabled.</summary>
    public bool Int64Enabled { get; private set; }

    /// <summary>Whether 64-bit buffer atomics (VK_KHR_shader_atomic_int64) were enabled.</summary>
    public bool BufferInt64AtomicsEnabled { get; private set; }

    /// <summary>True when shaders may request SignedZeroInfNanPreserve for 64-bit floats (float controls), which the
    /// double-precision parity kernels need for their infinity and NaN results.</summary>
    public bool SignedZeroInfNanPreserveFloat64 { get; private set; }

    /// <summary>True when shaders may request DenormPreserve for 64-bit floats (float controls). Without it Vulkan lets a
    /// double operation flush a subnormal result to zero (2^-1022 * 0.5 may give 0), so the double kernels, which must
    /// equal the host's IEEE results, are offered only where it holds.</summary>
    internal bool DenormPreserveFloat64 { get; private set; }

    /// <summary>Whether 32-bit float buffer atomic add (VK_EXT_shader_atomic_float) was enabled.</summary>
    public bool BufferFloat32AtomicAddEnabled { get; private set; }

    /// <summary>Whether VK_KHR_cooperative_matrix was enabled (the device has its cooperativeMatrix feature).</summary>
    internal bool CooperativeMatrixEnabled { get; private set; }

    /// <summary>Whether shaderFloat16 was enabled (with the cooperative-matrix extension, for its fp16 shapes).</summary>
    internal bool ShaderFloat16Enabled { get; private set; }

    /// <summary>The cooperative-matrix shapes the device reports (empty without the extension).</summary>
    internal IReadOnlyList<VulkanCooperativeMatrixShape> CooperativeMatrixShapes { get; private set; } =
        Array.Empty<VulkanCooperativeMatrixShape>();

    /// <summary>The device's subgroup size where compute shaders have the basic subgroup operations, else 0.</summary>
    internal int ComputeSubgroupSize { get; private set; }

    /// <summary>
    /// Whether CUDA_VISIBLE_DEVICES leaves this NVIDIA device visible, matched by UUID. Without Vulkan 1.1 the UUID
    /// cannot be read; the device then counts as hidden whenever the variable is set.
    /// </summary>
    private bool IsCudaVisible(IntPtr device, uint deviceApiVersion)
    {
        if (CudaVisibleDevices.VisibleNvidiaUuids is null) return true;
        if (_instanceApiVersion < (uint)VulkanNativeBindings.VK_API_VERSION_1_1
            || deviceApiVersion < (uint)VulkanNativeBindings.VK_API_VERSION_1_1)
            return false;
        var id = new VkPhysicalDeviceIDProperties { sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
        var properties2 = new VkPhysicalDeviceProperties2
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext = &id,
        };
        VulkanNativeBindings.vkGetPhysicalDeviceProperties2(device, &properties2);
        return CudaVisibleDevices.IsVisible(new ReadOnlySpan<byte>(id.deviceUUID, 16));
    }

    private static uint SelectInstanceApiVersion()
    {
        try
        {
            uint loader = 0;
            if (VulkanNativeBindings.vkEnumerateInstanceVersion(&loader) == VulkanNativeBindings.VK_SUCCESS
                && loader >= (uint)VulkanNativeBindings.VK_API_VERSION_1_1)
                return (uint)VulkanNativeBindings.VK_API_VERSION_1_1;
        }
        catch (EntryPointNotFoundException)
        {
            // A Vulkan 1.0 loader has no vkEnumerateInstanceVersion; 1.0 is the only version it accepts.
        }
        return (uint)VulkanNativeBindings.VK_API_VERSION_1_0;
    }

    private HashSet<string> DeviceExtensions()
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        uint count = 0;
        if (VulkanNativeBindings.vkEnumerateDeviceExtensionProperties(_physicalDevice, null, &count, null) != VulkanNativeBindings.VK_SUCCESS || count == 0)
            return names;
        var properties = new VkExtensionProperties[count];
        fixed (VkExtensionProperties* p = properties)
        {
            if (VulkanNativeBindings.vkEnumerateDeviceExtensionProperties(_physicalDevice, null, &count, p) != VulkanNativeBindings.VK_SUCCESS)
                return names;
            for (int i = 0; i < count; i++)
            {
                string? name = Marshal.PtrToStringAnsi((IntPtr)p[i].extensionName);
                if (name is not null) names.Add(name);
            }
        }
        return names;
    }

    // Queries the cooperative-matrix and fp16 features into *coop and *float16 and, where cooperativeMatrix is supported,
    // adds the extension(s) and the two structs (only the features being enabled) to the creation chain, and records the
    // reported shapes and the compute subgroup size.
    private void EnableCooperativeMatrix(HashSet<string> available, uint deviceApiVersion, List<string> extensionNames,
        ref void* chain, VkPhysicalDeviceCooperativeMatrixFeaturesKHR* coop, VkPhysicalDeviceShaderFloat16Int8Features* float16,
        VkPhysicalDeviceSubgroupSizeControlFeatures* subgroupControl)
    {
        // A core feature exists only at the API version the application uses: the lower of the instance's (at most 1.1,
        // SelectInstanceApiVersion) and the device's. Below 1.2 shaderFloat16 comes from VK_KHR_shader_float16_int8.
        uint effectiveApiVersion = Math.Min(deviceApiVersion, _instanceApiVersion);
        bool float16Core = effectiveApiVersion >= (uint)VulkanNativeBindings.VK_API_VERSION_1_2;
        bool float16Extension = !float16Core && available.Contains(VulkanCooperativeMatrix.Float16Int8Extension);
        bool subgroupControlExtension = available.Contains(VulkanCooperativeMatrix.SubgroupSizeControlExtension);
        coop->pNext = float16Core || float16Extension ? float16 : null;
        float16->pNext = null;
        subgroupControl->pNext = coop->pNext;
        if (subgroupControlExtension) coop->pNext = subgroupControl;
        var query = new VkPhysicalDeviceFeatures2
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext = coop,
        };
        VulkanNativeBindings.vkGetPhysicalDeviceFeatures2(_physicalDevice, &query);
        if (coop->cooperativeMatrix == 0) return;
        bool shaderFloat16 = (float16Core || float16Extension) && float16->shaderFloat16 != 0;
        // Without computeFullSubgroups a cooperative-matrix pipeline cannot be given the full-subgroup requirement it
        // needs at Vulkan 1.1, so the extension is not enabled and the MoE GEMMs stay on the FMA kernels.
        if (!subgroupControlExtension || subgroupControl->computeFullSubgroups == 0) return;

        var subgroup = new VkPhysicalDeviceSubgroupProperties { sType = VulkanCooperativeMatrix.StructureTypeSubgroupProperties };
        var properties2 = new VkPhysicalDeviceProperties2
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext = &subgroup,
        };
        VulkanNativeBindings.vkGetPhysicalDeviceProperties2(_physicalDevice, &properties2);
        ComputeSubgroupSize = (subgroup.supportedStages & VulkanCooperativeMatrix.ShaderStageCompute) != 0
            && (subgroup.supportedOperations & VulkanCooperativeMatrix.SubgroupFeatureBasic) != 0
                ? (int)subgroup.subgroupSize
                : 0;
        try
        {
            CooperativeMatrixShapes = VulkanCooperativeMatrix.QueryShapes(_instance_vk, _physicalDevice);
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or MarshalDirectiveException)
        {
            CooperativeMatrixShapes = Array.Empty<VulkanCooperativeMatrixShape>();
        }

        extensionNames.Add(VulkanCooperativeMatrix.Extension);
        extensionNames.Add(VulkanCooperativeMatrix.SubgroupSizeControlExtension);
        coop->cooperativeMatrixRobustBufferAccess = 0;
        coop->pNext = chain;
        chain = coop;
        subgroupControl->subgroupSizeControl = 0;
        subgroupControl->pNext = chain;
        chain = subgroupControl;
        CooperativeMatrixEnabled = true;
        if (shaderFloat16)
        {
            if (float16Extension) extensionNames.Add(VulkanCooperativeMatrix.Float16Int8Extension);
            float16->shaderInt8 = 0;
            float16->pNext = chain;
            chain = float16;
            ShaderFloat16Enabled = true;
        }
    }

    private bool CreateLogicalDevice()
    {
        float queuePriority = 1.0f;

        var queueCreateInfo = new VkDeviceQueueCreateInfo
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext = null,
            flags = 0,
            queueFamilyIndex = _computeQueueFamily,
            queueCount = 1,
            pQueuePriorities = &queuePriority
        };

        // Enable the optional features the kernels rely on, where the device has them: double and 64-bit integer
        // arithmetic, 64-bit buffer atomics and float atomic add. Using one in a shader without enabling it is invalid
        // usage that only lenient drivers tolerate. A shader needing an absent feature fails to build and its op falls back.
        VkPhysicalDeviceFeatures supported;
        // VkPhysicalDeviceFeatures is the 55 VkBool32 words the binding fills.
        VulkanNativeBindings.vkGetPhysicalDeviceFeatures(_physicalDevice, (uint*)&supported);
        VkPhysicalDeviceFeatures enabled = default;
        foreach (int feature in new[] { VkPhysicalDeviceFeatures.ShaderFloat64, VkPhysicalDeviceFeatures.ShaderInt64, VkPhysicalDeviceFeatures.ShaderInt16 })
            enabled.Bits[feature] = supported.Bits[feature];
        Float64Supported = supported.Bits[VkPhysicalDeviceFeatures.ShaderFloat64] != 0;
        Int64Supported = supported.Bits[VkPhysicalDeviceFeatures.ShaderInt64] != 0;
        Float64Enabled = enabled.Bits[VkPhysicalDeviceFeatures.ShaderFloat64] != 0;
        Int64Enabled = enabled.Bits[VkPhysicalDeviceFeatures.ShaderInt64] != 0;
        _shaderFloat64 = Float64Enabled;
        _shaderInt64 = Int64Enabled;

        const string AtomicInt64Extension = "VK_KHR_shader_atomic_int64";
        const string AtomicFloatExtension = "VK_EXT_shader_atomic_float";
        var available = DeviceExtensions();
        var atomicInt64 = new VkPhysicalDeviceShaderAtomicInt64Features { sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES };
        var atomicFloat = new VkPhysicalDeviceShaderAtomicFloatFeaturesEXT { sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT };
        var coopFeatures = new VkPhysicalDeviceCooperativeMatrixFeaturesKHR { sType = VulkanCooperativeMatrix.StructureTypeFeatures };
        var float16Features = new VkPhysicalDeviceShaderFloat16Int8Features { sType = VulkanCooperativeMatrix.StructureTypeFloat16Int8Features };
        var subgroupControlFeatures = new VkPhysicalDeviceSubgroupSizeControlFeatures { sType = VulkanCooperativeMatrix.StructureTypeSubgroupSizeControlFeatures };
        var extensionNames = new List<string>();
        void* chain = null;
        VkPhysicalDeviceProperties deviceProperties;
        VulkanNativeBindings.vkGetPhysicalDeviceProperties(_physicalDevice, &deviceProperties);
        // The extension feature structs are queried with vkGetPhysicalDeviceFeatures2, which needs a 1.1 instance and device.
        if (_instanceApiVersion >= (uint)VulkanNativeBindings.VK_API_VERSION_1_1
            && deviceProperties.apiVersion >= (uint)VulkanNativeBindings.VK_API_VERSION_1_1)
        {
            bool hasInt64 = available.Contains(AtomicInt64Extension), hasFloat = available.Contains(AtomicFloatExtension);
            atomicInt64.pNext = hasFloat ? &atomicFloat : null;
            var query = new VkPhysicalDeviceFeatures2
            {
                sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                pNext = hasInt64 ? &atomicInt64 : (hasFloat ? &atomicFloat : null),
            };
            if (hasInt64 || hasFloat) VulkanNativeBindings.vkGetPhysicalDeviceFeatures2(_physicalDevice, &query);
            // The query filled each struct with what the device supports; enabling exactly that is valid. Rebuild the
            // chain for creation from only the extensions being enabled.
            atomicInt64.pNext = null;
            atomicFloat.pNext = null;
            if (hasFloat)
            {
                extensionNames.Add(AtomicFloatExtension);
                atomicFloat.pNext = chain;
                chain = &atomicFloat;
                BufferFloat32AtomicAddEnabled = atomicFloat.Bits[1] != 0;   // shaderBufferFloat32AtomicAdd
            }
            if (hasInt64)
            {
                extensionNames.Add(AtomicInt64Extension);
                atomicInt64.pNext = chain;
                chain = &atomicInt64;
                BufferInt64AtomicsEnabled = atomicInt64.shaderBufferInt64Atomics != 0;
            }

            // Float controls: core in 1.2, else VK_KHR_shader_float_controls (enabled here so shaders may use it).
            const string FloatControlsExtension = "VK_KHR_shader_float_controls";
            bool floatControlsCore = deviceProperties.apiVersion >= (uint)VulkanNativeBindings.VK_API_VERSION_1_2;
            bool hasFloatControls = floatControlsCore || available.Contains(FloatControlsExtension);
            if (hasFloatControls)
            {
                var floatControls = new VkPhysicalDeviceFloatControlsProperties
                {
                    sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES,
                };
                var properties2 = new VkPhysicalDeviceProperties2
                {
                    sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                    pNext = &floatControls,
                };
                VulkanNativeBindings.vkGetPhysicalDeviceProperties2(_physicalDevice, &properties2);
                SignedZeroInfNanPreserveFloat64 = _shaderFloat64
                    && floatControls.Bits[VkPhysicalDeviceFloatControlsProperties.SignedZeroInfNanPreserveFloat64] != 0;
                DenormPreserveFloat64 = _shaderFloat64
                    && floatControls.Bits[VkPhysicalDeviceFloatControlsProperties.DenormPreserveFloat64] != 0;
                if ((SignedZeroInfNanPreserveFloat64 || DenormPreserveFloat64) && !floatControlsCore)
                    extensionNames.Add(FloatControlsExtension);
            }
            // VK_KHR_cooperative_matrix (the fused MoE GEMMs' matrix units, MatrixCoreMoeKernels), enabled only where the
            // device has its cooperativeMatrix feature; shaderFloat16 with it for the fp16 shapes.
            if (available.Contains(VulkanCooperativeMatrix.Extension))
                EnableCooperativeMatrix(available, deviceProperties.apiVersion, extensionNames, ref chain, &coopFeatures, &float16Features,
                    &subgroupControlFeatures);
        }
        VulkanTorchParityElementwiseKernels.PreserveDoubleSpecials = SignedZeroInfNanPreserveFloat64;
        VulkanTorchParityElementwiseKernels.PreserveDoubleDenormals = DenormPreserveFloat64;

        var nameBytes = new byte[extensionNames.Count][];
        for (int i = 0; i < nameBytes.Length; i++) nameBytes[i] = Encoding.UTF8.GetBytes(extensionNames[i] + "\0");
        var handles = new GCHandle[nameBytes.Length];
        var namePointers = new IntPtr[nameBytes.Length];
        try
        {
            for (int i = 0; i < nameBytes.Length; i++)
            {
                handles[i] = GCHandle.Alloc(nameBytes[i], GCHandleType.Pinned);
                namePointers[i] = handles[i].AddrOfPinnedObject();
            }
            fixed (IntPtr* pNames = namePointers)
            {
                var deviceCreateInfo = new VkDeviceCreateInfo
                {
                    sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                    pNext = chain,
                    flags = 0,
                    queueCreateInfoCount = 1,
                    pQueueCreateInfos = &queueCreateInfo,
                    enabledLayerCount = 0,
                    ppEnabledLayerNames = null,
                    enabledExtensionCount = (uint)nameBytes.Length,
                    ppEnabledExtensionNames = nameBytes.Length > 0 ? (byte**)pNames : null,
                    pEnabledFeatures = &enabled
                };
                _lastVkResult = VulkanNativeBindings.vkCreateDevice(_physicalDevice, &deviceCreateInfo, IntPtr.Zero, out _device);
            }
        }
        finally
        {
            foreach (var handle in handles) if (handle.IsAllocated) handle.Free();
        }

        var result = _lastVkResult;
        _lastVkResult = result;
        if (result != VulkanNativeBindings.VK_SUCCESS)
        {
            return false;
        }

        VulkanNativeBindings.vkGetDeviceQueue(_device, _computeQueueFamily, 0, out _computeQueue);
        return _computeQueue != IntPtr.Zero;
    }

    private bool CreateCommandPool()
    {
        var createInfo = new VkCommandPoolCreateInfo
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext = null,
            flags = VkCommandPoolCreateFlags.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex = _computeQueueFamily
        };

        var result = VulkanNativeBindings.vkCreateCommandPool(_device, &createInfo, IntPtr.Zero, out _commandPool);
        _lastVkResult = result;
        return result == VulkanNativeBindings.VK_SUCCESS;
    }

    private bool CreateFence()
    {
        var createInfo = new VkFenceCreateInfo
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext = null,
            flags = 0
        };

        var result = VulkanNativeBindings.vkCreateFence(_device, &createInfo, IntPtr.Zero, out _fence);
        _lastVkResult = result;
        return result == VulkanNativeBindings.VK_SUCCESS;
    }

    /// <summary>
    /// Finds a suitable memory type for allocation.
    /// </summary>
    /// <param name="typeFilter">Memory type bits from requirements.</param>
    /// <param name="properties">Required memory property flags.</param>
    /// <returns>Memory type index, or -1 if not found.</returns>
    public int FindMemoryType(uint typeFilter, uint properties)
    {
        for (int i = 0; i < _memoryProperties.memoryTypeCount; i++)
        {
            if ((typeFilter & (1u << i)) != 0)
            {
                var memType = _memoryProperties.GetMemoryType(i);
                if ((memType.propertyFlags & properties) == properties)
                {
                    return i;
                }
            }
        }
        return -1;
    }

    /// <summary>
    /// Waits for the device to become idle.
    /// </summary>
    public void WaitIdle()
    {
        if (_device != IntPtr.Zero)
        {
            // The binding counts the drain for the residency probe, as it does for the teardown and fence waits.
            VulkanNativeBindings.vkDeviceWaitIdle(_device);
            // Everything submitted without waiting has now executed: hand its resources back.
            WaitForPendingSubmissions();
        }
    }

    /// <summary>
    /// Acquires per-thread command resources (command pool, command buffer, fence).
    /// Each thread gets its own pool to avoid Vulkan thread-safety violations.
    /// </summary>
    public ThreadCommandResources AcquireThreadResources()
    {
        if (!_initialized || _disposed)
        {
            throw new GpuCapabilityUnavailableException("Vulkan device not initialized.");
        }

        // Managed thread IDs can be reused after a thread exits, but this is safe:
        // Vulkan resources are thread-agnostic handles, and SubmitAndWait uses a lock
        // for queue serialization. Reused IDs simply reuse valid, idle resources.
        int threadId = Environment.CurrentManagedThreadId;
        if (_threadResources.TryGetValue(threadId, out var existing))
        {
            return existing;
        }

        // Create per-thread command pool
        var poolCreateInfo = new VkCommandPoolCreateInfo
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext = null,
            flags = VkCommandPoolCreateFlags.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex = _computeQueueFamily
        };

        IntPtr commandPool;
        int poolResult = VulkanNativeBindings.vkCreateCommandPool(_device, &poolCreateInfo, IntPtr.Zero, out commandPool);
        if (poolResult != VulkanNativeBindings.VK_SUCCESS)
        {
            throw new InvalidOperationException($"Failed to create per-thread command pool: {poolResult}");
        }

        // Allocate command buffer from per-thread pool
        var allocInfo = new VkCommandBufferAllocateInfo
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext = null,
            commandPool = commandPool,
            level = VulkanNativeBindings.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount = 1
        };

        IntPtr commandBuffer;
        int allocResult = VulkanNativeBindings.vkAllocateCommandBuffers(_device, &allocInfo, &commandBuffer);
        if (allocResult != VulkanNativeBindings.VK_SUCCESS)
        {
            VulkanNativeBindings.vkDestroyCommandPool(_device, commandPool, IntPtr.Zero);
            throw new InvalidOperationException($"Failed to allocate per-thread command buffer: {allocResult}");
        }

        // Create per-thread fence
        var fenceCreateInfo = new VkFenceCreateInfo
        {
            sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext = null,
            flags = 0
        };

        IntPtr fence;
        int fenceResult = VulkanNativeBindings.vkCreateFence(_device, &fenceCreateInfo, IntPtr.Zero, out fence);
        if (fenceResult != VulkanNativeBindings.VK_SUCCESS)
        {
            VulkanNativeBindings.vkDestroyCommandPool(_device, commandPool, IntPtr.Zero);
            throw new InvalidOperationException($"Failed to create per-thread fence: {fenceResult}");
        }

        var resources = new ThreadCommandResources(commandPool, commandBuffer, fence);
        _threadResources.TryAdd(threadId, resources);
        return resources;
    }

    /// <summary>
    /// Submits a command buffer and waits for completion using per-thread fence.
    /// </summary>
    private volatile bool _deviceWarmedUp;

    // On first submit, wait for the device to be fully idle to avoid cold-start race
    // conditions with AMD Vulkan drivers that return VK_ERROR_DEVICE_LOST (-2) on
    // the first queue submit if the driver hasn't finished internal initialization.
    private void EnsureDeviceWarm()
    {
        if (_deviceWarmedUp) return;
        lock (_submitLock)
        {
            if (!_deviceWarmedUp)
            {
                VulkanNativeBindings.vkDeviceWaitIdle(_device);
                _deviceWarmedUp = true;
            }
        }
    }

    public void SubmitAndWait(IntPtr commandBuffer, IntPtr fence)
    {
        if (_device == IntPtr.Zero || _computeQueue == IntPtr.Zero || fence == IntPtr.Zero)
        {
            return;
        }

        EnsureDeviceWarm();

        // A submission that is waited for is a point where the host is about to look at device state (a transfer,
        // a batch, a timestamp), so everything submitted without waiting finishes first. It also means a waited
        // submission never needs a barrier against the unwaited ones before it.
        WaitForPendingSubmissions();

        // Vulkan spec requires external synchronization for vkQueueSubmit on the same queue
        lock (_submitLock)
        {
            // Reset fence before reuse
            var fencePtr = fence;
            int resetResult = VulkanNativeBindings.vkResetFences(_device, 1, &fencePtr);
            if (resetResult != VulkanNativeBindings.VK_SUCCESS)
            {
                throw new InvalidOperationException($"vkResetFences failed with result: {resetResult}");
            }

            var submitInfo = new VkSubmitInfo
            {
                sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext = null,
                waitSemaphoreCount = 0,
                pWaitSemaphores = null,
                pWaitDstStageMask = null,
                commandBufferCount = 1,
                pCommandBuffers = &commandBuffer,
                signalSemaphoreCount = 0,
                pSignalSemaphores = null
            };

            var submitResult = VulkanNativeBindings.vkQueueSubmit(_computeQueue, 1, &submitInfo, fence);
            if (submitResult != VulkanNativeBindings.VK_SUCCESS)
            {
                // Retry once after a short wait — AMD drivers sometimes need extra
                // time on first submit after device creation
                VulkanNativeBindings.vkDeviceWaitIdle(_device);
                fencePtr = fence;
                VulkanNativeBindings.vkResetFences(_device, 1, &fencePtr);
                submitResult = VulkanNativeBindings.vkQueueSubmit(_computeQueue, 1, &submitInfo, fence);
                if (submitResult != VulkanNativeBindings.VK_SUCCESS)
                {
                    throw new InvalidOperationException($"vkQueueSubmit failed with error code {submitResult}");
                }
            }
        }

        // Wait outside the submit lock - each thread has its own fence
        var waitFencePtr = fence;
        var waitResult = VulkanNativeBindings.vkWaitForFences(_device, 1, &waitFencePtr, 1, ulong.MaxValue);
        if (waitResult != VulkanNativeBindings.VK_SUCCESS)
        {
            throw new InvalidOperationException($"vkWaitForFences failed with error code {waitResult}");
        }
    }

    /// <summary>
    /// Submits a command buffer and waits for completion using the shared fence (legacy).
    /// </summary>
    public void SubmitAndWait(IntPtr commandBuffer)
    {
        SubmitAndWait(commandBuffer, _fence);
    }

    private void Cleanup()
    {
        DestroyDeferredSubmissionResources();

        // The capabilities belong to the device being released: a retry of Initialize must not inherit them.
        CooperativeMatrixEnabled = false;
        ShaderFloat16Enabled = false;
        CooperativeMatrixShapes = Array.Empty<VulkanCooperativeMatrixShape>();
        ComputeSubgroupSize = 0;

        // Clean up per-thread resources
        foreach (var kvp in _threadResources)
        {
            var res = kvp.Value;
            if (res.Fence != IntPtr.Zero && _device != IntPtr.Zero)
            {
                VulkanNativeBindings.vkDestroyFence(_device, res.Fence, IntPtr.Zero);
            }
            if (res.CommandPool != IntPtr.Zero && _device != IntPtr.Zero)
            {
                VulkanNativeBindings.vkDestroyCommandPool(_device, res.CommandPool, IntPtr.Zero);
            }
        }
        _threadResources.Clear();

        if (_fence != IntPtr.Zero)
        {
            VulkanNativeBindings.vkDestroyFence(_device, _fence, IntPtr.Zero);
            _fence = IntPtr.Zero;
        }

        if (_commandPool != IntPtr.Zero)
        {
            VulkanNativeBindings.vkDestroyCommandPool(_device, _commandPool, IntPtr.Zero);
            _commandPool = IntPtr.Zero;
        }

        if (_device != IntPtr.Zero)
        {
            VulkanNativeBindings.vkDestroyDevice(_device, IntPtr.Zero);
            _device = IntPtr.Zero;
        }

        if (_instance_vk != IntPtr.Zero)
        {
            VulkanNativeBindings.vkDestroyInstance(_instance_vk, IntPtr.Zero);
            _instance_vk = IntPtr.Zero;
        }
    }

    /// <summary>
    /// Disposes the Vulkan device and releases resources.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        WaitIdle();
        Cleanup();
        _initialized = false;
    }

    public override string ToString()
    {
        return $"VulkanDevice[{_vendorName} {_deviceName}]";
    }
}

/// <summary>
/// Per-thread Vulkan command resources (command pool, command buffer, fence).
/// Each thread needs its own command pool because Vulkan command pools are not thread-safe.
/// </summary>
public readonly struct ThreadCommandResources
{
    public IntPtr CommandPool { get; }
    public IntPtr CommandBuffer { get; }
    public IntPtr Fence { get; }

    public ThreadCommandResources(IntPtr commandPool, IntPtr commandBuffer, IntPtr fence)
    {
        CommandPool = commandPool;
        CommandBuffer = commandBuffer;
        Fence = fence;
    }
}
