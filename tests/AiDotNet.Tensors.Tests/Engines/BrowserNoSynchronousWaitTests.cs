#if NET7_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Text;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// #1811: no synchronous wait on a task is reachable from the code a browser build runs GPU work through. In a browser
/// WebGPU completes every submission on the page's event loop, the same thread as the caller on single-threaded
/// WebAssembly, so a <c>.GetAwaiter().GetResult()</c>, <c>.Wait()</c> or <c>.Result</c> there never returns.
/// </summary>
/// <remarks>
/// <para>
/// The check reads IL. From every member of the browser entry points (the awaitable WebGPU backend, the async engine
/// and its factory, the async plan and training-step routes) it follows every direct call, constructor, delegate target
/// and async or iterator state machine into this library, and dispatch through an interface or virtual member into
/// every WebGPU type that implements it. In each reachable method it flags a call to <c>Task.Wait</c>,
/// <c>Task&lt;T&gt;.Result</c>, <c>ValueTask&lt;T&gt;.Result</c>, or a task awaiter's <c>GetResult</c> outside the
/// await pattern (in a state machine, one <c>GetResult</c> per <c>AwaitOnCompleted</c> is an await).
/// </para>
/// <para>
/// Not followed: dispatch through an interface into a non-WebGPU type (no other GPU backend exists in a browser, and
/// <see cref="WebGpuBackend"/>'s public constructor throws there), and delegates handed in by callers (a compiled
/// step's body runs on the plan's synchronous engine, which in a browser is the CPU engine).
/// </para>
/// </remarks>
public sealed class BrowserNoSynchronousWaitTests
{
    private const BindingFlags Declared = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance
        | BindingFlags.Static | BindingFlags.DeclaredOnly;

    private static readonly Dictionary<short, OpCode> OpCodesByValue = typeof(OpCodes)
        .GetFields(BindingFlags.Public | BindingFlags.Static)
        .Select(f => (OpCode)f.GetValue(null)!)
        .ToDictionary(o => o.Value);

    private static readonly Assembly Library = typeof(IAsyncEngine).Assembly;

    [Fact]
    public void No_synchronous_task_wait_is_reachable_from_the_browser_gpu_entry_points()
    {
        var roots = new List<MethodBase>();
        foreach (var type in new[]
                 {
                     typeof(WebGpuAwaitableBackend), typeof(AwaitableGpuTensorEngine), typeof(AsyncEngine),
                     typeof(AsyncTrainingSteps), typeof(AsyncOptimizer<>), typeof(AsyncSgd<>), typeof(AsyncAdam<>),
                     Library.GetType("AiDotNet.Tensors.Engines.Compilation.AsyncStepRouting", throwOnError: true)!,
                 })
            roots.AddRange(type.GetMethods(Declared).Cast<MethodBase>().Concat(type.GetConstructors(Declared)));
        var plan = Library.GetType("AiDotNet.Tensors.Engines.Compilation.CompiledInferencePlan`1", throwOnError: true)!;
        roots.AddRange(plan.GetMethods(Declared).Where(m => m.Name == "ExecuteStepsAsync"));
        Assert.Contains(roots, r => r.Name == "ExecuteStepsAsync");

        var (visited, violations) = Scan(roots);

        // The scan must really have walked into the WebGPU kernels and the async engine, or an empty report proves nothing.
        var reached = visited.Keys.Select(n => n.Method).ToList();
        Assert.Contains(reached, m => m.DeclaringType == typeof(WebGpuBackend) && m.Name == "Dispatch3BufferAsync");
        Assert.Contains(reached, m => m.DeclaringType == typeof(WebGpuBackend) && m.Name == "ReduceFloat64Async");
        Assert.Contains(reached, m => m.DeclaringType == typeof(WebGpuBackend) && m.Name == "GemmAsync");
        Assert.Contains(reached, m => m.DeclaringType == typeof(WebGpuBuffer) && m.Name == "CopyBytesToAsync");
        Assert.Contains(reached, m => m.DeclaringType == typeof(CpuEngine) && m.Name == "TensorMatMul");

        if (violations.Count == 0) return;
        var report = new StringBuilder("Synchronous waits reachable in a browser build:\n");
        foreach (var (node, call) in violations)
            report.Append("  ").Append(Describe(node.Method)).Append(" calls ").Append(call).Append("\n    via ")
                .Append(string.Join(" <- ", Chain(node, visited).Select(Describe))).Append('\n');
        Assert.Fail(report.ToString());
    }

    [Fact]
    public void The_only_browser_webgpu_backend_is_the_awaitable_backends_private_core()
    {
        // In a browser the public constructor throws; the internal one, which does not, is called only to build the
        // awaitable backend's private core. So no code outside that core can hold a WebGpuBackend there.
        var internalConstructor = typeof(WebGpuBackend).GetConstructor(BindingFlags.Instance | BindingFlags.NonPublic,
            new[] { typeof(bool) })!;
        Assert.NotNull(internalConstructor);
        var callers = new List<MethodBase>();
        foreach (var type in Library.GetTypes())
            foreach (var method in type.GetMethods(Declared).Cast<MethodBase>().Concat(type.GetConstructors(Declared)))
                if (Callees(method).Any(c => c.MetadataToken == internalConstructor.MetadataToken && c.Module == internalConstructor.Module))
                    callers.Add(method);
        Assert.NotEmpty(callers);
        Assert.All(callers, c => Assert.True(
            c.DeclaringType == typeof(WebGpuAwaitableBackend) || (c.DeclaringType == typeof(WebGpuBackend) && c.IsConstructor),
            $"{Describe(c)} builds a WebGpuBackend that a browser could hold synchronously"));
        // The awaitable backend keeps its core private: no member returns or exposes a WebGpuBackend.
        Assert.DoesNotContain(typeof(WebGpuAwaitableBackend).GetMembers(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static),
            m => m is PropertyInfo p && p.PropertyType == typeof(WebGpuBackend) || m is MethodInfo mi && mi.ReturnType == typeof(WebGpuBackend));
    }

    [Fact]
    public void The_scan_detects_a_synchronous_wait()
    {
        var (_, violations) = Scan(new MethodBase[] { typeof(Fixture).GetMethod(nameof(Fixture.Blocks), Declared)! });
        Assert.Contains(violations, v => v.Call.Contains("GetResult"));
        var (_, viaHelper) = Scan(new MethodBase[] { typeof(Fixture).GetMethod(nameof(Fixture.CallsBlockingHelper), Declared)! });
        Assert.Contains(viaHelper, v => v.Call.Contains("Wait"));
        var (_, awaits) = Scan(new MethodBase[] { typeof(Fixture).GetMethod(nameof(Fixture.AwaitsAsync), Declared)! });
        Assert.Empty(awaits);
    }

    private static class Fixture
    {
        public static int Blocks() => System.Threading.Tasks.Task.FromResult(1).GetAwaiter().GetResult();

        public static void CallsBlockingHelper() => Helper();

        private static void Helper() => System.Threading.Tasks.Task.Delay(1).Wait();

        public static async System.Threading.Tasks.Task<int> AwaitsAsync()
        {
            await System.Threading.Tasks.Task.Delay(1).ConfigureAwait(false);
            return await System.Threading.Tasks.Task.FromResult(2);
        }
    }

    // A method is scanned in one of two contexts. Inside the awaitable backend's private WebGpuBackend core (reached only
    // through WebGpuAwaitableBackend), dispatch through any interface can land on WebGpuBackend itself. Everywhere else
    // it cannot: no other code in a browser holds a WebGpuBackend (its public constructor throws there, and
    // The_only_browser_webgpu_backend_is_the_awaitable_backends_private_core checks nothing else builds one), so dispatch
    // through IDirectGpuBackend outside the core never reaches WebGPU's synchronous members.
    private readonly record struct Node(MethodBase Method, bool Core);

    private static (Dictionary<Node, Node?> Visited, List<(Node Method, string Call)> Violations) Scan(
        IEnumerable<MethodBase> roots)
    {
        var assemblies = new HashSet<Assembly> { Library, typeof(Fixture).Assembly };
        var visited = new Dictionary<Node, Node?>();
        var queue = new Queue<Node>();
        void Enqueue(MethodBase method, Node? from)
        {
            method = Definition(method);
            if (!assemblies.Contains(method.Module.Assembly)) return;
            // Test-assembly methods other than the fixture are not part of the library.
            if (method.Module.Assembly == typeof(Fixture).Assembly && method.DeclaringType?.DeclaringType != typeof(BrowserNoSynchronousWaitTests)
                && method.DeclaringType != typeof(Fixture) && method.DeclaringType?.DeclaringType != typeof(Fixture)) return;
            if (IsNativeBackend(method.DeclaringType)) return;
            bool core = (from?.Core ?? false) || IsWithin(method.DeclaringType, typeof(WebGpuAwaitableBackend));
            var node = new Node(method, core);
            if (visited.ContainsKey(node)) return;
            visited.Add(node, from);
            queue.Enqueue(node);
        }

        foreach (var root in roots) Enqueue(root, null);
        var violations = new List<(Node, string)>();
        var webGpuTypes = Library.GetTypes().Where(t => t.Namespace == typeof(WebGpuBackend).Namespace && !t.IsInterface).ToArray();
        var outsideCore = webGpuTypes.Where(t => !IsWithin(t, typeof(WebGpuBackend))).ToArray();

        while (queue.Count > 0)
        {
            var node = queue.Dequeue();
            var method = node.Method;
            var stateMachine = method.GetCustomAttribute<StateMachineAttribute>()?.StateMachineType;
            if (stateMachine?.GetMethod("MoveNext", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public) is { } moveNext)
                Enqueue(moveNext, node);

            int getResults = 0, awaits = 0;
            var waits = new List<string>();
            foreach (var callee in Callees(method))
            {
                var declaring = callee.DeclaringType;
                string name = declaring is null ? callee.Name : $"{declaring.FullName ?? declaring.Name}.{callee.Name}";
                if (declaring is not null && !assemblies.Contains(callee.Module.Assembly))
                {
                    if (callee.Name == "GetResult" && IsTaskAwaiter(declaring)) getResults++;
                    else if (callee.Name is "AwaitOnCompleted" or "AwaitUnsafeOnCompleted") awaits++;
                    else if (IsBlockingWait(declaring, callee.Name)) waits.Add(name);
                    continue;
                }

                Enqueue(callee, node);
                if (declaring is null || !(callee.IsAbstract || callee.IsVirtual)) continue;
                foreach (var implementation in Implementations(callee, declaring, node.Core ? webGpuTypes : outsideCore))
                    Enqueue(implementation, node);
            }

            if (getResults > awaits) waits.Add($"a task awaiter's GetResult outside an await ({getResults} GetResult, {awaits} awaits)");
            foreach (var wait in waits) violations.Add((node, wait));
        }
        return (visited, violations);
    }

    // CUDA, HIP, OpenCL, Vulkan and Metal load native libraries, which WebAssembly cannot: none of them exists in a browser,
    // and both places that create one for an engine refuse there first (checked below).
    private static readonly string[] NativeBackendNamespaces =
        new[] { "CUDA", "HIP", "OpenCL", "Vulkan", "Metal" }.Select(n => "AiDotNet.Tensors.Engines.DirectGpu." + n).ToArray();

    private static bool IsNativeBackend(Type? type)
        => type?.Namespace is { } ns && NativeBackendNamespaces.Any(n => ns == n || ns.StartsWith(n + ".", StringComparison.Ordinal));

    [Fact]
    public void Engine_backend_creation_refuses_in_a_browser_before_any_native_backend()
    {
        var isBrowser = typeof(OperatingSystem).GetMethod(nameof(OperatingSystem.IsBrowser))!;
        var factory = typeof(DirectGpuBackendFactory).GetMethod("CreateInternal", BindingFlags.NonPublic | BindingFlags.Static)!;
        var engine = typeof(DirectGpuEngine).GetMethod("TryCreateBackend", BindingFlags.NonPublic | BindingFlags.Static)!;
        foreach (var method in new MethodBase[] { factory, engine })
            Assert.Contains(Callees(method), c => c.MetadataToken == isBrowser.MetadataToken && c.Module == isBrowser.Module);
    }

    private static bool IsWithin(Type? type, Type outer)
    {
        for (; type is not null; type = type.DeclaringType)
            if (type == outer) return true;
        return false;
    }

    private static bool IsTaskAwaiter(Type type)
    {
        var name = (type.IsGenericType ? type.GetGenericTypeDefinition() : type).FullName ?? string.Empty;
        return name.StartsWith("System.Runtime.CompilerServices.TaskAwaiter", StringComparison.Ordinal)
               || name.StartsWith("System.Runtime.CompilerServices.ValueTaskAwaiter", StringComparison.Ordinal)
               || name.StartsWith("System.Runtime.CompilerServices.ConfiguredTaskAwaitable", StringComparison.Ordinal)
               || name.StartsWith("System.Runtime.CompilerServices.ConfiguredValueTaskAwaitable", StringComparison.Ordinal);
    }

    private static bool IsBlockingWait(Type type, string member)
    {
        var definition = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
        if (definition == typeof(System.Threading.Tasks.Task))
            return member is "Wait" or "WaitAll" or "WaitAny" or "RunSynchronously";
        if (definition == typeof(System.Threading.Tasks.Task<>) || definition == typeof(System.Threading.Tasks.ValueTask<>))
            return member == "get_Result";
        return false;
    }

    private static IEnumerable<MethodBase> Implementations(MethodBase callee, Type declaring, Type[] candidates)
    {
        if (callee is not MethodInfo method) yield break;
        foreach (var type in candidates)
        {
            if (declaring.IsInterface)
            {
                if (declaring.IsGenericTypeDefinition) continue;
                if (!declaring.IsAssignableFrom(type)) continue;
                var map = type.GetInterfaceMap(declaring);
                for (int i = 0; i < map.InterfaceMethods.Length; i++)
                    if (map.InterfaceMethods[i].MetadataToken == method.MetadataToken && map.InterfaceMethods[i].Module == method.Module)
                        yield return map.TargetMethods[i];
            }
            else if (!declaring.IsGenericTypeDefinition && declaring.IsAssignableFrom(type))
            {
                foreach (var candidate in type.GetMethods(Declared))
                    if (candidate.GetBaseDefinition() is { } baseDefinition && Definition(baseDefinition) == Definition(method.GetBaseDefinition()))
                        yield return candidate;
            }
        }
    }

    private static MethodBase Definition(MethodBase method)
    {
        try
        {
            return method.Module.ResolveMethod(method.MetadataToken) ?? method;
        }
        catch (ArgumentException)
        {
            return method;
        }
    }

    private static IEnumerable<MethodBase> Callees(MethodBase method)
    {
        byte[]? il;
        try
        {
            il = method.GetMethodBody()?.GetILAsByteArray();
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or BadImageFormatException)
        {
            il = null;
        }
        if (il is null) yield break;
        var typeArguments = method.DeclaringType is { IsGenericType: true } t ? t.GetGenericArguments() : null;
        var methodArguments = method.IsGenericMethod ? method.GetGenericArguments() : null;
        int i = 0;
        while (i < il.Length)
        {
            short value = il[i++];
            if (value == 0xFE) value = unchecked((short)(0xFE00 | il[i++]));
            if (!OpCodesByValue.TryGetValue(value, out var op))
                throw new InvalidOperationException($"Unknown opcode 0x{value:X} in {Describe(method)}.");
            int operand = op.OperandType switch
            {
                OperandType.InlineNone => 0,
                OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                OperandType.InlineVar => 2,
                OperandType.InlineI8 or OperandType.InlineR => 8,
                OperandType.InlineSwitch => 4 + 4 * BitConverter.ToInt32(il, i),
                _ => 4,
            };
            if (op.OperandType == OperandType.InlineMethod)
            {
                MethodBase? callee = null;
                try
                {
                    callee = method.Module.ResolveMethod(BitConverter.ToInt32(il, i), typeArguments, methodArguments);
                }
                catch (Exception ex) when (ex is ArgumentException or MissingMethodException or TypeLoadException or BadImageFormatException)
                {
                }
                if (callee is not null) yield return callee;
            }
            i += operand;
        }
    }

    private static IEnumerable<MethodBase> Chain(Node node, Dictionary<Node, Node?> visited)
    {
        for (Node? current = node; current is { } c; current = visited.TryGetValue(c, out var parent) ? parent : null)
            yield return c.Method;
    }

    private static string Describe(MethodBase method)
        => $"{method.DeclaringType?.FullName ?? method.DeclaringType?.Name}.{method.Name}";
}
#endif
