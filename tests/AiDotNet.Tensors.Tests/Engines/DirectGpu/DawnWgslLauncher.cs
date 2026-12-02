#if NET7_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.RegularExpressions;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Runs the WebGPU backend's shared-kernel WGSL ports (<see cref="WebGpuBatchExecutionKernels.ByKernelName"/>) on
/// Dawn (dawn.node), so their numerics are checked on a real WebGPU implementation: each launch downloads its
/// argument buffers from a host backend, binds them exactly as WebGpuBackend.DispatchBatchAsync does (buffers in
/// argument order, every scalar one 4-byte uniform field, ceil(threads / 256) workgroups), and writes the read_write
/// bindings back in place. Needs AIDOTNET_WEBGPU_NODE_DIR (a directory whose node_modules holds "webgpu").
/// </summary>
internal sealed class DawnWgslLauncher : IDisposable
{
    private static readonly Regex Binding = new(@"@binding\((\d+)\) var<storage, (read|read_write)>", RegexOptions.None, TimeSpan.FromSeconds(1));

    private const string Server = @"
import { create, globals } from 'webgpu';
import readline from 'readline';
Object.assign(globalThis, globals);
const gpu = create((process.env.AIDOTNET_WEBGPU_DAWN_FLAGS || '').split(';').filter(f => f.length > 0));
const adapter = await gpu.requestAdapter();
if (!adapter) { console.log(JSON.stringify({ ready: false, reason: 'no-adapter' })); process.exit(0); }
const device = await adapter.requestDevice();
console.log(JSON.stringify({ ready: true }));
const pipelines = new Map();
const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  const job = JSON.parse(line);
  try {
    const entryPoint = job.entry || 'main';
    const pipeKey = entryPoint + ':' + job.code;
    let pipe = pipelines.get(pipeKey);
    if (!pipe) {
      device.pushErrorScope('validation');
      const module = device.createShaderModule({ code: job.code });
      pipe = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } });
      const err = await device.popErrorScope();
      if (err) throw new Error(err.message);
      pipelines.set(pipeKey, pipe);
    }
    if (job.compileOnly) { console.log(JSON.stringify({ ok: true, out: [] })); continue; }
    const bufs = job.buffers.map(b => {
      const bytes = Buffer.from(b, 'base64');
      const buf = device.createBuffer({ size: Math.max(16, bytes.length), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buf, 0, bytes);
      return { buf, size: bytes.length };
    });
    const ubytes = Buffer.from(job.uniform, 'base64');
    const ubuf = device.createBuffer({ size: Math.max(16, ubytes.length), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubuf, 0, ubytes);
    const entries = bufs.map((b, i) => ({ binding: i, resource: { buffer: b.buf } }));
    entries.push({ binding: bufs.length, resource: { buffer: ubuf } });
    const bind = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(job.workgroups, job.workgroupsY || 1); pass.end();
    const reads = bufs.map(b => {
      const r = device.createBuffer({ size: Math.max(16, b.size), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(b.buf, 0, r, 0, Math.max(16, b.size));
      return r;
    });
    device.queue.submit([enc.finish()]);
    const out = [];
    for (let i = 0; i < reads.length; i++) {
      await reads[i].mapAsync(GPUMapMode.READ);
      out.push(Buffer.from(reads[i].getMappedRange(0, Math.max(16, bufs[i].size)).slice(0, bufs[i].size)).toString('base64'));
      reads[i].unmap(); reads[i].destroy(); bufs[i].buf.destroy();
    }
    ubuf.destroy();
    console.log(JSON.stringify({ ok: true, out }));
  } catch (e) {
    console.log(JSON.stringify({ ok: false, error: String(e && e.message || e) }));
  }
}
";

    // A launch longer than this is a hung shader or a stuck mapAsync, not a slow one.
    private static readonly TimeSpan ReplyTimeout = TimeSpan.FromMinutes(5);

    // The one line the server prints once its GPU device exists, and how long to wait for it. Adapter and device
    // creation is the slow part of a start; a minute without it means the server is not coming up.
    private const string ReadyLine = @"{""ready"":true}";
    // What the server prints instead when Dawn has no adapter: the one start failure that means "no WebGPU here".
    private const string NoAdapterLine = @"{""ready"":false,""reason"":""no-adapter""}";
    private static readonly TimeSpan ReadyTimeout = TimeSpan.FromMinutes(1);

    // dawn.node (webgpu 0.6.x on Windows) dies with an access violation (0xC0000005) a few hundred launches into one
    // server, whatever the server does with its buffers or the collector, so the launcher starts a fresh server every
    // this many launches. Each launch is self-contained (its buffers go in and come back with it), so nothing is lost but
    // the compiled-pipeline cache.
    private const int LaunchesPerServer = 200;

    /// <summary>Every module this launcher has dispatched on Dawn, with its dispatch count.</summary>
    public System.Collections.Concurrent.ConcurrentDictionary<string, int> Dispatched { get; } = new();

    private readonly string _script;
    private readonly IReadOnlyDictionary<string, string>? _modules;
    private Process _node;
    private System.Text.StringBuilder _stderr;
    private int _launches;

    private DawnWgslLauncher(string script, Process node, System.Text.StringBuilder stderr,
        IReadOnlyDictionary<string, string>? modules)
    {
        _script = script;
        _node = node;
        _stderr = stderr;
        _modules = modules;
    }

    /// <summary>
    /// A launcher, or null when AIDOTNET_WEBGPU_NODE_DIR is not set up or Dawn finds no adapter. Any other start
    /// failure of a configured server throws, so a broken Dawn setup fails its tests instead of skipping them.
    /// </summary>
    /// <param name="modules">Kernel name to WGSL module; null runs the batch-execution ports.</param>
    /// <summary>True when AIDOTNET_WEBGPU_NODE_DIR names a node install with the webgpu package; else
    /// <see cref="TryCreate"/> returns null without starting anything.</summary>
    public static bool IsConfigured => NodeDirectory() is not null;

    private static string? NodeDirectory()
    {
        string? dir = Environment.GetEnvironmentVariable("AIDOTNET_WEBGPU_NODE_DIR");
        return string.IsNullOrEmpty(dir) || !Directory.Exists(Path.Combine(dir, "node_modules", "webgpu")) ? null : dir;
    }

    public static DawnWgslLauncher? TryCreate(IReadOnlyDictionary<string, string>? modules = null)
    {
        string? dir = NodeDirectory();
        if (dir is null) return null;
        string script = Path.Combine(dir, "aidotnet-wgsl-server.mjs");
        File.WriteAllText(script, Server);
        var started = StartServer(script);
        return started is null ? null : new DawnWgslLauncher(script, started.Value.Node, started.Value.Stderr, modules);
    }

    private static (Process Node, System.Text.StringBuilder Stderr)? StartServer(string script)
    {
        var start = new ProcessStartInfo("node", $"\"{script}\"")
        {
            WorkingDirectory = Path.GetDirectoryName(script),
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        var node = Process.Start(start)
            ?? throw new InvalidOperationException("node did not start for the Dawn server.");
        // Drain stderr as it arrives: a full stderr pipe would block node, and then the reply read below.
        var stderr = new System.Text.StringBuilder();
        node.ErrorDataReceived += (_, e) => { if (e.Data is not null) lock (stderr) stderr.AppendLine(e.Data); };
        node.BeginErrorReadLine();
        // Process.Start returning says nothing about the GPU: requestAdapter and requestDevice run after it, and a
        // server that dies in there would otherwise be handed back as a working one - which on a recycle would see
        // the healthy server stopped in favour of a dead replacement. The server prints one readiness line once the
        // device exists, consumed here, so what this returns has a live device behind it.
        var ready = node.StandardOutput.ReadLineAsync();
        bool answered = ready.Wait(ReadyTimeout);
        if (answered && ready.Result == ReadyLine) return (node, stderr);
        try { if (!node.HasExited) node.Kill(entireProcessTree: true); }
        catch (InvalidOperationException) { }
        node.Dispose();
        if (answered && ready.Result == NoAdapterLine) return null;
        string why = answered ? (ready.Result is null ? "exited" : "printed " + ready.Result) : $"was not ready within {ReadyTimeout.TotalSeconds} s";
        string err;
        lock (stderr) err = stderr.ToString().Trim();
        throw new InvalidOperationException($"The Dawn server {why} before its device was ready: {err}");
    }

    // Replaces the server once it has served LaunchesPerServer launches (see there).
    private void RecycleServerIfDue()
    {
        if (++_launches <= LaunchesPerServer) return;
        // The replacement starts before the old server is disposed. Stopping first and then failing to start
        // would leave _node pointing at a disposed process, which Dispose would go on to use. The old server is
        // healthy here - it has only reached its launch budget - so the two overlap for one Process.Start.
        var started = StartServer(_script)
            ?? throw new InvalidOperationException("The Dawn server found no adapter on restart.");
        StopServer();
        _node = started.Node;
        _stderr = started.Stderr;
        _launches = 1;
    }

    private void StopServer()
    {
        try
        {
            _node.StandardInput.Close();
            // Dispose does not kill the process, so a server that ignores the closed stdin would survive as an
            // orphan holding its GPU device open.
            if (!_node.WaitForExit(10_000)) _node.Kill(entireProcessTree: true);
        }
        catch (InvalidOperationException) { }
        _node.Dispose();
    }

    /// <summary>A <see cref="PortableGenericFft.Launcher"/> that runs each launch's WGSL port on Dawn.</summary>
    public PortableGenericFft.Launcher For(IDirectGpuBackend host) => (name, threads, args) => Launch(host, name, threads, args);

    /// <summary>
    /// Builds <paramref name="name"/>'s compute pipeline on Dawn without dispatching it: null when it compiles, else
    /// Dawn's error (the way a backend's readiness check asks its device compiler). A hung server is killed and the
    /// call throws <see cref="TimeoutException"/>, since its stream can no longer be trusted.
    /// </summary>
    public string? Compile(string name)
    {
        string? source = null;
        if (!(_modules?.TryGetValue(name, out source) ?? false) && !WebGpuBatchExecutionKernels.ByKernelName.TryGetValue(name, out source))
            return $"No WGSL port for {name}.";
        var job = new { code = WebGpuShaderPrelude.Prepare(source ?? ""), compileOnly = true };
        RecycleServerIfDue();
        _node.StandardInput.WriteLine(JsonSerializer.Serialize(job));
        _node.StandardInput.Flush();
        var read = _node.StandardOutput.ReadLineAsync();
        if (!read.Wait(ReplyTimeout))
        {
            // Replies are untagged and sequential: a late one would answer the next request. Stop the server, as Launch
            // does, so nothing reads this launcher's stream again.
            try { _node.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            throw new TimeoutException($"{name} on Dawn did not compile within {ReplyTimeout.TotalMinutes} minutes: {StderrText()}");
        }
        string? reply = read.Result;
        if (reply is null) return "Dawn server exited: " + StderrText();
        using var doc = JsonDocument.Parse(reply);
        return doc.RootElement.GetProperty("ok").GetBoolean() ? null : doc.RootElement.GetProperty("error").GetString() ?? "compile failed";
    }

    private void Launch(IDirectGpuBackend host, string name, int threads, object[] args)
    {
        if (threads <= 0) return;
        string? source = null;
        if (!(_modules?.TryGetValue(name, out source) ?? false) && !WebGpuBatchExecutionKernels.ByKernelName.TryGetValue(name, out source))
            throw new InvalidOperationException($"No WGSL port for {name}.");
        string code = WebGpuShaderPrelude.Prepare(source ?? "");
        var fields = new List<byte>();
        var bufferArgs = new List<IGpuBuffer>();
        foreach (var arg in args)
        {
            switch (arg)
            {
                case IGpuBuffer buffer: bufferArgs.Add(buffer); break;
                case int value: fields.AddRange(BitConverter.GetBytes(value)); break;
                case float value: fields.AddRange(BitConverter.GetBytes(value)); break;
                case ulong value: fields.AddRange(BitConverter.GetBytes(value)); break;
                default: throw new ArgumentException($"Unsupported argument {arg?.GetType().Name ?? "null"} for {name}.");
            }
        }
        // The zero word a translated module reads after its own scalars (CudaDialectToWgsl.ZeroField), as
        // WebGpuBackend.DispatchBatchAsync appends it.
        fields.AddRange(BitConverter.GetBytes(0u));
        Run(host, name, code, "main", bufferArgs, fields, (threads + 255) / 256, 1);
    }

    /// <summary>
    /// Runs one compute pass of <paramref name="source"/>'s <paramref name="entryPoint"/> the way WebGpuBackend dispatches
    /// a WGSL module with a uniform block: the buffers bound in order, then <paramref name="uniforms"/> (each a 4-byte
    /// field, integers as their bit patterns) at the next binding, over the given workgroup grid.
    /// </summary>
    public void Dispatch(IDirectGpuBackend host, string name, string source, string entryPoint, IGpuBuffer[] buffers,
        float[] uniforms, int workgroupsX, int workgroupsY = 1)
    {
        if (workgroupsX <= 0 || workgroupsY <= 0) return;
        var fields = new List<byte>(uniforms.Length * 4);
        foreach (float u in uniforms) fields.AddRange(BitConverter.GetBytes(u));
        Run(host, name, WebGpuShaderPrelude.Prepare(source), entryPoint, new List<IGpuBuffer>(buffers), fields, workgroupsX, workgroupsY);
    }

    private void Run(IDirectGpuBackend host, string name, string code, string entryPoint, List<IGpuBuffer> bufferArgs,
        List<byte> fields, int workgroupsX, int workgroupsY)
    {
        AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnLaunch();   // device work, as a backend's own launch counts it
        Dispatched.AddOrUpdate(name, 1, (_, count) => count + 1);
        // Moving the operands from the host backend to Dawn and the results back is this harness's, not the op's: a
        // WebGPU backend's buffers already live on its device, so residency checks must not see these transfers.
        using var harness = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.HarnessScope();
        var writable = new HashSet<int>();
        foreach (Match m in Binding.Matches(code))
            if (m.Groups[2].Value == "read_write") writable.Add(int.Parse(m.Groups[1].Value));

        var buffers = new List<IGpuBuffer>();
        var encoded = new List<string>();
        foreach (var buffer in bufferArgs)
        {
            byte[] bytes;
            if (IsByteBuffer(buffer))
            {
                // A byte buffer (FP16 or int8 operands): its Size is a byte count, and the host reads it
                // through its own call. The shader binds it as 32-bit words, so the copy is padded to a
                // whole word; the kernels mask every element out of its word and never use the padding.
                byte[] raw = host.DownloadByteBuffer(buffer, checked((int)buffer.SizeInBytes));
                bytes = new byte[(raw.Length + 3) / 4 * 4];
                Buffer.BlockCopy(raw, 0, bytes, 0, raw.Length);
            }
            else
            {
                float[] data = host.DownloadBuffer(buffer);
                bytes = new byte[data.Length * 4];
                Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            }
            buffers.Add(buffer);
            encoded.Add(Convert.ToBase64String(bytes));
        }
        while (fields.Count % 16 != 0) fields.Add(0);
        var job = new
        {
            code, entry = entryPoint, buffers = encoded, uniform = Convert.ToBase64String(fields.ToArray()),
            workgroups = workgroupsX, workgroupsY,
        };
        RecycleServerIfDue();
        _node.StandardInput.WriteLine(JsonSerializer.Serialize(job));
        _node.StandardInput.Flush();
        var read = _node.StandardOutput.ReadLineAsync();
        if (!read.Wait(ReplyTimeout))
        {
            try { _node.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            throw new TimeoutException($"{name} on Dawn did not reply within {ReplyTimeout.TotalMinutes} minutes: {StderrText()}");
        }
        string? reply = read.Result;
        if (reply is null) throw new InvalidOperationException("Dawn server exited: " + StderrText());
        using var doc = JsonDocument.Parse(reply);
        if (!doc.RootElement.GetProperty("ok").GetBoolean())
            throw new InvalidOperationException($"{name} on Dawn: {doc.RootElement.GetProperty("error").GetString()}");
        var outputs = doc.RootElement.GetProperty("out");
        for (int b = 0; b < buffers.Count; b++)
        {
            if (!writable.Contains(b)) continue;
            byte[] bytes = Convert.FromBase64String(outputs[b].GetString() ?? "");
            if (IsByteBuffer(buffers[b]))
            {
                // The shader wrote whole 32-bit words; the buffer holds only SizeInBytes of them.
                var exact = new byte[checked((int)buffers[b].SizeInBytes)];
                Buffer.BlockCopy(bytes, 0, exact, 0, Math.Min(exact.Length, bytes.Length));
                host.UploadByteBuffer(buffers[b], exact);
                continue;
            }
            var data = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
            host.UploadBufferInPlace(data, buffers[b]);
        }
    }

    // The server's stderr, and its exit code once it has exited: a native crash in dawn.node writes nothing to stderr,
    // and the code (an NTSTATUS on Windows) is then all there is to go on.
    private string StderrText()
    {
        string code = _node.WaitForExit(2_000) ? $"(exit code 0x{_node.ExitCode:X8}) " : "";
        lock (_stderr) return code + _stderr.ToString();
    }

    // A byte buffer (AllocateByteBuffer) counts its Size in bytes; a float buffer's SizeInBytes is four times its Size.
    private static bool IsByteBuffer(IGpuBuffer buffer) => buffer.SizeInBytes != (long)buffer.Size * sizeof(float);

    public void Dispose() => StopServer();
}
#endif
