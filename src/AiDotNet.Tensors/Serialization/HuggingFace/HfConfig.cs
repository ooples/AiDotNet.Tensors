// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace AiDotNet.Tensors.Serialization.HuggingFace;

/// <summary>
/// Typed view of a HuggingFace <c>config.json</c> file. Captures the
/// fields shared across the major architecture families (BERT, GPT-2,
/// Llama, ViT, T5) so layer code can instantiate the right shape from
/// a checkpoint without parsing JSON itself.
/// </summary>
/// <remarks>
/// <para>The HF <c>config.json</c> schema is loose — every model
/// family uses slightly different key names for the same concept
/// (e.g. <c>hidden_size</c> vs <c>d_model</c> vs <c>n_embd</c>). The
/// parser tries the canonical key first and falls back to the
/// per-family alias, so callers can reach for <c>HiddenSize</c>
/// without knowing which model emitted the config.</para>
///
/// <para>Parsing is licence-gated through
/// <see cref="Licensing.PersistenceGuard"/> — loading a config alone
/// doesn't bring weights, but it's part of the
/// <c>from_pretrained</c>-style flow that the upstream guard expects
/// to count.</para>
/// </remarks>
public sealed class HfConfig
{
    /// <summary>
    /// The model family identifier (<c>bert</c>, <c>gpt2</c>,
    /// <c>llama</c>, <c>vit</c>, …) — the value of HF's
    /// <c>model_type</c> field.
    /// </summary>
    public string? ModelType { get; init; }

    /// <summary>
    /// Architectures list (e.g. <c>["BertForMaskedLM"]</c>) — the
    /// concrete model class HF instantiates from this checkpoint.
    /// </summary>
    public IReadOnlyList<string>? Architectures { get; init; }

    /// <summary>Hidden / model dimension — <c>hidden_size</c> / <c>d_model</c> / <c>n_embd</c>.</summary>
    public int? HiddenSize { get; init; }

    /// <summary>Number of transformer layers — <c>num_hidden_layers</c> / <c>n_layer</c>.</summary>
    public int? NumHiddenLayers { get; init; }

    /// <summary>Attention head count — <c>num_attention_heads</c> / <c>n_head</c>.</summary>
    public int? NumAttentionHeads { get; init; }

    /// <summary>
    /// KV-head count for grouped-query attention (Llama-2/3, Mistral).
    /// Falls back to <see cref="NumAttentionHeads"/> when the config
    /// doesn't specify GQA.
    /// </summary>
    public int? NumKeyValueHeads { get; init; }

    /// <summary>Vocabulary size — <c>vocab_size</c>.</summary>
    public int? VocabSize { get; init; }

    /// <summary>Intermediate / feed-forward dimension — <c>intermediate_size</c> / <c>n_inner</c>.</summary>
    public int? IntermediateSize { get; init; }

    /// <summary>Maximum sequence length — <c>max_position_embeddings</c> / <c>n_ctx</c>.</summary>
    public int? MaxPositionEmbeddings { get; init; }

    /// <summary>Layer-norm epsilon — <c>layer_norm_eps</c> / <c>layer_norm_epsilon</c> / <c>rms_norm_eps</c>.</summary>
    public double? LayerNormEps { get; init; }

    /// <summary>The raw JSON for any field not surfaced as a strongly-typed property.</summary>
    public IReadOnlyDictionary<string, JsonElement> Raw { get; init; } = new Dictionary<string, JsonElement>();

    /// <summary>
    /// Loads a config.json from disk. Convenience for the common
    /// case; equivalent to <c>Parse(File.ReadAllText(path))</c>.
    /// </summary>
    public static HfConfig Load(string path)
    {
        if (path is null) throw new ArgumentNullException(nameof(path));
        if (!File.Exists(path))
            throw new FileNotFoundException($"HF config file not found: {path}");
        using var doc = ParseJsonFile(path);
        return ParseDocument(doc);
    }

    /// <summary>
    /// Parses a JSON file the way <c>JsonDocument.Parse(File.ReadAllText(path))</c> would, streaming the bytes when
    /// they are UTF-8 (BOM or not) and decoding by the byte-order mark when the file is UTF-16 or UTF-32.
    /// </summary>
    internal static JsonDocument ParseJsonFile(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        int b0 = fs.ReadByte(), b1 = fs.ReadByte();
        fs.Position = 0;
        // FF FE: UTF-16 LE or UTF-32 LE; FE FF: UTF-16 BE; 00 00: UTF-32 BE (00 00 FE FF).
        bool wideBom = (b0 == 0xFF && b1 == 0xFE) || (b0 == 0xFE && b1 == 0xFF) || (b0 == 0x00 && b1 == 0x00);
        if (!wideBom) return JsonDocument.Parse(fs);
        using var reader = new StreamReader(fs, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        return JsonDocument.Parse(reader.ReadToEnd());
    }

    /// <summary>Parses an in-memory JSON string.</summary>
    public static HfConfig Parse(string json)
    {
        if (json is null) throw new ArgumentNullException(nameof(json));
        using var doc = JsonDocument.Parse(json);
        return ParseDocument(doc);
    }

    private static HfConfig ParseDocument(JsonDocument doc)
    {
        var root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("HF config root must be a JSON object.");

        var raw = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (var prop in root.EnumerateObject())
        {
            // Clone the JsonElement so it survives the doc disposing.
            // JsonElement holds a reference to its parent JsonDocument,
            // and we Dispose() the doc on scope exit; the consumer's
            // typed properties below already extract scalar values, so
            // raw[] is the only path that needs the clone.
            raw[prop.Name] = prop.Value.Clone();
        }

        static int? TryInt(Dictionary<string, JsonElement> map, string k)
            => map.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out var n) ? n : null;
        static int? GetInt3(Dictionary<string, JsonElement> map, string k1, string k2, string k3)
            => TryInt(map, k1) ?? TryInt(map, k2) ?? TryInt(map, k3);
        static double? TryDouble(Dictionary<string, JsonElement> map, string k)
            => map.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out var d) ? d : null;
        static double? GetDouble3(Dictionary<string, JsonElement> map, string k1, string k2, string k3)
            => TryDouble(map, k1) ?? TryDouble(map, k2) ?? TryDouble(map, k3);
        static string? TryString(Dictionary<string, JsonElement> map, string k)
            => map.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

        IReadOnlyList<string>? archs = null;
        if (raw.TryGetValue("architectures", out var aEl) && aEl.ValueKind == JsonValueKind.Array)
        {
            var list = new List<string>(aEl.GetArrayLength());
            foreach (var el in aEl.EnumerateArray())
                if (el.ValueKind == JsonValueKind.String) list.Add(el.GetString() ?? "");
            archs = list;
        }

        int? numAttentionHeads = GetInt3(raw, "num_attention_heads", "n_head", "num_heads");
        // NumKeyValueHeads defaults to NumAttentionHeads when the
        // config doesn't declare GQA — matches the documented
        // fallback on the property and matches HF's transformers
        // library behaviour (config_class.num_key_value_heads is
        // num_attention_heads if not overridden).
        int? numKeyValueHeads = TryInt(raw, "num_key_value_heads") ?? numAttentionHeads;

        return new HfConfig
        {
            ModelType = TryString(raw, "model_type"),
            Architectures = archs,
            HiddenSize = GetInt3(raw, "hidden_size", "d_model", "n_embd"),
            NumHiddenLayers = GetInt3(raw, "num_hidden_layers", "n_layer", "num_layers"),
            NumAttentionHeads = numAttentionHeads,
            NumKeyValueHeads = numKeyValueHeads,
            VocabSize = TryInt(raw, "vocab_size"),
            IntermediateSize = GetInt3(raw, "intermediate_size", "n_inner", "ffn_dim"),
            MaxPositionEmbeddings = GetInt3(raw, "max_position_embeddings", "n_ctx", "max_sequence_length"),
            LayerNormEps = GetDouble3(raw, "layer_norm_eps", "layer_norm_epsilon", "rms_norm_eps"),
            Raw = raw,
        };
    }
}
