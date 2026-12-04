using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;

namespace AiDotNet.Tensors.Analyzers;

/// <summary>
/// Enforces the read side of the copy-on-write storage split: a read-only operand (TENS0050), a writable accessor used
/// only to read (TENS0051), and a suppression of either (TENS0052).
/// </summary>
/// <remarks>
/// <para>
/// A copy-on-write clone shares its storage with the model it was cloned from until one of them writes. Engine ops read
/// operands through read-only accessors so a read neither detaches the clone nor trips the shared-storage guard. The
/// SIMD leaf kernels keep array and pointer operands for speed, so the type system stops at the one hand-off
/// (<c>ReadOnlyKernelArray.Of</c>). This analyzer carries the guarantee the rest of the way.
/// </para>
/// <para>
/// Every value derived from a read-only source is tracked: a <c>[ReadOnlyOperand]</c> parameter, a <c>ReadOnlyKernelArray.Of</c>
/// result, and anything reached from them by a local, a cast, pointer arithmetic, a <c>fixed</c> pin, a <c>ref</c> to an
/// element or <c>Unsafe.As/Add</c>. A tracked value may only be read: element reads, <c>Length</c>, comparisons, a read-only
/// span, a <c>[ReadOnlyOperand]</c> parameter, or an allowlisted load (Vector constructors and loads, intrinsic Load/Gather,
/// copy sources). Everything else is an error, so a new write path fails the build rather than slipping past a list of
/// known write forms (default deny).
/// </para>
/// <para>
/// The rules are not configurable: they cannot be lowered or silenced by #pragma, [SuppressMessage], .editorconfig or
/// NoWarn, and any attempt is itself reported (TENS0052). The only exception path is a reviewed change to this file.
/// </para>
/// </remarks>
[DiagnosticAnalyzer(LanguageNames.CSharp)]
public sealed class ReadOnlyOperandAnalyzer : DiagnosticAnalyzer
{
    private static readonly string[] Locked = { WellKnownDiagnosticTags.NotConfigurable };

    internal static readonly DiagnosticDescriptor ReadOnlyWritten = new(
        "TENS0050", "Read-only operand written or leaked",
        "'{0}' is read-only (it comes from {1}) but here it is {2}. Read it, or take the writable accessor if this op owns "
        + "the tensor it writes.",
        "ReadOnlyOperand", DiagnosticSeverity.Error, isEnabledByDefault: true,
        description: "A [ReadOnlyOperand] parameter or a ReadOnlyKernelArray.Of result may be a copy-on-write peer's live "
                     + "storage. Only reads and allowlisted loads are permitted.",
        customTags: Locked);

    internal static readonly DiagnosticDescriptor WritableAccessorOnlyRead = new(
        "TENS0051", "Writable accessor used only to read",
        "'{0}' takes writable storage but the result is only read. Use ReadFlattened()/ReadMemory() with "
        + "ReadOnlyKernelArray.Of (or a read-only span): the writable accessor detaches or rejects a copy-on-write clone.",
        "ReadOnlyOperand", DiagnosticSeverity.Error, isEnabledByDefault: true,
        description: "Reading through a writable accessor makes every read of a cloned model detach (copy) or throw.",
        customTags: Locked);

    internal static readonly DiagnosticDescriptor RuleSuppressed = new(
        "TENS0052", "Read-only rules cannot be suppressed",
        "{0} suppresses {1}. The read-only rules have no exceptions; change the code, or change ReadOnlyOperandAnalyzer "
        + "in a reviewed commit.",
        "ReadOnlyOperand", DiagnosticSeverity.Error, isEnabledByDefault: true,
        customTags: Locked);

    internal static readonly DiagnosticDescriptor AnnotationNotRepeated = new(
        "TENS0053", "Implementation drops [ReadOnlyOperand]",
        "Parameter '{0}' of '{1}' must repeat [ReadOnlyOperand] from '{2}': a caller through the base passes read-only "
        + "storage here, and only an annotated parameter has its body checked.",
        "ReadOnlyOperand", DiagnosticSeverity.Error, isEnabledByDefault: true,
        description: "An override or interface implementation receives what callers of the base member pass, so it must "
                     + "carry the same read-only contract.",
        customTags: Locked);

    private static readonly string[] RuleIds = { "TENS0050", "TENS0051", "TENS0052", "TENS0053" };

    private static readonly ImmutableHashSet<string> WritableArrayAccessors = ImmutableHashSet.Create(StringComparer.Ordinal,
        "GetDataArray", "GetDataArrayUnmarked", "LeaseArray");

    /// <inheritdoc/>
    public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics =>
        ImmutableArray.Create(ReadOnlyWritten, WritableAccessorOnlyRead, RuleSuppressed, AnnotationNotRepeated);

    /// <inheritdoc/>
    public override void Initialize(AnalysisContext context)
    {
        context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.Analyze | GeneratedCodeAnalysisFlags.ReportDiagnostics);
        context.EnableConcurrentExecution();
        context.RegisterCompilationStartAction(start =>
        {
            var attribute = start.Compilation.GetTypeByMetadataName("AiDotNet.Tensors.Helpers.ReadOnlyOperandAttribute");
            var kernelArray = start.Compilation.GetTypeByMetadataName("AiDotNet.Tensors.Helpers.ReadOnlyKernelArray");
            if (attribute is null || kernelArray is null) return;   // not a compilation that carries the split

            start.RegisterSyntaxTreeAction(tree => ReportSuppressions(tree));
            start.RegisterSyntaxNodeAction(node => ReportSuppressionAttribute(node), SyntaxKind.Attribute);
            start.RegisterSymbolAction(symbol => ReportDroppedAnnotation(symbol, attribute), SymbolKind.Method);
            start.RegisterCodeBlockAction(block =>
                new BodyAnalysis(block.SemanticModel, attribute, kernelArray, block.CodeBlock, block.ReportDiagnostic,
                    block.CancellationToken).Run());
        });
    }

    // ---- TENS0053 --------------------------------------------------------------------------------------------------

    private static void ReportDroppedAnnotation(SymbolAnalysisContext context, INamedTypeSymbol attribute)
    {
        var method = (IMethodSymbol)context.Symbol;
        if (method.Parameters.Length == 0 || method.Locations.All(l => !l.IsInSource)) return;
        bool Annotated(IParameterSymbol p) =>
            p.GetAttributes().Any(a => SymbolEqualityComparer.Default.Equals(a.AttributeClass, attribute));
        foreach (var baseMethod in BaseDeclarations(method))
        {
            if (baseMethod.Parameters.Length != method.Parameters.Length) continue;
            for (int i = 0; i < method.Parameters.Length; i++)
            {
                var own = method.Parameters[i];
                if (Annotated(own) || !Annotated(baseMethod.Parameters[i])) continue;
                var at = own.Locations.FirstOrDefault(l => l.IsInSource) ?? method.Locations[0];
                context.ReportDiagnostic(Diagnostic.Create(AnnotationNotRepeated, at, own.Name, method.Name,
                    baseMethod.ContainingType.Name + "." + baseMethod.Name));
            }
        }
    }

    // Every member this method overrides or implements, explicitly or implicitly.
    private static IEnumerable<IMethodSymbol> BaseDeclarations(IMethodSymbol method)
    {
        for (var o = method.OverriddenMethod; o is not null; o = o.OverriddenMethod) yield return o;
        foreach (var e in method.ExplicitInterfaceImplementations) yield return e;
        if (method.MethodKind != MethodKind.Ordinary || method.IsStatic) yield break;
        foreach (var iface in method.ContainingType.AllInterfaces)
        {
            foreach (var member in iface.GetMembers(method.Name).OfType<IMethodSymbol>())
            {
                if (SymbolEqualityComparer.Default.Equals(method.ContainingType.FindImplementationForInterfaceMember(member), method))
                    yield return member;
            }
        }
    }

    // ---- TENS0052 --------------------------------------------------------------------------------------------------

    private static void ReportSuppressions(SyntaxTreeAnalysisContext context)
    {
        var root = context.Tree.GetRoot(context.CancellationToken);
        foreach (var trivia in root.DescendantTrivia(descendIntoTrivia: true))
        {
            if (trivia.GetStructure() is PragmaWarningDirectiveTriviaSyntax pragma
                && pragma.DisableOrRestoreKeyword.IsKind(SyntaxKind.DisableKeyword))
            {
                // A bare "#pragma warning disable" silences every warning, these included.
                var ids = pragma.ErrorCodes.Count == 0
                    ? RuleIds
                    : pragma.ErrorCodes.Select(c => c.ToString().Trim()).Where(c => RuleIds.Contains(c)).ToArray();
                if (ids.Length > 0)
                    context.ReportDiagnostic(Diagnostic.Create(RuleSuppressed, pragma.GetLocation(), "#pragma warning disable",
                        string.Join(", ", ids)));
            }
        }

        var options = context.Options.AnalyzerConfigOptionsProvider.GetOptions(context.Tree);
        foreach (var id in RuleIds)
        {
            if (options.TryGetValue("dotnet_diagnostic." + id + ".severity", out var severity)
                && !string.Equals(severity.Trim(), "error", StringComparison.OrdinalIgnoreCase))
                context.ReportDiagnostic(Diagnostic.Create(RuleSuppressed, Location.Create(context.Tree, default),
                    ".editorconfig severity '" + severity.Trim() + "'", id));
        }
    }

    private static void ReportSuppressionAttribute(SyntaxNodeAnalysisContext context)
    {
        var attribute = (AttributeSyntax)context.Node;
        var name = attribute.Name.ToString();
        if (!name.EndsWith("SuppressMessage", StringComparison.Ordinal)
            && !name.EndsWith("SuppressMessageAttribute", StringComparison.Ordinal)) return;
        foreach (var argument in attribute.ArgumentList?.Arguments ?? default)
        {
            var text = argument.Expression.ToString();
            foreach (var id in RuleIds)
            {
                if (text.IndexOf(id, StringComparison.Ordinal) >= 0)
                    context.ReportDiagnostic(Diagnostic.Create(RuleSuppressed, attribute.GetLocation(), "[" + name + "]", id));
            }
        }
    }

    // ---- TENS0050 / TENS0051 ---------------------------------------------------------------------------------------

    private sealed class BodyAnalysis
    {
        private readonly SemanticModel _model;
        private readonly INamedTypeSymbol _attribute;
        private readonly INamedTypeSymbol _kernelArray;
        private readonly SyntaxNode _body;
        private readonly Action<Diagnostic> _report;
        private readonly System.Threading.CancellationToken _cancel;

        public BodyAnalysis(SemanticModel model, INamedTypeSymbol attribute, INamedTypeSymbol kernelArray, SyntaxNode body,
            Action<Diagnostic> report, System.Threading.CancellationToken cancel)
        {
            _model = model; _attribute = attribute; _kernelArray = kernelArray; _body = body; _report = report; _cancel = cancel;
        }

        public void Run()
        {
            // Sources: [ReadOnlyOperand] parameters (of the member and any local function or lambda in it), and every
            // ReadOnlyKernelArray.Of call. Locals they flow into join the tracked set until it stops growing.
            var tracked = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
            var unwraps = new List<InvocationExpressionSyntax>();
            var accessors = new List<InvocationExpressionSyntax>();
            foreach (var node in _body.DescendantNodesAndSelf())
            {
                if (node is ParameterSyntax p && p.AttributeLists.Count > 0
                    && _model.GetDeclaredSymbol(p, _cancel) is IParameterSymbol ps && HasReadOnlyAttribute(ps))
                    tracked[ps] = "a [ReadOnlyOperand] parameter";
                else if (node is InvocationExpressionSyntax inv && TargetName(inv) is { } name)
                {
                    if (name is "Of" or "OfExact" or "Backing" && IsMethodOf(inv, _kernelArray)) unwraps.Add(inv);
                    else if (WritableArrayAccessors.Contains(name)) accessors.Add(inv);
                }
            }
            if (_body is BaseMethodDeclarationSyntax or LocalFunctionStatementSyntax or AccessorDeclarationSyntax
                && _model.GetDeclaredSymbol(_body, _cancel) is IMethodSymbol method)
            {
                foreach (var parameter in method.Parameters)
                    if (HasReadOnlyAttribute(parameter)) tracked[parameter] = "a [ReadOnlyOperand] parameter";
            }

            // A [ReadOnlyOperand] field holds what such a parameter held (a pin, a deferred upload's host data): every read
            // of it is tracked, and storing tracked values into it is allowed (StoreInto).
            foreach (var (_, symbol) in Variables)
                if (symbol is IFieldSymbol field) tracked[field] = "a [ReadOnlyOperand] field";

            if (tracked.Count > 0 || unwraps.Count > 0)
            {
                var flow = new Flow(this, tracked, unwraps.Cast<ExpressionSyntax>().ToList(), "ReadOnlyKernelArray.Of");
                foreach (var (node, symbol, origin, misuse, related) in flow.Denials())
                    _report(Diagnostic.Create(ReadOnlyWritten, node.GetLocation(), related is null ? null : new[] { related },
                        symbol, origin, misuse));
            }

            ReadOnlyViewEscapes();

            foreach (var accessor in accessors)
            {
                if (!IsTensorStorageAccessor(accessor)) continue;
                var seeds = new List<ExpressionSyntax>();
                if (TargetName(accessor) == "LeaseArray")
                {
                    if (!LeaseArraySeeds(accessor, seeds)) continue;
                }
                else seeds.Add(accessor);
                var flow = new Flow(this, new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default), seeds, "writable accessor");
                if (flow.HasUses && !flow.Denials().Any())
                    _report(Diagnostic.Create(WritableAccessorOnlyRead, accessor.GetLocation(), accessor.ToString()));
            }
        }

        // ReadOnlySpan/ReadOnlyMemory are enforced by the compiler except through their escape hatches, each of which hands
        // back writable access to the same memory. Followed like an unwrapped array: a reference from GetReference, a
        // pointer from `fixed` over a read-only span, a pin from ReadOnlyMemory.Pin(); an unwrap to an array
        // (TryGetArray, AsMemory) is refused outright outside ReadOnlyKernelArray, the one sanctioned unwrap.
        internal bool IsInterfaceNoArrayHas(ITypeSymbol type)
        {
            if (type is not INamedTypeSymbol { TypeKind: TypeKind.Interface } face) return false;
            var array = _model.Compilation.CreateArrayTypeSymbol(_model.Compilation.GetSpecialType(SpecialType.System_Object));
            return !array.AllInterfaces.Any(i => SymbolEqualityComparer.Default.Equals(i.OriginalDefinition, face.OriginalDefinition));
        }

        // (ReadOnlyMemory<T>)writable: a cast of a Memory<T>, Span<T> or array, which the code could already write.
        private bool IsWritableViewCast(ExpressionSyntax e)
        {
            while (e is ParenthesizedExpressionSyntax p) e = p.Expression;
            if (e is not CastExpressionSyntax cast) return false;
            var inner = _model.GetTypeInfo(cast.Expression, _cancel).Type;
            return inner is IArrayTypeSymbol
                   || inner is INamedTypeSymbol { IsGenericType: true } g
                      && g.ConstructedFrom.ToDisplayString() is "System.Memory<T>" or "System.Span<T>";
        }

        private void ReadOnlyViewEscapes()
        {
            var references = new List<ExpressionSyntax>();
            var pins = new List<ExpressionSyntax>();
            var pinned = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
            bool sanctioned = false;
            for (var s = _model.GetEnclosingSymbol(_body.SpanStart, _cancel); s is not null && !sanctioned; s = s.ContainingSymbol)
                sanctioned = SymbolEqualityComparer.Default.Equals(s, _kernelArray);
            foreach (var node in _body.DescendantNodesAndSelf())
            {
                if (node is InvocationExpressionSyntax inv && TargetName(inv) is { } name)
                {
                    var target = _model.GetSymbolInfo(inv, _cancel).Symbol as IMethodSymbol;
                    var type = target?.ContainingType?.ToDisplayString();
                    var first = inv.ArgumentList.Arguments.FirstOrDefault()?.Expression;
                    bool readOnlyArgument = first is not null && IsReadOnlyViewType(_model.GetTypeInfo(first, _cancel).Type)
                                            && !IsWritableViewCast(first);
                    if (type == "System.Runtime.InteropServices.MemoryMarshal" && readOnlyArgument)
                    {
                        if (name == "GetReference") references.Add(inv);
                        else if (name is "TryGetArray" or "AsMemory" && !sanctioned && first is not null)
                            _report(Diagnostic.Create(ReadOnlyWritten, inv.GetLocation(), first.ToString(), "a read-only span or memory",
                                "made writable by 'MemoryMarshal." + name + "'; unwrap with ReadOnlyKernelArray.Of"));
                    }
                    else if (name == "Pin" && inv.Expression is MemberAccessExpressionSyntax pinOf
                             && IsReadOnlyViewType(_model.GetTypeInfo(pinOf.Expression, _cancel).Type))
                        pins.Add(inv);
                    else if (name == "GetPinnableReference" && inv.Expression is MemberAccessExpressionSyntax pinnable
                             && IsReadOnlyViewType(_model.GetTypeInfo(pinnable.Expression, _cancel).Type))
                        references.Add(inv);
                }
                else if (node is FixedStatementSyntax fixedStatement)
                {
                    foreach (var declarator in fixedStatement.Declaration.Variables)
                    {
                        if (declarator.Initializer?.Value is { } init && IsReadOnlyViewType(_model.GetTypeInfo(init, _cancel).Type)
                            && _model.GetDeclaredSymbol(declarator, _cancel) is ILocalSymbol pointer)
                            pinned[pointer] = "a pinned read-only span";
                    }
                }
            }
            void Report(Flow flow)
            {
                foreach (var (node, symbol, origin, misuse, related) in flow.Denials())
                    _report(Diagnostic.Create(ReadOnlyWritten, node.GetLocation(), related is null ? null : new[] { related },
                        symbol, origin, misuse));
            }
            if (references.Count > 0)
                Report(new Flow(this, new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default), references,
                    "a read-only span's reference", seedsAreReferences: true));
            if (pins.Count > 0 || pinned.Count > 0)
                Report(new Flow(this, pinned, pins, "a pinned read-only memory"));
        }

        private static bool IsReadOnlyViewType(ITypeSymbol? type) =>
            type?.OriginalDefinition.ToDisplayString() is "System.ReadOnlySpan<T>" or "System.ReadOnlyMemory<T>";

        // using var lease = t.LeaseArray();  ...lease.Array...   or   t.LeaseArray().Array
        private bool LeaseArraySeeds(InvocationExpressionSyntax accessor, List<ExpressionSyntax> seeds)
        {
            if (accessor.Parent is MemberAccessExpressionSyntax direct && direct.Name.Identifier.Text == "Array")
            {
                seeds.Add(direct);
                return true;
            }
            if (accessor.Parent is EqualsValueClauseSyntax { Parent: VariableDeclaratorSyntax declarator }
                && _model.GetDeclaredSymbol(declarator, _cancel) is ILocalSymbol lease)
            {
                foreach (var (id, symbol) in Variables)
                {
                    if (!SymbolEqualityComparer.Default.Equals(symbol, lease)) continue;
                    if (id.Parent is MemberAccessExpressionSyntax ma && ma.Expression == id && ma.Name.Identifier.Text == "Array")
                        seeds.Add(ma);
                    else return false;   // the lease itself handed on: its uses are out of view
                }
                return seeds.Count > 0;
            }
            return false;
        }

        private bool IsTensorStorageAccessor(InvocationExpressionSyntax invocation) =>
            _model.GetSymbolInfo(invocation, _cancel).Symbol is IMethodSymbol m
            && m.ContainingNamespace?.ToDisplayString() == "AiDotNet.Tensors.LinearAlgebra";

        private bool IsMethodOf(InvocationExpressionSyntax invocation, INamedTypeSymbol type) =>
            _model.GetSymbolInfo(invocation, _cancel).Symbol is IMethodSymbol m
            && SymbolEqualityComparer.Default.Equals(m.ContainingType, type);

        private static string? TargetName(InvocationExpressionSyntax invocation) => invocation.Expression switch
        {
            MemberAccessExpressionSyntax ma => ma.Name.Identifier.Text,
            IdentifierNameSyntax id => id.Identifier.Text,
            GenericNameSyntax g => g.Identifier.Text,
            _ => null,
        };

        internal bool HasReadOnlyAttribute(ISymbol symbol) =>
            symbol.GetAttributes().Any(a => SymbolEqualityComparer.Default.Equals(a.AttributeClass, _attribute));

        private List<(IdentifierNameSyntax, ISymbol)>? _variables;

        // Every reference to a local or parameter in the body, resolved once and shared by all flows.
        internal List<(IdentifierNameSyntax, ISymbol)> Variables
        {
            get
            {
                if (_variables is not null) return _variables;
                var list = new List<(IdentifierNameSyntax, ISymbol)>();
                foreach (var id in _body.DescendantNodes().OfType<IdentifierNameSyntax>())
                {
                    if (id.Parent is NameColonSyntax or NameEqualsSyntax) continue;
                    if (_model.GetSymbolInfo(id, _cancel).Symbol is ISymbol s
                        && (s is ILocalSymbol or IParameterSymbol || s is IFieldSymbol f && HasReadOnlyAttribute(f)))
                        list.Add((id, s));
                }
                return _variables = list;
            }
        }

        internal SemanticModel Model => _model;
        internal SyntaxNode Body => _body;
        internal System.Threading.CancellationToken Cancel => _cancel;
    }

    private sealed class Flow
    {
        private readonly BodyAnalysis _a;
        private readonly Dictionary<ISymbol, string> _tracked;
        private readonly List<ExpressionSyntax> _seeds;
        private readonly string _seedOrigin;
        private readonly List<(SyntaxNode Node, string Symbol, string Origin, string Misuse, Location? Related)> _denials = new();
        private int _uses;

        private readonly bool _seedsAreReferences;

        public Flow(BodyAnalysis analysis, Dictionary<ISymbol, string> tracked, List<ExpressionSyntax> seeds, string seedOrigin,
            bool seedsAreReferences = false)
        {
            _a = analysis; _tracked = tracked; _seeds = seeds; _seedOrigin = seedOrigin; _seedsAreReferences = seedsAreReferences;
            Solve();
        }

        public bool HasUses => _uses > 0;

        public IEnumerable<(SyntaxNode Node, string Symbol, string Origin, string Misuse, Location? Related)> Denials() => _denials;

        private void Solve()
        {
            // Grow the tracked set to a fixed point, then classify every use once against the final set.
            while (true)
            {
                int before = _tracked.Count;
                _denials.Clear();
                _uses = 0;
                foreach (var seed in _seeds)
                {
                    if (_seedsAreReferences) ClassifyElement(seed, seed.ToString(), _seedOrigin);
                    else Classify(seed, seed.ToString(), _seedOrigin);
                }
                foreach (var (id, symbol) in _a.Variables)
                {
                    if (!_tracked.TryGetValue(symbol, out var origin)) continue;
                    // A field read through an instance (transfer.Pinned) is the member access, not the bare name.
                    ExpressionSyntax use = id.Parent is MemberAccessExpressionSyntax ma && ma.Name == id ? ma : id;
                    if (IsRefVariable(symbol)) ClassifyElement(use, symbol.Name, origin);
                    else Classify(use, symbol.Name, origin);
                }
                if (_tracked.Count == before) return;
            }
        }

        // A ref local aliases an element of a tracked array, so it is followed as an element. A [ReadOnlyOperand] ref
        // parameter of array or pointer type instead holds the caller's read-only array: re-pointing it at a copy
        // changes no element, so it is followed as the array itself.
        private static bool IsRefVariable(ISymbol symbol) => symbol switch
        {
            ILocalSymbol l => l.RefKind != RefKind.None,
            IParameterSymbol p => p.RefKind != RefKind.None && p.Type is not (IArrayTypeSymbol or IPointerTypeSymbol),
            _ => false,
        };

        // Related: the parameter the value was passed to, when it is in source (an additional location in the error log,
        // so the annotation it asks for can be placed on exactly that overload).
        private void Deny(SyntaxNode node, string symbol, string origin, string misuse, Location? related = null) =>
            _denials.Add((node, symbol, origin, misuse, related));

        private void Track(ISymbol symbol, string origin)
        {
            if (!_tracked.ContainsKey(symbol)) _tracked[symbol] = origin;
        }

        // A tracked array, pointer or reference value: follow it to the place it is used.
        private void Classify(ExpressionSyntax start, string name, string origin)
        {
            if (IsInsideNameof(start)) return;   // nameof(x) names the parameter; it does not touch the value
            _uses++;
            ExpressionSyntax node = start;
            while (true)
            {
                var parent = node.Parent;
                switch (parent)
                {
                    case ParenthesizedExpressionSyntax p: node = p; continue;
                    case PostfixUnaryExpressionSyntax nf when nf.IsKind(SyntaxKind.SuppressNullableWarningExpression): node = nf; continue;
                    case CastExpressionSyntax cast when cast.Expression == node:
                        var castTo = _a.Model.GetTypeInfo(cast, _a.Cancel).Type;
                        if (IsWritableView(castTo)) { Deny(cast, name, origin, "cast to a writable view"); return; }
                        // A pointer carried as nint/IntPtr (to reach a parallel lambda) stays tracked; any other integer loses it.
                        if (IsPointer(node) && castTo is not (IPointerTypeSymbol or IFunctionPointerTypeSymbol) && !IsNativeInt(castTo))
                        { Deny(cast, name, origin, "stored as an integer address, which this rule cannot follow"); return; }
                        node = cast; continue;
                    case BinaryExpressionSyntax asExpr when asExpr.IsKind(SyntaxKind.AsExpression) && asExpr.Left == node: node = asExpr; continue;
                    case ConditionalExpressionSyntax c when c.Condition != node: node = c; continue;
                    case BinaryExpressionSyntax coalesce when coalesce.IsKind(SyntaxKind.CoalesceExpression): node = coalesce; continue;
                    case BinaryExpressionSyntax b when b.IsKind(SyntaxKind.AddExpression) || b.IsKind(SyntaxKind.SubtractExpression):
                        if (IsPointer(node) && b.IsKind(SyntaxKind.SubtractExpression) && IsPointer(b.Left) && IsPointer(b.Right))
                            return;   // p - q: a distance in elements, not an address
                        if (IsPointer(node) || IsNativeInt(_a.Model.GetTypeInfo(node, _a.Cancel).Type)) { node = b; continue; }   // address arithmetic stays tracked
                        Deny(b, name, origin, "used in arithmetic"); return;
                    case BinaryExpressionSyntax cmp when IsComparison(cmp): return;
                    case IsPatternExpressionSyntax isPattern:
                        // `x is float[] f` binds the same array to f: follow every variable the pattern declares.
                        // A binding to an interface no array implements cannot be the array: an identity key tested for
                        // another kind of owner (`key is IHostSyncOwner o`) carries none of the read-only memory.
                        foreach (var designation in isPattern.Pattern.DescendantNodesAndSelf().OfType<SingleVariableDesignationSyntax>())
                            if (_a.Model.GetDeclaredSymbol(designation, _a.Cancel) is ILocalSymbol bound && !_a.IsInterfaceNoArrayHas(bound.Type))
                                Track(bound, origin);
                        return;
                    case ElementAccessExpressionSyntax ea when ea.Expression == node: ClassifyElement(ea, name, origin); return;
                    case PrefixUnaryExpressionSyntax deref when deref.IsKind(SyntaxKind.PointerIndirectionExpression): ClassifyElement(deref, name, origin); return;
                    case MemberAccessExpressionSyntax arrow when arrow.IsKind(SyntaxKind.PointerMemberAccessExpression): ClassifyElement(arrow, name, origin); return;
                    case PostfixUnaryExpressionSyntax or PrefixUnaryExpressionSyntax when IsPointer(node) && IsIncrementOrDecrement(parent): return;
                    case AssignmentExpressionSyntax asg when asg.Left == node:
                        // Re-pointing a tracked pointer or array variable (p += 8; arr = other) changes no element.
                        if (node is IdentifierNameSyntax && (IsPointer(node) || asg.IsKind(SyntaxKind.SimpleAssignmentExpression))) return;
                        Deny(asg, name, origin, "written"); return;
                    case AssignmentExpressionSyntax asg when asg.Right == node && asg.IsKind(SyntaxKind.SimpleAssignmentExpression):
                        StoreInto(_a.Model.GetSymbolInfo(asg.Left, _a.Cancel).Symbol, asg, name, origin); return;
                    case EqualsValueClauseSyntax { Parent: VariableDeclaratorSyntax declarator }:
                        StoreInto(_a.Model.GetDeclaredSymbol(declarator, _a.Cancel), declarator, name, origin); return;
                    case RefExpressionSyntax r:
                        if (r.Parent is EqualsValueClauseSyntax { Parent: VariableDeclaratorSyntax rd }
                            && _a.Model.GetDeclaredSymbol(rd, _a.Cancel) is ILocalSymbol refLocal)
                        { Track(refLocal, origin); return; }
                        Deny(r, name, origin, "returned or passed by reference"); return;
                    case ForEachStatementSyntax fe when fe.Expression == node: return;
                    case InterpolationSyntax: return;
                    case MemberAccessExpressionSyntax ma when ma.Expression == node: ClassifyMember(ma, name, origin); return;
                    case ArgumentSyntax arg: ClassifyArgument(arg, name, origin); return;
                    case ReturnStatementSyntax or ArrowExpressionClauseSyntax or YieldStatementSyntax:
                        Deny(parent, name, origin, "returned, which hands it to code this rule cannot see"); return;
                    case LambdaExpressionSyntax:
                        Deny(parent, name, origin, "returned from a lambda"); return;
                    default:
                        Deny(parent ?? node, name, origin, "used as '" + Short(parent ?? node) + "'"); return;
                }
            }
        }

        // An element (or the target of a ref): a read is fine, anything that can write it is not.
        private void ClassifyElement(ExpressionSyntax element, string name, string origin)
        {
            ExpressionSyntax node = element;
            while (node.Parent is ParenthesizedExpressionSyntax p) node = p;
            switch (node.Parent)
            {
                case AssignmentExpressionSyntax asg when asg.Left == node:
                    Deny(asg, name, origin, "written (element store)"); return;
                case PrefixUnaryExpressionSyntax u when IsIncrementOrDecrement(u):
                    Deny(u, name, origin, "written (increment)"); return;
                case PostfixUnaryExpressionSyntax u when IsIncrementOrDecrement(u):
                    Deny(u, name, origin, "written (increment)"); return;
                case PrefixUnaryExpressionSyntax addr when addr.IsKind(SyntaxKind.AddressOfExpression):
                    Classify(addr, name, origin); return;   // &arr[i] is a tracked pointer
                case RefExpressionSyntax:
                    Classify(node, name, origin); return;
                case ArgumentSyntax arg when !arg.RefKindKeyword.IsKind(SyntaxKind.None) && !arg.RefKindKeyword.IsKind(SyntaxKind.InKeyword):
                    ClassifyArgument(arg, name, origin); return;   // ref arr[i] into Unsafe.As/Add/ReadUnaligned...
                case ArgumentSyntax inArg when inArg.RefKindKeyword.IsKind(SyntaxKind.InKeyword):
                    // A readonly reference is safe unless the callee turns it writable (Unsafe.AsRef, MemoryMarshal.CreateSpan).
                    if (Bind(inArg, out _) is { ContainingSymbol: IMethodSymbol callee }
                        && callee.ContainingType?.ToDisplayString() is "System.Runtime.CompilerServices.Unsafe" or "System.Runtime.InteropServices.MemoryMarshal")
                    { Deny(inArg, name, origin, "made writable by '" + callee.ContainingType.Name + "." + callee.Name + "'"); return; }
                    return;
                case MemberAccessExpressionSyntax ma when ma.Expression == node:
                    if (ma.Parent is AssignmentExpressionSyntax fieldStore && fieldStore.Left == ma)
                    { Deny(fieldStore, name, origin, "written (field store)"); return; }
                    var elementType = _a.Model.GetTypeInfo(node, _a.Cancel).Type;
                    if (ma.Parent is InvocationExpressionSyntax && elementType is { IsValueType: true, IsReadOnly: false, SpecialType: SpecialType.None })
                    { Deny(ma, name, origin, "the receiver of a method that may mutate the element"); return; }
                    return;
                default: return;   // read
            }
        }

        private void ClassifyMember(MemberAccessExpressionSyntax ma, string name, string origin)
        {
            var member = ma.Name.Identifier.Text;
            if (ma.Parent is not InvocationExpressionSyntax invocation)
            {
                if (member is "Length" or "LongLength" or "Rank") return;
                if (member == "IsAllocated"
                    && _a.Model.GetTypeInfo(ma.Expression, _a.Cancel).Type?.ToDisplayString() == "System.Runtime.InteropServices.GCHandle")
                    return;
                if (member == "Pointer"
                    && _a.Model.GetTypeInfo(ma.Expression, _a.Cancel).Type?.ToDisplayString() == "System.Buffers.MemoryHandle")
                { Classify(ma, name, origin); return; }
                Deny(ma, name, origin, "accessed through '." + member + "'"); return;
            }
            if (_a.Model.GetTypeInfo(ma.Expression, _a.Cancel).Type?.ToDisplayString() == "System.Runtime.InteropServices.GCHandle")
            {
                // A pinning handle of a tracked array: its address stays tracked; freeing it touches no element.
                if (member == "AddrOfPinnedObject") { Classify(invocation, name, origin); return; }
                if (member == "Free") return;
                Deny(invocation, name, origin, "the receiver of '." + member + "()'"); return;
            }
            if (IsNativeInt(_a.Model.GetTypeInfo(ma.Expression, _a.Cancel).Type))
            {
                // A tracked address: ToPointer() gives the pointer back, still tracked; nothing else is followed.
                if (member == "ToPointer") { Classify(invocation, name, origin); return; }
                Deny(invocation, name, origin, "the receiver of '." + member + "()'"); return;
            }
            if (member == "Dispose"
                && _a.Model.GetTypeInfo(ma.Expression, _a.Cancel).Type?.ToDisplayString() == "System.Buffers.MemoryHandle")
                return;
            switch (member)
            {
                case "GetLength" or "GetLongLength" or "GetLowerBound" or "GetUpperBound" or "Clone" or "GetHashCode":
                    return;
                case "CopyTo":   // arr.CopyTo(destination, index): arr is the source
                    return;
                case "AsSpan" or "AsMemory":
                    if (IsReadOnlyView(_a.Model.GetTypeInfo(invocation, _a.Cancel).ConvertedType)) return;
                    Deny(invocation, name, origin, "turned into a writable " + member.Substring(2)); return;
                default:
                    Deny(invocation, name, origin, "the receiver of '." + member + "()'"); return;
            }
        }

        // The parameter an argument binds to, and the call's syntax. Roslyn binds no operation for an argument written
        // `x!`, so that one is resolved from the called symbol: by name when the argument is named, else by position.
        private IParameterSymbol? Bind(ArgumentSyntax argument, out ExpressionSyntax? call)
        {
            if (_a.Model.GetOperation(argument, _a.Cancel) is IArgumentOperation { Parameter: { } p } op)
            {
                call = op.Parent?.Syntax as ExpressionSyntax;
                return p;
            }
            call = argument.Parent?.Parent as ExpressionSyntax;
            if (call is null || argument.Parent is not BaseArgumentListSyntax list
                || _a.Model.GetSymbolInfo(call, _a.Cancel).Symbol is not IMethodSymbol callee || callee.Parameters.Length == 0)
                return null;
            if (argument.NameColon is { } named)
            {
                return callee.Parameters.FirstOrDefault(x => x.Name == named.Name.Identifier.ValueText);
            }
            int index = list.Arguments.IndexOf(argument);
            if (index >= callee.Parameters.Length && !callee.Parameters[callee.Parameters.Length - 1].IsParams) return null;
            return callee.Parameters[Math.Min(index, callee.Parameters.Length - 1)];
        }

        private void ClassifyArgument(ArgumentSyntax argument, string name, string origin)
        {
            if (Bind(argument, out var call) is not { } parameter)
            { Deny(argument, name, origin, "passed to a call that does not resolve"); return; }
            if (_a.HasReadOnlyAttribute(parameter)) return;
            if (parameter.ContainingSymbol is IPropertySymbol { IsIndexer: true } indexer && parameter.Name == "key"
                && IsObjectKeyedDictionary(indexer.ContainingType))
                return;   // dict[array] = value: an identity key, see IsAllowlistedRead
            if (parameter.ContainingSymbol is not IMethodSymbol method)
            { Deny(argument, name, origin, "passed to '" + parameter.Name + "'"); return; }
            if (method.MethodKind == MethodKind.FunctionPointerSignature)
            {
                // Native code behind a function pointer (a JIT-emitted kernel) has no parameters to annotate. As for an
                // extern, the contract is stated by a declaration: a thunk whose only statement is this call, passing its
                // own [ReadOnlyOperand] parameters unchanged.
                if (IsThunkForwarding(argument)) return;
                Deny(argument, name, origin, "passed through a function pointer; call it from a thunk (a method whose only "
                    + "statement forwards its [ReadOnlyOperand] parameters to the pointer) to state the native contract");
                return;
            }

            if (IsDerivation(method) && call is { } result)
            {
                // Unsafe.As/Add/... yields another tracked reference: a ref result behaves as an element (read it, or
                // derive again), a pointer or array result as a tracked value.
                if (method.ReturnsByRef || method.ReturnsByRefReadonly) ClassifyElement(result, name, origin);
                else Classify(result, name, origin);
                return;
            }
            if (argument.RefKindKeyword.IsKind(SyntaxKind.None) && IsReadOnlyView(parameter.Type)) return;   // implicit read-only span
            if (IsAllowlistedRead(method, parameter)) return;
            Deny(argument, name, origin, "passed to '" + method.ContainingType?.Name + "." + method.Name + "' parameter '"
                + parameter.Name + "', which is not [ReadOnlyOperand]", parameter.Locations.FirstOrDefault(l => l.IsInSource));
        }

        private bool IsThunkForwarding(ArgumentSyntax argument)
        {
            if (argument.Expression is not IdentifierNameSyntax id
                || _a.Model.GetSymbolInfo(id, _a.Cancel).Symbol is not IParameterSymbol forwarded
                || !_a.HasReadOnlyAttribute(forwarded)
                || argument.Parent?.Parent is not InvocationExpressionSyntax call)
                return false;
            ExpressionSyntax whole = call;
            while (whole.Parent is ParenthesizedExpressionSyntax p) whole = p;
            var member = forwarded.ContainingSymbol.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax(_a.Cancel);
            return member switch
            {
                BaseMethodDeclarationSyntax m when m.ExpressionBody?.Expression == whole => true,
                LocalFunctionStatementSyntax f when f.ExpressionBody?.Expression == whole => true,
                BaseMethodDeclarationSyntax { Body.Statements: { Count: 1 } one } when one[0] is ExpressionStatementSyntax e && e.Expression == whole => true,
                LocalFunctionStatementSyntax { Body.Statements: { Count: 1 } one } when one[0] is ExpressionStatementSyntax e && e.Expression == whole => true,
                _ => false,
            };
        }

        private void StoreInto(ISymbol? target, SyntaxNode at, string name, string origin)
        {
            switch (target)
            {
                case IDiscardSymbol: return;
                case ILocalSymbol local:
                    if (IsReadOnlyView(local.Type)) return;   // the compiler enforces it from here
                    if (IsWritableView(local.Type)) { Deny(at, name, origin, "stored in a writable " + local.Type.Name); return; }
                    Track(local, origin); return;
                case IFieldSymbol field when _a.HasReadOnlyAttribute(field):
                    return;   // tracked wherever it is read
                default:
                    Deny(at, name, origin, "stored outside the method (" + (target?.Kind.ToString() ?? "unknown") + ")"); return;
            }
        }

        private static bool IsDerivation(IMethodSymbol method)
        {
            var type = method.ContainingType?.ToDisplayString();
            if (type == "System.Runtime.CompilerServices.Unsafe")
                return method.Name is "As" or "Add" or "Subtract" or "AddByteOffset" or "SubtractByteOffset" or "AsPointer"
                       || method.Name == "AsRef" && method.Parameters.Length == 1 && method.Parameters[0].Type is IPointerTypeSymbol;
            if (type == "System.Runtime.InteropServices.MemoryMarshal")
                return method.Name is "GetArrayDataReference";
            // A pinning handle stands for the array: AddrOfPinnedObject() gives a tracked address (ClassifyMember).
            if (type == "System.Runtime.InteropServices.GCHandle")
                return method.Name is "Alloc";
            return false;
        }

        private static bool IsAllowlistedRead(IMethodSymbol method, IParameterSymbol parameter)
        {
            var type = method.ContainingType?.OriginalDefinition.ToDisplayString() ?? "";
            var ns = method.ContainingNamespace?.ToDisplayString() ?? "";
            string m = method.Name, p = parameter.Name;
            switch (type)
            {
                case "System.Numerics.Vector<T>": return method.MethodKind == MethodKind.Constructor;
                case "System.ReadOnlySpan<T>": case "System.ReadOnlyMemory<T>": return method.MethodKind == MethodKind.Constructor;
                case "System.Array":
                    return (m is "Copy" or "ConstrainedCopy" && p == "sourceArray")
                           || (m is "IndexOf" or "LastIndexOf" or "BinarySearch" or "Exists" or "TrueForAll" && p == "array");
                case "System.Buffer": return (m == "BlockCopy" && p == "src") || (m == "MemoryCopy" && p == "source");
                case "System.Runtime.CompilerServices.Unsafe":
                    return (m is "Read" or "ReadUnaligned" && p == "source") || (m is "CopyBlock" or "CopyBlockUnaligned" && p == "source")
                           || m is "AreSame" or "ByteOffset" or "IsAddressLessThan" or "IsAddressGreaterThan";
                case "System.Text.Encoding": return m is "GetString" or "GetCharCount" or "GetChars" && p == "bytes";
                // The (byte*, long) constructor opens the memory read-only (FileAccess.Read); the others can write.
                case "System.IO.UnmanagedMemoryStream": return method.MethodKind == MethodKind.Constructor && method.Parameters.Length == 2;
                case "System.Runtime.InteropServices.MemoryMarshal": return m is "CreateReadOnlySpan";
                case "System.GC": return m == "KeepAlive";
                case "System.Runtime.InteropServices.Marshal": return m == "Copy" && p == "source";
                case "System.Runtime.CompilerServices.RuntimeHelpers": return m == "GetHashCode";
                // An array as an identity key (a per-array cache): the table holds the reference and compares it by
                // identity; it never writes the elements. Lookups only for ordinary dictionaries, which hand their keys
                // back through enumeration; a ConditionalWeakTable keyed on the array, or a weak reference to it (a
                // most-recently-used slot compared with ReferenceEquals), may also store it.
                case "System.Runtime.CompilerServices.ConditionalWeakTable<TKey, TValue>": return p == "key";
                case "System.WeakReference<T>":
                    return (method.MethodKind == MethodKind.Constructor || m == "SetTarget") && p == "target";
                case "System.Collections.Generic.Dictionary<TKey, TValue>":
                case "System.Collections.Generic.IDictionary<TKey, TValue>":
                case "System.Collections.Generic.IReadOnlyDictionary<TKey, TValue>":
                case "System.Collections.Concurrent.ConcurrentDictionary<TKey, TValue>":
                    if (p != "key") return false;
                    // A table keyed on object holds the array only as an identity: what it hands back through
                    // enumeration is an object, and turning that into a writable array takes an explicit cast.
                    if (method.ContainingType is { } dict && IsObjectKeyedDictionary(dict)) return true;
                    return m is "TryGetValue" or "ContainsKey" or "Remove" or "TryRemove" or "GetValueOrDefault";
                case "object": return m == "ReferenceEquals";
                case "System.Numerics.Vector":
                    return m.StartsWith("Load", StringComparison.Ordinal);
            }
            if (ns == "System.Runtime.Intrinsics" && type.StartsWith("System.Runtime.Intrinsics.Vector", StringComparison.Ordinal))
                return m is "Create" or "Load" or "LoadUnsafe" or "LoadAligned" or "LoadAlignedNonTemporal";
            if (ns.StartsWith("System.Runtime.Intrinsics.", StringComparison.Ordinal))
                return m.StartsWith("Load", StringComparison.Ordinal) || m.StartsWith("Gather", StringComparison.Ordinal)
                       || m.StartsWith("BroadcastScalarTo", StringComparison.Ordinal) || m.StartsWith("BroadcastVector", StringComparison.Ordinal)
                       || m == "MaskLoad" || m.StartsWith("Prefetch", StringComparison.Ordinal);
            return false;
        }

        private static bool IsObjectKeyedDictionary(INamedTypeSymbol type) =>
            type.OriginalDefinition.ToDisplayString() is "System.Collections.Generic.Dictionary<TKey, TValue>"
                or "System.Collections.Generic.IDictionary<TKey, TValue>"
                or "System.Collections.Concurrent.ConcurrentDictionary<TKey, TValue>"
            && type.TypeArguments.Length == 2 && type.TypeArguments[0].SpecialType == SpecialType.System_Object;

        private static bool IsNativeInt(ITypeSymbol? t) => t?.SpecialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr;

        private bool IsPointer(ExpressionSyntax e) => _a.Model.GetTypeInfo(e, _a.Cancel).Type is IPointerTypeSymbol or IFunctionPointerTypeSymbol;

        private static bool IsInsideNameof(SyntaxNode node)
        {
            for (var n = node.Parent; n is not null and not StatementSyntax; n = n.Parent)
            {
                if (n is InvocationExpressionSyntax { Expression: IdentifierNameSyntax { Identifier.Text: "nameof" } })
                    return true;
            }
            return false;
        }

        private static bool IsIncrementOrDecrement(SyntaxNode n) =>
            n.IsKind(SyntaxKind.PreIncrementExpression) || n.IsKind(SyntaxKind.PreDecrementExpression)
            || n.IsKind(SyntaxKind.PostIncrementExpression) || n.IsKind(SyntaxKind.PostDecrementExpression);

        private static bool IsComparison(BinaryExpressionSyntax b) =>
            b.IsKind(SyntaxKind.EqualsExpression) || b.IsKind(SyntaxKind.NotEqualsExpression) || b.IsKind(SyntaxKind.LessThanExpression)
            || b.IsKind(SyntaxKind.LessThanOrEqualExpression) || b.IsKind(SyntaxKind.GreaterThanExpression)
            || b.IsKind(SyntaxKind.GreaterThanOrEqualExpression);

        private static bool IsReadOnlyView(ITypeSymbol? type) =>
            type?.OriginalDefinition.ToDisplayString() is "System.ReadOnlySpan<T>" or "System.ReadOnlyMemory<T>";

        private static bool IsWritableView(ITypeSymbol? type) =>
            type?.OriginalDefinition.ToDisplayString() is "System.Span<T>" or "System.Memory<T>" or "System.ArraySegment<T>";

        private static string Short(SyntaxNode node)
        {
            var text = node.ToString().Replace("\r", " ").Replace("\n", " ");
            return text.Length <= 60 ? text : text.Substring(0, 57) + "...";
        }
    }
}
