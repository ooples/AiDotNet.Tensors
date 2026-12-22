"""Writes tests/AiDotNet.Tensors.Tests/LinearAlgebra/MatrixGradientData.cs.

Values and gradients of the norms, the condition number, the pseudoinverse and the products and functions of matrices of
PyTorch in double precision. Each loss is the sum of the result times the leading entries of one fixed list of weights.
Run from the repository root:  python tools/reference-data/generate_matrix_gradient_reference.py
"""
import numpy as np
import torch

OUT = "tests/AiDotNet.Tensors.Tests/LinearAlgebra/MatrixGradientData.cs"
INF = float("inf")


def random(*shape, seed):
    return np.round(np.random.default_rng(seed).normal(size=shape), 3)


WEIGHTS = random(64, seed=61)
TALL, WIDE, SQUARE = random(4, 3, seed=62), random(2, 5, seed=63), random(4, 4, seed=64)
BATCH = random(2, 3, 4, seed=65)
SQUARES = random(2, 3, 3, seed=66)
TIES = np.array([[1.0, -2.0, 2.0], [2.0, 1.0, 0.0], [-2.0, 2.0, 1.0]])
ZERO = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, -4.0]])
CUBE = random(2, 3, 6, seed=67)
BLOCKS = random(3, 2, 2, 3, seed=68)
LA = torch.linalg


def condition(x, p):
    if p in (2.0, -2.0):
        return LA.cond(x, p)
    # The backward pass of torch.linalg.cond fails for these orders: it overwrites the inverse that it needs.
    value = LA.matrix_norm(x, p) * LA.matrix_norm(LA.inv(x), p)
    assert torch.allclose(value, LA.cond(x.detach(), p), rtol=1e-12)
    return value


def cases():
    for name, a in {"Batch": BATCH, "Zero": ZERO, "Ties": TIES}.items():
        for p in (1.0, 3.0, 0.5, -1.0, 0.0, INF, -INF):
            for dim in (None, (0,), (-1,), (0, 1)):
                key = "all" if dim is None else ",".join(map(str, dim))
                yield f"vector {p} {key} {name}", [a], lambda x, p=p, dim=dim: LA.vector_norm(x, p, dim)
    for name, a in {"Batch": BATCH, "Tall": TALL, "Wide": WIDE, "Ties": TIES}.items():
        for p in (1.0, -1.0, 2.0, -2.0, INF, -INF, "nuc"):
            if name == "Ties" and p in (2.0, -2.0):
                continue  # Two equal singular values: the shares depend on rounding.
            for dim in ((-2, -1), (1, 0)) + (((0, 2),) if a.ndim == 3 else ()):
                yield f"matrix {p} {dim[0]},{dim[1]} {name}", [a], lambda x, p=p, dim=dim: LA.matrix_norm(x, p, dim)
    for name, a in {"Square": SQUARE, "Squares": SQUARES, "Tall": TALL, "Wide": WIDE}.items():
        for p in (1.0, -1.0, 2.0, -2.0, INF, -INF, "fro", "nuc"):
            if name in ("Tall", "Wide") and p not in (2.0, -2.0):
                continue
            yield f"cond {p} {name}", [a], lambda x, p=p: condition(x, p)
    for name, a in {"Square": SQUARE, "Squares": SQUARES, "Tall": TALL, "Wide": WIDE, "Batch": BATCH}.items():
        yield f"pinv {name}", [a], LA.pinv
    yield "exp Square", [SQUARE], LA.matrix_exp
    yield "exp Squares", [SQUARES], LA.matrix_exp
    yield "exp Large", [SQUARE * 4], LA.matrix_exp
    yield "exp Small", [SQUARE * 1e-3], LA.matrix_exp
    yield "exp Nilpotent", [np.triu(SQUARE, 1)], LA.matrix_exp
    for count in (1, 2, 3, 5):
        sizes = [2, 5, 3, 4, 2, 3][: count + 1]
        chain = [random(sizes[i], sizes[i + 1], seed=70 + i) for i in range(count)]
        if count == 1:
            yield "chain 1", chain, lambda x: x.clone()
        else:
            yield f"chain {count}", chain, lambda *x: LA.multi_dot(x)
    for dim in (0, 1, -1):
        shape = [2, 4, 5]
        shape[dim] = 3
        yield f"cross {dim}", [random(*shape, seed=81), random(*shape, seed=82)], lambda a, b, dim=dim: LA.cross(a, b, dim=dim)
    for n in (2, 3, 5):
        yield f"vander {n} True", [np.array([0.5, 0.0, -2.0, 1.5])], lambda x, n=n: LA.vander(x, N=n)
        yield f"vander {n} False", [np.array([0.5, 0.0, -2.0, 1.5])], lambda x, n=n: LA.vander(x, N=n).flip(-1)
    for offset in (0, 1, -1, 2):
        for d1, d2 in ((-2, -1), (0, 2), (2, 0), (1, 0)):
            yield f"diagonal {offset} {d1} {d2}", [BATCH], lambda x, o=offset, d1=d1, d2=d2: torch.diagonal(x, o, d1, d2)
    for dim in (0, 1, -1):
        yield f"vecdot {dim}", [BATCH, random(2, 3, 4, seed=83)], lambda a, b, dim=dim: LA.vecdot(a, b, dim=dim)
    yield "tensorinv 2", [CUBE.reshape(2, 3, 6)], lambda x: LA.tensorinv(x, 2)
    yield "tensorinv 1", [CUBE.reshape(6, 2, 3)], lambda x: LA.tensorinv(x, 1)
    yield "tensorsolve Matrix", [BLOCKS.reshape(2, 3, 6), random(2, 3, seed=84)], lambda a, b: LA.tensorsolve(a, b)
    yield "tensorsolve Vector", [BLOCKS.reshape(6, 2, 3), random(6, seed=85)], lambda a, b: LA.tensorsolve(a, b)


    yield from factor_cases()


def packed(a, tall_orthogonal):
    """Random reflectors, and factors that make them orthogonal or do not."""
    m, n = a.shape[-2:]
    v = np.tril(a, -1) + np.eye(m, n)
    tau = 2.0 / (v**2).sum(-2)
    return tau if tall_orthogonal else np.round(0.3 * tau, 3)


def ormqr(a, tau, other, left, transpose):
    # The product of the reflections, because torch.ormqr reads the vectors but has no gradient for them everywhere.
    m, n = a.shape[-2:]
    v = torch.tril(a, -1) + torch.eye(m, n, dtype=a.dtype)
    q = torch.eye(m, dtype=a.dtype)
    for j in range(tau.shape[-1]):
        q = q @ (torch.eye(m, dtype=a.dtype) - tau[..., j, None, None] * v[..., :, j, None] * v[..., None, :, j])
    q = q.mT if transpose else q
    value = q @ other if left else other @ q
    assert torch.allclose(value, torch.ormqr(a, tau, other, left, transpose), rtol=1e-11)
    return value


def eigenvalues(x, values):
    # Does not depend on the order.
    return (values.real**3 + values.real * values.imag**2 * 0.7 + values.imag**4).sum(-1)


def eigenvectors(x):
    # Does not depend on the order or the phase.
    values, vectors = LA.eig(x)
    return (vectors.abs() ** 2 * values.real[..., None, :]).sum(-1)


def low_rank(x, rank, part):
    u, s, vh = LA.svd(x, full_matrices=False)
    return [u[..., :rank] ** 2, s[..., :rank], vh[..., :rank, :] ** 2][part]


def factor_cases():
    for name, a in {"Square": SQUARE, "Squares": SQUARES, "Tall": TALL, "Wide": WIDE, "Batch": BATCH}.items():
        yield f"lu L {name}", [a], lambda x: LA.lu(x)[1]
        yield f"lu U {name}", [a], lambda x: LA.lu(x)[2]
        yield f"lufactor {name}", [a], lambda x: LA.lu_factor(x)[0]
        yield f"luunpack L {name}", [a], lambda x: torch.lu_unpack(x, torch.ones(x.shape[:-2] + (min(x.shape[-2:]),), dtype=torch.int32) * min(x.shape[-2:]))[1]
        yield f"luunpack U {name}", [a], lambda x: torch.lu_unpack(x, torch.ones(x.shape[:-2] + (min(x.shape[-2:]),), dtype=torch.int32) * min(x.shape[-2:]))[2]
        for part in range(3):
            yield f"lowrank {part} {name}", [a], lambda x, part=part: low_rank(x, 2, part)
    pivots = torch.tensor([3, 4, 3, 4], dtype=torch.int32)
    yield "lusolve", [SQUARE, random(4, 2, seed=86)], lambda lu, b: LA.lu_solve(lu, pivots, b)
    for orthogonal in (True, False):
        for name, a in {"Tall": TALL, "Square": SQUARE, "Squares": SQUARES}.items():
            tau = packed(a, orthogonal)
            m = a.shape[-1] if name != "Tall" else 4
            yield f"householder {name} {orthogonal}", [a, tau], LA.householder_product
            yield f"householder {name} {orthogonal} fewer", [a, tau[..., :2]], LA.householder_product
            for left in (True, False):
                for transpose in (True, False):
                    shape = a.shape[:-2] + ((m, 2) if left else (2, m))
                    yield (
                        f"ormqr {left} {transpose} {name} {orthogonal}",
                        [a, tau, random(*shape, seed=87)],
                        lambda a, tau, other, left=left, transpose=transpose: ormqr(a, tau, other, left, transpose),
                    )
    for name, a in {
        "Real": np.array([[4.0, 1.0, 0.5], [0.3, 1.0, -0.2], [0.1, 0.7, -2.0]]),
        "Complex": np.array([[1.0, 2.0, 0.5], [-3.0, 0.5, -0.2], [0.1, 0.7, -2.0]]),
        "Square": SQUARE,
        "Squares": SQUARES,
        "OneByOne": np.array([[-3.0]]),
    }.items():
        yield f"eigenvalues {name}", [a], lambda x: eigenvalues(x, LA.eigvals(x)).reshape(-1)
        yield f"eigenvectors {name}", [a], eigenvectors
    spd = np.round(SQUARE @ SQUARE.T, 2) + 3 * np.eye(4)
    for name in ("cg", "gmres", "bicgstab"):
        yield name, [spd if name == "cg" else SQUARE + 4 * np.eye(4), random(4, seed=88)], LA.solve


def literal(values):
    text = []
    for v in np.asarray(values, dtype=float).ravel():
        text.append(repr(float(v)))
    return "new double[] { " + ", ".join(text) + " }"


def main():
    lines = [
        "// <auto-generated>Written by tools/reference-data/generate_matrix_gradient_reference.py "
        f"with NumPy {np.__version__} and PyTorch {torch.__version__}.</auto-generated>",
        "using System.Collections.Generic;",
        "",
        "namespace AiDotNet.Tensors.Tests.LinearAlgebra;",
        "",
        "internal static class MatrixGradientData",
        "{",
        f"    internal static readonly double[] Weights = {literal(WEIGHTS)};",
        "",
        "    /// <summary>The value of a method, and per input its shape, its entries and its gradient.</summary>",
        "    internal static readonly Dictionary<string, (double[] Value, (int[] Shape, double[] Data, double[] Gradient)[] Inputs)> Cases = new()",
        "    {",
    ]
    for name, arrays, call in cases():
        inputs = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in arrays]
        value = call(*inputs)
        loss = (value.reshape(-1) * torch.tensor(WEIGHTS[: value.numel()])).sum()
        grads = torch.autograd.grad(loss, inputs, allow_unused=True, materialize_grads=True) if loss.requires_grad else [torch.zeros_like(x) for x in inputs]
        assert torch.isfinite(value).all() and all(torch.isfinite(g).all() for g in grads), name
        parts = [
            f"(new[] {{ {', '.join(map(str, a.shape))} }}, {literal(a)}, {literal(g.numpy())})" for a, g in zip(arrays, grads)
        ]
        lines.append(f'        ["{name}"] = ({literal(value.detach().numpy())}, new[] {{ {", ".join(parts)} }}),')
    lines += ["    };", "}", ""]
    with open(OUT, "w", newline="\n") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
