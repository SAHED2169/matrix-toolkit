#!/usr/bin/env python3
"""Matrix Toolkit: core linear algebra written from scratch.

Covers topics from an introductory matrix algebra course:
Gaussian elimination (RREF), rank, determinant, inverse, solving Ax = b,
LU decomposition, Gram-Schmidt orthonormalization, least squares and the
power method for the dominant eigenvalue.

Exact results use fractions.Fraction, so there is no rounding error in
RREF, determinant, inverse, solve and LU.

Usage:
    python matrix_toolkit.py det "2,1;5,3"
    python matrix_toolkit.py inv "2,1;5,3"
    python matrix_toolkit.py rank "1,2;2,4"
    python matrix_toolkit.py solve "2,1;5,3" "4,7"
    python matrix_toolkit.py eig "2,0;0,1"
"""
import argparse
import math
import sys
from fractions import Fraction


def _frac(x):
    return Fraction(str(x)) if isinstance(x, float) else Fraction(x)


def to_fractions(A):
    return [[_frac(x) for x in row] for row in A]


def parse_matrix(text):
    """Parse '1,2;3,4' into [[1, 2], [3, 4]]."""
    rows = [r for r in text.strip().split(";") if r.strip()]
    M = [[_frac(x.strip()) for x in r.split(",")] for r in rows]
    if len({len(r) for r in M}) != 1:
        raise ValueError("All rows must have the same number of columns")
    return M


def format_matrix(M):
    return "\n".join("  ".join(f"{str(x):>8}" for x in row) for row in M)


def identity(n):
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def transpose(A):
    return [list(col) for col in zip(*A)]


def multiply(A, B):
    if len(A[0]) != len(B):
        raise ValueError("Dimension mismatch for multiplication")
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def rref(A):
    """Return (reduced row echelon form, pivot column indices)."""
    M = to_fractions(A)
    rows, cols = len(M), len(M[0])
    pivots, r = [], 0
    for c in range(cols):
        if r >= rows:
            break
        p = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        pv = M[r][c]
        M[r] = [x / pv for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
    return M, pivots


def rank(A):
    return len(rref(A)[1])


def _require_square(A):
    if len(A) != len(A[0]):
        raise ValueError("Matrix must be square")


def determinant(A):
    _require_square(A)
    M = to_fractions(A)
    n, sign, det = len(M), 1, Fraction(1)
    for c in range(n):
        p = next((i for i in range(c, n) if M[i][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            sign = -sign
        det *= M[c][c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return sign * det


def inverse(A):
    _require_square(A)
    n = len(A)
    aug = [row + id_row for row, id_row in zip(to_fractions(A), identity(n))]
    R, pivots = rref(aug)
    if pivots[:n] != list(range(n)):
        raise ValueError("Matrix is singular (no inverse)")
    return [row[n:] for row in R]


def solve(A, b):
    """Solve Ax = b for a square matrix with a unique solution."""
    _require_square(A)
    n = len(A)
    if len(b) != n:
        raise ValueError("b must have one entry per row of A")
    aug = [row + [_frac(bi)] for row, bi in zip(to_fractions(A), b)]
    R, pivots = rref(aug)
    if pivots != list(range(n)):
        raise ValueError("No unique solution (singular or inconsistent system)")
    return [R[i][n] for i in range(n)]


def lu_decompose(A):
    """Return (P, L, U) with P*A = L*U, using partial pivoting."""
    _require_square(A)
    n = len(A)
    U = to_fractions(A)
    L = [[Fraction(0)] * n for _ in range(n)]
    P = identity(n)
    for c in range(n):
        p = next((i for i in range(c, n) if U[i][c] != 0), None)
        if p is None:
            continue
        if p != c:
            U[c], U[p] = U[p], U[c]
            P[c], P[p] = P[p], P[c]
            L[c], L[p] = L[p], L[c]
        for i in range(c + 1, n):
            f = U[i][c] / U[c][c]
            L[i][c] = f
            U[i] = [a - f * b for a, b in zip(U[i], U[c])]
    for i in range(n):
        L[i][i] = Fraction(1)
    return P, L, U


def gram_schmidt(vectors):
    """Orthonormalize linearly independent vectors (floating point)."""
    basis = []
    for v in vectors:
        w = [float(x) for x in v]
        for q in basis:
            dot = sum(a * b for a, b in zip(w, q))
            w = [a - dot * b for a, b in zip(w, q)]
        norm = math.sqrt(sum(a * a for a in w))
        if norm < 1e-12:
            raise ValueError("Vectors are linearly dependent")
        basis.append([a / norm for a in w])
    return basis


def least_squares(A, b):
    """Best-fit x minimizing |Ax - b| via the normal equations."""
    At = transpose(to_fractions(A))
    AtA = multiply(At, to_fractions(A))
    Atb = [sum(a * _frac(bi) for a, bi in zip(row, b)) for row in At]
    return solve(AtA, Atb)


def power_iteration(A, iterations=1000, tol=1e-10):
    """Dominant eigenvalue and eigenvector of a square matrix."""
    _require_square(A)
    M = [[float(x) for x in row] for row in A]
    n = len(M)
    v = [1.0] * n
    value = 0.0
    for _ in range(iterations):
        w = [sum(M[i][j] * v[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x * x for x in w))
        if norm == 0:
            return 0.0, v
        w = [x / norm for x in w]
        Aw = [sum(M[i][j] * w[j] for j in range(n)) for i in range(n)]
        new_value = sum(a * b for a, b in zip(w, Aw))
        if abs(new_value - value) < tol:
            return new_value, w
        value, v = new_value, w
    return value, v


def main(argv=None):
    parser = argparse.ArgumentParser(description="Matrix Toolkit")
    parser.add_argument("op", choices=["det", "inv", "rank", "rref", "solve", "lu", "eig"])
    parser.add_argument("matrix", help='Matrix like "2,1;5,3"')
    parser.add_argument("vector", nargs="?", help='Vector b like "4,7" (for solve)')
    args = parser.parse_args(argv)
    try:
        A = parse_matrix(args.matrix)
        if args.op == "det":
            print(determinant(A))
        elif args.op == "inv":
            print(format_matrix(inverse(A)))
        elif args.op == "rank":
            print(rank(A))
        elif args.op == "rref":
            print(format_matrix(rref(A)[0]))
        elif args.op == "solve":
            if not args.vector:
                raise ValueError("solve needs a vector b")
            b = [_frac(x) for x in args.vector.split(",")]
            print("x =", [str(v) for v in solve(A, b)])
        elif args.op == "lu":
            P, L, U = lu_decompose(A)
            for name, M in (("P", P), ("L", L), ("U", U)):
                print(f"{name}:\n{format_matrix(M)}\n")
        else:
            value, vec = power_iteration(A)
            print(f"dominant eigenvalue ~ {value:.6f}")
            print("eigenvector ~", [round(x, 6) for x in vec])
    except (ValueError, ZeroDivisionError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
