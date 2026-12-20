"""Shared helpers for the per-chapter verification scripts (verify/ch*_checks.py).

Usage in a chapter script:
    import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from vlib import *
    chk("E1.31", lambda a,b,c: lhs - rhs, pos3())            # numeric: min of f over samples must be >= -tol
    chk("E1.31", f, norm_sum(pos3(), 3))                     # constraint a+b+c=3
    ident("Schur pqr", expr_lhs - expr_rhs)                  # symbolic: must simplify to 0
    close("max of ...", computed, expected)                  # numeric equality of a stated extremum
    finish()                                                 # prints summary, exits 1 on any failure
Every check prints one line: OK / FAIL. A script must end with finish().
"""
import math, sys
import numpy as np
import sympy as sp

rng = np.random.default_rng(12345)
N = 200_000
_fail = []
_count = 0

def pos(n=3, N=N):
    """Positive samples: wide log-uniform, near-equal block, near-zero block, two-equal block."""
    X = np.exp(rng.uniform(-4, 4, (N, n)))
    q = N // 5
    X[:q] = 1 + 0.05 * rng.standard_normal((q, n))
    X[q:2*q, 0] *= 1e-3
    X[2*q:3*q, 1] = X[2*q:3*q, 0]
    return np.abs(X) + 1e-12

def pos3(N=N): return pos(3, N)
def nonneg3(N=N):
    X = pos(3, N); X[:N//10, 2] = 0.0; return X
def reals(n=3, N=N, s=10): return rng.uniform(-s, s, (N, n))
def norm_sum(X, s):  return X * (s / X.sum(1, keepdims=True))
def norm_prod(X, p=1.0): return X * (p / np.prod(X, 1, keepdims=True)) ** (1 / X.shape[1])
def norm_sq(X, s):   return X * np.sqrt(s / (X**2).sum(1, keepdims=True))
def triangles(N=N):
    Q = pos3(N); x, y, z = Q.T
    return np.column_stack([y + z, z + x, x + y])
def triangle_angles(N=N, acute=False):
    T = pos3(N); A = T / T.sum(1, keepdims=True) * math.pi
    if acute: A = A[(A < math.pi / 2).all(1)]
    return A

def _rec(name, ok, msg):
    global _count; _count += 1
    print(("OK   " if ok else "FAIL ") + f"{name:44s} {msg}")
    if not ok: _fail.append(name)

def chk(name, f, X, tol=1e-9, rel=True):
    """Assert f(*columns) >= 0 on all samples (relative tolerance on the scale of |f|)."""
    with np.errstate(all="ignore"):
        v = np.asarray(f(*X.T), dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0: return _rec(name, False, "no finite samples")
    m = v.min(); scale = max(1.0, np.abs(v).max() * 1e-7) if rel else 1.0
    _rec(name, m >= -tol * scale, f"min={m:.3e}")

def ident(name, expr):
    """Assert a sympy expression simplifies to 0."""
    e = sp.simplify(sp.together(sp.expand(expr)))
    _rec(name, e == 0, "identity" if e == 0 else f"residual {e}")

def close(name, got, want, tol=1e-6):
    _rec(name, abs(float(got) - float(want)) <= tol * max(1, abs(float(want))), f"got {float(got):.8g}, want {float(want):.8g}")

def true(name, cond, msg=""):
    _rec(name, bool(cond), msg)

def finish():
    print(f"\n{_count} checks, {len(_fail)} failed" + (": " + ", ".join(_fail) if _fail else ""))
    sys.exit(1 if _fail else 0)
