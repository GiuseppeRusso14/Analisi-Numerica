"""Test delle funzioni di supporto: ordine di convergenza e soluzione di riferimento."""

from fractions import Fraction

import numpy as np

from src.data import make_synthetic
from src.iterative import richardson, steepest_descent
from src.utils import exact_dot, exact_gradient, estimate_order, reference_solution

RHO = 99 / 101          # (kappa - 1) / (kappa + 1) con kappa(H) = 100
ALPHA_OPT = 2 / 1.01    # 2 / (lambda_max + lambda_min) con lambda in [0.01, 1]


def test_successione_lineare():
    p, C = estimate_order(3.0 * 0.5 ** np.arange(20))
    assert np.allclose(p, 1)
    assert np.allclose(C, 0.5)


def test_newton_ordine_2():
    # Newton per t^2 - 2 = 0: p = 2, C = |f''/(2 f')| = 1 / (2 sqrt(2))
    t, err = 2.0, []
    for _ in range(6):
        err.append(abs(t - np.sqrt(2)))
        t = t - (t**2 - 2) / (2 * t)
    p, C = estimate_order(err, floor=1e-13)
    assert abs(p[-1] - 2) < 0.01
    assert abs(C[-1] - 1 / (2 * np.sqrt(2))) < 0.05


def test_richardson_ordine_1():
    A, b, x_true = make_synthetic(300, 20, 10.0)
    _, h = richardson(A, b, ALPHA_OPT, tol=1e-12, maxit=20_000, x_star=x_true)
    p, C = estimate_order(h["err"], floor=1e-9)
    assert abs(np.median(p[-100:]) - 1) < 1e-3
    assert abs(np.median(C[-100:]) - RHO) < 1e-3


def test_steepest_descent_ordine_1_su_due_passi():
    # lo zig-zag alterna due fattori di riduzione: p oscilla sul passo singolo, vale 1 su due passi
    A, b, x_true = make_synthetic(300, 20, 10.0)
    _, h = steepest_descent(A, b, tol=1e-12, maxit=20_000, x_star=x_true)
    p1, _ = estimate_order(h["err"], floor=1e-9)
    p2, C2 = estimate_order(h["err"], floor=1e-9, stride=2)
    assert np.all(np.abs(p1[-20:] - 1) > 0.2)
    assert np.all(np.abs(p2[-20:] - 1) < 1e-2)
    assert np.all(C2[-20:] < 1)


def test_casi_limite():
    assert estimate_order([1.0, 0.5])[0].size == 0            # servono tre errori
    assert np.isnan(estimate_order([1.0, 1.0, 0.5])[0][0])    # errore che non cambia
    assert len(estimate_order([1.0, 0.1, 0.01, 1e-16, 1e-16], floor=1e-12)[0]) == 1


# --- soluzione di riferimento, contro l'aritmetica razionale esatta --------------------

def esatta(A, b):
    """Gradiente c = A^T b e soluzione di A^T A x = c con le frazioni (nessun arrotondamento)."""
    F = [[Fraction(float(v)) for v in riga] for riga in A]
    t = [Fraction(float(v)) for v in b]
    n = A.shape[1]
    M = [[sum(r[i] * r[j] for r in F) for j in range(n)] + [sum(r[i] * v for r, v in zip(F, t))]
         for i in range(n)]
    c = [riga[n] for riga in M]
    for k in range(n):  # Gauss-Jordan
        M[k] = [v / M[k][k] for v in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [u - M[i][k] * v for u, v in zip(M[i], M[k])]
    return np.array([float(v) for v in c]), np.array([float(riga[n]) for riga in M])


def test_soluzione_di_riferimento_esatta():
    # residuo grande e kappa(A) = 1e6: np.linalg.lstsq perde cifre, il riferimento no
    A, b, _ = make_synthetic(40, 5, 1e6, residual=1.0)
    _, x_esatta = esatta(A, b)
    x, corr = reference_solution(A, b)
    assert corr < 1e-15
    assert np.linalg.norm(x - x_esatta) < 1e-15 * np.linalg.norm(x_esatta)
    x_np = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.linalg.norm(x_np - x_esatta) > 1e-9 * np.linalg.norm(x_esatta)


def test_prodotto_scalare_esatto():
    # 1e20 + 1 - 1e20: sommando in ordine in doppia precisione il termine 1 si perde
    a, b = np.array([1e10, 1.0, -1e10]), np.array([1e10, 1.0, 1e10])
    assert exact_dot(a, b) == 1


def test_gradiente_esatto():
    A, b, _ = make_synthetic(40, 5, 1e3, residual=1.0)
    c, _ = esatta(A, b)
    assert np.allclose(exact_gradient(A, b, np.zeros(5)), c, rtol=1e-15, atol=0)
