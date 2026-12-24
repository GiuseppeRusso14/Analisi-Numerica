"""Test della stima dell'ordine di convergenza."""

import numpy as np

from src.data import make_synthetic
from src.iterative import richardson, steepest_descent
from src.utils import estimate_order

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
