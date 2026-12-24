"""Test dell'auto-tuning guidato dal modello, su un problema sintetico."""

import numpy as np

from src.tuning import fit_model, migliori, tuning_a_cicli


def problema(m=2_000, rumore=0.0, seed=0):
    rng = np.random.default_rng(seed)
    A = np.column_stack([np.ones(m), 10 + 5 * rng.standard_normal((m, 6))])
    log_t = A @ np.array([1.0, 0.3, -0.2, 0.1, 0.0, 0.05, -0.1]) + rumore * rng.standard_normal(m)
    return A, np.exp(log_t)


def test_fit_model_equivale_ai_dati_grezzi():
    A, t = problema(rumore=0.3)
    w = fit_model(A, np.log(t))
    assert np.allclose(w, np.linalg.lstsq(A, np.log(t), rcond=None)[0], rtol=1e-9, atol=1e-11)


def test_fit_model_colonna_costante():
    A, t = problema()
    A = np.column_stack([A, np.full(len(A), 7.0)])
    w = fit_model(A, np.log(t))
    assert w[-1] == 0 and np.allclose(A @ w, np.log(t))


def test_migliori():
    pred = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    assert list(migliori(pred, 2, np.array([1]))) == [3, 2]
    assert pred[1] == 1.0                                     # pred non viene modificato


def test_tuning_a_cicli():
    A, t = problema(rumore=0.1)
    iniziali = [np.random.default_rng(s).permutation(len(t))[:50] for s in range(3)]
    for s0, s in zip(iniziali, tuning_a_cicli(A, t, iniziali, k=10, budget=105)):
        assert len(s) == 100                                  # 50 + 5 cicli da 10, entro il budget
        assert len(np.unique(s)) == len(s)                    # nessuna configurazione misurata due volte
        assert np.array_equal(s[:50], s0)
        assert t[s].min() <= np.sort(t)[2]                    # trova una delle migliori tre
