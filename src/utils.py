"""Funzioni di supporto agli esperimenti."""

from math import fsum

import numpy as np


def _two_prod(a, b):
    """Prodotto senza errore (Dekker): a * b = p + e esattamente, con p = fl(a * b)."""
    p = a * b
    t = 134217729.0 * a  # 2^27 + 1: divide i 53 bit in due metà
    a1 = t - (t - a)
    t = 134217729.0 * b
    b1 = t - (t - b)
    a2, b2 = a - a1, b - b1
    return p, ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2


def _two_sum(a, b):
    """Somma senza errore (Knuth): a + b = s + e esattamente, con s = fl(a + b)."""
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def exact_dot(a, b):
    """Prodotto scalare a^T b con un solo arrotondamento finale."""
    p, e = _two_prod(a, b)
    return fsum(np.concatenate([p, e]).tolist())


def exact_gradient(A, b, x):
    """A^T (b - A x) con residuo in precisione doppia e somme finali senza arrotondamento."""
    s, lo = np.array(b, dtype=float), np.zeros(len(b))
    for j in range(A.shape[1]):
        p, e = _two_prod(A[:, j], -x[j])
        s, d = _two_sum(s, p)
        lo += d + e
    r = np.empty(A.shape[1])
    for j in range(A.shape[1]):
        p, e = _two_prod(A[:, j], s)
        r[j] = fsum(np.concatenate([p, e, A[:, j] * lo]).tolist())
    return r


def reference_solution(A, b, maxit=20):
    """Soluzione dei minimi quadrati accurata quasi alla precisione di macchina.

    Raffinamento iterativo: x <- x + d, con R^T R d = A^T (b - A x). R viene dalla QR di
    LAPACK (H non si forma) e il gradiente si calcola in precisione estesa: è il gradiente
    a fissare l'accuratezza finale, R serve solo a far convergere le correzioni.
    Restituisce (x, ||d|| / ||x||) dell'ultima correzione: deve essere circa u.
    """
    R = np.linalg.qr(A, mode="r")
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    best = np.inf
    for _ in range(maxit):
        d = np.linalg.solve(R, np.linalg.solve(R.T, exact_gradient(A, b, x)))
        size = np.linalg.norm(d) / np.linalg.norm(x)
        if size >= best:
            break  # le correzioni non diminuiscono più
        x, best = x + d, size
    return x, best


def estimate_order(err, floor=0.0, stride=1):
    """Stima numerica dell'ordine di convergenza p e della costante asintotica C.

    Definizione: e_{k+1} ~ C e_k^p per k -> infinito. Da tre errori consecutivi:
        p_k = log(e_{k+1} / e_k) / log(e_k / e_{k-1}),     C_k = e_{k+1} / e_k^{p_k}.
    Con p = 1 (convergenza lineare) deve essere C < 1.
    Gli errori da <= floor in poi si scartano: vicino alla precisione di macchina i rapporti
    sono solo arrotondamento. Se l'errore non cambia (e_k = e_{k-1}) la stima è nan.
    stride > 1 usa un errore ogni stride (C è allora la costante di stride passi): con
    stride = 2 si toglie l'oscillazione a due passi della steepest descent (zig-zag).
    Restituisce (p, C), due vettori con una stima per ogni terna di errori.
    """
    e = np.asarray(err, dtype=float)
    small = np.flatnonzero(e <= floor)
    if small.size:
        e = e[:small[0]]
    e = e[::stride]
    if len(e) < 3:
        return np.array([]), np.array([])
    log_e = np.log(e)
    d = np.diff(log_e)  # d_k = log(e_{k+1} / e_k)
    p = np.full(len(d) - 1, np.nan)
    ok = d[:-1] != 0
    p[ok] = d[1:][ok] / d[:-1][ok]
    return p, np.exp(log_e[2:] - p * log_e[1:-1])
