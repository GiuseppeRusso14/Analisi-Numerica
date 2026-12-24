"""Funzioni di supporto agli esperimenti."""

import numpy as np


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
