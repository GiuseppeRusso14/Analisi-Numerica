"""Auto-tuning guidato dal modello di prestazioni ai minimi quadrati.

A       : matrice dei dati grezza di TUTTE le configurazioni (una riga ciascuna)
tempi   : tempo di ogni configurazione; "fare un benchmark" significa leggere tempi[i]
risolvi : metodo per i minimi quadrati, risolvi(A, b) -> x
"""

import numpy as np

from src.data import standardize
from src.direct import solve_svd


def fit_model(A_train, b, risolvi=solve_svd):
    """Coefficienti w sui dati grezzi, calcolati sul problema standardizzato.

    Le colonne costanti nel campione (oltre all'intercetta) hanno sigma = 0 e si escludono.
    Da x sui dati standardizzati: w_j = x_j / sigma_j, w_0 = x_0 - sum_j mu_j x_j / sigma_j.
    """
    usate = A_train.std(axis=0) > 0
    usate[0] = True
    As, mu, sigma = standardize(A_train[:, usate])
    x = risolvi(As, b) / sigma
    x[0] -= mu[1:] @ x[1:]
    w = np.zeros(A_train.shape[1])
    w[usate] = x
    return w


def migliori(pred, k, escluse):
    """Indici delle k configurazioni con tempo previsto minore, senza quelle gia' misurate."""
    pred = pred.copy()
    pred[escluse] = np.inf
    idx = np.argpartition(pred, k)[:k]
    return idx[np.argsort(pred[idx])]


def tuning_a_cicli(A, tempi, iniziali, k, budget, risolvi=solve_svd):
    """Auto-tuning a cicli, per piu' campioni iniziali in parallelo.

    Si misurano le configurazioni iniziali; poi, finche' il budget lo consente, si addestra
    il modello su tutte le misure fatte e si misurano le k configurazioni non ancora provate
    con tempo previsto minore. I campioni iniziali avanzano insieme, cosi' le predizioni sono
    un unico prodotto A W (matrice per matrice, molto piu' veloce: esperimento E3).
    Restituisce una lista di vettori: gli indici misurati, nell'ordine, per ogni campione.
    """
    log_t = np.log(tempi)
    misurate = [np.array(s) for s in iniziali]
    while len(misurate[0]) + k <= budget:
        W = np.column_stack([fit_model(A[s], log_t[s], risolvi) for s in misurate])
        pred = A @ W
        misurate = [np.concatenate([s, migliori(pred[:, j], k, s)]) for j, s in enumerate(misurate)]
    return misurate
