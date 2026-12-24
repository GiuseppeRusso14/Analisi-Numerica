"""E4 - Applicazione: auto-tuning guidato dal modello M2 (tutte le 241.600 configurazioni).

Il costo e' il numero di benchmark, il risultato e' il rapporto (miglior tempo trovato) / (ottimo).
Riferimento a parita' di benchmark: la ricerca casuale, di cui si calcola la distribuzione esatta.
  1. in un colpo solo: training su una frazione f casuale, benchmark delle top-k previste;
  2. a cicli: 250 misure casuali, poi 50 alla volta scelte dal modello, riaddestrato ogni volta;
  3. quanta accuratezza numerica serve: CG, steepest descent e ADAM fermati dopo k iterazioni;
  4. cosa distingue le configurazioni migliori, e perche' servono le interazioni (M1 contro M2).

Esecuzione: python -m experiments.e4_autotuning   (circa un minuto)
Produce results/e4_*.csv e figures/e4_autotuning.png.
"""

import numpy as np
from scipy.special import gammaln
from scipy.stats import rankdata

from experiments.common import plt, save_csv, save_figure
from src.data import PARAMS, build_features, load_sgemm
from src.direct import solve_svd
from src.iterative import adam, conjugate_gradient, steepest_descent
from src.tuning import fit_model, migliori, tuning_a_cicli

RIPETIZIONI = 30            # campioni iniziali diversi (semi 0, ..., 29)
INIZIALI, PER_CICLO, BUDGET = 250, 50, 1_500
CONTROLLI = (250, 500, 750, 1_000, 1_500)


def campioni(N, n, ripetizioni=RIPETIZIONI):
    return [np.random.default_rng(s).permutation(N)[:n] for s in range(ripetizioni)]


def casuale(ordinati, B, q):
    """Quantile q del miglior tempo tra B configurazioni scelte a caso senza ripetizioni.

    P(rango del migliore > r) = C(N - r, B) / C(N, B).
    """
    N = len(ordinati)
    r = np.arange(1, min(N - B, 200_000) + 1)
    log_p = (gammaln(N - r + 1) - gammaln(N - r - B + 1)) - (gammaln(N + 1) - gammaln(N - B + 1))
    return ordinati[min(np.searchsorted(-np.exp(log_p), -(1 - q)), len(r) - 1)]


def colpo_solo(A, tempi, ordinati):
    """Parte 1: mediane su 10 campioni."""
    N, ottimo, rows = len(tempi), ordinati[0], []
    for f in (0.005, 0.01, 0.05, 0.20, 0.80):
        n, prove = int(round(f * N)), []
        for tr in campioni(N, n, 10):
            pred = A @ fit_model(A[tr], np.log(tempi[tr]))
            fuori = np.ones(N, dtype=bool)
            fuori[tr] = False
            y = np.log(tempi[fuori])
            top = tempi[migliori(pred, 100, tr)]
            prove.append([1 - np.sum((y - pred[fuori]) ** 2) / np.sum((y - y.mean()) ** 2),
                          top[0] / ottimo, top[:10].min() / ottimo, top.min() / ottimo,
                          np.median(top) / ottimo, min(top.min(), tempi[tr].min()) / ottimo])
        med = np.median(prove, axis=0)
        rows.append({"frazione": f, "benchmark": n + 100, "R2": med[0], "top1": med[1], "top10": med[2],
                     "top100": med[3], "mediana_top100": med[4], "migliore_con_modello": med[5],
                     "migliore_casuale": casuale(ordinati, n + 100, 0.5) / ottimo})
    return save_csv(rows, "e4_colpo_solo")


def curve(misurate, tempi, ottimo):
    """Miglior rapporto trovato dopo ogni benchmark: una riga per campione."""
    return np.array([np.minimum.accumulate(tempi[s]) / ottimo for s in misurate])


def a_cicli(A, tempi, ordinati):
    """Parte 2: configurazione principale e sensibilita' a misure iniziali e dimensione del ciclo."""
    N, ottimo = len(tempi), ordinati[0]
    rows, sens = [], []
    for n0, k in ((INIZIALI, PER_CICLO), (250, 25), (500, 50)):
        misurate = tuning_a_cicli(A, tempi, campioni(N, n0), k, BUDGET)
        c = curve(misurate, tempi, ottimo)
        sens.append({"iniziali": n0, "per_ciclo": k, "mediana_1000": np.median(c[:, 999]),
                     "ottimo_trovato_1000": np.mean(c[:, 999] == 1),
                     "mediana_1500": np.median(c[:, -1]), "ottimo_trovato_1500": np.mean(c[:, -1] == 1)})
        if (n0, k) == (INIZIALI, PER_CICLO):
            principale = c
            for B in CONTROLLI:
                q = np.quantile(c[:, B - 1], [0.25, 0.5, 0.75])
                costo = np.median([4 * tempi[s[:B]].sum() for s in misurate]) / 60_000
                rows.append({"benchmark": B, "frazione_spazio": B / N, "q25": q[0], "mediana": q[1],
                             "q75": q[2], "ottimo_trovato": np.mean(c[:, B - 1] == 1),
                             "casuale_mediana": casuale(ordinati, B, 0.5) / ottimo,
                             "casuale_ottimo_trovato": B / N, "minuti": costo,
                             "casuale_minuti": 4 * B * tempi.mean() / 60_000})
    return save_csv(rows, "e4_cicli"), save_csv(sens, "e4_sensibilita"), principale


def accuratezza(A, tempi, ordinati):
    """Parte 3: ordinamento previsto e tuning a cicli con la soluzione approssimata."""
    N = len(tempi)
    metodi = {
        "CG": lambda k: lambda M, b: conjugate_gradient(M, b, tol=0, maxit=k)[0],
        "Steepest descent": lambda k: lambda M, b: steepest_descent(M, b, tol=0, maxit=k)[0],
        "ADAM": lambda k: lambda M, b: adam(M, b, eta=1e-2, tol=0, epochs=k)[0],
    }
    prove = [tr for tr in campioni(N, 2_416, 5)]  # training: 1% delle configurazioni
    ranghi = rankdata(tempi)

    def spearman(risolvi):
        W = np.column_stack([fit_model(A[tr], np.log(tempi[tr]), risolvi) for tr in prove])
        pred = A @ W
        return np.median([np.corrcoef(rankdata(p), ranghi)[0, 1] for p in pred.T])

    esatta = spearman(solve_svd)
    rows = [{"metodo": "SVD (esatta)", "iterazioni": 0, "spearman": esatta}]
    rows += [{"metodo": nome, "iterazioni": k, "spearman": spearman(crea(k))}
             for nome, crea in metodi.items() for k in (1, 2, 5, 10, 20, 50, 100)]
    ordinamento = save_csv(rows, "e4_ordinamento")

    rows = []
    for nome, risolvi in [(f"CG, {k} iterazioni", metodi["CG"](k)) for k in (5, 10, 20, 50)] + [
            ("SVD (esatta)", solve_svd)]:
        c = curve(tuning_a_cicli(A, tempi, campioni(N, INIZIALI), PER_CICLO, 1_000, risolvi),
                  tempi, ordinati[0])
        q = np.quantile(c[:, -1], [0.25, 0.5, 0.75])
        rows.append({"metodo": nome, "q25": q[0], "mediana": q[1], "q75": q[2],
                     "ottimo_trovato": np.mean(c[:, -1] == 1)})
    return ordinamento, save_csv(rows, "e4_cicli_cg")


def parametri(P, tempi, quante=100):
    """Parte 4: per ogni valore di ogni parametro, media geometrica dei tempi e presenze tra
    le `quante` configurazioni piu' veloci."""
    log_t = np.log(tempi)
    ordine = np.argsort(tempi)
    rows = []
    for j, nome in enumerate(PARAMS):
        for v in np.unique(P[:, j]):
            sel = P[:, j] == v
            rows.append({"parametro": nome, "valore": int(v), "ottimo": bool(P[ordine[0], j] == v),
                         "tempo_medio": np.exp(log_t[sel].mean()),
                         "tra_le_migliori": int(np.sum(P[ordine[:quante], j] == v))})
    return save_csv(rows, "e4_parametri")


def interazioni(P, A2, tempi, ordinati):
    """Le 100 configurazioni proposte da M1 (senza interazioni) e da M2, training 1%."""
    rows = []
    for nome, A in (("M1", build_features(P, 1)[0]), ("M2", A2)):
        top = [tempi[migliori(A @ fit_model(A[tr], np.log(tempi[tr])), 100, tr)]
               for tr in campioni(len(tempi), 2_416, 10)]
        rows.append({"modello": nome, "migliore_dei_100": np.median([t.min() for t in top]) / ordinati[0],
                     "mediana_dei_100": np.median([np.median(t) for t in top]) / ordinati[0]})
    return save_csv(rows, "e4_interazioni")


def figura(c, ordinati, ordinamento):
    fig, (sx, dx) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    B = np.arange(10, c.shape[1] + 1, 10)
    quartili = (0.25, 0.5, 0.75)
    for q, colore, nome in (
            (np.quantile(c[:, B - 1], quartili, axis=0), "#257de0", "modello, a cicli"),
            (np.array([[casuale(ordinati, k, p) for k in B] for p in quartili]) / ordinati[0],
             "#f47230", "ricerca casuale")):
        sx.fill_between(B, q[0], q[2], color=colore, alpha=0.15, lw=0)
        sx.plot(B, q[1], color=colore, label=f"{nome} (mediana e quartili)")
    sx.axvline(INIZIALI, color="#666666", ls="--", lw=1.2)
    sx.text(INIZIALI + 15, 1.93, "inizio dei cicli", fontsize=8, color="#666666")
    sx.set(title="Miglior tempo trovato / ottimo", xlabel="benchmark eseguiti (su 241.600)",
           ylabel="rapporto con l'ottimo", ylim=(0.98, 2.0), xlim=(0, B[-1]))
    sx.legend(fontsize=8)
    for (nome, d), (colore, segno) in zip(
            ordinamento[ordinamento.iterazioni > 0].groupby("metodo", sort=False),
            (("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"))):
        dx.semilogx(d.iterazioni, d.spearman, marker=segno, color=colore, mec="white", mew=0.8, label=nome)
    dx.axhline(ordinamento.spearman[0], color="#666666", ls="--", lw=1.2, label="soluzione esatta")
    dx.set(title="Qualità dell'ordinamento previsto", xlabel="iterazioni (epoche per ADAM)",
           ylabel="correlazione di Spearman con i tempi veri")
    dx.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "e4_autotuning")


def main():
    P, runs = load_sgemm()
    tempi = runs.mean(axis=1)
    ordinati = np.sort(tempi)
    A, _ = build_features(P, 2)
    fmt = {"index": False, "float_format": lambda v: f"{v:.4g}"}
    print(f"ottimo {ordinati[0]:.2f} ms, mediana {np.median(tempi):.2f} ms, entro il 10% dell'ottimo: "
          f"{np.sum(tempi <= 1.1 * ordinati[0])} configurazioni")
    print(f"tuning esaustivo: {4 * tempi.sum() / 3.6e6:.1f} ore di sola esecuzione (4 misure)")
    print("\nE4.1 in un colpo solo\n" + colpo_solo(A, tempi, ordinati).to_string(**fmt))
    cicli, sens, c = a_cicli(A, tempi, ordinati)
    print("\nE4.2 a cicli\n" + cicli.to_string(**fmt) + "\n\nsensibilita'\n" + sens.to_string(**fmt))
    ordinamento, cg = accuratezza(A, tempi, ordinati)
    tab = ordinamento[ordinamento.iterazioni > 0].pivot(index="iterazioni", columns="metodo", values="spearman")
    print(f"\nE4.3 Spearman (soluzione esatta: {ordinamento.spearman[0]:.4f})\n{tab.round(4)}")
    print("\ntuning a cicli con CG, 1000 benchmark\n" + cg.to_string(**fmt))
    print("\nE4.4 parametri\n" + parametri(P, tempi).to_string(**fmt))
    print("\nproposte di M1 e M2\n" + interazioni(P, A, tempi, ordinati).to_string(**fmt))
    figura(c, ordinati, ordinamento)


if __name__ == "__main__":
    main()
