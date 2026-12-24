"""Figure delle slide: stessi dati della relazione, un solo grafico per slide e caratteri grandi.

Esecuzione, dopo gli esperimenti: python -m presentazione.figure   (mezzo minuto)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common import RESULTS, plt
from experiments.e1_condizionamento import STYLE, U
from experiments.e4_autotuning import BUDGET, INIZIALI, PER_CICLO, campioni, casuale, curve
from src.data import build_features, load_sgemm, standardize, target, train_test_split
from src.eigen import inverse_power_method, power_method
from src.iterative import adam, bfgs, conjugate_gradient, richardson, steepest_descent
from src.tuning import tuning_a_cicli
from src.utils import reference_solution

OUT = Path(__file__).resolve().parent / "figure"
BLU, ARANCIO, ACQUA, GIALLO, MAGENTA, GRIGIO = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#666666")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8.5, "lines.markersize": 5})


def salva(fig, nome):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{nome}.png", dpi=300)
    plt.close(fig)


def pendenze():
    df = pd.read_csv(RESULTS / "e1_quasi_dipendenza.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.55), sharey=True)
    k = np.array([df.kappa.min(), df.kappa.max()])
    for ax, sc, titolo in zip(axes, "ab", ("residuo nullo", "residuo vero")):
        d = df[df.scenario == sc]
        ax.loglog(k, U * k, ":", color=GRIGIO, lw=1.2, label=r"$u\,\kappa$")
        ax.loglog(k, U * k**2, "--", color=GRIGIO, lw=1.2, label=r"$u\,\kappa^2$")
        for metodo, (colore, segno) in STYLE.items():
            g = d[d.metodo == metodo]
            ax.loglog(g.kappa, g.err_x, marker=segno, color=colore, mec="white", mew=0.6, label=metodo)
        f = d[(d.metodo == "Cholesky") & d.err_x.isna()]
        ax.loglog(f.kappa, np.full(len(f), 3.0), "x", color=STYLE["Cholesky"][0], mew=1.6, label="fallito")
        ax.set(title=titolo, xlabel=r"$\kappa(A)$", ylim=(1e-16, 30), yticks=[1e-15, 1e-10, 1e-5, 1])
    axes[0].set_ylabel("errore su x")
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    salva(fig, "pendenze")


def convergenza(P, runs):
    itr, _ = train_test_split(len(runs))
    itr = itr[:20_000]
    A, b = standardize(build_features(P[itr], 2)[0])[0], target(runs[itr])
    x_star, _ = reference_solution(A, b)
    H = A.T @ A
    alpha = 2 / (power_method(H)[0] + inverse_power_method(H)[0])
    kw = {"maxit": 150, "x_star": x_star}
    storie = (("Richardson", BLU, {}, richardson(A, b, alpha, **kw)),
              ("steepest descent", ARANCIO, {}, steepest_descent(A, b, **kw)),
              ("CG", ACQUA, {"lw": 3.2}, conjugate_gradient(A, b, **kw)),
              ("BFGS", GIALLO, {}, bfgs(A, b, **kw)),
              ("ADAM (epoche)", MAGENTA, {"lw": 1.2}, adam(A, b, eta=1e-2, tol=0, epochs=150, x_star=x_star)))
    fig, ax = plt.subplots(figsize=(3.9, 2.6))
    for nome, colore, stile, (_, h) in storie:
        ax.semilogy(np.array(h["err_H"]) / h["err_H"][0], color=colore, label=nome, **stile)
    ax.set(xlabel="iterazione", ylabel="errore relativo (norma H)", xlim=(0, 150), ylim=(1e-8, 2))
    ax.legend(loc="center left", bbox_to_anchor=(0.98, 0.5), handlelength=1.4)
    salva(fig, "convergenza")


def autotuning(P, runs):
    tempi = runs.mean(axis=1)
    ordinati = np.sort(tempi)
    A, _ = build_features(P, 2)
    c = curve(tuning_a_cicli(A, tempi, campioni(len(tempi), INIZIALI), PER_CICLO, BUDGET), tempi, ordinati[0])
    B = np.arange(20, BUDGET + 1, 20)
    q = (0.25, 0.5, 0.75)
    caso = np.array([[casuale(ordinati, k, p) for k in B] for p in q]) / ordinati[0]
    fig, ax = plt.subplots(figsize=(3.7, 2.7))
    for y, colore, nome, pos in ((np.quantile(c[:, B - 1], q, axis=0), BLU, "modello a cicli", (900, 1.035)),
                                 (caso, ARANCIO, "ricerca casuale", (900, 1.34))):
        ax.fill_between(B, y[0], y[2], color=colore, alpha=0.15, lw=0)
        ax.plot(B, y[1], color=colore, lw=2.2)
        ax.text(*pos, nome, fontsize=9)
    ax.axvline(INIZIALI, color=GRIGIO, ls="--", lw=1)
    ax.text(INIZIALI + 25, 1.72, "inizio dei cicli", fontsize=8.5, color=GRIGIO)
    ax.set(xlabel="benchmark eseguiti (su 241.600)", ylabel="miglior tempo / ottimo",
           xlim=(0, BUDGET), ylim=(0.98, 1.8))
    salva(fig, "autotuning")


if __name__ == "__main__":
    P, runs = load_sgemm()
    pendenze()
    convergenza(P, runs)
    autotuning(P, runs)
    print("figure scritte in presentazione/figure")
