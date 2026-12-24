"""Genera le tabelle LaTeX della relazione dai CSV in results/ (nessun numero copiato a mano).

Esecuzione, dopo gli esperimenti: python -m relazione.tabelle
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_sgemm

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tabelle"


def sci(v, cifre=1):
    """Notazione scientifica italiana: 4.5e5 -> 4{,}5\\cdot10^{5}."""
    if pd.isna(v):
        return "fallito"
    if 0.1 <= v < 100:
        return dec(v, 2)
    m, e = f"{v:.{cifre}e}".split("e")
    return f"${m.replace('.', '{,}')}\\cdot10^{{{int(e)}}}$"


def dec(v, cifre):
    return f"${v:.{cifre}f}$".replace(".", "{,}")


def kappa(v):
    return dec(v, 1) if v < 1e3 else sci(v)


def scrivi(nome, colonne, testata, righe):
    corpo = "\n".join(" & ".join(r) + r" \\" for r in righe)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{nome}.tex").write_text(
        f"\\begin{{tabular}}{{{colonne}}}\n\\toprule\n{' & '.join(testata)} \\\\\n\\midrule\n"
        f"{corpo}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


def dataset():
    _, runs = load_sgemm()
    t = runs.mean(axis=1)
    q = (t.min(), np.median(t), t.max())
    scrivi("dataset", "lr", ["Grandezza", "Valore"], [
        ["configurazioni valide", f"${len(t):,}$".replace(",", r"\,")],
        ["tempo minimo", dec(q[0], 1) + " ms"],
        ["tempo mediano", dec(q[1], 1) + " ms"],
        ["tempo massimo", dec(q[2], 0) + " ms"],
        ["mediana / minimo", dec(q[1] / q[0], 1)],
        ["massimo / minimo", dec(q[2] / q[0], 0)],
        ["deviazione standard relativa media tra le 4 misure",
         dec(100 * (runs.std(axis=1) / t).mean(), 2) + r"\,\%"]])


def e1():
    d = pd.read_csv(ROOT / "results/e1_rango_deficiente.csv")
    scrivi("e1_rango", "llcc", ["Dati", "Metodo", r"$\|\hat x\|$", "Differenza predizioni"],
           [[r.dati, r.metodo, sci(r.norma_x), "--" if pd.isna(r.norma_x) else sci(r.diff_predizioni_M2)]
            for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e1_modelli.csv")
    scrivi("e1_modelli", "llrcccccc",
           ["Modello", "Dati", "$n$", r"$\kappa(A)$", r"$\kappa_{\mathrm{col}}$",
            "Cholesky", "QR", "SVD", "$R^2$"],
           [[r.modello, r.dati, str(r.n), kappa(r.kappa), kappa(r.kappa_col), sci(r.err_Cholesky),
             sci(r.err_QR), sci(r.err_SVD), dec(r.R2_SVD, 3)] for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e1_origine_errore.csv")
    scrivi("e1_origine", "llc", ["$H$", "$c$", r"$\|\hat x-x^*\|/\|x^*\|$"],
           [[("esatta" if r.H == "esatta" else "doppia precisione"),
             ("esatto" if r.c == "esatto" else "doppia precisione"), sci(r.err_x)] for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e1_pendenze.csv").pivot(
        index="metodo", columns="scenario", values="pendenza")
    teoria = {"Cholesky": ("2", "2"), "QR": ("1", "2"), "SVD": ("1", "2")}
    scrivi("e1_pendenze", "lcccc",
           ["Metodo", "(a) misurata", "(a) teorica", "(b) misurata", "(b) teorica"],
           [[m, dec(d.a[m], 2), a, dec(d.b[m], 2), b] for m, (a, b) in teoria.items()])


def intero(v):
    return "--" if pd.isna(v) else f"${int(v):,}$".replace(",", r"\,")


def e2():
    d = pd.read_csv(ROOT / "results/e2_autovalori.csv")
    scrivi("e2_autovalori", "lcccccc",
           ["Dati", r"$\lambda_{\max}$", "it.", r"$\lambda_{\min}$", "it.",
            r"Gershgorin$/\lambda_{\max}$", r"$\kappa(H)$"],
           [[r.dati, sci(r.lambda_max), intero(r.it_potenze), sci(r.lambda_min),
             intero(r.it_potenze_inverse), dec(r.gershgorin_sup / r.lambda_max, 2), sci(r.kappa_H)]
            for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e2_metodi.csv")
    righe = [[r.dati, r.metodo, intero(r.iterazioni) if r.convergenza else f"$>{r.iterazioni}$",
              sci(r.grad_rel), sci(r.err_rel)] for r in d.itertuples()]
    for i, r in enumerate(righe):
        if i % 5:
            r[0] = ""
        elif i:
            r[0] = r"\addlinespace " + r[0]
    scrivi("e2_metodi", "llrcc", ["Dati", "Metodo", "Iterazioni",
           r"$\|\nabla f\|/\|\nabla f(x^{(0)})\|$", r"$\|e\|/\|e^{(0)}\|$"], righe)

    d = pd.read_csv(ROOT / "results/e2_ordine.csv").dropna()
    scrivi("e2_ordine", "lccc", ["Metodo", "$p$ misurato", "$C$ misurata", "$C$ teorica"],
           [[r.metodo, dec(r.p, 3), dec(r.C_per_passo, 5), dec(r.C_teorica, 5)] for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e2_passo_bfgs.csv")
    scrivi("e2_passo_bfgs", "llrc", ["$H_0$", r"Passo $\alpha_k$", "Iterazioni", r"$\|e\|/\|e^{(0)}\|$"],
           [["$I$" if r.H0 == "I" else r"$\lambda_{\max}I$", r.passo,
             intero(r.iterazioni) if r.converge else "diverge", sci(r.err_rel) if r.converge else "--"]
            for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e2_adam.csv")
    scrivi("e2_adam", "cccc", [r"$\eta$", "Mini-batch", r"Plateau di $\|e\|/\|e^{(0)}\|$",
                               "Epoche per arrivarci"],
           [[f"$10^{{{round(np.log10(r.eta))}}}$", str(r.batch), sci(r.plateau_err),
             str(r.epoche_al_plateau)] for r in d.itertuples()])


def secondi(v):
    return dec(v, 2) + " s" if v >= 0.1 else dec(1e3 * v, 1) + " ms"


def e3():
    d = pd.read_csv(ROOT / "results/e3_velocita.csv")
    scrivi("e3_velocita", "lcrrr", ["Metodo", "Flop teorici", "Tempo", "Gflop/s", "Iterazioni di CG equivalenti"],
           [[r.metodo, sci(r.flop), secondi(r.tempo_s), dec(r.Gflop_s, 1),
             dec(r.iterazioni_CG_equivalenti, 1)] for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e3_convergenza.csv")
    scrivi("e3_convergenza", "lrrr", ["Metodo", "Iterazioni", "Tempo", "Tempo / Cholesky"],
           [[r.metodo, intero(r.iterazioni), secondi(r.tempo_s), intero(round(r.rispetto_a_cholesky))]
            for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e3_pendenze.csv")
    scrivi("e3_pendenze", "lcccc", ["Metodo", "in $m$", "teorica", "in $n$", "teorica"],
           [[r.metodo, dec(r.in_m, 2), str(r.teoria_m), dec(r.in_n, 2), str(r.teoria_n)]
            for r in d.itertuples()])


def perc(v, cifre=0):
    return dec(100 * v, cifre) + r"\,\%"


def e4():
    d = pd.read_csv(ROOT / "results/e4_colpo_solo.csv")
    scrivi("e4_colpo_solo", "rrccccc",
           ["Training", "Benchmark", "$R^2$", "Migliore dei 10", "Migliore dei 100",
            "Con il modello", "Ricerca casuale"],
           [[perc(r.frazione, 1), intero(r.benchmark), dec(r.R2, 3), dec(r.top10, 2), dec(r.top100, 2),
             dec(r.migliore_con_modello, 2), dec(r.migliore_casuale, 2)] for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e4_cicli.csv")
    scrivi("e4_cicli", "rrccccrr",
           ["Benchmark", "Spazio", "Modello", "Casuale", "Ottimo, modello", "Ottimo, casuale",
            "Tempo, modello", "Tempo, casuale"],
           [[intero(r.benchmark), perc(r.frazione_spazio, 2), dec(r.mediana, 2), dec(r.casuale_mediana, 2),
             perc(r.ottimo_trovato), perc(r.casuale_ottimo_trovato, 1), dec(r.minuti, 1) + " min",
             dec(r.casuale_minuti, 1) + " min"] for r in d.itertuples()])

    d = pd.read_csv(ROOT / "results/e4_parametri.csv")
    righe = []
    for nome in ("MWG", "NWG"):
        g = d[d.parametro == nome].sort_values("valore")
        righe.append([nome, "tempo medio (ms)"] + [dec(v, 0) for v in g.tempo_medio])
        righe.append(["", "tra le 100 più veloci"] + [str(v) for v in g.tra_le_migliori])
    scrivi("e4_parametri", "llrrrr", ["Parametro", "", "16", "32", "64", "128"], righe)

    d = pd.read_csv(ROOT / "results/e4_cicli_cg.csv")
    scrivi("e4_cicli_cg", "lcccc", ["Metodo", "1° quartile", "Mediana", "3° quartile", "Ottimo trovato"],
           [[r.metodo, dec(r.q25, 2), dec(r.mediana, 2), dec(r.q75, 2), perc(r.ottimo_trovato)]
            for r in d.itertuples()])


if __name__ == "__main__":
    dataset()
    e1()
    e2()
    e3()
    e4()
    print("tabelle scritte in", OUT.relative_to(ROOT))
