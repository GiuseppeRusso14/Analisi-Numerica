"""E1 - Accuratezza dei metodi diretti e condizionamento, sul problema SGEMM.

Quattro parti, tutte con matrici costruite dai dati reali (campione di 20.000 configurazioni):
  1. rango deficiente: M2 con KWG^2 e KWI^2, combinazioni lineari di altre colonne;
  2. modelli M1, M2, M3, grezzi e standardizzati: errore dei tre metodi e R^2 sul test;
  3. origine dell'errore di Cholesky: H e c calcolati con e senza arrotondamenti (M2 standard.);
  4. quasi-dipendenza: le due colonne dipendenti si perturbano con rumore di ampiezza delta.
     Per delta -> 0 si torna al rango deficiente e kappa(A) cresce come 1/delta.

Errore in avanti ||x^ - x*|| / ||x*||, con x* calcolata da reference_solution.
Nella parte 4 x_ref e' fissata (i coefficienti di M2) e si confrontano due termini noti:
  (a) b = A x_ref          residuo nullo:  Cholesky ~ u kappa^2, QR e SVD ~ u kappa;
  (b) b = A x_ref + r      r = residuo vero del modello: anche QR e SVD ~ u kappa^2.

Esecuzione: python -m experiments.e1_condizionamento   (circa un minuto)
Produce results/e1_*.csv e figures/e1_condizionamento.png.
"""

import numpy as np

from experiments.common import plt, save_csv, save_figure
from src.data import build_features, load_sgemm, standardize, target, train_test_split
from src.direct import (CholeskyError, apply_qt, back_sub, cholesky, forward_sub, householder_qr,
                        solve_normal_cholesky, solve_svd)
from src.utils import exact_dot, reference_solution

U = np.finfo(float).eps / 2  # unità di arrotondamento
M_SAMPLE = 20_000
DELTAS = 10.0 ** -np.arange(1, 8.5, 0.5)
METHODS = ("Cholesky", "QR", "SVD")
STYLE = {"Cholesky": ("#257de0", "o"), "QR": ("#f47230", "s"), "SVD": ("#00b894", "^")}


def rel(u, v):
    return np.linalg.norm(u - v) / np.linalg.norm(v)


def solve_all(A, rhs):
    """Risolve con i tre metodi per ogni termine noto in rhs; None se Cholesky fallisce.

    La QR si calcola una volta sola e si riusa per tutti i termini noti.
    """
    n = A.shape[1]
    R, V = householder_qr(A)
    out = []
    for b in rhs:
        try:
            x_chol = solve_normal_cholesky(A, b)
        except CholeskyError:
            x_chol = None
        out.append({"Cholesky": x_chol, "QR": back_sub(R, apply_qt(V, b)[:n]), "SVD": solve_svd(A, b)})
    return out


def rango_deficiente(P, b):
    """Parte 1: M2 con KWG^2 e KWI^2 (116 colonne, rango 114)."""
    rows = []
    A_full, _ = build_features(P, 2, drop_dependent=False)
    A_rid, _ = build_features(P, 2)
    pred_rid = A_rid @ solve_svd(A_rid, b)
    for dati, A in (("grezzi", A_full), ("standardizzati", standardize(A_full)[0])):
        s = np.linalg.svd(A, compute_uv=False)
        rango = int(np.sum(s > max(A.shape) * 2 * U * s[0]))
        for metodo, x in solve_all(A, [b])[0].items():
            rows.append({
                "dati": dati, "metodo": metodo, "colonne": A.shape[1], "rango": rango,
                "esito": "fallito" if x is None else "ok",
                "norma_x": np.nan if x is None else np.linalg.norm(x),
                "diff_predizioni_M2": np.nan if x is None else rel(A @ x, pred_rid)})
    return save_csv(rows, "e1_rango_deficiente")


def modelli_reali(P, b, P_test, b_test):
    """Parte 2: b vero. kappa_col e' il condizionamento dopo aver scalato le colonne a norma 1."""
    rows = []
    for degree in (1, 2, 3):
        A_raw, _ = build_features(P, degree)
        T_raw, _ = build_features(P_test, degree)
        A_std, mu, sigma = standardize(A_raw)
        for dati, A, T in (("grezzi", A_raw, T_raw),
                           ("standardizzati", A_std, standardize(T_raw, mu, sigma)[0])):
            x_star, _ = reference_solution(A, b)
            row = {"modello": f"M{degree}", "dati": dati, "n": A.shape[1],
                   "kappa": np.linalg.cond(A),
                   "kappa_col": np.linalg.cond(A / np.linalg.norm(A, axis=0))}
            xs = solve_all(A, [b])[0]
            for metodo, x in xs.items():
                row[f"err_{metodo}"] = np.nan if x is None else rel(x, x_star)
            for metodo, x in xs.items():
                row[f"R2_{metodo}"] = np.nan if x is None else (
                    1 - np.sum((b_test - T @ x) ** 2) / np.sum((b_test - b_test.mean()) ** 2))
            rows.append(row)
    return save_csv(rows, "e1_modelli")


def origine_errore(P, b):
    """Parte 3: Cholesky con H = A^T A e c = A^T b in doppia precisione oppure esatti."""
    A, _, _ = standardize(build_features(P, 2)[0])
    n = A.shape[1]
    x_star, _ = reference_solution(A, b)
    H, c = A.T @ A, A.T @ b
    H_es = np.empty((n, n))
    for i in range(n):
        for j in range(i + 1):
            H_es[i, j] = H_es[j, i] = exact_dot(A[:, i], A[:, j])
    c_es = np.array([exact_dot(A[:, j], b) for j in range(n)])

    rows = []
    for nome_H, H_, nome_c, c_ in (("doppia", H, "doppia", c), ("doppia", H, "esatto", c_es),
                                   ("esatta", H_es, "doppia", c), ("esatta", H_es, "esatto", c_es)):
        L = cholesky(H_)
        rows.append({"H": nome_H, "c": nome_c, "err_x": rel(back_sub(L.T, forward_sub(L, c_)), x_star)})
    return save_csv(rows, "e1_origine_errore")


def quasi_dipendenza(P, b, seed=0):
    """Parte 4: M2 standardizzato, colonne KWG^2 e KWI^2 perturbate con delta * N(0, 1)."""
    A_full, names = build_features(P, 2, drop_dependent=False)
    A0, _, _ = standardize(A_full)
    dip = [names.index("KWG^2"), names.index("KWI^2")]
    altre = [j for j in range(len(names)) if j not in dip]
    x_ref = np.zeros(len(names))
    x_ref[altre] = solve_svd(A0[:, altre], b)
    W = np.random.default_rng(seed).standard_normal((len(b), 2))

    rows = []
    for delta in DELTAS:
        A = A0.copy()
        A[:, dip] += delta * W
        kappa = np.linalg.cond(A)
        b_a = A @ x_ref
        Q, _ = np.linalg.qr(A)
        r = b - b_a
        for _ in range(2):  # proiezione su range(A)^perp, ripetuta per l'arrotondamento
            r = r - Q @ (Q.T @ r)
        rhs = [b_a, b_a + r]
        for scenario, bb, xs in zip("ab", rhs, solve_all(A, rhs)):
            x_star, corr = reference_solution(A, bb)  # soluzione esatta di (A, bb) come memorizzati
            for metodo, x in xs.items():
                rows.append({
                    "delta": delta, "kappa": kappa, "scenario": scenario, "metodo": metodo,
                    "err_x": np.nan if x is None else rel(x, x_star),
                    "err_predizioni": np.nan if x is None else rel(A @ x, A @ x_star),
                    "corr_riferimento": corr})  # ultima correzione relativa di x_star
    return save_csv(rows, "e1_quasi_dipendenza")


def pendenze(df):
    """Pendenza di log(err_x) in funzione di log(kappa), con i minimi quadrati.

    Solo 10^4 < kappa < 10^8: prima l'errore di QR e' fermo al livello delle somme su m righe,
    dopo l'errore dello scenario (b) si avvicina a 1 e non puo' piu' crescere.
    """
    rows = []
    for (scenario, metodo), g in df[(df.kappa > 1e4) & (df.kappa < 1e8)].groupby(["scenario", "metodo"]):
        g = g.dropna()
        rows.append({"scenario": scenario, "metodo": metodo, "punti": len(g),
                     "pendenza": np.polyfit(np.log10(g.kappa), np.log10(g.err_x), 1)[0]})
    return save_csv(rows, "e1_pendenze")


def figura(df):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True)
    titoli = {"a": "(a) residuo nullo", "b": "(b) residuo vero del modello"}
    k = np.array([df.kappa.min(), df.kappa.max()])
    for ax, sc in zip(axes, "ab"):
        d = df[df.scenario == sc]
        for esp, tratto in ((1, ":"), (2, "--")):
            ax.loglog(k, U * k**esp, tratto, color="#8a8984", lw=1.2,
                      label=r"$u\,\kappa$" if esp == 1 else r"$u\,\kappa^2$")
        for metodo in METHODS:
            colore, segno = STYLE[metodo]
            g = d[d.metodo == metodo]
            ax.loglog(g.kappa, g.err_x, marker=segno, color=colore, mec="white", mew=0.8, label=metodo)
        falliti = d[(d.metodo == "Cholesky") & d.err_x.isna()]
        ax.loglog(falliti.kappa, np.full(len(falliti), 3.0), "x", color=STYLE["Cholesky"][0],
                  mew=1.8, label="Cholesky fallito")
        ax.set(title=titoli[sc], xlabel=r"$\kappa(A)$", ylim=(1e-16, 20))
    axes[0].set_ylabel(r"errore relativo $\|\hat x - x^*\| / \|x^*\|$")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save_figure(fig, "e1_condizionamento")


def main():
    P, runs = load_sgemm()
    b = target(runs)
    itr, ite = train_test_split(len(b))
    itr = itr[:M_SAMPLE]
    fmt = {"index": False, "float_format": lambda v: f"{v:.3g}"}

    print("E1.1 rango deficiente\n" + rango_deficiente(P[itr], b[itr]).to_string(**fmt))
    print("\nE1.2 modelli reali\n" + modelli_reali(P[itr], b[itr], P[ite], b[ite]).to_string(**fmt))
    print("\nE1.3 origine dell'errore di Cholesky\n" + origine_errore(P[itr], b[itr]).to_string(**fmt))
    df = quasi_dipendenza(P[itr], b[itr])
    tab = df.pivot(index="kappa", columns=["scenario", "metodo"], values="err_x")
    print("\nE1.4 quasi-dipendenza: errore su x\n" + tab.to_string(float_format=lambda v: f"{v:.1e}"))
    tab = df[df.scenario == "a"].pivot(index="kappa", columns="metodo", values="err_predizioni")
    print("\nerrore sulle predizioni Ax, scenario (a)\n" + tab.to_string(float_format=lambda v: f"{v:.1e}"))
    print(f"\nultima correzione del riferimento, massimo: {df.corr_riferimento.max():.1e}")
    print("\npendenze (10^4 < kappa < 10^8)\n" + pendenze(df).to_string(**fmt))
    figura(df)


if __name__ == "__main__":
    main()
