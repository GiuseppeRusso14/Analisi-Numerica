"""E3 - Costo computazionale dei metodi diretti e iterativi (problema SGEMM, dati standardizzati).

  1. tempo al variare di m, con n = 114 (modello M2);
  2. tempo al variare di n, con m = 20.000 (prime n colonne del modello M3);
  3. flop teorici e velocita' effettiva sul training completo di M2;
  4. tutti i metodi fino a ||grad f|| <= 1e-8 ||grad f(x0)||, con m = 20.000 e n = 114.
Ogni tempo e' il minimo su piu' ripetizioni: il minimo e' la misura meno disturbata dagli altri
processi. I tempi dipendono dal computer, le pendenze e i flop no.

Esecuzione: python -m experiments.e3_costo   (meno di un minuto, senza altri programmi pesanti)
Produce results/e3_*.csv e figures/e3_costo.png.
"""

from time import perf_counter

import numpy as np

from experiments.common import plt, save_csv, save_figure
from src.data import build_features, load_sgemm, standardize, target, train_test_split
from src.direct import solve_normal_cholesky, solve_qr, solve_svd
from src.eigen import inverse_power_method, power_method
from src.iterative import bfgs, conjugate_gradient, richardson, steepest_descent

TOL = 1e-8
M_SAMPLE = 20_000
VALORI_M = (1_000, 3_000, 10_000, 30_000, 100_000, None)  # None: tutto il training
VALORI_N = (15, 30, 60, 114, 240, 478)
IT_CG = 20  # iterazioni su cui si misura il tempo di una iterazione di CG
STYLE = {"Cholesky": ("#257de0", "o"), "QR": ("#f47230", "s"), "SVD": ("#00b894", "^"),
         "CG (una iterazione)": ("#f2a600", "D")}


def tempo(f, durata=0.4, max_rip=30):
    """Tempo minimo di f() su piu' ripetizioni (almeno 1, fino a circa `durata` secondi)."""
    tempi = []
    while not tempi or (sum(tempi) < durata and len(tempi) < max_rip):
        t0 = perf_counter()
        f()
        tempi.append(perf_counter() - t0)
    return min(tempi)


def tempi_base(A, b):
    """Tempo dei tre metodi diretti e di una iterazione di CG."""
    return {"Cholesky": tempo(lambda: solve_normal_cholesky(A, b)),
            "QR": tempo(lambda: solve_qr(A, b)),
            "SVD": tempo(lambda: solve_svd(A, b)),
            "CG (una iterazione)": tempo(lambda: conjugate_gradient(A, b, tol=0, maxit=IT_CG)) / IT_CG}


def flop(metodo, m, n):
    """Flop teorici. SVD: forma ridotta con U e V, passando dalla QR (Golub-Van Loan)."""
    return {"Cholesky": m * n**2 + n**3 / 3 + 2 * n**2,
            "QR": 2 * m * n**2 - 2 * n**3 / 3,
            "SVD": 6 * m * n**2 + 20 * n**3,
            "CG (una iterazione)": 4 * m * n}[metodo]


def scansione(A, b, coppie):
    rows = []
    for m, n in coppie:
        # copia contigua: le prime n colonne di A sarebbero una vista con passo in memoria
        M = np.ascontiguousarray(A[:m, :n])
        for metodo, t in tempi_base(M, b[:m]).items():
            rows.append({"m": m, "n": n, "metodo": metodo, "tempo_s": t, "flop": flop(metodo, m, n),
                         "Gflop_s": flop(metodo, m, n) / t / 1e9})
    return rows


def pendenza(d, var):
    """Pendenza di log(tempo) in funzione di log(var), sulla meta' superiore dei valori."""
    d = d.sort_values(var).tail(3)
    return np.polyfit(np.log(d[var]), np.log(d.tempo_s), 1)[0]


def pendenze(dm, dn):
    return save_csv([{"metodo": k, "in_m": pendenza(dm[dm.metodo == k], "m"),
                      "in_n": pendenza(dn[dn.metodo == k], "n"),
                      "teoria_m": 1, "teoria_n": 1 if k.startswith("CG") else 2} for k in STYLE],
                    "e3_pendenze")


def velocita(dm, A):
    """Flop e Gflop/s sul training completo; la QR di LAPACK misura il peso del ciclo Python."""
    rows = dm[dm.m == len(A)].to_dict("records")
    t = tempo(lambda: np.linalg.qr(A, mode="r"))
    f = flop("QR", *A.shape)
    rows.insert(2, {"m": len(A), "n": A.shape[1], "metodo": "QR (LAPACK, solo R)", "tempo_s": t,
                    "flop": f, "Gflop_s": f / t / 1e9})
    t_cg = rows[-1]["tempo_s"]
    for r in rows:
        r["iterazioni_CG_equivalenti"] = r["tempo_s"] / t_cg
    return save_csv(rows, "e3_velocita")


def fino_a_convergenza(A, b):
    """Tempo totale di ogni metodo; Richardson comprende la stima degli autovalori."""
    def rich():
        H = A.T @ A
        lmax, _, _ = power_method(H)
        lmin, _, _ = inverse_power_method(H)
        return richardson(A, b, 2 / (lmax + lmin), tol=TOL, maxit=30_000)

    rows = [{"metodo": k, "iterazioni": np.nan, "tempo_s": tempo(lambda: f(A, b))}
            for k, f in (("Cholesky", solve_normal_cholesky), ("QR", solve_qr), ("SVD", solve_svd))]
    for k, f in (("CG", lambda: conjugate_gradient(A, b, tol=TOL)), ("BFGS", lambda: bfgs(A, b, tol=TOL)),
                 ("Steepest descent", lambda: steepest_descent(A, b, tol=TOL, maxit=30_000)),
                 ("Richardson, passo ottimo", rich)):
        rows.append({"metodo": k, "iterazioni": len(f()[1]["f"]) - 1, "tempo_s": tempo(f)}
                    if k in ("CG", "BFGS") else una_volta(k, f))
    for r in rows:
        r["rispetto_a_cholesky"] = r["tempo_s"] / rows[0]["tempo_s"]
    return save_csv(rows, "e3_convergenza")


def una_volta(nome, f):
    """Metodi lenti (migliaia di iterazioni): una sola esecuzione, gia' una media su tanti passi."""
    t0 = perf_counter()
    _, h = f()
    return {"metodo": nome, "iterazioni": len(h["f"]) - 1, "tempo_s": perf_counter() - t0}


def figura(dm, dn):
    fig, (sx, dx) = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for ax, d, var, fisso in ((sx, dm, "m", "n = 114"), (dx, dn, "n", "m = 20.000")):
        for metodo, (colore, segno) in STYLE.items():
            g = d[d.metodo == metodo]
            ax.loglog(g[var], g.tempo_s, marker=segno, color=colore, mec="white", mew=0.8, label=metodo)
        x = np.array([d[var].min(), d[var].max()], dtype=float)
        rif = d[(d.metodo == "QR") & (d[var] == d[var].max())].tempo_s.iloc[0] * 3
        esp = 1 if var == "m" else 2
        ax.loglog(x, rif * (x / x[1]) ** esp, "--", color="#666666", lw=1.3,
                  label=rf"pendenza {esp}")
        ax.set(xlabel=f"{var}  ({fisso})", ylabel="tempo (s)")
        ax.legend(fontsize=8)
    dx.set_xticks(VALORI_N, [str(n) for n in VALORI_N])
    dx.set_xticks([], minor=True)
    sx.set_title("Tempo al variare delle righe")
    dx.set_title("Tempo al variare delle colonne")
    fig.tight_layout()
    save_figure(fig, "e3_costo")


def main():
    P, runs = load_sgemm()
    itr, _ = train_test_split(len(runs))
    b = target(runs)[itr]
    fmt = {"index": False, "float_format": lambda v: f"{v:.4g}"}

    A = standardize(build_features(P[itr], 2)[0])[0]
    tempi_base(A[:1_000], b[:1_000])  # riscaldamento: la prima chiamata alle librerie e' piu' lenta
    dm = save_csv(scansione(A, b, [(m or len(b), A.shape[1]) for m in VALORI_M]), "e3_tempi_m")
    vel = velocita(dm, A)
    del A
    # stesso problema di E2: standardizzazione calcolata sul campione
    A2 = standardize(build_features(P[itr[:M_SAMPLE]], 2)[0])[0]
    conv = fino_a_convergenza(A2, b[:M_SAMPLE])
    A3 = standardize(build_features(P[itr[:M_SAMPLE]], 3)[0])[0]
    dn = save_csv(scansione(A3, b, [(M_SAMPLE, n) for n in VALORI_N]), "e3_tempi_n")

    for titolo, d, var in (("E3.1 tempo (s) al variare di m", dm, "m"), ("E3.2 tempo (s) al variare di n", dn, "n")):
        print(titolo + "\n" + d.pivot(index=var, columns="metodo", values="tempo_s")[list(STYLE)]
              .to_string(float_format=lambda v: f"{v:.2e}") + "\n")
    print("pendenze\n" + pendenze(dm, dn).to_string(**fmt))
    print("\nE3.3 training completo\n" + vel.to_string(**fmt))
    print("\nE3.4 fino a convergenza (m = 20.000, n = 114)\n" + conv.to_string(**fmt))
    figura(dm, dn)


if __name__ == "__main__":
    main()
