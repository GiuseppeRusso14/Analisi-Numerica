"""E2 - Convergenza dei metodi iterativi sul modello M2 (problema SGEMM, b vero).

Stesso campione di 20.000 configurazioni di E1; x* da reference_solution, x^(0) = 0.
  1. autovalori estremi di H (potenze, potenze inverse, Gershgorin) e passi di Richardson;
  2. dati standardizzati: tutti i metodi fino a ||grad f|| <= 1e-8 ||grad f(x0)||, confronto
     con le stime teoriche, ordine di convergenza p e costante C;
  3. effetto del preprocessing: dati grezzi, colonne a norma 1, standardizzati;
  4. BFGS e gradiente coniugato: quando le iterate smettono di coincidere;
  5. passo di BFGS: esatto (con H) oppure unitario (con H_k al denominatore);
  6. ADAM: plateau al variare di eta e del mini-batch.
Un'iterazione dei metodi con gradiente completo e un'epoca di ADAM costano uguale: 4mn flop.

Esecuzione: python -m experiments.e2_convergenza   (circa un minuto)
Produce results/e2_*.csv, figures/e2_convergenza.png e figures/e2_bfgs_adam.png.
"""

import numpy as np

from experiments.common import plt, save_csv, save_figure
from src.data import build_features, load_sgemm, standardize, target, train_test_split
from src.eigen import gershgorin_bounds, inverse_power_method, power_method
from src.iterative import adam, bfgs, conjugate_gradient, richardson, steepest_descent
from src.utils import estimate_order, reference_solution

M_SAMPLE = 20_000
TOL = 1e-8
BLU, ARANCIO, ACQUA, GIALLO, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRIGIO = "#666666"


def problemi():
    """I tre problemi: stesso modello M2 e stesso b, colonne trattate in modo diverso."""
    P, runs = load_sgemm()
    itr, _ = train_test_split(len(runs))
    itr = itr[:M_SAMPLE]
    A, _ = build_features(P[itr], 2)
    matrici = {"grezzi": A, "colonne a norma 1": A / np.linalg.norm(A, axis=0),
               "standardizzati": standardize(A)[0]}
    return matrici, target(runs[itr])


def autovalori(matrici):
    rows, out = [], {}
    for dati, A in matrici.items():
        H = A.T @ A
        lmax, _, h1 = power_method(H)
        lmin, _, h2 = inverse_power_method(H)
        g_low, g_up = gershgorin_bounds(H)
        kappa = lmax / lmin
        out[dati] = {"kappa": kappa, "opt": 2 / (lmax + lmin), "gersh": 2 / g_up}
        rows.append({"dati": dati, "lambda_max": lmax, "it_potenze": len(h1["nu"]) - 1,
                     "lambda_min": lmin, "it_potenze_inverse": len(h2["nu"]) - 1,
                     "gershgorin_inf": g_low, "gershgorin_sup": g_up, "kappa_H": kappa,
                     "rho_opt": (kappa - 1) / (kappa + 1),
                     "rho_gersh": 1 - 2 * lmin / g_up,
                     "q_cg": (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)})
    return save_csv(rows, "e2_autovalori"), out


def esegui(A, b, x_star, par, maxit):
    """Tutti i metodi con gradiente completo; restituisce {nome: history}."""
    kw = {"tol": TOL, "maxit": maxit, "x_star": x_star}
    return {
        "Richardson, passo ottimo": richardson(A, b, par["opt"], **kw)[1],
        "Richardson, Gershgorin": richardson(A, b, par["gersh"], **kw)[1],
        "Steepest descent": steepest_descent(A, b, **kw)[1],
        "CG": conjugate_gradient(A, b, **kw)[1],
        "BFGS": bfgs(A, b, **kw)[1],
    }


def prima_sotto(err, soglia):
    """Prima iterazione con errore relativo <= soglia (nan se non succede)."""
    k = np.flatnonzero(np.asarray(err) <= soglia * err[0])
    return k[0] if k.size else np.nan


def riga(dati, metodo, h):
    g, e, eH = (np.array(h[k]) for k in ("grad_norm", "err", "err_H"))
    return {"dati": dati, "metodo": metodo, "iterazioni": len(e) - 1,
            "convergenza": bool(g[-1] <= TOL * g[0]),
            "it_err_1e-2": prima_sotto(e, 1e-2), "it_err_1e-4": prima_sotto(e, 1e-4),
            "grad_rel": g[-1] / g[0], "err_rel": e[-1] / e[0], "err_H_rel": eH[-1] / eH[0]}


def ordine(storie, par):
    """p dalla mediana dell'ultimo quarto delle stime; steepest descent misurata su due passi.

    Dove p = 1 la costante e' il rapporto e_{k+1} / e_k: usare p stimato (0.99999) in e_k^p
    sposterebbe C alla quarta cifra, perche' e_k e' circa 1e-8.
    """
    kappa = par["kappa"]
    rho = (kappa - 1) / (kappa + 1)
    teoria = {"Richardson, passo ottimo": rho,
              "Richardson, Gershgorin": 1 - par["gersh"] / par["opt"] * (1 - rho),
              "Steepest descent": rho}
    rows = []
    for metodo, h in storie.items():
        stride = 2 if metodo == "Steepest descent" else 1
        p, _ = estimate_order(h["err"], stride=stride)
        e = np.array(h["err"])
        C = (e[stride:] / e[:-stride]) ** (1 / stride)
        coda = slice(-max(len(p) // 4, 1), None)
        rows.append({"metodo": metodo, "stride": stride, "p": np.median(p[coda]),
                     "p_min": p[coda].min(), "p_max": p[coda].max(),
                     "C_per_passo": np.median(C[-len(e) // 4:]) if metodo in teoria else np.nan,
                     "C_teorica": teoria.get(metodo, np.nan)})
    return save_csv(rows, "e2_ordine")


def verifica_stime(storie, par):
    """Massimo di errore / stima teorica lungo le iterazioni: deve essere <= 1."""
    kappa = par["kappa"]
    rho, sq = (kappa - 1) / (kappa + 1), np.sqrt(kappa)
    q = (sq - 1) / (sq + 1)
    rows = []
    for metodo, norma, stima in (
            ("Richardson, passo ottimo", "err", lambda k: rho**k),
            ("Steepest descent", "err_H", lambda k: rho**k),
            ("CG", "err_H", lambda k: 2 * q**k)):
        e = np.array(storie[metodo][norma])
        rows.append({"metodo": metodo, "norma": "2" if norma == "err" else "H",
                     "max_errore_su_stima": np.max(e[1:] / e[0] / stima(np.arange(1, len(e))))})
    return save_csv(rows, "e2_stime")


def bfgs_contro_cg(matrici, b, stelle, kmax=60):
    """||x_CG^(k) - x_BFGS^(k)|| / ||x*||, con le iterate vere (metodi fermati all'iterazione k)."""
    rows = []
    for dati in ("standardizzati", "grezzi"):
        A, x_star = matrici[dati], stelle[dati]
        for k in range(1, kmax + 1):
            x_cg = conjugate_gradient(A, b, tol=0, maxit=k)[0]
            x_bfgs = bfgs(A, b, tol=0, maxit=k)[0]
            rows.append({"dati": dati, "k": k,
                         "differenza": np.linalg.norm(x_cg - x_bfgs) / np.linalg.norm(x_star)})
    return save_csv(rows, "e2_bfgs_cg")


def passo_bfgs(A, b, x_star, lmax):
    """BFGS con passo esatto o unitario, per due scelte di H_0. Senza convergenza: err_rel = inf."""
    rows = []
    for nome, h0 in (("I", 1.0), ("lambda_max I", lmax)):
        for passo, esatto in (("esatto", True), ("unitario", False)):
            with np.errstate(over="ignore", invalid="ignore"):
                _, h = bfgs(A, b, tol=TOL, maxit=1_000, x_star=x_star, h0=h0, passo_esatto=esatto)
            converge = bool(h["grad_norm"][-1] <= TOL * h["grad_norm"][0])
            rows.append({"H0": nome, "passo": passo, "converge": converge, "iterazioni": len(h["err"]) - 1,
                         "err_rel": h["err"][-1] / h["err"][0] if converge else np.inf,
                         "err_rel_max": np.nanmax(h["err"]) / h["err"][0]})
    return save_csv(rows, "e2_passo_bfgs")


def criterio_step(storie, toll=1e-6):
    """Prima iterazione con ||x^(k) - x^(k-1)|| < toll ed errore relativo in quel momento."""
    rows = []
    for dati, metodi in storie.items():
        for metodo, h in metodi.items():
            k = np.flatnonzero(np.array(h["step_norm"][1:]) < toll)
            rows.append({"dati": dati, "metodo": metodo, "toll": toll,
                         "iterazione": k[0] + 1 if k.size else np.nan,
                         "err_rel": h["err"][k[0] + 1] / h["err"][0] if k.size else np.nan})
    return save_csv(rows, "e2_criterio_step")


def prove_adam(A, b, x_star):
    """Plateau = mediana dell'errore relativo nelle ultime 100 epoche."""
    rows, storie = [], {}
    for eta, batch, epochs in ((1e-2, 256, 400), (1e-3, 256, 400), (1e-2, 2048, 400)):
        _, h = adam(A, b, eta=eta, batch=batch, epochs=epochs, tol=0, x_star=x_star)
        e, g = np.array(h["err"]) / h["err"][0], np.array(h["grad_norm"]) / h["grad_norm"][0]
        plateau = np.median(e[-100:])
        rows.append({"eta": eta, "batch": batch, "epoche": epochs, "plateau_err": plateau,
                     "plateau_grad": np.median(g[-100:]),
                     "epoche_al_plateau": np.flatnonzero(e <= 2 * plateau)[0]})
        storie[eta, batch] = e
    return save_csv(rows, "e2_adam"), storie


def figura_convergenza(storie, storia_adam, par):
    fig, (sx, dx) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    kappa = par["kappa"]
    rho = (kappa - 1) / (kappa + 1)
    q = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)

    def curva(ax, metodo, colore, kmax=None, **kw):
        e = np.array(storie[metodo]["err_H"][:kmax])
        ax.semilogy(e / e[0], color=colore, label=metodo, **kw)

    k = np.arange(201)
    sx.semilogy(k, 2 * q**k, "--", color=GRIGIO, lw=1.3, label="stima CG")
    curva(sx, "Richardson, passo ottimo", BLU, 201)
    curva(sx, "Steepest descent", ARANCIO, 201)
    curva(sx, "CG", ACQUA, lw=3.5)
    curva(sx, "BFGS", GIALLO)
    sx.semilogy(storia_adam[:201], color=MAGENTA, label=r"ADAM, $\eta=10^{-2}$ (epoche)")
    sx.set(title="Prime 200 iterazioni", xlabel="iterazione k", xlim=(0, 200), ylim=(1e-9, 3),
           ylabel=r"$\|e^{(k)}\|_H / \|e^{(0)}\|_H$")

    k = np.arange(len(storie["Richardson, passo ottimo"]["err"]))
    dx.semilogy(k, rho**k, "--", color=GRIGIO, lw=1.3, label=r"stima $\rho^k$")
    curva(dx, "Richardson, passo ottimo", BLU)
    curva(dx, "Richardson, Gershgorin", BLU, ls="-.")
    curva(dx, "Steepest descent", ARANCIO)
    dx.set(title="Metodi del gradiente, fino a convergenza", xlabel="iterazione k", xlim=(0, None),
           xticks=range(0, 20_000, 5_000))
    for ax in (sx, dx):
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    fig.tight_layout()
    save_figure(fig, "e2_convergenza")


def figura_bfgs_adam(diff, adam_storie):
    fig, (sx, dx) = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for dati, colore in (("standardizzati", BLU), ("grezzi", ARANCIO)):
        d = diff[diff.dati == dati]
        d = d[d.differenza > 0]  # al primo passo le iterate possono coincidere esattamente
        sx.semilogy(d.k, d.differenza, color=colore, label=f"dati {dati}")
    sx.set(title="Differenza tra le iterate di CG e BFGS", xlabel="iterazione k",
           ylabel=r"$\|x_{CG}^{(k)} - x_{BFGS}^{(k)}\| / \|x^*\|$")
    sx.legend(fontsize=8)
    for ((eta, batch), e), colore in zip(adam_storie.items(), (BLU, ARANCIO, ACQUA)):
        dx.semilogy(e, color=colore, lw=1.2, label=rf"$\eta=10^{{{int(np.log10(eta))}}}$, batch {batch}")
    dx.set(title="ADAM: errore per epoca", xlabel="epoca", ylabel=r"$\|e\| / \|e^{(0)}\|$")
    dx.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "e2_bfgs_adam")


def main():
    matrici, b = problemi()
    fmt = {"index": False, "float_format": lambda v: f"{v:.5g}"}
    stelle = {dati: reference_solution(A, b)[0] for dati, A in matrici.items()}

    tab, par = autovalori(matrici)
    print("E2.1 autovalori\n" + tab.to_string(**fmt))

    rows, storie = [], {}
    for dati, A in matrici.items():
        maxit = 20_000 if dati == "standardizzati" else 1_000
        storie[dati] = esegui(A, b, stelle[dati], par[dati], maxit)
        rows += [riga(dati, metodo, h) for metodo, h in storie[dati].items()]
    print("\nE2.2-3 convergenza\n" + save_csv(rows, "e2_metodi").to_string(**fmt))
    std = storie["standardizzati"]
    print("\nordine di convergenza\n" + ordine(std, par["standardizzati"]).to_string(**fmt))
    print("\nerrore / stima teorica\n" + verifica_stime(std, par["standardizzati"]).to_string(**fmt))

    print("\ncriterio dello step\n" + criterio_step(storie).to_string(**fmt))

    diff = bfgs_contro_cg(matrici, b, stelle)
    for dati, d in diff.groupby("dati"):
        oltre = d.k[d.differenza > 1e-8]
        print(f"\nE2.4 {dati}: CG e BFGS uguali entro 1e-8 fino a k = {oltre.min() - 1}")

    A, x_star = matrici["standardizzati"], stelle["standardizzati"]
    lmax = tab.set_index("dati").lambda_max["standardizzati"]
    print("\nE2.5 passo di BFGS\n" + passo_bfgs(A, b, x_star, lmax).to_string(**fmt))
    tab, adam_storie = prove_adam(A, b, x_star)
    print("\nE2.6 ADAM\n" + tab.to_string(**fmt))
    _, h = adam(A, b, eta=1e-2, epochs=200, tol=0, x_star=x_star)
    figura_convergenza(std, np.array(h["err_H"]) / h["err_H"][0], par["standardizzati"])
    figura_bfgs_adam(diff, adam_storie)


if __name__ == "__main__":
    main()
