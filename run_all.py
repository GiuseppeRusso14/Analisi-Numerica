"""Riesegue tutti gli esperimenti e rigenera results/, figures/ e le tabelle della relazione.

    python run_all.py              tutto (due-tre minuti)
    python run_all.py e1 e4        solo gli esperimenti indicati (e le tabelle)

E3 misura i tempi di esecuzione, quindi gira da solo; gli altri esperimenti girano in parallelo.
I risultati di E1, E2 ed E4 sono riproducibili (semi fissati); i tempi di E3 dipendono dal computer.
"""

import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
ESPERIMENTI = {
    "e1": "experiments.e1_condizionamento",
    "e2": "experiments.e2_convergenza",
    "e3": "experiments.e3_costo",
    "e4": "experiments.e4_autotuning",
}


def avvia(modulo):
    return subprocess.Popen([sys.executable, "-m", modulo], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def esegui(moduli):
    """Avvia i moduli insieme, stampa l'output di ciascuno e restituisce quelli falliti."""
    processi = [(m, avvia(m)) for m in moduli]
    falliti = []
    for modulo, p in processi:
        output, _ = p.communicate()
        print(f"\n{'=' * 90}\n{modulo}\n{'=' * 90}\n{output}", flush=True)
        if p.returncode != 0:
            falliti.append(modulo)
    return falliti


def main():
    scelti = sys.argv[1:] or list(ESPERIMENTI)
    sconosciuti = [s for s in scelti if s not in ESPERIMENTI]
    if sconosciuti:
        sys.exit(f"esperimenti sconosciuti: {', '.join(sconosciuti)} (disponibili: {', '.join(ESPERIMENTI)})")

    t0 = perf_counter()
    falliti = esegui([ESPERIMENTI["e3"]]) if "e3" in scelti else []
    falliti += esegui([ESPERIMENTI[s] for s in scelti if s != "e3"])
    if not falliti:
        falliti = esegui(["relazione.tabelle"])
    if falliti:
        sys.exit(f"ERRORE in: {', '.join(falliti)}")
    print(f"completato in {perf_counter() - t0:.0f} s: risultati in results/, grafici in figures/")


if __name__ == "__main__":
    main()
