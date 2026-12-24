"""Percorsi, salvataggio dei risultati e stile dei grafici, comuni a tutti gli esperimenti."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#8a8984", "lines.linewidth": 1.8,
    "lines.markersize": 6, "legend.frameon": False, "savefig.dpi": 200,
})


def save_csv(rows, name):
    """Salva una lista di dict in results/<name>.csv e restituisce il DataFrame."""
    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    return df


def save_figure(fig, name):
    """Salva la figura in figures/<name>.png."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
