"""
SCRIPT 07 - put the results side by side: own NRE versus the baselines (sbi NPE, rejection ABC).
Run:  python scripts/07_compare_results.py
Reads <results>/nre, <results>/npe and <results>/abc (run scripts 04, 06 and 06b first; a missing baseline is skipped).
Writes <results>/summary_table.md (copy it into your slides) and <results>/comparison.png
(rows = methods: recovery of every parameter; last row: coverage curves of every parameter for all methods).
"""
import sys, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import load_config
from src.eval.io import load_method

ROWS = [("RMSE (original units)", "rmse"), ("RMSE / prior std", "nrmse"), ("Contraction (posterior std / prior std)", "contraction"),
        ("Coverage 50% (ideal 0.50)", "coverage_50"), ("Coverage 90% (ideal 0.90)", "coverage_90"),
        ("CRPSS vs prior (higher is better)", "crpss")]


if __name__ == "__main__":
    cfg = load_config()
    base = cfg["paths"]["results"]
    methods = {}
    for name, sub in (("Own NRE", "nre"), ("sbi NPE", "npe"), ("Rejection ABC", "abc")):
        r = load_method(os.path.join(base, sub))
        if r is None:
            print(f"(skipping {name}: no results in {os.path.join(base, sub)})")
        else:
            methods[name] = r
    if "Own NRE" not in methods:
        raise SystemExit("Run scripts/04_train_nre.py first.")
    nre_m = methods["Own NRE"][0]
    names = nre_m["names"]
    mlist = list(methods)

    lines = [f"Parameters: {', '.join(names)}. Data: {' + '.join(nre_m.get('modalities', []))}. "
             f"Same {len(methods['Own NRE'][1]['theta_true'])} test simulations for every method.", ""]
    for n in names:
        lines += [f"**{n}**", "", "| Metric | " + " | ".join(mlist) + " |", "|---|" + "---|" * len(mlist)]
        for label, key in ROWS:
            lines.append(f"| {label} | " + " | ".join(f"{methods[m][0]['posterior_test'][n][key]:.3f}" for m in mlist) + " |")
        lines.append("")
    lines += ["**Average over parameters (scale-free numbers)**", "", "| Metric | " + " | ".join(mlist) + " |", "|---|" + "---|" * len(mlist)]
    for label, key in ROWS[1:]:
        lines.append(f"| {label} | " + " | ".join(f"{methods[m][0]['posterior_test']['mean'][key]:.3f}" for m in mlist) + " |")
    lines.append("| Training time (s) | " + " | ".join(f"{methods[m][0].get('train_seconds', float('nan')):.0f}" for m in mlist) + " |")
    lines.append("| Time to get all test posteriors (s) | " + " | ".join(f"{methods[m][0].get('inference_seconds', float('nan')):.0f}" for m in mlist) + " |")
    lines.append(f"| Balancing sum of NRE (ideal 1) | {nre_m['test_pairs']['balancing']:.3f} |" + " n/a |" * (len(mlist) - 1))
    lines.append(f"| Test loss of NRE (chance 1.386) | {nre_m['test_pairs']['loss']:.3f} |" + " n/a |" * (len(mlist) - 1))
    table = "\n".join(lines)
    print(table)
    out = pathlib.Path(base)
    (out / "summary_table.md").write_text(table + "\n")

    k, R = len(names), len(mlist)
    fig, ax = plt.subplots(R + 1, k, figsize=(4.0 * k, 3.6 * (R + 1)), squeeze=False)
    for i, m in enumerate(mlist):
        z = methods[m][1]
        for j, n in enumerate(names):
            t = z["theta_true"][:, j]
            ax[i, j].errorbar(t, z[f"mean_{n}"], yerr=z[f"std_{n}"], fmt="o", ms=2, alpha=0.3, elinewidth=0.4)
            ax[i, j].plot([t.min(), t.max()], [t.min(), t.max()], "k--")
            ax[i, j].set(title=f"{m}: {n}", xlabel=f"true {n}", ylabel="posterior mean")
            ax[R, j].plot(z[f"cov_levels_{n}"], z[f"cov_values_{n}"], "o-", ms=3, label=m)
    for j, n in enumerate(names):
        ax[R, j].plot([0, 1], [0, 1], "k--")
        ax[R, j].set(title=f"Coverage: {n} (diagonal = calibrated)", xlabel="credible level", ylabel="observed coverage")
        ax[R, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    print(f"\nSaved {out / 'summary_table.md'} and {out / 'comparison.png'}")
