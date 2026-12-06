"""
SCRIPT 07 - put the prototype results side by side (own NRE versus sbi NPE baseline). Run:  python scripts/07_compare_results.py
Reads results/prototype/nre and results/prototype/npe (run scripts 04 and 06 first). Writes
results/prototype/summary_table.md (copy it into your slides) and results/prototype/comparison.png.
"""
import sys, os, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import load_config


"""
load_method(folder): reads metrics.json and posterior_test.npz of one method. Returns (metrics dict, npz arrays).
"""
def load_method(folder):
    m = json.load(open(os.path.join(folder, "metrics.json")))
    z = np.load(os.path.join(folder, "posterior_test.npz"))
    return m, z


if __name__ == "__main__":
    cfg = load_config()
    base = cfg["paths"]["results"]
    nre_m, nre_z = load_method(os.path.join(base, "nre"))
    npe_m, npe_z = load_method(os.path.join(base, "npe"))
    a, b = nre_m["posterior_test"], npe_m["posterior_test"]

    rows = [("RMSE of posterior mean (G units, lower is better)", "rmse"),
            ("Contraction = posterior std / prior std (lower = sharper)", "contraction"),
            ("Coverage of 50% interval (ideal 0.50)", "coverage_50"),
            ("Coverage of 90% interval (ideal 0.90)", "coverage_90"),
            ("Rank-uniformity distance, KS (lower is better)", "pit_ks")]
    lines = ["| Metric (test set) | Own NRE | sbi NPE (baseline) |", "|---|---|---|"]
    for label, key in rows:
        lines.append(f"| {label} | {a[key]:.3f} | {b[key]:.3f} |")
    lines.append(f"| Balancing sum of NRE (ideal 1) | {nre_m['test_pairs']['balancing']:.3f} | n/a |")
    lines.append(f"| Test loss of NRE (chance 1.386) | {nre_m['test_pairs']['loss']:.3f} | n/a |")
    table = "\n".join(lines)
    print(table)
    out = pathlib.Path(base)
    (out / "summary_table.md").write_text(table + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for name, z in (("Own NRE", nre_z), ("sbi NPE", npe_z)):
        ax[0 if name == "Own NRE" else 1].errorbar(z["g_true"], z["mean"], yerr=z["std"], fmt="o", ms=3, alpha=0.5, elinewidth=0.6)
        ax[0 if name == "Own NRE" else 1].plot([0, 1], [0, 1], "k--")
        ax[0 if name == "Own NRE" else 1].set(title=f"{name}: recovery of G", xlabel="true G", ylabel="posterior mean")
    ax[2].plot(nre_z["cov_levels"], nre_z["cov_values"], "o-", label="Own NRE")
    ax[2].plot(npe_z["cov_levels"], npe_z["cov_values"], "s-", label="sbi NPE")
    ax[2].plot([0, 1], [0, 1], "k--")
    ax[2].set(title="Coverage curve (diagonal = calibrated)", xlabel="credible level", ylabel="observed coverage")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=130)
    print(f"\nSaved {out / 'summary_table.md'} and {out / 'comparison.png'}")
