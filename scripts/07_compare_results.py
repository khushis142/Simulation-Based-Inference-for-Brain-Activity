"""
SCRIPT 07 - compare NRE and sbi NPE on the same held-out simulations and modality set.
Run scripts 04 and 06 first, then run: python scripts/07_compare_results.py [--modalities fmri,eeg]
"""
import sys, argparse, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config, ensure_dir
from src.eval.io import load_method
from src.pipeline import get_modalities


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--modalities", default=None, help="comma-separated modality override, e.g. fmri,eeg")
    args = ap.parse_args()
    cfg = load_config(args.config)
    modalities = get_modalities(cfg, args.modalities)
    tag = "_".join(modalities)
    base = pathlib.Path(cfg["paths"]["results"]) / tag
    nre = load_method(base / "nre")
    npe = load_method(base / "npe")
    if nre is None or npe is None:
        missing = [name for name, result in (("NRE", nre), ("NPE", npe)) if result is None]
        raise SystemExit(f"Missing {', '.join(missing)} results under {base}; run scripts 04 and 06 first.")
    nre_metrics, nre_arrays = nre
    npe_metrics, npe_arrays = npe
    names = nre_metrics["names"]
    if names != npe_metrics["names"] or not np.array_equal(nre_arrays["theta_true"], npe_arrays["theta_true"]):
        raise ValueError("NRE and NPE results do not contain the same parameters and test simulations")

    rows = ["| Parameter | Metric | Own NRE | sbi NPE |", "|---|---|---:|---:|"]
    metric_labels = [
        ("rmse", "RMSE"),
        ("nrmse", "Normalized RMSE"),
        ("crpss", "CRPSS"),
        ("contraction", "Contraction"),
        ("coverage_50", "50% coverage"),
        ("coverage_90", "90% coverage"),
        ("pit_ks", "PIT KS distance"),
    ]
    for name in names:
        for key, label in metric_labels:
            rows.append(
                f"| {name} | {label} | {nre_metrics['posterior_test'][name][key]:.3f} "
                f"| {npe_metrics['posterior_test'][name][key]:.3f} |"
            )
    if "test_pairs" in nre_metrics:
        rows.append(f"| all | NRE test loss (chance 1.386) | {nre_metrics['test_pairs']['loss']:.3f} | n/a |")
        rows.append(f"| all | NRE balancing sum (ideal 1) | {nre_metrics['test_pairs']['balancing']:.3f} | n/a |")
    table = "\n".join(rows)
    print(table)

    ensure_dir(base)
    (base / "summary_table.md").write_text(table + "\n")
    fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 8), squeeze=False)
    theta_true = nre_arrays["theta_true"]
    for j, name in enumerate(names):
        for method, arrays, color in (("Own NRE", nre_arrays, "C0"), ("sbi NPE", npe_arrays, "C1")):
            ax = axes[0, j]
            ax.errorbar(
                theta_true[:, j], arrays[f"mean_{name}"], yerr=arrays[f"std_{name}"],
                fmt="o", ms=2.5, alpha=0.4, elinewidth=0.5, color=color, label=method,
            )
            ax.set(xlabel=f"true {name}", ylabel=f"posterior mean of {name}", title=f"Recovery: {name}")
            ax.legend()

            ax = axes[1, j]
            ax.plot(arrays[f"cov_levels_{name}"], arrays[f"cov_values_{name}"], "o-", ms=3, color=color, label=method)
            ax.set(xlabel="credible level", ylabel="observed coverage", title=f"Calibration: {name}")
            ax.plot([0, 1], [0, 1], "k--")
            ax.legend()
    fig.tight_layout()
    fig.savefig(base / "comparison.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved {base / 'summary_table.md'} and {base / 'comparison.png'}")
