"""
RUN EVERYTHING FOR MILESTONE 2, in the right order, with the same Python you start this with.
Run:  python scripts/run_milestone2.py                (Windows: py -3.10 scripts/run_milestone2.py)
      python scripts/run_milestone2.py --from 04      (start at script 04, e.g. after the dataset exists)
      python scripts/run_milestone2.py --skip 06      (skip the sbi baseline if sbi is not installed)
Every script writes its output to the results folder of the config (paths.results, now results/milestone2/)
and a log file <results>/logs/<script>.log. Another config: set SBI_CONFIG=configs/other.yaml first.
Stops at the first script that fails, so you see the error.
"""
import sys, os, subprocess, pathlib, argparse, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from src.config import load_config

"""
STEPS: (number, script, what it does). Run in this order.
"""
STEPS = [
    ("00", "scripts/00_check_setup.py", "libraries, device, speed test"),
    ("01", "scripts/01_toy_nre.py", "toy problem with exact answer: all checks must PASS"),
    ("01b", "scripts/01b_minimal_single_node.py", "milestone-1 setup: one node, P, 50k sims, MLP vs Conv1D+LSTM (20-40 min; --skip 01b to save time)"),
    ("02", "scripts/02_check_simulator.py", "whole-brain simulator + enabled observation modalities: sweep G, P, sigma"),
    ("03", "scripts/03_make_dataset.py", "configured joint fMRI + EEG dataset, theta = (G, P, sigma) -> data/*.h5"),
    ("04", "scripts/04_train_nre.py", "train + test own NRE for (G, P, sigma) using configured modalities"),
    ("05", "scripts/05_hyperparameter_sample.py", "hyperparameter sample, scored on validation"),
    ("06", "scripts/06_baseline_sbi_npe.py", "baseline: sbi NPE (needs: pip install sbi)"),
    ("06b", "scripts/06b_baseline_abc.py", "baseline: rejection ABC"),
    ("07", "scripts/07_compare_results.py", "comparison table NRE vs baselines"),
    ("08", "scripts/08_modality_and_budget.py", "simulation budget and fMRI-only / EEG-only / joint comparison"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="00")
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()
    order = [s[0] for s in STEPS]
    if args.start not in order:
        raise SystemExit(f"--from must be one of {order}")
    res = ROOT / load_config()["paths"]["results"]
    logs = res / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for num, script, what in STEPS[order.index(args.start):]:
        if num in args.skip:
            print(f"--- skip {num} {script}")
            continue
        print(f"\n=== {num}  {script}  ({what})")
        t0 = time.time()
        with open(logs / f"{pathlib.Path(script).stem}.log", "w") as log:
            p = subprocess.run([sys.executable, script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            log.write(p.stdout)
        print("\n".join(p.stdout.strip().splitlines()[-12:]))
        print(f"=== {num} finished in {time.time() - t0:.0f} s, exit code {p.returncode}")
        if p.returncode != 0:
            raise SystemExit(f"{script} failed. Full output: {logs / (pathlib.Path(script).stem + '.log')}")
    print(f"\nAll done. Main numbers: {res}/summary_table.md and {res}/experiments/*.md")
