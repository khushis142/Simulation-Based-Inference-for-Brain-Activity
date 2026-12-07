"""
SCRIPT 06b - baseline: rejection ABC on the SAME features and the SAME simulations (roadmap Step 12).
Run:  python scripts/06b_baseline_abc.py   [--modalities eeg|fmri|fmri,eeg]
For every test recording, the parameters of the abc.n_keep closest training+validation simulations (distance on the
standardised features) are used as posterior samples. No network, no training. Scored with exactly the same metrics as
the NRE, on the same test set.
"""
import sys, os, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np

from src.config import load_config, set_seed, ensure_dir
from src.pipeline import prepare_data, concat_features, get_modalities
from src.baselines.abc import rejection_abc
from src.eval.metrics import summarize_multi
from src.eval.io import save_method


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modalities", default=None, help='e.g. "eeg", "fmri" or "fmri,eeg" (default: from the config)')
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    out = ensure_dir(args.out or os.path.join(cfg["paths"]["results"], "abc"))
    data = prepare_data(cfg, get_modalities(cfg, args.modalities))
    names = data["names"]
    # same simulations the NRE was allowed to use: train + validation
    X_ref = np.concatenate([concat_features(data, "train"), concat_features(data, "val")])
    th_ref = np.concatenate([data["theta"]["train"], data["theta"]["val"]])
    n_keep = cfg["abc"]["n_keep"]
    print(f"Parameters {names}. Data types: {data['modalities']} ({data['n_feat']} features). "
          f"Reference simulations: {len(th_ref)}, keep {n_keep} per observation")

    t0 = time.time()
    samples, rate = rejection_abc(X_ref, th_ref, concat_features(data, "test"), n_keep)   # [M, n_keep, k]
    secs = time.time() - t0
    post, ex = summarize_multi(samples, data["theta"]["test"], data["low"], data["high"], names)
    print(f"Acceptance rate {100 * rate:.2f}% (the other simulations are thrown away for each observation)")
    for n in names:
        m = post[n]
        print(f"  {n:6s} RMSE {m['rmse']:.4f}  contraction {m['contraction']:.3f}  cov50 {m['coverage_50']:.2f}  "
              f"cov90 {m['coverage_90']:.2f}  CRPSS {m['crpss']:.3f}")
    save_method(out, post, ex, names, data["theta"]["test"],
                {"train_seconds": 0.0, "inference_seconds": round(secs, 2), "n_keep": n_keep, "acceptance_rate": rate,
                 "modalities": data["modalities"]})
    print(f"Saved in {out}")
