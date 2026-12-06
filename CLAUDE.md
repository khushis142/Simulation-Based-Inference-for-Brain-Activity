# CLAUDE.md - project context for Claude (read this first)

## What this project is
Lab course project (deep learning, 3 months, University of Stuttgart): **amortized parameter inference for a whole-brain Wilson-Cowan
model from joint fMRI + EEG using Neural Ratio Estimation (NRE)**. Full plan, math and roadmap: `docs/sbi_brain_project_handoff.md`
(the "handoff"). Overview for humans: `README.md`. Keep the handoff notation: theta, x, p(theta), l(theta,x), r(theta,x); parameters G, P, sigma.

## How to work with the user (from the handoff, Section 0)
- Use **simple, clear English**; explain jargon. The user wants to be **hand-held step by step**.
- For every step give: goal, what to do, libraries, input -> output, how to know it is good, what to do if it is not.
- Give complete runnable code in small pieces, say which file it goes in, and always say **what to check** before moving on.
- Above every function and code block write a multiline string saying exactly what it does (existing code follows this).
- If something in the handoff is wrong or **[OPEN]**, say so openly or propose a default and say what to confirm with the mentor.
- Mentor's hard rules: use NRE; one model first (Wilson-Cowan); use both fMRI and EEG; derive the optimal ratio mathematically;
  make training input vs output clear; **implement inference myself** (sbi/VBI only for cross-checks and baselines); MCMC optional.
- Environment: Windows + **WSL2**, VS Code, Intel CPU, **no GPU** for now (bwUniCluster GPU access is being arranged; integrate after the prototype).
  Code is device-agnostic (`get_device()`); do not hard-code "cuda".

## Current status (what is already done)
The **milestone-2 prototype** exists: roadmap Steps 1, 2, 4, 5 (fMRI only), 6 (fMRI only), 7 (2000 sims), 8 (G only) and a light Step 12
(sbi NPE baseline), plus a hyperparameter sample. Course requirement for the prototype: algorithm implementation/explanation, a running
example of the architecture, baseline + hyperparameter sample + first test.

| Handoff step | State | Where |
|---|---|---|
| 1 Setup | done (conda env, repo layout, config) | `environment.yml`, `configs/prototype.yaml`, `README.md` |
| 2 Toy NRE | code written | `scripts/01_toy_nre.py` |
| 3 Decisions (atlas, connectome, lead field) | **OPEN**. Prototype uses a SYNTHETIC placeholder connectome (68 regions) | `src/simulator/connectome.py` |
| 4 Simulator | code written (PyTorch Euler-Maruyama, batched) | `src/simulator/wilson_cowan.py`, `scripts/02_check_simulator.py` |
| 5 Observation | fMRI done (Balloon-Windkessel); **EEG not started** | `src/observation/fmri.py` |
| 6 Features | fMRI features done; **EEG features not started** | `src/features/fmri_features.py`, `preprocess.py` |
| 7 Dataset | script ready, prototype size 2000 | `scripts/03_make_dataset.py` |
| 8 NRE v1 (G only, fMRI) | code written | `src/nre/*`, `src/pipeline.py`, `scripts/04_train_nre.py` |
| 9-11, 13-15 | not started | |
| 12 Baselines | light sbi NPE baseline written; VBI baseline not started | `scripts/06_baseline_sbi_npe.py` |

**Important:** all code was written without being run on the user's machine (the author's sandbox had no PyTorch/h5py/sbi). The numeric parts
(connectome, features, preprocessing, metrics, plots, grid sampling) were tested with NumPy/SciPy. The PyTorch parts (simulator, Balloon model,
network, training, toy script) and the sbi baseline are **untested**. The user's first run of scripts 00-07 is the real test: ask for the outputs,
fix errors first, and update this table with real results.

## Choices that differ from or add to the handoff (tell the user if they matter)
1. **Synthetic connectome** until Step 3 is decided. Features such as corr(FC, structural connectome) are very informative with it; re-check with a real one.
2. **Defaults** (`configs/prototype.yaml`): G ~ U(0, 1), P = 1.25, sigma = 0.5, Wilson-Cowan constants = classic limit-cycle values (tau 10 ms, w_EE 16, w_EI 12, w_IE 15, w_II 3,
   a_E 1.3, th_E 4, a_I 2, th_I 3.7). Chosen with a NumPy test: with P = 1.25, sigma = 0.2 there is an abrupt transition near G about 0.7 (E jumps to about 1, FC peaks then collapses);
   with sigma = 0.5 the response is smooth and monotone over G in [0, 1]. In that test (240 sims, 300 TR) corr(FC, C) had correlation 0.97 with G and a gradient-boosting regressor reached
   RMSE about 0.057 (prior std 0.29). Expect good recovery of G; this is NOT yet a result of the NRE. **[CHECK]** constants against VBI/TVB (handoff 6.1).
3. **fMRI length:** 300 TR (about 7 min), not 600. 600 TR at 1.4 s is 14 minutes of brain time, which doubles simulation cost. Raise `fmri.n_tr` for the final dataset (and verify the LEMON TR).
4. **Band-power feature** is a scale-free ratio (log of power 0.01-0.04 Hz / 0.04-0.1 Hz of z-scored BOLD), not absolute power, because real BOLD is z-scored and absolute amplitude cannot be compared. Keep every feature scale-free.
5. **Negatives** are made by rolling theta inside a randomly ordered mini-batch with a random non-zero shift (a random re-pairing that never pairs i with i), instead of a plain random permutation.
6. **Calibration:** with one parameter the rank statistic is the posterior CDF of the true value (PIT); a flat histogram = calibrated. Credible intervals are central intervals from posterior samples. NRE and NPE are scored from samples with the same code.
7. **Simulator interface** keeps the handoff signature with theta [B, 3] = (G, P, sigma); the prototype fixes P and sigma. `RatioNet(theta_dim, x_dims)` already accepts several data types.
8. Batch size 128 (not 512) because the prototype has only 1600 training simulations. sbi gets train + validation data (sbi keeps 10% for its own early stopping).
9. Raw BOLD is not stored (only FC upper triangle + scalars). Stage B (CNN encoders) needs a dataset script that also saves raw BOLD/EEG.

## Where to continue (in this order)
1. **Verify the prototype:** user runs `scripts/00`...`07` (see README Section 7). Fix bugs. Expected checks: toy script all PASS; script 02 shows features changing with G, E not saturated;
   script 03 failure rate < 5%; script 04 test loss clearly < 1.386, balancing 0.95-1.05, coverage near 0.5 / 0.9. If coverage is too low (overconfident): more data, weight decay, ensemble of 3-5 networks.
2. **Step 3 decisions (with mentor):** atlas (same for connectome, fMRI regions, EEG lead field), real connectome (VBI/TVB; set `connectome.path`), lead field via MNE-Python (62 channels). Then re-run script 02 and adjust the G range / P / sigma if needed.
3. **Step 4 cross-check:** compare mean inter-region correlation and power spectrum with VBI's Wilson-Cowan (averages, not traces).
4. **Step 7 main dataset:** `dataset.n_sims: 20000` (run on the cluster or overnight), `fmri.n_tr` closer to LEMON.
5. **Step 9 (G, P, sigma):** dataset already stores all three columns; draw P and sigma from uniform priors in `03_make_dataset.py` (check with a prior predictive check); `theta_dim` 3 in `RatioNet`;
   replace the 1D grid in `src/nre/infer.py` by a 3D grid (about 40x40x40) or importance resampling (weights exp(l), report effective sample size); make `summarize_posterior` per parameter; corner plots; identifiability discussion.
6. **Step 10 (EEG):** add `src/observation/eeg.py` (lead field L @ E(t), noise, band-pass 1-40 Hz, downsample, average reference), `src/features/eeg_features.py` (Welch log band power, 62 x 5 = 310 features),
   extend `prepare_data`, call `RatioNet(x_dims=[n_fmri, n_eeg])`. Run three experiments (fMRI only, EEG only, both) with the same data and budget; table with RMSE, contraction, coverage per parameter.
7. **Step 11 (CNN encoders, 50k+ sims, GPU):** new encoder classes in `src/nre/model.py`; dataset script saves raw BOLD/EEG; compare Stage A vs B at equal data.
8. **Step 12:** extend the sbi NPE baseline to 3 parameters and EEG; optional VBI inference.
9. **Step 13 (real data):** MPI-LEMON preprocessed fMRI (nibabel/nilearn, same atlas) and EEG (MNE); run the SAME `compute_fmri_features` and the saved `preprocessor.joblib` (never refit on real data);
   check real features lie inside the simulated range; posterior predictive check; stability over seeds.
10. **Step 14/15:** optional extras only if time remains; report structure in the handoff (Section 8, Step 15).
Minimum deliverable if time is short: Steps 2, 4, 8, 9 and an fMRI-only real-data result. Cut in this order: Step 14, GRU comparison, EEG in Step 13.

## Cluster (bwUniCluster) note
Access is pending. When it arrives: scripts are already runnable as batch jobs (no notebooks needed); write a Slurm job script after reading the cluster docs (do not guess module names),
install the GPU build of torch, and set `dataset.n_sims` / run Step 11 there. Docker is not used unless the cluster requires containers.

## Conventions
- Run everything from the repository root; scripts add the root to `sys.path`. Settings live in `configs/prototype.yaml`. Seeds are fixed (`seed: 42`).
- Fit scalers/PCA on training data only (`FeaturePreprocessor`); the test set is never used for tuning (script 05 scores on validation only).
- Keep the project in the WSL file system (not `/mnt/c/...`). `data/` and `results/` are git-ignored.
- The mentor's LF-BSR paper is private: do not copy its content into the repo; keep the repository private.
