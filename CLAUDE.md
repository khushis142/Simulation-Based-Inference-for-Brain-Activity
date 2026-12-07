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
The **milestone-2 prototype is complete and has been RUN end to end** (7.12.2026, Windows, Python 3.10, torch 2.14 CPU).
**Decision 7.12 (user):** milestone 2 = whole brain observed by **EEG only**, inferring **(G, P, sigma) together**; fMRI is
implemented but switched off (`fmri.enabled: false`) and returns in milestone 3 (fMRI vs EEG vs both).
Step-by-step guide, all result tables, slide plan and team split: `docs/milestone2_guide.md`. Results: `results/milestone2/`.
The earlier G-only fMRI+EEG run is kept in `results/prototype_G_fmri_eeg/` (dataset `data/wc_fmri_eeg_prototype.h5`).
Milestone 1 (11.11) presented: one WC node, P ~ U(0,4), sigma 0.3, 2 s 4-sensor EEG at 200 Hz, 50k sims, Conv1D+LSTM EEG
encoder + Fourier features of P. That design is now `scripts/01b_minimal_single_node.py`.

| Handoff step | State | Where |
|---|---|---|
| 1 Setup | done. Runs on plain Windows with `py -3.10` (WSL is NOT installed on the user's machine) | `environment.yml`, `configs/prototype.yaml` |
| 2 Toy NRE | done, all 6 checks PASS | `scripts/01_toy_nre.py` |
| 3 Decisions (atlas, connectome, lead field) | **OPEN**. SYNTHETIC placeholder connectome (68 regions) AND lead field (62 channels) | `src/simulator/connectome.py`, `src/observation/eeg.py` |
| 4 Simulator | done, run; records a fast window for EEG; script 02 sweeps each inferred parameter | `src/simulator/wilson_cowan.py`, `src/forward.py`, script 02 |
| 5 Observation | fMRI (Balloon-Windkessel, now off) and EEG (lead field, 20 s at 250 Hz, 10% sensor noise) done | `src/observation/` |
| 6 Features | fMRI (FC-PCA + 4 scalars) and EEG (log relative band power, 62 x 5) done; EEG FC tested, no gain (off) | `src/features/` |
| 7 Dataset | 20,000 EEG sims, theta = (G, P, sigma) from the priors, 0% failures, 19 min | `scripts/03_make_dataset.py`, `src/params.py` |
| 8+9 NRE, 3 parameters | done: CRPSS G 0.71 / P 0.77 / sigma 0.77, cov90 0.90/0.89/0.88, 14/14 checks PASS; G-P posterior corr -0.69 | `src/nre/*`, `src/pipeline.py`, script 04 |
| 10 EEG benefit | first version for G only (fMRI 0.062 / EEG 0.046 / both 0.038); 3-param version = milestone 3 | script 08 |
| 11 Stage B encoder | Conv1D+LSTM implemented and tested on the single node (RMSE 0.084 vs 0.107 features); not yet on the whole brain | `src/nre/model.py`, script 01b |
| 12 Baselines | 3 params: sbi NPE CRPSS 0.762 but overconfident (cov90 0.856); ABC 0.622 underconfident; own NRE 0.749, cov90 0.890 | scripts 06, 06b, 07 |
| 13-15 | not started | |

Exact numbers: `docs/milestone2_guide.md` Section 3. Re-run everything with `py -3.10 scripts/run_milestone2.py`.

## Choices that differ from or add to the handoff (tell the user if they matter)
1. **Synthetic connectome** until Step 3 is decided. Features such as corr(FC, structural connectome) are very informative with it; re-check with a real one.
2. **Defaults** (`configs/prototype.yaml`): priors G ~ U(0, 1), P ~ U(0.5, 2), sigma ~ U(0.2, 0.8) (prior predictive 7.12: 0% silent/saturated;
   P = 0 with small sigma is silent, P = 3 with large G saturates). `simulator.fixed_P/fixed_sigma` (1.25 / 0.5) are used only for
   parameters left out of `prior.infer`. Wilson-Cowan constants = classic limit-cycle values (tau 10 ms, w_EE 16, w_EI 12, w_IE 15, w_II 3,
   a_E 1.3, th_E 4, a_I 2, th_I 3.7). Chosen with a NumPy test: with P = 1.25, sigma = 0.2 there is an abrupt transition near G about 0.7 (E jumps to about 1, FC peaks then collapses);
   with sigma = 0.5 the response is smooth and monotone over G in [0, 1]. In that test (240 sims, 300 TR) corr(FC, C) had correlation 0.97 with G and a gradient-boosting regressor reached
   RMSE about 0.057 (prior std 0.29). Expect good recovery of G; this is NOT yet a result of the NRE. **[CHECK]** constants against VBI/TVB (handoff 6.1).
3. **fMRI length:** 300 TR (about 7 min), not 600. 600 TR at 1.4 s is 14 minutes of brain time, which doubles simulation cost. Raise `fmri.n_tr` for the final dataset (and verify the LEMON TR).
4. **Band-power feature** is a scale-free ratio (log of power 0.01-0.04 Hz / 0.04-0.1 Hz of z-scored BOLD), not absolute power, because real BOLD is z-scored and absolute amplitude cannot be compared. Keep every feature scale-free.
5. **Negatives** are made by rolling theta inside a randomly ordered mini-batch with a random non-zero shift (a random re-pairing that never pairs i with i), instead of a plain random permutation.
6. **Calibration:** with one parameter the rank statistic is the posterior CDF of the true value (PIT); a flat histogram = calibrated. Credible intervals are central intervals from posterior samples. NRE and NPE are scored from samples with the same code.
7. **Simulator interface** keeps the handoff signature with theta [B, 3] = (G, P, sigma). `prior.infer` lists the inferred parameters
   (`src/params.py`); the dataset always stores all three columns. 3D posterior = 40^3 grid (`inference.n_grid_per_dim`), sampled with jitter.
8. sbi gets train + validation data (sbi keeps 10% for its own early stopping). sbi's `sample_batched` took > 45 min (leakage: for a few
   recordings the flow puts almost all mass outside the prior box), so script 06 samples the flow directly in chunks with in-box rejection
   (mean leakage 11%).
9. Raw BOLD is not stored (only FC upper triangle + scalars). Stage B (CNN encoders) needs a dataset script that also saves raw BOLD/EEG.
10. **EEG** is a 20 s window (after the warm-up) of the SAME simulation as the fMRI, recorded at 250 Hz; lead field is a synthetic
    placeholder (1/dist^2, average reference). EEG features are log RELATIVE band power (scale-free). `features.modalities`
    (or `--modalities`) chooses fmri / eeg / both; each modality has its own encoder in `RatioNet`.
11. **AdamW**, not Adam: `Adam(weight_decay)` kept the Conv1D+LSTM at chance level (decay dominated the tiny initial gradients).
12. `RatioNet` has `encode_theta / encode_x / score`: the data embedding is computed once and reused for negatives and grid points
    (identical result, much faster for CNN encoders). `train_nre`, `evaluate_pairs`, `logits_on_grid` use it when available.
13. **CRPS/CRPSS** are computed on the parameter (posterior samples vs true value; prior CRPS analytic for the uniform prior).
    LF-BSR's version on posterior-predictive summary statistics is not done yet.
14. Rejection ABC keeps the 50 nearest of the train+val simulations (standardised features).
15. `nre:` hyperparameters were set from the script-05 sample on the 20k EEG data (best validation loss): lr 3e-4, wd 0, batch 256,
    x_hidden 64, head_hidden 64. Script 01b has its own fixed training settings (`minimal.training`).
16. **Budget experiment (script 08)** scales patience and max_epochs by (full train size / n_train): with fixed patience small budgets
    stopped far too early (4000 sims: G CRPSS 0.27 vs 0.64). Result: sigma learnable from 1000 sims, G needs about 4000.
17. **Identifiability:** G and P trade off in EEG (both act as input to a region); script 04 prints the mean within-posterior correlation
    per parameter pair and saves corner plots. Expected to shrink with fMRI (milestone-3 question).
18. Results folder comes from `paths.results`; `SBI_CONFIG` env var selects another config file.

## Where to continue (in this order)
1. **Milestone 2 talk (9.12):** done in code; slides from `docs/milestone2_guide.md` Section 4. Teammates should re-run and confirm numbers.
   Known weak points: single seed, slight overconfidence for P/sigma (cov90 0.88-0.89), placeholder connectome/lead field.
2. **Step 3 decisions (with mentor):** atlas (same for connectome, fMRI regions, EEG lead field), real connectome (VBI/TVB; set `connectome.path`), lead field via MNE-Python (62 channels). Then re-run script 02 and adjust the G range / P / sigma if needed.
3. **Step 4 cross-check:** compare mean inter-region correlation and power spectrum with VBI's Wilson-Cowan (averages, not traces).
4. **Milestone 3: fMRI back on** (`fmri.enabled: true`, `features.modalities: [fmri, eeg]`, new dataset path), `fmri.n_tr` closer to LEMON
   (simulation cost grows with the fMRI length: about 0.4 s/sim for 300 TR vs 0.06 s/sim EEG-only). Three-way comparison fMRI / EEG / both for (G, P, sigma)
   (script 08 part b runs when the dataset has fMRI); does fMRI break the G-P trade-off? Several seeds.
5. **Step 9 leftovers:** importance resampling instead of the grid if more parameters are added; ensembles for calibration.
6. **Step 11 (CNN encoders, 50k+ sims, GPU):** new encoder classes in `src/nre/model.py`; dataset script saves raw BOLD/EEG; compare Stage A vs B at equal data.
7. **Step 12:** sbi NPE and ABC already run for 3 parameters with EEG; add fMRI with milestone 3; optional VBI inference.
8. **Step 13 (real data):** MPI-LEMON preprocessed fMRI (nibabel/nilearn, same atlas) and EEG (MNE); run the SAME `compute_fmri_features` and the saved `preprocessor.joblib` (never refit on real data);
   check real features lie inside the simulated range; posterior predictive check; stability over seeds.
9. **Step 14/15:** optional extras only if time remains; report structure in the handoff (Section 8, Step 15).
Minimum deliverable if time is short: Steps 2, 4, 8, 9 and an fMRI-only real-data result. Cut in this order: Step 14, GRU comparison, EEG in Step 13.

## Cluster (bwUniCluster) note
Access is pending. When it arrives: scripts are already runnable as batch jobs (no notebooks needed); write a Slurm job script after reading the cluster docs (do not guess module names),
install the GPU build of torch, and set `dataset.n_sims` / run Step 11 there. Docker is not used unless the cluster requires containers.

## Conventions
- Run everything from the repository root; scripts add the root to `sys.path`. Settings live in `configs/prototype.yaml`. Seeds are fixed (`seed: 42`).
- Fit scalers/PCA on training data only (`FeaturePreprocessor`); the test set is never used for tuning (script 05 scores on validation only).
- Keep the project in the WSL file system (not `/mnt/c/...`). `data/` and `results/` are git-ignored.
- The mentor's LF-BSR paper is private: do not copy its content into the repo; keep the repository private.
