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
This branch preserves milestone 1's joint fMRI + EEG pipeline and adds milestone-2 inference and evaluation functionality.
The default config enables both modalities and uses 2,000 simulations. Historical milestone-2 metrics came from a separate
EEG-only 20,000-simulation run; they are not results for this current joint configuration.

| Handoff step | State | Where |
|---|---|---|
| 1 Setup | done (conda env, repo layout, config) | `environment.yml`, `configs/prototype.yaml`, `README.md` |
| 2 Toy NRE | done; all six checks pass in the current run | `scripts/01_toy_nre.py` |
| 3 Decisions (atlas, connectome, lead field) | **OPEN**. Prototype uses a SYNTHETIC placeholder connectome (68 regions) | `src/simulator/connectome.py` |
| 4 Simulator | 18-simulation joint fMRI/EEG check passed; VBI cross-check remains | `src/simulator/wilson_cowan.py`, `scripts/02_check_simulator.py` |
| 5 Observation | fMRI Balloon-Windkessel; EEG projection uses a synthetic placeholder lead field | `src/observation/` |
| 6 Features | fMRI features and EEG band-power features implemented | `src/features/` |
| 7 Dataset | joint-modality generator checked; configured 2,000-simulation run pending | `scripts/03_make_dataset.py` |
| 8-9 NRE | three-parameter NRE implemented; EEG-only performance measured, joint calibration pending | `src/nre/`, `src/pipeline.py`, `scripts/04_train_nre.py` |
| 10 Modality comparison | fMRI-only, EEG-only, and joint selection supported; current comparison pending | `scripts/08_modality_and_budget.py` |
| 11, 13-15 | real lead field, raw-signal whole-brain experiments, real data, and report open | |
| 12 Baselines | sbi NPE and rejection ABC benchmarked on EEG-only data; joint benchmark pending | `scripts/06_baseline_sbi_npe.py`, `scripts/06b_baseline_abc.py`, `scripts/07_compare_results.py` |

**Important:** the connectome and EEG lead field are synthetic placeholders, not real anatomy. Historical milestone-2 metrics
are from EEG-only simulations and must not be reported as joint fMRI + EEG results.

## Choices that differ from or add to the handoff (tell the user if they matter)
1. **Synthetic connectome** until Step 3 is decided. Features such as corr(FC, structural connectome) are very informative with it; re-check with a real one.
2. **Defaults** (`configs/prototype.yaml`): G ~ U(0, 1), P ~ U(0.5, 2), sigma ~ U(0.2, 0.8), Wilson-Cowan constants = classic limit-cycle values (tau 10 ms, w_EE 16, w_EI 12, w_IE 15, w_II 3,
   a_E 1.3, th_E 4, a_I 2, th_I 3.7). Chosen with a NumPy test: with P = 1.25, sigma = 0.2 there is an abrupt transition near G about 0.7 (E jumps to about 1, FC peaks then collapses);
   with sigma = 0.5 the response is smooth and monotone over G in [0, 1]. Those earlier checks varied G with fixed P and sigma; they do not validate
   the new three-parameter joint prior. Re-run prior predictive checks and assess parameter identifiability. **[CHECK]** constants against VBI/TVB (handoff 6.1).
3. **fMRI length:** 300 TR (about 7 min), not 600. 600 TR at 1.4 s is 14 minutes of brain time, which doubles simulation cost. Raise `fmri.n_tr` for the final dataset (and verify the LEMON TR).
4. **Band-power feature** is a scale-free ratio (log of power 0.01-0.04 Hz / 0.04-0.1 Hz of z-scored BOLD), not absolute power, because real BOLD is z-scored and absolute amplitude cannot be compared. Keep every feature scale-free.
5. **Negatives** are made by rolling theta inside a randomly ordered mini-batch with a random non-zero shift (a random re-pairing that never pairs i with i), instead of a plain random permutation.
6. **Calibration:** with one parameter the rank statistic is the posterior CDF of the true value (PIT); a flat histogram = calibrated. Credible intervals are central intervals from posterior samples. NRE and NPE are scored from samples with the same code.
7. **Simulator interface** keeps theta [B, 3] = (G, P, sigma). All three are inferred by default. `RatioNet(theta_dim, x_dims)` supports multiple modalities.
8. Dataset default is 2000 simulations and batch size 16 for joint fMRI+EEG; budget experiments are capped to fit this training split. Benchmark before scaling, as fMRI determines a long simulation.
9. Raw BOLD/EEG are not stored; the current pipeline uses summary features. Multi-rate EEG is captured transiently during dataset generation.

## Where to continue (in this order)
1. **Run the configured joint workflow:** run scripts 00-08 (see README Section 7) with the 2,000-simulation config. Check the joint dataset contains fMRI and EEG features,
   failure rate < 5%, NRE loss below 1.386, balancing 0.95-1.05, and per-parameter coverage near 0.5 / 0.9. If generation is too slow, reduce `dataset.n_sims`
   for a smoke test; do not score on test data to choose hyperparameters.
2. **Step 3 decisions (with mentor):** atlas (same for connectome, fMRI regions, EEG lead field), real connectome (VBI/TVB; set `connectome.path`), lead field via MNE-Python (62 channels). Then re-run script 02 and adjust the G range / P / sigma if needed.
3. **Step 4 cross-check:** compare mean inter-region correlation and power spectrum with VBI's Wilson-Cowan (averages, not traces).
4. **Scale the joint dataset only after the benchmark:** increase `dataset.n_sims` toward 20,000 when runtime and storage are understood; verify the fMRI TR against LEMON.
5. **Validate three-parameter inference:** check joint posterior calibration, grid resolution, and identifiability; the current regular grid is 40^3.
6. **Step 10:** run fMRI-only, EEG-only, and joint experiments on the same saved dataset and compare per-parameter metrics.
7. **Step 11 (CNN encoders, 50k+ sims, GPU):** new encoder classes in `src/nre/model.py`; dataset script saves raw BOLD/EEG; compare Stage A vs B at equal data.
8. **Step 12:** run the updated multi-parameter sbi NPE baseline; optional VBI inference remains open.
9. **Step 13 (real data):** MPI-LEMON preprocessed fMRI (nibabel/nilearn, same atlas) and EEG (MNE); run the SAME `compute_fmri_features` and the saved `preprocessor.joblib` (never refit on real data);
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
