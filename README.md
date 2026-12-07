# Amortized parameter inference for a whole-brain Wilson-Cowan model from joint fMRI and EEG using Neural Ratio Estimation

University deep learning lab course project (3 months). Simulation-based inference (SBI) for brain activity.

**Research question:** Can a neural ratio estimator, trained only on simulations of a Wilson-Cowan whole-brain model,
recover its parameters with calibrated uncertainty? Does adding EEG to fMRI make the posterior sharper (while staying calibrated)?
Can the trained estimator be applied to real resting-state recordings (MPI-LEMON)?

> Status: the **milestone-2 prototype** (whole brain observed by **EEG**, three parameters **G, P, sigma** inferred together,
> 20,000 simulations) is implemented and has been run end to end. fMRI is implemented but switched off until milestone 3.
> Step-by-step milestone-2 guide (what to run, team split, slides): `docs/milestone2_guide.md`. See also [Roadmap and status](#roadmap-and-status).
> Full planning document: `docs/sbi_brain_project_handoff.md`. Project notes for Claude: `CLAUDE.md`.

---

## 1. The idea in simple words

A whole-brain model (neural mass model + structural connectome) can **simulate** fMRI and EEG, but we cannot write down the
likelihood p(data | parameters). So we **train a neural network on simulations** to answer: "which parameter values explain this
recording, and how sure are we?" Training happens once (amortized); every new recording is then answered in milliseconds.

## 2. Deep learning task (Neural Ratio Estimation, NRE)

| | |
|---|---|
| Task | Binary classification: "does this theta belong to this recording x?" |
| Input | a pair (theta, x). theta = Wilson-Cowan parameters (G, P, sigma), x = EEG features (fMRI features in milestone 3) |
| Output | one logit l(theta, x) |
| Positive pairs (label 1) | (theta_i, x_i): parameters and data of the same simulation |
| Negative pairs (label 0) | (theta_j, x_i), j != i: parameters shuffled inside the mini-batch |
| Loss | binary cross-entropy on the logits (positives + negatives). Chance level = 2 ln 2 = 1.386 |
| After training | posterior(theta given x_obs) is proportional to prior(theta) * exp(l(theta, x_obs)) |
| Success | calibrated posteriors (coverage, rank histogram), recovery (RMSE), contraction, balancing sum about 1 |

**Derivation of the optimal classifier.** Labels are equally likely; positives come from p(theta, x) = p(x|theta) p(theta),
negatives from p(theta) p(x). With d = sigmoid(l) the population loss is
L(d) = - integral [ p(theta,x) log d + p(theta) p(x) log(1-d) ]. For fixed (theta, x) write a = p(theta,x), b = p(theta) p(x)
and minimise f(d) = -a log d - b log(1-d): f'(d) = -a/d + b/(1-d) = 0 gives **d\* = a/(a+b)**, and f''(d) > 0 (a minimum).
Then d\*/(1-d\*) = a/b = p(x|theta)/p(x) = r(theta, x). Since d/(1-d) = exp(l), the optimum is
**l\*(theta, x) = log p(x|theta)/p(x)** and, by Bayes' rule, **p(theta|x) = p(theta) exp(l\*(theta, x))**.
The intractable likelihood and evidence never appear alone, only their ratio, which the classifier learns.

**Balancing check.** At the optimum E_joint[d\*] + E_marginal[d\*] = 1. On held-out data the mean sigmoid(l) on true pairs plus the
mean sigmoid(l) on shuffled pairs should be about 1 (0.95 to 1.05).

## 3. Network (roadmap Section 5)

```
theta (3 values in [0,1]) --> [theta-encoder MLP] --> 64 --+
EEG features (310)        --> [EEG encoder MLP]   --> 64 --+--> concat --> [final MLP] --> 1 logit
fMRI features (milestone 3) --> [fMRI encoder MLP] --> 64 --+
```
Stage A (now): MLP encoders on hand-made summary features. Stage B (later): 1D-CNN encoders on raw BOLD/EEG.

## 4. Simulation pipeline

1. Wilson-Cowan whole-brain model, own PyTorch implementation (Euler-Maruyama, many parameter sets at once).
2. fMRI: Balloon-Windkessel model, sampled at TR, band-pass 0.01-0.1 Hz, z-score per region.
3. EEG: a 20 s window of the same simulation recorded at 250 Hz, lead field (62 channels, synthetic placeholder) times
   neural activity, 10% sensor noise, average reference.
4. Features: fMRI = functional connectivity (FC) reduced by PCA + 4 scalars (`src/features/fmri_features.py`);
   EEG = log relative band power, 62 channels x 5 bands (`src/features/eeg_features.py`). All features are scale-free.
5. Parameters: G (global coupling) ~ U(0, 1), P (external drive) ~ U(0.5, 2), sigma (noise) ~ U(0.2, 0.8), all inferred
   together (`prior.infer` in the config; a parameter left out is fixed). Posterior on a 40 x 40 x 40 grid.
   `fmri.enabled` / `eeg.enabled` switch the observation models; `features.modalities` (or `--modalities`) chooses which
   data the estimator sees.

## 5. Repository structure

```
configs/prototype.yaml      all settings (change numbers here, not in code)
docs/                       planning document (handoff)
src/
  config.py                 config, seeds, device
  params.py                 which parameters are inferred, their priors, sampling theta
  forward.py                theta -> simulator -> EEG (+ fMRI if enabled) -> features (used by scripts 02 and 03)
  pipeline.py               shared data preparation + training + posterior scoring
  simulator/                Wilson-Cowan simulator, connectome, time settings
  observation/              fMRI (Balloon-Windkessel), EEG (lead field)
  features/                 fMRI and EEG features, PCA/scaler preprocessing
  nre/                      network, training loop, grid inference
  baselines/                rejection ABC (sbi NPE is in script 06)
  eval/                     metrics (RMSE, contraction, coverage, CRPS/CRPSS), plots, saving results
scripts/                    numbered scripts, run in order (see below)
notebooks/                  for exploration
data/  results/             generated files (not tracked by git)
```

## 6. Setup (Windows + WSL2, no GPU needed for the prototype)

In **Windows PowerShell (admin)**, once: `wsl --install` (restart if asked). Then in the **Ubuntu (WSL) terminal**:

```bash
sudo apt update && sudo apt install -y git unzip build-essential wget
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh        # answer yes; then close and reopen the terminal
git clone <YOUR_REPO_URL> ~/sbi-brain && cd ~/sbi-brain      # keep the project inside the WSL home folder
conda env create -f environment.yml
conda activate sbi-brain
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU version of PyTorch
pip install sbi                                                        # only needed for the baseline (script 06)
code .                                                                 # opens VS Code connected to WSL
```
In VS Code: install the "WSL" and "Python" extensions, then `Ctrl+Shift+P` -> "Python: Select Interpreter" -> `sbi-brain`.
On a machine with a GPU, install the normal `torch` build instead; the code picks the GPU automatically.

**Option B: plain Windows, no WSL** (works on our machines with Python 3.10 from python.org): in a terminal in the
repository folder run `py -3.10 -m pip install torch numpy scipy pandas matplotlib scikit-learn pyyaml h5py joblib tqdm sbi`
(skip what is already installed), then use `py -3.10` instead of `python` below.

## 7. Running the prototype (in this order, from the repository folder)

One command runs everything in order and stops at the first error (logs in `results/milestone2/logs/`):
`python scripts/run_milestone2.py` (`--from 04` to start later, `--skip 06` if sbi is missing). Or step by step:

```bash
python scripts/00_check_setup.py          # libraries, device, speed test
python scripts/01_toy_nre.py              # Step 2: toy problem with a known answer. All checks must say PASS
python scripts/01b_minimal_single_node.py # milestone-1 minimal example: one node, parameter P (about 7 min)
python scripts/02_check_simulator.py      # Steps 4-6: sweep G, P, sigma one at a time (18 brains); look at the figures
python scripts/03_make_dataset.py         # Step 7: 20,000 EEG simulations -> data/*.h5 (about 20 min; can be stopped and restarted)
python scripts/04_train_nre.py            # Steps 8-9: train + test our NRE for (G, P, sigma); corner plots
python scripts/05_hyperparameter_sample.py  # small hyperparameter sample, scored on validation data
python scripts/06_baseline_sbi_npe.py     # baseline: sbi NPE on the same data
python scripts/06b_baseline_abc.py        # baseline: rejection ABC on the same data
python scripts/07_compare_results.py      # table + figure: own NRE versus both baselines
python scripts/08_modality_and_budget.py  # experiments: 1000 ... 16000 training simulations (+ fMRI vs EEG if fMRI is on)
```
Outputs are written to `results/milestone2/` (figures, `metrics.json`, `summary_table.md`). Results and timings:
`docs/milestone2_guide.md`. Script 06 needs `sbi`; on Windows it ran in a separate virtual environment.

## 8. Roadmap and status

| Step | What | Status |
|---|---|---|
| 1 | Setup, repo | prototype done |
| 2 | Toy NRE | done, all checks PASS (`01_toy_nre.py`) |
| 3 | Decisions: atlas, connectome, lead field | **open** (synthetic placeholder connectome in use) |
| 4 | Wilson-Cowan simulator | done and run; cross-check against VBI still to do |
| 5 | Observation models | fMRI done (off until milestone 3); EEG done with a placeholder lead field |
| 6 | Features | fMRI and EEG done |
| 7 | Dataset | 20,000 EEG simulations with (G, P, sigma) done (19 min, 0% failed) |
| 8 | NRE v1 | done and run (first G only with fMRI + EEG, now 3 parameters with EEG) |
| 9 | Three parameters (G, P, sigma) | done with EEG: CRPSS 0.71 / 0.77 / 0.77, calibrated; G-P trade-off found |
| 10 | fMRI only / EEG only / both | first version done for G only; milestone 3 for 3 parameters |
| 11 | Learned CNN encoders (Stage B) | open (GPU recommended) |
| 12 | Baselines | sbi NPE and rejection ABC done; optional VBI inference open |
| 13 | Real data (MPI-LEMON) | open |
| 14 | Optional extras (own MCMC, second model) | open |
| 15 | Report and final presentation | open |

Minimum deliverable if time is short: Steps 2, 4, 8, 9 and an fMRI-only real-data result.

## 9. Evaluation

Training health (validation BCE below 1.386), optimality (balancing sum), recovery (RMSE of the posterior mean), contraction
(posterior std / prior std), calibration (coverage of 50% / 90% intervals, rank histogram), EEG benefit table, baseline comparison,
and for real data a posterior predictive check. Calibration is the most important result.

## 10. Data and tools

- Real data: MPI-Leipzig Mind-Brain-Body (LEMON): https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html
  (paper: https://www.nature.com/articles/sdata2018308). fMRI and EEG are from separate sessions; we assume the same parameters explain both.
- VBI (cross-checks and baseline only): https://github.com/ins-amu/vbi . sbi (baseline only): https://github.com/sbi-dev/sbi .
- Inference code (network, loss, training loop, posterior) is implemented in this repository, not taken from sbi/VBI.

## 11. Caveats

The estimator is only reliable close to its training distribution; a confident posterior on real data does not prove the model is
right (use posterior predictive checks); Wilson-Cowan with a connectome is a strong simplification of the brain.

## 12. References

Cranmer, Brehmer, Louppe (2020), The frontier of simulation-based inference, PNAS. Hermans, Begy, Louppe (2020), Likelihood-free MCMC
with amortized approximate ratio estimators, ICML. Schneider et al., LF-BSR (mentor's work).
