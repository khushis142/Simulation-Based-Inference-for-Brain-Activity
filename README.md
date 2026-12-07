# Amortized parameter inference for a whole-brain Wilson-Cowan model from joint fMRI and EEG using Neural Ratio Estimation

University deep learning lab course project (3 months). Simulation-based inference (SBI) for brain activity.

**Research question:** Can a neural ratio estimator, trained only on simulations of a Wilson-Cowan whole-brain model,
recover its parameters with calibrated uncertainty? Does adding EEG to fMRI make the posterior sharper (while staying calibrated)?
Can the trained estimator be applied to real resting-state recordings (MPI-LEMON)?

> Status: this branch preserves the milestone-1 joint fMRI + EEG pipeline and adds milestone-2 three-parameter NRE,
> sbi NPE / rejection ABC baselines, and budget/modality experiments. The current config is joint fMRI + EEG with 2,000
> simulations. The 20,000-simulation results in the milestone-2 guide are from the earlier EEG-only configuration;
> they are not results for this joint setup. The joint dataset run and its calibration checks remain pending.
> Full planning document: `docs/sbi_brain_project_handoff.md`. Project notes for Claude: `CLAUDE.md`.
> For a human-oriented walkthrough of the design, architecture, code flow, and files, see `explanation.md`.

---

## 1. The idea in simple words

A whole-brain model (neural mass model + structural connectome) can **simulate** fMRI and EEG, but we cannot write down the
likelihood p(data | parameters). So we **train a neural network on simulations** to answer: "which parameter values explain this
recording, and how sure are we?" Training happens once (amortized); every new recording is then answered in milliseconds.

## 2. Deep learning task (Neural Ratio Estimation, NRE)

| | |
|---|---|
| Task | Binary classification: "does this theta belong to this recording x?" |
| Input | a pair (theta, x). theta = Wilson-Cowan parameters, x = fMRI and/or EEG features |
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
theta (scaled to [0,1]) --> [theta-encoder MLP]   --> 64 --+
fMRI features           --> [fMRI encoder MLP]    --> 64 --+--> concat --> [final MLP] --> 1 logit
EEG features            --> [EEG encoder MLP]     --> 64 --+
```
Stage A (current): MLP encoders on hand-made summary features. The model also includes a Conv1D+LSTM encoder for
raw EEG experiments.

## 4. Simulation pipeline

1. Wilson-Cowan whole-brain model, own PyTorch implementation (Euler-Maruyama, many parameter sets at once).
2. fMRI: Balloon-Windkessel model, sampled at TR, band-pass 0.01-0.1 Hz, z-score per region.
3. EEG: sample a short, high-rate window from the same neural simulation, project through the configured lead field,
   and add sensor noise. The default lead field is synthetic and is not suitable for real-data claims.
4. Features: fMRI FC reduced by PCA plus scalar summaries; EEG log-relative band power per sensor (see `src/features/`).
5. Parameters: G (global coupling), P (external drive), sigma (noise). The configured prototype infers all three.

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
  observation/              fMRI Balloon-Windkessel and EEG lead-field projection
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
python scripts/02_check_simulator.py      # Steps 4-6: sweep all three parameters on 18 brains; inspect both modalities
python scripts/03_make_dataset.py         # Step 7: 2000 joint fMRI + EEG simulations -> data/*.h5 (can be stopped and restarted)
python scripts/04_train_nre.py            # Step 8: train + test our NRE
python scripts/05_hyperparameter_sample.py  # small hyperparameter sample, scored on validation data
python scripts/06_baseline_sbi_npe.py     # baseline: sbi NPE on the same data
python scripts/06b_baseline_abc.py        # baseline: rejection ABC on the same data
python scripts/07_compare_results.py      # table + figure: own NRE versus both baselines
python scripts/08_modality_and_budget.py  # budget experiment; compare fMRI / EEG / both on the same joint dataset
```
The configured dataset contains both modalities. NRE, NPE, and ABC outputs are stored under
`results/milestone2/{nre,npe,abc}/`; comparison outputs are in `results/milestone2/`.
Use `--modalities fmri` or `--modalities eeg` with scripts 04–07 to run a single-modality comparison from the same
dataset. Script 03 is resumable, but use a new `paths.dataset` when changing simulator, prior, or modality settings.
Start with the configured 2,000 simulations and benchmark generation time before increasing the dataset.

## 8. Roadmap and status

| Step | What | Status |
|---|---|---|
| 1 | Setup, repo | prototype done |
| 2 | Toy NRE | done, all checks PASS (`01_toy_nre.py`) |
| 3 | Decisions: atlas, connectome, lead field | **open** (synthetic placeholder connectome in use) |
| 4 | Wilson-Cowan simulator | 18-simulation joint fMRI/EEG check passed; cross-check against VBI still to do |
| 5 | Observation models | fMRI and synthetic-lead-field EEG implemented; real lead field open |
| 6 | Features | fMRI and EEG summary features implemented |
| 7 | Dataset | joint fMRI + EEG generator retained; current 2,000-simulation run pending |
| 8 | NRE | three-parameter and multi-modality code implemented; joint run and calibration pending |
| 9 | Three parameters (G, P, sigma) | 3D grid inference implemented; EEG-only milestone-2 results exist; validate jointly |
| 10 | fMRI only / EEG only / both | all three modes supported; run the comparison on the same joint dataset |
| 11 | Learned CNN encoders (Stage B) | open (GPU recommended) |
| 12 | Baselines | multi-parameter sbi NPE and rejection ABC implemented; joint-modality benchmark pending |
| 13 | Real data (MPI-LEMON) | open |
| 14 | Optional extras (own MCMC, second model) | open |
| 15 | Report and final presentation | open |

Minimum deliverable if time is short: Steps 2, 4, 8 and 9 on simulated data; real-data work still requires the final atlas,
connectome, and MNE-derived lead field.

## 9. Evaluation

Training health (validation BCE below 1.386), optimality (balancing sum), recovery (RMSE of the posterior mean), contraction
(posterior std / prior std), calibration (coverage of 50% / 90% intervals, rank histogram), modality comparison, baseline comparison,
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
