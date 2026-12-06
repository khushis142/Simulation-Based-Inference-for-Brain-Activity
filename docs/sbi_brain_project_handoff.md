# Project Handoff: Neural Ratio Estimation for a Whole-Brain Wilson-Cowan Model (fMRI + EEG)

> Purpose of this file: give a new Claude chat full context so it can help me **write the code** for this project in VS Code. Everything below was agreed in earlier planning chats. Items marked **[OPEN]** are not decided yet.

---

## 0. How I want you to work with me (read first)

- I am a university student in a **deep learning lab course** (3 months). English is not my first language: use **simple, clear language**, avoid unnecessary jargon, and explain any jargon you do use.
- **Hand-hold me step by step.** Give small, numbered steps. For every step tell me: goal, what to do, libraries, input -> output, how I know it is good, what to do if it is not good.
- Give **complete, runnable code** in small pieces I can paste into VS Code, with a short explanation of what each part does. Tell me which file each piece goes into.
- After each step, tell me **what to check** (plots / numbers) before moving on. Do not let me skip validation steps.
- If something in this document is **[OPEN]**, ask me or propose a default and tell me what to confirm with my mentor.
- If you see an error in the plan below, tell me clearly instead of silently changing it.

---

## 1. Project in one paragraph

Whole-brain models (neural mass models coupled through a structural connectome) can simulate fMRI and EEG, but the likelihood p(data | parameters) is intractable. We train a neural network, a **ratio estimator**, on simulated data so that it can answer "which parameter values explain this recording, and how certain are we?" for any new recording without further simulation. We use **Neural Ratio Estimation (NRE)**. We start with **one model: Wilson-Cowan**, and use **both fMRI and EEG**. We finally apply it to real resting-state recordings (MPI-LEMON).

**Title:** Amortized parameter inference for a whole-brain Wilson-Cowan model from joint fMRI and EEG using Neural Ratio Estimation

**Research question:** Can a neural ratio estimator, trained only on simulations of a Wilson-Cowan whole-brain model, recover its parameters with calibrated uncertainty, and does adding EEG to fMRI make the posterior sharper (while staying calibrated)? Additional aim: can the trained estimator be applied to real resting-state recordings?

---

## 2. Mentor's expectations (hard constraints)

1. Make the **deep learning task** clear: algorithm, loss function, what happens during training, what happens after training, measure of success.
2. **Use NRE.**
3. **Start with only one model: Wilson-Cowan.** MCMC is nice but **not expected**.
4. Use **both fMRI and EEG**.
5. **Derive the ratio at optimality mathematically** (see Section 4).
6. Emphasize clearly what is happening during training and what is **input vs output**.
7. **Do not only use VBI / `sbi`.** I must **implement parameter inference myself** (network, loss, training loop, inference). `sbi` and VBI are only for cross-checks and baselines.
8. Milestone 1 (already prepared): problem + design, including the training objective and how it is used at inference.

---

## 3. Notation (keep consistent in all code and text)

| Symbol | Meaning |
|---|---|
| theta (θ) | Wilson-Cowan parameters we infer. Start with G only, then (G, P, sigma) |
| x | observation: fMRI (BOLD) and EEG, or features computed from them |
| p(θ) | prior (uniform ranges) |
| l(θ, x) | network output (a logit, one scalar per pair) |
| r(θ, x) | ratio p(x given θ) / p(x) = exp(l) at optimality |

Parameters: **G** = global coupling (how strongly regions drive each other), **P** = constant external drive, **sigma** = noise strength.

---

## 4. Deep learning task and math

### 4.1 Task
**Binary classification (contrastive learning):** "Does this θ belong to this recording x?"

- **Input:** a pair (θ, x).
- **Output:** one logit l(θ, x).
- **Positive pairs (label 1):** (θ_i, x_i), a simulation's own parameters and data.
- **Negative pairs (label 0):** (θ_j, x_i), j != i. In practice: inside each mini-batch, **randomly permute the θ's** to make negatives. Re-shuffle in every batch.
- **Loss:** binary cross-entropy (BCE) on logits:
  `L = -mean[log sigmoid(l(θ, x))] over positives - mean[log(1 - sigmoid(l(θ, x)))] over negatives`
  PyTorch: `F.binary_cross_entropy_with_logits` twice (target 1 for positives, 0 for negatives), summed.
- **Chance level of this summed loss:** 2*ln 2 = 1.386. Clearly below = it learned something.

### 4.2 Derivation of the optimal classifier (must be shown mathematically)
Labels are equally likely. Positive pairs come from the joint p(θ, x) = p(x|θ) p(θ). Negative pairs come from the product of marginals p(θ) p(x). With d = sigmoid(l), the population loss is

`L(d) = - integral integral [ p(θ,x) log d + p(θ) p(x) log(1 - d) ] dθ dx`

For each fixed (θ, x) let a = p(θ,x), b = p(θ) p(x). Minimize pointwise f(d) = -a log d - b log(1-d):

- f'(d) = -a/d + b/(1-d) = 0  =>  **d\* = a / (a + b)**
- f''(d) = a/d^2 + b/(1-d)^2 > 0, so it is a minimum.

Then `d*/(1-d*) = a/b = p(θ,x) / (p(θ) p(x)) = p(x|θ) / p(x) = r(θ, x)`. Since d = sigmoid(l), d/(1-d) = exp(l), hence

**l\*(θ, x) = log r(θ, x) = log [ p(x|θ) / p(x) ]**

By Bayes' rule: **p(θ | x) = p(θ) * r(θ, x) = p(θ) * exp(l\*(θ, x))**.

The intractable likelihood and evidence never appear alone, only their ratio, which the classifier learns.

### 4.3 Optimality diagnostic ("balancing condition")
For the optimal d\*: E_joint[d*] + E_marginal[d*] = integral of a = 1. So on held-out data, mean(sigmoid(l)) over true pairs + mean(sigmoid(l)) over shuffled pairs should be about **1** (accept roughly 0.95 to 1.05). Implement this myself as a diagnostic.

### 4.4 Training (once, on simulations only)
1. Sample θ_i ~ prior, simulate x_i, compute features / signals.
2. Split 80% train / 10% validation / 10% test (test never used for tuning).
3. Standardize x and scale θ to [0, 1] (fit scalers / PCA on **training data only**).
4. Each mini-batch: B true pairs + B shuffled pairs -> logits -> BCE -> backprop (all network parts trained end to end).
5. Adam, lr 1e-3, batch about 512, up to 200 epochs, early stopping on validation loss (patience about 15), weight decay about 1e-4.

The network never sees real data and never sees a likelihood.

### 4.5 Inference (after training; network frozen)
For an observation x_obs: **posterior(θ | x_obs) is proportional to p(θ) * exp(l(θ, x_obs))**. Own implementation, no library:

- **Grid** (1 to 2 parameters; for 3 parameters about 40x40x40 grid): evaluate logits on the grid, add log prior, softmax to normalize.
- **Importance resampling** (3+ parameters): draw θ from the prior, weights w = exp(l), resample proportionally. Check effective sample size ESS = (sum w)^2 / sum w^2. If tiny, use the grid.
- **MCMC (Metropolis-Hastings) is OPTIONAL**, an extension only.

Training is done once. Every new recording is then answered quickly (amortized).

---

## 5. Network architecture

Four parts. Three encoders each turn one input type into a **64-number embedding**; the final MLP joins them and outputs one logit.

```
theta (3 numbers, scaled to [0,1]) --> [theta-encoder, MLP]  --> 64 --+
fMRI (features or time series)     --> [fMRI encoder]        --> 64 --+--> concat (192) --> [Final MLP] --> 1 logit
EEG  (features or time series)     --> [EEG encoder]         --> 64 --+
```

- **theta-encoder (MLP):** 3 -> 64 (e.g. 3 -> 64 -> 64). Gives the network a richer, non-linear description of the settings.
- **Final MLP (head):** 192 -> 128 -> 1. This is where the match / mismatch decision is made. GELU or ReLU, weight decay.

### Stage A (first version): MLP encoders on hand-made summary features
Resting-state activity is driven by random noise, so the exact wiggles carry no information about θ; **statistics** of the signal do. So start with features:

- **fMRI features (about 50 to 60 numbers):** functional connectivity (FC = correlation between every pair of regions), upper triangle (68 regions -> 2278 numbers) reduced with **PCA to about 50**; plus mean FC, FC std, correlation between FC and structural connectome C, power in the 0.01 to 0.1 Hz band. Encoder: MLP features -> 128 -> 64.
- **EEG features (about 310 numbers):** Welch power spectrum per channel, summed into 5 bands (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-40 Hz), **log power**, 62 channels x 5 bands. Encoder: MLP 310 -> 128 -> 64.

### Stage B (the main "deep learning" part): learned CNN encoders on raw signals
- **fMRI encoder:** 1D-CNN. BOLD (regions x about 600 time points), regions as channels, convolution over time (kernel about 5 to 9, strides to shrink time), **global average pooling over time** -> 64 numbers. Alternative: small 2D-CNN on the FC matrix as an image.
- **EEG encoder:** same pattern, 62 EEG channels as input channels, raw (downsampled) EEG -> 64 numbers.
- Same head, loss and training as Stage A. Needs more simulations (50k+) and raw time series saved (shorten segments / lower sampling rate to save space).
- Optional comparison: GRU encoder. Transformers are **not** recommended (small data, long EEG sequences, hard to tune).
- Compare Stage A vs Stage B at equal numbers of simulations. Any outcome (B better / equal / worse) is reportable.

---

## 6. Simulation and data pipeline

### 6.1 Wilson-Cowan whole-brain model
One common form (**check against VBI's version and use literature/VBI values for the fixed constants**). For region i:

```
tau_E * dE_i/dt = -E_i + S( w_EE*E_i - w_EI*I_i + G * sum_j C_ij * E_j + P ) + sigma * noise
tau_I * dI_i/dt = -I_i + S( w_IE*E_i - w_II*I_i )
```
S = sigmoid, C = structural connectome (normalize, e.g. divide by max), noise = white noise.

- Implement myself in **PyTorch, Euler-Maruyama**, **batched over many θ at once on GPU**. dt about 1 to 2 ms, simulate a few minutes of brain time, discard the first about 10 s (transient), save E(t) at a lower rate.
- Interface: `simulate_wc(theta[B,3], C, n_steps, dt, save_every) -> E[B, regions, time]`.
- Cross-check against VBI's Wilson-Cowan (compare averages: mean inter-region correlation, power spectrum; not exact traces because of noise).

### 6.2 Observation models
- **fMRI:** Balloon-Windkessel applied to E(t) (standard equations/constants from Stephan et al. 2007, or copy from VBI/TVB; do not re-derive), sample at TR (about 1.4 s for LEMON, **verify**), band-pass 0.01 to 0.1 Hz, z-score each region -> BOLD (regions x about 600).
- **EEG:** EEG(t) = L @ E(t) with lead field L (62 channels x regions), add small sensor noise, band-pass 1 to 40 Hz, downsample (e.g. 250 Hz), average reference -> EEG (62 x T).

### 6.3 Priors / parameters
- Start by inferring **G only** (P, sigma fixed). Then **(G, P, sigma)** with uniform priors on ranges where simulations are stable and behavior is varied (check with a prior predictive check: plot features of a few hundred prior samples). Scale θ to [0, 1] for the network.
- Local weights, time constants and Balloon-Windkessel constants: fixed from literature/VBI.

### 6.4 Dataset
- Sizes: **2,000** (code test), **20,000** (main), **50,000+** (CNN encoders). Save to HDF5 (`h5py`). Keep raw time series for a subset (or for the CNN set).
- Aim for < 5% failed/unusable simulations. No NaN/inf.

### 6.5 Decisions that must match each other **[OPEN, confirm with mentor]**
1. **Atlas** (e.g. 68 or 100 regions): the *same* atlas for connectome, fMRI region signals, and EEG lead field.
2. **Structural connectome C:** easiest start is a ready-made one that VBI / The Virtual Brain provides. Check which atlas VBI's examples use, then match real-data processing to it.
3. **EEG lead field L:** compute with MNE-Python from a template head model and the 62-channel LEMON layout.

---

## 7. Evaluation plan

| Level | Measure | Good looks like |
|---|---|---|
| Training health | validation BCE, accuracy, AUC | BCE clearly below 1.386. Accuracy/AUC are only sanity checks; 100% is **not** expected (similar θ give similar data) |
| Optimality | balancing sum | about 0.95 to 1.05 |
| Recovery (simulated test set, about 500 sims) | RMSE of posterior mean vs true θ | points near the diagonal; RMSE decreases with more data (2k, 5k, 20k) |
| Contraction | posterior std / prior std | clearly < 1 (if a parameter stays as wide as the prior it is not identifiable: a valid finding) |
| **Calibration (most important)** | coverage of 50% and 90% credible intervals; rank histogram (simulation-based calibration) | about 50% / 90% (within about 5 to 10 points); flat rank histogram |
| EEG benefit | table: fMRI only vs EEG only vs both, per parameter (RMSE, contraction, coverage) | "both" at least as sharp as the best single modality **and** still calibrated |
| Baseline | `sbi` NPE on the same features and same training set | my own NRE in the same range |
| Real data | real features inside the simulated range; posterior predictive check; stability over seeds | real features fall inside the spread of simulations from the posterior |

If overconfident (coverage too low): more data, weight decay, ensemble of 3 to 5 networks. If underconfident: train longer / bigger network. If the posterior is flat: features carry little information about the parameter, or the parameter has no effect on the simulation.

---

## 8. Step-by-step roadmap (about 12 weeks)

| Step | What | Tools | Output / check |
|---|---|---|---|
| 1. Setup (about 2 days) | conda env python 3.10, `pip install torch numpy scipy matplotlib scikit-learn mne nilearn nibabel h5py tqdm sbi vbi`; git repo with folders `src/ simulator/ observation/ features/ nre/ eval/ scripts/ notebooks/ data/ results/ configs/`; seeds + config files; check GPU | | `import torch, mne, sbi, vbi` works |
| 2. **Toy NRE** (about 1 week) | own NRE on toy problem: theta ~ N(0,1), x = theta + noise, noise std s = 0.5. Exact posterior: mean = x/(1+s^2), var = s^2/(1+s^2); for x = 1: mean 0.8, std 0.447. MLP 2->64->64->1, BCE, grid inference | PyTorch | loss < 1.386; posterior mean/std match the exact values; learned logit vs exact logit `log N(x; theta, s^2) - log N(x; 0, 1+s^2)` on the diagonal; balancing about 1. **Do not continue until this works** |
| 3. Decisions (about 3 days) | atlas, connectome, lead field (Section 6.5) | mentor | one written decision document |
| 4. Wilson-Cowan simulator (about 1.5 weeks) | batched PyTorch Euler-Maruyama | torch | no NaN in > 95% of sims; traces look alive; features change with G; matches VBI on averages |
| 5. Observation models (about 1 week) | Balloon-Windkessel, lead field | scipy, mne | BOLD slow (< 0.1 Hz), EEG 1 to 40 Hz, shapes correct (BOLD N x about 600, EEG 62 x T), plausible vs a real LEMON subject |
| 6. Features (about 1 week) | FC + PCA etc., Welch band power | numpy, scipy.signal.welch, sklearn | features vary clearly with θ; no NaN; similar scale after standardizing; PCA/scalers fit on train only |
| 7. Dataset (about 1 week) | prior predictive check, simulate, features, HDF5, 80/10/10 split | h5py | < 5% failures; sane histograms |
| 8. **NRE v1: G only, fMRI features** (about 1 week) | architecture Section 5 Stage A with theta 1 -> 64 | torch | metrics table in Section 7; grid posterior; more data -> lower RMSE |
| 9. Three parameters (G, P, sigma) (about 1 week) | theta-encoder 3 -> 64; 3D grid or importance resampling | torch | per-parameter RMSE / contraction / coverage; corner plots; identifiability |
| 10. Add EEG (about 1 week) | three experiments: fMRI only, EEG only, both; same data and budget | torch | comparison table |
| 11. Learned CNN encoders (about 1.5 weeks) | Stage B, 50k+ sims | torch | Stage A vs B at equal data; training time; watch overfitting |
| 12. Baselines (about 1 week) | `sbi` NPE (normalizing flow, loss = negative log-likelihood of true θ) on same features; optional VBI inference | sbi, vbi | same metrics as NRE |
| 13. **Real data** (about 2 weeks) | LEMON preprocessed fMRI (nibabel/nilearn, atlas region signals, 0.01 to 0.1 Hz, z-score) and preprocessed EEG (MNE, likely EEGLAB format); **identical** feature code, scalers and PCA (fitted on simulation training data); grid posterior | | real features inside simulated range; posterior predictive check; seed stability; per-subject differences |
| 14. Optional | own Metropolis-Hastings; second model (e.g. Hopf) with model selection (model as extra input); ensemble of ratio estimators | | only if time remains |
| 15. Report + final presentation (about 1.5 weeks) | structure: problem, method + derivation, pipeline, experiments (tables for steps 2, 8, 9, 10, 11, 12), real data, limitations, conclusion | | |

**Minimum deliverable if time is short:** Steps 2, 4, 8, 9 and an fMRI-only real-data result. Cut in this order: Step 14, GRU comparison, EEG in Step 13.

**Steps without deep learning:** 1, 3, 4, 5, 6, 7, 15. The network appears in Steps 2, 8, 9, 10, 11 (and 12 for the NPE baseline).

---

## 9. Data and tools

- **Real data: MPI-Leipzig Mind-Brain-Body (LEMON):** 227 healthy adults, resting-state fMRI, structural/diffusion MRI, 62-channel resting-state EEG (raw and preprocessed). Page: https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html . Paper: https://www.nature.com/articles/sdata2018308 . Data on AWS S3 `fcp-indi/data/Projects/INDI/MPI-LEMON` and direct downloads from the page.
- **Assumption to state openly:** in LEMON, fMRI and EEG come from the same people at rest but in **separate sessions**; we assume the same parameters explain both.
- **VBI (Virtual Brain Inference):** https://github.com/ins-amu/vbi , paper https://elifesciences.org/articles/106194v1 . Use for simulator cross-checks and baseline only.
- **`sbi`:** https://github.com/sbi-dev/sbi . Baseline (NPE) only.
- **Libraries:** `torch`, `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `mne`, `nibabel`, `nilearn`, `h5py`, `tqdm`.

---

## 10. Caveats to keep in mind

- The ratio estimator is only as good as its training. For θ or data far from the training distribution it can be wrong. Hence calibration checks and the real-data "inside simulated range" check.
- A confident posterior on real data does **not** prove the model is right. The posterior predictive check is the protection; report mismatches honestly.
- Wilson-Cowan with a connectome is a strong simplification of the real brain.

---

## 11. Related papers (already read by me; no need to re-explain)

1. Cranmer, Brehmer, Louppe (2020), "The frontier of simulation-based inference", PNAS.
2. Hermans, Begy, Louppe (2020), "Likelihood-free MCMC with amortized approximate ratio estimators", ICML (NRE + MCMC, balancing diagnostic).
3. Schneider et al., LF-BSR (mentor's paper on tumor-growth equations; **private, please do not distribute**). It uses the same recipe: prior -> simulator -> ratio estimator (classifier on true vs shuffled pairs, BCE) -> MCMC, judged by calibration (CRPSS).

---

## 12. What I want from you in the coding chat

Start at **Step 1 and Step 2**. First: help me set up the environment and repository structure in VS Code, then write the toy NRE (Step 2) with training loop, validation split, grid inference, and the checks listed above. Then guide me through Steps 3 to 15 one at a time, waiting for my results before moving on.
