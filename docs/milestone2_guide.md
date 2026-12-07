# Milestone 2 (Prototype, Wed 9.12.2026): guide, results, slides, team split

Written 7.12.2026. All numbers below come from real runs of the scripts in this repository (Windows, Python 3.10,
PyTorch 2.14 CPU, 16 threads). Your numbers can differ slightly on another machine, but the conclusions should not.

**Plan decided on 7.12:** Milestone 2 = **whole-brain model observed by EEG only**, and we infer **three parameters
theta = (G, P, sigma) together**. fMRI (Balloon-Windkessel) is already in the code but switched off (`fmri.enabled: false`);
it comes back in milestone 3 (fMRI vs EEG vs both).

## 0. What the milestone asks for, and where it is

Kick-off slide "2. Prototype": *implementation / explanation of the algorithm; running example of the architecture that
should solve the problem; baseline, sample of hyperparameters, first test.*

| Requirement | Where in the repo | Result |
|---|---|---|
| Algorithm (NRE) + derivation | `README.md` Section 2, `src/nre/` | toy check: posterior equals the exact answer (script 01, all PASS) |
| Running example of the milestone-1 architecture | `scripts/01b_minimal_single_node.py` | one node, P, 50k sims, Conv1D+LSTM: RMSE 0.084, calibrated |
| Running example on the real problem (whole brain, EEG, 3 parameters) | scripts 02-04 | G, P, sigma recovered, CRPSS 0.71 / 0.77 / 0.77, all 14 checks PASS |
| Baselines | scripts 06 (sbi NPE), 06b (rejection ABC), 07 (table) | NRE as accurate as NPE (within 2%), better calibrated; both far better than ABC |
| Sample of hyperparameters | script 05 (8 random settings, validation only); encoder comparison in 01b | table 3.6 |
| First test | scripts 04, 07, 08 | calibration, parameter trade-offs (G-P), simulation budget |

## 1. From milestone 1 to milestone 2 (the story for the talk)

Milestone 1 (11.11) presented: one Wilson-Cowan node, unknown P ~ U(0, 4), 2 s of 4-sensor EEG at 200 Hz,
50,000 simulations, NRE with a Conv1D+LSTM EEG encoder and Fourier features for P. The slide showed two posteriors.

Milestone 2 does three things:
1. **Implements and tests that exact design** (script 01b) with numbers: recovery, calibration, CRPSS, and a comparison
   with a simpler summary-feature encoder.
2. **Scales up to the real problem**: a whole-brain model (68 regions coupled by a connectome) observed by **EEG**
   (lead field, 62 channels, 20 s at 250 Hz, 10% sensor noise). Features: log relative band power (5 bands x 62 channels = 310).
3. **Infers three parameters together**: global coupling **G ~ U(0, 1)**, external input **P ~ U(0.5, 2)** and noise
   **sigma ~ U(0.2, 0.8)** (prior ranges chosen with a prior predictive check: 0% silent or saturated brains). The posterior is
   computed on a 40 x 40 x 40 grid. This shows which parameters EEG can tell apart (**identifiability**).

## 2. How to run it (exact commands)

Open a terminal in the repository folder (`D:\Simulation-Based-Inference-for-Brain-Activity`).
On our Windows machine the Python 3.10 installation already has everything except `sbi`:

```
py -3.10 -m pip install sbi          # once; only needed for script 06 (it keeps the installed torch/numpy)
py -3.10 scripts/run_milestone2.py   # runs everything in order, stops at the first error
```
`--from 04` starts later (e.g. when the dataset exists), `--skip 01b` skips a slow script. Logs: `results/milestone2/logs/`.
Results go to the folder in `paths.results` of `configs/prototype.yaml` (now `results/milestone2/`).
Another config file: `set SBI_CONFIG=configs/my.yaml` (PowerShell: `$env:SBI_CONFIG="configs/my.yaml"`) before running.
(WSL/conda users: `python` instead of `py -3.10`, see README Section 6.)

Step by step, with the time it took and what to check:

| Script | Time | What to check |
|---|---|---|
| `00_check_setup.py` | 5 s | ends with `SETUP OK` (sbi may say "optional") |
| `01_toy_nre.py` | 15 s | all 6 checks `PASS` |
| `01b_minimal_single_node.py` | 7 min | test loss < 1.386, coverage near 0.5 / 0.9, table `encoder_comparison.md` |
| `02_check_simulator.py` | 10 s | `simulator_check_eeg_G/P/sigma.png`; every parameter changes the band powers, each in a different pattern |
| `03_make_dataset.py` | 19 min | 20,000 simulations; `Failed/unusable simulations: 0.0%`; `prior_predictive_eeg.png` |
| `04_train_nre.py` | 2 min | 14 checks `PASS`; corner plots; trade-off numbers |
| `05_hyperparameter_sample.py` | 12 min | `hparam_sample.csv` (best setting is already in the config) |
| `06_baseline_sbi_npe.py` | 9 min | metrics printed, leakage about 11% |
| `06b_baseline_abc.py` | 1 min | metrics printed |
| `07_compare_results.py` | 2 s | `summary_table.md`, `comparison.png` |
| `08_modality_and_budget.py` | 2 min | `experiments/budget_table.md`, `budget.png` (modality part is skipped without fMRI) |

If `03` stops (closed terminal, crash), just start it again: it continues where it stopped.

## 3. Results

### 3.1 Toy problem (script 01): the method is correct
theta ~ N(0,1), x = theta + noise (std 0.5). At x = 1: learned posterior mean 0.803 / std 0.453, exact 0.800 / 0.447.
Learned logit vs exact log-ratio: mean error 0.03 where the posterior has mass. Balancing 0.995.

### 3.2 Milestone-1 setup (script 01b): one node, P, 50,000 simulations, test set 5,000

| encoder | weights | RMSE of P | contraction | coverage 50% | coverage 90% | CRPSS | test loss | balancing | training |
|---|---|---|---|---|---|---|---|---|---|
| MLP on 40 summary features | 34k | 0.107 | 0.090 | 0.48 | 0.90 | 0.909 | 0.405 | 0.995 | 0.4 min |
| **Conv1D + LSTM on raw 4 x 400 EEG** | 104k | **0.084** | 0.074 | 0.51 | 0.91 | **0.929** | 0.338 | 0.996 | 6.5 min |

New recordings with known P (Conv1D+LSTM): 0.5 -> 0.55 +- 0.09, 1.0 -> 0.97 +- 0.07, 2.0 -> 2.07 +- 0.07, 3.5 -> 3.50 +- 0.11.
The learned encoder beats the hand-made features and stays calibrated. (Prior range 0-4, prior std 1.15.)

### 3.3 Simulator check (script 02): every parameter leaves a different fingerprint in the EEG
One parameter is swept over its prior range, the other two stay in the middle. Spearman correlation of the
channel-averaged log relative band power with the swept parameter:

| parameter | delta | theta | alpha | beta | gamma |
|---|---|---|---|---|---|
| G | +0.94 | +0.54 | -0.26 | -0.94 | -0.94 |
| P | +0.20 | +0.66 | +0.26 | -0.54 | -1.00 |
| sigma | +1.00 | +1.00 | +0.31 | -0.94 | +0.37 |

G and P both move power from fast to slow bands (similar patterns, so expect a trade-off between them); sigma is the only one
that raises gamma. Dataset (script 03): 20,000 simulations in 19 minutes, 0% failed, no NaN.

### 3.4 Whole brain, EEG, (G, P, sigma) (scripts 04, 06, 06b, 07): 18,000 train+val, test set 2,000

| Metric (test set, average over G, P, sigma) | Own NRE | sbi NPE | Rejection ABC |
|---|---|---|---|
| RMSE / prior std (lower is better) | 0.281 | **0.266** | 0.409 |
| Contraction (posterior std / prior std) | 0.239 | 0.214 | 0.482 |
| Coverage 50% (ideal 0.50) | **0.479** | 0.460 | 0.608 |
| Coverage 90% (ideal 0.90) | **0.890** | 0.856 | 0.947 |
| CRPSS vs prior (higher is better) | 0.749 | **0.762** | 0.622 |
| Training time | 35 s | 94 s | none |
| Time for all 2000 test posteriors | 60 s | 414 s | 1 s |

Per parameter (own NRE): G RMSE 0.088 (CRPSS 0.713, cov90 0.90), P RMSE 0.109 (0.765, 0.89), sigma RMSE 0.050 (0.769, 0.88).
Per-parameter tables for all methods: `results/milestone2/summary_table.md`. NRE checks: test loss 0.136 (chance 1.386),
balancing 0.986, AUC 0.995, **all 14 checks PASS**.

Reading: our NRE and sbi NPE are about equally accurate (NPE about 2-5% better on RMSE/CRPSS); NPE is **overconfident**,
mostly for sigma (90% intervals contain the truth only 83% of the time, 50% intervals 42%), our NRE is close to calibrated
for all three. ABC is underconfident and clearly less accurate (it keeps 50 of 18,000 simulations, 0.28%).
NPE note: its flow puts 11% of its mass outside the prior box on average (thrown away); for 3 test recordings almost all of it,
which made sbi's own sampler take > 45 min, so script 06 now samples the flow directly in chunks.

### 3.5 Identifiability: the G-P trade-off (script 04, corner plots)
Average correlation between two parameters inside the posterior (2000 test recordings):

| pair | mean correlation | middle 80% of recordings |
|---|---|---|
| G - P | **-0.69** | -0.84 to -0.45 |
| G - sigma | -0.03 | -0.25 to +0.18 |
| P - sigma | +0.18 | -0.18 to +0.52 |

G and P trade off: "more coupling, less external input" gives almost the same EEG, because for one region the input from
the other regions (G x connectome x activity) and P add up. The corner plots (`nre/corner_test0.png`) show a diagonal band.
Both are still recovered (CRPSS 0.71 and 0.77) because the trade-off is not perfect. With fMRI (functional connectivity
follows the connectome only through G) we expect it to shrink: this is a concrete question for milestone 3.

### 3.6 Simulation budget (script 08, EEG, 500 test recordings)

| training simulations | 1000 | 2000 | 4000 | 8000 | 16000 |
|---|---|---|---|---|---|
| CRPSS G | 0.20 | 0.21 | 0.64 | 0.70 | 0.72 |
| CRPSS P | 0.50 | 0.49 | 0.72 | 0.75 | 0.76 |
| CRPSS sigma | 0.67 | 0.73 | 0.75 | 0.76 | 0.76 |
| mean coverage 90% | 0.91 | 0.90 | 0.91 | 0.88 | 0.88 |

sigma is learned from 1000 simulations; G (and P, through the trade-off) needs about 4000. Above 8000 the gain is small with
these features, so for more accuracy the next step is better features / encoders, not only more simulations.
Posteriors stay calibrated at every budget (wide when data are scarce, which is the honest answer).
Fairness detail: early stopping counts epochs, and small training sets have few gradient steps per epoch. With the same
patience the 4000 run stopped too early (G CRPSS 0.27 instead of 0.64), so script 08 scales patience and max_epochs with
16000 / n_train.

### 3.7 Hyperparameter sample (script 05, scored on validation only, never on test)
8 random settings of lr {3e-4, 1e-3, 3e-3}, weight decay {0, 1e-4, 1e-3}, batch {64, 128, 256}, hidden sizes {64, 128, 256}.
Validation loss 0.122-0.150, validation RMSE/prior std 0.270-0.289, CRPSS 0.741-0.756: the method is **not** very
sensitive to these choices. Best (now in `configs/prototype.yaml`): lr 3e-4, weight decay 0, batch 256, x_hidden 64,
head_hidden 64 (142 epochs, 35 s).

### 3.8 Things we tried that did not work (good to mention)
- **Adam weight decay bug**: the Conv1D+LSTM first stayed exactly at chance (loss 1.386). `Adam(weight_decay=...)` adds the
  decay to the gradient; the CNN/LSTM gradients are tiny at the start, so the decay dominated. Fix: **AdamW**.
- **EEG channel correlation (EEG FC) as extra features** to help G: no gain (G CRPSS 0.20 with vs 0.24 without, 3000 sims).
  With a lead field every channel sees many regions (volume conduction), so channel correlations mostly reflect the head
  geometry. Switched off (`eeg.fc: false`), code kept.

### 3.9 Earlier run (kept for milestone 3): fMRI + EEG, G only, 2000 simulations
Before the EEG-only decision we ran G alone with fMRI and EEG from the same simulation (results in
`results/prototype_G_fmri_eeg/`, not in git): RMSE of G fMRI only 0.062, EEG only 0.046, both 0.038; NRE CRPSS 0.87, NPE
overconfident (cov90 0.77). This is the first sign that the two data types add up; milestone 3 repeats it for 3 parameters.

## 4. Slide plan (10 minutes, about 8 slides)

| # | Slide | Content | Figure |
|---|---|---|---|
| 1 | Recap | problem + pipeline (theta -> Wilson-Cowan -> EEG -> ratio estimator -> posterior); what is new since M1 | redraw Tim's diagram |
| 2 | Algorithm | pairs (label 1 / 0), BCE, optimal classifier gives log r, posterior = prior x exp(logit), balancing check; 3D grid posterior | `toy/toy_check.png` |
| 3 | M1 architecture, running | one node, P; Conv1D+LSTM vs features table (3.2); AdamW bug | `minimal_single_node/cnn/example_posteriors.png`, `.../cnn/calibration.png` |
| 4 | Scaling up: whole brain + EEG, 3 parameters | 68 regions, connectome (placeholder), lead field 62 ch, band power; priors; fingerprints table 3.3 | `simulator_check_eeg_G.png`, `prior_predictive_eeg.png` |
| 5 | Results + identifiability | recovery, calibration, corner plot, G-P trade-off table 3.5 | `nre/recovery.png`, `nre/calibration.png`, `nre/corner_test0.png` |
| 6 | Baselines | table 3.4 | `comparison.png` |
| 7 | Hyperparameters + budget | 3.7 + 3.6 | `experiments/budget.png` |
| 8 | Limitations + next steps | section 6 + milestone-3 plan (fMRI back, real connectome/lead field) | |

All figures are in `results/milestone2/`.

## 5. Team split (3 people, until Wednesday)

Everyone first: pull, run `py -3.10 scripts/run_milestone2.py --skip 01b` (about 50 min, mostly script 03), check that you
get the same numbers. The data file is not in git; each person builds it once (or copy `data/wc_eeg_3param.h5`, 25 MB).

| | Person A: simulator and data | Person B: NRE (main method) | Person C: baselines and evaluation |
|---|---|---|---|
| Owns | `src/simulator`, `src/observation`, `src/features`, `src/params.py`, scripts 02, 03 | `src/nre`, scripts 01, 01b, 04, 05 | `src/baselines`, `src/eval`, scripts 06, 06b, 07, 08 |
| Before the talk | check the figures of 02/03; prepare slide 4; 3 sentences on why the connectome and lead field are placeholders and how the priors were chosen | slides 2, 3, 5; explain the derivation, the 3D grid, the G-P trade-off, the AdamW bug | slides 6, 7; explain CRPS/CRPSS, coverage, NPE leakage, the budget fairness detail |
| Presents | slides 1 and 4 | slides 2, 3 and 5 | slides 6, 7 (8 together) |

Rule: do not edit someone else's files without telling them; change numbers only in `configs/prototype.yaml`.

## 6. Honest limitations (say them before someone asks)

- **Connectome and lead field are synthetic placeholders** (roadmap Step 3: atlas, real connectome, MNE lead field with the
  62-channel LEMON layout). The identifiability results can change with the real ones.
- **EEG only** for now; fMRI is implemented but switched off until milestone 3.
- **One training seed**; differences of a few percent between NRE and NPE are inside seed-to-seed noise until checked with 3-5 seeds.
- **Slight overconfidence** for P and sigma (90% coverage 0.88-0.89 instead of 0.90). Remedies: an ensemble of 3-5 networks.
- **Grid posterior** (40 per dimension = 64,000 points): fine for 3 parameters, too expensive for many more
  (then importance sampling or MCMC on the learned ratio).
- CRPSS here is computed on the **parameters**. LF-BSR computes it on summary statistics of posterior-predictive
  simulations; that needs new simulations from posterior samples (planned for milestone 3).

## 7. Questions for Tim (last slide or the meeting)

1. Is (G, P, sigma) the right parameter set? Should we fix sigma (it is well identified but maybe not interesting) or add another
   (e.g. a time constant)?
2. The G-P trade-off: is it expected in his experience, and is "add fMRI to break it" the right milestone-3 test?
3. Which atlas / connectome does he recommend (VBI / TVB default)? And is a template-head MNE lead field fine for LEMON?
4. Should the main deep-learning comparison be Stage A (features) vs Stage B (Conv1D+LSTM on raw EEG) at 20k-50k simulations?
5. Does he want CRPSS on posterior-predictive summary statistics (like LF-BSR) in addition to the parameter-level metrics?

## 8. After the milestone (towards milestone 3, 20.01)

1. Step 3 decisions with Tim; real connectome and lead field; re-run 02 and 03.
2. Switch fMRI back on (`fmri.enabled: true`, `features.modalities: [fmri, eeg]`): fMRI vs EEG vs both for (G, P, sigma),
   does fMRI break the G-P trade-off? (script 08 part b runs automatically when the dataset has fMRI.)
3. Several seeds / ensembles; posterior predictive check; LF-BSR-style CRPSS.
4. Stage B on the whole brain: Conv1D encoders on raw EEG (the 01b encoder is ready in `src/nre/model.py`); dataset script must save raw EEG.
