# How this project works

This guide explains the project from the research question down to the individual files. It is for a reader who wants to
understand what the code is doing, why the parts are there, and how information moves through the system.

For the agreed project plan and milestone history, see [docs/sbi_brain_project_handoff.md](docs/sbi_brain_project_handoff.md)
and [docs/milestone2_guide.md](docs/milestone2_guide.md). For setup commands and the short project overview, see
[README.md](README.md).

## 1. The project in one paragraph

The project asks whether we can infer parameters of a whole-brain Wilson-Cowan model from simulated brain recordings.
The model has three parameters of interest: **G**, the strength of communication between brain regions; **P**, external
input to the regions; and **sigma**, the strength of random neural noise. Given a parameter setting, the simulator produces
neural activity, then observation models turn that activity into fMRI and EEG. We train a neural network to distinguish a
correct parameter-recording pair from a mismatched pair. From the network's score we estimate a posterior distribution:
which parameter settings could have produced an observed recording, and how uncertain are we?

The default experiment uses **both fMRI and EEG**. They are generated from the same simulated neural activity, but each has
its own observation model and features. The simulator and neural ratio estimator (NRE) are implemented in this repository.
The `sbi` package and rejection ABC are comparison baselines, not the project's main inference implementation.

## 2. Important words and symbols

| Name | Plain-language meaning |
|---|---|
| `theta` (θ) | The parameters being inferred. In the current configuration, `theta = (G, P, sigma)`. |
| `x` | The observation. During training this is usually a list of feature arrays, one for each selected modality. |
| Prior `p(theta)` | The range of parameter values allowed before looking at a recording. Each current parameter has a uniform prior. |
| Likelihood `p(x given theta)` | How probable the recording would be for a parameter setting. It is not available as a formula for this simulator. |
| Ratio `r(theta, x)` | `p(x given theta) / p(x)`. NRE learns this ratio without separately calculating the likelihood or evidence. |
| Logit `l(theta, x)` | The network's real-valued score for a parameter-recording pair. At the ideal solution it is `log r(theta, x)`. |
| Posterior `p(theta given x)` | The distribution over parameter values after seeing a recording. It represents both an estimate and its uncertainty. |
| Feature | A compact number calculated from a signal, such as a pairwise correlation or EEG band power. |
| Amortized inference | Train once using simulations, then use the trained network to infer parameters for new recordings without re-running the simulator for each one. |

## 3. Overall flow

The main workflow is:

```text
YAML configuration
      |
      v
sample theta = (G, P, sigma) from prior ranges
      |
      v
batched Wilson-Cowan simulation over brain regions
      |
      +------------------------------+
      |                              |
      v                              v
fMRI observation                 EEG observation
Balloon-Windkessel               lead-field projection
sample at TR                     sample at high rate + noise
      |                              |
      v                              v
FC + scalar features             log-relative band-power features
      +---------------+--------------+
                      |
                      v
             HDF5 simulation dataset
                      |
                      v
       split data; fit PCA/scalers on train only
                      |
                      v
        train NRE using true and mismatched pairs
                      |
                      v
 evaluate logits over a parameter grid for each x
                      |
                      v
       posterior samples, metrics and plots
```

In the configured joint run, the simulator creates **one neural trajectory** for each parameter setting. Both fMRI and EEG
are derived from it. This matters: the two modalities are not generated from unrelated parameter draws.

## 4. The forward model: from parameters to simulated features

### 4.1 Parameters and priors

The simulator interface always accepts a row with three values in this fixed order:

```text
theta = [G, P, sigma]
```

The current prior ranges in [configs/prototype.yaml](configs/prototype.yaml) are:

* `G`: uniform from 0 to 1.
* `P`: uniform from 0.5 to 2.
* `sigma`: uniform from 0.2 to 0.8.

All three are inferred by default. A parameter not listed in `prior.infer` is held fixed using the configured simulator
values. `src/params.py` handles this distinction and draws parameter batches.

### 4.2 Wilson-Cowan whole-brain simulation

The Wilson-Cowan model has two activity values per region: excitatory activity `E` and inhibitory activity `I`. Each region
updates based on its local activity and the activity arriving from other regions. The global coupling `G` controls how
strongly the structural connectome `C` couples regions; `P` adds external drive; `sigma` scales the random input to the
excitatory population.

In simplified form, the update equations for region `i` are:

```text
tau_E * dE_i/dt = -E_i + S(w_EE*E_i - w_EI*I_i + G*sum_j(C_ij*E_j) + P) + sigma*noise
tau_I * dI_i/dt = -I_i + S(w_IE*E_i - w_II*I_i)
```

`S` is a sigmoid that keeps activity bounded. `tau_E` and `tau_I` are time constants, `w` values are local connection
weights, and `C_ij` describes the structural connection from region `j` to region `i`. The weights and time constants are
fixed by the configuration; the prototype infers `G`, `P`, and `sigma`.

`src/simulator/wilson_cowan.py` implements the equations in PyTorch and advances them with Euler-Maruyama steps. It can
simulate many parameter settings at once. The result is a time series of excitatory activity for all regions. The simulator
also supports separate slow, averaged output for fMRI and a high-rate EEG capture window.

The default uses 68 regions and a 2 ms integration step. The slow activity is averaged into 0.1-second samples before the
fMRI observation model. For the configured joint run, the 20-second EEG window begins after the fMRI warm-up, so it comes
from the same run as the BOLD signal.

The structural connectome determines the pattern of connections between regions. If no real matrix is provided,
`src/simulator/connectome.py` creates a **synthetic placeholder**. It is useful for developing and testing the pipeline,
but it is not an anatomical connectome and cannot support real-anatomy conclusions.

`src/simulator/settings.py` converts times and sample rates in the YAML file into integer simulator steps. It checks that
the requested fMRI and EEG sampling times align with the simulator step size.

### 4.3 Turning neural activity into fMRI and EEG

**fMRI path**

1. `src/observation/fmri.py` passes neural activity through a Balloon-Windkessel hemodynamic model. This approximates how
   neural activity changes blood flow, blood volume, and the BOLD signal.
2. The BOLD signal is sampled at the configured repetition time (TR). The prototype retains 300 fMRI samples at 1.4
   seconds per sample, after a 30-second warm-up.
3. `src/features/fmri_features.py` computes functional connectivity (FC): correlations between each pair of regions.
   The upper triangle of the correlation matrix is stored, since the matrix is symmetric. Four additional summaries are
   stored: mean FC, FC standard deviation, correlation of FC with structural connectivity, and a low-to-high frequency
   power ratio.
4. The FC vector is later compressed by PCA. The four summaries are appended to the PCA values.

**EEG path**

1. `src/observation/eeg.py` maps regional activity to sensors using a lead field `L` (channels by regions), adds sensor
   noise, removes channel offsets, and applies average reference.
2. `src/features/eeg_features.py` calculates Welch power in five frequency bands for each channel: delta, theta, alpha,
   beta, and gamma. The stored features are log-relative band powers: each band's power divided by total 1–40 Hz power.
   This makes them less sensitive to arbitrary overall signal scale.
3. An optional EEG channel-correlation feature is available, but `eeg.fc` is false by default.

When `eeg.leadfield_path` is unset, the code uses a **synthetic placeholder lead field**. It is not computed from a real
head model. Both the connectome and lead field must be replaced with anatomy-matched real inputs before making real-data
claims.

`src/forward.py` connects these pieces. For each batch of `theta`, it calls the simulator, creates enabled modalities,
computes their features, and marks simulations invalid if they contain non-finite values, frozen activity, saturation, or
bad observation features. The dataset generator stores summary features, not raw BOLD or EEG time series. Raw signals can
be retained temporarily by simulator-check code.

## 5. The generated dataset and preprocessing

`scripts/03_make_dataset.py` is the bridge between the forward model and machine learning:

1. Draws `theta` values from the configured prior.
2. Simulates them in batches and computes enabled fMRI/EEG features.
3. Writes the results to an HDF5 file at `paths.dataset`.
4. Stores an `n_done` progress counter, allowing a stopped generation run to resume.
5. Reports invalid-simulation rate and writes prior-predictive plots. These plots show which features change as each
   parameter changes.

The HDF5 file contains `theta`, a `valid` flag, and feature arrays for the enabled modalities. Typical arrays are:

* `fc_up`: upper-triangle fMRI functional connectivity.
* `scalars`: four fMRI summary features.
* `eeg_bp`: EEG band powers.
* `eeg_fc`: optional EEG channel correlations.

`src/features/preprocess.py` loads this file, makes the train/validation/test split, scales parameter values to `[0, 1]`,
and transforms features. The current split is 80% train, 10% validation, and 10% test. PCA and standardization are fitted
using **training data only**. This prevents information from validation or test recordings leaking into model training.
The transform then applies those fitted values to all splits.

In the default configuration, fMRI gives 50 PCA scores plus four scalars (54 inputs). EEG gives 62 channels times five
bands (310 inputs). `src/pipeline.py` prepares these arrays consistently for NRE and the baselines. It can select fMRI,
EEG, or both from the same saved joint dataset.

## 6. Neural Ratio Estimation: the main neural network

### 6.1 What the network learns

The network receives a pair:

```text
(theta, x) -> one logit l(theta, x)
```

For a **positive** pair, the parameters and recording came from the same simulation: `(theta_i, x_i)`.
For a **negative** pair, the recording is paired with another simulation's parameters: `(theta_j, x_i)`, where `j != i`.
The training code creates negatives by randomly re-pairing parameter rows inside each shuffled mini-batch.

The label answers: “Do these parameters belong with this observation?” The network is not trained to output `G`, `P`, or
`sigma` directly. Instead, it learns a score that can be converted into a posterior after training.

### 6.2 Why this estimates a posterior

Positive pairs are drawn from the joint distribution `p(theta, x)`. Negative pairs are drawn from the product of the
marginals `p(theta) p(x)`. With equally likely labels, the optimal classifier probability is:

```text
d*(theta, x) = p(theta, x) / [p(theta, x) + p(theta)p(x)]
```

The odds of this classifier are:

```text
d* / (1 - d*) = p(x given theta) / p(x) = r(theta, x)
```

Since classifier odds equal `exp(logit)`, the optimal network logit is `log r(theta, x)`. Bayes' rule then gives:

```text
p(theta given x) = p(theta) * exp(l(theta, x))
```

The formula is exact for an ideally trained classifier. In practice the network has finite data and capacity, so the
posterior is approximate and must be checked for accuracy and calibration.

### 6.3 Network structure

The current summary-feature model is a **multi-branch encoder**:

```text
scaled theta ----------------------> theta MLP -----------+
fMRI feature vector (if selected) -> fMRI MLP -----------+--> concatenate --> head MLP --> logit
EEG feature vector (if selected) --> EEG MLP ------------+
```

Each branch turns its input into an embedding. The embeddings are concatenated, and the head produces one scalar logit.
The dimensions and hidden sizes are configured in [configs/prototype.yaml](configs/prototype.yaml). When both modalities
are used, the model has a distinct encoder for fMRI and for EEG; it does not flatten them into one undifferentiated
feature vector.

`src/nre/model.py` contains:

* `RatioNet`: the multi-input ratio network and methods to encode `theta`, encode each observation modality, and score a
  pair.
* `FourierThetaEncoder`: an optional parameter encoder that adds sine/cosine features. This was used for the milestone-1
  one-parameter example.
* `ConvLSTMEncoder`: an optional Conv1D-plus-LSTM raw-signal encoder. The whole-brain default workflow currently uses
  summary features, not this raw-signal encoder.

### 6.4 Training and checks

`src/nre/train.py` defines the pair loss and training loop. It computes binary cross-entropy for positive pairs and for
negative pairs, then sums the two losses. A model with no useful information has expected summed loss
`2 * ln(2) = 1.386`; lower validation loss indicates it learned to distinguish the pair types.

Training uses AdamW, shuffles training rows, and makes a new non-zero parameter shift for each mini-batch. After each
epoch, it evaluates on validation data. Early stopping keeps the model weights with the best validation loss. The
“balancing” diagnostic adds the mean sigmoid score on true pairs and on mismatched pairs; near the optimum, this sum
should be about 1. Accuracy and AUC are secondary checks, not the main success criteria.

## 7. Inference: from a trained network to parameter estimates

After training, the model is frozen. For each observation, `src/nre/infer.py` evaluates its logit over a grid of parameter
values. For three parameters, the default grid has 40 values per dimension: `40 x 40 x 40 = 64,000` parameter points.
The code applies a numerically stable softmax over the grid to approximate the posterior. With the current uniform priors,
the prior is constant on the grid and cancels during normalization. The lower-level posterior helper can also accept an
explicit log-prior term, but the current pipeline uses the uniform-prior path.

`src/pipeline.py` contains the shared orchestration:

1. `prepare_data` loads valid simulations, selects modalities, splits the data, and fits preprocessing on train only.
2. `build_model` creates a network with the selected input dimensions.
3. `fit_nre` trains it.
4. `posterior_for_split` gets grid-based posteriors, draws parameter samples, converts from scaled values back to the
   original units, and computes metrics.

The result is a posterior distribution, not just one best guess. Its mean can be used as a point estimate, while its
spread and credible intervals describe uncertainty. A parameter whose posterior stays close to its prior may not be
identifiable from the available features.

## 8. Evaluation and baselines

`src/eval/metrics.py` scores posterior samples. It reports:

* **RMSE / MAE:** distance between posterior mean and known simulated parameter.
* **Normalized RMSE:** RMSE divided by prior standard deviation, so parameters with different units can be compared.
* **Contraction:** posterior standard deviation divided by prior standard deviation. Smaller means more information than
  the prior; a value near 1 means little narrowing.
* **Coverage:** fraction of known test parameters inside the central 50% or 90% posterior interval. A calibrated method
  should be near 0.5 and 0.9 respectively.
* **PIT / rank histogram:** where the true value falls within its posterior samples. A roughly flat histogram indicates
  calibration across simulated test cases.
* **CRPS and CRPSS:** sample-based distribution scores; CRPSS compares with the prior, and positive values indicate
  improvement over the prior.

Calibration is especially important: a narrow posterior is not useful if its intervals miss the truth too often.
`src/eval/plots.py` makes training, recovery, calibration, posterior, and simulator-check figures. `src/eval/io.py`
stores metrics as JSON and posterior arrays as NPZ so different methods can be compared using the same output format.

The repository includes two comparison baselines:

* **sbi NPE** in `scripts/06_baseline_sbi_npe.py`: uses the external `sbi` implementation of neural posterior estimation.
  It is a benchmark, not the project's own NRE implementation.
* **Rejection ABC** in `src/baselines/abc.py` and `scripts/06b_baseline_abc.py`: finds the nearest standardized training
  feature vectors and treats their parameters as approximate posterior samples. It is simple but can be inaccurate when
  features have many dimensions.

`scripts/07_compare_results.py` loads method outputs and makes a comparison table and figure. `scripts/08_modality_and_budget.py`
uses the same saved dataset to compare fMRI-only, EEG-only, and joint inputs and to compare different training-set sizes.
Hyperparameters are selected on validation data by `scripts/05_hyperparameter_sample.py`; the test set is for final
reporting, not for tuning.

## 9. Files and what each one does

### Project-level files

| File | Purpose |
|---|---|
| [README.md](README.md) | Short overview, setup, run commands, and milestone status. |
| [explanation.md](explanation.md) | This longer, human-oriented explanation of the design and code flow. |
| [CLAUDE.md](CLAUDE.md) | Project context and working notes for future coding sessions. |
| [.gitignore](.gitignore) | Keeps generated datasets, results, model files, logs, caches, and local editor files out of Git. |
| [environment.yml](environment.yml) | Conda environment definition. PyTorch and optional `sbi` are installed separately as described in README. |
| [configs/prototype.yaml](configs/prototype.yaml) | Main settings: paths, priors, modalities, simulator, features, training, inference, and experiments. |
| [docs/sbi_brain_project_handoff.md](docs/sbi_brain_project_handoff.md) | Full research plan, mathematical derivation, roadmap, and mentor decisions to confirm. |
| [docs/milestone2_guide.md](docs/milestone2_guide.md) | Milestone-2 narrative and historical results, with warnings distinguishing old EEG-only runs from the current joint setup. |
| [data/.gitkeep](data/.gitkeep) | Ensures the otherwise-generated-data directory exists in a fresh checkout. |
| [results/.gitkeep](results/.gitkeep) | Ensures the otherwise-generated-results directory exists in a fresh checkout. |
| [notebooks/.gitkeep](notebooks/.gitkeep) | Reserves a notebooks directory; there are currently no tracked notebooks. |

### Reusable source code: `src/`

| File | Purpose |
|---|---|
| [src/__init__.py](src/__init__.py) | Marks `src` as the project's Python package. |
| [src/config.py](src/config.py) | Loads YAML settings, seeds random number generators, selects CPU/GPU, and creates output directories. |
| [src/params.py](src/params.py) | Defines the fixed `theta = (G, P, sigma)` column order, inferred parameter subset, prior sampling, and plot labels. |
| [src/forward.py](src/forward.py) | Runs a batch through simulation, enabled observation models, feature extraction, and validity checks. |
| [src/pipeline.py](src/pipeline.py) | Shared dataset preparation, modality selection, model creation, training, posterior inference, and scoring for scripts. |
| [src/simulator/__init__.py](src/simulator/__init__.py) | Marks the simulator package. |
| [src/simulator/wilson_cowan.py](src/simulator/wilson_cowan.py) | Batched Wilson-Cowan dynamics and neural-activity validity checks. |
| [src/simulator/connectome.py](src/simulator/connectome.py) | Loads a connectome or creates the synthetic development placeholder. |
| [src/simulator/settings.py](src/simulator/settings.py) | Converts configured observation times and rates into simulator steps and validates alignment. |
| [src/observation/__init__.py](src/observation/__init__.py) | Marks the observation-model package. |
| [src/observation/fmri.py](src/observation/fmri.py) | Balloon-Windkessel transformation and sampling of BOLD at the configured TR. |
| [src/observation/eeg.py](src/observation/eeg.py) | Loads or creates a lead field, projects regional activity to sensors, and adds sensor noise/reference. |
| [src/features/__init__.py](src/features/__init__.py) | Marks the feature-extraction package. |
| [src/features/fmri_features.py](src/features/fmri_features.py) | BOLD filtering/z-scoring, functional connectivity, and four scale-free fMRI summaries. |
| [src/features/eeg_features.py](src/features/eeg_features.py) | EEG band powers, feature names, and optional channel-correlation features. |
| [src/features/preprocess.py](src/features/preprocess.py) | Reads HDF5, splits rows, scales parameters, and fits/applies PCA and standardizers. |
| [src/nre/__init__.py](src/nre/__init__.py) | Marks the NRE package. |
| [src/nre/model.py](src/nre/model.py) | Ratio network and optional Fourier-parameter and Conv1D/LSTM encoders. |
| [src/nre/train.py](src/nre/train.py) | Positive/negative pair loss, validation diagnostics, early stopping, and AdamW training. |
| [src/nre/infer.py](src/nre/infer.py) | Parameter grids, model evaluation over grids, posterior normalization, marginalization, and posterior sampling. |
| [src/baselines/__init__.py](src/baselines/__init__.py) | Marks the optional baseline package. |
| [src/baselines/abc.py](src/baselines/abc.py) | Nearest-feature rejection ABC sampler used as a simple baseline. |
| [src/eval/__init__.py](src/eval/__init__.py) | Marks the evaluation package. |
| [src/eval/metrics.py](src/eval/metrics.py) | Posterior accuracy, sharpness, calibration, CRPS/CRPSS, and multi-parameter summaries. |
| [src/eval/plots.py](src/eval/plots.py) | Saves figures for training, simulator checks, recovery, calibration, and posterior shapes. |
| [src/eval/io.py](src/eval/io.py) | Saves and loads method metrics and posterior arrays in shared JSON/NPZ formats. |

### Runnable workflows: `scripts/`

Run scripts from the repository root. `scripts/run_milestone2.py` runs them in sequence and writes logs under the configured
results directory.

| File | Purpose |
|---|---|
| [scripts/00_check_setup.py](scripts/00_check_setup.py) | Checks required imports, reports the chosen device, loads config, and runs a small speed test. |
| [scripts/01_toy_nre.py](scripts/01_toy_nre.py) | Trains NRE on a toy Gaussian problem with a known exact posterior; validates the core method before the brain model. |
| [scripts/01b_minimal_single_node.py](scripts/01b_minimal_single_node.py) | Reproduces the milestone-1 one-node, one-parameter EEG example and compares feature and raw-signal encoders. |
| [scripts/02_check_simulator.py](scripts/02_check_simulator.py) | Sweeps inferred parameters and checks simulator output, fMRI/EEG features, validity, and run-time estimates. |
| [scripts/03_make_dataset.py](scripts/03_make_dataset.py) | Generates the prior-sampled HDF5 dataset and prior-predictive plots; supports resuming completed batches. |
| [scripts/04_train_nre.py](scripts/04_train_nre.py) | Trains the main NRE, estimates posteriors on held-out data, reports checks, and saves the model and results. |
| [scripts/05_hyperparameter_sample.py](scripts/05_hyperparameter_sample.py) | Tries configured hyperparameter combinations and ranks them using validation data only. |
| [scripts/06_baseline_sbi_npe.py](scripts/06_baseline_sbi_npe.py) | Trains and evaluates an `sbi` NPE baseline on the same features and split. |
| [scripts/06b_baseline_abc.py](scripts/06b_baseline_abc.py) | Runs rejection ABC using training-plus-validation simulations as its reference set. |
| [scripts/07_compare_results.py](scripts/07_compare_results.py) | Compares available NRE, NPE, and ABC outputs in tables and plots. |
| [scripts/08_modality_and_budget.py](scripts/08_modality_and_budget.py) | Measures how NRE results change with simulation budget and with fMRI-only, EEG-only, or joint features. |
| [scripts/run_milestone2.py](scripts/run_milestone2.py) | Orchestrates the numbered scripts, supports starting later or skipping steps, and saves per-script logs. |

### Tests

| File | Purpose |
|---|---|
| [tests/test_multimodal_observation.py](tests/test_multimodal_observation.py) | Checks modality timing, synthetic EEG projection, invalid settings, and slow/fast simulator outputs. |
| [tests/test_multimodal_pipeline.py](tests/test_multimodal_pipeline.py) | Checks joint/single-modality preprocessing and multi-parameter posterior output shapes. |
| [tests/test_eval_plots.py](tests/test_eval_plots.py) | Checks that calibration plots label custom parameter names correctly. |

## 10. Running and understanding a first workflow

After creating and activating the Conda environment described in [README.md](README.md), run commands from the repository
root:

```bash
python scripts/00_check_setup.py
python scripts/01_toy_nre.py
python scripts/02_check_simulator.py
python scripts/03_make_dataset.py
python scripts/04_train_nre.py
```

The toy test checks the learning method on a problem with a known answer. The simulator check tests a small sweep before
spending time on a full dataset. Dataset generation is the expensive stage because it runs the whole-brain simulator.
Training then reads that saved dataset; it does not re-simulate it. For the full set of baseline and modality experiments,
run `python scripts/run_milestone2.py` or follow the steps in README.

To check the code's regression tests, run:

```bash
python -m unittest discover -s tests -v
```

Generated datasets and experiment outputs live in `data/` and `results/`. They are intentionally ignored by Git because
they can be large and are reproducible from the configuration and scripts.

## 11. What is complete, and what is not

The current branch retains the joint fMRI+EEG simulator path and the milestone-2 NRE, inference, evaluation, and baseline
code. The toy NRE checks pass, and the small simulator check has exercised both modalities. The default configuration
selects both modalities and 2,000 simulations.

The full configured joint dataset, NRE training, and joint calibration still need to be run and checked. Historical
milestone-2 metrics came from a separate EEG-only, 20,000-simulation configuration; they are not results for the current
joint setup. The connectome and lead field are still synthetic placeholders. Choosing a matching atlas, obtaining a real
connectome, and making an MNE-derived lead field remain open before real-anatomy or real-data conclusions.

The real-data step is also not complete. Before applying the model to MPI-LEMON, the atlas and observation models must
match, the same saved preprocessor must be applied to real features, and posterior-predictive checks must show that real
observations are compatible with simulations. A confident estimate by itself does not prove the model is correct.
