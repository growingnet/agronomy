(eeg-reproduction)=
# EEG: growing the classification head for inter-subject variability

This page reproduces the EEG experiments of

> S. Velut, S. Douka, T. Rudkiewicz, et al. *Tackling brain signal inter-subject
> variability with adaptive neural architectures.* IJCNN 2026.
> [hal-05752385](https://hal.science/hal-05752385).

The paper decodes code-modulated visual evoked potentials (c-VEP) recorded with dry
EEG electrodes. It keeps a CNN backbone with a fixed architecture and grows only its
classification head during training, so that each participant gets a head of its own
size. Two configs ship with agronomy:

- `eeg_full`: the fixed **CNN** of the paper (head of width 256, no growth);
- `eeg_growth`: the **GLL-CNN** of the paper (growing linear layers: the head starts
  with 10 hidden neurons and grows by first-order growth).

The other models of the paper (DAG-CNN, TS-LDA, GREEN) are not shipped.

:::{note}
The full sweeps described below have not been run with agronomy yet. The numbers in
{ref}`eeg-paper-results` are the paper's.
:::

## What is reproduced

### Task and data

The dataset is the dry-electrode burst c-VEP dataset of ISAE-SUPAERO (reference [27]
of the paper), with the "Ricker patch" stimuli: 24 participants, $N_c = 8$ dry
electrodes over occipital and parieto-occipital sites, sampled at 500 Hz. In each
trial, five targets flicker, each following its own aperiodic binary code (one bit
per frame of the 60 Hz screen), and the participant attends to the cued target for
2.2 s. Each participant performed 15 blocks of 5 trials (one trial per target), so 75
trials.

The decoding task is a **binary classification of short windows**. A window
$X_k \in \mathbb{R}^{N_c \times N_t}$ lasts 0.35 s ($N_t = 175$ samples) and starts at
time $t_k$ of a trial. Its label is the bit of the attended target's code at the
frame displayed at $t_k$:

$$
y_k = c_{\lfloor 60\, t_k \rfloor} \in \{0, 1\}, \qquad 1 = \text{flash}.
$$

A model is trained for each participant: one run is one participant and one number
of calibration blocks, `ncal`. The calibration blocks are the first `ncal` blocks of
the session. They are the training set, and all the preprocessing statistics are
estimated on them.

### Preprocessing

The use-case code (package `agronomy_eeg`) applies these steps, in this order:

1. **Filtering.** Each recording is resampled to 500 Hz and band-pass filtered
   (FIR) between `fmin` = 1 Hz and `fmax` = 40 Hz. The paper states 45 Hz
   (see {ref}`eeg-differences`).
2. **Epoching.** Each trial is cut from 0 to 2.2 s after its onset marker.
3. **Windowing.** One window of 0.35 s starts at every sample (every 1/500 s), which
   gives $(2.2 - 0.35) \times 500 = 925$ windows per trial. That is
   $N_e = 15 \times 925 = 13\,875$ windows per target and $69\,375$ per participant.
4. **Normalisation.** Each entry of a window (channel and time sample) is divided by
   its standard deviation over the calibration windows.
5. **xDAWN.** Four xDAWN spatial filters $W \in \mathbb{R}^{N_c \times 4}$ are fitted
   on the calibration windows for the class $y = 1$, with Ledoit-Wolf covariance
   estimates. Let $Z_k = W^\top X_k \in \mathbb{R}^{4 \times N_t}$ be the filtered
   window and $E = W^\top \bar{X}^{(1)}$ the filtered evoked response, where
   $\bar{X}^{(1)}$ is the mean of the calibration windows labelled 1. The *super
   epoch* $\mathbf{Z}'_k$ of the paper stacks both:
   $\mathbf{Z}'_k = \begin{bmatrix} Z_k \\ E \end{bmatrix} \in \mathbb{R}^{8 \times N_t}$.
6. **Riemannian alignment.** $\bar{\mathbf{R}}$ is the Riemannian mean of the
   Ledoit-Wolf covariance matrices of the calibration super epochs. Every super epoch
   is then transported to the identity, $\hat{\mathbf{Z}}_k = \bar{\mathbf{R}}^{-1/2}
   \mathbf{Z}'_k$ (equation (1) of the paper).
7. **Splits**, by blocks in recording order. The training set is made of the `ncal`
   calibration blocks, randomly undersampled so that both classes have the same
   number of windows. The validation set is the next block. The test set is made of
   the remaining $15 - \texttt{ncal} - 1$ blocks. The validation and test sets keep
   their natural class imbalance. With `ncal` = 4, this is the split of the paper:
   4/15 for training, 1/15 for validation and 10/15 for testing.

The undersampling draws from NumPy's global random generator, which agronomy seeds
with `general.seed` before loading the data.

### Model

The backbone $\phi$ is the EEG2Code variant of Fig. 2 of the paper. On a
$8 \times 175$ input, it outputs 88 features:

| Block | Layers |
|---|---|
| 1 | Conv2D, 16 filters, kernel $(N_c, 1)$ → BatchNorm → MaxPool $(2, 2)$ → Dropout 0.5 |
| 2 | Conv2D, 8 filters, kernel $(1, 32)$, dilation $(1, 2)$ → BatchNorm → LeakyReLU → MaxPool $(1, 2)$ → Dropout 0.5 |
| 3 | Conv2D, 4 filters, kernel $(5, 5)$, dilation $(2, 2)$ → BatchNorm → LeakyReLU → MaxPool $(2, 2)$ → Dropout 0.5 → Flatten |

The head is a two-layer perceptron with $h$ hidden neurons:

$$
f_\theta(x) = W_2\, \sigma\big(W_1 \phi(x) + b_1\big) + b_2,
\qquad W_1 \in \mathbb{R}^{h \times 88},\quad W_2 \in \mathbb{R}^{2 \times h},
$$

where $\sigma$ is a LeakyReLU of slope 0.3, as in the backbone. The model is trained
with the cross-entropy loss (softmax on the two outputs). It has $5\,110 + 91 h$
parameters.

- **CNN** (`eeg_full`): $h = 256$ and no growth, so 28 406 parameters (the paper
  reports 28 353).
- **GLL-CNN** (`eeg_growth`): $h$ starts at $h_0 = 10$ (6 020 parameters) and
  grows. Each growth step adds neurons to the hidden layer of the head, that is
  rows to $W_1$ and columns to $W_2$. The backbone keeps its architecture, and its
  weights are trained as usual.

### Growing the head

The growth step follows TINY (Verbockhaven et al., 2024), named `fogro` in agronomy.
With the notation of the paper, let
$v_\nabla(x) = \nabla_{f_\theta(x)} \mathcal{L}(f_\theta(x), y)$ be the gradient of
the loss with respect to the output of the network. Let $\bar{z} = (\phi(x), 1)$ be the
input of the head and $\bar{b} = (\sigma(W_1 \phi(x) + b_1), 1)$ its hidden
activity, both with a constant 1 for the biases. A growth step at width $h$ goes
as follows.

1. **Statistics.** The expectations below are estimated on all the training batches.
2. **Best update of the existing weights.** The best direction that the current head
   can follow by changing $W_2$ is the projection $v^*$ of $v_\nabla$:
   $$
   \Delta W_2^* = \arg\min_{\Delta W}\ \mathbb{E}\, \big\| v_\nabla(x) - \Delta W\, \bar{b}(x) \big\|^2,
   \qquad v^*(x) = \Delta W_2^*\, \bar{b}(x).
   $$
   The residual defines the *expressivity bottleneck*
   $\Psi = \mathbb{E}\, \| v_\nabla(x) - v^*(x) \|^2$, which the new neurons reduce.
3. **New neurons.** Let $S = \mathbb{E}[\bar{z} \bar{z}^\top]$ and
   $N = \mathbb{E}\big[\bar{z}\, (v_\nabla(x) - v^*(x))^\top\big]$, and let
   $S^{-1/2} N = \sum_j \lambda_j u_j v_j^\top$ be a singular value decomposition with
   $\lambda_1 \ge \lambda_2 \ge \dots$. The paper writes this matrix
   $\mathbf{SN}^{-\frac{1}{2}}$. Candidate neuron $j$ has input weights
   $\alpha_j = \sqrt{\lambda_j}\, S^{-1/2} u_j$ and output weights
   $\omega_j = \sqrt{\lambda_j}\, v_j$. The $k$ first neurons give the best
   least-squares fit of the residual $v_\nabla - v^*$ by $k$ neurons, to first order.
4. **Selection.** The neurons with $\lambda_j \ge \tau$ are kept, at most
   $k_{\max} = 10$ of them. The shipped config uses $\tau = 10^{-3}$, while the paper
   states $\tau = 0.01$ (see {ref}`eeg-differences`).
5. **Amplitude (line search).** The update of $W_2$ is scaled by $\gamma$, and the
   input and output weights of the new neurons by $\sqrt{\gamma}$ each. The change of
   $f_\theta$ is therefore proportional to $\gamma$ at first order, with a predicted
   decrease $\gamma \Delta$ of the loss. The amplitude $\gamma$ is found by a
   backtracking line search on the training loss. It starts at
   $\gamma_0 = \min(2 \mathcal{L}(0) / \Delta,\ \gamma_{\max})$ with
   $\gamma_{\max} = 1$, and uses the Armijo condition
   $\mathcal{L}(\gamma) < \mathcal{L}(0) - 0.1\, \gamma \Delta$. If $\gamma_0$
   satisfies the condition, $\gamma$ is doubled while the loss decreases, up to
   $\gamma_{\max}$. Otherwise, $\gamma$ is halved until the condition holds and the
   loss stops decreasing, down to $\varepsilon = 10^{-3}$. The search makes at most
   20 iterations. The tested $\gamma$ with the lowest loss is applied. This can be
   $\gamma = 0$, in which case the network is unchanged.
6. **Optimizer reset.** Adam is re-created for the new parameters, at the current
   learning rate.

### Training and evaluation

Training uses Adam (with AMSGrad), a learning rate of $10^{-3}$ and batches of 128
windows. The training batches are shuffled, and the last incomplete batch is dropped.

- **CNN** (`eeg_full`): 300 epochs. The learning rate is multiplied by 0.2 after
  epochs 30, 60 and 90.
- **GLL-CNN** (`eeg_growth`): 60 cycles of 4 epochs followed by one growth step,
  which is the 300-step growth phase of the paper. They are followed by 300 more
  epochs, for a schedule of 600 steps: 540 epochs and 60 growth steps. The learning
  rate is constant. The head can reach at most $10 + 60 \times 10 = 610$ hidden
  neurons.

**Early stopping.** A run stops when the validation balanced accuracy has not
improved for 50 consecutive steps. The counter is reset after every growth step, so
early stopping cannot stop the growth phase of `eeg_growth`. It can stop the final
300 epochs of `eeg_growth`, and any epoch of `eeg_full`.

**Evaluation.** After each step, the window-level **balanced accuracy**
$\mathrm{BA} = \frac{1}{2}\big(\frac{TP}{TP + FN} + \frac{TN}{TN + FP}\big)$ is computed
on the validation and test sets. The reported score is the test balanced accuracy of
the step with the best validation balanced accuracy ("best test"). The paper reports
"the best model's performance on the testing set".

## Paper setup and config values

The config files are in `src/agronomy/configs/`, and `base_eeg.yaml` holds what both
EEG configs share. To check a value, print the composed config with `--cfg job` (see
{ref}`eeg-commands`).

**Data and preprocessing**

| Element | Paper | Config key (file) | Shipped value |
|---|---|---|---|
| Dataset | Ricker patch c-VEP, dry EEG | `dataset_config` (`base_eeg.yaml`) | `dry-ricker` |
| Participants | 24 | `dataset_config.participant` (`dataset_config/dry-ricker.yaml`); sweep in `base_eeg.yaml` | `P1`; sweep `P1` to `P24` |
| Calibration blocks / split | 4/15 train, 1/15 val, 10/15 test | `dataset_config.ncal` | 4; sweep 4, 5, 6 |
| Band-pass filter | 1 to 45 Hz | `dataset_config.fmin`, `dataset_config.fmax` | 1, **40** |
| Windows | 0.35 s, every 1/500 s | `dataset_config.window_size`, `sample_freq`, `timewise` | 0.35, 500, `time_sample` |
| Screen frame rate (labels) | not stated | `dataset_config.fps` | 60 |
| xDAWN components | 4 | fixed in `agronomy_eeg` | 4 |
| Output classes | 2 | set from `dataset_config.name` | 2 |

**Model, growth and training**

| Element | Paper | Config key (file) | Shipped value |
|---|---|---|---|
| Backbone | Fig. 2 | `model` (`base_eeg.yaml`) | `eeg_cnn` |
| Head activation | leaky ReLU | `model.activation` (`model/eeg_cnn.yaml`) | `leaky_relu` (slope 0.3) |
| Head width, CNN | 256 | `model.initial_last_layer_size` (`eeg_full.yaml`) | 256 |
| Initial head width, GLL-CNN | 10 | `model.initial_last_layer_size` (`eeg_growth.yaml`) | 10 |
| Grown layer | head's hidden layer | `schedule.layer_order` (`base_eeg.yaml`) | `[0]` (the only growable layer) |
| Growth method | TINY | `growing` (`growing/fogro.yaml`) | `fogro` |
| Maximum neurons per growth step | 10 | `schedule.growth_size` (`base_eeg.yaml`) | `[10]` |
| Neuron threshold $\tau$ | 0.01 | `growing.compute_optimal_updates_kwargs.statistical_threshold` (`growing/compute_optimal_updates_kwargs/fogro.yaml`) | **0.001** |
| Data for the growth statistics | "a subset of the training set" | `growing.batch_limit` (`base_eeg.yaml`) | -1 (all training batches) |
| Line search | not detailed | `line_search.*` (`line_search/default.yaml`, `base_eeg.yaml`) | `alpha` 0.1, `beta` 0.5, `max_iter` 20, `epsilon` 0.001, `max_gamma` 1, `extended_search` true |
| Epochs between growth steps | 4 | `schedule.epochs_between_growth` | 4 |
| Number of growth steps | 60 (300 steps) | `schedule.growth_steps_per_layer` | 60 (`eeg_growth`), -1 = none (`eeg_full`) |
| Epochs after growth | not stated | `schedule.training_steps_after_growth` | 300 |
| Epochs, CNN | 300 | `schedule.training_steps_after_growth` (no growth step) | 300 |
| Optimizer | Adam, learning rate 0.001 | `optimizer` (`optimizer/adam.yaml`), `optimizer.lr`, `optimizer.amsgrad` (`base_eeg.yaml`) | Adam, 0.001, AMSGrad |
| Batch size | not stated | `general.batch_size` | 128 |
| Learning-rate schedule | not stated | `lr_scheduler` | constant (`eeg_growth`); `lr_scheduler=eeg`, ×0.2 at epochs 30, 60, 90 (`eeg_full`) |
| Early stopping | mentioned for GLL-CNN | `early_stopping` (`early_stopping/accuracy.yaml`) | validation balanced accuracy, patience 50, reset at growth steps |
| Metric | balanced accuracy | `metric` (`metric/eeg_custom.yaml`) | balanced accuracy (also accuracy, F1, F2, F0.5, PR-AP, PR-AUC, per-class recall) |
| Seed | not stated | `general.seed` | 0 |

## Data and installation

### Getting the data

The recordings are public on Zenodo: *5-Class Burst C-VEP with Dry EEG*, ISAE-SUPAERO,
[doi:10.5281/zenodo.11072722](https://doi.org/10.5281/zenodo.11072722) (CC BY 4.0).
The record holds three stimulation conditions (Gabor textures, Ricker textures and
plain stimuli). The paper uses the Ricker condition.

Agronomy does not download this dataset. The loader reads one EEGLAB recording per
participant, `P<n>_dryburst100.set` together with its data file
`P<n>_dryburst100.fdt`, from `dataset_config.path`. This path defaults to
`$AGRONOMY_DATA_DIR/Dry_Ricker/`, and `AGRONOMY_DATA_DIR` defaults to `./data`:

```text
$AGRONOMY_DATA_DIR/
└── Dry_Ricker/
    ├── P1_dryburst100.fdt
    ├── P1_dryburst100.set
    ├── P2_dryburst100.fdt
    ├── P2_dryburst100.set
    ├── ...
    ├── P24_dryburst100.fdt
    └── P24_dryburst100.set
```

The 48 files take about 135 MB. If the archive names the files of the Ricker condition
differently, rename them to this pattern, or point to another folder with
`dataset_config.path=/path/to/folder`. The trial markers of the recordings encode the
target and its code, and the loader relies on them.

### Installation

The EEG code (data loading, preprocessing and model) lives in `use_cases/eeg`, as the
package `agronomy_eeg`. It is a temporary copy of
[StarVEP_eeg_functions](https://github.com/sebVelut/StarVEP_eeg_functions), installed
by the `eeg` dependency group. In the clone of {ref}`reproducing-setup`:

```bash
uv sync --group eeg                  # add `--extra slurm` for the SLURM launcher
```

The commands below run through `uv run`. Without the `eeg` group, the EEG configs
still compose (for example with `--cfg job`), but they cannot run.

MNE is pinned to `>=1.11,<1.12`: MNE 1.13 rejects the event ids of these recordings
when it builds the epochs.

(eeg-commands)=
## Running the experiments

### One participant

```bash
uv run agronomy --config-name eeg_growth dataset_config.participant=P3 dataset_config.ncal=4
uv run agronomy --config-name eeg_full   dataset_config.participant=P3 dataset_config.ncal=4
```

`ncal` = 4 is the split of the paper. Add `--cfg job` to print the composed config
without running anything. Training runs on the GPU if one is available
(`general.device`).

### Full sweeps

`base_eeg.yaml` defines the Hydra sweep (`hydra.sweeper.params`): participants `P1`
to `P24` × `ncal` ∈ {4, 5, 6}. With `-m`, each config launches $24 \times 3 = 72$
runs, so 144 runs for both:

```bash
uv run agronomy --config-name eeg_growth -m
uv run agronomy --config-name eeg_full -m
```

The paper uses only `ncal` = 4. To run only these 24 runs per config, override the
sweep with **the same key, including its `++` prefix**:

```bash
uv run agronomy --config-name eeg_growth -m '++dataset_config.ncal=4'
uv run agronomy --config-name eeg_full -m '++dataset_config.ncal=4'
```

Without the prefix, Hydra keeps the sweep over 4, 5 and 6 and applies
`dataset_config.ncal=4` on top. You then get 72 runs, each participant three times
with `ncal` = 4. Restrict the participants in the same way, for example
`'++dataset_config.participant=P1,P2'`.

### On a SLURM cluster

By default, Hydra runs the jobs of a sweep one after the other on the local machine.
To submit them as a SLURM job array, use the submitit launcher. It needs the `slurm`
extra (`uv sync --group eeg --extra slurm`):

```bash
uv run agronomy --config-name eeg_growth -m '++dataset_config.ncal=4' \
    hydra/launcher=submitit_slurm \
    hydra.launcher.partition=<partition> \
    hydra.launcher.gpus_per_node=1 \
    hydra.launcher.timeout_min=<minutes>
```

### Outputs

- **Run directories** are under `$AGRONOMY_OUTPUT_DIR/hydra_outputs/`
  (`AGRONOMY_OUTPUT_DIR` defaults to `./outputs`). A single run goes to
  `$AGRONOMY_OUTPUT_DIR/hydra_outputs/outputs/<date>/<time>/`, a sweep to
  `$AGRONOMY_OUTPUT_DIR/hydra_outputs/multirun/<date>/<time>/<job number>/`.
  Each directory holds the log `train_and_grow.log`.
- **MLflow** (default tracker) writes to the SQLite store
  `$AGRONOMY_OUTPUT_DIR/mlflow/mlflow.db`, with artifacts (models, logs, growth
  schedule) in `$AGRONOMY_OUTPUT_DIR/mlflow/mlruns/`. The experiment is `eeg-final`.
  The runs are named `growth-<ncal>-<participant>` (`eeg_growth`) and
  `cnn-<ncal>-<participant>` (`eeg_full`). Browse them with
  `uv run mlflow ui --backend-store-uri sqlite:///$AGRONOMY_OUTPUT_DIR/mlflow/mlflow.db`
  (with an absolute `AGRONOMY_OUTPUT_DIR`). Use `tracker=wandb` (needs the `wandb`
  extra, `uv sync --group eeg --extra wandb`, and an API key in `WANDB_KEY`) or
  `tracker=none` to change the tracker.
- **Metrics.** The balanced accuracy at each step is logged as
  `performance/accuracy/{train,val,test}`. The score to compare with the paper is
  `performance/accuracy/best_test`. The other test metrics are under
  `performance/extra/test/`. For `eeg_growth`, the width $h$ of the head after each
  growth step is logged as `capacity/Layer 1/in_neurons`, and the number of added
  neurons as `capacity/added_neurons`.

(eeg-paper-results)=
## Results reported in the paper

:::{important}
These are the paper's results, the target of a reproduction. They are not results
of agronomy runs. They use the split with `ncal` = 4 and report the window-level
test balanced accuracy, averaged over participants.
:::

| Model | Agronomy config | Mean balanced accuracy (paper) |
|---|---|---|
| GLL-CNN | `eeg_growth` | 0.860 |
| CNN | `eeg_full` | 0.853 (Sec. III-C); 0.83 (Sec. III-B) |
| DAG-CNN | not shipped | 0.824 |
| GREEN | not shipped | 0.807 |
| TS-LDA | not shipped | 0.789 |

The paper also reports:

- **Statistical tests.** These are Wilcoxon signed-rank tests over participants, with
  the standardised mean difference (SMD) as effect size. The GLL-CNN is better than
  the CNN ($p < 0.01$, SMD = 0.82) and than the DAG-CNN ($p < 0.001$). The CNN is
  better than the DAG-CNN, GREEN and TS-LDA ($p < 0.001$; SMD > 0.8 against GREEN and
  TS-LDA).
- **Size of the head.** On average, the GLL-CNN ends with about 200 fewer hidden
  neurons than the 256 of the CNN (about 80 % fewer, and up to 85 % fewer). In
  Fig. 5, the final widths range from about 25 to 60 neurons. Participants on whom
  the CNN is more accurate tend to need fewer neurons. Several low-accuracy
  participants reach 60 neurons, which the paper attributes to too few epochs.

(eeg-differences)=
## Known differences with the paper

The shipped configs differ from the paper's text on the following points. For the
first two, it is not known which value the published runs used.

1. **Neuron threshold $\tau$.** `base_eeg.yaml` sets `growing.statistical_threshold:
   0.01` (the paper's value) and `growing.numerical_threshold: 1.0e-5`. The growth
   step reads neither key. It uses
   `growing.compute_optimal_updates_kwargs.statistical_threshold` = $10^{-3}$ and
   `growing.compute_optimal_updates_kwargs.numerical_threshold` = $10^{-6}$ from
   `growing/compute_optimal_updates_kwargs/fogro.yaml`. With $\tau = 10^{-3}$, a
   growth step can keep more neurons than with the paper's $\tau = 0.01$. The key
   `growing.use_projected_gradient` of `base_eeg.yaml` is not read either; the
   projection is enabled anyway, by
   `growing.compute_optimal_updates_kwargs.use_projection: true`.
2. **Band-pass filter.** The configs use 1 to 40 Hz (`dataset_config.fmax: 40`). The
   paper states 1 to 45 Hz.
3. **Length of training of the GLL-CNN.** The paper describes the 300-step growth
   phase (60 growth steps) and does not state any training after it. The config
   adds 300 epochs after it (`schedule.training_steps_after_growth: 300`), which
   early stopping can shorten.
4. **Final width of the head.** With 60 growth steps of at most 10 neurons, the
   shipped schedule allows up to 610 hidden neurons. Fig. 5 of the paper shows final
   widths that stop at 60. The paper's own description (10 initial neurons, at most
   10 per step, 60 growth steps) does not explain this ceiling either.
5. **Settings the paper does not state.** These are the batch size (128), AMSGrad,
   the learning-rate schedule of `eeg_full` (×0.2 at epochs 30, 60, 90), the
   300 epochs after growth and the seed (0). The paper mentions early stopping only
   for the GLL-CNN. In agronomy, early stopping also applies to `eeg_full`, so the
   CNN can stop before its 300 epochs.
6. **Data for the growth statistics.** The paper computes the new neurons "on a
   subset of the training set". The config uses all training batches
   (`growing.batch_limit: -1`), for the statistics and for the line search.
7. **Calibration sizes.** The sweep also runs `ncal` = 5 and 6 (5/15 and 6/15 of the
   data for training), which the paper does not report.
8. **Parameter count.** The shipped CNN has 28 406 parameters; the paper reports
   28 353. The layers match Fig. 2.
9. **Participants.** The dataset and the sweep have 24 participants. Fig. 5 of the
   paper shows 20 of them (P1, P10, P17 and P23 are absent). The text does not say
   over which participants the averages are taken.
10. **Mean accuracy of the CNN.** The paper gives two values: 0.83 in Sec. III-B and
    0.853 in Sec. III-C.

To follow the paper's text on the first two points, add these overrides (they
compose, but they have not been run):

```bash
uv run agronomy --config-name eeg_growth -m '++dataset_config.ncal=4' \
    dataset_config.fmax=45 \
    growing.compute_optimal_updates_kwargs.statistical_threshold=0.01
```

Further limitations of the EEG code:

- **Fixed pipeline settings.** The trial length (2.2 s) and the number of xDAWN
  filters (4) are fixed in the code. The boundaries of the train, validation and test
  blocks are computed with the default `window_size` (0.35 s), `sample_freq` (500 Hz)
  and `n_class` (5), whatever the config says. Overriding these three keys gives
  inconsistent splits.
- **Validation split.** The key `dataset_config.split_train_val` does not set the
  size of the validation set, which is always one block. Its only effect: setting it
  to 0.0 disables validation, and with it early stopping on validation and the
  selection of the best model.
- **Unused keys.** `dataset_config.pretrain` and `dataset_config.balanced_accuracy`
  are not read; the metric is set by the `metric` group.
- **MNE version.** MNE is pinned below 1.12 because MNE 1.13 rejects the event ids
  of the recordings (see the installation above).
