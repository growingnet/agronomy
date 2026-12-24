# GradMax on CIFAR-10/100

This page reproduces the image-classification experiments of U. Evci, B. van
Merriënboer, T. Unterthiner, M. Vladymyrov and F. Pedregosa, *GradMax: Growing Neural
Networks using Gradient Information*, ICLR 2022
([arXiv:2201.05125](https://arxiv.org/abs/2201.05125)), Section 4.2 and Table 1:
WRN-28-1 on CIFAR-10 and CIFAR-100, and VGG-11 on CIFAR-10. The configs were matched
against the authors' reference implementation,
[google-research/growneuron](https://github.com/google-research/growneuron): the CIFAR
configs `baseline_small.py`, `baseline_small_vgg.py`, `grow_all_at_once.py` and
`grow_all_at_once_vgg.py`, and the `AddGradmax` grower.

| Config | Network | Runs |
|---|---|---|
| `gradmax_wrn` | WRN-28-1 | one run (CIFAR-10, seed 0 by default) |
| `gradmax_wrn_sweep` | WRN-28-1 | Hydra sweep over CIFAR-10/100 and seeds 0, 1, 2 (6 runs) |
| `gradmax_vgg` | VGG-11 | one run (CIFAR-10, seed 0 by default) |


## The experiment

Each network starts from a *seed architecture* in which the growable layers have 1/4 of
their target width. It is trained with SGD; after a warm-up period, it is grown $G = 12$
times, every 2 500 iterations. At each growth step, every growable layer receives new
neurons at once ("grow all at once"), a fixed number per layer chosen so that the layer
reaches its target width after the last step: $(M_\ell^{\text{target}} -
M_\ell^{\text{seed}})/G$, which is 1/4 of the seed width. All networks, grown or not, are
trained for the same number of iterations: 200 epochs of batches of 128.

In the reference implementation, the growable layers are:

- **WRN-28-1**: the first convolution of each of the 12 residual blocks. Only this
  layer is shrunk, since the output of a block must match its skip connection. The
  hidden widths go from 4, 8, 16 (stages 1, 2, 3) to 16, 32, 64, that is 1, 2 and 4 new
  channels per growth step.
- **VGG-11**: all 8 convolutions, from widths 16, 32, 64, 64, 128, 128, 128, 128 to 64,
  128, 256, 256, 512, 512, 512, 512.

Agronomy's WRN-28-1 grows the same layers by the same amounts. Its VGG-11 does not (see
{ref}`gradmax-deviations`).

## GradMax as implemented

We use the paper's notation: $z_\ell = W_\ell h_{\ell-1}$ and $h_\ell = f(z_\ell)$, where
layer $\ell$ has $M_\ell$ units and $W_\ell \in \mathbb{R}^{M_\ell \times M_{\ell-1}}$.
Adding $k$ neurons to layer $\ell$ appends the rows $W_\ell^{\text{new}} \in
\mathbb{R}^{k \times M_{\ell-1}}$ (incoming weights) to $W_\ell$, and the columns
$W_{\ell+1}^{\text{new}} \in \mathbb{R}^{M_{\ell+1} \times k}$ (outgoing weights) to
$W_{\ell+1}$. GradMax sets $W_\ell^{\text{new}} = 0$. Since $f(0) = 0$, the function
computed by the network is unchanged. If moreover $f'(0) = 1$, the gradient with respect
to the new incoming weights is

$$
\frac{\partial L}{\partial W_\ell^{\text{new}}}
= W_{\ell+1}^{\text{new}\,\top}\, \frac{\partial L}{\partial z_{\ell+1}}\, h_{\ell-1}^\top .
$$

GradMax chooses the outgoing weights that maximise the norm of the expected gradient:

$$
\max_{W_{\ell+1}^{\text{new}}}
\big\lVert W_{\ell+1}^{\text{new}\,\top}\, \Gamma_\ell \big\rVert_F^2
\quad \text{s.t.} \quad \lVert W_{\ell+1}^{\text{new}} \rVert_F \le c,
\qquad
\Gamma_\ell = \mathbb{E}_D\Big[\frac{\partial L}{\partial z_{\ell+1}}\, h_{\ell-1}^\top\Big]
\in \mathbb{R}^{M_{\ell+1} \times M_{\ell-1}} .
$$

The solution sets the columns of $W_{\ell+1}^{\text{new}}$ to the top-$k$ left singular
vectors $u_1, \dots, u_k$ of $\Gamma_\ell$. As in the paper and the reference code, each
new neuron is then rescaled on its own, to $s$ times the mean norm of the outgoing
weights of the existing neurons:

$$
W_{\ell+1}^{\text{new}}[:, j] = s\, \bar\rho_\ell\, u_j,
\qquad
\bar\rho_\ell = \frac{1}{M_\ell} \sum_{i=1}^{M_\ell} \big\lVert W_{\ell+1}[:, i] \big\rVert_2,
\qquad s = 0.5 .
$$

The expectation in $\Gamma_\ell$ is estimated on a single minibatch of 128 augmented
training images. The paper also computes the SVD on a batch of the training batch size.

For convolutions, the paper (Appendix B) flattens each outgoing kernel into a vector of
size $o_{\ell+1} h_{\ell+1} w_{\ell+1}$ (output channels × kernel height × kernel width)
and builds $\Gamma_\ell$ from image patches. Agronomy's models use gromo's default
*restricted* convolutions instead. These restrict the outgoing kernel of each new neuron
to a $1 \times 1$ kernel placed at the centre of the $3 \times 3$ filter, so that

$$
\Gamma_\ell = \mathbb{E}_D\Big[\sum_p \frac{\partial L}{\partial z_{\ell+1}(p)}\,
\operatorname{patch}_p(h_{\ell-1})^\top\Big]
\in \mathbb{R}^{o_{\ell+1} \times i_\ell h_\ell w_\ell},
$$

where $p$ runs over the output positions of layer $\ell+1$, and
$\operatorname{patch}_p(h_{\ell-1})$ is the input patch that the new neuron reads at the
position seen by the centre tap. This solves the paper's problem restricted to such
kernels. The norm $\lVert W_{\ell+1}[:, i] \rVert_2$ is then the Frobenius norm of the
kernels of input channel $i$.

The $f'(0) = 1$ requirement matters. With PyTorch's ReLU ($f'(0) = 0$), a new neuron
with zero incoming weights gets no gradient and never trains. The configs therefore set
`model.activation: relu_derivative_one_at_zero`, a ReLU with $f'(0) = 1$ (the reference
code's `relu1`).

In agronomy, these choices are made by the `growing=gradmax` group:

- `compute_optimal_updates_kwargs`: `alpha_zero: true` (zero incoming weights),
  `use_covariance: false` and `use_projection: false` (a plain SVD of $\Gamma_\ell$),
  `compute_delta: false` (existing weights are not changed), and
  `ignore_singular_values: true` (unit singular vectors, rescaled afterwards).
- `growing.normalization.normalization_type: gradmax_normalization`, together with
  `growing.normalization.gradmax_scale: 0.5` ($s$), which is set in the top-level
  configs.
- `extension_scaling: [1, 1]`: the rescaled weights are used as they are, with no line
  search.
- `batch_limit: 1`: one batch for $\Gamma_\ell$.

## Mapping of the paper's setup to the configs

The values below are those of `gradmax_wrn.yaml` and `gradmax_vgg.yaml`, after
composition. For VGG-11, they also include the overrides of {ref}`VGG-11 overrides <gradmax-vgg-overrides>`,
which bring the network, the weight decay and the data pipeline closer to the reference.
The WRN-28-1 runs use the configs without overrides. "Reference" means the reference
implementation.

**Model, data and optimisation**

| Setting | Paper / reference | Agronomy | Config key |
|---|---|---|---|
| Seed width | 1/4 of the target width (`block_width_multiplier=0.25` for WRN, `width_multiplier=0.25` for VGG) | `0.25` (for VGG, only some layers are reduced, see {ref}`gradmax-deviations`) | `model.reduction_factor` |
| WRN architecture | WRN-28-1: stem conv, 3 stages of 4 pre-activation basic blocks, widths 16/32/64, resolution 32→16→8, no dropout | gromo pre-activation ResNet: 3 stages of 4 blocks, widths 16/32/64, resolution **32→32→16**, no dropout; 94 650 parameters at the seed and 367 674 at full width (CIFAR-10). `+model.skip_first_downsample=false` gives 32→16→8, but the WRN runs do not use it | `model=wrn28_1_dropout`, `model.dropout_rate: 0.0` |
| VGG architecture | 8 convolutions without bias; the first convolution of stages 2 to 5 has stride 2 (no MaxPool); classifier = one stride-2 $3 \times 3$ convolution | 8 convolutions without bias; the first convolution of stages 2 to 5 has stride 2; one MaxPool after the last stage, then one linear classifier without bias; 2 366 144 parameters at the seed and 9 222 848 at full width (CIFAR-10) | `model=vgg11`, `model.number_of_fc_layers: 1`, `+model.downsampling=stride`, `+model.use_bias=false` |
| Normalisation layers | VGG: none. WRN: none between the two convolutions of a block, but the pre-activation BatchNorm of each block and the final BatchNorm are kept | none in either network | `model.normalization: null` |
| Activation | ReLU, with `relu1` ($f'(0)=1$) after every grown layer | `relu_derivative_one_at_zero` after every layer | `model.activation` |
| Optimiser | SGD, Nesterov momentum 0.9 | same | `optimizer=sgd_nesterov` |
| Learning rate | 0.1 (WRN), 0.05 (VGG), from the paper's sweep on the baselines | 0.1 / 0.05 | `optimizer.lr` |
| Weight decay | WRN: L2 penalty $\lambda \lVert w \rVert^2$ added to the loss, $\lambda = 2 \times 10^{-4}$, so the gradient term is $2\lambda w$. VGG: none, since `baseline_small_vgg.py` replaces `config.model` and `l2_coef` falls back to its default, 0 | WRN: $4 \times 10^{-4}$, since PyTorch's `weight_decay` adds $\lambda' w$ to the gradient, so $\lambda' = 2\lambda$. VGG: 0 | `optimizer.weight_decay` (VGG: `optimizer.weight_decay=0`) |
| LR schedule | cosine decay to 0 over the 78 000 iterations, updated at every iteration, no warm-up | `CosineAnnealingLR` with `eta_min: 0` and `T_max: 207` for VGG and `T_max: 214` for WRN, updated once per SGD step (see below) | `lr_scheduler=cosine_annealing`, `lr_scheduler.scheduler_object.T_max` |
| Batch size | 128 | 128 | `general.batch_size` |
| Train / validation | the full 50 000 training images; test accuracy reported, no model selection | no validation split | `dataset_config.split_train_val: 0.0` |
| Augmentation | 2-pixel zero padding, random $32 \times 32$ crop, horizontal flip; pixels scaled to $[0, 1]$ | VGG: same as the reference (no mean/std normalisation, on the training and test sets). WRN: 4-pixel reflect padding, random crop, horizontal flip, per-channel mean/std normalisation | `dataset_config=cifar10` or `cifar100` (`transforms.augmented`, `transforms.standard`); VGG overrides below |
| Seeds | 3 seeds per setting | 0, 1, 2 | `general.seed` |

(gradmax-vgg-overrides)=
**VGG-11 overrides**

These overrides are not in `gradmax_vgg.yaml`: add them to every VGG-11 command, grown
models and baselines alike to be closer to the gradmax paper.

```bash
T=dataset_config.transforms
PAPER=(+model.downsampling=stride +model.use_bias=false optimizer.weight_decay=0
  $T.augmented.transforms.0.padding=2 $T.augmented.transforms.0.padding_mode=constant
  "$T.augmented.transforms.3.mean=[0,0,0]" "$T.augmented.transforms.3.std=[1,1,1]"
  "$T.standard.transforms.1.mean=[0,0,0]" "$T.standard.transforms.1.std=[1,1,1]")
uv run agronomy --config-name gradmax_vgg "${PAPER[@]}"
```

- `+model.downsampling=stride` replaces each MaxPool between two stages by a stride of 2
  in the first convolution of the next stage. gromo keeps the MaxPool after the last
  stage, since its classifier is a linear layer.
- `+model.use_bias=false` removes the biases of the convolutions and of the classifier.
- The transform indices refer to the lists of the CIFAR-10 and CIFAR-100 configs:
  `augmented.transforms.0` is the `RandomCrop`, and `augmented.transforms.3` and
  `standard.transforms.1` are the `Normalize` of the training and test sets. A mean of 0
  and a standard deviation of 1 leave the pixels in $[0, 1]$.

**Growth**

| Setting | Paper / reference | Agronomy | Config key |
|---|---|---|---|
| Initialisation of new neurons | GradMax: incoming weights 0, outgoing weights from the SVD | same, with $1 \times 1$ outgoing kernels (see above) | `growing=gradmax` |
| Rescaling of the outgoing weights | $0.5 \times$ mean norm of the existing neurons (paper, WRN code); fixed norm 0.5 in the VGG code (`grow_scale_method='fixed'`) | $0.5 \times$ mean norm for both networks | `growing.normalization.gradmax_scale` |
| Batch for $\Gamma_\ell$ | one training minibatch of 128 | one batch of 128 | `growing.batch_limit: 1` (in `growing/gradmax.yaml`) |
| Layers grown per step | all shrunk layers at once | all growable layers at once | `schedule.layer_order: [-1]` |
| Neurons per layer and step | 1/4 of the seed width | $(M_\ell^{\text{target}} - M_\ell^{\text{seed}}) / G$, rounded down | `growing.planned_growing_steps` (set to `schedule.growth_steps_per_layer`) |
| Start of growth | iteration 10 000 | WRN28: after $W + e = 32.4$ epochs (iteration 12 636); VGG: after $W + e = 25.4$ epochs (iteration 9906) | `26` for WRN and `schedule.growth_warmup_steps: 19` for VGG |
| Spacing | 2 500 iterations | $e = 6.4$ epochs (2 496 iterations) | `schedule.epochs_between_growth: 6.4` |
| Number of growth steps | 12 | $G = 12$ | `schedule.growth_steps_per_layer: 12` |
| Training after the last growth | 40 500 iterations (≈103.8 epochs) | $A = 104$ epochs (40 560 iterations) | `schedule.training_steps_after_growth: 104` |
| Total training | 200 epochs (78 000 iterations) | 206.8 epochs (80 652 iterations) for WRN and 199.8 epochs (77 922) for VGG | follows from the four values above |

### From iterations to epochs

The reference schedule counts iterations, while agronomy's schedule counts epochs. We
write $W$, $e$, $G$, $A$ for `schedule.growth_warmup_steps`,
`schedule.epochs_between_growth`, `schedule.growth_steps_per_layer` and
`schedule.training_steps_after_growth`. With `layer_order: [-1]`, the schedule is:

1. $W$ full SGD epochs;
2. $G$ times: $\lfloor e \rfloor$ full epochs, then one partial epoch on a fraction
   $e - \lfloor e \rfloor$ of the batches, then one growth step of all layers;
3. $A$ full epochs.

The $g$-th growth step therefore happens after $W + g\,e$ epochs. The run sees
$W + G e + A$ epochs of data, split into $W + G \lceil e \rceil + A$ SGD steps. Full and
partial epochs both count as one SGD step, and the learning-rate scheduler is stepped
once per SGD step, never on growth steps. `T_max` must therefore equal
$W + G \lceil e \rceil + A = 26 + 12 \cdot 7 + 104 = 214$. If `T_max` is smaller,
`CosineAnnealingLR` (which is periodic) increases the learning rate again after `T_max`
steps. Keep `T_max` in sync whenever you change the schedule.

With 50 000 training images and batches of 128 (the last, incomplete batch is dropped,
as in the reference), an epoch has 390 iterations. The reference grows at iterations
$t_g = 10\,000 + 2\,500\,(g - 1)$ for $g = 1, \dots, 12$, and stops at 78 000. The
spacing translates to $e = 2500 / 390 \approx 6.4$ (6 epochs plus 156 batches = 2 496
iterations). The shipped warm-up $W = 26 \approx 10\,000 / 390$ ignores the fact that
the first growth comes $e$ epochs after the warm-up. As a result, every growth step
happens about one spacing later than in the reference (iterations 12 636 to 40 092
instead of 10 000 to 37 500), and the run is 3.4% longer.

## Running the experiments

### Setup

Install agronomy from a clone as described in {ref}`reproducing-setup`, with the
`wandb` extra: the configs log to Weights & Biases. CIFAR is downloaded on first use.
From the root of the clone:

```bash
uv sync --extra wandb                         # add `--extra slurm` for a SLURM cluster
export WANDB_KEY=<your-api-key>               # or log in once with `uv run wandb login`
export AGRONOMY_DATA_DIR=/path/to/data        # CIFAR download location (default ./data)
export AGRONOMY_OUTPUT_DIR=/path/to/outputs   # run directories (default ./outputs)
```

To use another tracker, add one of these overrides to any command below:

- `tracker=mlflow`: needs no extra; the SQLite store is in `$AGRONOMY_OUTPUT_DIR/mlflow`.
- `tracker=wandb_offline`: for nodes without internet; upload the runs later with
  `wandb sync`.
- `tracker=none`: no tracking.

The Hydra run directories, which also hold the saved models with the wandb tracker, are
created under `$AGRONOMY_OUTPUT_DIR/hydra_outputs/`.

### Grown models

```bash
# WRN-28-1, CIFAR-10, seed 0
uv run agronomy --config-name gradmax_wrn
# Another cell of the grid
uv run agronomy --config-name gradmax_wrn dataset_config=cifar100 general.seed=1
# Whole WRN grid: CIFAR-10/100 x seeds 0, 1, 2 (6 runs)
uv run agronomy --config-name gradmax_wrn_sweep -m

# VGG-11, CIFAR-10, seed 0
uv run agronomy --config-name gradmax_vgg
# There is no VGG sweep file: give the grid on the command line (6 runs)
uv run agronomy --config-name gradmax_vgg -m dataset_config=cifar10,cifar100 general.seed=0,1,2
```

The paper reports VGG-11 on CIFAR-10 only, so `dataset_config=cifar10 general.seed=0,1,2`
is enough to compare with Table 1.
To reproduce as close as possible the paper's results, you should add the options described in {ref}`VGG-11 overrides <gradmax-vgg-overrides>`.

(gradmax-baselines)=
### Baselines

The paper compares the grown models with the seed architecture trained without growth
(*Baseline-S*) and with the target architecture trained from scratch (*Baseline-B*).
Both are trained for 200 epochs. The overrides below remove all growth steps and train
for 200 epochs (with `T_max` updated to match):

```bash
# WRN-28-1 Baseline-S (seed width): 6 runs
uv run agronomy --config-name gradmax_wrn -m \
  growing=none schedule.growth_steps_per_layer=0 schedule.growth_warmup_steps=0 \
  schedule.training_steps_after_growth=200 lr_scheduler.scheduler_object.T_max=200 \
  tracker.experiment_name=gradmax-small-baseline \
  dataset_config=cifar10,cifar100 general.seed=0,1,2

# WRN-28-1 Baseline-B (full width): add model.reduction_factor=1.0
uv run agronomy --config-name gradmax_wrn -m \
  growing=none schedule.growth_steps_per_layer=0 schedule.growth_warmup_steps=0 \
  schedule.training_steps_after_growth=200 lr_scheduler.scheduler_object.T_max=200 \
  model.reduction_factor=1.0 tracker.experiment_name=gradmax-big-baseline \
  dataset_config=cifar10,cifar100 general.seed=0,1,2
```

For VGG-11, use the same no-growth overrides with `--config-name gradmax_vgg` and
`dataset_config=cifar10`:

- **Baseline-B**: add `model.reduction_factor=1.0`.
- **Baseline-S of the paper** (every convolution at 1/4 width: 16, 32, 64, 64, 128, 128,
  128, 128): add `model.reduction_factor=1.0 '+model.hidden_channels=[16,32,64,128,128]'`
  (578 410 parameters on CIFAR-10).
- **Seed of `gradmax_vgg` without growth**: use the no-growth overrides alone. This is
  not the paper's Baseline-S, because the seed differs (see {ref}`gradmax-deviations`).

The runs keep the run names of the grown models (for example `WRN-28-1-cifar10-seed0`),
so the commands above put them in separate experiments with `tracker.experiment_name`.
To reproduce as close as possible the paper's results, you should add the options described in {ref}`VGG-11 overrides <gradmax-vgg-overrides>`.

### On a SLURM cluster

Add the submitit launcher (`uv sync --extra wandb --extra slurm`) to any `-m` command. Its
defaults ask for no GPU and a 60-minute time limit, so set at least:

```bash
uv run agronomy --config-name gradmax_wrn_sweep -m hydra/launcher=submitit_slurm \
  hydra.launcher.partition=<partition> hydra.launcher.gpus_per_node=1 \
  hydra.launcher.timeout_min=<minutes>
```

### Cost

A grown run makes 214 SGD steps:

- 206.8 epochs, that is 80 652 iterations of batch 128;
- 12 growth steps, each computed on one batch;
- an evaluation of the test set after each of the 226 schedule steps.

A baseline run makes 200 epochs. Reproducing the three Table 1 rows below with three
seeds takes 27 runs (GradMax, Baseline-S and Baseline-B, for WRN-28-1 on CIFAR-10 and
CIFAR-100 and for VGG-11 on CIFAR-10), about 5 500 CIFAR training epochs in total.

## Target: the paper's results

Test accuracy (%) reported in **Table 1 of the paper** (mean ± std over 3 seeds; the
paper's Firefly column is a simplified Firefly that directly minimises the training
loss).

| Dataset | Network | Baseline-S | Baseline-B | Random | Firefly | GradMax |
|---|---|---|---|---|---|---|
| CIFAR-10 | WRN-28-1 | 89.9 ± 0.3 | 92.9 ± 0.2 | 90.6 ± 0.2 | 90.8 ± 0.3 | 91.1 ± 0.1 |
| CIFAR-10 | VGG-11 | 84.1 ± 0.1 | 86.6 ± 0.3 | 83.8 ± 0.6 | 84.0 ± 0.2 | 84.4 ± 0.4 |
| CIFAR-100 | WRN-28-1 | 63.7 ± 0.0 | 69.3 ± 0.1 | 66.7 ± 0.4 | 66.5 ± 0.1 | 66.8 ± 0.2 |

The paper gives no number for VGG-11 on CIFAR-100. The Random and Firefly columns have no shipped config.

## Reproduction: The agronomy's results
Results obtained after launching the experiment with the lines presented in 'Grown Models' section and 'Baselines' section. The reference code has no validation split and no model selection, so we compare these
numbers with the test accuracy at the end of training, logged as
`performance/accuracy/final_test`. Without a validation split, the logged
`performance/accuracy/best_test` is this same final value.

| Dataset | Network | Baseline-S | Baseline-B | GradMax |
|---|---|---|---|---|
| CIFAR-10 | WRN-28-1 | 89.3 ± 0.3 | 92.2 ± 0.2 | 90.1 ± 0.1 |
| CIFAR-10 | VGG-11 | 83.6 ± 0.1 | 86.5 ± 0.5  | 86.0 ± 0.3 |
| CIFAR-100 | WRN-28-1 | 60.6 ± 0.5 | 67.0 ± 0.2 | 63.1 ± 0.8 |
| CIFAR-100 | VGG-11 | 47.0 ± 0.4 | 48.1 ± 0.2 | 49.4 ± 0.4 |

The software versions of these runs are in {ref}`gradmax-versions`.

(gradmax-versions)=
## Software versions

Each row is one set of results. Add a row when the results are run again, and keep
the old rows. agronomy is identified by its commit: commit the changes before a run
so that the commit describes the code that ran. gromo is installed from git, so its
commit is the one `uv.lock` pins.

| Results | Date | agronomy | gromo | Python, PyTorch, torchvision, NumPy |
|---|---|---|---|---|
| Paper (ICLR 2022) | 2022 | not used: the paper ran [google-research/growneuron](https://github.com/google-research/growneuron) | not used | see growneuron |
| Agronomy results above | 2026-12-18 | 0.1.0.dev0, commit `1fe53ff` + uncommitted changes | 0.3.0.dev0, [sebVelut/gromo](https://github.com/sebVelut/gromo) branch `fix/conv-in-extension-tensor-s-shape`, commit `0a4abfd` | 3.11.7, 2.15.0, 0.29.2, 2.4.6 |

These versions were read in the local clone. The runs were made on a SLURM cluster,
with a CUDA build of PyTorch. The header of each `slurm-*.out` log gives the
agronomy commit (`git log -1`) and its uncommitted changes (`git status`): check them
against this row.

To print these versions in the clone:

```bash
git describe --always --dirty   # agronomy commit; "-dirty" = uncommitted changes
uv run python -c "
import importlib.metadata as md, json
for p in ['agronomy', 'gromo', 'torch', 'torchvision', 'numpy']:
    d = md.distribution(p)
    url = json.loads(d.read_text('direct_url.json') or '{}')
    print(p, d.version, url.get('vcs_info', {}).get('commit_id', '')[:7])
"
```


(gradmax-deviations)=
## Known deviations

Unless stated otherwise, the effect of these deviations has not been measured.

### Architecture
#### Non fixed deviations

- **VGG-11 seed and grown layers.** gromo's VGG builder applies `reduction_factor`
  only to the convolutions that are not the last of their stage, and grows only the
  layers that follow a reduced convolution. With `reduction_factor: 0.25`, the seed is
  therefore 64, 128, 64, 256, 128, 512, 128, 512 channels instead of 16, 32, 64, 64,
  128, 128, 128, 128. It has 2 367 946 parameters (26% of the full network) instead of
  about 6% for a 1/4-width VGG-11. Only the first convolution of stages 3, 4 and 5 grows
  (by 16, 32 and 32 channels per step), instead of all 8 layers. The VGG runs therefore
  do not test the paper's VGG setting. Their gap to the paper's Baseline-S is not
  comparable with the paper's, and no override fixes this.
- **Initialisation.** The reference uses He-normal initialisation (fan-in) for every
  convolution. gromo's ResNet keeps PyTorch's default initialisation, whose standard
  deviation is about 0.41 times the He-normal one. gromo's VGG uses Kaiming-normal
  initialisation with fan-out. In a network without normalisation, the initial scale can matter.
- **WRN-28-1 normalisation.** The paper's "networks without batch norm" are, in the
  reference code (`normalization_type='none'`), networks without the BatchNorm between
  the two convolutions of a block. The pre-activation BatchNorm of every block and the
  final BatchNorm are kept. `model.normalization: null` removes all of them, so
  agronomy's WRN has no normalisation layer at all. This changes the baselines as much
  as the grown models.

#### Fixed deviations
- **VGG-11 downsampling and classifier.** The reference network has no MaxPool: it
  downsamples with stride-2 convolutions and classifies with a stride-2 $3 \times 3$ convolution. gromo's VGG uses MaxPool after each stage and a linear classifier. Its   convolutions also have biases, which the reference's do not. It is possible to change MaxPool for stride-2 conv by adding `+model.downsampling=stride`.
- **WRN-28-1 resolution.** gromo's ResNet builder skips the downsampling of the second
  stage for small inputs, so the shipped network works at 32, 32 and 16 pixels instead
  of 32, 16 and 8. The parameter count is the same, but the activations, and hence the
  compute, of stages 2 and 3 are 4 times larger. Add `+model.skip_first_downsample=false`
  to obtain the 32→16→8 network of the paper.


### Growth
#### Non fixed deviations
- **Restricted outgoing kernels.** As explained above, the outgoing kernels of new
  neurons are $1 \times 1$ kernels at the centre of the $3 \times 3$ filter (gromo's
  default restricted convolution). The paper uses full $3 \times 3$ kernels. This is a
  constrained version of the paper's GradMax, so the initial gradient norm can only be
  smaller. After growth, SGD trains the full kernels.

#### Fixed deviations
- **Growth timing and length.** As explained in the previous section, the shipped
  schedule grows about one spacing (2 600 iterations) later than the reference at every
  step, and trains for 206.8 epochs instead of 200. The paper's schedule ablation (on ImageNet)
  finds earlier growth better. For VGG, Adding `schedule.growth_warmup_steps=19
  lr_scheduler.scheduler_object.T_max=207` gives growth at iterations 9 906 to 37 362 and
  77 922 iterations in total (199.8 epochs).

### Optimisation and data
#### Non fixed deviations
- **Momentum after growth.** After each growth step, agronomy creates a new optimiser,
  so the momentum buffers of all weights are reset, 12 times per run. The reference
  copies the momentum of the existing weights and starts the new weights at zero
  (`carry_optimizer=True`). The schedule itself continues from where it was.
- **LR update granularity.** The cosine schedule is updated once per SGD step (a full or
  partial epoch) instead of once per iteration. The partial epochs, 0.4 epoch long, count
  as a full step.

#### Fixed deviations
- **Data pipeline.** The padding (4 pixels, reflect instead of 2 pixels, zeros) and the
  per-channel mean/std normalisation of the inputs differ from the reference (see the
  table). The effect is expected to be small. Add `dataset_config.transforms.augmented.transforms.0.padding=2` and `dataset_config.transforms.augmented.transforms.0.padding_mode=constant` to fix it.
