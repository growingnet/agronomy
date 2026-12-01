# Model Configuration (`model/`)

Defines the neural network architecture.

## Common Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | **required** (unless `_target_`) | Model family identifier. See supported values below. |
| `_target_` | str | – | Instead of `model`: any callable `(input_shape, out_features, device, **kwargs)` returning the model; the other keys are passed as they are (e.g. `eeg_cnn.yaml`). |
| `activation` | str | `relu` | Activation function (`relu`, `leaky_relu`, `relu_derivative_one_at_zero`, ...; converted by gromo's `activation_fn` for `model` families). |

## Supported Model Families

| `model` value | Class | Description |
|---------------|-------|-------------|
| `resnet` | `init_full_resnet_structure` | ResNet with growing support. Main architecture for growth experiments. |
| `true_resnet` | `get_resnet` | Standard torchvision-style ResNet (no growing support). |
| `perceptron` | `Perceptron` | Single-layer perceptron. |
| `mlp` | `GrowingMLP` | Multi-layer perceptron with growing support. |
| `residual_mlp` | `GrowingResidualMLP` | Residual MLP with growing support. |
| `mlp_mixer` | `GrowingMLPMixer` | MLP-Mixer with growing support. |
| `vgg` | `init_full_vgg_structure` | VGG with growing support. |

## ResNet-Specific Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `number_of_blocks_per_stage` | int | varies | Number of residual blocks per stage. 1 = ResNet10-like, 2 = ResNet18-like. |
| `nb_stages` | int | (default from builder) | Number of residual stages. |
| `inplanes` | int | (default from builder) | Number of channels after the initial convolution. |
| `reduction_factor` | float | (default from builder) | Multiplier for channel widths. `1` = full width; values < 1 reduce the model size. |
| `normalization` | str | (default from builder) | Normalization layer type (e.g., `group` for GroupNorm). |
| `hidden_channels` | list | (auto) |  Explicit per-stage channel counts, overriding the default channel progression. Exact format depends on the model builder. |

## EEG Model Parameters (`eeg_cnn.yaml`, EEG use case)

Built by `agronomy_eeg.eeg_model.build_eeg_model` (needs `uv sync --group eeg`).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `initial_last_layer_size` | int | `256` | Initial width of the hidden layer of the growing head. |
| `activation` | str | `leaky_relu` | Activation of the head (`leaky_relu` = slope 0.3). |

## Available Configs

| Config | Family | Description |
|--------|--------|-------------|
| `resnet_mini.yaml` | resnet | Small ResNet (1 block/stage, 3 stages, 16 inplanes); default of `config.yaml` |
| `wrn28_1_dropout.yaml` | resnet | WRN-28-1-like ResNet (4 blocks/stage, 3 stages), dropout 0.3 by default |
| `vgg11.yaml` | vgg | VGG-11, no normalization, one FC layer |
| `eeg_cnn.yaml` | `_target_` | EEG CNN with a growing linear head (EEG use case) |

## Adding a New Model

Add `<name>.yaml` either with `model: <family>` and the builder's keyword arguments,
or with a `_target_` to your own builder (see above). Keep it in your own config
directory and add it with `--config-dir <dir>` or `hydra.searchpath=[file://<dir>]`.
