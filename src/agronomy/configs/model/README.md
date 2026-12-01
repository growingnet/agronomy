# Model Configuration (`model/`)

Defines the neural network architecture.

## Common Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | **required** | Model family identifier. See supported values below. |
| `activation` | str | `relu` | Activation function (`relu`, `leaky_relu`). |

## Supported Model Families

| `model` value | Class | Description |
|---------------|-------|-------------|
| `resnet` | `init_full_resnet_structure` | ResNet with growing support. Main architecture for growth experiments. |
| `true_resnet` | `get_resnet` | Standard torchvision-style ResNet (no growing support). |
| `perceptron` | `Perceptron` | Single-layer perceptron. |
| `mlp` | `GrowingMLP` | Multi-layer perceptron with growing support. |
| `residual_mlp` | `GrowingResidualMLP` | Residual MLP with growing support. |
| `mlp_mixer` | `GrowingMLPMixer` | MLP-Mixer with growing support. |
| `eeg_model` | `EEGModel` | Specialized CNN for EEG data. |

## ResNet-Specific Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `number_of_blocks_per_stage` | int | varies | Number of residual blocks per stage. 1 = ResNet10-like, 2 = ResNet18-like. |
| `nb_stages` | int | (default from builder) | Number of residual stages. |
| `inplanes` | int | (default from builder) | Number of channels after the initial convolution. |
| `reduction_factor` | float | (default from builder) | Multiplier for channel widths. `1` = full width; values < 1 reduce the model size. |
| `normalization` | str | (default from builder) | Normalization layer type (e.g., `group` for GroupNorm). |
| `hidden_channels` | list | (auto) |  Explicit per-stage channel counts. Used in some sweep configs (e.g., `re-run.yaml`), overriding the default channel progression. Exact format depends on the model builder. |

## EEG Model Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `initial_last_layer_size` | int | `256` | Size of the last fully-connected layer. |
| `activation` | str | `leaky_relu` | Activation function. |

## Available Configs

| Config | Family | Description |
|--------|--------|-------------|
| `resnet_mini.yaml` | resnet | Small ResNet (1 block/stage, 3 stages, 16 inplanes) |
| `resnet10.yaml` | resnet | ResNet-10 (1 block/stage) |
| `resnet10_full.yaml` | resnet | ResNet-10 full width (reduction_factor=1) |
| `resnet18.yaml` | resnet | ResNet-18 (2 blocks/stage) |
| `resnet18_full.yaml` | resnet | ResNet-18 full width (reduction_factor=1) |
| `eeg_cnn.yaml` | eeg_model | EEG CNN (256 last layer) |

## Adding a New Model

See the [main CONFIGURATION.md](../../CONFIGURATION.md#how-to-add-a-new-model) for step-by-step instructions.
