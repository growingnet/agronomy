import torch
from agronomy_eeg.eeg_model import build_eeg_model


def test_build_eeg_model_forward():
    """The EEG model maps (B, 1, 8, 175) windows to (B, 2) logits."""
    model = build_eeg_model(
        input_shape=(1, 8, 175), out_features=2, device=torch.device("cpu")
    )
    model.eval()
    assert model(torch.randn(3, 1, 8, 175)).shape == (3, 2)


def test_get_dataset_importable():
    from agronomy_eeg.get_dataloader import get_dataset

    assert callable(get_dataset)
