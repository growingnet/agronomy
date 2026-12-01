"""Every shipped top-level config composes and its interpolations resolve."""

from importlib.resources import files

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf


CONFIG_DIR = files("agronomy.configs")
TOP_LEVEL_CONFIGS = sorted(
    p.name.removesuffix(".yaml") for p in CONFIG_DIR.iterdir() if p.name.endswith(".yaml")
)


def test_expected_configs_are_shipped():
    assert {
        "config",
        "gradmax_wrn",
        "gradmax_wrn_sweep",
        "gradmax_vgg",
        "base_eeg",
        "eeg_full",
        "eeg_growth",
    } <= set(TOP_LEVEL_CONFIGS)


@pytest.mark.parametrize("config_name", TOP_LEVEL_CONFIGS)
def test_config_composes_and_resolves(config_name):
    with initialize_config_module(config_module="agronomy.configs", version_base=None):
        cfg = compose(config_name=config_name)
    OmegaConf.resolve(cfg)
    for group in ("dataset_config", "model", "optimizer", "growing", "schedule"):
        assert group in cfg
