# agronomy-eeg

Code of the EEG use case of agronomy: StarVEP data loading and preprocessing, and the
EEG growing model.

This is a **temporary copy** of
[StarVEP_eeg_functions](https://github.com/sebVelut/StarVEP_eeg_functions)
(authors: Théo Rudkiewicz, Sébastien Velut). It will be deleted once that repository
can be installed as a package. Agronomy then depends on it through the `eeg`
dependency group.

```bash
uv sync --group eeg
uv run agronomy --config-name=eeg_growth
```
