# Use cases with their own code

Some use cases need code that is too specific for `agronomy` itself, and too large
or too important to be a simple example. Each such use case lives here as its own
package, a member of the uv workspace of this repository. It is installed through a
dependency group and is never part of the `agronomy` wheel.

| Folder | Package | Install | Status |
|---|---|---|---|
| `eeg/` | `agronomy-eeg` (`agronomy_eeg`) | `uv sync --group eeg` | Temporary copy of [StarVEP_eeg_functions](https://github.com/sebVelut/StarVEP_eeg_functions), removed once that repository can be installed as a package |

The Hydra configs of a use case ship with `agronomy` (e.g. `--config-name=eeg_growth`).
They refer to the use-case code through `_target_`. They compose without the package,
but running them requires its dependency group.
