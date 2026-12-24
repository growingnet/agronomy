.. _whats_new:

.. currentmodule:: agronomy

What's new
==========

.. NOTE: there are 3 separate sections for changes, based on type:

- "Enhancements" for new features
- "Bugs" for bug fixes
- "API changes" for backward-incompatible changes

.. _current:

Develop branch
--------------

Enhancements
~~~~~~~~~~~~

- Reproduction pages for GradMax (Evci et al., ICLR 2022) on CIFAR-10/100 and for the
  EEG experiments of Velut et al. (IJCNN 2026), with the results obtained with
  agronomy, the software versions used and the known deviations from the papers
  (Sébastien Velut).
- ``agronomy_eeg`` loads and aligns the recordings with ``StarVEP_eeg_functions``,
  installed from git (Sébastien Velut).
- Initial package structure, port of the internal ``hydra_script`` train-and-grow
  experiments (Théo Rudkiewicz).

Bugs
~~~~

- The EEG configs set ``growing.statistical_threshold``, which is not read, so the
  default threshold of 1e-3 was used. The threshold is now set in
  ``growing.compute_optimal_updates_kwargs.statistical_threshold``, at 0.01 as in the
  paper (Sébastien Velut).
- ``dataset_config=dry-ricker`` band-pass filters up to 45 Hz, as in the paper,
  instead of 40 Hz (Sébastien Velut).

API changes
~~~~~~~~~~~

- The EEG configs log to Weights & Biases by default: install the ``wandb`` extra, or
  pass ``tracker=mlflow`` (Sébastien Velut).
- ``agronomy_eeg.Alignments`` and ``agronomy_eeg.STLDataLoader`` are removed: import
  them from ``starvep_eeg_functions`` (Sébastien Velut)
