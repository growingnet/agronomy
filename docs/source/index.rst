Agronomy
========

Agronomy runs **train-and-grow** experiments on growing neural networks built with
`GroMo <https://github.com/growingnet/gromo>`_. Training alternates SGD epochs with
*growth steps* that add neurons to the network, following a growth schedule. Every
part of an experiment is set in `Hydra <https://hydra.cc>`_ configs.

.. note::

   Early development: the code is being ported from an internal research
   repository.

.. toctree::
   :maxdepth: 2

   Installation <installation>
   Reproducing published experiments <reproducing/index>
   Contributing <contributing>
   API reference <api>
   Release notes <whats_new>
