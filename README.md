# mm-neuro

A lightweight, config-driven evaluation harness for neuroimaging phenotype prediction.
One YAML file per experiment names every part (dataset, harmonizer, features, model, task,
protocol) by `type`, plus the output, log and figure folders. Every part sits behind a small
interface, so any one of them can be replaced by writing one class and registering it.

Status: under construction (phase 1, step 1 of 5: registry and config loading).

Install (editable, into an existing environment):

    pip install --no-deps --no-build-isolation -e .
