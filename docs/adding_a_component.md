# Adding a component

Every swappable part is a small class that registers itself under a name. A config then uses it
with `type: <name>`, and every other key in that config section is passed to the constructor. Put
the class in the matching subpackage and import that module in `src/mm_neuro/runner.py`, next to
the other registration imports. `mm-neuro list` should then show it.

## Model

```python
from mm_neuro.models.base import Model
from mm_neuro.registry import register

@register("model", "my_model")
class MyModel(Model):
    supported_tasks = ("regression",)            # or ("classification",), or both

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        alpha = self.cfg.get("alpha", 1.0)       # config keys arrive in self.cfg
        ...                                      # use X_val/y_val only for model selection
        return self

    def predict(self, X_test):                   # classification: a score, e.g. P(class 1)
        ...
```

## Dataset

Subclass `mm_neuro.datasets.base.Dataset` and register it as `("dataset", name)`. You need:
- `load(targets, fold=None, columns=())`: return a `Data(X, Y, targets, ids, meta)`.
  - Keep every subject. Missing targets are NaN in `Y`.
  - Keep raw values, NaN included, so a harmonizer can handle them.
  - `meta` holds per-subject columns. It must include any `columns` asked for (sites,
    covariates, stratify columns).
- `clean(X, meta)`: make features model-ready (NaN handling, masking). It's called after
  harmonization.
- `resolve(path)`: turn the dataset's relative paths into absolute ones.

The existing `manifest` dataset covers most cohorts by configuration alone. It has:
- per-fold feature files (`{fold}` in the path);
- extra tables, joined inner if they supply a target and left otherwise;
- regex-derived columns (`derive:`);
- exclusion and full-coverage filters;
- an edge mask from dropped parcels.

## Task

Subclass `mm_neuro.tasks.base.Task` and register it as `("task", name)`. Set `name` and
`primary_metric`, and implement `metrics(y_true, y_pred) -> dict`. Models declare which task
names they support through `supported_tasks`. The planned `subtyping` task (phase 2) would fit
here: cluster labels in place of `y_pred`, and stability or clinical-validity metrics.

## Protocol

Subclass `mm_neuro.protocols.base.Protocol` and register it as `("protocol", name)`. Implement
`splits(dataset, targets, columns=())`, which yields `(data, Split(name, group, train, val,
test, level))`.
- **Groups.** Predictions are pooled and scored once per `group`.
- **Levels.** `level` labels groups to summarize together, such as N in a power curve.
- **Target availability.** Training indices may include subjects missing a target, which a
  harmonizer can still use; the runner drops them before fitting the model.

## Harmonizer

Subclass `mm_neuro.harmonizers.base.Harmonizer` and register it as `("harmonizer", name)`.
Implement `fit_transform(X, meta, train_mask)`: estimate from `X[train_mask]` only and return all
rows. List the per-subject columns you need in `required_columns`.

## Feature extractor

Subclass `mm_neuro.features.base.FeatureExtractor`. Decorate it with `@register_feature(name,
"SUBJECT_LEVEL" | "GROUP_FITTED", requires=[...])`. Implement `transform(subject)`, `fit(subjects)`
(for group-fitted extractors) and `feature_names()`.
- **Group-fitted extractors** are fit on each split's training subjects only, enforced by the
  runner.
- **Subject-level outputs** are cached across splits.

`features_mode: append` adds the extracted features to the dataset's own features instead of
replacing them.

## Figure or stat

- **Figure:** add a function `(outputs, task, fig_dir) -> [paths]` to `FIGURES` in
  `src/mm_neuro/figures.py`.
- **Stat:** add a function `(y_true, y_pred) -> dict` to `STATS` in `src/mm_neuro/runner.py`.

## Checking a new component

Write a unit test under `tests/unit/`; `test_leakage.py` shows spy components. Run `mm-neuro
check <config>` before a full run. If you touched the core, rerun `tools/run_anchors.sh`.
