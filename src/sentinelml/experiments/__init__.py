"""Phase 3 experiments.

Each experiment wires the Phase 2 materialised output (:mod:`sentinelml.models.dataset`)
through a set of models (:mod:`sentinelml.models.baseline`, :mod:`sentinelml.models.linear`)
and the shared evaluation harness (:mod:`sentinelml.models.metrics`) into a
reproducible report. The experiments mirror the methodology:

* **E1** — binary benign-vs-attack detection (:mod:`.e1`).
* **E2** — coarse-family multiclass (added with the scikit-learn models).
* **E3** — attack families held out of training (:mod:`.e3`; needs numpy).
* **E5** — cross-dataset generalisation to UNSW-NB15 (:mod:`.e5`; needs numpy).

The E1 and E2 runners are standard-library only and model-agnostic: they take anything
implementing the ``fit`` / ``predict`` interface, so the later scikit-learn and
XGBoost models drop into the same harness and produce comparable numbers.
"""
