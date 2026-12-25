"""Phase 3 detection models and the shared evaluation harness.

This package starts standard-library only, on purpose, mirroring the Phase 2
data pipeline: the evaluation metrics (:mod:`.metrics`), the model interface and
baselines (:mod:`.baseline`), and the loader for the Phase 2 materialised output
(:mod:`.dataset`) all run on any CPython with nothing installed and are tested on
tiny synthetic fixtures.

The heavier models from the methodology — scikit-learn (LR, RF, Isolation
Forest) and XGBoost — plug into the same ``fit`` / ``predict`` interface and the
same metrics, and are added once the scientific stack is installed. Keeping the
harness dependency-free means the evaluation protocol is fixed and tested before
any of those land, so model results are comparable and reproducible.
"""
