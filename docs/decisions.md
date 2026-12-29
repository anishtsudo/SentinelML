# Engineering decision log

Short records of non-obvious choices, so later results can be interpreted in context.

## D1 — Python 3.13 in a plain `venv`, not conda base or Homebrew 3.14
The machine has several interpreters (conda base 3.14, Homebrew 3.14, python.org 3.13,
system 3.9). Conda base was first on `PATH`, so `python3` was ambiguous. We pin an
explicit interpreter and isolate with `venv`. 3.13 rather than 3.14 because the
scientific stack (XGBoost, scikit-learn, pyarrow) gets the most testing on the
version before the newest. `setup_env.sh` refuses non-arm64 interpreters, since an
x86 Python under Rosetta would run correctly but invalidate every timing.

## D2 — Lower-bound deps in `pyproject.toml`, exact pins in `requirements.lock.txt`
The package declares what it needs; the lock file records what was actually measured.
Benchmark output will also embed `sentinelml.env.environment_report()`.

## D3 — C++20, CMake presets, Ninja, GoogleTest via FetchContent
Presets make "the release build" a single named thing instead of a set of flags
someone has to remember. GoogleTest is pinned to a tagged release and built from
source with the same compiler, avoiding ABI mismatch with a Homebrew copy.

## D4 — `-mcpu=native` on by default, off for sanitizer builds
Lets the compiler use every instruction the M4 supports. The trade-off is that
binaries are not portable to older chips, which is acceptable for a local research
benchmark but must be stated when reporting numbers.

## D5 — No OpenMP in our own C++ code (for now)
Apple clang ships without OpenMP. We will use `std::thread`/`std::jthread` and a
small thread pool, which keeps the build dependency-free and lets us control
scheduling explicitly. XGBoost's wheel still needs Homebrew `libomp` at runtime.

## D6 — Benchmarks on macOS have specific hazards
- No thread-affinity API: threads beyond the P-core count spill onto E-cores. The
  reference machine has only **4 P-cores** (base M4, verified via `sysctl`), so
  thread-scaling curves are expected to bend after 4 threads. Measurements beyond
  that point mix P- and E-core behaviour and must be labelled as such.
- 16 GB unified memory: dataset loading must be dtype-aware (float32, chunked CSV
  parsing) rather than loading every CSV with pandas defaults (float64/object).
- Thermal/power state matters: run on AC power, Low Power Mode off, warm-up runs.
- Debug builds and sanitizer builds are never benchmarked.

## D7 — `enable_testing()` at top level; GoogleTest as a SYSTEM dependency
CTest only discovers tests through the top-level directory, so `enable_testing()` lives
in the root `CMakeLists.txt` (calling it only in `cpp/` produced "No tests were found").
GoogleTest is declared `SYSTEM` so our strict warning flags don't fire on its headers,
and clang 21's new `-Wcharacter-conversion` is silenced on the `gtest` target alone
(it fires inside GoogleTest 1.15.2's own sources). Result: release builds are clean
under `-DSENTINEL_WARNINGS_AS_ERRORS=ON`.

## D8 — Stage-1 profiler is standard-library only; no dataset download
Two constraints drove this. (1) The python.org 3.13 framework that the `.venv` was
built on was later removed from the machine to free disk space, which broke the venv;
only conda 3.14 (with `pytest` and `psutil`) remains, and the full scientific stack is
not installed. (2) Disk and the 328 MB CNS2022 archive are both things we're keeping
off the machine for now.

So the profiler (`sentinelml.data.profile`) uses **only** the standard library
(`csv`, `hashlib`, `json`, `resource`) — no pyarrow/numpy/pandas — and runs on any
CPython ≥ 3.11 with nothing installed. This is a deliberate deviation from
methodology §3.2, which proposed `pyarrow.csv`; Arrow is deferred to the ingest stage,
where typed columnar output actually needs it. The profiler still streams row by row
(bounded memory, peak RSS reported) and reads files as latin-1 so label bytes
round-trip exactly (e.g. the 0x96 dash in "Web Attack 0x96 Brute Force").

Consequence: the profiler is tested against small synthetic fixtures only. **Update
2026-12-25:** the CNS2022 improved archive was downloaded after all (328 MB, streamed
in place, not extracted — see D9) and the stdlib ingest pipeline was run on the full
2.1 M rows, which resolved the `[VERIFY]` items (see `dataset_analysis.md` §"Real-data
findings"). Rebuilding the full scientific environment (numpy/pandas/pyarrow/
scikit-learn/xgboost) is still deferred to avoid the disk cost until modelling starts.

## D9 — Ran the full stdlib pipeline on the CNS2022 improved dataset (2026-12-25)
Downloaded `CICIDS2017_improved.zip` (343,549,013 B) and ran `sentinelml.data.ingest`
streaming rows straight out of the archive. 2,099,976 rows in ~49 s at ~1.15 GB peak
RSS (the orchestration — dedup grouping dict plus per-row lists — not the `array`
buffers, which are ~90 MB; this is the real ceiling to budget for). Confirmed, against
real bytes: 5 daily CSVs (not the ~8 guessed), 91 columns, the duplicated
`Fwd Header Length` column is gone, the `0x96` dash is now clean ASCII ` - `, `Label`
is column [89] with a new `Attempted Category` [90], and 27 distinct label strings.

## D10 — `Attempted` flows folded into their base class (decision D-B resolved)
The improved release marks tried-but-failed attacks with an ` - Attempted` label
suffix (~12 k rows, corroborated by `Attempted Category` ≥ 0). We fold them into the
base attack class (`DoS Hulk - Attempted` → DoS-Hulk); they are never their own class.
**This departs from D-B**, which recommended counting them as benign, as the dataset's
authors do. (This entry first said it followed D-B. It did not. The choice was
confirmed on 2026-12-25; D24 lists what it means for the results.)
`labels.is_attempted()` preserves the flag for anyone who wants to filter them. Also: `Botnet` (renamed from `Bot`) → Bot; the new composite `Infiltration -
Portscan` (71,767 rows) → Infiltration family, to keep the PortScan class pure.

## D11 — `Dst Port` is a feature; most identifiers are not
Measured both ways. Excluding `Dst Port` collapsed PortScan to ~700 survivors (scan
probes differ only by destination port, so without it they are byte-identical and
dedup removes them) and manufactured ~77 k spurious conflicting duplicates
dataset-wide. We therefore **keep `Dst Port`** (and `Protocol`) as features and drop
only `id`, `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Timestamp`, `Label` and
`Attempted Category`. With `Dst Port` in, global conflicts fall 91,253 → 14,140.

## D12 — Keep the 120 s embargo; one-shot attack bursts are reported qualitatively
**Superseded by D13.** The §3.1 temporal split cuts each class×day episode 60/20/20 by
time, then drops flows within 120 s of a cut. CICIDS2017 attacks are each a single
scripted burst lasting minutes, so both cut points fall within one 120 s window and the
embargo swallows the whole validation slice: DoS-Hulk, DDoS, PortScan, DoS-GoldenEye,
WebAttack-XSS and WebAttack-SQLi all got **val = 0**, and the embargo dropped 40–80 % of
each dense class. The initial call was to keep the embargo and report these classes
qualitatively, but on reflection a *temporal* split within a one-shot attack is
ill-posed enough to fix properly — see D13.

## D13 — Hybrid split: temporal for Benign, group-aware stratified for attacks
Replaces D12. The split strategy is now chosen per episode by family
(`IngestConfig.temporal_families`, default `{"Benign"}`):

- **Benign** keeps the temporal block split + 120 s embargo (`split.assign_sorted`):
  background traffic is continuous, so temporal generalisation is meaningful and
  connection-fragment leakage across a time boundary is a real risk.
- **Attacks** use a **group-aware stratified split** (`split.assign_grouped`): flows are
  grouped by connection (`Flow ID`, else the 5-tuple), whole groups are ordered by a
  stable hash of the key and filled by cumulative count to hit 60/20/20, with **no
  embargo**. Keeping each connection intact is precisely what the embargo was trying to
  approximate, so it does the anti-leakage job without erasing dense bursts, and every
  class with ≥ 3 connections gets non-empty val/test. One-connection classes (e.g.
  Heartbleed) still cannot be split and land wholly in train — reported qualitatively
  (D-D). The group columns are identifiers used for grouping only; they stay out of the
  feature set.

Rationale: a temporal val/test split *within* a single scripted attack tests nothing
real (there is no "later" of a one-shot event), whereas holding out whole connections
tests generalisation to unseen connections of the same attack — the useful question.
Validated on synthetic fixtures, then **re-run on the real dataset (2026-12-25)**: the
dense attack classes that had val = 0 under D12 now split cleanly, and the embargo-drop
falls from 196,780 to 25,040 (Benign only). Regenerated numbers are in
`dataset_analysis.md`. Driver: `scripts/materialize_cicids2017.py`.

## D14 — First E1 detection result (stdlib logistic regression, real data)
With the D13 materialised output (83 float32 features), the stdlib logistic regression
(`sentinelml.models.linear`) run through the E1 harness (`sentinelml.experiments.e1`) on
a 39,059-row train subsample scores **macro-F1 0.980, attack recall 0.972, attack
precision 0.965** on the full 359,977-row test split; the most-frequent floor scores 0.77
accuracy with **attack recall 0.0**. This is the project's first measured detection number
and the floor every later model (scikit-learn, XGBoost) and the C++ engine must beat.

Why a subsample: pure-Python full-batch gradient descent over the full 1.09 M×83 train
matrix is impractically slow; `--max-train-rows` takes a deterministic stride sample. The
full-set training is deferred to the scikit-learn models once the scientific stack is
installed. Benchmark artifacts (`results/*.json`) are git-ignored by policy; the numbers
live here and in `dataset_analysis.md`.

## D15 — Scientific stack in a conda-forge Python 3.12 env (OpenBLAS, not Accelerate)
The reference machine's only interpreter is conda base Python **3.14.7**, which the
project does not support (`requires-python >=3.12,<3.14`) and which lacks reliable
wheels for the full stack. The python.org 3.13 the old `.venv` used was deleted to
save disk (D8). So the scientific stack (numpy, pandas, pyarrow, scikit-learn,
xgboost, matplotlib, psutil) lives in its own **conda-forge env `sentinel`
(Python 3.12)** — see `environment.yml`. Interpreter:
`/opt/homebrew/Caskroom/miniconda/base/envs/sentinel/bin/python`.

conda-forge was chosen over PyPI wheels because it provides XGBoost's `libomp`
cleanly on macOS arm64 (the usual pip pain point). The cost: conda-forge NumPy links
a generic/OpenBLAS backend, **not Apple Accelerate**, so `test_numpy_uses_accelerate`
would fail. Accelerate is explicitly "not a hard requirement for correctness" (the
C++ engine uses its own NEON kernels, not NumPy's BLAS); it only affects the
comparability of Python-side linear-algebra timings. Rather than rebuild a
PyPI/Accelerate env (needs a non-conda 3.12 base + manual libomp, more disk), we
**keep conda-forge and record the backend**: the test now skips (not fails) when the
backend is not Accelerate, naming the real backend. If Python-side BLAS timings are
ever benchmarked rigorously, revisit with a PyPI/Accelerate build.

## D16 — Infinite flow-rate features treated as missing in the model zoo
CICIDS2017 has genuine `inf` values in rate features (e.g. Flow Bytes/s, Flow
Packets/s) for zero-duration flows; the float32 materialisation preserves them.
The stdlib logistic regression tolerates `inf` by saturating the sigmoid, but
scikit-learn's `check_array` rejects any non-finite input. Rather than clip `inf`
to an arbitrary large constant (which would distort StandardScaler and the tree
split thresholds), the zoo (`models/zoo.py`) maps `±inf` → `NaN` and handles
missingness per model: the scikit-learn pipelines prepend a median `SimpleImputer`
(logistic regression, random forest, isolation forest); XGBoost receives the `NaN`
directly and uses its native default-direction missing-value splits. This is a
cleaner, model-agnostic treatment than the stdlib saturation, and is applied
identically at train and eval time. Noted as a small input difference versus the
stdlib baseline when comparing E1 numbers.

## D17 — E1 model zoo result: XGBoost is the detector, stdlib LR is validated
Ran the full E1 panel (stdlib LR, scikit-learn LR / random forest / isolation
forest, XGBoost) on the real CICIDS2017 data — all fit on the same 39,059-row
train subsample, scored on the full 359,977-row test split (`scripts/run_e1_zoo.py`,
`results/e1_zoo.json`). Headline macro-F1 / attack-recall: XGBoost 0.9989 / 0.9985,
random forest 0.9972 / 0.9968, sklearn LR 0.9846 / 0.9733, stdlib LR 0.9795 /
0.9717, isolation forest 0.7833 / 0.5978, most-frequent floor 0.4363 / 0.0000.

Decisions this drives: (1) **XGBoost is the model the C++ engine should ultimately
serve** for the binary task — it dominates on every metric. (2) The from-scratch
stdlib logistic regression is **validated**: it lands within ~0.5 macro-F1 points
of scikit-learn's solver on identical data, so the hand-written full-batch GD is
correct, not just plausible. (3) **Unsupervised anomaly detection (isolation
forest) is a fallback, not the primary approach** on this labelled dataset — benign-
only training recovers only ~60 % of attacks. Caveat: 2 % train sample; the tree
models would likely improve on the full train set, which is now feasible under the
installed stack and worth a follow-up run before locking the C++ target model.

## D18 — Full-train E1: tree models near-perfect, XGBoost ≈ random forest, dataset-easiness caveat
Re-ran the supervised zoo on all 1,093,627 train rows (`scripts/run_e1_zoo.py
--max-train-rows 0 --exclude stdlib_logreg`; results/e1_zoo_full.json). ~104 s wall /
5.8 GB peak RSS on the M4. Macro-F1 / attack-recall: XGBoost 0.9998 / 0.9995, random
forest 0.9997 / 0.9994, sklearn LR 0.9831 / 0.9736, isolation forest 0.7751 / 0.5881.

Conclusions: (1) the tree models gain from the full set (RF +0.0025, XGB +0.0009 macro-F1
over the 2 % sample) and are now **nearly equal** (one run each; not tested statistically) — XGBoost remains the C++-engine
target but only on a hair; random forest is an equally defensible choice. (2) The linear
model has plateaued (more data does not move it), and the unsupervised detector does not
improve either. (3) **The near-perfect scores are a property of CICIDS2017, not evidence of
real-world accuracy** — its flows are highly separable. This reframes the remaining work:
E5 (cross-dataset on UNSW-NB15) is the experiment that actually tests generalisation, and is
now the priority over further tuning on CICIDS2017.

## D19 — E2 coarse-family taxonomy and multiclass result
Collapsed the CNS2022 canonical labels into nine coarse families by attack
*mechanism* (`dataset.FAMILY_MAP` / `to_family`): Benign; Bot; BruteForce
(FTP/SSH-Patator); DDoS; DoS (all DoS-* variants); Heartbleed; Infiltration;
PortScan; WebAttack (BruteForce/XSS/SQLi). Two non-obvious calls:
`Infiltration-PortScan` → **PortScan** (its flows are scans; the attacker's internal
recon), keeping plain `Infiltration` (data movement) separate; and keeping `DDoS`
separate from `DoS`. `to_family` raises on an unmapped label so new data cannot
silently form a stray class.

Full-train E2 (all 1.09M rows, `scripts/run_e2_zoo.py`, results/e2_zoo_full.json):
random forest and XGBoost tie at macro-F1 **0.8736** (accuracy/weighted-F1 0.9998),
scikit-learn LR 0.6050, majority floor 0.0970. Decisions/conclusions:

1. **Macro-F1 is the right E2 metric and it is honest about difficulty.** The binary
   near-perfection (E1 0.9998) does not carry over — naming the family is harder, and
   macro-F1 (equal weight per family) drops to 0.87 where accuracy stays at 0.9998.
2. **Trees are required for minority families.** The linear model collapses on Bot
   (0.02 recall) and WebAttack (0.05); the trees get 0.99–1.0. This, not the binary
   task, is the real argument for XGBoost/RF over logistic regression.
3. **The macro-F1 ceiling is a split artifact, reported explicitly.** Heartbleed has
   zero test instances (11 exist dataset-wide; the D13 temporal/group split placed
   none in test), capping macro-F1 at 8/9 ≈ 0.889. The trees (0.8736) are within ~0.015
   of that; over the eight testable families their macro-F1 is ≈ 0.983. Heartbleed is
   flagged as untestable under this split rather than quietly dragging the headline
   number — a fairer future report would score it separately or require stratified
   representation of singleton classes.

## D20 — `.stm` tree-model serving format (XGBoost → C++)
The C++ engine served only linear `.slm` models, but E1/E2 showed the deployable
detector is XGBoost (0.9998 vs the linear 0.98). Added a tree-ensemble serving path
so the fast engine can run the model we would actually ship.

`.stm` ("Sentinel Tree Model") mirrors `.slm`: a tiny little-endian binary format
(`sentinelml.models.tree_export`) the C++ `TreeModel` (`cpp/.../tree_model.{hpp,cpp}`)
loads with no JSON parser. `TreeModel` exposes the same interface as `LinearModel`
(`probability` / `classify` / `score_into` / `probabilities`) so it drops into the
batched/threaded driver unchanged (the wiring itself is the next step). Version 2 of the
format adds the alert threshold (D25). Scope: binary
`binary:logistic` only (`kind = 1`); multiclass (E2) would need a one-vs-rest or
softmax extension.

Two correctness decisions that make Python↔C++↔XGBoost parity exact:
1. **Parse XGBoost's saved-model JSON arrays.** They are flat, with contiguous node
   indices. (This entry first claimed `get_dump` loses threshold precision. That was
   wrong; see D21.)
2. **Derive `base_margin` empirically** as `xgboost_margin(row) − Σ leaf(row)`,
   asserted constant across reference rows at export time. This reproduces XGBoost's
   raw margin by construction (sidestepping `base_score` representation differences
   across versions) and doubles as a parser-faithfulness check.

Verified: the Python reference and the C++ scorer both match XGBoost's `predict_proba`
to < 1e-5 on the committed fixture (incl. a NaN/missing-value row) and on random
non-linear data (`scripts/make_cpp_tree_fixture.py`, `tests/python/test_tree_export.py`,
`cpp/tests/test_tree_model.cpp`). Next: wire `TreeModel` into `inference::score` and
benchmark XGBoost throughput against the linear engine and pure Python.

## D21 — XGBoost through the whole C++ engine; two parity bugs fixed
`inference::score` and `stream::replay` are now templates over a `BatchScorer` concept
(`n_features()` + `score_into()`), instantiated for `LinearModel` and `TreeModel`. The
tools choose the model type from the file's magic bytes. Compile-time dispatch keeps
virtual calls out of the hot loop.

Serving the real model exposed two bugs the small fixtures had missed:

1. **float32 thresholds compared as float64.** XGBoost's JSON holds the shortest decimal
   for each float32, and parsing it as a Python float gives a slightly different number.
   `hist` places thresholds exactly on data values, so those rows went the wrong way in
   the Python reference (raw-score spread 1.45 on a 109k-row model; 1.5e-5 once rounded).
   Only the Python side was affected, since the file and C++ were always float32. The
   `base_margin` constancy check caught it and blocked the export. **This corrects D20**:
   `get_dump` gives the same 1.5e-5 when rounded, so its precision was never the problem.
2. **Infinity was not treated as missing.** Training maps `inf` to NaN (D16) but the
   scorers tested only for NaN. The `.stm` contract now says any non-finite value takes
   the default direction, in both languages. One test row is affected.

Verified on the full test split against XGBoost itself (`scripts/check_tree_parity.py`):
0 label disagreements in 359,977 rows, max probability error 4.2e-7, and the E1 metrics
recomputed from C++ output match D18 (macro-F1 0.9998).

Speed: about 2x **slower** than XGBoost's own predictor at every thread count
(docs/benchmarks.md). The scorer is a straightforward port, so node layout and row
blocking are the next step for Phase 4. (Done in D22, which made it 2.2x faster.)

## D22 — Lockstep, branch-free tree scoring
`TreeModel::score_into` now walks 16 rows through each tree together, always to the
tree's full depth, with no data-dependent branches. Trees are re-laid at load time:
breadth-first, siblings adjacent, 16-byte nodes in one array. A leaf points to itself, so
rows that arrive early keep stepping without effect. Missing values are checked once per
64-row block, so finite blocks skip the test inside the walk. The `.stm` file format is
unchanged.

Result: 809 -> 171 ms on one thread, from 2.1x slower than XGBoost's own predictor to 2.2x
faster (docs/benchmarks.md, including the variants that did not help). Output is
byte-for-byte identical to the previous scorer on the full test split, because trees are
summed in the same order; the tests hold the batch path to exact equality with a plain
written-out version of the scoring contract.

The loader now validates tree structure (rejecting cycles, shared children and impossible
node counts), so scoring needs no guards.

## D23 — Cross-dataset test on CIC-UNSW-NB15 (decision D-G resolved)
Neither option listed under D-G was needed: CIC-UNSW-NB15 is UNSW-NB15 already re-extracted
with CICFlowMeter, sharing 76 of our 83 features by name. We use the 196 MB sampled file; the
1.9 GB full file adds only ports, protocol, IPs and timestamps. Destination port is therefore absent, which
suits a transfer test because port numbers are specific to a network's services.

Choices:
- Every training source is scored on the same test rows, with a home-trained control.
- The headline threshold comes from the training network's validation split only.
- Models that will be deployed keep their 83 features; the 76-feature models exist only for E5.

Result: ROC-AUC falls from 1.0000 to 0.697 (XGBoost, CIC to UNSW) and 0.388 in reverse.
Part of that is a CICFlowMeter version difference we cannot separate out (see
research/dataset_analysis.md). **Consequence: E1's 0.9998 must never be quoted as detection
accuracy on other networks.** A new network needs its own labelled data and threshold.

Naming: earlier notes called this experiment E3. The methodology's name is E5; its E3
(leave one attack family out) has not been run.

## D24 — Unseen attacks (E3): alert threshold, and failed attempts stay attacks
Leave-one-family-out result (research/dataset_analysis.md): at its default cut-off the detector
misses 47 to 91 % of a larger attack family it was not trained on, DDoS excepted. With the threshold
set for 1 % false alarms it catches lookalikes of known attacks dependably, but brute force and port
scans only under some conditions.

1. **The alert threshold should be set from benign validation traffic at a chosen false-alarm rate,
   not left at 0.5.** The 0.5 cut-off flags fewer than 1 in 10,000 benign flows and pays for it with
   missed new attacks. (Done in D25; until then the C++ engine had 0.5 built in.)
2. **Claims about new attacks must name the family and the threshold.** "Detects unseen attacks" is
   not supported: port-scan recall goes from 96 % to 4 % depending on how failed attempts are labelled.
3. **Failed attempts stay labelled as attacks (decided 2026-12-25).** D-B and the dataset's authors
   recommend benign instead. Nothing has to be re-run, because E1, E2, E3 and the exported models
   already use this labelling. It hardly affects known attacks: under all three policies the control
   model catches 99.87 % or more of DDoS, DoS, PortScan, BruteForce and Bot. It does affect how some
   results should be read:
   - WebAttack results are mostly about empty connections: 91 % of all WebAttack flows, and 370 of the
     410 in the test split, carry no attacker payload.
   - Recall on unseen port scans depends on it (96 % with this labelling, 4 % without).
   - Papers that follow the authors' relabelling count these flows as benign, so their WebAttack and
     benign figures are not directly comparable with ours.
4. **Attack scores are log-odds or vote shares, never rounded probabilities** (see the E5 correction).

## D25 — Alert threshold: log-odds, stored in the model file, set from normal traffic
Acts on D24 item 1. Both C++ models used to label a flow at P ≥ 0.5, fixed in the code.

1. **Decisions compare log-odds, not probabilities.** Near 1, float32 probabilities merge flows
   that score differently: on the test split XGBoost gives 150,686 distinct log-odds but only 36,065
   distinct probabilities. `score_into` can return either, and alerting uses the log-odds. That also
   skips the sigmoid, which matters for the linear model (docs/benchmarks.md) and not for XGBoost.
2. **The threshold is part of the model file** (`.stm` version 2), because it means nothing for any
   other model. Version 1 files still load and keep the 50 % cut-off. `.slm` is unchanged, so the
   linear baseline stays at 50 % unless overridden.
3. **The exporter sets it from benign validation flows**, never from training or test rows
   (`export_e1_xgboost.py --false-alarms`, default 1 %, the setting E3 reports). It goes halfway
   between two scores that occur. This is a precaution: 57 test flows share the exact score it would
   otherwise sit on, and the engine's sums differ from XGBoost's in the last digits. None of the 57
   actually flipped when it was placed there.
4. **`--alert-above` overrides it** in `sentinel_score` and `sentinel_stream`. It takes the log-odds
   of attack, whichever class the model calls positive.

What each setting costs and buys on the test split, from the C++ engine's output (same trained model):

| cut-off | false alarms, of 278,646 benign | known attacks missed, of 81,331 |
|---|--:|--:|
| 50 % (before) | 24 (0.009 %) | 38 |
| 0.1 % budget | 71 (0.025 %) | 11 |
| **1 % budget (default)** | 2,346 (0.84 %) | 1 |

**For attacks the model knows, 1 % is a bad trade:** 37 more caught for 2,322 more false alarms. It is
there for attacks the model was not trained on, where E3 found 88 to 100 % of the larger families
caught instead of 9 to 53 % (DDoS was already at 99.9 %), with the caveats listed there. On a network
where attacks are rare the cost is steep: if 1 flow in 1,000 were an attack, about nine in ten alerts
would be false at 1 %, against fewer than one in ten at the 50 % cut-off. So the budget should follow
from how many alerts someone can look at. It also holds only on the network it was set on (E5).

Verified on the full test split (`scripts/check_tree_parity.py`, which now compares log-odds): at all
three settings the engine and XGBoost make the same decision on all 359,977 rows, with log-odds within
4e-6 of each other. Retraining gave a byte-identical XGBoost model, so only the threshold changed.

## D26 — The neural network (MLP): settings, and why it is not the detector
The last model on the Phase 3 list: a small feed-forward network behind the same interface as the
others (`MLP` in `sentinelml.models.zoo`), so every experiment can run it.

1. **scikit-learn's `MLPClassifier`, not PyTorch.** It is already installed, and one pass over the
   1.09 M training rows takes about 5 s on one core, so a large new dependency would buy nothing. It
   does not expose the output before the sigmoid, which attack scores need (D24 item 4). We compute
   that from the weights and test it against scikit-learn's own probabilities.
2. **Settings come from the validation split, by a rule fixed before the first run**
   (`scripts/tune_mlp.py`): the best mean PR-AUC over three seeds, then the smallest network and the
   fewest passes over the data within one standard error of it. That gave two hidden layers of 256
   and 128 units (54,529 weights), plain inputs and 30 passes.

   | hidden units | inputs | 5 passes | 10 | 20 | 30 |
   |---|---|--:|--:|--:|--:|
   | 64, 32 | signed log | 0.99989 | 0.99992 | 0.99990 | 0.99984 |
   | 64, 32 | plain | 0.99818 | 0.99986 | 0.99991 | 0.99993 |
   | 256, 128 | signed log | 0.99992 | 0.99995 | 0.99989 | 0.99991 |
   | 256, 128 | plain | 0.99984 | 0.99994 | 0.99995 | **0.99996** |

   Validation PR-AUC. The differences are tiny, and the choice sits at the edge of the grid. The grid
   was not extended because the last step, from 20 to 30 passes, gained only 0.00001. Learning rate and
   regularisation are scikit-learn's defaults. XGBoost and the random forest were never tuned, so in
   any comparison the network has had the extra help.
3. **Inputs are standardised on the training rows and clipped at 10 standard deviations, without a
   log.** The plan expected heavy tails to need one, and they are heavy: 49 of the 83 features have
   values more than 20 standard deviations out, the furthest at 975. On known attacks clipping alone
   was enough, and it changes at least one value in 3 % of flows. On unseen attacks the log turned
   out to matter a great deal (item 8).
4. **Protocol is not one-hot encoded**, which the plan called for. TCP and UDP are 99.9 % of training
   flows, and for two values one number carries what two indicator columns would.
5. **No early stopping.** scikit-learn's version holds out random training rows, and near-copies of
   those (same attack run, seconds apart) would stay in the part it trains on.
6. **Each pass must reshuffle the rows, and by default it did not.** scikit-learn restarts an integer
   seed on every `partial_fit` call, so all passes after the first used one order. Found in review
   before any result was read, fixed by passing a generator, and covered by a test.
7. **XGBoost stays the detector, and the MLP is not ported to the C++ engine.** On the same data
   (research/dataset_analysis.md):

   | | XGBoost | MLP (median over seeds) |
   |---|--:|--:|
   | known attacks: missed + false alarms (E1) | 38 + 24 | 68 + 45 |
   | naming the family: macro-F1 (E2) | 0.8736 | 0.8693 |
   | unseen families caught at 1 % false alarms, DDoS excepted (E3) | 88 to 100 % | 0.5 to 62 % (53 to 98 % with the best log-input setting) |
   | other network: ROC-AUC, CIC → UNSW / UNSW → CIC (E5) | 0.697 / 0.388 | 0.567 / 0.326 |
   | training / scoring the test split, in Python | 5.7 s / 0.09 s | 101 s / 0.31 s |

8. **Tuning on known attacks cannot choose a model for new ones.** Item 2 compared settings by PR-AUC
   on known attacks, where plain and log inputs differ by about 0.0001 at most. On brute force it had
   never seen, the MLP catches under 1 % with plain inputs and 60 to 100 % with the log
   (research/dataset_analysis.md, E3 finding 5). So the rule picked the setting that is worse at new
   attacks, by a margin smaller than the spread between seeds. Even with the log it stays clearly
   behind XGBoost on DoS, port scans and Bot. The defaults stay as item 2 chose them, because switching
   on the strength of E3 would be tuning on test data. Choosing a model for unseen attacks needs its
   own procedure: leave families out and score validation data. That applies to XGBoost too, whose
   settings were never tuned for anything.

## D27 — Tuning XGBoost for attacks it was never trained on: designed, then skipped
**Not carried out, so there is no result and XGBoost's settings remain untuned (item 5).** The design
is kept because it answers D26 item 8. The aim was to catch new attacks with fewer false alarms than
the 1 % setting costs (D25).

1. **Tuning on validation data is not enough to be honest here.** The validation and test flows of an
   attack are random parts of the same run (D13), so settings that suit a family's validation flows
   suit its test flows too. The family has to be kept out of the choice, not only out of training.
2. **So every model leaves out two families and is scored on both**
   (`sentinelml.experiments.tuning`). All 15 pairs of the six larger families choose the final
   settings. To judge what tuning is worth on a new attack F, settings are also chosen from the pairs
   that contain F, by how well they catch the *other* family, and those are then tested on F.
3. **The score is the share caught, averaged over false-alarm budgets from 0.01 % to 1 %**, evenly
   spaced in log. That range runs from about what the 50 % cut-off costs to what the exported model
   allows. One budget alone would be a poor guide: many flows share a score, so a large part of a
   family can flip from missed to caught at a single threshold.
4. **The rule was committed before the first run** (`scripts/tune_xgboost.py`). A setting may lose at
   most half a percentage point of the known attacks. Of those within one point of the best score,
   the cheapest for the C++ engine wins. It replaces the current settings only if settings chosen
   without a family beat the current ones on that family's test flows, on average over the six, in
   all five refits.
5. **Skipped on 2026-12-28.** The only run was stopped after 16 of its 30 training sets. The script
   saves at the end, so nothing was kept, and no scores were seen. Whether tuning would help is
   therefore unknown. To pick it up again, run `scripts/tune_xgboost.py` (about 22 minutes, judging
   by the part that ran) and then `scripts/check_xgboost_tuning.py`. The rule in item 4 still stands.

## D28 — Feature ablations (E6): keep all 83 features, change what the score may claim
Result (research/dataset_analysis.md): without the port, the machine fingerprints or the resets
XGBoost stays above 99.9 % of attacks caught, yet the port, two window sizes and the smallest header
alone already catch 99.8 % with 0.3 % false alarms.

1. **The detector keeps all 83 features.** Dropping the port costs 8 points of Bot detection. Dropping
   the fingerprints raises false alarms from 24 to 152, does not make unseen attacks easier to catch
   (E3), and helps on the other network without making it usable (E5). Nothing is gained by removing
   them on this data.
2. **E1's 0.9998 must be quoted together with this.** Four features that describe the lab's machines
   and tools reach 0.9958, so the benchmark cannot tell a detector that understands attacks from one
   that recognises the lab. A detector meant for a new network should be tested without these features there.
3. **Ablations are scored on new flows as well.** Features decide what counts as a duplicate (D11), so
   dropping one can turn test rows into copies of training rows: 95 % of port scans without the port.
   Any later feature change needs the same check (`sentinelml.experiments.e6.new_flows`).
4. **Possibly mislabelled scans are left alone.** 23 / 842 / 388 benign flows (train / val / test) look
   like port scans recorded from the wrong side. Checking needs the IP addresses in the raw files, and
   with all features present they cost the detector almost nothing (24 false alarms in total).

## D29 — Our split stays the reference; random-split scores are never quoted alone
Result (research/dataset_analysis.md, "Random split against ours"): shuffling adds 0.0001 to XGBoost's
macro-F1, but lifts logistic regression from 6 % to 89 % of attacks caught at a 0.1 % budget.

1. **D13 stays.** Both of its rules proved their worth. Holding out whole connections stops the model
   from training on siblings of test flows (all of XGBoost's gain from shuffling comes from 37 port-scan
   pings). Testing benign traffic later in the day shows what a burst does to a threshold.
2. **A false-alarm budget is reported with the rate it really gave.** The threshold comes from one
   period and is used in another, so the two differ. Shuffling hides this.
3. **The exported detector is unaffected.** It uses the 1 % setting (D25), which gives 0.84 % on test.
4. **What our split cannot claim.** Its attacks are divided at random too, so E1 is still an
   optimistic number. A time-ordered attack split needs the raw file's timestamps. If it is ever downloaded
   again, the processed data should keep the start time next to the labels, outside the features.

## D30 — No autoencoder (E4): the anomaly-detection question stays half answered
E4 planned two detectors that learn normal traffic only. The isolation forest was run as part of E1 and
E3. The autoencoder was not built, and this is a choice of effort, not a result.

1. **Why skip it.** At 1 % false alarms the isolation forest catches 0.35 % of attacks (E1) and at most
   2.3 % of any larger family (E3). XGBoost catches 88 to 100 % of the same families without having been
   trained on them. An autoencoder would have to close nearly all of that gap to change the detector.
2. **What this does not show.** It says nothing about how well an autoencoder would do. It learns
   normal traffic in another way, and could beat the isolation forest clearly.
3. **When to reopen it.** If the detector is to run on a network without labelled attacks. XGBoost does
   not transfer there (E5), and a model of that network's own normal traffic is the obvious alternative.
