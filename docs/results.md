# Results in brief

What each experiment asked and found. Full tables, checks and caveats are in
[dataset_analysis.md](../research/dataset_analysis.md), the reasoning in [decisions.md](decisions.md) and
the speed and memory figures in [benchmarks.md](benchmarks.md).

## E1: attack or not?

Trained on 1.09 M flows, tested on 360,000. XGBoost and random forest are
nearly equal and near-perfect (macro-F1 0.9998 / 0.9997); scikit-learn logistic regression
plateaus at 0.9831 (validating the from-scratch stdlib model at 0.9795); the
isolation forest trails at 0.59 attack recall. A small neural network (MLP) comes close at 0.9996,
but makes about twice as many mistakes as XGBoost and takes 18 times as long to train.

## E2: which kind of attack?

Accuracy stays 0.9998 but macro-F1 drops to **0.8736** for
both trees (MLP 0.8693) — naming the family is genuinely harder. The linear model collapses
on minority families (Bot 0.02, WebAttack 0.05 recall) where the trees reach 0.98–1.0 and
the MLP 0.97–1.0, which is the argument for a non-linear model. (Nine in ten WebAttack flows are failed
attempts that sent no data. We count those as attacks; the dataset's authors do not.)
Macro-F1 is capped at 8/9 ≈ 0.889 because Heartbleed has zero test support under the
D13 split.

Those near-perfect in-dataset scores reflect how separable CICIDS2017 is, not
real-world accuracy, and E5 and E6 show it.

## E3: does it catch attacks it never saw?

With one attack family left out of training, XGBoost at its default
cut-off still catches 99.9 % of DDoS but only 9 to 53 % of the other larger families. Allowing 1 %
false alarms raises that to 88 to 100 %, but only part of it is dependable: port-scan recall falls
from 96 % to 4 % once other attacks' failed attempts are removed from training, and brute force
swings between 39 % and 100 % from one refit to the next. The exported model uses the 1 % setting,
which costs 2,346 false alarms on the test split instead of 24; `--false-alarms` changes it when
exporting, `--alert-above` when scoring ([decisions D25](decisions.md)). The MLP, nearly as good
on known attacks, catches 0.5 to 62 % of those same families at 1 % false alarms. Log-scaled inputs
close most of that gap for brute force and web attacks but not for DoS, port scans and Bot, so
XGBoost stays the detector ([D26](decisions.md)).

## E5: does it work on another network?

Trained on CICIDS2017 and tested on UNSW-NB15, XGBoost falls from
ROC-AUC 1.0000 to **0.697**, and to **0.388** in the other direction (0.5 is guessing). At its
deployed threshold it would flag 38 % of UNSW's normal traffic. Of the 39 features that carry
signal on both networks, 26 point in opposite directions. Part of the gap comes from the two
datasets using different versions of the flow extractor, which this test cannot separate out.

## E6: what does the high score rest on?

The detector does not need the destination port, the features that
fingerprint a machine or the reset flags: without any one group it still catches over 99.9 % of
attacks. But the port, two TCP window sizes and the smallest header *alone* catch 99.8 % at 0.3 % false
alarms (macro-F1 0.9958). They describe the lab's machines and tools, not what an attack does, so
a near-perfect score on this dataset does not show that a model understands attacks ([D28](decisions.md)).

## How much does the usual random split flatter it?

Most published work shuffles all flows before splitting. Doing that here raises XGBoost's
macro-F1 only from 0.9998 to 0.9999, but it changes what a strict false-alarm budget seems to deliver:
at 0.1 % false alarms, logistic regression catches 89 % of attacks on a random split and 6 % on ours,
where bursts of unusual benign traffic are not spread evenly over training and test
([D29](decisions.md)).
