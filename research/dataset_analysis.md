# CICIDS2017 — Dataset Analysis

Status: literature review complete; **CNS2022 "improved" release downloaded and
measured 2026-12-25** (see "Real-data findings" below). Every claim below is tagged
with its source. Claims tagged **[VERIFY]** were things we expected but had not
confirmed; the measured ones are now answered in "Real-data findings".

> **Which version was measured.** All numbers in "Real-data findings" are from the
> **CNS2022 improved** release (`CICIDS2017_improved.zip`, S4), not the original S1
> CSVs. Several documented original-release quirks below (the duplicated column, the
> `0x96` dash byte) are therefore *already fixed* in what we measured — noted inline.

## Sources

| Tag | Source | Access |
|---|---|---|
| S1 | Canadian Institute for Cybersecurity, *Intrusion Detection Evaluation Dataset (CIC-IDS2017)*, https://www.unb.ca/cic/datasets/ids-2017.html | read in full |
| S2 | I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018, pp. 108–116 | cited via S1/S3; full text not read |
| S3 | G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", IEEE Security and Privacy Workshops (SPW/WTMC) 2021, pp. 7–12, doi:10.1109/SPW53761.2021.00009 | full text read |
| S3w | Companion site to S3: https://intrusion-detection.distrinet-research.be/WTMC2021/ (extended documentation, tools & dataset pages) | read |
| S4 | L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018", IEEE CNS 2022, pp. 254–262 | companion site https://intrusion-detection.distrinet-research.be/CNS2022/ read; paper full text not read |
| S5 | CICFlowMeter documentation: https://github.com/ahlashkari/CICFlowMeter (README, ReadMe.txt) and https://www.unb.ca/cic/research/applications.html | read |
| S6 | D. Arp et al., "Dos and Don'ts of Machine Learning in Computer Security", USENIX Security 2022, pp. 3971–3988; https://dodo-mlsec.org/ | pitfall definitions read; full text not read |
| — | Lanvin et al., "Errors in the CICIDS2017 dataset and the significant differences in detection performances it makes", CRiSIS 2022 | **not accessed** (HAL blocks automated access); no claims taken from it |

---

## 1. What a network flow is

A flow is a **bidirectional** exchange of packets sharing one 5-tuple
{source IP, destination IP, source port, destination port, transport protocol}
within a time period [S3]. The first packet decides the *forward* direction
(source → destination); the reverse is *backward*, and most statistics are computed
per direction [S5].

A flow ends when [S3, S5]:
- it reaches the **flow timeout** — **120 s in CICIDS2017** [S3] (the tool docs only
  give 600 s as an example [S5]); or
- for TCP, the original CICFlowMeter sees **the first FIN packet** [S3].

Each flow becomes one CSV row: a fixed-length vector of statistics. **The model
never sees packets or payloads**, only these aggregates. That shapes everything:
a flow-based detector judges each connection on its own, with no context from
other flows [S3].

## 2. How CICFlowMeter builds features

CICFlowMeter (formerly ISCXFlowMeter) is a Java tool that reads PCAPs and emits
one CSV row per flow [S5]. Feature groups, documented in [S5]:

| Group | Examples | What it captures |
|---|---|---|
| Volume | Total Fwd/Bwd Packets, Total Length of Fwd/Bwd Packets | how much each side sent |
| Packet size stats | Fwd/Bwd Packet Length Min/Max/Mean/Std, Packet Length Variance, Average Packet Size, Fwd/Bwd Segment Size Avg | payload shape (e.g. tiny probes vs bulk transfer) |
| Timing | Flow Duration (µs), Flow/Fwd/Bwd IAT Mean/Std/Min/Max/Total | inter-arrival times; slow-rate DoS shows up here |
| Rates | Flow Bytes/s, Flow Packets/s, Fwd/Bwd Packets/s | derived from volume ÷ duration |
| TCP flags | FIN/SYN/RST/PSH/ACK/URG/CWR/ECE Flag Count, Fwd/Bwd PSH/URG Flags | handshake and teardown behaviour; scans |
| Headers / windows | Fwd/Bwd Header Length, Init Win bytes (fwd/bwd), Fwd Seg Size Min, Fwd Act Data Pkts | TCP stack and OS fingerprints |
| Bulk / subflow | Fwd/Bwd Bytes/Bulk Avg, Packet/Bulk Avg, Bulk Rate Avg; Subflow Fwd/Bwd Packets/Bytes | bulk-transfer behaviour (rules not documented [S5]) |
| Activity | Active/Idle Min/Mean/Max/Std | on/off periods within a flow |
| Identifiers | Flow ID, Source/Destination IP & Port, Protocol, Timestamp | **not behavioural features** (see §5.4) |

The documentation is incomplete [S5]:
- Units are given only for Flow Duration (µs).
- It doesn't say whether Std is the sample or population standard deviation.
- The "bulk", "subflow" and active/idle threshold rules are not defined.
- Feature counts disagree: the ReadMe lists 76 features, S1 says "more than 80",
  and S3 counts 83 excluding the label.

**[VERIFY]** the exact column list and units from the files themselves.

## 3. Attack categories and schedule

The capture runs from Monday 3 July 2017, 09:00, to Friday 7 July 2017, 17:00 [S1].

| Day | Traffic (official windows, S1) |
|---|---|
| Mon 3 Jul | Benign only |
| Tue 4 Jul | FTP-Patator (09:20–10:20), SSH-Patator (14:00–15:00) |
| Wed 5 Jul | DoS slowloris (09:47–10:10), DoS Slowhttptest (10:14–10:35), DoS Hulk (10:43–11:00), DoS GoldenEye (11:10–11:23), Heartbleed on port 444 (15:12–15:32) |
| Thu 6 Jul AM | Web Attack – Brute Force (09:20–10:00), XSS (10:15–10:35), SQL Injection (10:40–10:42) |
| Thu 6 Jul PM | Infiltration (several windows, 14:19–15:45), including an internal port scan from the compromised Vista host |
| Fri 7 Jul AM | Botnet ARES (10:02–11:02) |
| Fri 7 Jul PM | PortScan (13:55–15:29, firewall on and off), DDoS LOIT (15:56–16:16) |

The official time windows are inaccurate: S3 had to adjust them by hand to
reproduce the labels, and S4 found the SQL injection started about 5 minutes before
its published window. **Never label data from the S1 windows.**

**The testbed** [S1]:
- An attacker network (Kali 205.174.165.73; three Windows 8.1 hosts .69–.71 for DDoS).
- A victim network of 12 machines (Ubuntu, Windows 7/8.1/10/Vista, macOS), with the
  main web server at 192.168.10.50.
- Firewall at 205.174.165.80 / 172.16.0.1; DNS and domain controller at 192.168.10.3.
- Benign traffic comes from the B-Profile system: 25 simulated users over HTTP,
  HTTPS, FTP, SSH and email.

## 4. File organisation

S1 distributes [S1]:
- full PCAPs (11 GB Mon, 11 GB Tue, 13 GB Wed, 7.8 GB Thu, 8.3 GB Fri);
- `GeneratedLabelledFlows.zip`, which includes identifier columns;
- `MachineLearningCSV.zip`, the ML-ready CSVs;
- the user profiles.

S1 gives no row counts. S3 states "over 2.8 million traffic traces categorized into
15 classes".

**[VERIFY]**:
- the exact file names and the per-day / per-half-day split
  (we expect about 8 CSVs: Thursday and Friday split into morning and afternoon);
- which columns `MachineLearningCSV` drops relative to `GeneratedLabelledFlows`.

**Corrected releases** (relevant to the dataset-version decision in methodology.md):
- **WTMC2021** [S3w]: regenerated with a fixed CICFlowMeter, relabelled, and adds
  "Attempted" labels. https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip
  (CSVs regenerated in Oct–Nov 2021 for Idle, Bulk, Down/Up and flow-length fixes).
- **CNS2022 "improved"** [S4]: further label corrections and an
  `Attempted Category` column (-1 = not attempted, 0–6 = category).
  https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
  (328 MB per the directory listing, dated 2023-04-27).
  **[VERIFY]** its columns, file layout, and whether it contains timestamps and IPs.

---

## 5. Data quality: documented problems vs. what we must verify

### 5.1 Flow-construction bugs (documented, S3)

1. **Early TCP termination and "TCP appendices".** The original CICFlowMeter ends a
   TCP flow on the *first* FIN, but under TCP a connection only closes when both
   sides have sent FIN. The remaining ACK and FIN packets then form a separate,
   meaningless flow that inherits the connection's label. **These appendices are
   25.9% of the whole dataset**, and for several attack classes they approach 50%
   [S3].
2. **Direction flips after a timeout.** When a TCP appendix times out, the next flow
   can come out with source and destination swapped. Labelling relies on direction,
   so these attack flows can end up labelled BENIGN [S3].
3. **RST is ignored** as a way to end a flow [S3].
4. **Feature extraction errors** [S3w]:
   - TCP flag counts were only incremented for the first packet, so in this dataset
     they are effectively 0 or 1.
   - Fwd/Bwd PSH and URG counts are wrong.
   - `Fwd Header Length` appears twice.

### 5.2 Labelling problems (documented)

- **Labels come only from IP, port and time window** [S3]. A flow between an attacker
  and a victim during an attack window is labelled malicious even if it carries no
  attack. In the original data, most Web Brute Force and XSS flows have **no forward
  payload**, roughly 2 of 3 Bot connections are rejected, and DoS classes include
  many failed connections. S3 relabels these as `X - Attempted`.
- **DoS Hulk is misimplemented** [S3]. The tool sends `Connection: close` instead of
  keep-alive, so the attack is ineffective. S3 recommends not using it as a malicious
  class. S4 keeps it as DoS Hulk but notes it is strictly "Attempted".
- **Further errors found in S4**:
  - The Infiltration "Cool disk – MAC" traffic was entirely missed by the original
    labelling.
  - Infiltration port scans outside the official window were labelled benign.
  - FTP-Patator contains a successful-login flow.
  - Some packets are out of order (SYN/ACK timestamped before SYN).
  - Identical LOIC flows also occur outside the DDoS window.
- **How much this matters (S3, Table I).** Flow counts per class, original → final:
  - Benign 2,271,326 → 1,823,964
  - DoS Hulk 230,124 → 158,469
  - DDoS 128,022 → 95,123
  - Web Brute Force 1,507 → 151
  - Web XSS 652 → 27
  - Bot 1,956 → 738
  - plus 447,362 Attempted flows

  Overall, "more than 20 percent of original traffic traces are reconstructed or
  relabelled" [S3]. The companion site [S3w] gives a later Benign count of 1,657,069,
  which excludes corrupted and NaN entries after the 2021 regenerations. The figure
  depends on the version, so **[VERIFY]** it against whichever version we use.
- **Attempted flows are not a class.** The authors say: "Under no circumstance should
  the 'Attempted' flows be treated as a separate label"; when in doubt, relabel them
  as Benign [S4].

### 5.3 Shortcut learning (documented, S3)

In the original data, a Random Forest told appendices of different classes apart
using `Fwd Header Len`, `Total Fwd Pkt`, `Min Seg Size Fwd` and `Init Win bytes Fwd`.
It separated appendices from real flows using `SYN Flag Count` and
`Bwd Pkt Len Mean`. None of these has any semantic link to the attacks [S3].

Bot detection in the original data relied on RST packets, so the model learned
"failed connection", not "botnet" [S3].

**Aggregate metrics hid all of this.** Weighted F1 was 0.99 for every dataset
version, while per-class F1 changed sharply. For example, XSS went from 0.18 to 0.79
and Bot from 0.60 to 0.99 [S3, Table II].

### 5.4 Identifier leakage (documented in part, partly our own reasoning)

- **Flow ID, Source/Destination IP, Source Port and Timestamp must be excluded from
  features** [S3]. Attackers have fixed IPs (e.g. 205.174.165.73), so a model can
  learn "this IP is bad" [S1, S6 "spurious correlations"].
- **Destination port** is "up for debate" [S3]. Our view: in this testbed it is
  strongly confounded. For example, Heartbleed targets port 444 only because of how
  the testbed was configured [S1]. The plan was to exclude it from the primary feature
  set. It stays in, because port-scan probes differ only by port (docs/decisions.md D11),
  and E6 below measures what that costs.
- **Timestamps** stay in the data, because the temporal split needs them, but never
  as features.
- **Some features do act as host fingerprints**, such as `Init Win bytes` (OS-specific
  TCP window). This is a softer form of IP leakage. E6 below: with the port, two windows
  and the smallest header are enough to catch 99.8 % of attacks.

### 5.5 Missing, infinite and malformed values

Documented:
- S3w excludes "corrupted entries and entries with NaN numeric features" from its
  counts.
- The duplicated `Fwd Header Length` column [S3w].

To measure ourselves; **[VERIFY]** all of these, since we found no accessible
source with numbers:
- NaN and ±Inf in the rate features (`Flow Bytes/s`, `Flow Packets/s`). We suspect
  they come from flows with zero duration (division by zero).
- Negative values (e.g. `Init Win bytes` = -1, negative IAT or duration).
- Leading whitespace in column names.
- Non-ASCII or mis-encoded characters in label strings (e.g. the dash in
  "Web Attack – …").
- Constant (zero-variance) columns.
- The timestamp format and timezone, and whether it is 12- or 24-hour.

### 5.6 Duplicates

S3 and S4 don't report duplicate-row counts. We couldn't access a reliable source
with numbers, so we quote none. **[VERIFY]**:
- **exact duplicates**: identical feature vectors, with identifiers excluded;
- **conflicting duplicates**: identical feature vectors with different labels;
- **cross-split duplicates**: a test row identical to a training row.

All three are expected to be common for scans and DoS, where one tool emits many
identical flows.

### 5.7 Class imbalance (documented, S3 Table I)

From the S3 final version:
- Benign: 1.82 M flows.
- Large attack classes: PortScan 159 k, DoS Hulk 158 k, DDoS 95 k.
- Five classes have fewer than 200 flows: Web BF 151, Infiltration 32, XSS 27,
  SQLi 12, Heartbleed 11.

A per-class test set for the tiny classes would hold only a handful of flows. S3
itself had 3 SQLi test flows, and all 3 were misclassified.

### 5.8 Limits of the collection environment (documented and reasoned)

- **Simulated traffic.** Benign traffic is generated by 25 scripted profiles [S1],
  and S3 notes the dataset keeps "basic limitations of a simulated environment".
  Real networks are far more varied, so false-positive rates measured here are
  likely optimistic (S6 "lab-only evaluation").
- **One configuration per attack tool.** S3 notes there is no information on whether
  attack tools were run with varied parameters. Detecting *these tool runs* does not
  mean detecting the attack class in general.
- **Attack prevalence is set by the schedule.** It does not reflect real-world base
  rates (S6 "base rate fallacy").
- **Each attack type occurs on a single day.** This limits which splits are possible
  (see methodology.md).
- **The capture is from 2017**, with that era's protocols, TLS versions and OSes.

---

## Real-data findings (CNS2022 improved, measured 2026-12-25)

Measured by streaming `CICIDS2017_improved.zip` (343,549,013 B) through the stdlib
pipeline (`sentinelml.data.{profile,labels,dedup,split,ingest}`), never extracted.
Run: ~49 s, peak ~1.15 GB RSS, on the base M4. Config: `Dst Port` + `Protocol` +
flow statistics as features; identifiers (`id`, `Flow ID`, `Src/Dst IP`, `Src Port`,
`Timestamp`) and `Attempted Category` excluded; temporal 60/20/20 split per class×day
with a 120 s embargo (later replaced by the D13 hybrid split — see below). See
`docs/decisions.md` D9–D13.

**File organisation** (resolves the §4 `[VERIFY]`): **5 CSVs, one per weekday** —
`monday` (371,624), `tuesday` (322,078), `wednesday` (496,641), `thursday` (362,076),
`friday` (547,557). Not the ~8 half-day files we guessed. **91 columns**; `Label` is
column [89], followed by a new `Attempted Category` [90]. Timestamp format
`%Y-%m-%d %H:%M:%S.%f`.

**Row count** (resolves §4): **2,099,976 rows** total — *not* the "2.8 million" S3
quotes for the original release; the improved release's corrections reduce it.

**Fixed quirks** (vs §5.1/§5.2): the duplicated `Fwd Header Length` column is **gone**
(single column at [43]); the `0x96` Windows-1252 dash is **gone** — Web-attack labels
use clean ASCII ` - `. Our dash-folding and duplicate-column handling are retained for
the original release but are no-ops here.

**Labels** (resolves §5.2): **27 distinct strings**. 15 map directly; `Botnet` is a
rename of `Bot`; `Infiltration - Portscan` (71,767) is a new composite; the remaining
12 are ` - Attempted` variants (~12 k rows) folded into their base class (D10).

**Duplicates** (resolves §5.6): dedup over the float32 feature bytes keeps
**1,832,233 / 2,099,976 (87.3 %)**; drops **253,603 exact** (12.1 %) and **14,140
conflicting** (0.67 %). Note the feature set matters enormously: excluding `Dst Port`
raised conflicts to 91,253 and all but destroyed PortScan (D11).

**Per-class split** (train/val/test by count after dedup, then 120 s embargo):

| class | input | exact dup | conflict | train | val | test | embargo |
|---|--:|--:|--:|--:|--:|--:|--:|
| Benign | 1,582,566 | 157,085 | 8 | 849,547 | 272,240 | 278,646 | 25,040 |
| PortScan | 159,066 | 65,451 | 7,370 | 30,092 | 0 | 10,414 | 45,739 |
| DoS-Hulk | 159,049 | 1 | 0 | 75,579 | 0 | 13,042 | 70,427 |
| DDoS | 95,144 | 0 | 0 | 47,103 | 0 | 9,229 | 38,812 |
| Infiltration-PortScan | 71,767 | 28,194 | 6,762 | 19,624 | 4,385 | 5,098 | 7,704 |
| DoS-GoldenEye | 7,647 | 0 | 0 | 4,576 | 0 | 0 | 3,071 |
| DoS-Slowloris | 5,706 | 3 | 0 | 3,030 | 124 | 648 | 1,901 |
| DoS-Slowhttptest | 5,108 | 0 | 0 | 2,394 | 44 | 127 | 2,543 |
| Bot | 4,803 | 2,869 | 0 | 1,140 | 368 | 381 | 45 |
| FTP-Patator | 3,984 | 0 | 0 | 2,261 | 541 | 672 | 510 |
| SSH-Patator | 2,988 | 0 | 0 | 1,690 | 403 | 503 | 392 |
| WebAttack-BruteForce | 1,365 | 0 | 0 | 750 | 131 | 200 | 284 |
| WebAttack-XSS | 673 | 0 | 0 | 331 | 0 | 67 | 275 |
| Infiltration | 81 | 0 | 0 | 38 | 4 | 16 | 23 |
| WebAttack-SQLi | 18 | 0 | 0 | 6 | 0 | 0 | 12 |
| Heartbleed | 11 | 0 | 0 | 6 | 1 | 2 | 2 |

**Caveat — the table above is the OLD temporal-only split (D12), since fixed (D13).**
Because each attack is a single scripted burst, the 120 s embargo around both cut points
erased the whole validation slice for the dense classes: **val = 0 for PortScan,
DoS-Hulk, DDoS, DoS-GoldenEye, WebAttack-XSS and WebAttack-SQLi**, with 40–80 % of each
embargo-dropped. This was the most important problem the real data surfaced. It is now
addressed by the **hybrid split (D13)**: Benign keeps the temporal+embargo split, while
attacks use a group-aware stratified split (whole connections held out, no embargo), so
dense attacks get non-empty val/test.

### D13 hybrid split, re-run on real data (2026-12-25)

Regenerated by `scripts/materialize_cicids2017.py` (same dedup, hybrid split). Dedup is
unchanged (kept **1,832,233**); the split totals become **train 1,093,627 / val 353,589 /
test 359,977 / embargo-drop 25,040** — the embargo now touches Benign only. The dense
attack classes that had val = 0 above now split cleanly, e.g.:

| class | train | val | test |
|---|--:|--:|--:|
| Benign | 849,547 | 272,240 | 278,646 |
| DoS-Hulk | 95,438 | 31,811 | 31,799 |
| DDoS | 57,087 | 19,029 | 19,028 |
| PortScan | 51,747 | 17,249 | 17,249 |
| Infiltration-PortScan | 22,087 | 7,362 | 7,362 |

Materialisation (stage 3) writes **83 float32 features** per flow (91 columns − `Label`,
`Timestamp`, and the 6 excluded identifiers) to per-split `.f32` / `.labels` + a manifest.

### E1 — binary benign-vs-attack detection (first real result, 2026-12-25)

Run with `python -m sentinelml.experiments.e1`. The stdlib logistic regression is trained
on a **39,059-row deterministic stride subsample** of the 1.09 M-row train split (pure-
Python full-batch gradient descent is too slow for the full set; `--max-train-rows 40000
--iters 300 --lr 0.5`), standardised from train statistics, and scored on the **full
359,977-row test split**. Train balance is 77.7 % benign / 22.3 % attack.

| model | accuracy | macro-F1 | attack recall | attack precision |
|---|--:|--:|--:|--:|
| most_frequent (floor) | 0.7741 | 0.4363 | 0.0000 | 0.0000 |
| always_attack | 0.2259 | 0.1843 | 1.0000 | 0.2259 |
| **logistic_regression** | **0.9856** | **0.9795** | **0.9717** | **0.9649** |

The majority-class floor scores 77 % accuracy while catching **zero** attacks — the exact
reason accuracy is not the metric. The logistic model catches **97.2 % of attacks at
96.5 % precision** from a 2 %-of-data sample, with no installed dependencies. This is the
reference the scikit-learn / XGBoost models must beat, and the baseline the C++ engine will
serve. Caveats: single deterministic run; binary task only. Attack families (E2) and another
network (E5) are covered below.

### E1 — full model zoo (scikit-learn + XGBoost, 2026-12-25)

Run with `scripts/run_e1_zoo.py` under the `sentinel` conda env. **Every model is fit on
the same 39,059-row train subsample and scored on the same full 359,977-row test split**, so
the stdlib baseline, the scikit-learn models and the anomaly detector are directly
comparable. The scikit-learn/XGBoost models treat the dataset's `inf` flow-rate features as
missing (median-imputed / XGBoost-native), vs the stdlib model's `inf`-saturation — a small
input difference (decisions D16).

| model | accuracy | macro-F1 | attack recall | attack precision |
|---|--:|--:|--:|--:|
| most_frequent (floor) | 0.7741 | 0.4363 | 0.0000 | 0.0000 |
| stdlib_logreg | 0.9856 | 0.9795 | 0.9717 | 0.9649 |
| sklearn_logreg | 0.9892 | 0.9846 | 0.9733 | 0.9790 |
| random_forest | 0.9980 | 0.9972 | 0.9968 | 0.9944 |
| **xgboost** | **0.9992** | **0.9989** | **0.9985** | **0.9982** |
| isolation_forest | 0.8583 | 0.7833 | 0.5978 | 0.7264 |

Findings. (1) **XGBoost wins decisively** — macro-F1 0.9989, catching 99.85 % of attacks at
99.82 % precision; random forest is a close second (0.9972). (2) The tuned `sklearn_logreg`
edges out our from-scratch `stdlib_logreg` (macro-F1 0.9846 vs 0.9795, nearly identical
attack recall), which **validates the stdlib implementation** — the hand-written
full-batch GD lands within ~0.5 macro-F1 points of scikit-learn's solver on the same data.
(3) The **unsupervised IsolationForest is far weaker** (attack recall 0.60): fitting only on
benign traffic and flagging anomalies recovers barely over half the attacks, confirming that
on a labelled dataset like this the supervised models are the right tool and one-class
anomaly detection is a fallback, not a substitute. Caveats: single deterministic run; 2 %
train sample (the tree models would likely improve further on the full set); binary task
only (E2 and E5 are covered below).

### E1 — full training set (all 1,093,627 train rows, 2026-12-25)

Re-ran the supervised panel on the **entire** train split (`--max-train-rows 0
--exclude stdlib_logreg`; the pure-Python stdlib GD is intractable at this scale). Same
359,977-row test split. The run took **104 s wall / 607 s user** (multicore) at **5.8 GB
peak RSS** on the M4 — well within 16 GB, confirming the list-of-lists loader scales to the
full set.

| model | accuracy | macro-F1 | attack recall | attack precision |
|---|--:|--:|--:|--:|
| most_frequent (floor) | 0.7741 | 0.4363 | 0.0000 | 0.0000 |
| sklearn_logreg | 0.9882 | 0.9831 | 0.9736 | 0.9742 |
| random_forest | 0.9998 | 0.9997 | 0.9994 | 0.9998 |
| **xgboost** | 0.9998 | **0.9998** | 0.9995 | 0.9997 |
| isolation_forest | 0.8525 | 0.7751 | 0.5881 | 0.7094 |

Full-set vs 2 %-sample findings. (1) **The tree models improve with more data** — random
forest 0.9972 → 0.9997 macro-F1, XGBoost 0.9989 → 0.9998 — and are now **nearly equal
(one run each, not tested statistically) and near-perfect** (XGBoost edges macro-F1/recall by ~1e-4; random forest edges precision).
Either is a fine C++-engine target; XGBoost stays the pick on a hair. (2) The **linear model
plateaus** (sklearn_logreg 0.9846 → 0.9831): logistic regression has already extracted what a
linear boundary can, so 25× more data does not help it. (3) The **unsupervised detector does
not benefit** (isolation_forest 0.7833 → 0.7751, recall ~0.59): more benign training data does
not teach a one-class model to recognise attacks it has never seen.

**Honest caveat on the near-perfect scores.** 0.9997–0.9998 macro-F1 is suspiciously high and
is largely a property of **CICIDS2017, not of the models**: its flow features are highly
separable and several attack classes are trivially distinguishable, a well-known criticism of
the dataset. These numbers should be read as "the models fit this dataset essentially
perfectly," not as a claim of real-world intrusion-detection accuracy — which is precisely why
**E5 (cross-dataset evaluation on UNSW-NB15)** is the experiment that actually tests
generalisation.

### E1 — with the neural network, on the plan's metrics (2026-12-25)

**The neural network (MLP) comes close to the trees on known attacks but does not beat them, and it
costs more.** `scripts/run_e1_scores.py` trains each model on the full train split and adds what the
tables above lack: PR-AUC (the plan's primary metric), detection within a fixed false-alarm budget,
with the threshold set on benign validation flows, and cost. MLP values are the median of five
training seeds, with the range in brackets; the other models were run once.

| model | attacks missed, of 81,331 | false alarms, of 278,646 | PR-AUC | caught at 0.1 % budget | at 1 % budget |
|---|--:|--:|--:|--:|--:|
| **xgboost** | 38 | 24 | 0.99999 | 99.99 % | 100.00 % |
| random_forest | 49 | 17 | 0.99998 | 99.96 % | 100.00 % |
| mlp | 68 (41–87) | 45 (29–210) | 0.99994 (0.99993–0.99995) | 99.95 % (99.91–99.97) | 99.99 % (99.98–99.99) |
| sklearn_logreg | 2,150 | 2,095 | 0.99144 | **6.17 %** | 97.30 % |
| isolation_forest | 33,497 | 19,595 | 0.56147 | 0.00 % | 0.35 % |

The two count columns use each model's own cut-off. The MLP's macro-F1 there is 0.9996
(0.9990–0.9996).

| model | training | scoring 359,977 flows |
|---|--:|--:|
| xgboost | 5.7 s | 0.09 s |
| random_forest | 60.2 s | 0.31 s |
| mlp | 101.4 s | 0.31 s |
| sklearn_logreg | 11.7 s | 0.15 s |
| isolation_forest | 5.4 s | 0.77 s |

Python on an otherwise idle machine, each library with its default threads. Training was timed once,
scoring is the median of five passes.

- *XGBoost made fewer mistakes of both kinds than each of the five MLP runs*, although only the MLP
  had its settings tuned (D26). It also trains 18 times as fast and scores more than three times as
  fast.
- *A strict false-alarm budget exposes logistic regression.* Its own cut-off catches 97 % of attacks
  at 0.75 % false alarms, but held to 0.1 % it catches 6 %, because some normal traffic scores higher
  than most attacks. Macro-F1 (0.983) does not show this.
- *Scores this close to perfect cannot choose between models.* The top three are within 0.00005
  PR-AUC of each other, yet they behave very differently on attacks they were not trained on (E3,
  finding 5).

### The one attack the shipped detector misses (2026-12-29)

At the exported threshold (D25) XGBoost misses 1 of 81,331 attacks. **It looks like an ordinary clock
check.** The flow is labelled PortScan: UDP to port 123, one packet each way, 48 bytes in both
directions, which is the size of a plain NTP request and its reply. Benign flows with the same port,
packet counts and sizes: 960 in the test split and 7,682 in training, where no attack has them. Either the
scanner sent a real NTP request or the label is wrong. The processed data cannot say which.

```bash
./build/release/cpp/sentinel_score models/cicids2017_e1_xgboost.stm \
    data/processed/cicids2017_improved/test.f32 4 results/cpp_margins.f32
python - <<'PY'
import numpy as np
D = "data/processed/cicids2017_improved/"
for split in ("train", "test"):
    x = np.fromfile(D + split + ".f32", "<f4").reshape(-1, 83)
    attack = np.array(open(D + split + ".labels").read().split()) != "Benign"
    # port, protocol, packets out and back, bytes out and back
    ntp = (x[:, [0, 1, 3, 4, 5, 6]] == [123, 17, 1, 1, 48, 48]).all(axis=1)
    print(split, "benign", (ntp & ~attack).sum(), "attack", (ntp & attack).sum())
missed = attack & (-np.fromfile("results/cpp_margins.f32", "<f4") <= -9.29915)
print("missed", missed.sum(), "of them clock checks", (missed & ntp).sum())
PY
```

## E2 — coarse attack-family multiclass (2026-12-25)

E1 asks "attack or not"; E2 asks "which family". Canonical labels are collapsed to
nine families (`dataset.to_family`, taxonomy in decisions D19): Benign, Bot,
BruteForce, DDoS, DoS, Heartbleed, Infiltration, PortScan, WebAttack. Multiclass-
capable panel only (`scripts/run_e2_zoo.py`): majority floor, scikit-learn logistic
regression, random forest, XGBoost, and a small neural network (MLP), added later as the
median of five training seeds. Trained on all 1,093,627 rows, scored on the full
359,977-row test split (163 s wall / 5.5 GB peak RSS).

| model | accuracy | macro-F1 | weighted-F1 |
|---|--:|--:|--:|
| most_frequent (floor) | 0.7741 | 0.0970 | 0.6755 |
| sklearn_logreg | 0.9927 | 0.6050 | 0.9918 |
| random_forest | 0.9998 | **0.8736** | 0.9998 |
| xgboost | 0.9998 | **0.8736** | 0.9998 |
| mlp (range over 5 seeds) | 0.9997 | 0.8693 (0.8627–0.8731) | 0.9997 |

Per-family recall (full-train):

| family | test support | sklearn_logreg | random_forest | xgboost | mlp |
|---|--:|--:|--:|--:|--:|
| Benign | 278,646 | 0.9953 | 0.9999 | 0.9999 | 0.9999 |
| Bot | 386 | 0.0207 | 0.9922 | 1.0000 | 0.9974 |
| BruteForce | 1,393 | 0.9835 | 1.0000 | 1.0000 | 0.9971 |
| DDoS | 19,028 | 0.9997 | 1.0000 | 1.0000 | 1.0000 |
| DoS | 35,489 | 0.9924 | 0.9999 | 0.9999 | 0.9999 |
| Heartbleed | 0 | — | — | — | — |
| Infiltration | 14 | 0.3571 | 0.7857 | 0.7857 | 0.7857 |
| PortScan | 24,611 | 0.9905 | 0.9988 | 0.9987 | 0.9985 |
| WebAttack | 410 | 0.0463 | 0.9756 | 0.9829 | 0.9683 |

Findings. (1) **Accuracy/weighted-F1 stay ~0.99 but macro-F1 collapses** (XGBoost 0.9998
binary → 0.8736 here): the headline binary near-perfection hides that naming the family is
genuinely harder, and macro-F1 — which weights every family equally — exposes it. This is the
whole point of E2. (2) **Trees dominate the minority families where the linear model fails
outright**: Bot (sklearn LR 0.02 recall vs trees 0.99–1.0) and WebAttack (0.05 vs 0.98) are
non-linearly separable; the linear model's 0.605 macro-F1 is almost entirely minority-class
misses. The MLP finds them too (0.997 and 0.968), so what logistic regression lacks is
non-linearity rather than trees in particular; its macro-F1 is slightly below the trees' in all
five runs. (3) **Random forest and XGBoost are exactly tied again** (0.8736), consistent with
E1 full-train. (4) **The macro-F1 ceiling is structural, not model-limited**: Heartbleed has
**zero test instances** (only 11 exist dataset-wide; the D13 temporal/group split placed none
in test), so its F1 is 0 for every model and caps macro-F1 at 8/9 ≈ 0.889. The trees at
0.8736 sit within ~0.015 of that ceiling; computed over the eight *testable* families their
macro-F1 is ≈ 0.983. The remaining honest gap is Infiltration (14 test instances, recall
0.79). Read the WebAttack row with care: 370 of its 410 test flows are failed attempts that sent
no payload, which we count as attacks (D24). Caveat: Heartbleed is untestable under this split and should be reported separately;
and as with E1, these are in-dataset scores — E5 (cross-dataset, below) is the real
generalisation test.

## E5 — cross-dataset: CICIDS2017 vs UNSW-NB15 (2026-12-25)

**The near-perfect E1 detector does not transfer.** Each model was trained on one network
and tested on the other, using the 76 features both datasets share. Every row of a test set
is the same for all training sources, so "trained elsewhere" and "trained at home" compare
directly (`scripts/run_e5_cross.py`).

| model | CIC → CIC | UNSW → UNSW | **CIC → UNSW** | **UNSW → CIC** |
|---|--:|--:|--:|--:|
| xgboost | 1.0000 | 0.9944 | **0.697** | **0.388** |
| random_forest | 1.0000 | 0.9937 | **0.475** | **0.279** |
| sklearn_logreg | 0.9976 | 0.9876 | **0.426** | **0.209** |
| mlp (range over 3 seeds) | 1.0000 | 0.993 | **0.567** (0.477–0.645) | **0.326** (0.182–0.326) |

ROC-AUC; 0.5 is random guessing. The MLP does not transfer either, and how badly it fails
depends on the training seed. With the alert threshold set for 1 % false positives on the
training network, XGBoost trained on CICIDS2017 flags 71 % of UNSW attacks but also **38 % of
benign flows**. Retuning the threshold does not rescue it: at 1 % false positives on UNSW it
catches 0.07 % of attacks. No attack class transfers well (per-class AUC 0.64 to 0.76).

**Data.** CIC-UNSW-NB15 is UNSW-NB15 traffic re-extracted with CICFlowMeter by the Canadian
Institute for Cybersecurity, so its columns match ours by name. We used the 196 MB sampled file
(all attack flows, sampled benign). The official download sits behind a personal-details form,
so the copy came from Hugging Face (`bencorn/CIC-UNSW-NB15`); its counts match the official page
for all ten classes. SHA-256 of `Data.csv`:
`60d55f4f8f1e72bdfa2e0c1c74c03ac301bd880af321fdad1ba453950a7aa16a`. Our duplicate policy (D-F)
takes 447,915 rows to 305,105.

**Why it fails.**
- *Features change meaning.* Taken one at a time, 39 features carry signal on both networks
  (AUC more than 0.05 from chance), and 26 of them point in **opposite directions**. Attacks have
  high packet rates in CICIDS2017 and low ones in UNSW, for example. This is how a model ends up
  below 0.5.
- *Even normal traffic looks different.* A classifier tells which network a benign flow came from
  with AUC 1.000.
- *The model leans on a few shortcuts.* RST Flag Count supplies 62 % of XGBoost's total gain on
  CICIDS2017 (set in 93.5 % of attack flows, 10.1 % of benign), and Bwd PSH Flags another 19 %.
  In UNSW the first is almost never set and the second is always zero.

**What changes the result (XGBoost ROC-AUC).** The variants were tried after seeing the
main result, so read them as diagnosis, not as a proposed fix. The rank-normalised pair
depends on a random reference sample and moves by a few hundredths between runs.

| variant | CIC → UNSW | UNSW → CIC |
|---|--:|--:|
| as above | 0.697 | 0.388 |
| without RST Flag Count | 0.680 | 0.337 |
| without 5 host-fingerprint features (window sizes, header lengths) | 0.821 | 0.548 |
| each feature rank-normalised within its own network | 0.85 | 0.40 |

Dropping the fingerprint features costs almost nothing at home (0.9997), but none of these is
usable: recall at 1 % false positives on UNSW stays below 10 %. **Training on both networks**
does work on both (AUC 1.0000 and 0.9944), but that only shows the model can learn two known
networks, not that it would handle a third. One shared threshold also gives uneven alarms:
0.4 % false positives on CICIDS2017 and 4.2 % on UNSW.

**Limits.**
- **The extraction tool is a confound.** Our CICIDS2017 files come from a corrected CICFlowMeter;
  CIC-UNSW-NB15 lacks that version's extra columns. Practically no UNSW flow has an RST, scans
  included, which looks like a tool difference rather than real traffic. About 21 % of benign and
  30 % of attack TCP-like UNSW flows contain no SYN, consistent with the connection-splitting bug
  in S3; leaving those out raises CIC → UNSW from 0.70 to 0.83. So some of the drop comes from
  tooling, and this experiment cannot say how much. Running one extractor on both captures would.
- **The exact transfer numbers are unstable.** UNSW → CIC gave 0.39, 0.41 and 0.47 over three UNSW
  split seeds. The conclusion holds in all of them; the second decimal does not. The bootstrap
  intervals in the JSON cover flow sampling only, not this.
- UNSW has no timestamps in this file, so its split is random and UNSW → UNSW is optimistic. With 76
  features instead of 83, 6.6 % of CICIDS2017 test rows also appear in training, which flatters
  CIC → CIC slightly. Neither affects the transfer results.
- UNSW "benign" means "matched no ground-truth record", so it may hide some unlabelled attacks.
- This is one pair of networks, both synthetic testbeds.

**Correction (same day).** Logistic regression, UNSW → CIC was first published as 0.222. Its
probabilities round to exactly 1.0 for confident flows (30 % of CICIDS2017 attacks), which ties
flows that should be ranked. Scores are now log-odds and the value is 0.209. Its other results
moved by 0.0004 at most, and XGBoost and random forest were unaffected.

Reproduce with `scripts/run_e5_cross.py` (table; `--drop` for the ablations, `--seed` for the
split seeds) and `scripts/diagnose_e5.py` (everything under "Why it fails", the
rank-normalised row and the SYN-less flows).

## E3 — attack families the detector never saw (2026-12-25)

**The detector reliably recognises only lookalikes of attacks it knows.** For each family, every
flow of that family was removed from training, and the model was then asked to flag it
(`scripts/run_e3_unseen.py`). A control model trained on everything was scored on the same
flows. Thresholds come from benign validation flows only.

XGBoost, share of each family caught (%):

| family | flows | trained on it, default cut-off | never seen, default cut-off | never seen, 1 % false alarms |
|---|--:|--:|--:|--:|
| DDoS | 95,144 | 100.0 | 99.9 | 100.0 |
| DoS | 177,506 | 100.0 | 52.7 | 96.8 |
| WebAttack | 2,056 | 99.0 | 15.3 | 96.5 |
| PortScan | 123,056 | 99.9 | 32.4 | 95.9 |
| BruteForce | 6,972 | 100.0 | 8.7 | 100.0 |
| Bot | 1,934 | 100.0 | 51.8 | 88.2 |
| Infiltration | 81 | 85.7 | 18.5 | 64.2 |
| Heartbleed | 11 | no test flows | 0.0 | 100.0 |

"Never seen" uses every flow of the family; "trained on it" uses the test split. Infiltration and
Heartbleed are too small to support a conclusion.

**1. At its default cut-off the detector misses 47 to 91 % of a new attack** in the larger families,
DDoS excepted. The random forest is worse: it catches 0.0 % of DoS and 0.1 % of port scans and brute
force. That cut-off flags fewer than 1 in 10,000 benign flows, so there is room to loosen it. Setting
the threshold for 1 % false alarms (about 2,100 to 2,400 of the 278,646 benign test flows) recovers
most of what was missed. The exported model now uses that setting (docs/decisions.md D25).

**2. Some of that recovery is not dependable.** The same 1 % column under changes that should not
matter if the model had learned what an attack is:

| XGBoost variant | DDoS | DoS | WebAttack | PortScan | BruteForce | Bot |
|---|--:|--:|--:|--:|--:|--:|
| as above | 100.0 | 96.8 | 96.5 | 95.9 | 100.0 | 88.2 |
| refitted on 5 random halves (min–max) | 100–100 | 96–99 | 95–98 | 92–96 | **39–100** | 96–97 |
| without machine fingerprints (window sizes, header lengths) | 100.0 | 94.1 | 92.7 | 91.1 | 99.0 | 88.1 |
| also without port and reset-flag features | 100.0 | 96.6 | 94.0 | 93.4 | **15.8** | 67.7 |
| failed attempts removed | 100.0 | 98.4 | 100.0 | **4.2** | 78.8 | 98.0 |
| failed attempts counted as benign | 100.0 | 98.2 | 58.4 | **3.9** | **32.3** | 91.6 |

- *DDoS and DoS hold in every variant*, because each is a lookalike of the other: trained on DoS alone
  the model catches 100 % of DDoS, and on DDoS alone 94 % of DoS. In the same way DoS alone covers
  web attacks (99.6 %) and port scans alone cover Bot (98 %).
- *Port scans are caught for the wrong reason.* 99 % of scan flows are empty connections. Our labels
  count failed attempts as attacks (D10), so other families teach the model that an empty connection
  is an attack: trained on nothing but benign traffic and 49 Infiltration flows, it catches 93 % of
  scans. Take the failed attempts away and it catches 4 % (4 to 78 % over five refits, median 4 %);
  the random forest drops from 98 % to 43 %.
- *Brute force has no lookalike.* No single other family teaches the model to catch more than 58 % of
  it. The 100 % rests on the port and reset-flag features and swings between refits.
- *It is not simply recognising the attacker's machine.* All attacks came from a few hosts, yet
  removing the features that fingerprint a host changes little at 1 % false alarms. It matters more at
  the default cut-off (DoS 53 % to 19 %, port scans 32 % to 0.2 %), and timing could still identify a
  host, so this is not fully excluded.

**3. Most of our "web attacks" are empty.** In 1,866 of 2,056 WebAttack flows the attacker sent no
payload. The dataset's authors label those "Attempted" and recommend treating them as benign. We keep
them as attacks (D24), so our WebAttack results mostly say whether an empty connection was noticed.
The last two rows of the WebAttack column rest on the other 190.

**4. Other models.** The random forest agrees with XGBoost at 1 % false alarms (93 to 100 % on the
six larger families). Logistic regression misses unseen brute force (0 %) and web attacks (0.2 %), but
it catches only 57 % and 1 % of them even when trained on them. The isolation forest, which never sees
attack labels, catches at most 2.3 % of any larger family at 1 % false alarms, so attack labels help
even against attacks they do not cover.

**5. The neural network (MLP) is weaker here than the trees, and how much weaker depends on settings
that look equal on known attacks.** Trained on a family it catches 94 to 100 % of it, much like the
trees. Share caught at 1 % false alarms when it never saw the family (%, median and range over five
training seeds as tuned, three for the other settings):

| model | DDoS | DoS | WebAttack | PortScan | BruteForce | Bot |
|---|--:|--:|--:|--:|--:|--:|
| XGBoost | 100.0 | 96.8 | 96.5 | 95.9 | 100.0 | 88.2 |
| random forest | 100.0 | 96.8 | 92.9 | 97.8 | 100.0 | 100.0 |
| MLP **as tuned (D26)**: 256 + 128 units, plain inputs, 30 passes | 99.9 (98.3–100.0) | 61.7 (32.3–70.7) | 3.9 (3.4–91.3) | 53.3 (37.0–61.4) | 0.5 (0.4–0.6) | 53.6 (53.6–53.6) |
| MLP, 64 + 32, plain, 10 | 99.9 (99.8–100.0) | 84.9 (84.8–85.4) | 39.5 (3.4–90.7) | 55.1 (40.4–62.0) | 0.3 (0.2–0.4) | 53.6 (53.6–53.6) |
| MLP, 64 + 32, plain, 30 | 99.9 (99.6–99.9) | 78.1 (71.2–87.8) | 3.6 (1.8–4.0) | 47.8 (38.0–56.2) | 0.3 (0.2–0.4) | 53.6 (53.6–53.6) |
| MLP, 256 + 128, log inputs, 10 | 100.0 (100.0–100.0) | 91.7 (83.5–93.7) | 93.2 (91.4–96.2) | 67.2 (50.0–85.3) | 97.6 (61.6–99.3) | 53.3 (53.1–53.5) |
| MLP, 64 + 32, log, 10 | 100.0 (100.0–100.0) | 66.8 (49.8–93.4) | 91.5 (91.3–91.9) | 82.9 (80.7–84.4) | 93.2 (77.3–99.6) | 53.6 (53.1–62.0) |
| MLP, 64 + 32, log, 30 | 100.0 (100.0–100.0) | 78.1 (65.1–90.1) | 91.3 (90.4–91.7) | 84.8 (72.7–88.2) | 60.9 (60.1–99.2) | 53.6 (53.0–53.6) |

- *The input scaling decides brute force and web attacks.* With a signed log on the inputs, each of
  nine runs catches 60 to 100 % of unseen brute force and 90 to 96 % of unseen web attacks. Without it,
  none of eleven runs catches even 1 % of the brute force, and web attacks swing between 2 and 91 % with
  the training seed. On known attacks the two differ by about 0.0001 PR-AUC at most, so tuning on
  validation data (D26) could not see this and picked the one that is worse here. A likely reason:
  without the log, a few extreme values stretch the scale so far that ordinary flows look alike.
- *Even with the log, XGBoost stays ahead on DoS, port scans and Bot.* On those three its worst refit on
  half the data (finding 2) beats the MLP's best run. On brute force and web attacks an MLP with log
  inputs falls within XGBoost's own spread between refits.
- *Part of what the MLP catches is empty connections.* In 19 of 20 runs it flags none of the 736 Bot
  flows that carry an attacker payload (XGBoost: 91 %). Of the 190 such web attacks no setting catches
  more than 27 % in its median run (XGBoost: 63 %).
- *The other settings are diagnosis, not a recommendation.* They were scored on the same flows as the
  main result, so adopting the best row would be tuning on test data.

**Limits.**
- Everything here was recorded on one computer network. E5 shows the detector does not carry over to
  another, and the 1 % threshold is only 1 % on the network it was set on.
- A 0.1 % false-alarm budget is not reported as a headline because it is unstable: web attacks ranged
  from 19 % to 81 % over the five refits.
- "Failed attempt" here means no attacker payload, which is one of the authors' seven categories. The
  others need columns that our processed data does not keep, so some failed attempts remain.

Reproduce with `scripts/run_e3_unseen.py`: `--drop`, `--attempts`, `--repeats 5 --train-fraction 0.5`,
`--pairs`, `--models mlp --repeats 5 --jobs 5` and `--mlp` give the variants above.

## E6 — feature ablations: what the near-perfect score rests on (2026-12-28)

**The detector does not need the features that identify the testbed, but four of them are nearly
enough on their own. So a near-perfect score on CICIDS2017 does not show that a model has learned
what attacks look like.** XGBoost was retrained without three groups of features, and on nothing but
the first two (`scripts/run_e6_ablations.py`):

- **port**: the destination port, since each attack had its own target service;
- **fingerprints**: starting window sizes, smallest header and header lengths, which depend on the
  machine's operating system (the group E3 and E5 leave out);
- **resets**: the three reset-flag features, which say that a connection failed.

| trained on | features | attacks missed, of 81,331 | false alarms, of 278,646 | caught at 0.1 % budget | at 1 % |
|---|--:|--:|--:|--:|--:|
| **all features** | 83 | 38 (36–46) | 24 (23–28) | 99.99 % | 100.00 % |
| without port | 82 | 65 (69–82) | 90 (87–97) | 99.96 % | 99.99 % |
| without fingerprints | 78 | 28 (29–47) | 152 (155–321) | 99.94 % | 100.00 % |
| without port and fingerprints | 77 | 69 (68–86) | 97 (96–448) | 99.94 % | 99.97 % |
| without resets | 80 | 37 (36–44) | 21 (24–40) | 99.97 % | 99.99 % |
| without all three | 74 | 70 (71–86) | 494 (492–501) | **65.36 %** | 99.99 % |
| only port | 1 | 1,634 | 34,288 | 22.17 % | 29.25 % |
| only port and fingerprints | 6 | 108 (106–121) | 294 (291–302) | 99.40 % | 100.00 % |
| **only port, two windows, smallest header** | **4** | **175** (176–180) | **886** (1,568–1,573) | 54.18 % | 99.92 % |

Fitted once on the full train split. In brackets, the range over five refits on random halves of it,
which have half the data and so tend to be slightly worse. The first two count columns use the model's
own cut-off; budgets are set on benign validation flows.

**1. No single group carries the result.** Without any one of them XGBoost still misses fewer than 1 in
1,000 attacks, because other features stand in. The price is small but real: by the rule fixed
beforehand (lower PR-AUC on new flows in all five refits) every variant is worse than all features.
The one family that suffers is Bot. Without the port, 92 % of its test flows are caught instead of all.

**2. Four features that describe machines and tools, not what an attack does, nearly solve the
benchmark.** The port,
the two starting windows and the smallest header catch 99.8 % of attacks with 0.3 % false alarms, a
macro-F1 of 0.9958. Logistic regression reaches 0.9831 with all 83. The reason is the testbed: practically
all brute force and web attacks and 97 % of DoS flows open with a window of 29200, against 13 % of benign
flows, and 61 % of port scans open with 1024, against 0.001 %. No model is even needed for some
families: flagging every combination of these four values that occurs in training on attacks and never
on benign flows catches 98.8 % of port scans and 99.4 % of brute force with no false alarm at all. (It
catches only 0.7 to 4.4 % of DDoS, DoS and web attacks, whose combinations also occur in benign
traffic.) This fits E5, where the detector fails on another network.

**3. High importance did not mean the model depends on it.** The reset count supplies 62 % of the
model's total gain, and in the original data it was a known shortcut for Bot [S3]. Yet leaving all
three reset features out changes almost nothing (37 missed, 21 false alarms).

**4. Without all three groups a strict budget collapses, and the labels may be the cause.** Of the 494
false alarms, 388 come from empty, reset connections whose *replying* side opened with a window of
1024. They look like port scans recorded from the wrong side and labelled benign. There are 842 of them
in validation, 0.31 % of its benign flows, so they alone use up a 0.1 % budget. We cannot confirm the
suspicion, because the processed data has no IP addresses.

**How the comparison was kept fair.** Duplicates were removed with all features present, and port-scan
probes differ only by port. Without the port, 23,458 of the 24,611 test scans (95 %) are exact copies of
training rows, so a good score there could be memory. Every variant was therefore also scored only on
test flows that stay new without all three groups, the same 57,716 attacks and 278,446 benign flows for
each. The picture is the same (all features 35 missed and 24 false alarms; without port 65 and 90;
without all three 70 and 464; the four features 164 and 886).

**Limits.**
- The two header lengths are sums over a flow's packets (8 to 40 bytes each), so the "fingerprints"
  group also measures flow size. That is why the four-feature variant leaves them out.
- The variants without resets and with four features were added after a first run of the others, which
  showed the reset count at the top.
- Removing features cannot prove the rest are clean. Timing or packet sizes could identify the testbed
  too, and all attacks still come from the same few machines.

Reproduce with `scripts/run_e6_ablations.py` (tables) and `scripts/diagnose_e6.py` (windows, lookup and
scan-like flows).

## Random split against ours: what shuffling hides (2026-12-29)

**A random split makes XGBoost, the random forest and logistic regression look better than they are:
slightly in the headline score, and for logistic regression badly in what a strict false-alarm budget
seems to deliver.** Most published results shuffle all flows and
cut 60/20/20. We did the same five times, arranged so that every flow is tested exactly once
(`scripts/run_random_split.py`). In our split, benign traffic is tested later in the day than any the
model trained on, and attacks are divided at random but by whole connections (D13).

Each split on its own test flows, as a paper would report it. Ours has 81,331 attacks and 278,646
benign flows, a random one 81,352 and 280,087 on average:

| model | split | macro-F1 | attacks missed | false alarms | caught at 0.1 % budget | false alarms the budget really gives |
|---|---|--:|--:|--:|--:|--:|
| xgboost | ours | 0.99975 | 38 | 24 | 99.99 % | 0.026 % |
| | random | 0.99988 (0.99985–0.99989) | 13 (10–18) | 19 (16–22) | 100.00 % | 0.095 % (0.084–0.120) |
| random_forest | ours | 0.99973 (0.99972–0.99975) | 49 (47–53) | 17 (16–18) | 99.96 % (99.95–99.96) | 0.024 % (0.012–0.069) |
| | random | 0.99983 (0.99983–0.99988) | 28 (19–29) | 15 (12–15) | 100.00 % (99.99–100.00) | 0.093 % (0.083–0.102) |
| mlp | ours | 0.99955 (0.99900–0.99960) | 68 (41–87) | 45 (29–210) | 99.95 % (99.91–99.97) | 0.083 % (0.053–0.092) |
| | random | 0.99962 (0.99901–0.99967) | 42 (32–59) | 44 (34–219) | 99.97 % (99.97–99.98) | 0.107 % (0.085–0.124) |
| sklearn_logreg | ours | 0.98314 | 2,150 | 2,095 | **6.17 %** | 0.006 % |
| | random | 0.98441 (0.98430–0.98479) | 2,052 (1,961–2,113) | 1,841 (1,782–1,981) | **88.95 %** (88.52–89.23) | 0.102 % (0.092–0.108) |
| isolation_forest | ours | 0.775 (0.457–0.792) | 33,497 (28,320–77,331) | 19,615 (17,849–24,164) | 0.00 % (0.00–0.01) | 0.095 % (0.085–0.097) |
| | random | 0.775 (0.598–0.789) | 32,604 (28,755–60,293) | 23,014 (18,344–24,510) | 0.00 % | 0.103 % (0.091–0.106) |

Two test sets can also differ in difficulty. So each of *our* test flows was scored a second time, by
the one random-split model that had not trained on it. Only the training data differ here:

| on our 359,977 test flows | missed, trained on ours | on random | false alarms, trained on ours | on random | fewer mistakes with random |
|---|--:|--:|--:|--:|--:|
| xgboost | 38 | 19 | 24 | 19 | 5 of 5 |
| random_forest | 50 | 34 | 17 | 9 | 5 of 5 |
| mlp | 58 | 48 | 81 | 76 | 2 of 5 |
| sklearn_logreg | 2,150 | 2,090 | 2,095 | 1,353 | 5 of 5 |
| isolation_forest | 43,246 | 37,848 | 20,495 | 20,277 | 4 of 5 |

The rule was fixed beforehand: a random split flatters a model only if all five random splits beat every
run on ours in macro-F1. By that rule it flatters XGBoost, the random forest and logistic regression, but
not the MLP or the isolation forest.

**1. The headline barely moves, because it has no room to.** XGBoost and the random forest gain
0.0001 macro-F1. Counted in mistakes on the same flows, that is 62 against 38 and 67 against 43.

**2. XGBoost's whole gain comes from 37 pings.** A ping has no port, so all pings between two machines
are one connection. Our split keeps a connection on one side, and 24 pings landed in the test set with
nothing like them in training or validation. XGBoost misses 25 of the 37 pings in our test port scans. A
random split scatters such a group, the model trains on some of its members, and it misses 2. On all other
flows the two are level, 37 mistakes against 36. This is the leak that holding out whole connections is
meant to stop. (Connection identifiers are not in the processed data. That these pings share one is
inferred from all of them landing on the same side. The random forest's errors were not broken down.)

**3. For logistic regression, shuffling hides a failure.** On our split a 0.1 % budget catches 6 % of
attacks, on a random one 89 %. The cause is one kind of benign flow that came in bursts, on Thursday and
Friday, the two days with port scans: empty connections ending in a reset, in which only the replying side
announced a window (E6's scan-like flows are most of them). They are 0.003 % of our benign training
flows but 0.43 % of the validation ones, and all 273 flows that set the threshold are of this kind. Without
them the same model catches 92 %, though at 0.31 % false alarms. Shuffling spreads them evenly at about 0.11 %, so the model has trained on them and the
budget seems to hold. Real traffic does come in bursts, so the 6 % is the warning worth having.

**4. A random split makes every budget look accurate.** Its thresholds are set on the same mix of
traffic they are tested on, so 0.1 % really gives about 0.1 % for every model. When the test traffic comes
later, that depends on the model: 0.083 % for the MLP, but 0.026 % for XGBoost, 0.024 % for the random forest
and 0.006 % for logistic regression. Here all of them err on the quiet side, which costs detection. Nothing guarantees that side.

**5. The neural network shows no difference.** Its own training seeds move it more (29 to 210 false alarms
on the same split) than the change of split does. A single run of each could have shown either result.

**Limits.**
- **This understates the problem.** Attacks are divided at random in our split too, so every
  in-dataset score here, E1 included, shares that advantage. Splitting the attacks by time needs the
  timestamps, which were in the raw file and not in the processed data. E3, which leaves whole attack
  families out, remains the harder test.
- This is the corrected release (S4), so that only the split differs. The plan was to use the original
  one, like most papers. Its labelling and flow errors would come on top, so these numbers should not be set
  beside published ones.
- Exact copies were removed before both splits, which most published work does not do. The raw data
  had 253,603 of them, including 2,869 of the 4,803 Bot flows. Their effect was not measured.
- The random splits lack the 25,040 benign flows that our split drops around its cuts.
- Our split is a single one, and XGBoost and logistic regression train the same way every time, so they
  have one run on it. Another cut might miss the bursts of finding 3.
- Findings 2 and 3 were looked for after seeing the results. They explain them and were not predictions.

Reproduce with `scripts/run_random_split.py` (tables) and `scripts/diagnose_random_split.py` (findings 2
and 3).
