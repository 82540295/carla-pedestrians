# Passive second glance (exploratory, not a deployed gate)

Protocol: on candidates that pass cosine $0.94$ and ORB geometry but leave patch
agreement ambiguous ($0.10$–$0.30$), look at the **same candidate frame**
against the **next query frame** (0.5 s later on the stride-5 KITTI sampling)
and accept the original candidate if that second patch agreement reaches 0.30.
The original candidate pair is the edge; the next frame is corroborating
evidence, not a new edge. Rerun with:

    python experiments/loop_closure/second_glance.py

| Sequence | Baseline recall | Recall with second glance | Extra accepts | Extra true / false | Precision after |
|---|---:|---:|---:|---:|---:|
| KITTI 00 | 17.9% | 24.2% | 57 | 57 / 0 | 100.0% |
| KITTI 05 | 16.1% | 23.2% | 29 | 29 / 0 | 100.0% |
| KITTI 06 | 33.5% | 40.9% | 16 | 16 / 0 | 100.0% |
| Town03 | 83.3% | 85.7% | 3 | 1 / 2 | 27.1% |
| Town05 | 82.9% | 85.7% | 4 | 1 / 3 | 47.6% |
| Town07 | 59.0% | 66.7% | 3 | 3 / 0 | 100.0% |
| Town10HD | 63.2% | 76.3% | 7 | 5 / 2 | 78.4% |

The two real sequences give a clean result: every extra acceptance is a true
revisit, and recall rises at unchanged 100% precision. The towns do not: on
Town03 and Town05 only one of three and one of four extra accepts is a true
revisit; on Town10HD two of seven are false. A passive glance does not change
the viewpoint, so the repeated facade that made the candidate ambiguous is
still there 0.5 s later. We therefore do not deploy this as a gate and report
it in Supplementary S6 as the empirical boundary behind the limitation "a
person can turn, step closer or wait; this gate cannot."