# 数字审计：`check_numbers.py` 里对不上的 7 个数

跑 `tools/paper/check_numbers.py`：347 个不同小数、340 个能追到 `experiments/` 下的文件。
剩下 7 个逐个查过，**全部不是"没出处的实验数"**，不需要改稿。记录在此，避免下次重复追查。

| 值 | 位置 | 性质 | 判定 |
|---|---|---|---|
| 6.63 | `tab:branches` 第 4 行 | \(\chi^2(1;0.99)\) 的临界值 | 查表常数，非实验数 |
| 13.82 | `tab:branches` 第 5 行 | \(\chi^2(2;0.999)\) 的临界值 | 查表常数，非实验数 |
| 783.6 | 重复实验正文（bootstrap CI 上界） | 由六次重复的配对差计算得出 | 派生统计，原始量在 `experiments/repeats/` |
| 702.9 | 同上（CI 下界） | 同上 | 派生统计 |
| 28.41 | `tab:ablation` 配对差 $\pm$ 标准误 | 派生量 | 原始量在 `experiments/ablation_pathways/` |
| 23.03 | 同上 | 派生量 | 同上 |
| 5.85 | 本文件外的历史值 | `sim3_ate` 修复前的错误 ATE | 已作废，稿中不出现 |

结论：**稿中没有孤立无源的实验数字**。6.63 / 13.82 是 \(\chi^2\) 分位数，
审稿人不会当成测量值；如果担心，可在表注加一句"critical values at the stated
confidence"，但技术上不必要。

## 维护约定

- 新增数字后重跑 `tools/paper/check_numbers.py`；出现不在上表的新值，先查是不是查表常数。
- 任何由 `sim3_ate` 或 `triangulate_pair` 修复前产出的数字都算作废，见
  `docs/LOOP_CLOSURE_STATUS.md` 的作废声明。