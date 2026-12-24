# TIP readiness: what is claimed, what backs it, what it does not claim

状态：`paper/bilm_tip.tex` 12 页，`\pending` 计数 0，bibtex 无报错，18 个引用键，
其中两条为 TIP 本体（Kong SC_LPR 2024；Li & Ma MaKeGNN 2025）。

这份文件给作者自己看，不进投稿包。它的作用是：任何人（包括三个月后的你）翻开
稿件前，先知道每一条主张背后是哪次 run、哪个文件。

## 1. 主张与证据的对应

| 稿中主张 | 证据 | 文件 |
|---|---|---|
| patch 一致性是「同视角判据」而非检索分数，按残差单调衰减 | 32 210 候选对，agreement 中位 34.9%→3.7% | `experiments/vpr_external/results_gate_frontends.json` |
| 二级门控在部署阈值上提精度（Town07 28.5→48.7%），保留 93.1% 真边 | 同上 | 同上 |
| 廉价阶段把真边压进 10 个提案（recall@10=1.00），0.40 MMAC/候选 | 同上 | 同上 |
| 决策权在匹配器：SuperGlue 重排 → 65.7%→91.6%，0.68 s/查询 | 55 k 对 | `experiments/cascade/results_cascade_kitti.json` |
| 该排序在 KITTI 00/05/06 复现（开发期未使用） | AP 0.967/0.963/0.939 vs 0.681/0.667/0.624 | `results_kitti_odometry.json` |
| 前端可换、验证器不动：检索差 17 点，排序几乎不变 | Nordland 三前端 + 预算曲线 | `results_nordland_spring_fall.json`, `results_gate_frontends.json` |
| 经验图不能直接充当 place 索引（节点间距比 10 m place 稠一档） | 六序列节点审计 | `experiments/map_audit/results_map_audit.json` |
| 环路把 ATE 拉低（六取五）、未调参门控把 KITTI09 形状误差降 6.8% | 多种子重复实验 | `experiments/multiseed_stats/`, `results_*.json` |

## 2. 最可能被攻击的三处，以及稿里在哪回应

1. **「只有 SuperGlue 一个匹配器，凭什么说决策权在匹配器」** → §V-E/F 用三前端 × 同一验证器
   回答：变的是检索，不变的是排序。这不是靠换匹配器，而是靠换前端证伪「描述子决定论」。
2. **「为什么没有 NetVLAD / MixVPR / AnyLoc / Oxford RobotCar / EuRoC」** → §V-D
   `What is not measured, and why`：权重取不到、SDK 需凭证、重扫常数等于换被测对象。
   三处正文都指回这一段，不留孤立的省略。
3. **「10 rad/s 是编的」** → §III-C 写设计值，§V 报实测 crossover 62.7–200 rad/s、
   相干性 0.48–0.53，并明说代码里只有 `EKF_VIO`、没有 ω_c=10 的滤波器。

## 3. 不主张的事（写下来是为了不被误读）

- 不主张 SOTA 精度；性能只作同量级约束，卖点是结构可解释与可定价。
- 不主张跨季节 SOTA；Nordland 上我们比 CosPlace 低 0.5 个点，用的是它的短名单。
- 不主张生物可信实现；「脑启发」只体现在两流分解与频域互补，不涉及脉冲或细胞级建模。

## 4. 投稿闸门

KBS 决定未到前不投。reject → 当天可投；major revision → 先 withdrawal 生效再投。
`hutb` 分支（KBS 版，`19f7f60`，tag `kbs-submission-20261211`）保持只读。

## 5. 2026-12-24 之后新增的两块证据

| 新增 | 数字 | 它能立什么、不能立什么 |
|---|---|---|
| KITTI 00/05/06 约束精度（Table 	ab:constraint_prec） | 478 个约束、454 真、100/100/80% | 能立：门控不会往图里塞假边。不能立：闭环修得回轨迹——相对位姿没估 |
| 同短名单换匹配器（Table 	ab:matcher_swap） | LightGlue 0.967/0.961/0.942 对 SuperGlue 0.964/0.955/0.932，约 50 ms/对 | 能立：决策权属于这个环节，不是一个库。不能立：LightGlue 更好（差值在噪声量级） |

轨迹级实验（xperiments/loop_closure/）尚未成立：约束精度可信，ATE 列不可信，
脚本 docstring 已标注，任何人引用那组 ATE 前先看 docs/LOOP_CLOSURE_STATUS.md。

## 6. 标题与摘要的口径（改过，不要回退）

标题是问句式的，摘要第一句从“漂移为什么消不掉”起笔，BILM 只在需要宿主时出现。
如果 KBS 接受、要把 §III 压成 System under test，**标题和摘要不动**——压缩是结构，
不是主张。反过来若有人想把标题改回“XX 系统”，那是把这篇退回 KBS 定位，不要做。
