# 轨迹级闭环实验：当前可信状态

本文件只记录**已复核过的事实**。凡是这里没写的结果，不要当作证据使用。

## 一句话状态

验证（两级门）**阻止灾难**这半边已在三条序列复现，可以写进稿子；
"闭环提高精度"这半边只在漂移大的序列上成立，**暂不可写成普适结论**。

## 三条序列的实测数字

前端：双目 VO（`experiments/vo/run_stereo_vo.py`，尺度来自 0.54 m 基线的 SGBM 视差，
关回环）。位姿图：位移级最小二乘（`experiments/loop_closure/run_vo_posegraph.py`）。

| 序列 | 帧数 | 不闭环 | 仅余弦门 | 两级门（本文） |
|---|---|---|---|---|
| 00 | 4541 | 24.9 m | 166.7 m（5.7×） | 12.5 m（−49.8%） |
| 05 | 2761 | 10.4 m | 147.9 m（14×） | 9.9 m（−4.7%） |
| 06 | 1101 | 4.9 m | 132.2 m（27×） | 18.1 m（+2.7×，变差） |

读法：不验证的相似外观在三条序列上全部把轨迹拉坏，基线越好、坏得越狠；
两级门只在 00 上净赚。原因是约束形式为"两帧位置重合"，而配对帧本身相距可达
5.4 m，这个假约束在 06（基线仅 4.9 m）上比它想消掉的漂移还大。

## 三个已证伪的假设（别再重走）

1. **"ATE 指标可信"** —— 错。`sim3_ate` 曾用 \(R\) 而非 \(R^\top\)、尺度非最优，
   把精确相似变换报成 5.85 m 而非 0。已修（`experiments/vo/geometry.py`），
   回归断言在 `tests/test_vo_geometry.py`（该用例曾被 unittest 漏收集，需确认在类内）。
2. **"测量不准是因为深度粗"** —— 只在单帧前提下成立。640 宽单帧深度方向相关 0.49，
   全分辨率 0.55，而多帧三角化到 0.991。**多帧三角化解决了测量精度**。
3. **"闭环把轨迹拉坏是估计器的问题"** —— 错。真正的病根是**索引口径**：
   `experiments/vpr_external/pairs_kitti/*.csv` 的 `qi/cj` 是**每 5 帧抽样的帧号**，
   不是原始帧号。按 stride=5 换算后 `dist_m` 与真值中位差 0.02 m；stride=1 时中位差 251 m。
   **所有闭环实验必须先 ×5 再落边**，已在 `pick_pairs` 内固定。

## 仍然坏着的一条链

`experiments/loop_closure/run_multiframe_loopgraph.py`：实测相对位移的**方向**与真值
余弦中位 0.99，但**模长只有真值的 0.011**，即 PnP 解出的相机中心落在 \(q_i\) 自己身上。

几何本身已被合成测试排除（两架相机、200 点、相机 1 在 120 m 外转 0.7 rad 仍厘米级，
`tests/test_loop_measure.py` 四个用例全过）。所以故障在**真实调用里 obj/img 的配对错位**，
不是坐标系约定。定位工具：`experiments/loop_closure/trace_one_pair.py`（末行重投影打印
有个 3×4 vstack 形状错误，属显示问题）。

## 下一步顺序

1. 用 `trace_one_pair.py` 打一对真实闭环的中间量，修 obj/img 配对 → 幅度比回到 1.0 附近。
2. 换掉"位置重合"约束，用实测相对位姿重跑三序列 → 精度这半边才有三组证据。
3. 后端加 Huber 核、把旋转纳入状态（目前只有平移）。
4. 上述都稳定后，再把数字写进 `paper/bilm_tip.tex`；在此之前稿子里不应出现轨迹级 ATE。

## 文件地图

- 前端：`experiments/vo/run_stereo_vo.py`（双目，可用）、`run_mono_vo.py`/`v2`（不可用，docstring 已标）、
  `run_mono_vo3.py`（单目，形状错，航向中位误差 52°，不可用）
- 几何：`experiments/vo/geometry.py`（含已修的 `sim3_ate`）、`tests/test_vo_geometry.py`
- 闭环：`run_vo_posegraph.py`（位移级，产出上表）、`run_measured_posegraph.py`、
  `run_fullres_loopgraph.py`、`run_multiframe_loopgraph.py`（测量仍坏）、`trace_one_pair.py`、
  `check_pair_indices.py`（stride 判定）、`revisit_error.py`
- 结果：`experiments/loop_closure/results_*.json`、`experiments/vo/results/vo_stereo_0*.{json,txt}`