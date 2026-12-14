# measured_trajectories —— 论文数字的原始轨迹记录

这个目录把论文里由第三方 VIO 产生、无法随代码包一起重建的数字，连同它们被评分时用的真值与评测脚本一起冻结下来。目的是：**不重跑第三方估计器，也能逐位复现论文里的 ATE**。

## 目录

```
measured_trajectories/
  eval_pz.py                      OpenVINS poseimu 口径的评测（对 y 轴取反后 Umeyama）
  eval_traj.py                    通用口径（不取反），用于 VINS-Fusion 的 vio.csv
  gt_tum_yflip.txt                评分用的真值（12000 行，5.255–125.245 s，y 已取反）
  openvins_t03_120s/
    ov_full_pz.txt                OpenVINS 2.7 单目惯性输出的 1,144 个位姿（论文表与图的来源）
    openvins_t03_120s_eval.json   用上面脚本重算得到的评测结果
    replay_rate_sensitivity/      同一 bag 与配置下改变重放速率的两次重跑（见下文）
  vins_fusion_t03_120s/
    vins20_vio.csv                VINS-Fusion 单目惯性输出（572 帧，尺度塌缩的负面对照）
    vins_fusion_t03_120s_eval.json
```

## 复现命令

OpenVINS（期望 Sim(3) 9.7292 m / SE(3) 14.3247 m，scale 0.92895）：

```
python eval_pz.py openvins_t03_120s/ov_full_pz.txt gt_tum_yflip.txt /tmp/ov.json
```

VINS-Fusion（期望 Sim(3) 112.6095 m / SE(3) 241.4720 m，scale 0.26710）：先把 `vio.csv` 转成四列文本（时间戳由纳秒转秒，取 `x y z`），再评测。

```
python - <<'PY'
src, dst = "vins_fusion_t03_120s/vins20_vio.csv", "/tmp/vins_traj.txt"
with open(dst, "w") as out:
    for line in open(src):
        f = [x for x in line.strip().split(",") if x]
        if len(f) < 4:
            continue
        out.write("%.6f %s %s %s\n" % (float(f[0]) / 1e9, f[1], f[2], f[3]))
PY
python eval_traj.py /tmp/vins_traj.txt gt_tum_yflip.txt /tmp/vins.json
```

## 口径说明

- `eval_pz.py` 对 OpenVINS 的 `poseimu` 输出做 $y \to -y$，这是该消息所在坐标系与真值坐标系的手性差异，写死在该脚本里；`eval_traj.py` 不做这一步。
- 两个脚本都用 Umeyama 求 Sim(3)（含尺度）与 SE(3)（固定尺度 1）两套对齐，再报 RMSE、均值、95 分位、末帧误差与相对轨迹长度的百分比。
- 真值 `gt_tum_yflip.txt` 是 100 Hz 的原始真值插值前的完整序列，评测时按各方法自己的时间戳线性插值，因此不同方法覆盖的时段不同不影响对齐方式。

## 产生条件（记录，不是重跑承诺）

- 序列：`t03_prefix5_full.bag`（Town03_Opt 重采 120 s，前接 5 s 人工静止前缀；`/cam0/image_raw` 10 Hz mono8 640×480，`/imu0` 100 Hz）。
- OpenVINS：配置 `openvins_static/estimator_config.yaml`，节点 `ov_fp`，`rosbag play --clock -u 130 -r 0.5`，输出 `/ov_fp/poseimu` 由 `pose_to_file` 落盘。记录时间 2026-12-11 06:26。
- VINS-Fusion：`carla_mono_imu_20hz.yaml`（与 OpenVINS 同一相机--IMU 外参、同一内参），`freq: 20`，输出 `vio.csv`。

OpenVINS 与 VINS-Fusion 均为第三方系统，未包含在本包内。它们的运行结果依赖构建、线程与机器负载，**重跑不保证逐位一致**；本目录冻结的是论文实际评分的那一份记录，论文报告的数字由它重算得到。

## OpenVINS 的重放速率敏感性

同一 bag、同一配置、同一二进制，2026-12-12 只改 `rosbag play` 的速率重跑两次：

| 重放速率 | 位姿数 | Sim(3) ATE | SE(3) ATE | Sim(3) 拟合尺度 |
|---|---|---|---|---|
| 0.5×（2026-12-11 06:26 的记录，论文用这一份） | 1,144 | 9.73 m | 14.32 m | 0.929 |
| 0.5×（2026-12-12 重跑） | 1,160 | 47.37 m | 47.55 m | 0.969 |
| 0.25×（2026-12-12 重跑） | 1,174 | 6.75 m | 24.80 m | 0.852 |

差异来自 CPU 吞吐而非配置：容器只有 4 核，0.5× 时估计器跟不上 10 Hz 图像流，跟踪掉帧后形状误差显著变差；放慢到 0.25× 后形状误差回到 6.75 m，比论文记录的 9.73 m 还好。因此论文表格里的 9.73 m 既不是该系统在本序列上的最好结果，也不是最差结果，而是一次记录；把 0.5× 重跑得到的 47.37 m 当成"论文数字不可复现"的证据同样是误读。0.25× 的重跑轨迹与评测 JSON 放在 `openvins_t03_120s/replay_rate_sensitivity/`；0.5× 的重跑只保留上表数值，不随包分发。

复算方式同前：`python eval_pz.py openvins_t03_120s/replay_rate_sensitivity/ov_replay025_pz.txt gt_tum_yflip.txt /tmp/rep.json`。

