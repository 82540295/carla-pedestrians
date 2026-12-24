# 轨迹级闭环实验：为什么 ATE 列不能用

脚本：xperiments/loop_closure/run_kitti_posegraph.py；sanity 测试：
xperiments/loop_closure/test_posegraph_sanity.py（PASS）。

已确立：KITTI 00/05/06 上门控接受的约束 242/242、114/114、98/122 为真闭环。

未确立：把这些约束放进二维位姿图后 ATE 的变化。三次尝试（手写高斯-牛顿、加
Levenberg-Marquardt、scipy 稀疏 trf）都得到“闭环边几乎不移动解”，两个独立修正
后仍如此，指向边的构造约定而非优化器。sanity 图能通过，真实序列不行，说明差异在
尺度与边密度，而不在阻尼。

要用这组数字，先做一件事：在合成图上验证“边方向 + 索引”约定，再用 g2o/GTSAM 复核。
在此之前，稿子里只写约束精度，不写 ATE 降幅。
