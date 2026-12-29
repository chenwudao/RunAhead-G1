# RunAhead G1

**宇树 G1 在负重、坡面与突发侧推下的奔跑恢复实验** · [English](#english-overview)

[演示视频](demo/Demo.mp4) · [离线关节监测页](demo/JointMonitor.html) · [500 条配对成绩](Evidence/v15/pairs.csv) · [消融数据](Evidence/scores.csv) · [复现指南](REPRODUCE.md)

[![G1 在仿真中受到侧推，右上角显示 ROS 2 收到的左膝目标和反馈](demo/preview.png)](demo/Demo.mp4)

如果一台正在奔跑的机器人背着会滑动的物品，在斜坡上突然受到侧推，它能及时调整脚步并继续跑吗？RunAhead 将场景生成、短时动力学预测、模型预测控制（MPC）、残差强化学习（PPO）和 ROS 2 遥测放在同一套 MuJoCo 仿真中。

**V15 是课程研究最终版，V5 是保留的运行基线。** 在同一批 500 条新赛道中，V15 比 V5 多完赛 22 条，但共同完赛时速度略低。最难的 150 条复合赛道只完成 5 条。所有结论限于仿真，未做真机验证。

## 先看数据，无需 GPU

```bash
git clone https://github.com/chenwudao/RunAhead-G1.git
cd RunAhead-G1
python verify.py
```

用 Python 3.10 及以上版本的标准库即可复核成绩、配对关系和 ROS 记录。下载后用浏览器打开 `demo/JointMonitor.html` 可以切换 21 个关节，拖动时间轴对比目标角和实际角。视频使用 ROS 2 实测记录，以半速回放。

## 同场盲测

单张 RTX 5090，16 m 直道，横向边界 ±1.1 m。先固定控制器，再生成新赛道。控制器从姿态、关节与足底观测估计风险，不能读取赛道编号、实际负载、未来推力或真实摩擦参数。物理仿真每 1 ms 推进一次，每 20 ms 更新控制，异步读取新计划。

| 版本 | 完赛 / 500 | 跌倒 | 出界 | 100 ms 内采用新计划 |
|---|---:|---:|---:|---:|
| V5 | 227 | 229 | 44 | 513 / 740 |
| V14 | 236 | 233 | 31 | 573 / 738 |
| V15 | 249 | 215 | 36 | 673 / 734 |

每条赛道可能有多次扰动，提前跌倒会使后续扰动无法发生。V15 有 34 次收到新计划但未满足时限，另有 27 次在 1.2 秒内没有收到对应计划。与 V5 共同完成的 200 条赛道上，V15 和 V5 的平均速度分别为 3.555 和 3.579 m/s。双侧精确 McNemar 检验 p = 0.01544，未达到预设的 0.01 替换门槛。详见[横向动量与落脚分析](Evidence/v15/MOMENTUM.md)。

## 单独改变模块，结果怎样？

另抽取两批 40 和 60 条赛道，第二批反转执行顺序。下表来自 600 次运行，与前面的 500 条盲测分开计分。

| 配置 | 完赛 / 100 | 跌倒 | 出界 |
|---|---:|---:|---:|
| 完整 V15 | 52 | 37 | 11 |
| 换回 SuperMimic 原始输出层 | 51 | 38 | 11 |
| 物理筛选，关闭 SuperMimic 候选排序 | 53 | 36 | 11 |
| 关闭 PPO 纠偏 | 47 | 41 | 12 |
| 关闭在线 MPC | 46 | 33 | 21 |
| 同时关闭 PPO 和在线 MPC，保留步序库 | 42 | 37 | 21 |

物理筛选仍有接触推演和 PPO 内部的辅助预测。这组对照尚不能证明神经排序能提高完赛率。85 次运行出现两种单调时钟差值达到 20 ms 的情况。保留原成绩，另取六组都通过时钟检查的 36 条赛道，完整版本和物理筛选各完成 15 条。[时钟检查](Evidence/clock.json) · [逐次记录](Evidence/runs600.csv)

这里使用自建测试集，没有参与公开榜单，也没有横评不同机构的端到端世界动作模型（WAM）。世界模型是 SuperMimic 的短时动力学网络，未接入 JEPA-WM。

## 在 Linux / WSL2 运行

```bash
cd engine
bash install15.sh
bash prepare15.sh
bash demo15.sh sim 150022
# ROS 2 Humble 已安装时
bash demo15.sh ros 150052
```

准备脚本从上游获取依赖并校验哈希，使用随附 PPO 权重在本地重建微调输出层。请先阅读[环境和复现说明](REPRODUCE.md)及[第三方来源](THIRD_PARTY.md)。三次 ROS 2 测试的两类话题各收到 575 帧，对应数值与仿真器记录一致。ROS 2 负责启动和遥测，动作控制在仿真进程内部执行。

## English overview

RunAhead is a simulation study of running recovery on a 21-actuator Unitree G1. It couples a pretrained running policy with asynchronous contact MPC, SuperMimic dynamics ranking, and a bounded PPO residual. It includes a ROS 2 Humble monitoring bridge, paired results from 500 held-out courses, and 600 additional ablation trials. The benchmark is project-specific. V15 finished 249/500 courses versus 227/500 for V5, but only 5/150 composite courses. The ablation does not establish a benefit from neural ranking over physics-only candidate selection. Run `python verify.py` to audit the released tables without a GPU.

## License

[MIT](LICENSE) applies to original RunAhead code. Upstream models, software and assets retain their own terms. See [THIRD_PARTY.md](THIRD_PARTY.md).
