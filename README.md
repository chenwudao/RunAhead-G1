# RunAhead G1

[中文](#zh) · [English](#english-overview)

RunAhead studies how a running Unitree G1 recovers from a sideways push on slopes and under moving loads. Compare 500 paired MuJoCo courses or replay 21 joint traces without a GPU.

<a id="zh"></a>

**宇树 G1 在负重、坡面与突发侧推下的奔跑恢复实验**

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

复核脚本只用标准库，建议使用 **Python 3.12**。在 Windows 上用 Python 3.12.14 已通过完整检查。Python 3.11.9 下有 4 个速度值的末位差异小于 10⁻¹⁵ m/s，足以触发 `scores.json` 的严格相等检查，完赛、跌倒与出界计数一致。这是离线成绩核对，仿真环境另见复现指南。下载后用浏览器打开 `demo/JointMonitor.html` 可以切换 21 个关节，拖动时间轴对比目标角和实际角。视频使用 ROS 2 实测记录，以半速回放。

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

RunAhead combines a pretrained running policy, asynchronous contact MPC, SuperMimic dynamics ranking and a bounded PPO residual. The controller uses body, joint and foot observations. It has no access to course IDs, future pushes or the true friction and payload parameters. These results come from a project-specific simulation benchmark.

[Watch the demo](demo/Demo.mp4) · [Joint monitor](demo/JointMonitor.html) · [Paired outcomes](Evidence/v15/pairs.csv) · [Ablations](Evidence/scores.csv) · [Reproduction](REPRODUCE.md)

### Verify the released data

Use Python 3.12. The standard-library audit passed on Windows with 3.12.14. It checks existing results without integrating the physics again. With Python 3.11.9, four speeds differed by less than 10⁻¹⁵ m/s, enough to fail the exact `scores.json` comparison even though the outcome counts agreed.

```bash
git clone https://github.com/chenwudao/RunAhead-G1.git
cd RunAhead-G1
python verify.py
```

Expect `PASS: 500 paired courses, 600 ablation runs, 575 ROS frames`. Open the downloaded `demo/JointMonitor.html` in a browser to compare target and measured angles for all 21 joints.

### Read the benchmark

| Controller | Finished / 500 | Fell | Left the course | New plan used within 100 ms |
| --- | ---: | ---: | ---: | ---: |
| V5 | 227 | 229 | 44 | 513 / 740 |
| V14 | 236 | 233 | 31 | 573 / 738 |
| V15 | 249 | 215 | 36 | 673 / 734 |

V15 finished 22 more courses than V5. On their 200 shared finishes it ran slightly slower (3.555 vs. 3.579 m/s). The paired test gave *p* = 0.01544, above the predefined 0.01 threshold for replacing V5. Only 5 of 150 composite courses ended in a V15 finish. The response denominators count disturbances, which vary because a fall can end a run early.

A **separate** experiment compared six configurations on 100 courses each. Full V15 finished 52, physics-based selection finished 53, and disabling both residual PPO and online MPC yielded 42. A [clock check](Evidence/clock.json) flagged 85 runs. On the 36 courses that passed timing checks for all configurations, both full V15 and physics-based selection finished 15. The comparison does not establish a gain from neural ranking.

### Run the simulation on Linux or WSL2

Review the [environment and CPU affinity requirements](REPRODUCE.md) and [upstream components](THIRD_PARTY.md) first. The original simulation used Python 3.10 and one RTX 5090. The optional ROS 2 Humble bridge launches and monitors the simulator. Control remains inside the simulation process.

```bash
cd engine
bash install15.sh
bash prepare15.sh
bash demo15.sh sim 150022
# Optional, with ROS 2 Humble installed
bash demo15.sh ros 150052
```

## License

[MIT](LICENSE) applies to original RunAhead code. Upstream models, software and assets retain their own terms. See [THIRD_PARTY.md](THIRD_PARTY.md).
