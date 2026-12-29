# 复现 RunAhead V15

## 1. 不运行仿真的复核

在仓库根目录执行 `python verify.py`。脚本在临时目录重算两批消融的配对表、双侧 McNemar 检验和剔除时钟异常后的计数，并检查 500 条正式测试的逐次成绩与响应事件，以及三次 ROS 记录的帧数、编号和字段。无需安装第三方软件。仓库保留成绩和逐场摘要，未公开每毫秒的全量物理转储。该检查不会重新积分物理轨迹。

## 2. 仿真环境

实验平台为 Ubuntu 22.04 / WSL2、Python 3.10、MuJoCo 3.3.7、PyTorch 2.8.0+cu128 和单张 RTX 5090。使用 g++、OpenMP 和 Python venv，建议 32 个逻辑处理器。代码按原实验固定 CPU 亲和性，需要允许使用 CPU 0–31。在较小机器或容器中限制 CPU 编号时需调整亲和性，计时不宜直接横比。

```bash
cd engine
bash install15.sh
bash prepare15.sh
bash demo15.sh sim 150022
```

首次安装需要网络和支持 CUDA 12.8 的驱动。已有兼容环境时可跳过安装。准备脚本分三步运行。

1. 根据[资源清单](THIRD_PARTY.md)下载并校验 76 个文件和官方归档。已有归档可用 `bash prepare15.sh --archive /path/to/e13i_0291000.tar.gz`。若上游服务不可用，保留缓存后重试。
2. 编译本机 MuJoCo 扩展。移动 Python 安装目录后需重新运行 `bash build15.sh`。
3. 用已提交的残差策略依次运行 `adaptfield.py 14` 和 `adaptfield.py 15`，重建不随仓库分发的 SuperMimic 微调层。它使用独立的开发场景，不能读取正式盲测的结果。训练和 GPU 调度有数值差异，重新生成的权重不保证与历史二进制逐位一致。

每次运行写入独立的 `demo-*` 目录。查看 `result.json` 的完赛状态，`plans.json` 的候选动作与是否采纳，`trace.npz` 的姿态、控制量和单调时钟记录。旧赛道的重新运行属于复现，不能称为新增盲测。

## 3. ROS 2 Humble

需要系统安装 rclpy、std_msgs、sensor_msgs、std_srvs、builtin_interfaces、launch 和 ros2launch。用相同版本的系统 Python 创建虚拟环境。

```bash
# 从 engine 目录执行
bash demo15.sh ros 150052
# 或者使用 launch
source /opt/ros/humble/setup.bash
ros2 launch ./course15.launch.py case_id:=150052
```

默认只使用本机 ROS 域 93，可以用环境变量 RUNAHEAD_DOMAIN 覆盖。监测节点调用 `/runahead/start` 后，独立订阅 `/runahead/joint_states`、`/runahead/targets`、`/runahead/episode`，并检查 21 个关节的观测和目标。每对目标与反馈使用控制周期结束时间戳。接收值与各自原始记录一致，并不表示控制跟踪误差为零。不要将仿真控制目标接到真实机器。

## 4. 复跑、消融与训练

| 在 engine 目录运行 | 用途 |
|---|---|
| `bash redo15.sh paired` | V15、V5、V14 复跑相同的 500 条赛道 |
| `bash redo15.sh ablation` | 按原来的 40 + 60 条输入复跑六种配置 |
| `bash redo15.sh new` | 冻结本地代码并重新抽取 40 条随机赛道 |
| `bash redo15.sh train` | 在独立副本依次训练 V11–V15，筛选检查点并重新微调输出层 |

V11–V15 共使用 7,065,600 个 PPO 采样步。80 个并行 MuJoCo 环境在 CPU 上运行，CUDA 用于策略训练与神经候选推演。V15 共 480 轮，原研究选用第 160 轮。碰撞、进程调度和浮点误差都可能改变个别结果。部分历史辅助函数引用的早期研发记录不属于当前复现入口。

## 5. 数据布局和统计范围

- [逐场配对](Evidence/v15/pairs.csv)、[响应事件](Evidence/v15/responses.csv)、[横向动量](Evidence/v15/momentum.csv) 和 [500 条赛道输入](engine/demo_cases.json) 均来自同一轮正式盲测。
- [消融对照](Evidence/paired100.csv) 和 [600 次运行](Evidence/runs600.csv) 来自另一批场景。训练后固定配置，第二批按相反的顺序运行。关掉在线搜索仍保留步序库，物理筛选仍保留 PPO 辅助分支。五次与完整版的比较均未达到 0.01。
- `Evidence/ablation`、`Evidence/confirm` 记录原始抽签和当时实验目录的文件散列。它们不能作为本公开仓库的整树校验和。85 次运行的两个时钟差值至少为 20 ms，剔除任一配置触发异常的赛道后剩余 36 条。相关数据见 [clock.json](Evidence/clock.json)。
- [ROS 2 摘要](Evidence/ros/ros.json) 对应独立的 150022、150052、150003 三次试验，非同一场比赛的多次采样。
