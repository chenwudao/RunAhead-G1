# 上游资源与许可范围

RunAhead 自编代码采用 [MIT](LICENSE)。请按对应上游项目的条款使用第三方软件、模型和数据。可公开下载不等于取得任意再分发权限。仓库不包含以下项目的机器人网格、模型 XML、基础跑步权重或 SuperMimic 基础检查点。

| 资源 | 上游与固定版本 | 用途 |
|---|---|---|
| Chasing Autonomy / robot_rl | [Zolkin1/robot_rl，3c280e1](https://github.com/Zolkin1/robot_rl/tree/3c280e185e801060e6a73e77fa4ab2b650372ebb/transfer/sim) | G1 模型和观测接口 |
| 基础奔跑策略 | [zolkin/robot_rl，33a13e0](https://huggingface.co/zolkin/robot_rl/tree/33a13e05479f0a98389a44faa2b4e6296eafb66e/running_clf_sym/2026-02-27_11-09-13_T1_running_ABL_CLF_GOAL_ADJ_DYNAMIC_HD_ALL_more_torque_pen_more_goal_sym) | 21 关节目标生成与参数 |
| SuperMimic 复现 | [动力学实现](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/c099d7dc2d7a5df5850ba53e1e4992dc40409685) 和 [v1.0 发布页](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.0) | DynamicsMLP、e13i_0291000 动力学权重 |
| MuJoCo | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | 物理与接触仿真 |
| ROS 2 Humble | [ROS 2](https://docs.ros.org/en/humble/) | 启动服务和消息通信 |

获取脚本仅将必要文件写入本地忽略目录。完整散列见 [assets.sha256.json](engine/assets.sha256.json) 和 [fetch_assets.py](engine/fetch_assets.py)。动力学层和训练接口仅用于仿真。本项目随附的 PPO 纠偏网络、增益与动作片段是项目训练和仿真产物，不能独立替代上游基础策略。图像和视频是仿真记录的可视化，机器人外形源自上述 G1 模型。
