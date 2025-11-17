# SAC 训练流程调整总结

## 1. 概述
本次迭代的目标是将 FR5 强化学习训练流程由 PPO 切换至 SAC，并针对新的算法特性重构奖励与环境状态管理。下文梳理了关键改动点、配置参数、验证动作及后续建议，便于复现与复查。

## 2. 训练脚本（`FR_Gym/Fr5_train.py`）
- **算法切换**：将智能体由 `PPO` 替换为 `SAC`，保留并并行化 16 个子环境。
- **核心超参**：
  - `learning_rate=3e-4`
  - `buffer_size` 由原始默认调整为 1,000,000（建议在 300k~500k 之间按显存调优）
  - `learning_starts=10_000`（建议与经验池大小联动，可提升至 20k）
  - `batch_size=256`
  - `tau=0.005`, `gamma=0.99`
  - `train_freq=1`, `gradient_steps=1`
  - `ent_coef="auto"`, `target_update_interval=1`
- **日志与模型存储**：
  - TensorBoard 运行名由 `PPO-run-episode{n}` 改为 `SAC-run-episode{n}`。
  - 模型保存目录命名同步修改为 `SAC-run-episode{n}`。

## 3. 配置与测试脚本
- **`FR_Gym/arguments.py`**：默认目录从 `models/logs/checkpoints/PPO` 更新为 `.../SAC/`，以便新训练流程直接输出到独立目录。
- **`FR_Gym/Fr5_test.py` 及 `FR_Gym/test/Fr5_test.py`**：
  - 调整默认加载方式为 `SAC.load()`。
  - 修复 Windows 风格路径字符串为 raw string，消除转义警告。

## 4. 奖励函数（`FR_Gym/reward.py`）
- **当前奖励结构**
  1. **距离稠密项（Dense Distance Reward）**  
    - 绝对距离项：$r_{abs} = -K_1 \cdot d$，以线性方式鼓励贴近目标；默认 $K_1 = 5.0$。  
    - 进步项：$\Delta d = d_{t-1} - d_t$，通过 $r_{prog} = \text{clip}(K_2 \cdot \Delta d, -\text{PROGRESS\_CLIP}, \text{PROGRESS\_CLIP})$ 强化连续贴近，默认 $K_2 = 5.0$、截断值 0.2。  
    - 两项相加提供主导梯度，同时避免震荡。
  2. **事件奖励（Event Reward）**  
    - 成功：连续 `SUCCESS_STREAK=4` 步内距离低于 `SUCCESS_DIS=0.02`，给予 `SUCCESS_BONUS=5.0` 并终止。  
    - 硬失败：碰撞桌面或传送带时终止并分别施加 `-8.0`、`-9.0` 的惩罚。  
    - 软失败：目标或夹爪接触时默认给 `-1.0`，是否终止由 `strict_contact_termination` 控制（训练前期默认放宽）。  
    - 超步终止：步数超过 `MAX_STEPS=300` 时给 `-5.0` 的罚分并终止。
  3. **姿态项（Pose Alignment Reward）**  
    - 使用欧拉角差值平方和表示姿态偏差，缩放系数 `POSE_SCALE=0.05`，只提供微量引导，防止抢占主导权。

- **状态记录**：`grasp_reward` 返回 `info` 中包含成功标记、距离奖励、姿态奖励与软接触惩罚，便于后续分析与可视化。
- **代码清理**：移除旧版 `judge_success`/`get_distance` 函数，防止覆盖新的逻辑；删除未使用的依赖。

## 5. 环境状态（`FR_Gym/Fr5_env.py`）
- 在 `reset()` 时调用 `reset_success_counters(self)`，确保每回合重置成功计数、距离缓存与软接触判定开关。
- 成功记录、终止标志与奖励信息通过 `grasp_reward()` 的返回字典统一维护。

## 6. 验证动作
- 使用 `python -m compileall FR_Gym` 对关键脚本进行语法检查，确保改动后的文件编译通过。
- 建议后续运行一次短程训练以确认日志目录、模型保存和奖励统计均符合预期。

## 7. 后续建议
1. 根据显存实际占用微调 `buffer_size` 与 `learning_starts`，保持探索与稳定训练的平衡。
2. 如发现软接触过于频繁，可提高 `PENALTY_TOUCH_SOFT` 或开启 `strict_contact_termination`。
3. 当训练稳定后，更新文档 `项目运行说明.md` 的默认算法说明，并补充 TensorBoard 示例命令的 SAC 路径。
