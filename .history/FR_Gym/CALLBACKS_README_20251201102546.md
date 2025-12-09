# Callback 文件说明

## 当前使用的回调

### ✅ unified_metrics_callback.py（推荐使用）
**主要功能：统一的训练指标记录**

这是最新、最完整的回调实现，整合了以下所有功能：

1. **详细奖励分解记录**
   - distance_reward（距离奖励）
   - pose_reward（姿态奖励）
   - event_reward/success_reward（成功事件奖励）

2. **训练统计**
   - episode 平均奖励、长度
   - 成功率
   - 基于100个episode的滑动窗口统计

3. **数据持久化**
   - 每100个episode保存到 `training_history.json`
   - 避免训练中断时数据丢失

4. **TensorBoard 集成**
   - 每30个episode记录一次平均值
   - 实时可视化训练曲线

5. **进度显示**
   - 每10000步显示训练进度
   - 显示步数、episode数、速度

**使用方式：**
```python
from unified_metrics_callback import UnifiedMetricsCallback

callback = UnifiedMetricsCallback(
    save_path=logs_dir,      # 日志保存目录
    log_interval=30,          # 每30个episode记录到TensorBoard
    save_freq=100,            # 每100个episode保存JSON
    verbose=1                 # 打印详细信息
)
```

---

## 旧文件（已弃用）

### ⚠️ Callback.py（不再使用）
**包含：** `TensorboardCallback`

**功能：** 只记录奖励分解到 TensorBoard

**问题：**
- 不保存历史数据到文件
- 功能已被 `UnifiedMetricsCallback` 完全替代

**状态：** 可以删除

---

### ⚠️ enhanced_callbacks.py（不再使用）
**包含：** `MetricsCallback`, `ProgressCallback`

**功能：** 
- `MetricsCallback`: 记录指标 + 保存JSON
- `ProgressCallback`: 显示训练进度

**问题：**
- 之前的 `global_step` 计数错误（已在新版本修复）
- 与 `TensorboardCallback` 功能重叠
- 两个回调分开管理，容易不一致

**状态：** 可以删除

---

## 修复的主要问题

### 1. global_step 计数错误 ✅
```python
# 旧版本（错误）
self.global_step += 1

# 新版本（正确）
# VecEnv 每次 step 推进 n_envs 个环境
# 直接使用 self.num_timesteps（SB3自动计算）
```

### 2. 成功率统计 ✅
```python
# 旧版本：可能在episode中途多次判断
if 'is_success' in infos[i]:
    if infos[i]['is_success']:
        self.episode_successes[i] = 1

# 新版本：只在episode结束时判断
if dones[i]:
    is_success = 1 if info.get('is_success', False) else 0
    self.recent_successes.append(is_success)
```

### 3. 数据保存频率 ✅
```python
# 旧版本：每1000个episode保存
if self.episode_count % 1000 == 0:
    self._save_history()

# 新版本：每100个episode保存
if self.total_episodes_completed % 100 == 0:
    self._update_and_save_history()
```

### 4. 回调冲突 ✅
- 旧版本：同时使用 `TensorboardCallback` + `MetricsCallback` + `ProgressCallback`
- 新版本：只使用 `UnifiedMetricsCallback`
- 结果：数据一致性更好，避免重复计算

---

## 建议

### 立即操作
1. ✅ 使用 `UnifiedMetricsCallback` 替代所有旧回调
2. ✅ 更新训练脚本（已完成）
3. ⚠️ 可选：删除 `Callback.py` 和 `enhanced_callbacks.py`

### 清理步骤（可选）
如果确认新回调工作正常，可以删除旧文件：

```bash
cd FR_Gym
# 备份旧文件
mkdir -p deprecated_callbacks
mv Callback.py deprecated_callbacks/
mv enhanced_callbacks.py deprecated_callbacks/

# 或者直接删除
# rm Callback.py enhanced_callbacks.py
```

---

## 输出的指标

### TensorBoard 指标
- `train/episode_reward_mean` - 总奖励均值
- `train/episode_distance_reward_mean` - 距离奖励均值
- `train/episode_pose_reward_mean` - 姿态奖励均值
- `train/episode_event_reward_mean` - 事件奖励均值
- `train/episode_length_mean` - episode长度均值
- `train/episode_success_rate` - 成功率

### JSON 历史文件（training_history.json）
```json
{
  "timesteps": [100, 200, ...],
  "episodes": [10, 20, ...],
  "mean_reward": [150.5, 160.2, ...],
  "std_reward": [20.1, 18.5, ...],
  "mean_ep_length": [280, 285, ...],
  "std_ep_length": [15.2, 14.8, ...],
  "success_rate": [0.02, 0.03, ...],
  "mean_distance_reward": [120.3, ...],
  "mean_pose_reward": [25.1, ...],
  "mean_event_reward": [5.1, ...],
  "time": [100.5, 201.2, ...]
}
```

---

## FAQ

**Q: 为什么有三个callback文件？**
A: 代码演进过程中的历史遗留。最初只有 `Callback.py`，后来添加了 `enhanced_callbacks.py` 试图改进，现在用 `unified_metrics_callback.py` 统一所有功能。

**Q: 我可以删除旧文件吗？**
A: 可以。如果确认新版本工作正常，旧文件可以安全删除。

**Q: 如何查看训练曲线？**
A: 使用 TensorBoard：
```bash
tensorboard --logdir logs/SAC/
```

**Q: training_history.json 的用途？**
A: 
1. 训练中断后恢复数据
2. 离线分析和绘图
3. 与其他实验对比
