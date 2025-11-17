# FR5 训练可视化使用指南

本文档说明如何使用训练可视化功能来监控和分析FR5机械臂的强化学习训练过程。

## 📊 功能特点

训练可视化系统提供以下功能:

1. **实时训练监控** - 在训练过程中自动记录关键指标
2. **训练后分析** - 生成详细的训练曲线和统计报告
3. **多指标跟踪** - 包括奖励、成功率、episode长度等
4. **自动保存** - 训练历史自动保存为JSON文件

## 🚀 快速开始

### 1. 运行训练

训练脚本已经集成了可视化回调函数,直接运行即可:

```bash
cd /home/mortal/RLshiyan/FR5_Reinforcement-learning
python FR_Gym/Fr5_train.py
```

训练过程中会:
- ✅ 自动记录每个episode的奖励、成功率等指标
- ✅ 每100个episode在控制台显示统计信息
- ✅ 每1000个episode保存训练历史到 `training_history.json`
- ✅ 将数据同步到TensorBoard日志

### 2. 查看TensorBoard (实时监控)

在训练过程中,可以使用TensorBoard实时查看训练进度:

```bash
# 在新终端运行
tensorboard --logdir=checkpoints/PPO

# 然后在浏览器打开: http://localhost:6006
```

### 3. 生成训练曲线 (训练后分析)

训练完成后(或训练过程中),使用以下命令生成详细的训练曲线:

```bash
# 方法1: 使用便捷脚本 (推荐)
bash visualize_training.sh

# 方法2: 直接使用Python脚本
python FR_Gym/plot_training_results.py --logs-dir checkpoints/PPO

# 方法3: 指定具体的历史文件
python FR_Gym/plot_training_results.py --history checkpoints/PPO/training_history.json
```

## 📈 生成的可视化内容

运行可视化脚本后,会在日志目录生成以下文件:

### 1. 训练曲线图 (`training_results.png` 和 `.pdf`)

包含6个子图:
- **平均奖励曲线** - 显示训练过程中的奖励变化
- **成功率曲线** - 显示任务完成的成功率
- **Episode长度** - 显示每个episode的平均步数
- **奖励 vs 训练步数** - 以训练步数为横轴的奖励曲线
- **成功率 vs 训练步数** - 以训练步数为横轴的成功率曲线
- **训练统计摘要** - 关键指标的数值总结

### 2. 训练报告 (`training_report.txt`)

包含训练的详细统计信息:
- 总episodes数
- 总训练步数
- 训练时长
- 最高/最终平均奖励
- 最高/最终成功率
- Episode平均长度

### 3. 训练历史数据 (`training_history.json`)

JSON格式的原始数据,包含:
```json
{
  "timesteps": [...],      // 训练步数
  "episodes": [...],       // episode编号
  "mean_reward": [...],    // 平均奖励
  "std_reward": [...],     // 奖励标准差
  "mean_ep_length": [...], // 平均episode长度
  "std_ep_length": [...],  // episode长度标准差
  "success_rate": [...],   // 成功率
  "time": [...]            // 时间戳
}
```

## 🛠️ 高级用法

### 自定义可视化参数

```bash
# 显示图表而不保存
bash visualize_training.sh --show

# 指定自定义日志目录
bash visualize_training.sh --logs-dir logs/custom_experiment

# 指定图表保存位置
python FR_Gym/plot_training_results.py \
    --history checkpoints/PPO/training_history.json \
    --save-dir results/experiment_1
```

### 修改回调参数

在 `Fr5_train.py` 中修改:

```python
# 修改记录间隔 (默认每100个episode记录一次)
metrics_callback = MetricsCallback(
    save_path=logs_dir, 
    log_interval=50,  # 改为每50个episode记录一次
    verbose=1
)

# 修改检查点保存频率 (默认每10000步保存一次)
checkpoint_callback = CheckpointCallback(
    save_freq=5000,  # 改为每5000步保存一次
    save_path=checkpoints,
    name_prefix='fr5_model'
)
```

## 📊 指标说明

### 记录的指标

| 指标名称 | 说明 | 计算方式 |
|---------|------|---------|
| `mean_reward` | 平均总奖励 | 最近100个episode的平均值 |
| `success_rate` | 任务成功率 | 成功episode数 / 总episode数 |
| `mean_ep_length` | 平均episode长度 | 每个episode的平均步数 |
| `distance_reward` | 距离奖励 | 从info中提取的距离奖励 |
| `pose_reward` | 姿态奖励 | 从info中提取的姿态奖励 |

### 奖励组成

FR5环境的总奖励由以下部分组成:

```python
total_reward = success_reward + distance_reward + pose_reward
```

- **success_reward**: 成功抓取 +1000, 失败 -100
- **distance_reward**: 基于与目标距离的变化
- **pose_reward**: 基于夹爪姿态的偏差

## 🔧 故障排除

### 问题1: 找不到 training_history.json

**原因**: 训练时间太短,还没生成历史文件

**解决**: 至少训练1000个episodes后才会生成历史文件

### 问题2: matplotlib导入错误

**解决**: 安装matplotlib
```bash
pip install matplotlib
```

### 问题3: 中文显示乱码

**解决**: 安装中文字体或修改 `plot_training_results.py` 中的字体设置:
```python
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 使用英文字体
```

### 问题4: 图表为空或数据点很少

**原因**: 训练刚开始,数据点还不够多

**解决**: 继续训练,或降低 `log_interval` 参数增加记录频率

## 📁 文件结构

```
FR5_Reinforcement-learning/
├── FR_Gym/
│   ├── Fr5_train.py              # 训练主脚本 (已集成可视化)
│   ├── enhanced_callbacks.py     # 增强的回调函数
│   ├── plot_training_results.py  # 绘图脚本
│   └── Callback.py               # 原有的TensorBoard回调
├── visualize_training.sh         # 可视化便捷脚本
├── checkpoints/
│   └── PPO/
│       ├── training_history.json # 训练历史数据
│       ├── training_results.png  # 训练曲线图
│       ├── training_results.pdf  # PDF格式曲线图
│       └── training_report.txt   # 文本格式报告
└── VISUALIZATION_GUIDE.md        # 本文档
```

## 💡 最佳实践

1. **定期检查TensorBoard** - 实时监控训练是否正常
2. **保存检查点** - 自动检查点已配置,可随时恢复训练
3. **分析成功率曲线** - 如果成功率不增长,考虑调整奖励函数或超参数
4. **对比多次实验** - 可以在不同的logs目录保存多次实验结果
5. **关注episode长度** - 长度逐渐减少可能说明agent学会了更快完成任务

## 🎯 训练目标

根据奖励函数设计,一个训练良好的模型应该:
- ✅ 成功率 > 80%
- ✅ 平均奖励 > 800
- ✅ 平均episode长度 < 50步

## 📞 帮助

如有问题,请检查:
1. 训练日志输出
2. TensorBoard数据
3. training_history.json 是否正确生成
4. Python依赖是否安装完整

---

**更新日期**: 2025年10月22日
**版本**: 1.0
