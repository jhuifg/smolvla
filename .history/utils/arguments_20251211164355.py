'''
Author: wangziyuan 13536655301
Date: 2024-04-10 22:55:27
LastEditors: wangziyuan 13536655301
LastEditTime: 2024-05-09 16:16:12
'''

import argparse
import time
now = time.strftime('%m%d-%H%M%S', time.localtime())

def get_args():
    parser = argparse.ArgumentParser(description="Running time configurations")
    
    # 基础参数
    parser.add_argument('--model_path', type=str, default="FR5_Reinforcement-learning\\models\\PPO\\best_model.zip")
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=f"./models/SAC/"+now)
    parser.add_argument('--logs_dir', type=str, default=f"./logs/SAC/"+now)
    parser.add_argument('--checkpoints', type=str, default=f"./checkpoints/SAC/"+now)
    parser.add_argument('--test', type=str, default=f"./logs/test/"+now)
    parser.add_argument('--timesteps', type=int, default=30000)
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # HER 相关参数（会从 reward.py 自动读取默认值，这里不设置默认值）
    parser.add_argument('--use-her', action='store_true', help='Enable HER (Hindsight Experience Replay)')
    parser.add_argument('--her-goal-selection', type=str, default='future', 
                        choices=['future', 'final', 'episode', 'random'],
                        help='HER goal selection strategy')
    parser.add_argument('--her-n-sampled-goal', type=int, default=4, 
                        help='Number of virtual transitions to create per real transition')
    # 注意：her_distance_threshold 的默认值会从 reward.py 的 reach_success_threshold 读取
    parser.add_argument('--her-distance-threshold', type=float, default=None,
                        help='Distance threshold for HER success (default: from reward.py)')
    parser.add_argument('--her-lift-target', type=float, default=0.0,
                        help='Lift target for HER (reach task uses 0.0)')
    
    # DRB (Dual Replay Buffer) 参数
    parser.add_argument('--use-drb', action='store_true', 
                        help='Enable DRB (Dual Replay Buffer with priority sampling)')
    
    # 恢复训练参数
    parser.add_argument('--resume-path', type=str, default='',
                        help='Path to checkpoint to resume training from')
    
    # 目标运动模式参数
    parser.add_argument('--moving-target', action='store_true', default=True,
                        help='Enable moving target on conveyor (default: True)')
    parser.add_argument('--static-target', dest='moving_target', action='store_false',
                        help='Use static target instead of moving conveyor')
    parser.add_argument('--static-target-pos', type=float, default=None,
                        help='X position for static target (only used with --static-target)')

    args = parser.parse_args()

    kwargs = vars(args)

    return args, kwargs