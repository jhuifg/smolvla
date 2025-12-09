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
    
    # 基础配置
    parser.add_argument('--model_path', type=str, default="FR5_Reinforcement-learning\\models\\PPO\\best_model.zip")
    parser.add_argument('--resume_path', type=str, default="", help="Path to resume training from a saved model")
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=f"models/SAC/{now}")
    parser.add_argument('--logs_dir', type=str, default=f"logs/SAC/{now}")
    parser.add_argument('--checkpoints', type=str, default=f"checkpoints/SAC/{now}")
    parser.add_argument('--test', type=str, default=f"logs/test/{now}")
    parser.add_argument('--timesteps', type=int, default=30000)
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    
    # HER相关参数
    parser.add_argument('--use-her', action='store_true', help="Enable Hindsight Experience Replay")
    parser.add_argument('--her-goal-selection', type=str, default='future', 
                       choices=['final', 'future', 'episode'], 
                       help="HER goal selection strategy")
    parser.add_argument('--her-n-sampled-goal', type=int, default=4, 
                       help="Number of virtual transitions to create per real transition")
    parser.add_argument('--her-distance-threshold', type=float, default=0.02, 
                       help="Distance threshold for goal achievement (meters)")
    parser.add_argument('--her-lift-target', type=float, default=0.0, 
                       help="Target lift height for grasp tasks (0.0 for reach task)")
    
    # DRB相关参数
    parser.add_argument('--use-drb', action='store_true', help="Enable Dual Replay Buffer with prioritization")
    
    # 环境配置
    parser.add_argument('--moving-target', action='store_true', help="Enable moving target on conveyor")
    parser.add_argument('--static-target', dest='moving_target', action='store_false', 
                       help="Use static target (disable conveyor motion)")
    parser.add_argument('--static-target-pos', type=float, default=None, 
                       help="Fixed X position for static target")
    parser.set_defaults(moving_target=True)  # 默认动态目标

    args = parser.parse_args()

    kwargs = vars(args)

    return args, kwargs