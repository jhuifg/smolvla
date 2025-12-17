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
    parser.add_argument('--model_path', type=str, default="models/SAC/best_model.zip")
    parser.add_argument('--resume_path', type=str, default="", help="Existing model checkpoint to resume training from")
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=f"./models/SAC/"+now)
    parser.add_argument('--logs_dir', type=str, default=f"./logs/SAC/"+now)
    parser.add_argument('--checkpoints', type=str, default=f"./checkpoints/SAC/"+now)
    parser.add_argument('--test', type=str, default=f"./logs/test/"+now)
    parser.add_argument('--timesteps', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # HER 相关参数
    parser.add_argument('--use_her', action='store_true', help='Enable HER (Hindsight Experience Replay)')
    parser.add_argument('--her_goal_selection', type=str, default='future', 
                        choices=['future', 'final', 'episode', 'random'],
                        help='HER goal selection strategy')
    parser.add_argument('--her_n_sampled_goal', type=int, default=4, 
                        help='Number of virtual transitions to create per real transition')
    parser.add_argument('--her_distance_threshold', type=float, default=0.02,
                        help='Distance threshold for HER success (default: from reward.py)')
    parser.add_argument('--her_lift_target', type=float, default=0.0,
                        help='Lift target for HER (reach task uses 0.0)')
    
    # DRB (Dual Replay Buffer) 参数
    parser.add_argument('--use_drb', action='store_true', 
                        help='Enable DRB (Dual Replay Buffer with priority sampling)')
    
    # 目标运动模式参数
    parser.add_argument('--moving-target', dest='moving_target', action='store_true',
                        help='Enable moving target on conveyor (default: True)')
    parser.add_argument('--static-target', dest='moving_target', action='store_false',
                        help='Use static target instead of moving conveyor')
    parser.add_argument('--static-target-pos', type=float, default=None,
                        help='X position for static target (only used with --static-target)')
    
    parser.set_defaults(moving_target=True)

    args = parser.parse_args()

    kwargs = vars(args)

    return args, kwargs