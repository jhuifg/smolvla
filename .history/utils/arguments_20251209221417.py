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
    
    parser.add_argument('--model_path', type=str, default="FR5_Reinforcement-learning\\models\\PPO\\best_model.zip")
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=f"FR5_Reinforcement-learning\\models\\PPO\\"+now)
    parser.add_argument('--logs_dir', type=str, default=f"FR5_Reinforcement-learning\\logs\\PPO\\"+now)
    parser.add_argument('--checkpoints', type=str, default=f"FR5_Reinforcement-learning\\checkpoints\\PPO\\"+now)
    parser.add_argument('--test', type=str, default=f"FR5_Reinforcement-learning\\logs\\test\\"+now)
    parser.add_argument('--timesteps', type=int, default=30000)
    
    # Training configuration
    parser.add_argument('--use_her', action='store_true', default=False, help='Enable Hindsight Experience Replay')
    parser.add_argument('--use_drb', action='store_true', default=False, help='Enable Dual Replay Buffer')
    parser.add_argument('--moving_target', type=lambda x: (str(x).lower() == 'true'), default=True, help='Enable moving target (conveyor)')
    parser.add_argument('--static_target_pos', type=float, default=None, help='Fixed X position for static target')
    parser.add_argument('--resume_path', type=str, default="", help='Path to model to resume training from')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # HER configuration
    parser.add_argument('--her_n_sampled_goal', type=int, default=4, help='Number of HER sampled goals')
    parser.add_argument('--her_goal_selection', type=str, default='future', help='HER goal selection strategy')


    args = parser.parse_args()

    kwargs = vars(args)

    return args, kwargs