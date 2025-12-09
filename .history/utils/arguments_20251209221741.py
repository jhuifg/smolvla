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
    
    parser.add_argument('--model_path', type=str, default="models/SAC/best_model.zip")
    parser.add_argument('--resume_path', type=str, default="", help="Existing model checkpoint to resume training from")
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=f"models/SAC/"+now)
    parser.add_argument('--logs_dir', type=str, default=f"logs/SAC/"+now)
    parser.add_argument('--checkpoints', type=str, default=f"checkpoints/SAC/"+now)
    parser.add_argument('--test', type=str, default=f"logs/test/"+now)
    parser.add_argument('--timesteps', type=int, default=0)
    parser.add_argument('--use_her', action='store_true', help='Enable Hindsight Experience Replay during training')
    parser.add_argument('--use_drb', action='store_true', help='Enable Dual Replay Buffer (priority sampling)')
    parser.add_argument('--her_goal_selection', type=str, default='future', choices=['future', 'episode', 'final', 'random'], help='HER goal sampling strategy')
    parser.add_argument('--her_n_sampled_goal', type=int, default=4, help='Number of HER transitions to generate per real transition')
    parser.add_argument('--her_distance_threshold', type=float, default=0.02, help='Distance threshold (meters) for HER success - aligned with reach_success_threshold')
    parser.add_argument('--her_lift_target', type=float, default=0.0, help='Lift-height target (meters) - 0.0 for reach task (no lifting required)')
    parser.add_argument('--static-target', dest='moving_target', action='store_false', help='Disable conveyor motion and keep target static')
    parser.add_argument('--moving-target', dest='moving_target', action='store_true', help='Enable conveyor motion (default)')
    parser.add_argument('--static-target-pos', type=float, default=None, help='Fixed X position for the static target (meters)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')

    parser.set_defaults(moving_target=True)


    args = parser.parse_args()

    kwargs = vars(args)

    return args, kwargs