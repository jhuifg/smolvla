import sys
import os
import time

# Get the directory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the project root directory (parent of FR_Gym)
project_root = os.path.dirname(current_dir)

# Add utils to sys.path so we can import arguments
sys.path.append(os.path.join(project_root, 'utils'))
# Add project root to sys.path
sys.path.append(project_root)

from arguments import get_args
# Import FR5_Env. Since we are in the same directory, we can import directly,
# but adding the directory to path ensures it works regardless of where we run it from.
sys.path.append(current_dir)
from Fr5_env import FR5_Env
from stable_baselines3 import SAC

if __name__ == '__main__':
    args, kwargs = get_args()

    # Path to the model from training run 1215-183907
    # This training used moving target (dynamic)
    model_path = os.path.join(project_root, "models/SAC/1215-183907/SAC-run-episode3664.zip")

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        # Try to find the latest model in that directory
        model_dir = os.path.dirname(model_path)
        if os.path.exists(model_dir):
            files = os.listdir(model_dir)
            zip_files = sorted([f for f in files if f.endswith('.zip')])
            if zip_files:
                # Use the last model (最新的episode)
                model_path = os.path.join(model_dir, zip_files[-1])
                print(f"Falling back to found model: {model_path}")
            else:
                print("No .zip models found in directory.")
                sys.exit(1)
        else:
            print(f"Directory {model_dir} does not exist.")
            sys.exit(1)

    print(f"Loading model from: {model_path}")

    # Create environment matching training configuration:
    # - Moving target (moving_target=True, as used in training)
    # - Dynamic conveyor belt with moving object
    print("Initializing environment with GUI (Moving Target - Dynamic)...")
    env = FR5_Env(gui=True, moving_target=True)
    env.reset()

    print("Loading SAC model...")
    model = SAC.load(model_path, env=env)

    test_num = 10
    success_num = 0
    print(f"Starting testing loop ({test_num} episodes)...")
    
    for i in range(test_num):
        print(f"Starting Episode {i+1}")
        obs, _ = env.reset()
        done = False
        step_count = 0
        total_reward = 0
        
        while not done:
            # Use deterministic=True for evaluation/testing
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, done, truncated, info = env.step(action)
            total_reward += rewards
            env.render()
            step_count += 1
            
            # Optional: Add a small sleep if it's too fast
            time.sleep(0.01) 
            
        print(f"Episode {i+1} finished. Steps: {step_count}, Total Reward: {total_reward:.2f}")
        if info.get('is_success'):
            print("Result: SUCCESS")
            success_num += 1
        else:
            print("Result: FAILURE")

    print(f"Testing finished. Success Rate: {success_num}/{test_num} ({success_num/test_num*100}%)")
    env.close()

