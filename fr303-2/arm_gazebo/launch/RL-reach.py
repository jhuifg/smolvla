from stable_baselines3 import SAC
env = FR303GazeboEnv()
model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)
