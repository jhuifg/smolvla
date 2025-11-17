from env import FR303GazeboEnv

env = FR303GazeboEnv()
obs, _ = env.reset()
for _ in range(10):
    action = env.action_space.sample()
    obs, reward, done, _, _ = env.step(action)
    print(obs, reward, done)
