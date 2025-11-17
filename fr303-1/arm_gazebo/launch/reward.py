def _compute_reward(self, obs, action):
    end_effector_pos = self._get_end_effector_pos()
    target_pos = self.target_pos
    dist = np.linalg.norm(np.array(end_effector_pos) - np.array(target_pos))
    reward = -dist
    if dist < 0.02:
        reward += 10  # 到达目标点奖励
    return reward

def _is_done(self, obs):
    end_effector_pos = self._get_end_effector_pos()
    target_pos = self.target_pos
    dist = np.linalg.norm(np.array(end_effector_pos) - np.array(target_pos))
    return dist < 0.02
