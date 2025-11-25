import random
import rclpy
from gazebo_msgs.srv import SpawnEntity, DeleteEntity
import gymnasium as gym
import numpy as np
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

def sample_target_position():
    table_center = [1.06651, -0.029927]
    table_size = 1.5
    margin = 0.05  # 离桌边和隔板的安全距离
    z = 1.01 + 0.025  # 桌面高度+圆柱体半高

    while True:
        # 在桌面范围内随机采样
        x = table_center[0] + random.uniform(-0.75 + margin, 0.75 - margin)
        y = table_center[1] + random.uniform(-0.75 + margin, 0.75 - margin)

        # 判断是否落在十字隔板区域
        in_horizontal = (abs(y - table_center[1]) < 0.05)  # 水平板厚度0.05
        in_vertical = (abs(x - table_center[0]) < 0.05)    # 垂直板厚度0.05

        if not (in_horizontal or in_vertical):
            break  # 只要不在隔板上就可以

    return x, y, z

def spawn_cylinder(node, x, y, z):
    client = node.create_client(SpawnEntity, '/spawn_entity')
    while not client.wait_for_service(timeout_sec=1.0):
        print('等待Gazebo spawn_entity服务...')
    # 使用Gazebo自带cylinder模型
    req = SpawnEntity.Request()
    req.name = 'target_cylinder'
    req.xml = f'''
    <sdf version="1.6">
      <model name="target_cylinder">
        <static>false</static>
        <link name="link">
          <pose>0 0 0 0 0 0</pose>
          <collision name="collision">
            <geometry>
              <cylinder>
                <radius>0.02</radius>
                <length>0.05</length>
              </cylinder>
            </geometry>
          </collision>
          <visual name="visual">
            <geometry>
              <cylinder>
                <radius>0.02</radius>
                <length>0.05</length>
              </cylinder>
            </geometry>
            <material>
              <ambient>1 0 0 1</ambient>
              <diffuse>1 0 0 1</diffuse>
            </material>
          </visual>
        </link>
      </model>
    </sdf>
    '''
    req.robot_namespace = ''
    req.initial_pose.position.x = x
    req.initial_pose.position.y = y
    req.initial_pose.position.z = z
    req.initial_pose.orientation.w = 1.0
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future)
    print(f'目标物体已生成在: ({x:.2f}, {y:.2f}, {z:.2f})')

def delete_target(node, name='target_cylinder'):
    client = node.create_client(DeleteEntity, '/delete_entity')
    while not client.wait_for_service(timeout_sec=1.0):
        print('等待Gazebo delete_entity服务...')
    req = DeleteEntity.Request()
    req.name = name
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future)
    print(f'目标物体 {name} 已删除')

class FR303GazeboEnv(gym.Env):
    def __init__(self):
        super().__init__()
        rclpy.init()
        self.node = rclpy.create_node('fr303_rl_env')
        # 假设6自由度机械臂
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)
        self.joint_pub = self.node.create_publisher(Float64MultiArray, '/test_group_controller/commands', 10)
        self.joint_sub = self.node.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        self.current_joint_states = None
        self.target_pos = None

    def joint_callback(self, msg):
        self.current_joint_states = msg.position

    def step(self, action):
        # 发布动作
        msg = Float64MultiArray()
        msg.data = action.tolist()
        self.joint_pub.publish(msg)
        rclpy.spin_once(self.node, timeout_sec=0.1)
        obs = self._get_obs()
        reward = self._compute_reward(obs, action)
        done = self._is_done(obs)
        return obs, reward, done, False, {}

    def reset(self, seed=None):
        super().reset(seed=seed)
        try:
            delete_target(self.node)
        except Exception as e:
            print('删除目标物体时出错（可能第一次不影响）：', e)
        x, y, z = sample_target_position()
        spawn_cylinder(self.node, x, y, z)
        self.target_pos = [x, y, z]
        # 机械臂回到初始位姿（可选）
        return self._get_obs(), {}

    def _get_obs(self):
        # 返回关节状态+目标位置
        if self.current_joint_states is None:
            return np.zeros(12)
        return np.array(list(self.current_joint_states) + list(self.target_pos))

    def _compute_reward(self, obs, action):
        # 计算末端到目标的距离
        end_effector_pos = self._get_end_effector_pos()
        dist = np.linalg.norm(np.array(end_effector_pos) - np.array(self.target_pos))
        reward = -dist
        if dist < 0.02:
            reward += 10
        return reward

    def _is_done(self, obs):
        end_effector_pos = self._get_end_effector_pos()
        dist = np.linalg.norm(np.array(end_effector_pos) - np.array(self.target_pos))
        return dist < 0.02

    def _get_end_effector_pos(self):
        # 这里需要用TF或MoveIt获取末端执行器的空间位置
        # 这里只是占位
        return [0, 0, 0]
