import pybullet as p
import os
import trimesh
import time
import pybullet_data

p.connect(p.DIRECT)
input_stl = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/wrist3_link.STL"
temp_obj = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/wrist3_link_temp.obj"
output_file = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/wrist3_link_vhacd.obj"
log_file = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/vhacd_log.txt"

if not os.path.exists(input_stl):
    print(f"Error: Input file not found: {input_stl}")
    exit(1)

print(f"Converting {input_stl} to OBJ format...")
mesh = trimesh.load(input_stl)
mesh.export(temp_obj)

print(f"Processing VHACD for {temp_obj}...")
print(f"Output will be {output_file}")

# VHACD 参数
p.vhacd(temp_obj, output_file, log_file, alpha=0.04, resolution=100000)

# 清理临时文件
if os.path.exists(temp_obj):
    os.remove(temp_obj)

print("VHACD processing complete.")
p.disconnect()

# ==========================================
# 可视化部分
# ==========================================
print("\nLaunching GUI to visualize the result...")
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 设置无重力，方便观察
p.setGravity(0, 0, 0)

# 加载生成的 VHACD 模型
# 我们将其作为 VisualShape 加载，这样可以看到分解后的凸包结构
# 也可以作为 CollisionShape 加载，并在 GUI 中开启线框模式查看
col_id = p.createCollisionShape(p.GEOM_MESH, fileName=output_file, meshScale=[1, 1, 1])
vis_id = p.createVisualShape(p.GEOM_MESH, fileName=output_file, meshScale=[1, 1, 1], rgbaColor=[0.2, 0.8, 0.2, 1])

# 创建物体
body_id = p.createMultiBody(baseMass=0,  # 静态物体
                          baseCollisionShapeIndex=col_id,
                          baseVisualShapeIndex=vis_id,
                          basePosition=[0, 0, 0])

# 开启线框模式，这样可以更清楚地看到碰撞体的边缘
p.configureDebugVisualizer(p.COV_ENABLE_WIREFRAME, 1)

# 设置相机位置
p.resetDebugVisualizerCamera(cameraDistance=0.3, cameraYaw=45, cameraPitch=-30, cameraTargetPosition=[0, 0, 0])

print("Visualization running. Press Ctrl+C to exit.")
try:
    while True:
        p.stepSimulation()
        time.sleep(1./240.)
except KeyboardInterrupt:
    print("\nExiting...")
finally:
    p.disconnect()
