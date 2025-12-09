import pybullet as p
import pybullet_data
import time
import os

def main():
    # 连接到 PyBullet GUI
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    # 设置环境
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    
    # 网格文件路径
    mesh_path = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/wrist3_link_vhacd.obj"
    
    if not os.path.exists(mesh_path):
        print(f"Error: File not found at {mesh_path}")
        return

    print(f"Loading mesh from: {mesh_path}")

    # 创建碰撞形状
    collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_MESH,
        fileName=mesh_path,
        meshScale=[1, 1, 1]
    )

    # 创建可视化形状 (为了看清楚，我们也加载同一个 mesh 作为 visual shape，或者给个颜色)
    visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_MESH,
        fileName=mesh_path,
        meshScale=[1, 1, 1],
        rgbaColor=[0.2, 0.8, 0.2, 1]  # 绿色
    )

    # 创建 MultiBody
    body_id = p.createMultiBody(
        baseMass=1,
        baseCollisionShapeIndex=collision_shape_id,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[0, 0, 1],
        baseOrientation=[0, 0, 0, 1]
    )

    # 调整相机视角
    p.resetDebugVisualizerCamera(
        cameraDistance=0.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 1]
    )

    print("Visualization started. Press Ctrl+C to exit.")
    
    try:
        while True:
            p.stepSimulation()
            time.sleep(1./240.)
    except KeyboardInterrupt:
        print("Exiting...")
        p.disconnect()

if __name__ == "__main__":
    main()
