import pybullet as p
import os
import trimesh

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
