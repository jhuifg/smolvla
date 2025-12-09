import pybullet as p
import os

p.connect(p.DIRECT)
input_file = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/wrist3_link.STL"
output_file = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/wrist3_link_vhacd.obj"
log_file = "/home/mortal/RLshiyan/smolvla/jxb_new/meshes/vhacd_log.txt"

if not os.path.exists(input_file):
    print(f"Error: Input file not found: {input_file}")
    exit(1)

print(f"Processing VHACD for {input_file}...")
print(f"Output will be {output_file}")

# VHACD 参数可以调整，这里使用默认或稍微提高精度
p.vhacd(input_file, output_file, log_file, alpha=0.04, resolution=100000)

print("VHACD processing complete.")
