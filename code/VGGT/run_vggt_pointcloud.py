# 文件名: run_vggt_pointcloud.py
import os
import numpy as np
import torch
from PIL import Image
from matplotlib import pyplot as plt # 保留用于可能的绘图

# --- 检查 VGGT 依赖 ---
try:
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
except ImportError as e:
    print("="*50); print("错误：无法导入 VGGT 模块。"); print(f"ImportError: {e}"); print("请确保环境和依赖正确 ('pip install -e .')。"); print("="*50); exit(1)

# --- [ 新增：保存点云为 PLY 文件的函数 ] ---
def save_point_cloud_as_ply(points, confidence, filename):
    if len(points) == 0: print(f"  > 警告: 没有点可保存到 {filename}"); return
    # 将置信度映射到灰度 (0-1 -> 0-255)
    colors = (np.clip(confidence, 0, 1) * 255).astype(np.uint8)
    colors = np.stack([colors, colors, colors], axis=-1)
    header = f"""ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"""
    data_to_save = np.hstack((points, colors))
    try:
        with open(filename, 'w') as f: f.write(header); np.savetxt(f, data_to_save, fmt='%.6f %.6f %.6f %d %d %d')
        print(f"  > 点云已保存到: {filename} (共 {len(points)} 点)")
    except Exception as e: print(f"  ! 错误: 保存 PLY 文件失败: {e}")
# --- [ 新增结束 ] ---

# --- [ 用户配置区 ] ---
TASKS = [
    ("D:/project2/data/adv_nadir", [("nadir1.png", "nadir2.png")], "D:/project2/adv_results_vggt_nadir"), # 只需一对即可生成点云
    ("D:/project2/data/adv_oblique", [("oblique1.png", "oblique2.png")], "D:/project2/adv_results_vggt_oblique") # 只需一对即可生成点云
]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
CONFIDENCE_THRESHOLD = 0.8 # 可以调整这个阈值来过滤点云

# --- [ 脚本主程序 ] ---
def main():
    print(f"--- 正在加载 VGGT 模型: facebook/VGGT-1B ---"); print(f"--- 运行设备: {DEVICE} ---")
    try: model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to(DEVICE)
    except Exception as e: print(f"错误: 加载模型失败。 {e}"); return
    print("--- 模型加载成功 ---")
    
    for input_dir, pairs_list, output_dir in TASKS:
        print(f"\n--- 正在处理任务: {os.path.basename(input_dir)} ---"); os.makedirs(output_dir, exist_ok=True)
        
        # 我们仍然可以基于图像对来运行，但只保存第一张图的点云
        if not pairs_list: continue
        name1, name2 = pairs_list[0] 
        scene_name = os.path.basename(input_dir)
        print(f"  > 正在为场景 {scene_name} 生成点云 (基于 {name1})")
            
        img_path1 = os.path.join(input_dir, name1); img_path2 = os.path.join(input_dir, name2)
        if not (os.path.exists(img_path1) and os.path.exists(img_path2)): print(f"    ! 警告: 找不到图像 {name1} 或 {name2}，跳过此场景。"); continue

        try:
            image_paths = [img_path1, img_path2]
            inputs_tensor_cpu = load_and_preprocess_images(image_paths)
            inputs = inputs_tensor_cpu.to(DEVICE, DTYPE)
        except Exception as e: print(f"    ! 警告: 加载或预处理图像失败，跳过此场景。 Error: {e}"); continue
            
        # 运行推理 (不需要 query_points 来获取 world_points)
        with torch.no_grad():
             predictions = model(inputs) 
             
        # 提取 3D 点云
        world_points_img0 = predictions['world_points'][0, 0, :, :, :].cpu().numpy() # [H, W, 3]
        conf_img0 = predictions['world_points_conf'][0, 0, :, :].cpu().numpy()     # [H, W]
        
        pts3d = world_points_img0.reshape(-1, 3) # [H*W, 3]
        conf = conf_img0.reshape(-1)           # [H*W]
        
        # 过滤低置信度的点
        valid_mask = conf >= CONFIDENCE_THRESHOLD
        pts3d_filtered = pts3d[valid_mask]
        conf_filtered = conf[valid_mask]
        
        # 保存点云
        output_ply_path = os.path.join(output_dir, f"{scene_name}_pointcloud_vggt.ply") # 添加后缀区分
        save_point_cloud_as_ply(pts3d_filtered, conf_filtered, output_ply_path)

    print("\n--- 所有 VGGT 点云生成任务处理完毕 ---")

if __name__ == "__main__":
    main()