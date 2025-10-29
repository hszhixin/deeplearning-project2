# 文件名: run_mast3r_pointcloud.py
import os
import numpy as np
import torch
import torchvision.transforms.functional
from matplotlib import pyplot as plt # 保留用于可能的绘图

# --- 检查 MASt3R 依赖 ---
try:
    from mast3r.model import AsymmetricMASt3R
    from mast3r.fast_nn import fast_reciprocal_NNs # 虽然不用了，但保留以防万一
    import mast3r.utils.path_to_dust3r 
    from dust3r.inference import inference
    from dust3r.utils.image import load_images
except ImportError as e:
    print("="*50); print("错误：无法导入 MASt3R 或 dust3r 模块。"); print(f"ImportError: {e}"); print("请确保环境和依赖正确。"); print("="*50); exit(1)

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
    ("D:/project2/data/adv_nadir", [("nadir1.png", "nadir2.png")], "D:/project2/adv_results_mast3r_nadir"), # 只需一对即可生成点云
    ("D:/project2/data/adv_oblique", [("oblique1.png", "oblique2.png")], "D:/project2/adv_results_mast3r_oblique") # 只需一对即可生成点云
]
MODEL_NAME = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CONFIDENCE_THRESHOLD = 0.8 # 可以调整这个阈值来过滤点云

# --- [ 脚本主程序 ] ---
def main():
    print(f"--- 正在加载 MASt3R 模型: {MODEL_NAME} ---"); print(f"--- 运行设备: {DEVICE} ---")
    try: model = AsymmetricMASt3R.from_pretrained(MODEL_NAME).to(DEVICE)
    except Exception as e: print(f"错误: 加载模型失败。 {e}"); return
    print("--- 模型加载成功 ---")
    
    for input_dir, pairs_list, output_dir in TASKS:
        print(f"\n--- 正在处理任务: {os.path.basename(input_dir)} ---"); os.makedirs(output_dir, exist_ok=True)
        
        # 我们为每个场景只生成一个点云（基于第一张图片）
        if not pairs_list: continue
        name1, name2 = pairs_list[0] 
        scene_name = os.path.basename(input_dir)
        print(f"  > 正在为场景 {scene_name} 生成点云 (基于 {name1})")
            
        img_path1 = os.path.join(input_dir, name1); img_path2 = os.path.join(input_dir, name2) # 仍然需要第二张图来进行双视推理
        if not (os.path.exists(img_path1) and os.path.exists(img_path2)): print(f"    ! 警告: 找不到图像 {name1} 或 {name2}，跳过此场景。"); continue

        try: images = load_images([img_path1, img_path2], size=512)
        except Exception as e: print(f"    ! 警告: 加载图像失败，跳过此场景。 Error: {e}"); continue
            
        # 运行推理
        output = inference([tuple(images)], model, DEVICE, batch_size=1, verbose=False)
            
        view1, pred1 = output['view1'], output['pred1']
        
        # 提取 3D 点云
        pts3d = pred1['pts3d'].squeeze(0).cpu().numpy() # [N, 3]
        conf = pred1['conf'].squeeze(0).cpu().numpy()   # [N]
        
        # 过滤低置信度的点
        valid_mask = conf >= CONFIDENCE_THRESHOLD
        pts3d_filtered = pts3d[valid_mask]
        conf_filtered = conf[valid_mask]
        
        # 保存点云
        output_ply_path = os.path.join(output_dir, f"{scene_name}_pointcloud_mast3r.ply") # 添加后缀区分
        save_point_cloud_as_ply(pts3d_filtered, conf_filtered, output_ply_path)

    print("\n--- 所有 MASt3R 点云生成任务处理完毕 ---")

if __name__ == "__main__":
    main()