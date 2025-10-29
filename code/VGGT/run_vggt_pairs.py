import os
import numpy as np
import torch
from PIL import Image
from matplotlib import pyplot as plt

# --- 检查 VGGT 依赖 ---
try:
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
except ImportError as e:
    print("="*50)
    print("错误：无法导入 VGGT 模块 (VGGT, load_and_preprocess_images)。")
    print(f"ImportError: {e}")
    print("请确保：")
    print("  1. 你已经激活了 'vggt' 环境。")
    print("  2. 你已经运行了 'pip install -e .' 来安装 VGGT 包。")
    print("="*50)
    exit(1)

# -------------------------------------------------------------------
# [ 绘图函数 ]
# -------------------------------------------------------------------
def plot_matches_simple(img0_pil, img1_pil, pts0, pts1, output_path, n_viz=20):
    """
    一个自洽的 matplotlib 绘图函数，用于可视化匹配。
    img0_pil, img1_pil: PIL 图像
    pts0, pts1: NumpPy 数组 [N, 2]
    """
    
    img0 = np.array(img0_pil)
    img1 = np.array(img1_pil)
    
    H0, W0 = img0.shape[:2]
    H1, W1 = img1.shape[:2]
    H_max = max(H0, H1)
    
    img0_pad = np.pad(img0, ((0, H_max - H0), (0, 0), (0, 0)), 'constant', constant_values=0)
    img1_pad = np.pad(img1, ((0, H_max - H1), (0, 0), (0, 0)), 'constant', constant_values=0)
    img_concat = np.concatenate((img0_pad, img1_pad), axis=1)
    
    num_matches = len(pts0)
    if num_matches == 0:
        print("  > 未找到匹配点。只保存拼接图像。")
        n_viz = 0
    else:
        # 随机采样
        idx = np.random.choice(num_matches, size=min(n_viz, num_matches), replace=False)
        viz_matches_im0 = pts0[idx]
        viz_matches_im1 = pts1[idx]
    
    plt.figure(figsize=(16, 8))
    plt.imshow(img_concat)
    cmap = plt.get_cmap('jet')
    
    for i in range(len(viz_matches_im0)):
        (x0, y0) = viz_matches_im0[i]
        (x1, y1) = viz_matches_im1[i]
        plt.plot([x0, x1 + W0], [y0, y1], '-+', color=cmap(i / (len(viz_matches_im0) + 1e-8)), scalex=False, scaley=False, markersize=5)
    
    plt.title(f"VGGT Matches (Found: {num_matches})")
    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    print(f"  > 可视化结果已保存到: {output_path}")
    plt.close()

# -------------------------------------------------------------------
# [ 用户配置区 ]
# -------------------------------------------------------------------
TASKS = [
    (
        "D:/project2/data/adv_nadir",  # 俯视图像
        [
            ("nadir1.png", "nadir2.png"),
            ("nadir2.png", "nadir3.png"),
            ("nadir3.png", "nadir4.png"),
        ],
        "D:/project2/adv_results_vggt_nadir"
    ),
    (
        "D:/project2/data/adv_oblique", # 斜视图像
        [
            ("oblique1.png", "oblique2.png"),
            ("oblique2.png", "oblique3.png"),
            ("oblique3.png", "oblique4.png"),
        ],
        "D:/project2/adv_results_vggt_oblique"
    )
]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

# -------------------------------------------------------------------
# [ 脚本主程序 ]
# -------------------------------------------------------------------
def main():
    print(f"--- 正在加载 VGGT 模型 (这可能需要几分钟) ---")
    print(f"--- 运行设备: {DEVICE} ---")
    
    # 1. 加载模型
    try:
        model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to(DEVICE)
    except Exception as e:
        print(f"错误: 加载模型失败。")
        print("这可能是网络问题（无法下载Hugging Face模型权重）。")
        print(f"Error details: {e}")
        return
        
    print("--- 模型加载成功 ---")
    
    # 2. 循环处理所有任务
    for input_dir, pairs_list, output_dir in TASKS:
        print(f"\n--- 正在处理任务: {os.path.basename(input_dir)} ---")
        os.makedirs(output_dir, exist_ok=True)
        
        for name1, name2 in pairs_list:
            pair_name = f"{name1.split('.')[0]}_{name2.split('.')[0]}"
            print(f"  > 正在匹配: {pair_name}")
            
            img_path1 = os.path.join(input_dir, name1)
            img_path2 = os.path.join(input_dir, name2)
            
            if not (os.path.exists(img_path1) and os.path.exists(img_path2)):
                print(f"    ! 警告: 找不到图像 {name1} 或 {name2}，跳过此对。")
                continue

            # 3. 加载图像
            try:
                img0_raw = Image.open(img_path1).convert('RGB')
                img1_raw = Image.open(img_path2).convert('RGB')
                
                image_paths = [img_path1, img_path2]
                inputs_tensor_cpu = load_and_preprocess_images(image_paths)
                inputs = inputs_tensor_cpu.to(DEVICE, DTYPE)
                
                # 步骤 3.5：创建查询点网格
                h, w = inputs.shape[-2:]
                grid_y, grid_x = torch.meshgrid(torch.linspace(0, h-1, steps=32), torch.linspace(0, w-1, steps=32), indexing='ij')
                query_points_cpu = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)
                query_points = query_points_cpu.unsqueeze(0).to(DEVICE, DTYPE)
                
            except Exception as e:
                print(f"    ! 警告: 加载或预处理图像失败，跳过此对。 Error: {e}")
                continue
            
            # 4. 运行推理
            with torch.no_grad():
                predictions = model(inputs, query_points=query_points)
            
            # 5. 提取匹配
            # --- [ 已修复 ] ---
            # predictions['track'] 形状是 [B, num_images, N, 2] -> [1, 2, 1024, 2]
            # predictions['vis'] 形状是 [B, num_images, N] -> [1, 2, 1024]
            
            # pts0 是图像0上的点 (我们也可以用 query_points_cpu.numpy())
            pts0 = predictions['track'][0, 0, :, :].cpu().numpy() 
            
            # pts1 是图像1上的跟踪点
            pts1 = predictions['track'][0, 1, :, :].cpu().numpy()
            
            # conf 是图像1上点的可见性/置信度
            conf = predictions['vis'][0, 1, :].cpu().numpy()
            # --- [ 修复结束 ] ---
            
            min_conf_threshold = 0.5 
            valid_matches = conf > min_conf_threshold # 现在是 (1024,) > 0.5 -> (1024,)
            
            pts0_filtered = pts0[valid_matches] # (1024, 2)[(1024,)] -> (N_valid, 2)
            pts1_filtered = pts1[valid_matches] # (1024, 2)[(1024,)] -> (N_valid, 2)

            orig_w, orig_h = img0_raw.size
            h_scale, h_w = inputs.shape[-2:]
            
            # VGGT 在 [H, W] 坐标系上操作，我们需要缩放回原始 [orig_H, orig_W]
            h_scale, w_scale = orig_h / h, orig_w / w 
            
            # (注意: pts 是 [x, y] 格式)
            pts0_px = pts0_filtered * np.array([w_scale, h_scale])
            pts1_px = pts1_filtered * np.array([w_scale, h_scale])

            # 6. 保存结果
            output_path_png = os.path.join(output_dir, f"{pair_name}_matches.png")
            output_path_npz = os.path.join(output_dir, f"{pair_name}_matches.npz")
            
            np.savez(
                output_path_npz,
                matches0=pts0_px,
                matches1=pts1_px,
                confidence=conf[valid_matches]
            )
            
            # 7. 可视化并保存 .png
            try:
                plot_matches_simple(img0_raw, img1_raw, pts0_px, pts1_px, output_path_png)
            
            except Exception as e:
                 print(f"    ! 警告: 可视化失败。 Error: {e}")
                 if plt.gcf():
                     plt.close()

    print("\n--- 所有 VGGT 任务处理完毕 ---")

if __name__ == "__main__":
    main()