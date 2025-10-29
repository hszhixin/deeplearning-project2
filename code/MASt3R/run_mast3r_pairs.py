import os
import numpy as np
import torch
import torchvision.transforms.functional
from matplotlib import pyplot as pl

# --- 检查 MASt3R 依赖 ---
try:
    from mast3r.model import AsymmetricMASt3R
    from mast3r.fast_nn import fast_reciprocal_NNs
    import mast3r.utils.path_to_dust3r # 这一行很重要，用来注册路径
    from dust3r.inference import inference
    from dust3r.utils.image import load_images
except ImportError as e:
    print("="*50)
    print("错误：无法导入 MASt3R 或 dust3r 模块。")
    print(f"ImportError: {e}")
    print("请确保你已经激活了 'mast3r' 环境，")
    print("并且已经按照 README 安装了所有依赖 (包括 dust3r 子模块)。")
    print("="*50)
    exit(1)

# -------------------------------------------------------------------
# [ 用户配置区 ] - 请检查以下内容
# -------------------------------------------------------------------

# 1. 定义你的任务
# 格式: (输入图像文件夹, 图像对列表, 输出结果文件夹)
TASKS = [
    (
        "D:/project2/data/adv_nadir",  # 俯视图像
        [
            ("nadir1.png", "nadir2.png"),
            ("nadir2.png", "nadir3.png"),
            ("nadir3.png", "nadir4.png"),
        ],
        "D:/project2/adv_results_mast3r_nadir"
    ),
    (
        "D:/project2/data/adv_oblique", # 斜视图像
        [
            ("oblique1.png", "oblique2.png"),
            ("oblique2.png", "oblique3.png"),
            ("oblique3.png", "oblique4.png"),
        ],
        "D:/project2/adv_results_mast3r_oblique"
    )
]

# 2. 定义模型
# 按照 README 示例，使用 Hugging Face 自动下载
# "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
MODEL_NAME = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"

# 3. 定义设备
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# -------------------------------------------------------------------
# [ 脚本主程序 ] - 你不需要修改以下内容
# -------------------------------------------------------------------

def plot_matches(img0, img1, matches_im0, matches_im1, output_path, n_viz=20):
    """
    根据 README 中的示例代码改编，用于可视化并保存匹配
    """
    
    # 转换图像用于可视化
    image_mean = torch.as_tensor([0.5, 0.5, 0.5], device='cpu').reshape(1, 3, 1, 1)
    image_std = torch.as_tensor([0.5, 0.5, 0.5], device='cpu').reshape(1, 3, 1, 1)
    
    viz_imgs = []
    for img_tensor in [img0, img1]:
        rgb_tensor = img_tensor.cpu() * image_std + image_mean
        viz_imgs.append(rgb_tensor.squeeze(0).permute(1, 2, 0).numpy())

    H0, W0, H1, W1 = *viz_imgs[0].shape[:2], *viz_imgs[1].shape[:2]
    img0_pad = np.pad(viz_imgs[0], ((0, max(H1 - H0, 0)), (0, 0), (0, 0)), 'constant', constant_values=0)
    img1_pad = np.pad(viz_imgs[1], ((0, max(H0 - H1, 0)), (0, 0), (0, 0)), 'constant', constant_values=0)
    img_concat = np.concatenate((img0_pad, img1_pad), axis=1)
    
    # 挑选 n_viz 个匹配点进行可视化
    num_matches = matches_im0.shape[0]
    if num_matches == 0:
        print("  > 未找到匹配点。只保存拼接图像。")
        n_viz = 0
    else:
        match_idx_to_viz = np.round(np.linspace(0, num_matches - 1, n_viz)).astype(int)
        viz_matches_im0 = matches_im0[match_idx_to_viz]
        viz_matches_im1 = matches_im1[match_idx_to_viz]
    
    pl.figure(figsize=(16, 8))
    pl.imshow(img_concat)
    cmap = pl.get_cmap('jet')
    
    for i in range(n_viz):
        (x0, y0), (x1, y1) = viz_matches_im0[i], viz_matches_im1[i]
        pl.plot([x0, x1 + W0], [y0, y1], '-+', color=cmap(i / (n_viz - 1 + 1e-8)), scalex=False, scaley=False)
    
    pl.title(f"MASt3R Matches (Found: {num_matches})")
    pl.axis('off')
    
    # 保存图像，而不是显示 (原代码是 pl.show())
    pl.savefig(output_path, bbox_inches='tight', dpi=150)
    print(f"  > 可视化结果已保存到: {output_path}")
    pl.close() # 关闭图像，释放内存

def main():
    print(f"--- 正在加载 MASt3R 模型: {MODEL_NAME} ---")
    print(f"--- 运行设备: {DEVICE} ---")
    
    # 1. 加载模型
    try:
        model = AsymmetricMASt3R.from_pretrained(MODEL_NAME).to(DEVICE)
    except Exception as e:
        print(f"错误: 加载模型失败。")
        print("这可能是网络问题（无法下载Hugging Face模型），或模型文件已损坏。")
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
                images = load_images([img_path1, img_path2], size=512)
            except Exception as e:
                print(f"    ! 警告: 加载图像失败，跳过此对。 Error: {e}")
                continue
            
            # 4. 运行推理
            output = inference([tuple(images)], model, DEVICE, batch_size=1, verbose=False)
            
            view1, pred1 = output['view1'], output['pred1']
            view2, pred2 = output['view2'], output['pred2']
            
            desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

            # 5. 查找 2D-2D 匹配
            matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                           device=DEVICE, dist='dot', block_size=2**13)
            
            # (README 中的过滤边缘点的代码)
            H0, W0 = view1['true_shape'][0]
            valid_matches_im0 = (matches_im0[:, 0] >= 3) & (matches_im0[:, 0] < int(W0) - 3) & (
                matches_im0[:, 1] >= 3) & (matches_im0[:, 1] < int(H0) - 3)
            H1, W1 = view2['true_shape'][0]
            valid_matches_im1 = (matches_im1[:, 0] >= 3) & (matches_im1[:, 0] < int(W1) - 3) & (
                matches_im1[:, 1] >= 3) & (matches_im1[:, 1] < int(H1) - 3)
            valid_matches = valid_matches_im0 & valid_matches_im1
            
            # --- [ 已修复 ] ---
            # 错误被修复：删除了 .cpu().numpy()，因为 matches_im0 已经是 NumPy 数组
            matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]
            # --- [ 修复结束 ] ---

            # 6. 保存结果
            output_path_png = os.path.join(output_dir, f"{pair_name}_matches.png")
            output_path_npz = os.path.join(output_dir, f"{pair_name}_matches.npz")
            
            np.savez(
                output_path_npz,
                matches0=matches_im0,
                matches1=matches_im1
            )
            
            # 7. 可视化并保存 .png
            plot_matches(view1['img'], view2['img'], matches_im0, matches_im1, output_path_png)

    print("\n--- 所有 MASt3R 任务处理完毕 ---")

if __name__ == "__main__":
    main()