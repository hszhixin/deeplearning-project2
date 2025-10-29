import numpy as np
import os
from scipy.spatial.transform import Rotation as SciPyRotation

# -------------------------------------------------------------------
# [ 用户配置区 ] - 请修改以下内容
# -------------------------------------------------------------------

# 1. 填入你导出TXT文件的文件夹路径
#    (注意：路径中的 \ 必须写成 \\ 或者 /)
COLMAP_EXPORT_DIR = "D:/project2/data/my_dataset/colmap_export"

# 2. 填入你存放原始图像的文件夹路径
IMAGE_DIR = "D:/project2/data/my_dataset"

# 3. 填入你刚才生成的10个图像对列表
#    (格式: ["图像1.jpg", "图像2.jpg"])
IMAGE_PAIRS = [
    ["test1.jpg", "test2.jpg"],
    ["test5.jpg", "test6.jpg"],
    ["test10.jpg", "test11.jpg"],
    ["test18.jpg", "test19.jpg"],
    ["test1.jpg", "test3.jpg"],
    ["test7.jpg", "test9.jpg"],
    ["test13.jpg", "test15.jpg"],
    ["test1.jpg", "test5.jpg"],
    ["test6.jpg", "test12.jpg"],
    ["test1.jpg", "test8.jpg"]
]

# 4. 定义你希望保存的测试集文件名
OUTPUT_FILE_NAME = "my_ground_truth_test_set.npz"

# -------------------------------------------------------------------
# [ 脚本主程序 ] - 你不需要修改以下内容
# -------------------------------------------------------------------

def read_cameras_txt(path):
    """
    读取 cameras.txt, 返回一个字典 {camera_id: intrinsics_matrix}
    """
    cameras = {}
    with open(path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width, height = int(parts[2]), int(parts[3])
            
            # 我们假设相机模型是 SIMPLE_PINHOLE (f, cx, cy) 或 PINHOLE (fx, fy, cx, cy)
            if model == "SIMPLE_PINHOLE":
                f, cx, cy = float(parts[4]), float(parts[5]), float(parts[6])
                fx, fy = f, f
            elif model == "PINHOLE":
                fx, fy, cx, cy = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            
            # --- [ 新增代码块 ] ---
            # 添加对 SIMPLE_RADIAL 的支持 (f, cx, cy, k)
            # 我们只需要前三个参数 f, cx, cy
            elif model == "SIMPLE_RADIAL":
                f, cx, cy = float(parts[4]), float(parts[5]), float(parts[6])
                fx, fy = f, f
                # 第四个参数 parts[7] 是畸变参数k, 我们构建内参矩阵K时不需要它
            # --- [ 新增结束 ] ---
                
            else:
                print(f"警告: 不支持的相机模型 {model}，跳过 camera_id {camera_id}")
                continue
                
            # 构建内参矩阵 K
            K = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])
            cameras[camera_id] = K
    return cameras

def read_images_txt(path):
    """
    读取 images.txt, 返回一个字典 {image_name: (pose_matrix, camera_id)}
    """
    images = {}
    with open(path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            
            parts = line.split()
            image_id = int(parts[0])
            
            # COLMAP 使用 (QW, QX, QY, QZ) 格式的四元数
            qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            # COLMAP 使用 (TX, TY, TZ) 格式的平移
            tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            camera_id = int(parts[8])
            image_name = parts[9]
            
            # 将 (w, x, y, z) 格式的四元数转为旋转矩阵 R
            # 注意: SciPy 需要 (x, y, z, w) 格式
            R = SciPyRotation.from_quat([qx, qy, qz, qw]).as_matrix()
            
            # 平移向量 t
            t = np.array([tx, ty, tz])
            
            # COLMAP 存储的是从世界到相机的变换 (R, t)
            # 我们将其存为一个 4x4 的外参矩阵 T_world_to_cam
            T_world_to_cam = np.eye(4)
            T_world_to_cam[:3, :3] = R
            T_world_to_cam[:3, 3] = t
            
            images[image_name] = (T_world_to_cam, camera_id)

            # 跳过下一行的特征点 (如果存在)
            try:
                next(f)
            except StopIteration:
                break
            
    return images

def calculate_relative_pose(T_world_to_cam_i, T_world_to_cam_j):
    """
    计算从相机 i 到相机 j 的相对位姿 T_j_to_i
    T_j_to_i = T_world_to_j * inv(T_world_to_i)
    """
    T_cam_i_to_world = np.linalg.inv(T_world_to_cam_i)
    T_j_to_i = T_world_to_cam_j @ T_cam_i_to_world
    
    R_rel = T_j_to_i[:3, :3]
    t_rel = T_j_to_i[:3, 3]
    
    return R_rel, t_rel

def main():
    print(f"正在从 {COLMAP_EXPORT_DIR} 读取 COLMAP txt 文件...")
    cameras_path = os.path.join(COLMAP_EXPORT_DIR, "cameras.txt")
    images_path = os.path.join(COLMAP_EXPORT_DIR, "images.txt")
    
    if not (os.path.exists(cameras_path) and os.path.exists(images_path)):
        print(f"错误: 在 {COLMAP_EXPORT_DIR} 中未找到 cameras.txt 或 images.txt。")
        print("请确保你已在COLMAP中 'File -> Export model as...' 并选择了 TXT 格式。")
        return

    cameras = read_cameras_txt(cameras_path)
    images = read_images_txt(images_path)
    
    print(f"找到了 {len(cameras)} 个相机和 {len(images)} 张图像的位姿。")

    # 准备用于保存的数据列表
    test_data = {
        'pairs': [],
        'K_i': [],
        'K_j': [],
        'R_rel': [],
        't_rel': []
    }

    print("正在为你的10个图像对计算相对位姿...")
    for pair in IMAGE_PAIRS:
        name_i, name_j = pair[0], pair[1]
        
        if name_i not in images:
            print(f"警告: 在 images.txt 中找不到图像 {name_i} 的位姿，跳过此对。")
            continue
        if name_j not in images:
            print(f"警告: 在 images.txt 中找不到图像 {name_j} 的位姿，跳过此对。")
            continue
            
        T_world_to_cam_i, cam_id_i = images[name_i]
        T_world_to_cam_j, cam_id_j = images[name_j]
        
        if cam_id_i not in cameras:
            print(f"警告: 找不到相机ID {cam_id_i} (来自图像 {name_i}) 的内参，跳过此对。")
            continue
        if cam_id_j not in cameras:
            print(f"警告: 找不到相机ID {cam_id_j} (来自图像 {name_j}) 的内参，跳过此对。")
            continue
            
        K_i = cameras[cam_id_i]
        K_j = cameras[cam_id_j]
        
        R_rel, t_rel = calculate_relative_pose(T_world_to_cam_i, T_world_to_cam_j)
        
        # 将数据添加到列表中
        # 我们存储图像的完整路径，以便 SuperGlue 后面能找到它们
        path_i = os.path.join(IMAGE_DIR, name_i)
        path_j = os.path.join(IMAGE_DIR, name_j)
        
        test_data['pairs'].append(np.array([path_i, path_j]))
        test_data['K_i'].append(K_i)
        test_data['K_j'].append(K_j)
        test_data['R_rel'].append(R_rel)
        test_data['t_rel'].append(t_rel)

    # 检查是否成功处理了任何图像对
    if not test_data['pairs']:
        print("错误：未能成功处理任何图像对。请检查你的配置。")
        return

    # 将所有数据保存到一个 .npz 文件中
    # SuperGlue 的加载脚本通常喜欢这种格式
    output_path = os.path.join("D:/project2", OUTPUT_FILE_NAME)
    
    # 转换列表为 NumPy 数组以便保存
    np.savez(
        output_path,
        image_pairs=np.array(test_data['pairs']),
        intrinsics_cam_i=np.array(test_data['K_i']),
        intrinsics_cam_j=np.array(test_data['K_j']),
        relative_pose_R=np.array(test_data['R_rel']),
        relative_pose_t=np.array(test_data['t_rel'])
    )
    
    print("\n--- 成功! ---")
    print(f"已成功处理 {len(test_data['pairs'])} / {len(IMAGE_PAIRS)} 个图像对。")
    print(f"你的测试集文件已保存到: {output_path}")

if __name__ == "__main__":
    main()