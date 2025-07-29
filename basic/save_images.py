import os
import cv2
import time
import json
import numpy as np
from datetime import datetime

class ImageSaver:
    def __init__(self, max_total_groups, images_per_folder, save_path):
        self.max_total_groups = max_total_groups
        self.images_per_folder = images_per_folder
        self.save_path = save_path
        
        self.saved_groups = self.get_current_saved_groups()
        self.camera_folders = {}  # 保存各相机的最新文件夹状态
        
    def get_current_saved_groups(self):
        """初始化时获取已存储的图片组数"""
        if not os.path.exists(self.save_path):
            return 0
        
        total_groups = 0
        
        # 遍历所有相机文件夹
        for camera_folder in os.listdir(self.save_path):
            if not camera_folder.startswith("camera_"):
                continue
                
            camera_path = os.path.join(self.save_path, camera_folder)
            if not os.path.isdir(camera_path):
                continue
                
            # 遍历所有时间文件夹
            for time_folder in os.listdir(camera_path):
                time_path = os.path.join(camera_path, time_folder)
                if not os.path.isdir(time_path):
                    continue
                    
                # 计算该时间文件夹下的图片组数
                color_files = [f for f in os.listdir(time_path) if f.startswith("color_")]
                total_groups += len(color_files)
        
        return total_groups
    
    def prepare_save_path(self, cam_idx):
        """为指定相机准备保存路径"""
        # 相机根路径
        camera_path = os.path.join(self.save_path, f"camera_{cam_idx}")
        os.makedirs(camera_path, exist_ok=True)
        
        # 如果该相机还没有记录，或者当前文件夹是否已满，新建时间文件夹
        if cam_idx not in self.camera_folders or self.camera_folders[cam_idx]['count'] >= self.images_per_folder:
            # 创建新的时间文件夹
            time_folder = datetime.now().strftime("%y%m%d_%H%M%S")
            new_folder  = time_folder
            counter = 1
            while os.path.exists(os.path.join(camera_path, new_folder)):
                new_folder = f"{time_folder}_{counter}"
                counter += 1
                
            self.camera_folders[cam_idx] = {
                'folder': new_folder,
                'count': 0
            }
    
    def save_single_camera(self, cam_idx, color, depth, intrinsic, save_once=False):
        """保存单个相机的数据"""
        if save_once:
            img_num = cam_idx
            time_folder = "save_once_" + datetime.now().strftime("%y%m%d_%H%M%S")
            save_dir = os.path.join(self.save_path, time_folder)
            os.makedirs(save_dir, exist_ok=True)
        else:
            # 准备保存路径
            self.prepare_save_path(cam_idx)
            
            # 获取保存路径信息
            folder_info = self.camera_folders[cam_idx]
            time_folder = folder_info['folder']
            img_num = folder_info['count']
            
            # 完整路径
            save_dir = os.path.join(self.save_path, f"camera_{cam_idx}", time_folder)
            os.makedirs(save_dir, exist_ok=True)
            self.camera_folders[cam_idx]['count'] += 1
        
        # 保存图片
        color_filename = os.path.join(save_dir, f"color_{img_num:02d}.png")
        depth_filename = os.path.join(save_dir, f"depth_{img_num:02d}.png")
        
        cv2.imwrite(color_filename, color)
        cv2.imwrite(depth_filename, depth)
        
        # 保存相机内参（每个时间文件夹只需保存一次）
        if img_num == 0 or save_once:
            if save_once:
                intrinsic_file = os.path.join(save_dir, f"intrinsic_{img_num:02d}.json")
            else:
                intrinsic_file = os.path.join(save_dir, "intrinsic.json")
            with open(intrinsic_file, 'w') as f:
                json.dump(intrinsic, f, indent=4)
    
    def save_image_group(self, colors, depths, intrinsics):
        """保存一组相机数据"""
        if self.saved_groups >= self.max_total_groups:
            print(f"已达到最大存储限制{self.max_total_groups}组，不再保存")
            return False
        
        # 保存每个相机的数据
        self.save_image_once(colors, depths, intrinsics, False)
        
        # 更新总组数
        self.saved_groups += 1
        return True
    
    def save_image_once(self, colors, depths, intrinsics, save_once=True):
        """保存所有相机的一帧数据"""
        if isinstance(colors, dict):
            for key in sorted(colors.keys()):
                color = colors[key]
                if key < 2:
                    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                self.save_single_camera(key, color, depths[key], intrinsics[key], save_once)
        elif isinstance(colors, list):
            for cam_idx, (color, depth, intrinsic) in enumerate(zip(colors, depths, intrinsics)):
                self.save_single_camera(cam_idx, color, depth, intrinsic, save_once)

    
if __name__ == "__main__":
    color = np.zeros((480, 640, 3), dtype=np.uint8)
    color[:, :, 0] = 255
    depth = np.zeros((480, 640), dtype=np.uint16)
    for y in range(480):
        depth[y, :] = y / 480  # 0到1的渐变
    # colors = [color for _ in range(6)]
    # depths = [depth for _ in range(6)]
    colors = {}
    depths = {}
    for i in range(6):
        colors[i] = color
        depths[i] = depth

    intrinsic = {
        "fx": 550,
        "fy": 500,
        "cx": 320.0,
        "cy": 240.0,
        "distortion": [0.1, -0.2, 0.001, 0.002, 0.0]
    }
    intrinsics = [intrinsic for _ in range(6)]

    image_saver = ImageSaver(20, 10, "../output")
    image_saver.save_image_once(colors, depths, intrinsics)
    # 主循环
    while True:
        # 保存图像
        if not image_saver.save_image_group(colors, depths, intrinsics):
            break  # 达到存储上限
        time.sleep(0.5)