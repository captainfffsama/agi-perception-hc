import os
import cv2
import platform
import numpy as np
import onnxruntime
from typing import List, Tuple, Union
from collections import namedtuple
import open3d as o3d
from scipy.spatial.transform import Rotation

# from .control_word import ControlWord

try:
    from utils.trt_utils import TRTEngine
except:
    TRTEngine = None


Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))


class Pose_Estimation:
    def __init__(self, Controller=None):
        # print("这是Pose Estimate模块")

        resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
        onnx_path = os.path.join(resources_dir, "model/pose_test.onnx")

        # windows平台使用onnxruntime, jetson平台用tensorRT
        self.win_platform = platform.system().lower() == "windows"
        if self.win_platform:
            providers = onnxruntime.get_available_providers()
            # print(f"可用执行提供程序: {providers}")

            session_options = onnxruntime.SessionOptions()
            session_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            self.ort_session = onnxruntime.InferenceSession(onnx_path,
                                                            session_options=session_options,
                                                            # providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),])
                                                            providers=providers)
        else:
            engine_path = onnx_path.replace(".onnx", ".engine")
            image_dir = os.path.join(resources_dir, "int8_pics/")
            cache_file = os.path.join(resources_dir, "model/calibration.cache")
            input_shape = (1, 2000, 3)
            self.trt_engine = TRTEngine(onnx_path,          # onnx路径
                                        engine_path,        # engine路径
                                        True, False,        # 开启fp16, 关闭int8
                                        image_dir,          # 量化校准的数据集路径
                                        cache_file,         # 量化缓存路径
                                        input_shape,        # 图像尺寸
                                        False,              # 动态batch
                                        self.preprocess)    # 量化时处理数据的预处理函数
    
    def preprocess(self, 
                   points: np.ndarray, 
                   ) -> Tuple[np.ndarray, float]:
        """
        对输入图像进行预处理.

        Args:
            points (np.ndarray): 形状为(N, 3)的点云数据.
        Returns:
            points (np.ndarray): 形状为(2000, 3)的点云数据.
        """
        num_points = points.shape[0]
        if num_points > 2000:
            # 如果点云数量超过2000，随机采样2000个点
            indices = np.random.choice(num_points, 2000, replace=False)
            points = points[indices]
        elif num_points < 2000:
            # 如果点云数量少于2000，进行零填充
            padding = np.zeros((2000 - num_points, 3), dtype=points.dtype)
            points = np.vstack((points, padding))
        return points

    def predict(self, 
                points: Union[np.ndarray, List[np.ndarray]]
                ) -> Union[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        包含了预处理，前向和后处理的完整预测流程
        """
        # 预处理
        # points = self.preprocess(points)
        points = np.expand_dims(points, axis=0) if len(points.shape) == 2 else points

        # 推理
        if self.win_platform:
            input_name = self.ort_session.get_inputs()[0].name
            outputs = self.ort_session.run(None, {input_name: points})
        else:
            outputs = self.trt_engine.infer(points)
        
        # 后处理
        RT = self.post_process(outputs)
        return RT

    def post_process(self, 
                     outputs: Union[np.ndarray, List[np.ndarray]]):
        t = outputs[2]
        r1 = outputs[0]
        r2 = outputs[1]
        
        r1 = normalize(r1)
        r2 = normalize(r2)
        dot_product = np.sum(r1 * r2, axis=1, keepdims=True)  # (N, 1)
        r2_orthogonalized = normalize(r2 - dot_product * r1)
        r3 = np.cross(r1, r2_orthogonalized)
        R = np.stack([r1, r2, r3], axis=2)

        # # 正交化 r2（如果不确定 r1、r2 是否正交）
        # r2 = normalize(r2 - np.dot(r1, r2) * r1)
        # r3 = np.cross(r1, r2)
        # 构建旋转矩阵
        # R = np.stack([r1, r2, r3], axis=1)
        RT = np.eye(4, dtype=np.float32)
        RT = np.stack([RT] * r1.shape[0], axis=0)
        RT[:, :3, :3] = R
        RT[:, :3, 3] = t
        
        return RT
    
    def visualize(self, 
                  image: np.ndarray, 
                  boxes: np.ndarray, 
                  scores: np.ndarray, 
                  masks: np.ndarray, 
                  labels: np.ndarray, 
                  vis=False):
        """
        可视化

        Args:
            image (np.ndarray): onnxruntime或tensorRT的结果
            ori_size (List[Tuple[int]]): 图像的原始尺寸,顺序为(w,h)
            unpad_size (List[Tuple[int]]): 图像缩放后pad前的尺寸,顺序为(w,h)

        Returns:
            (Union[List[np.ndarray], List[np.ndarray], 
            List[np.ndarray], List[np.ndarray]]): 返回预测的boxes, scores, masks, labels
        """
        input_image_vis = image.copy()
        for box, mask in zip(boxes, masks):
            x1, y1, x2, y2 = box
            input_image_vis = cv2.rectangle(input_image_vis, (int(x1),int(y1)),(int(x2),int(y2)),(0, 128, 255), 1)
            input_image_vis[mask > 0] = input_image_vis[mask > 0] * 0.5 + np.array([[[0, 128, 255]]]) * 0.5
         
        if vis:
            cv2.imshow("results",input_image_vis)   
            cv2.waitKey(1)
            # cv2.destroyAllWindows()

        return input_image_vis

def normalize(v):
    """归一化向量，支持单个向量或批量向量"""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (norm + 1e-10)  # 添加小量防止除以零

# python -m basic.yolo_segment    
if __name__ == "__main__":

    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")
    R = np.array([
        [1, 0, 0], 
        [0, 0, -1], 
        [0, 1, 0]
        ])
    RT = np.eye(4, 4)
    RT[:3, :3] = R
    target_pcd.transform(RT)

    data = np.load("D:/workspace/datasets/pose/20250529134801.npz")
    data2 = np.load("D:/workspace/datasets/pose/20250529134707.npz")
    points = data['xyz'].astype(np.float32)  # 假设数据中有一个名为'points'的键
    points2 = data2['xyz'].astype(np.float32)  # 假设数据中有一个名为'points'的键
    labels = data['label']  # 假设数据中有一个名为'labels'的键
    labels2 = data2['label']  # 假设数据中有一个名为'labels'的键
    print(labels)
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(points)

    model = Pose_Estimation()
    
    points = model.preprocess(points)
    points2 = model.preprocess(points2)
    points = np.stack([points, points2], axis=0)  # 增加batchsize
    points = np.expand_dims(points, axis=0) if len(points.shape) == 2 else points
    RT = model.predict(points)
    print("RT:", RT)
    # RT_inv = np.linalg.inv(RT)

    # # 转换为欧拉角（单位：弧度），假设顺序为 'xyz'
    # euler_label = Rotation.from_matrix(labels[:3, :3]).as_euler('xyz', degrees=True)
    # print("euler_label 欧拉角 (X-Y-Z 顺序):", euler_label)
    # euler_predict = Rotation.from_matrix(RT[:3, :3]).as_euler('xyz', degrees=True)
    # print("euler_predict 欧拉角 (X-Y-Z 顺序):", euler_predict)

    # coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    #     size=0.5,  # 坐标轴大小
    #     origin=(0, 0, 0)  # 原点位置
    # )
    # # 可视化
    # target_pcd.transform(RT)
    # vis3 = o3d.visualization.Visualizer()
    # vis3.create_window(window_name="window_name", width=640, height=400, left=110, top=110)
    # vis3.add_geometry(target_pcd)
    # vis3.add_geometry(source_pcd)
    # vis3.add_geometry(coordinate_frame)
    # vis3.run()



    # if len(batchBoxes[0]) == 0:
    #     print("No object were detected!")
    # model.visualize(image, batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0], vis=True)

    # # 清理trt缓存, 否则程序退出会报错
    # if hasattr(model, 'trt_engine'):
    #     del model.trt_engine