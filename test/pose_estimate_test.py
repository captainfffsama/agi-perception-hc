import os
import cv2
import platform
import numpy as np
import onnxruntime
from typing import List, Tuple, Union
from collections import namedtuple
import open3d as o3d
import time
from tqdm import tqdm
from scipy.spatial.transform import Rotation
import json

# from .control_word import ControlWord

# from utils.trt_utils import TRTEngine
try:
    from utils.trt_utils import TRTEngine
except:
    TRTEngine = None


Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))


class Pose_Estimation:
    def __init__(self, Controller=None):
        # print("这是Pose Estimate模块")

        resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
        onnx_path = os.path.join(resources_dir, "model/pose.onnx")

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
            input_shape = (1, 500, 3)
            dynamic_batch = (1, 2, 32)
            self.trt_engine = TRTEngine(onnx_path,          # onnx路径
                                        engine_path,        # engine路径
                                        True, False,        # 开启fp16, 关闭int8
                                        image_dir,          # 量化校准的数据集路径
                                        cache_file,         # 量化缓存路径
                                        input_shape,        # 图像尺寸
                                        True,               # 开启动态batch
                                        dynamic_batch,      # 动态batch的min,opt,max设置
                                        None)    # 量化时处理数据的预处理函数
    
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
        if num_points > 500:
            # 如果点云数量超过2000，随机采样2000个点
            indices = np.random.choice(num_points, 500, replace=False)
            points = points[indices]
        elif num_points < 500:
            # 如果点云数量少于2000，进行零填充
            padding = np.zeros((500 - num_points, 3), dtype=points.dtype)
            points = np.vstack((points, padding))
        return points

    def predict(self, 
                points: Union[np.ndarray, List[np.ndarray]],
                ) -> Union[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        包含了预处理，前向和后处理的完整预测流程
        """
        # 预处理
        # points = self.preprocess(points)
        points = np.expand_dims(points, axis=0) if len(points.shape) == 2 else points
        input_feed = {
                'points': points.astype(np.float32),
            }
        # 推理
        if self.win_platform:
            
            outputs = self.ort_session.run(None, input_feed)
        else:
            outputs = self.trt_engine.infer(input_feed)
        if self.win_platform:
            outputs = [output for output in outputs]
        else:
            outputs = [output.cpu() for output in outputs]
        # 后处理
        RT, cls_label = self.post_process(outputs)
        return RT

    def post_process(self, 
                     outputs: Union[np.ndarray, List[np.ndarray]]):
        
        if self.win_platform:
            cls_label = np.argmax(outputs[3], axis=1)
            r1 = outputs[0]
            r2 = outputs[1]
            t  = outputs[2]
        else:
            cls_label = np.argmax(outputs[0], axis=1)
            r1 = outputs[1]
            r2 = outputs[2]
            t  = outputs[3]
        
        r1 = normalize(r1)
        r2 = normalize(r2)
        dot_product = r1 * r2
        dot_product = dot_product.sum(axis=1, keepdims=True)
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
        # t = [[1,1,1]] * r1.shape[0]  # 假设平移向量为 [1, 1, 1]
        RT[:, :3, 3] = t
        
        return RT, cls_label
    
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


    root_dir = "D:/workspace/datasets/pose_npz/pose_613_npz"
    point_npz_list = []
    RT_npz_lost = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if "point_" in filename and filename.endswith(".npz"):
                point_npz_list.append(os.path.join(dirpath, filename))
                RT_npz_lost.append(os.path.join(dirpath, filename).replace('point_', 'RT_'))

    model = Pose_Estimation()
    result = {}
    iter_num = 0
    for point_npz, RT_npz in tqdm(list(zip(point_npz_list, RT_npz_lost))):
        # iter_num += 1
        # if iter_num > 10:
        #     break
        data = np.load(point_npz)
        point = data['xyz'] # shape: (N, 3)
        cls_label = data['cls'] # shape: (N,)
        data = np.load(RT_npz)
        tRT = data['RT']  # shape: (4, 4)
    
        point = model.preprocess(point).astype(np.float32)  # 转换为float32类型
        points = np.stack([point] * 1, axis=0)  # 增加batchsize

        RT = model.predict(points)
        # print("RT:", RT)

        # 转换为欧拉角（单位：弧度），假设顺序为 'xyz'
        euler_label = Rotation.from_matrix(tRT[:3, :3]).as_euler('xyz', degrees=True)
        # print("euler_tRT     欧拉角 (X-Y-Z 顺序):", euler_label)
        euler_predict = Rotation.from_matrix(RT[0][:3, :3]).as_euler('xyz', degrees=True)
        # print("euler_predict 欧拉角 (X-Y-Z 顺序):", euler_predict)
        
        # print("translation:         ", tRT[:3, 3])
        # print("translation_predict: ", RT[0][:3, 3])

        result[point_npz] = {"euler_label": euler_label.tolist(), "euler_predict": euler_predict.tolist(), "translation": tRT[:3, 3].tolist(), "translation_predict": RT[0][:3, 3].tolist()}

    # 写入 JSON 文件（带中文和缩进）
    with open('test/data.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    # 清理trt缓存, 否则程序退出会报错
    if hasattr(model, 'trt_engine'):
        del model.trt_engine
    # RT_inv = np.linalg.inv(RT)

    # print("translation:         ", tRT)
    # print("translation_predict: ", RT)
    # print("cls_label:           ", cls_label)

    # 转换为欧拉角（单位：弧度），假设顺序为 'xyz'
    # euler_label = Rotation.from_matrix(tRT[:3, :3]).as_euler('xyz', degrees=True)
    # print("euler_tRT     欧拉角 (X-Y-Z 顺序):", euler_label)
    # euler_predict = Rotation.from_matrix(RT[0][:3, :3]).as_euler('xyz', degrees=True)
    # print("euler_predict 欧拉角 (X-Y-Z 顺序):", euler_predict)
    
    # print("translation:         ", tRT[:3, 3])
    # print("translation_predict: ", RT[0][:3, 3])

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