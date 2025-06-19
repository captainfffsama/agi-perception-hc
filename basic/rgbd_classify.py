import os
import cv2
import torch
import platform
import numpy as np
import onnxruntime
from typing import List, Tuple, Union

# from .control_word import ControlWord

try:
    from utils.trt_utils import TRTEngine
except:
    TRTEngine = None


class ClsArgs:
    depth_norm = 20000
    input_shape = (128, 128)  # (h, w)


class RGBD_Classify:
    def __init__(self, Controller=None):
        print("这是RGBD_Classify模块")

        resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
        onnx_path = os.path.join(resources_dir, "model/rgbd_classify.onnx")

        # windows平台使用onnxruntime, jetson平台用tensorRT
        self.win_platform = platform.system().lower() == "windows"
        if self.win_platform:
            providers = onnxruntime.get_available_providers()
            print(f"可用执行提供程序: {providers}")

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
            input_shape = (1, 4) + ClsArgs.input_shape
            dynamic_batch = (1, 16, 32)
            self.trt_engine = TRTEngine(onnx_path,          # onnx路径
                                        engine_path,        # engine路径
                                        True, False,        # 开启fp16, 关闭int8
                                        image_dir,          # 量化校准的数据集路径
                                        cache_file,         # 量化缓存路径
                                        input_shape,        # 图像尺寸
                                        True,               # 开启动态batch
                                        dynamic_batch,      # 动态batch的min,opt,max设置
                                        self.preprocess)    # 量化时处理数据的预处理函数

        print("Warm up....")
        rbg_path = os.path.join(resources_dir, "picture/color.png")
        rgb = cv2.imread(rbg_path)

        depth_path = os.path.join(resources_dir, "picture/depth.png")
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        # crop
        xmin, ymin, xmax, ymax = 247, 157, 433, 311
        rbg = rgb[ymin:ymax, xmin:xmax]
        depth = depth[ymin:ymax, xmin:xmax]
        for _ in range(100):
            self.predict(rbg, depth)
        print("Finish!")
    
    def preprocess(self, 
                   img: np.ndarray, 
                   new_shape: Tuple[int, int],
                   norm: int,
                   interpolation: int
                   ) -> Tuple[np.ndarray, float]:
        """
        对输入图像进行预处理.

        Args:
            img (np.ndarray): 形状为(H, W, C)的输入图像.
            input_shape (Tuple[int, int]): 格式为(height, width)的预处理目标尺寸.
            norm (int): 归一化参数
            interpolation (int): 插值方式
        Returns:
            img (np.ndarray): 形状为(height, width, C)的缩放填充后的预处理图像.
        """
        shape = img.shape[:2]  # Current shape [height, width]

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # 只做下采样，不做上采样，最大倍率为1
        r = min(r, 1.0)

        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = (new_shape[1] - new_unpad[0]), (new_shape[0] - new_unpad[1])  # wh padding

        # Center pad
        dw /= 2  # divide padding into 2 sides
        dh /= 2

        if shape[::-1] != new_unpad:  # Resize if needed
            img = cv2.resize(img, new_unpad, interpolation=interpolation)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        # add batch dimension (N, H, W, C) for TFLite
        if len(img.shape) == 2:
            img = img[None, None]
        elif len(img.shape) == 3:
            img = img[None]  
            img = np.ascontiguousarray(np.transpose(img, (0, 3, 1, 2)))

        img = img.astype(np.float32)
        img = img / norm # Normalize to [0, 1]
        return img 

    def predict(self, 
                rgb: Union[np.ndarray, List[np.ndarray]],
                depth: Union[np.ndarray, List[np.ndarray]],
                ) -> Union[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        包含了预处理，前向和后处理的完整预测流程

        Args:
            rgb (Union[np.ndarray, List[np.ndarray]]): 单张RGB图片或图片列表
            depth (Union[np.ndarray, List[np.ndarray]]): 单张Depth图片或图片列表

        Returns:
            (Union[List[np.ndarray], List[np.ndarray]): 返回预测的labels, scores
        """
        # 预处理
        input_data = []
        if isinstance(rgb, list):
            for im, d in zip(rgb, depth):
                im = self.preprocess(im, ClsArgs.input_shape, 255, cv2.INTER_LINEAR)
                d = self.preprocess(d, ClsArgs.input_shape, ClsArgs.depth_norm, cv2.INTER_NEAREST)
                sample = np.concatenate([im, d], axis=1)
                input_data.append(sample)
        else:
            rgb = self.preprocess(rgb, ClsArgs.input_shape, 255, cv2.INTER_LINEAR)
            depth = self.preprocess(depth, ClsArgs.input_shape, ClsArgs.depth_norm, cv2.INTER_NEAREST)
            sample = np.concatenate([rgb, depth], axis=1)
            input_data.append(sample)

        # 推理
        input_data = np.concatenate(input_data, axis=0)
        if self.win_platform:
            input_name = self.ort_session.get_inputs()[0].name
            outputs = self.ort_session.run(None, {input_name: input_data})
        else:
            input_dict = {"images": input_data}
            outputs = self.trt_engine.infer(input_dict)
        
        # 后处理
        batchLabels, batchScores = self.post_process(outputs)
        return batchLabels, batchScores

    def post_process(self, 
                     outputs: Union[List[np.ndarray], List[torch.Tensor]]):
        """
        后处理

        Args:
            outputs (Union[List[np.ndarray], List[torch.Tensor]]): onnxruntime或tensorRT的结果

        Returns:
            (Union[List[np.ndarray], List[np.ndarray]): labels, scores
        """
        # 预测结果格式转换
        if isinstance(outputs[0], np.ndarray):
            allScores = np.max(outputs[0], axis=1)
            allLabels = np.argmax(outputs[0], axis=1)
        else:
            allScores, allLabels = torch.max(outputs[0], dim=-1)
            allScores = allScores.detach().cpu().numpy()
            allLabels = allLabels.detach().cpu().numpy()
        
        return allScores.tolist(), allLabels.tolist()



# python -m basic.rgbd_classify
if __name__ == "__main__":
    resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
    rbg_path = os.path.join(resources_dir, "picture/color.png")
    rgb = cv2.imread(rbg_path)

    depth_path = os.path.join(resources_dir, "picture/depth.png")
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    # crop
    xmin, ymin, xmax, ymax = 247, 157, 433, 311
    rbg = rgb[ymin:ymax, xmin:xmax]
    depth = depth[ymin:ymax, xmin:xmax]

    model = RGBD_Classify()
    batchScores, batchLabels = model.predict(rgb, depth)
    print("Categroies:", batchLabels)
    print("Scores:", batchScores)

    # 清理trt缓存, 否则程序退出会报错
    if hasattr(model, 'trt_engine'):
        del model.trt_engine