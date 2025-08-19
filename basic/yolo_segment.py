import os
import cv2
import platform
import numpy as np
import onnxruntime
from typing import List, Tuple, Union
import time
from basic.cost_time import *
import torch
import torchvision.ops.boxes as box_ops

# from .control_word import ControlWord

try:
    from utils.trt_utils import TRTEngine
except:
    TRTEngine = None
# from utils.trt_utils import TRTEngine

class YoloArgs:
    iou_threshold = 0.45
    score_threshold = 0.25
    input_shape = (320, 512)  # (h, w)


class YOLO_Segment:
    def __init__(self, Controller=None):
        self.timer = TimerManager()
        print("这是YOLO_Segment模块")

        resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
        onnx_path = os.path.join(resources_dir, "model/yolo_seg.onnx")

        # windows平台使用onnxruntime, jetson平台用tensorRT
        print(f"当前平台: {platform.system().lower()}")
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
            input_shape = (1, 3) + YoloArgs.input_shape
            dynamic_batch = (1, 2, 8)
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
        dummy_rbg = cv2.imread(os.path.join(resources_dir, "picture/color.png"))
        dummy_depth = cv2.imread(os.path.join(resources_dir, "picture/depth.png"), -1)
        for _ in range(2):
            self.predict(dummy_rbg, dummy_depth)
        print("Finish!")
    
    def preprocess(self, 
                   img: np.ndarray, 
                   depth: np.ndarray = None, 
                   new_shape: Tuple[int, int] = YoloArgs.input_shape
                   ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        对输入图像进行预处理.

        Args:
            img (np.ndarray): 形状为(H, W, C)的输入RGB图像.
            depth (np.ndarray): 形状为(H, W)的输入深度图像.
            input_shape (Tuple[int, int]): 格式为(height, width)的预处理目标尺寸.
        Returns:
            img (np.ndarray): 形状为(1, C_out, height, width)的缩放填充后的预处理RGB图像或RGBD图像.
            ratio (float): 缩放尺寸.
        """
        shape = img.shape[:2]  # Current shape [height, width]

        # Scale ratio (new / old)
        ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # Compute padding
        new_unpad = int(round(shape[1] * ratio)), int(round(shape[0] * ratio))
        dw, dh = (new_shape[1] - new_unpad[0]), (new_shape[0] - new_unpad[1])  # wh padding

        if shape[::-1] != new_unpad:  # Resize if needed
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
            if depth is not None:
                depth = cv2.resize(depth, new_unpad, interpolation=cv2.INTER_NEAREST)
        top, bottom = 0, int(round(dh + 0.1))
        left, right = 0, int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if depth is not None:
            depth = cv2.copyMakeBorder(depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        img = img[None]  # BGR to RGB and add batch dimension (N, H, W, C) for TFLite
        img = np.ascontiguousarray(np.transpose(img, (0, 3, 1, 2)))
        img = img.astype(np.float32)
        img = img / 255 # Normalize to [0, 1]

        if depth is not None:
            depth = depth[None, None, :, :]
            depth = depth.astype(np.float32)
            depth = depth / 2.5 # 之前已经除以8000变成单位m了, 总共除以20000(经验值)
            img = np.concatenate([img, depth], axis=1)

        return img, ratio 

    def predict(self, 
                image: Union[np.ndarray, List[np.ndarray]],
                depth: Union[np.ndarray, List[np.ndarray]] = None,
                ) -> Union[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        包含了预处理，前向和后处理的完整预测流程

        Args:
            image (Union[np.ndarray, List[np.ndarray]]): 单张RGB图或RGB图列表
            depth (Union[np.ndarray, List[np.ndarray]]): 单张深度图或深度图列表
        
        Returns:
            (Union[List[np.ndarray], List[np.ndarray], 
            List[np.ndarray], List[np.ndarray]]): 返回预测的boxes, scores, masks, labels
        """
        # 判空
        if image is None or len(image) == 0:
            return [[]], [[]], [[]], [[]]

        if depth is None and len(image) > 1:
            depth = [None] * len(image)
        
        # 预处理
        input_data, ori_size, ratios = [], [], []
        none_idx = []
        if isinstance(image, list):
            for idx, im in enumerate(image):
                if im is None or im.shape[0] == 0:
                    none_idx.append(idx)
                    continue
                ori_h, ori_w = im.shape[:2]
                input_im, ratio = self.preprocess(im, depth[idx], YoloArgs.input_shape)
                input_data.append(input_im)
                ori_size.append((ori_w, ori_h))
                ratios.append(ratio)
        else:
            if image.shape[0] == 0:
                return [[]], [[]], [[]], [[]]
            ori_h, ori_w = image.shape[:2]
            input_im, ratio = self.preprocess(image, depth, YoloArgs.input_shape)
            input_data.append(input_im)
            ori_size.append((ori_w, ori_h))
            ratios.append(ratio)
        
        if len(input_data) == 0:
            return [[]], [[]], [[]], [[]]
        
        # 推理
        input_data = np.concatenate(input_data, axis=0)
        if self.win_platform:
            input_name = self.ort_session.get_inputs()[0].name
            outputs = self.ort_session.run(None, {input_name: input_data})
        else:
            input_dict = {"images": input_data}
            outputs = self.trt_engine.infer(input_dict)
        
        # 后处理
        batchBoxes, batchScores, batchMasks, batchLabels = self.post_process(outputs, ori_size, ratios)

        # 将None位置的结果设置为空
        for idx in none_idx:
            batchBoxes.insert(idx, [])
            batchScores.insert(idx, [])
            batchMasks.insert(idx, [])
            batchLabels.insert(idx, [])
        return batchBoxes, batchScores, batchMasks, batchLabels

    def numpy_nms(self, 
                  boxes: np.ndarray, 
                  scores: np.ndarray, 
                  masks: np.ndarray, 
                  labels: np.ndarray, 
                  iou_threshold: float=0.5, 
                  score_threshold: float=0.1, 
                  max_keep: int=100):
        """
        基于Numpy的NMS实现
        
        参数:
            boxes (np.ndarray): 边界框坐标，形状[N,4] (cx,cy,w,h)
            scores (np.ndarray): 置信度分数，形状[N]
            masks (np.ndarray): 实例分割掩码，形状[N,H,W]
            labels (np.ndarray): 类别标签，形状[N]
            iou_threshold (float): IoU阈值
            score_threshold (float): 分数阈值
            max_keep (int): 最大检测数量
        
        返回:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: 包含过滤后的boxes(x1,y1,x2,y2), 
            scores, labels, masks
        """
        # 如果没有矩形框，直接返回空列表
        if len(boxes) == 0:
            return [], [], [], []
            
        # 过滤置信度小于阈值的矩形框
        valid_indices = np.where(scores >= score_threshold)[0]
        # 如果没有有效的矩形框，直接返回空列表
        if len(valid_indices) == 0:
            return [], [], [], []
            
        boxes = boxes[valid_indices]
        scores = scores[valid_indices]
        labels = labels[valid_indices]
        masks = masks[valid_indices]
        
        # xywh => xyxy
        new_boxes = np.empty_like(boxes)
        xy = boxes[..., :2]  # centers
        wh = boxes[..., 2:] / 2  # half width-height
        new_boxes[..., :2] = xy - wh  # top left xy
        new_boxes[..., 2:] = xy + wh  # bottom right xy
        
        # 计算矩形框的面积
        areas = boxes[:, 2] * boxes[:, 3]
        # 按照置信度从高到低排序, 导出模型topK时已经排序,所以这里无需排序
        order = np.array(range(scores.shape[0]))

        if order.shape[0] == 1:
            keep = [0]
        else:
            keep = []
            while order.size > 0:
                # 选择置信度最高的矩形框
                i = order[0]
                keep.append(i)

                # 如果达到最大保留个数，直接退出
                if max_keep is not None and len(keep) >= max_keep:
                    break
                
                # 计算IoU
                xx1 = np.maximum(new_boxes[i, 0], new_boxes[order[1:], 0])
                yy1 = np.maximum(new_boxes[i, 1], new_boxes[order[1:], 1])
                xx2 = np.minimum(new_boxes[i, 2], new_boxes[order[1:], 2])
                yy2 = np.minimum(new_boxes[i, 3], new_boxes[order[1:], 3])

                w_inter = np.maximum(0.0, xx2 - xx1)
                h_inter = np.maximum(0.0, yy2 - yy1)
                inter = w_inter * h_inter
                iou = inter / (areas[i] + areas[order[1:]] - inter)

                # 移除IoU大于阈值的矩形框
                inds = np.where(iou <= iou_threshold)[0]
                order = order[inds + 1]

        return new_boxes[keep], scores[keep], masks[keep], labels[keep]

    def torch_nms(self,
                  boxes: torch.Tensor,
                  scores: torch.Tensor, 
                  masks: torch.Tensor, 
                  labels: torch.Tensor,
                  iou_threshold: float = 0.5,
                  score_threshold: float = 0.1,
                  max_keep: int = 300,
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        支持多属性(boxes, scores, masks, labels)的NMS实现
        
        参数:
            boxes (torch.Tensor): 边界框坐标，形状[N,4] (x1,y1,x2,y2)
            scores (torch.Tensor): 置信度分数，形状[N]
            masks (torch.Tensor): 实例分割掩码，形状[N,H,W]
            labels (torch.Tensor): 类别标签，形状[N]
            iou_threshold (float): IoU阈值
            score_threshold (float): 分数阈值
            max_keep (int): 最大检测数量
        
        返回:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: 包含过滤后的boxes, 
            scores, masks, labels
        """
        # 1. 根据分数阈值过滤
        keep = torch.where(scores > score_threshold)[0]
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]
        masks = masks[keep]
        
        if boxes.numel() == 0:
            return boxes, scores, masks, labels
        
        # xywh => xyxy
        new_boxes = torch.empty_like(boxes, dtype=torch.float32)  # faster than clone/copy
        xy = boxes[..., :2]  # centers
        wh = boxes[..., 2:] / 2  # half width-height
        new_boxes[..., :2] = xy - wh  # top left xy
        new_boxes[..., 2:] = xy + wh  # bottom right xy
        boxes = new_boxes
        
        # 2. 按分数降序排序, 因为导出时使用topk已经完成排序，所以这里可以直接省略
        
        # 3. 执行类别无关NMS
        self.timer.start("torch nms")
        keep = box_ops.nms(boxes, scores, iou_threshold)
        self.timer.stop("torch nms")
        # 4. 限制最大检测数量
        keep = keep[:max_keep]
        return boxes[keep], scores[keep], masks[keep], labels[keep]

    def mask_process(self, 
                    boxes: np.ndarray,
                    masks: np.ndarray):
        """
        掩码处理, 用水平框对掩码进行裁剪

        Args:
            boxes (np.ndarray): 水平框坐标
            masks (np.ndarray): 掩码头预测掩码

        Returns:
            masks (np.ndarray): 裁剪处理后的掩码
        """
        _, h, w = masks.shape
        x1, y1, x2, y2 = np.split(boxes[:, :, None], 4, 1)
        r = np.arange(w, dtype=x1.dtype)[None, None, :]
        c = np.arange(h, dtype=x1.dtype)[None, :, None]
        masks = masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))
        return masks


    def post_process(self, 
                     outputs: Union[List[np.ndarray], List[torch.Tensor]], 
                     ori_size: List[Tuple[int]], 
                     ratios: List[float]):
        """
        包含了坐标映射, NMS等过程的后处理

        Args:
            outputs (Union[List[np.ndarray], List[torch.Tensor]]): onnxruntime或tensorRT的结果
            ori_size (List[Tuple[int]]): 图像的原始尺寸,顺序为(w,h)
            ratios (List[float]): 图像缩放倍率

        Returns:
            (Union[List[np.ndarray], List[np.ndarray], 
            List[np.ndarray], List[np.ndarray]]): 返回预测的boxes, scores, masks, labels
        """
        batchBoxes, batchScores, batchMasks, batchLabels = [], [], [], []
        # 预测结果格式转换
        if isinstance(outputs[0], np.ndarray):
            allBoxes = np.transpose(outputs[0], (0, 2, 1))
            allScores = np.max(outputs[1], axis=1)
            allLabels = np.argmax(outputs[1], axis=1)
            allMcs = np.transpose(outputs[2], (0, 2, 1))
            allProtos = outputs[3]

            ratios_ = np.array(ratios) # (b, 2)
        else:
            allBoxes = outputs[0].permute(0, 2, 1)
            allScores, allLabels = torch.max(outputs[1].permute(0, 2, 1), dim=-1)
            allMcs =  outputs[2].permute(0, 2, 1)
            allProtos = outputs[3]

            ratios_ = torch.Tensor(ratios).to(allBoxes)

        # 缩放bboxes
        allBoxes[:, :, [0, 2]] /= ratios_[:,None,None]
        allBoxes[:, :, [1, 3]] /= ratios_[:,None,None]

        
        for boxes, scores, labels, mcs, proto, ori_sz, ratio in zip(allBoxes, allScores, allLabels, allMcs, allProtos, ori_size, ratios):
            if isinstance(boxes, np.ndarray):
                boxes, scores, mcs, labels = self.numpy_nms(boxes, scores, mcs, labels, YoloArgs.iou_threshold, YoloArgs.score_threshold)
                if len(boxes) > 0:
                    masks = np.einsum("ec, chw-> ehw", mcs, proto)
                    masks = 1 / (1 + np.exp(-masks)) # sigmoid()
            else:
                self.timer.start("yolo seg nms")
                boxes, scores, mcs, labels = self.torch_nms(boxes, scores, mcs, labels, YoloArgs.iou_threshold, YoloArgs.score_threshold)
                self.timer.stop("yolo seg nms")
                if len(boxes) > 0:
                    masks = torch.einsum("ec, chw-> ehw", mcs, proto).sigmoid()

                    # GPU to CPU
                    boxes = boxes.cpu().numpy()
                    scores = scores.cpu().numpy()
                    masks = masks.cpu().numpy()
                    labels = labels.cpu().numpy()
            
            if len(boxes) > 0:
                boxes = boxes.astype(np.int64)
                masks = [(cv2.resize(mask, 
                                     (0, 0), 
                                     fx=4/ratio, 
                                     fy=4/ratio, 
                                     interpolation=cv2.INTER_LINEAR)[:ori_sz[1], :ori_sz[0]]>0.5).astype(np.uint8) 
                        for mask in masks]
                masks = np.stack(masks, axis=0)

                # 用bbox裁剪掩码
                crop_masks = self.mask_process(boxes, masks)
            else:
                boxes = []
                scores = []
                labels = []
                crop_masks = []
   
            batchBoxes.append(boxes)
            batchScores.append(scores)
            batchLabels.append(labels)
            batchMasks.append(crop_masks)
        
        
        # self.timer.summary()
        return batchBoxes, batchScores, batchMasks, batchLabels
    
    def visualize(self, 
                  image: np.ndarray, 
                  boxes: np.ndarray, 
                  scores: np.ndarray, 
                  masks: np.ndarray, 
                  labels: np.ndarray, 
                  vis: bool=False,
                  cvtrgb: bool=False,
                  index: int=0):
        """
        可视化

        Args:
            image (np.ndarray): 原始图像
            boxes (np.ndarray): 预测框坐标结果
            scores (np.ndarray): 预测框分数结果
            masks (np.ndarray): 预测掩码结果
            labels (np.ndarray): 预测类别结果
            vis (bool): 是否展示可视化窗口
            cvtrgb (bool): 可视化时是否交换rgb通道
            index (int): 可视化时窗口索引

        Returns:
            input_image_vis (np.ndarray): 可视化图像
        """
        input_image_vis = image.copy()
        for box, mask, label, score in zip(boxes, masks, labels, scores):
            x1, y1, x2, y2 = box
            input_image_vis = cv2.rectangle(input_image_vis, (int(x1),int(y1)),(int(x2),int(y2)),(0, 128, 255), 1)
            input_image_vis[mask > 0] = input_image_vis[mask > 0] * 0.5 + np.array([[[0, 128, 255]]]) * 0.5
            center = (box[:2] + box[2:]) // 2
            input_image_vis = cv2.putText(input_image_vis, f"cat:{label}-{score:.2f}", center, 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (103, 203, 155), 2)
            
        if vis:
            if cvtrgb:
                input_image_vis = cv2.cvtColor(input_image_vis, cv2.COLOR_RGB2BGR)
            cv2.imshow(f"results_{index}",input_image_vis)   
            cv2.waitKey(1)

        return input_image_vis

# python -m basic.yolo_segment
if __name__ == "__main__":
    resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
    image_path = os.path.join(resources_dir, "picture/color.png")
    image = cv2.imread(image_path)
    cv2.imshow("image", image)

    depth_path = os.path.join(resources_dir, "picture/depth.png")
    depth = cv2.imread(depth_path, -1)
    cv2.imshow("depth", depth)

    model = YOLO_Segment()
    batchBoxes, batchScores, batchMasks, batchLabels = model.predict(
        [image, image, None, image, image, image],
        [depth, depth, None, depth, depth, depth])
    
    if len(batchBoxes[0]) == 0:
        print("No object were detected!")
    model.visualize(image, batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0], vis=True, cvtrgb=False)

    # 清理trt缓存, 否则程序退出会报错
    if hasattr(model, 'trt_engine'):
        del model.trt_engine
    
    cv2.waitKey(0)


    