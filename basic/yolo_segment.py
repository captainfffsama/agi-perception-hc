import os
import cv2
import platform
import numpy as np
import onnxruntime
from typing import List, Tuple, Union
from collections import namedtuple, OrderedDict

import torch
import torchvision.ops.boxes as box_ops

# from .control_word import ControlWord

try:
    from utils.trt_utils import TRTEngine
except:
    TRTEngine = None


class YoloArgs:
    iou_threshold = 0.45
    score_threshold = 0.25
    input_shape = (320, 512)  # (h, w)


Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))


class YOLO_Segment:
    def __init__(self, Controller=None):
        print("这是YOLO_Segment模块")

        resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
        onnx_path = os.path.join(resources_dir, "model/yolo_seg.onnx")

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
            input_shape = (5, 3) + YoloArgs.input_shape
            self.trt_engine = TRTEngine(onnx_path,          # onnx路径
                                        engine_path,        # engine路径
                                        False, True,        # 关闭fp16, 开启int8
                                        image_dir,          # 量化校准的数据集路径
                                        cache_file,         # 量化缓存路径
                                        input_shape,        # 图像尺寸
                                        True,               # 动态batch
                                        self.preprocess)    # 量化时处理数据的预处理函数
    
    def preprocess(self, 
                   img: np.ndarray, 
                   new_shape: Tuple[int, int]
                   ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        对输入图像进行预处理.

        Args:
            img (np.ndarray): 形状为(H, W, C)的输入图像.
            input_shape (Tuple[int, int]): 格式为(height, width)的预处理目标尺寸.
        Returns:
            img (np.ndarray): 形状为(height, width, C)的缩放填充后的预处理图像.
            new_unpad (Tuple[int, int]): 缩放后填充前的图像尺寸.
        """
        shape = img.shape[:2]  # Current shape [height, width]

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = (new_shape[1] - new_unpad[0]), (new_shape[0] - new_unpad[1])  # wh padding

        if shape[::-1] != new_unpad:  # Resize if needed
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = 0, int(round(dh + 0.1))
        left, right = 0, int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        img = img[None]  # BGR to RGB and add batch dimension (N, H, W, C) for TFLite
        img = np.ascontiguousarray(np.transpose(img, (0, 3, 1, 2)))
        img = img.astype(np.float32)
        img = img / 255 # Normalize to [0, 1]
        return img, new_unpad 

    def predict(self, 
                image: Union[np.ndarray, List[np.ndarray]]
                ) -> Union[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        包含了预处理，前向和后处理的完整预测流程

        Args:
            image (Union[np.ndarray, List[np.ndarray]]): 单张图片或图片列表
        
        Returns:
            (Union[List[np.ndarray], List[np.ndarray], 
            List[np.ndarray], List[np.ndarray]]): 返回预测的boxes, scores, masks, labels
        """
        # 预处理
        input_data, ori_size, unpad_size = [], [], []
        if isinstance(image, list):
            for im in image:
                ori_h, ori_w = im.shape[:2]
                input_im, unpad_sz = self.preprocess(im, YoloArgs.input_shape)
                input_data.append(input_im)
                ori_size.append((ori_w, ori_h))
                unpad_size.append(unpad_sz)
        else:
            ori_h, ori_w = image.shape[:2]
            input_im, unpad_sz = self.preprocess(image, YoloArgs.input_shape)
            input_data.append(input_im)
            ori_size.append((ori_w, ori_h))
            unpad_size.append(unpad_sz)

        # 推理
        if self.win_platform:
            input_data = np.concatenate(input_data, axis=0)
            input_name = self.ort_session.get_inputs()[0].name
            outputs = self.ort_session.run(None, {input_name: input_data})
        else:
            outputs = self.trt_engine.infer(input_data)
        
        # 后处理
        batchBoxes, batchScores, batchMasks, batchLabels = self.post_process(outputs, ori_size, unpad_size)
        return batchBoxes, batchScores, batchMasks, batchLabels

    def numpy_nms(self, 
                  boxes: np.ndarray, 
                  scores: np.ndarray, 
                  masks: np.ndarray, 
                  labels: np.ndarray, 
                  iou_threshold: float=0.5, 
                  score_threshold: float=0.2, 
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
                  score_threshold: float = 0.45,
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
        
        # 3. 执行NMS
        # 按类别分组NMS
        unique_labels = labels.unique()
        keep = torch.zeros((scores.shape[0]), dtype=torch.bool)
        
        for label in unique_labels:
            curr_mask = (labels == label)
            curr_boxes = boxes[curr_mask]
            curr_scores = scores[curr_mask]

            curr_keep = box_ops.nms(curr_boxes, curr_scores, iou_threshold)
            keep[curr_mask.nonzero()[curr_keep]] = True
        
        # 4. 限制最大检测数量
        if max_keep > 0 and keep.sum() > max_keep:
            keep = keep.nonzero()[:max_keep].squeeze(1)
        else:
            keep = keep.nonzero().squeeze(1)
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
            crop_masks (np.ndarray): 裁剪处理后的掩码
        """

        crop_masks = np.zeros_like(masks)
        for i, (box, mask) in enumerate(zip(boxes, masks)):
            x1,y1,x2,y2 = box
            crop_masks[i,y1:y2,x1:x2] = mask[y1:y2,x1:x2]
        return crop_masks

    def post_process(self, 
                     outputs: Union[List[np.ndarray], List[torch.Tensor]], 
                     ori_size: List[Tuple[int]], 
                     unpad_size: List[Tuple[int]]):
        """
        包含了坐标映射, NMS等过程的后处理

        Args:
            outputs (Union[List[np.ndarray], List[torch.Tensor]]): onnxruntime或tensorRT的结果
            ori_size (List[Tuple[int]]): 图像的原始尺寸,顺序为(w,h)
            unpad_size (List[Tuple[int]]): 图像缩放后pad前的尺寸,顺序为(w,h)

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
            allMasks = outputs[2]

            ori_size_ = np.array(ori_size)  # (b, 2)
            unpad_size_ = np.array(unpad_size) # (b, 2)
        else:
            allBoxes = outputs[0].permute(0, 2, 1)
            allScores, allLabels = torch.max(outputs[1].permute(0, 2, 1), dim=-1)
            allMasks =  outputs[2]

            ori_size_ = torch.Tensor(ori_size).to(allBoxes)
            unpad_size_ = torch.Tensor(unpad_size).to(allBoxes)

        # 预计算缩放因子
        scale_factors_w = (ori_size_[:, 0] / unpad_size_[:, 0]).reshape(-1, 1, 1)  # [batch, 1]
        scale_factors_h = (ori_size_[:, 1] / unpad_size_[:, 1]).reshape(-1, 1, 1)  # [batch, 1]

        # 缩放bboxes
        allBoxes[:, :, [0, 2]] *= scale_factors_w
        allBoxes[:, :, [1, 3]] *= scale_factors_h

        for boxes, scores, labels, masks, ori_sz, unpad_sz in zip(allBoxes, allScores, allLabels, allMasks, ori_size, unpad_size):
            if isinstance(boxes, np.ndarray):
                boxes, scores, masks, labels = self.numpy_nms(boxes, scores, masks, labels)
            else:
                boxes, scores, masks, labels = self.torch_nms(boxes, scores, masks, labels)
                # GPU to CPU
                boxes = boxes.cpu().numpy()
                scores = scores.cpu().numpy()
                masks = masks.cpu().numpy()
                labels = labels.cpu().numpy()
            
            if len(boxes) > 0:
                boxes = boxes.astype(np.int64)
                masks = [cv2.resize(mask, (YoloArgs.input_shape[1], YoloArgs.input_shape[0]), interpolation=cv2.INTER_LINEAR) for mask in masks]
                masks = [(cv2.resize(mask[:unpad_sz[1], :unpad_sz[0]], ori_sz, interpolation=cv2.INTER_LINEAR)>0.5).astype(np.uint8) for mask in masks]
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
        return batchBoxes, batchScores, batchMasks, batchLabels
    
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
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return input_image_vis

    
if __name__ == "__main__":
    resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
    image_path = os.path.join(resources_dir, "picture/color.png")
    image = cv2.imread(image_path)

    model = YOLO_Segment()
    batchBoxes, batchScores, batchMasks, batchLabels = model.predict(image)
    if len(batchBoxes[0]) == 0:
        print("No object were detected!")
    model.visualize(image, batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0], vis=True)

    # 清理trt缓存, 否则程序退出会报错
    if hasattr(model, 'trt_engine'):
        del model.trt_engine