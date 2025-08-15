import open3d as o3d
import numpy as np
import cv2
import time

colors = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 1, 0), (1, 0, 1)]


def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y

def box_iou(box1, box2, eps=1e-7):
    # https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py
    """
    Return intersection-over-union (Jaccard index) of boxes.

    Both sets of boxes are expected to be in (x1, y1, x2, y2) format.

    Arguments:
        box1 (Tensor[N, 4])
        box2 (Tensor[M, 4])

    Returns:
        iou (Tensor[N, M]): the NxM matrix containing the pairwise
            IoU values for every element in boxes1 and boxes2
    """
    # inter(N,M) = (rb(N,M,2) - lt(N,M,2)).clamp(0).prod(2)
    # 将box1扩展为(N,1,4)，box2扩展为(1,M,4)
    box1_expanded = np.expand_dims(box1, 1)
    box2_expanded = np.expand_dims(box2, 0)
    
    # 分割坐标
    a1, a2 = box1_expanded[..., :2], box1_expanded[..., 2:]
    b1, b2 = box2_expanded[..., :2], box2_expanded[..., 2:]
    
    # 计算交集
    inter = np.maximum(0, np.minimum(a2, b2) - np.maximum(a1, b1))
    inter = np.prod(inter, axis=2)

    # IoU = inter / (area1 + area2 - inter)
    area1 = np.prod(a2 - a1, axis=2)
    area2 = np.prod(b2 - b1, axis=2)
    return inter / (area1 + area2 - inter + eps)

def non_max_suppression(
    prediction,
    conf_thres=0.25,
    iou_thres=0.45,
    classes=None,
    agnostic=False,
    multi_label=False,
    labels=(),
    max_det=300,
    nm=32,  # number of masks
):
    """
    Non-Maximum Suppression (NMS) on inference results to reject overlapping detections.

    Returns:
         list of detections, on (n,6) tensor per image [xyxy, conf, cls]
    """
    # Checks
    assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
    assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
    if isinstance(prediction, (list, tuple)):  # YOLOv5 model in validation model, output = (inference_out, loss_out)
        prediction = prediction[0]  # select only inference output

    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - nm - 5  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.5 + 0.05 * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    mi = 5 + nc  # mask start index
    output = [np.zeros((0, 6 + nm))] * bs
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints
        # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x[xc[xi]]  # confidence

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box/Mask
        box = xywh2xyxy(x[:, :4])  # center_x, center_y, width, height) to (x1, y1, x2, y2)
        mask = x[:, mi:]  # zero columns if no masks

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 5:mi] > conf_thres).nonzero(as_tuple=False).T
            x = np.concatenate((box[i], x[i, 5 + j, None], j[:, None].astype(np.float32), mask[i]), axis=1)
        else:  # best class only
            j = np.argmax(x[:, 5:mi], axis=1)
            conf = np.max(x[:, 5:mi], axis=1)
            j = j.reshape(-1, 1)
            conf = conf.reshape(-1, 1)
        
            # 将 j 转换为浮点类型
            j_float = j.astype(np.float32)
            x = np.concatenate((box, conf, j_float, mask), axis=1)
            # 过滤置信度大于阈值的检测结果
            x = x[conf.reshape(-1) > conf_thres]

        # Filter by class
        if classes is not None:
            x = x[(x[:, 5:6] == np.array(classes)).any(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
            
        # 根据 x 的类型选择不同的排序方法
        x = x[np.argsort(-x[:, 4])[:max_nms]]  # sort by confidence and remove excess boxes

        # Batched NMS
        
        # 对于 NumPy 数组，我们需要实现一个简单的 NMS
        # 这里使用一个简化的实现，实际应用中可能需要更复杂的 NMS 算法
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        
        # 简化的 NMS 实现
        indices = np.argsort(-scores)  # 按置信度降序排序
        keep = []
        
        while indices.size > 0:
            # 保留置信度最高的框
            current = indices[0]
            keep.append(current)
            
            if indices.size == 1:
                break
                
            # 计算当前框与其他框的 IoU
            current_box = boxes[current]
            other_boxes = boxes[indices[1:]]
            
            # 计算 IoU
            x1 = np.maximum(current_box[0], other_boxes[:, 0])
            y1 = np.maximum(current_box[1], other_boxes[:, 1])
            x2 = np.minimum(current_box[2], other_boxes[:, 2])
            y2 = np.minimum(current_box[3], other_boxes[:, 3])
            
            w = np.maximum(0, x2 - x1)
            h = np.maximum(0, y2 - y1)
            inter = w * h
            
            current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
            other_areas = (other_boxes[:, 2] - other_boxes[:, 0]) * (other_boxes[:, 3] - other_boxes[:, 1])
            
            iou = inter / (current_area + other_areas - inter + 1e-7)
            
            # 保留 IoU 小于阈值的框
            indices = indices[1:][iou <= iou_thres]
            
        i = np.array(keep)[:max_det]  # 限制检测数量

        output[xi] = x[i]
        if (time.time() - t) > time_limit:
            print(f"WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded")
            break  # time limit exceeded

    return output

def crop_mask(masks, boxes):
    """
    "Crop" predicted masks by zeroing out everything not in the predicted bbox.
    Vectorized version using NumPy.
    
    参数:
        masks: shape [n, h, w] 的掩码数组
        boxes: shape [n, 4] 的边界框数组，格式为 [x1, y1, x2, y2]
    
    返回:
        裁剪后的掩码数组
    """
    n, h, w = masks.shape
    
    # 将boxes分割为x1, y1, x2, y2
    x1 = boxes[:, 0:1]  # shape [n, 1]
    y1 = boxes[:, 1:2]  # shape [n, 1]
    x2 = boxes[:, 2:3]  # shape [n, 1]
    y2 = boxes[:, 3:4]  # shape [n, 1]
    
    # 创建行和列索引
    r = np.arange(w).reshape(1, 1, -1)  # shape [1, 1, w]
    c = np.arange(h).reshape(1, -1, 1)  # shape [1, h, 1]
    
    # 广播计算
    x1_broadcast = np.broadcast_to(x1, (n, h, w))
    y1_broadcast = np.broadcast_to(y1, (n, h, w))
    x2_broadcast = np.broadcast_to(x2, (n, h, w))
    y2_broadcast = np.broadcast_to(y2, (n, h, w))
    r_broadcast = np.broadcast_to(r, (n, h, w))
    c_broadcast = np.broadcast_to(c, (n, h, w))
    
    # 计算掩码
    mask = ((r_broadcast >= x1_broadcast) & (r_broadcast < x2_broadcast) & 
            (c_broadcast >= y1_broadcast) & (c_broadcast < y2_broadcast))
    
    return masks * mask

def smooth_mask(mask, kernel_size=5, sigma=1.0):
    """
    对mask进行平滑处理，减少锯齿状噪声
    
    参数:
        mask: 二值mask图像
        kernel_size: 高斯核大小
        sigma: 高斯核标准差
    
    返回:
        平滑后的mask
    """
    # 将mask转换为浮点型
    mask_float = mask.astype(np.float32)
    
    # 应用高斯模糊
    mask_blurred = cv2.GaussianBlur(mask_float, (kernel_size, kernel_size), sigma)
    
    # 应用双边滤波，保留边缘的同时减少噪声
    mask_bilateral = cv2.bilateralFilter(mask_blurred, 9, 75, 75)
    
    # 应用形态学操作
    kernel = np.ones((3, 3), np.uint8)
    mask_morph = cv2.morphologyEx(mask_bilateral, cv2.MORPH_CLOSE, kernel)
    mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_OPEN, kernel)
    
    # 二值化回mask
    _, mask_smoothed = cv2.threshold(mask_morph, 0.5, 1.0, cv2.THRESH_BINARY)
    
    return mask_smoothed.astype(np.bool_)

def process_mask(protos, masks_in, bboxes, shape, out_shape, upsample=False):
    """
    Crop before upsample.
    proto_out: [mask_dim, mask_h, mask_w]
    out_masks: [n, mask_dim], n is number of masks after nms
    bboxes: [n, 4], n is number of masks after nms
    shape:input_image_size, (h, w).
    out_shape: output image size, (h, w)

    return: h, w, n
    """
    c, mh, mw = protos.shape  # CHW
    ih, iw = shape
    oh, ow = out_shape
    protos = protos.reshape(c, -1)
    # 使用1/(1+exp(-x))替代np.sigmoid
    masks = (1 / (1 + np.exp(-(masks_in @ protos)))).reshape(-1, mh, mw)  # CHW

    downsampled_bboxes = bboxes.copy()
    downsampled_bboxes[:, 0] *= mw / iw
    downsampled_bboxes[:, 2] *= mw / iw
    downsampled_bboxes[:, 3] *= mh / ih
    downsampled_bboxes[:, 1] *= mh / ih

    masks = crop_mask(masks, downsampled_bboxes)  # CHW
    
    # 将1*48*80的mask上采样到指定的shape尺寸
    if upsample:
        # 确保masks是3D数组
        if masks.ndim == 3:
            masks = np.squeeze(masks, axis=0)
        
        # 上采样
        masks = cv2.resize(masks, (ow, oh), interpolation=cv2.INTER_LINEAR)
        
        # 对mask进行平滑处理，减少锯齿状噪声
        masks = smooth_mask(masks)
    
    return masks > 0.5

def show_pcd(pcds, window_name="Point Cloud", width=640, height=480, left=640, top=0, size=5, timeout=None):
    vis3 = o3d.visualization.Visualizer()
    vis3.create_window(window_name=window_name, width=width, height=height, left=left, top=top)
    opt = vis3.get_render_option()
    opt.point_size = size
    if isinstance(pcds, list):
        for i, pcd in enumerate(pcds):
            if i < 2:
                vis3.add_geometry(pcd.paint_uniform_color(colors[i]))
            else:
                vis3.add_geometry(pcd)
    else:
        vis3.add_geometry(pcds)
    
    if timeout is not None:
        # 创建一个线程来等待超时
        def close_window():
            time.sleep(timeout)
            vis3.close()
        
        import threading
        thread = threading.Thread(target=close_window)
        thread.daemon = True
        thread.start()
    
    return vis3

# ========== 生成点云 ==========
def depth_to_pointcloud(depth, fx, fy, cx, cy, mask=None):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    valid = (z > 0) if mask is None else (z > 0) & (mask > 0)
    points = np.stack((x[valid], y[valid], z[valid]), axis=-1)
    return points

def pointcloud_to_depth(points, fx, fy, cx, cy):
    """
    将点云坐标转换为深度图坐标
    
    参数:
        points: 点云坐标，可以是numpy数组或Open3D的PointCloud对象
        fx, fy: 相机焦距
        cx, cy: 相机主点坐标
    
    返回:
        numpy.ndarray: 深度图坐标，形状为(N, 3)，每行为(depth, u, v)
    """
    # 如果输入是Open3D的PointCloud对象，转换为numpy数组
    if isinstance(points, o3d.geometry.PointCloud):
        points = np.asarray(points.points)
    
    # 获取点云坐标
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    # 计算深度图坐标
    u = (x * fx / z) + cx
    v = (y * fy / z) + cy
    
    # 组合深度和像素坐标
    depth_coords = np.column_stack((z, u, v))
    
    return depth_coords

# 预处理（可选但推荐）
def preprocess(pcd, voxel_size=0.01):
    # 如果输入是NumPy数组，转换为PointCloud对象
    if isinstance(pcd, np.ndarray):
        pcd_o3d = o3d.geometry.PointCloud()
        pcd_o3d.points = o3d.utility.Vector3dVector(pcd)
        pcd = pcd_o3d
    
    # 体素下采样
    pcd_down = pcd.voxel_down_sample(voxel_size)
    
    # 估计法向量
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
    
    return pcd_down

# 添加点云滤波处理
def filter_point_cloud(pcd, nb_neighbors=20, std_ratio=2.0):
    # # 1. 首先进行体素下采样，去除过于密集的点
    # pcd_down = pcd.voxel_down_sample(voxel_size=0.005)
    
    # 2. 统计滤波去除离群点（更严格的参数）
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    pcd_filtered = pcd.select_by_index(ind)
    
    # 3. 半径滤波去除边缘点
    cl, ind = pcd_filtered.remove_radius_outlier(nb_points=32, radius=0.05)
    pcd_filtered = pcd_filtered.select_by_index(ind)
    # 3. 半径滤波去除边缘点
    cl, ind = pcd_filtered.remove_radius_outlier(nb_points=32, radius=0.05)
    pcd_filtered = pcd_filtered.select_by_index(ind)
    
    # 4. 再次进行统计滤波，进一步去除离群点
    cl, ind = pcd_filtered.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    pcd_filtered = pcd_filtered.select_by_index(ind)
    
    return pcd_filtered

# 计算基于PCA的初始对齐
def compute_initial_alignment(source, target):
    # 计算重心
    source_center = source.get_center()
    target_center = target.get_center()
    
    # 计算协方差矩阵
    source_points = np.asarray(source.points)
    target_points = np.asarray(target.points)
    
    # 中心化点云
    source_centered = source_points - source_center
    target_centered = target_points - target_center
    
    # 计算协方差矩阵
    source_cov = np.dot(source_centered.T, source_centered)
    target_cov = np.dot(target_centered.T, target_centered)
    
    # 计算特征值和特征向量
    source_eigvals, source_eigvecs = np.linalg.eigh(source_cov)
    target_eigvals, target_eigvecs = np.linalg.eigh(target_cov)
    
    # 排序特征向量（按特征值降序）
    source_idx = source_eigvals.argsort()[::-1]
    target_idx = target_eigvals.argsort()[::-1]
    source_eigvecs = source_eigvecs[:, source_idx]
    target_eigvecs = target_eigvecs[:, target_idx]
    
    # 计算旋转矩阵
    R = np.dot(target_eigvecs, source_eigvecs.T)
    
    # 确保是正交矩阵
    U, S, Vh = np.linalg.svd(R)
    R = np.dot(U, Vh)
    
    # 创建变换矩阵
    transform = np.identity(4)
    transform[0:3, 0:3] = R
    transform[0:3, 3] = target_center - np.dot(R, source_center)
    
    return transform

def depth_normalization_show(depth_path):
    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    depth_raw = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.imshow('depth_raw', depth_raw)
    cv2.waitKey(0)

# def create_cuboid_with_surface_points(width=0.1, height=0.1, depth=0.1, density=10000):
#     """
#     创建一个以原点为中心的长方体点云
    
#     参数:
#         width: 宽度（米）
#         height: 高度（米）
#         depth: 深度（米）
#         density: 点密度（每平方米点数）
    
#     返回:
#         open3d.geometry.PointCloud: 长方体表面点云
#     """
#     # 计算表面积
#     surface_area = 2 * (width * height + width * depth + height * depth)
    
#     # 计算总点数
#     total_points = int(surface_area * density)
    
#     # 生成随机点
#     points = []
    
#     # 计算偏移量，使长方体以原点为中心
#     x_offset = -width/2
#     y_offset = -height/2
#     z_offset = -depth/2
    
#     # 前面和后面
#     for _ in range(int(total_points / 3)):
#         # 前面
#         x = np.random.uniform(x_offset, x_offset + width)
#         y = np.random.uniform(y_offset, y_offset + height)
#         z = z_offset
#         points.append([x, y, z])
        
#         # 后面
#         x = np.random.uniform(x_offset, x_offset + width)
#         y = np.random.uniform(y_offset, y_offset + height)
#         z = z_offset + depth
#         points.append([x, y, z])
    
#     # 左面和右面
#     for _ in range(int(total_points / 3)):
#         # 左面
#         x = x_offset
#         y = np.random.uniform(y_offset, y_offset + height)
#         z = np.random.uniform(z_offset, z_offset + depth)
#         points.append([x, y, z])
        
#         # 右面
#         x = x_offset + width
#         y = np.random.uniform(y_offset, y_offset + height)
#         z = np.random.uniform(z_offset, z_offset + depth)
#         points.append([x, y, z])
    
#     # 上面和下面
#     for _ in range(int(total_points / 3)):
#         # 下面
#         x = np.random.uniform(x_offset, x_offset + width)
#         y = y_offset
#         z = np.random.uniform(z_offset, z_offset + depth)
#         points.append([x, y, z])
        
#         # # 上面
#         # x = np.random.uniform(x_offset, x_offset + width)
#         # y = y_offset + height
#         # z = np.random.uniform(z_offset, z_offset + depth)
#         # points.append([x, y, z])
    
#     # 转换为numpy数组
#     points = np.array(points)
    
#     # 创建Open3D点云对象
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(points)
    
#     # 估计法向量
#     pcd.estimate_normals(
#         o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
    
#     return pcd
