import platform
import copy
import math
import time
import json
import numpy as np
import cv2
import open3d as o3d
from scipy.spatial.transform import Rotation

# 自定义模块导入
from basic.cloudpoint_registration import *
from basic.posture_send import *
from basic.pose_estimate import *
from basic.yolo_segment import *
from basic.rgbd_classify import *
from basic.cost_time import *
from basic.AxisTransformLift import *
from basic.save_images import *

# 全局配置
np.set_printoptions(precision=6, suppress=True)

# 全局参数
TEST_WITHOUT_REDIS = True
VISUALIZATION      = True
O3D_VISUALIZATION  = False
USING_JBF          = False
TRACK_THRESH       = 0.4    # 跟踪阈值
FITNESS_THRESH     = 0.8    # 姿态估计阈值
RETAINED_FRAMES    = 10     # 保留的帧数
# 保存图片参数
SAVE_THRESH        = 0.5    # 移动距离阈值
SAVE_IMAGES        = False
SAVE_PATH          = "/home/mic-733ao/Documents/Data/AGI_Images"
SAVE_MAX_GROUPS    = 100000
SAVE_NUM_PER_GROUP = 100
   
# 全局目标
REAL_LOCS_DICT = {} # 全局跟踪的目标
REAL_LOCS_IND  = 0  # 全局目标索引计数器

# 全局相机内参
INTRINSICS = []
# 坐标系类型
AXIS_LEVEL_index_list = [
    AXIS_LEVEL.HEAD_CAM_AXIS, 
    AXIS_LEVEL.BODY_CAM_AXIS, 
    AXIS_LEVEL.FRONT_CAM_AXIS, 
    AXIS_LEVEL.BACK_CAM_AXIS, 
    AXIS_LEVEL.LEFT_CAM_AXIS, 
    AXIS_LEVEL.RIGHT_CAM_AXIS
]

# 显示地图参数
SHOW_LOCS_W = 700
SHOW_LOCS_H = 700
ARROW_LEN   = 30

# 初始化可视化支持
try:
    cv2.imshow("test", np.zeros((3, 3)))
    cv2.destroyAllWindows()
except:
    VISUALIZATION = False
    O3D_VISUALIZATION = False

def main():
    """主程序入口"""
    global SAVE_IMAGES
    # 初始化定时器
    timer = TimerManager()

    # 初始化图像保存器
    image_saver = ImageSaver(SAVE_MAX_GROUPS, SAVE_NUM_PER_GROUP, SAVE_PATH)

    # 初始化深度滤波JBF
    cuda_filter = None
    if USING_JBF:
        from basic import jbf_cuda_py
        cuda_filter = jbf_cuda_py.JointBilateralFilterCUDA(
            3, 5, 11
        )
    
    # 初始化模型和系统组件
    print("Initializing models...")
    seg_session = YOLO_Segment()
    cls_session = RGBD_Classify()
    pose_session = Pose_Estimation()

    # 初始化点云注册
    cloudpoint_registration = CloudpointRegistration()

    # 初始化姿态发送器
    posture_send = PostureSend()
    
    # 初始化坐标变换系统
    atfl = initialize_transformations()

    # 获得一个坐标轴, 原点是 [0,0,0]
    coordinate_frame = cloudpoint_registration.set_coordinate(np.array([0,0,0])) 
    
    # 加载目标点云
    target_pcd = load_target_point_clouds()
    
    # 定义抓取点
    point_left, point_right = define_grasp_points()
    
    # 初始化相机
    cameras, system_info = initialize_camera_system()
    for ins in INTRINSICS:
        print(ins)
    
    # 初始化假的RT矩阵
    RTs_camera_to_base_fake, RT_base_to_map_fake = fake_data()
        
    wait_camera_times = 10  # 相机启动等待时间
    save_once = False
    
    # 主循环
    while True:
        timer.start("main loop")
        # 获取并更新目标ID和车辆姿态信息
        target_box_id, vech_angle, vech_loc = get_posture_and_update_calib(posture_send, atfl)
        
        # 获取相机数据
        if system_info == 'windows':
            colors_dict, depths_dict = (
                cameras['colors'], 
                cameras['depths']
            )
        else:
            timer.start("get images")
            colors_dict, depths_dict = cameras.get_frames(show=False)
            timer.stop("get images")
            if wait_camera_times > 0:
                wait_camera_times -= 1 # 相机启动获得画面需要一点时间
                time.sleep(0.1)
                timer.stop("main loop")
                continue
            if len(depths_dict) < 3:
                timer.stop("main loop")
                continue
        
        # 保存图像数据
        if save_once:
            image_saver.save_image_once(colors_dict, depths_dict, INTRINSICS)
            save_once = False
        if SAVE_IMAGES:
            save_images(image_saver, vech_loc, colors_dict, depths_dict, timer, SAVE_THRESH)

        # 预处理图像数据
        colors, depths = preprocess_images(colors_dict, depths_dict, cuda_filter, timer)
        
        # 执行YOLO分割推理，并提取检测到的对象
        detected_objects = perform_yolo_and_postprocess(
            seg_session, pose_session, cloudpoint_registration, 
            atfl, colors, depths,  
            RTs_camera_to_base_fake, RT_base_to_map_fake,
            system_info, timer
        )
        
        # 跟踪对象
        track_objects(detected_objects, timer, TRACK_THRESH)
        
        if TEST_WITHOUT_REDIS:
            target_box_id = test_without_redis()
        # 判断目标是否存在
        if target_box_id not in REAL_LOCS_DICT.keys():
            # 如果目标不存在，则发送简单姿态估计
            send_simple_pose(posture_send, timer)
            # TODO 复制一个目标id, 用最近距离的目标
        elif REAL_LOCS_DICT[target_box_id]['camera_id'] in [0, 1]:
            # 如果目标存在，且在头胸相机中，则执行姿态估计
            posture_estimation(pose_session, cls_session, cloudpoint_registration, 
                               target_box_id, target_pcd, system_info, posture_send,
                               colors, point_left, point_right, coordinate_frame, timer)
      
        # 可视化地图
        if VISUALIZATION:
            visualize_map(int(SHOW_LOCS_W/2), int(SHOW_LOCS_H/2),  
                          vech_loc, vech_angle, timer)
        
        # 处理用户输入
        ch = cv2.waitKey(1) & 0xFF
        if ch in (27, 81, 113):  # ESC, Q, q退出
            break
        elif ch == ord('s'):
            print("Pressed s, start save images")
            save_once = True
        timer.stop("main loop")
        # timer.summary()

    if system_info != 'windows':
        cameras.destroy_cameras()
    cv2.destroyAllWindows()

    # 清理trt缓存, 否则程序退出会报错
    if hasattr(seg_session, 'trt_engine'):
        del seg_session.trt_engine
    if hasattr(cls_session, 'trt_engine'):
        del cls_session.trt_engine
    if hasattr(pose_session, 'trt_engine'):
        del pose_session.trt_engine


def initialize_camera_system():
    """初始化相机系统，返回相机对象和内参信息"""
    global INTRINSICS
    system_info = platform.system().lower()
    print(f"当前系统: {system_info}")
    
    if system_info != "windows":
        try:
            from basic.multi_camera import Cameras
            cameras = Cameras()
            if cameras.init_cameras():
                print("Camera system initialized successfully")
                intrinsic_dict = cameras.get_intrinsics()
                for _, intrinsic in intrinsic_dict.items():
                    INTRINSICS.append(intrinsic)
                return cameras, system_info
            else:
                print("Failed to initialize physical cameras")
                os._exit(0)
        except Exception as e:
            print(f"Error importing multi_camera module: {e}")
            os._exit(0)
    
    # 如果在Windows或物理相机初始化失败，使用假数据
    print("Using fake camera data")
    image = cv2.imread("resources/picture2/color_000064.png")
    depth = cv2.imread("resources/picture2/depth_000064.png", -1)
    intrinsic = {
        "cx": 318.7165222167969,
        "cy": 201.91709899902344,
        "fx": 390.5946044921875,
        "fy": 390.5946044921875
    }
    INTRINSICS = [copy.deepcopy(intrinsic) for _ in range(2)]
    
    return {
        'colors': {i: image for i in range(2)},
        'depths': {i: depth for i in range(2)}
    }, system_info

def initialize_transformations():
    """初始化坐标变换系统"""
    atfl = AxisTransformLift()
    
    # 设置前相机相对于车辆底盘的标定参数
    atfl.setFrontCam2VehicleCalib(Pose3D(0.3215, 0, 0.275, -90, 0, -90))
    
    # 设置底盘相机的标定参数
    # 250725标定结果
    atfl.setBackCam2FrontCamCalib(   #后相机相对于前相机
        Pose3D(0.146290,-0.024296,-0.772355,178.552510,1.710897,-179.855797)
    )
    atfl.setLeftCam2FrontCamCalib(   #左相机相对于前相机
        Pose3D(-0.207869,-0.055378,-0.396238,-158.175015,-88.309945,157.056365)
    )
    atfl.setRightCam2FrontCamCalib(   #右相机相对于前相机
        Pose3D(0.360792,-0.058508,-0.300245,108.894948,87.225010,108.781195)
    )

    # 设置多级坐标变换参数，前相机-腰部-胸部相机
    # 250627标定结果
    # atfl.setBodyCamWaistFrontCamCalib(
    #     Pose3D(0.152048, 0.006249, -0.834961, -89.593761, 1.224339, -90.022001),
    #     Pose3D(0.155194, 0.000000, 0.071213, -89.477214, -0.978883, -89.920517)
    # )
    # 250725标定结果
    atfl.setBodyCamWaistFrontCamCalib(
        Pose3D(0.136868, 0.032425, -0.838827, -90.325848, 0.919815, -92.016993),
        Pose3D(0.137314, 0.000000, 0.062411, -89.591603, -0.380569, -89.975917)
    )
    
    # 设置手臂基座坐标参数，胸部相机相对于左手手臂基座
    atfl.setBodyCam2LeftArmBaseCalib(
        Pose3D(0.303720, 0.00797, -0.28052, -89.1536, -0.802274, -94.1855)
    )
    # 胸部相机相对于右手手臂基座
    atfl.setBodyCam2RightArmBaseCalib(
        Pose3D(0.2979, 0.02368, -0.2746, -89.2253, 0.304938, -94.4154)
    )
    
    # 设置头部相关坐标参数，胸部相机-脖子-头部相机
    atfl.setHeadCamNeckBodyCamCalib(
        Pose3D(0.303720, 0.00797, -0.28052, -89.1536, -0.802274, -94.1855),
        Pose3D(0.365743, 0.009235, 0.2422, -90.3135, -0.389206, -122.633)
    )
    
    # 设置初始角度
    atfl.setHeadVar(0)  # 头部角度始终设置为0
    
    return atfl

def load_target_point_clouds():
    """加载并预处理目标点云数据"""
    target_pcd = {}
    # target_pcd[0] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    # target_pcd[1] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    # target_pcd[2] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    # target_pcd[3] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    # target_pcd[4] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    # target_pcd[5] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")

    target_pcd[0] = o3d.io.read_point_cloud("resources/model/paper_box.ply")
    target_pcd[1] = o3d.io.read_point_cloud("resources/model/paper_box.ply")
    target_pcd[2] = o3d.io.read_point_cloud("resources/model/paper_box.ply")
    target_pcd[3] = o3d.io.read_point_cloud("resources/model/paper_box.ply")
    target_pcd[4] = o3d.io.read_point_cloud("resources/model/paper_box.ply")
    target_pcd[5] = o3d.io.read_point_cloud("resources/model/paper_box.ply")

    # coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    # coordinate_frame1 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25, origin=[0.0, 0.225, 0.31])
    # coordinate_frame2 = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25, origin=[0.0, -0.225, 0.31])
    # o3d.visualization.draw_geometries([target_pcd[0], coordinate_frame, coordinate_frame1, coordinate_frame2])

    return target_pcd

def define_grasp_points():
    """定义抓取点位置"""
    # 左侧抓取点
    # point1 = np.array([0, 0.25, 0.085]).reshape(3,)
    point1 = np.array([0.0, 0.225, 0.31]).reshape(3,)
    special_points = [point1]
    special_points.append(point1 + np.array([0.1, 0, 0]))
    special_points.append(point1 + np.array([0, 0.1, 0]))
    special_points.append(point1 + np.array([0, 0, 0.1]))
    pointleft = np.array(special_points)
    
    # 右侧抓取点
    # point2 = np.array([0, -0.25, 0.085]).reshape(3,)
    point2 = np.array([0.0, -0.225, 0.31]).reshape(3,)
    special_points = [point2]
    special_points.append(point2 + np.array([0.1, 0, 0]))
    special_points.append(point2 + np.array([0, 0.1, 0]))
    special_points.append(point2 + np.array([0, 0, 0.1]))
    pointright = np.array(special_points)
    
    return pointleft, pointright

def fake_data():
    roll_t_xyz_fake = {
        0: [ [0, 90, 0], np.array([0.2, 0, 0]).reshape(-1, 1)],
        1: [ [0, 180, 0], np.array([0, 0, -0.2]).reshape(-1, 1)],
        2: [ [0, 270, 0], np.array([-0.2, 0, 0]).reshape(-1, 1)],
        3: [ [0, 0, 0], np.array([0, 0, 0.2]).reshape(-1, 1)],
        4: [ [0, 90, 30], np.array([0.1, 0.8, 0]).reshape(-1, 1)],
        5: [ [0, 90, 30], np.array([0.15, 1, 0]).reshape(-1, 1)],
    }

    RTs_camera_to_base_fake = {} # 假的 会被真的覆盖
    for idx, rt in roll_t_xyz_fake.items():
        # 1. 定义欧拉角（单位为度）
        euler_deg = rt[0]  # 旋转角度，单位为度
        # 2. 转换为旋转矩阵
        rot = Rotation.from_euler('xyz', euler_deg, degrees=True)
        R_mat = rot.as_matrix()  # 3x3
        # 3. 定义平移向量
        t_vec = rt[1]  # 3x1
        # 4. 构建 [R | t] 矩阵
        RT_3x4 = np.hstack((R_mat, t_vec))  # 3x4
        # 5. 扩展为 4x4 齐次变换矩阵
        RT_4x4 = np.vstack((RT_3x4, np.array([[0, 0, 0, 1]])))  # 4x4
        # print("RT matrix (4x4):\n", RT_4x4)
        RTs_camera_to_base_fake[idx] = RT_4x4
    
    RT_base_to_map_fake = np.array([[ 1.,   0.,   0.,   5. ], # 假的
                                [ 0.,   1.,   0.,   0. ],
                                [ 0.,   0.,   1.,   5. ],
                                [ 0.,   0.,   0.,   1. ]])
    
    return RTs_camera_to_base_fake, RT_base_to_map_fake


# while循环内部调用函数
def get_posture_and_update_calib(posture_send, atfl):
    """获取姿态和目标ID信息"""
    target_box_id = posture_send.get_target_id()
    RT_base_to_real, x, y, vech_angle = posture_send.get_base_rt()
    lift, body_angle, head_angle = posture_send.get_lift_angle()
    atfl.setVehiclePose(x, y, vech_angle)     # 车辆定位
    atfl.setWaistVar(lift, body_angle)        # 腰部升降
    atfl.setHeadVar(head_angle)               # 头部俯仰
    vech_loc = atfl.getRelativePose(AXIS_LEVEL.VEHICLE_AXIS, AXIS_LEVEL.MAP_AXIS)._pos.getArray() # 获取地盘相对于的地图的位姿
        
    return target_box_id, vech_angle, vech_loc

def preprocess_images(colors_dict, depths_dict, cuda_filter, timer):
    """预处理图像数据"""
    global SAVE_IMAGES
    timer.start("images list prepare")
    colors = []
    depths = []
    colors_guide = {}
    
    for idx, img in colors_dict.items():
        if idx < 2:
        # if idx > 1:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        colors.append(img)
        if USING_JBF:
            colors_guide[idx] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int32)
    
    if USING_JBF:
        save_image(colors_dict, depths_dict, timer, "ori")
        for idx, depth in depths_dict.items():
            depth_float = depth.astype(np.float32)
            depth = cuda_filter.filter(depth_float, colors_guide[idx]).astype(np.uint16)
            depths_dict[idx] = depth
        save_image(colors_dict, depths_dict, timer, "fil")

    for idx, depth in depths_dict.items():
        if idx < 2:  # 博升相机
            depths.append(depth / 8000.0)
        else:  # 其他相机
            depths.append(depth / 1000.0)    
    timer.stop("images list prepare")
    
    return colors, depths

def perform_yolo_and_postprocess(seg_session, pose_session, cloudpoint_registration, 
                                 atfl, colors, depths, 
                                 RTs_camera_to_base_fake, RT_base_to_map_fake,
                                 system_info, timer):
    """执行YOLO分割推理"""
    timer.start("yolo-seg inference")
    batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(colors, depths)
    timer.stop("yolo-seg inference")
    
    timer.start("seg result process")
    # 可视化并过滤特定类别
    for i in range(len(batchBoxes)):
        seg_session.visualize(colors[i], batchBoxes[i], batchScores[i], batchMasks[i],
                              batchLabels[i], VISUALIZATION, False, index=i)
        # 只保留第0类，即料箱
        if len(batchBoxes[i]) > 0:
            mask = (batchLabels[i] == 1)
            batchBoxes[i]   = batchBoxes[i][mask]
            batchMasks[i]   = batchMasks[i][mask]
            batchScores[i]  = batchScores[i][mask]
            batchLabels[i]  = batchLabels[i][mask]

        # 过滤掉位于图像边缘的目标
        filtered_boxes = []
        filtered_masks = []
        filtered_scores = []
        filtered_labels = []

        img_shape = colors[i].shape  # 当前图像的尺寸
        for j in range(len(batchBoxes[i])):
            if abs(batchBoxes[i][j][0] - batchBoxes[i][j][2]) <= 50: # TODO 过滤过窄的框
                continue
            filtered_boxes.append(batchBoxes[i][j])
            filtered_masks.append(batchMasks[i][j])
            filtered_scores.append(batchScores[i][j])
            filtered_labels.append(batchLabels[i][j])

        # 替换为过滤后的结果
        batchBoxes[i] = np.array(filtered_boxes)
        batchMasks[i] = np.array(filtered_masks)
        batchScores[i] = np.array(filtered_scores)
        batchLabels[i] = np.array(filtered_labels)

    kernel = np.ones((3, 3), np.uint8)
    objects = {}
    obj_ind = 0
    for i in range(len(batchMasks)):
        depth_img, img, intrinsic = depths[i], colors[i], INTRINSICS[i]
        
        for j in range(len(batchMasks[i])):
            mask = cv2.erode(batchMasks[i][j].astype(np.uint8), kernel, iterations=5)
            
            timer.start("center cloud point")
            # 裁剪感兴趣区域，用于分类
            x1, y1, x2, y2 = batchBoxes[i][j]
            crop_rgb = (img*(mask>0)[:, :, None])[y1:y2, x1:x2]
            crop_depth = (depth_img*(mask>0))[y1:y2, x1:x2]
            
            # 生成点云，用于位姿估计模型
            source_pcd, cloud_point_orign = cloudpoint_registration.depth_to_pointcloud(
                depth_img, intrinsic, mask=mask, need_points=True)
            if cloud_point_orign.shape[0] < 100:
                cp_t = timer.stop("center cloud point")
                continue
            source_pcd = source_pcd.voxel_down_sample(0.008)
            cloud_point = pose_session.preprocess(cloud_point_orign)
            
            # 计算中心点(粗略估计)
            x, y, z = cloudpoint_registration.get_cloud_points_center(cloud_point)
            cp_t = timer.stop("center cloud point")

            # timer.start("center depth point")
            # flag, center = cal_center_with_depth(mask, intrinsic, depth_img)
            # cd_t = timer.stop("center depth point")
            # print(f"center cloud point: {cp_t}s, [{x:.2f}, {y:.2f}, {z:.2f}],"
            #       f"bbox: [{x1}, {y1}, {x2}, {y2}]")
            # if flag:
            #     print(f"center depth point: {cd_t}s, [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}]")
            
            # 获取坐标变换
            p3d_vehicle = atfl.getRelativePose(AXIS_LEVEL_index_list[i], AXIS_LEVEL.VEHICLE_AXIS)
            p3d_map = atfl.getRelativePose(AXIS_LEVEL_index_list[i], AXIS_LEVEL.MAP_AXIS)
            RT_camera_to_vehicle = atfl.get_rt(p3d_vehicle)
            RT_camera_to_map = atfl.get_rt(p3d_map)
            
            # 转换坐标系到底盘和地图
            xyz_to_vehicle = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RT_camera_to_vehicle)
            xyz_to_map = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RT_camera_to_map)
            
            if system_info == "windows":
                xyz_to_vehicle = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RTs_camera_to_base_fake[i])
                xyz_to_map = cloudpoint_registration.transform_to_base(xyz_to_vehicle, RT_base_to_map_fake)
            
            # 存储对象信息，筛选比较近距离的目标
            if np.linalg.norm(xyz_to_vehicle) < 5: 
                objects[obj_ind] = {
                    'camera_id': i, 
                    'RT_camera_to_vehicle': RT_camera_to_vehicle, 
                    'RT_camera_to_map': RT_camera_to_map, 
                    'box_mask_id': j, 
                    "xyz_to_vehicle": xyz_to_vehicle, 
                    "xyz_to_map": xyz_to_map, 
                    "cloud_point": cloud_point, 
                    "source_pcd": source_pcd, 
                    "crop_rgb": crop_rgb, 
                    "crop_depth": crop_depth, 
                    "counts": RETAINED_FRAMES, 
                    "RT_box_to_camera": None, 
                    "category": None,
                    "RT_box_to_map": None,
                    "RT_box_to_vehicle": None,
                    "bbox": np.array([x1, y1, x2, y2], np.int32),
                    "Fitness": None
                }
                obj_ind += 1
                print(f"近目标 -> cam[{i}] 相机系 [{x:.3f}, {y:.3f}, {z:.3f}], 底盘系 {xyz_to_vehicle}, 地图系 {xyz_to_map}")
            else:
                print(f"远目标 -> cam[{i}] 相机系 [{x:.3f}, {y:.3f}, {z:.3f}], 底盘系 {xyz_to_vehicle}, 地图系 {xyz_to_map}")
    timer.stop("seg result process")

    return objects

def is_on_img_edge(bbox, img_shape, edge_threshold=0.04):
    """
    判断目标框是否位于图像边缘。
    
    参数:
        bbox (np.array or list): 目标框坐标 [x1, y1, x2, y2]
        img_shape (tuple): 图像尺寸 (height, width)
        edge_threshold (float): 边缘阈值

    返回:
        bool: 是否在边缘
    """
    x1, y1, x2, y2 = bbox
    h, w = img_shape[:2]

    return (
        x1 < edge_threshold * w or
        y1 < edge_threshold * h or
        x2 > w - edge_threshold * w or
        y2 > h - edge_threshold * h
    )

def cal_center_with_depth(mask, intrinsic, depth_img):
    """计算掩膜中点的加权中心"""
    # 加权中心（考虑深度值）
    coords = np.column_stack(np.where(mask > 0))
    if coords.shape[0] < 100:
        return False, None

    # 获取每个像素的 (u, v) 和深度值
    us = coords[:, 1]
    vs = coords[:, 0]
    ds = depth_img[vs, us]

    # 去除无效深度
    valid = (ds > 0) & (ds < 10000) 
    us = us[valid]
    vs = vs[valid]
    ds = ds[valid]

    if len(us) == 0:
        return False, None
     
    # 使用深度的倒数作为权重（近处点权重更大）
    weights = 1.0 / (ds + 1e-6)  # 加小值避免除零

    # 计算加权平均中心
    u = np.average(us, weights=weights)
    v = np.average(vs, weights=weights)
    d = np.mean(ds) #/ 1000.0

    # 转换为相机坐标
    scale = 1000.0 if d > 1000 else 1.0  # 根据实际情况调整
    d /= scale
    x = (u - intrinsic['cx']) * d / intrinsic['fx']
    y = (v - intrinsic['cy']) * d / intrinsic['fy']
    z = d
    # print("Depth stats - min:", np.min(ds), "max:", np.max(ds), "mean:", np.mean(ds))
    # print("Weighted center (u,v):", u, v)
    # print("Mean depth:", d)
    
    return True, [x, y, z]

def track_objects(new_objects, timer, thresh=0.4):
    """跟踪检测到的对象"""
    global REAL_LOCS_IND
    timer.start("track")
    # 当前帧，重合判断
    fidx = 0
    batch_point_len = len(new_objects.keys())
    while fidx < batch_point_len:
        if fidx not in new_objects.keys():
            fidx += 1
            continue
        sample = new_objects[fidx]
        for sidx in range(fidx+1, batch_point_len):
            if sidx not in new_objects.keys():
                continue
            second_sample = new_objects[sidx]
            if np.linalg.norm(second_sample['xyz_to_map'] - sample['xyz_to_map']) <= thresh:
                if sample['camera_id'] < second_sample['camera_id']:
                    new_objects.pop(sidx)
                else:
                    new_objects.pop(fidx)
        fidx += 1
    
    # 历史帧，重合判断, 用距离作为匹配, 0.4m
    if len(REAL_LOCS_DICT) > 0:
        for ridx, rsample in REAL_LOCS_DICT.items(): # 历史世界坐标的位置
            get_same_sample_flag = 0
            for fidx, fsample in new_objects.items(): # 当前帧中的box
                dis = np.linalg.norm(rsample['xyz_to_map'] - fsample['xyz_to_map'])
                # print(f"相对距离 {ridx}-{fidx} {dis}")
                if dis <= thresh: # 在世界坐标中位置一致, 同一个目标
                    get_same_sample_flag = 1
                    # if fsample[5].shape[0] > rsample[5].shape[0]: # 更新条件
                    if fsample['camera_id'] <= rsample['camera_id']: # 优先使用头部和腰部相机, 序列较小
                        REAL_LOCS_DICT[ridx] = copy.deepcopy(fsample)
                    # if fsample['camera_id'] == 1: # 优先使用腰部相机
                    #     REAL_LOCS_DICT[ridx] = copy.deepcopy(fsample)
                    new_objects.pop(fidx) # 已经跟踪到了, 删除掉
                    break
            if not get_same_sample_flag: # 如果没有匹配上, 说明可能当前位置上没有了, 计数减一, (需要考虑距离)
                REAL_LOCS_DICT[ridx]['counts'] -= 1 # 计数减一
        for fidx, fsample in new_objects.items(): # 当前帧中的剩余的box
            REAL_LOCS_DICT[REAL_LOCS_IND] = copy.deepcopy(fsample)
            REAL_LOCS_IND += 1
    else:
        for fidx, fsample in new_objects.items(): # 当前帧中的剩余的box
            REAL_LOCS_DICT[REAL_LOCS_IND] = copy.deepcopy(fsample)
            REAL_LOCS_IND += 1
    
    # 删除超时的残留目标
    for ridx in list(REAL_LOCS_DICT.keys()):
        if REAL_LOCS_DICT[ridx]['counts'] <= 0:
            REAL_LOCS_DICT.pop(ridx)
    timer.stop("track")

def test_without_redis():
    """测试，target_box_id为距离最近目标，无需使用Redis接收"""
    most_close = 100
    target_box_id = 0
    for idx, sample in REAL_LOCS_DICT.items():
        dis = np.linalg.norm(sample['xyz_to_vehicle'])
        if most_close > dis:
            most_close = dis
            target_box_id = idx
    if target_box_id in REAL_LOCS_DICT.keys():
        print(f"测试: target_box_id = {target_box_id}, 距离底盘: {most_close},"
            f"地图系: {REAL_LOCS_DICT[target_box_id]['xyz_to_map']}")
    return target_box_id

def send_simple_pose(posture_send, timer):
    """没有收到target_box_id，则发送所有检测到的简单位姿"""
    # print("\n--------target_box_id error 结果中没有目标id---------\n")
    timer.start("send redis")
    send_box_json = {}
    for idx, sample in REAL_LOCS_DICT.items():
        send_box_json[idx] = {
            "global_idx": idx, 
            "xyz_to_vehicle": sample['xyz_to_vehicle'][0].tolist(), 
            "xyz_to_map": sample['xyz_to_map'][0].tolist()
        } # id - 基于底座 - 基于世界坐标
    # redis发送位姿
    posture_send.send_posture(send_box_json)
    timer.stop("send redis")

def posture_estimation(pose_session, cls_session, cloudpoint_registration, 
                       target_box_id, target_pcd, system_info, posture_send,
                       colors, point_left, point_right, coordinate_frame, timer):
    """姿态估计"""
    current_object = REAL_LOCS_DICT[target_box_id]
            
    # 估计对象姿态
    timer.start("pose estimate")
    pose_Rt = pose_session.predict(current_object['cloud_point'])[0]
    # r = np.eye(3, 3)
    # pose_Rt[:3, :3] = r
    timer.stop("pose estimate")
    current_object['RT_box_to_camera'] = pose_Rt.tolist()
    
    pose_Rt_inv = np.linalg.inv(pose_Rt)

    # 对象分类
    try: 
        _, batchLabels = cls_session.predict(current_object['crop_rgb'], 
                                             current_object['crop_depth']) # 类别模型
        current_object['category'] = batchLabels[0]
        current_object['category'] = 2
    except:
        current_object['category'] = 0
    
    # 执行ICP配准
    if system_info == "windows":
        depth_show = copy.deepcopy(colors[current_object['camera_id']])
        source_pcd = copy.deepcopy(current_object['source_pcd'])
    else:
        depth_show = colors[current_object['camera_id']]
        source_pcd = current_object['source_pcd']
    target_idx = current_object['category']
    icp_Rt, Fitness, RMSE = cloudpoint_registration.registration(
        source_pcd, target_pcd[target_idx], pose_Rt_inv
    )
    print(f"Fitness: {Fitness}, RMSE: {RMSE}")
    icp_Rt_inv = np.linalg.inv(icp_Rt)
    
    # 更新姿态信息
    if Fitness > FITNESS_THRESH:
        current_object['RT_box_to_camera']  = icp_Rt_inv.tolist()
        current_object['RT_box_to_map']     = (current_object['RT_camera_to_map'] @ icp_Rt_inv).tolist()
        current_object['RT_box_to_vehicle'] = (current_object['RT_camera_to_vehicle'] @ icp_Rt_inv).tolist()
        current_object['Fitness'] = Fitness
    
    # 发送姿态信息
    timer.start("send redis")
    send_box_json = {}
    for idx, sample in REAL_LOCS_DICT.items():
        send_box_json[idx] = {
            "global_idx": idx, 
            "xyz_to_vehicle": sample['xyz_to_vehicle'][0].tolist(), 
            "xyz_to_map": sample['xyz_to_map'][0].tolist(), 
            "RT_box_to_camera": sample['RT_box_to_camera'],
            "category": sample['category'],
            "RT_box_to_map": sample['RT_box_to_map'],
            "RT_box_to_vehicle": sample['RT_box_to_vehicle'],
            "bbox": sample['bbox'].tolist(),
            "Fitness": sample['Fitness']
        } # id - 基于底座 - 基于世界坐标 - 基于底座RT - box类别
    # redis发送位姿
    posture_send.send_posture(send_box_json)
    timer.stop("send redis")
    # 可视化结果
    timer.start("visualize results")

    # o3d.visualization.draw_geometries([coordinate_frame, source_pcd, target_pcd[target_idx]])

    visualize_results(source_pcd, depth_show, pose_Rt_inv, icp_Rt, 
                      target_pcd[target_idx], coordinate_frame, cloudpoint_registration, 
                      point_left, point_right, current_object)
    timer.stop("visualize results")
    
def visualize_results(source_pcd, depth_show, pose_Rt_inv, icp_Rt, 
                      target_idx, coordinate_frame, cloudpoint_registration, 
                      point_left, point_right, current_object):
    """可视化结果"""
    if O3D_VISUALIZATION:
        source_pcd_show = copy.deepcopy(source_pcd)
        # 把点云投影回模板
        cloudpoint_registration.apply_RT(source_pcd_show, pose_Rt_inv) 
        cloudpoint_registration.show_pcd(
            [source_pcd_show, target_idx, coordinate_frame], 
            window_name="pose estimate"
        ).run()
        # 不要使用target转换进行可视化
        cloudpoint_registration.apply_RT(source_pcd, icp_Rt) 
        cloudpoint_registration.show_pcd(
            [source_pcd, target_idx, coordinate_frame], 
            window_name="source_pcd icp_RT"
        ).run()
            
    # 可视化抓取点
    if VISUALIZATION:
        T_inv = np.linalg.inv(icp_Rt) # target_pcd -> source_pcd 把抓取点投到目标位置
        pointright_trans = cloudpoint_registration.transform_to_base(point_right, T_inv)
        poinleft_trans = cloudpoint_registration.transform_to_base(point_left, T_inv)
        depth_right_points = cloudpoint_registration.pointcloud_to_depth(
            pointright_trans, INTRINSICS[current_object['camera_id']]
            )
        depth_left_points = cloudpoint_registration.pointcloud_to_depth(
            poinleft_trans, INTRINSICS[current_object['camera_id']]
            )

        # 在图像上绘制箭头和文本
        for i in range(1, depth_right_points.shape[0]):
            depth_show = cv2.arrowedLine(depth_show, depth_right_points[0], depth_right_points[i], 255, 1)
            if i == 1:
                depth_show = cv2.putText(depth_show, f"x", depth_right_points[i], 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            elif i == 2:
                depth_show = cv2.putText(depth_show, f"y", depth_right_points[i], 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            elif i == 3:
                depth_show = cv2.putText(depth_show, f"z", depth_right_points[i], 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        for i in range(1, depth_left_points.shape[0]):
            depth_show = cv2.arrowedLine(depth_show, depth_left_points[0], depth_left_points[i], 255, 1)
            if i == 1:
                depth_show = cv2.putText(depth_show, f"x", depth_left_points[i], 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            elif i == 2:
                depth_show = cv2.putText(depth_show, f"y", depth_left_points[i], 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            elif i == 3:
                depth_show = cv2.putText(depth_show, f"z", depth_left_points[i], 
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        bbox = current_object['bbox']
        center = (bbox[:2] + bbox[2:]) // 2
        cv2.putText(depth_show, f"cat:{current_object['category']}", center, 
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 255), 1)
        cv2.imshow("depth", depth_show)

def visualize_map(w, h, vech_loc, vech_angle, timer):
    """绘制地图"""
    timer.start("visualize map")
    ratio = 2 * w / 16
    show_locs = np.zeros((2 * w, 2 * h, 3), dtype=np.uint8)
    show_locs = cv2.line(show_locs, (0, h), (2*w, h), (50,50,50), thickness=3, lineType=cv2.LINE_4)
    show_locs = cv2.line(show_locs, (w, 0), (w, 2*h), (50,50,50), thickness=3, lineType=cv2.LINE_4)
    
    cx = int(w - ratio * vech_loc[1])
    cy = int(h - ratio * vech_loc[0])
    theta = np.deg2rad(vech_angle + 90)
    x1 = int(cx - (ARROW_LEN/2) * np.cos(theta))
    y1 = int(cy + (ARROW_LEN/2) * np.sin(theta))
    x2 = int(cx + (ARROW_LEN/2) * np.cos(theta))
    y2 = int(cy - (ARROW_LEN/2) * np.sin(theta))
    cv2.arrowedLine(show_locs, (x1, y1), (x2, y2), (50, 50, 205), thickness=2, tipLength=0.2)
    cv2.circle(show_locs, (cx, cy), 7, (85, 220, 105), 1)
    print(f"REAL LOC DICT.len: {len(REAL_LOCS_DICT)}")
    for _, box in REAL_LOCS_DICT.items():
        RT = box['RT_box_to_camera']
        RT_flag = 0
        if RT != None:
            RT_flag = 1
            RT = box['RT_camera_to_map'] @ RT
            # RT = box['RT_box_to_map']
            r = Rotation.from_matrix(np.array(RT)[:3, :3])
            euler_rad = r.as_euler('zyx', degrees=True)
        xyz = box['xyz_to_map'][0]
        cx = int(w - ratio * xyz[1])
        cy = int(h - ratio * xyz[0])
        if RT_flag:
            theta = np.deg2rad(euler_rad[0])
            x1 = int(cx - (ARROW_LEN/2) * np.cos(theta))
            y1 = int(cy + (ARROW_LEN/2) * np.sin(theta))
            x2 = int(cx + (ARROW_LEN/2) * np.cos(theta))
            y2 = int(cy - (ARROW_LEN/2) * np.sin(theta))
        cv2.circle(show_locs, (cx, cy), radius=10, color=(105, 155, 155), thickness=2)
        if RT_flag:
            cv2.line(show_locs, (x1, y1), (x2, y2), (105, 205, 105), 2)
        cv2.putText(show_locs, str(box['camera_id']), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (235, 205, 235), 1)
        # if box['camera_id'] == 0:
        #     cv2.circle(show_locs, (cx, cy), radius=10, color=(205, 205, 205), thickness=2)
        #     if RT_flag:
        #         # cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (205, 205, 205), 1)
        #         cv2.line(show_locs, (x1, y1), (x2, y2), (205, 205, 205), 2) # 50像素 = 1m
        # if box['camera_id'] == 1:
        #     cv2.circle(show_locs, (cx, cy), radius=10, color=(0, 205, 0), thickness=2)
        #     if RT_flag:
        #         # cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 205, 0), 1)
        #         cv2.line(show_locs, (x1, y1), (x2, y2), (0, 205, 0), 2) # 50像素 = 1m
        # if box['camera_id'] == 2:
        #     cv2.circle(show_locs, (cx, cy), radius=10, color=(0, 0, 205), thickness=3)
        #     if RT_flag:
        #         # cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 0, 205), 1)
        #         cv2.line(show_locs, (x1, y1), (x2, y2), (0, 0, 205), 2) # 50像素 = 1m
    cv2.imshow("show_locs", show_locs)
    timer.stop("visualize map")

def save_images(image_saver, vech_loc, colors, depths, timer, thresh=0.5):
    """机器人移动之后，保存图像"""
    timer.start("save images")
    global SAVE_IMAGES
    if not hasattr(save_images, "loc"):  # 获取初始位置
        save_images.loc = vech_loc
    dx = save_images.loc[0] - vech_loc[0]
    dy = save_images.loc[1] - vech_loc[1]
    distance = math.sqrt(dx**2 + dy**2)
    if distance >= thresh:
        save_images.loc = vech_loc
        if not image_saver.save_image_group(colors, depths, INTRINSICS):
            SAVE_IMAGES = False
    timer.stop("save images")

def save_image(colors, depths, timer, post=""):
    """保存数据"""
    timer.start("save images")
    if not os.path.exists(SAVE_PATH):
        os.makedirs(SAVE_PATH)
        print(f"创建保存路径: {SAVE_PATH}")

    # 保存彩色图和深度图
    if isinstance(colors, dict):
        for i in colors.keys():
            color_filename = os.path.join(SAVE_PATH, f"color_{i}{post}.png")
            depth_filename = os.path.join(SAVE_PATH, f"depth_{i}{post}.png")
            intrinsic_filename = os.path.join(SAVE_PATH, f"intrinsic_{i}{post}.json")

            cv2.imwrite(color_filename, colors[i])
            cv2.imwrite(depth_filename, depths[i])
            with open(intrinsic_filename, 'w') as f:
                json.dump(INTRINSICS[i], f, indent=4)
    else:
        for i, (color, depth, intrinsic) in enumerate(zip(colors, depths, INTRINSICS)):
            color_filename = os.path.join(SAVE_PATH, f"color_{i}{post}.png")
            depth_filename = os.path.join(SAVE_PATH, f"depth_{i}{post}.png")
            intrinsic_filename = os.path.join(SAVE_PATH, f"intrinsic_{i}{post}.json")

            # 保存彩色图像
            cv2.imwrite(color_filename, color)

            # 保存深度图像（深度图可能需要使用特殊的保存方法，例如使用16位PNG）
            if i < 2:  # 博升相机
                depth_16bit = np.uint16(depth * 8000.0)
            else:  # 其他相机
                depth_16bit = np.uint16(depth * 1000.0)
            # depth_16bit = np.uint16(depth * 256)  # 将深度值转换为16位格式
            cv2.imwrite(depth_filename, depth_16bit)

            # 保存相机内参
            with open(intrinsic_filename, 'w') as f:
                json.dump(intrinsic, f, indent=4)

    timer.stop("save images")
    print(f"成功保存图像和内参到路径: {SAVE_PATH}")

if __name__ == '__main__':
    main()