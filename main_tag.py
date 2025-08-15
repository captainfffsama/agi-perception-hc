# 流程测试
import platform
import copy
import math
import platform
# from basic.berxel_video import *
import open3d as o3d
import numpy as np
from basic.cloudpoint_registration import *
from basic.posture_send import *
from basic.pose_estimate import *
from basic.yolo_segment import *
from basic.rgbd_classify import *
from basic.cost_time import *
from basic.AxisTransformLift import *
from scipy.spatial.transform import Rotation
from pupil_apriltags import Detector

np.set_printoptions(precision=6, suppress=True)

save_pictures = False
visualization = True
o3d_visualization = True

try:
    cv2.imshow("test", np.zeros((3, 3)))
    cv2.destroyAllWindows()
except:
    visualization = False
    o3d_visualization = False
    save_pictures = True
    save_time_gap = time.time()

def draw_tag(color_image_copy, tag):
    
    cv2.circle(color_image_copy, tuple(tag.corners[0].astype(int)), 4, (255, 0, 0), 2)   #blue
    cv2.circle(color_image_copy, tuple(tag.corners[1].astype(int)), 4, (0, 255, 0), 2)   #green
    cv2.circle(color_image_copy, tuple(tag.corners[2].astype(int)), 4, (0, 0, 255), 2)   #red
    cv2.putText(color_image_copy, str(tag.tag_id), (int(tag.center[0]), int(tag.center[1])),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    
def draw_coordinate(color_image_copy, uv_s):
    for i in range(1, uv_s.shape[0]):
        if i == 1:
            color_image_copy = cv2.arrowedLine(color_image_copy, uv_s[0], uv_s[i], (0, 0, 255), 3)
            color_image_copy = cv2.putText(color_image_copy, f"x", uv_s[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        elif i == 2:
            color_image_copy = cv2.arrowedLine(color_image_copy, uv_s[0], uv_s[i], (0, 255, 0), 3)
            color_image_copy = cv2.putText(color_image_copy, f"y", uv_s[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        elif i == 3:
            color_image_copy = cv2.arrowedLine(color_image_copy, uv_s[0], uv_s[i], (255, 0, 0), 3)
            color_image_copy = cv2.putText(color_image_copy, f"z", uv_s[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

if __name__ == '__main__':

    timer = TimerManager()

    # 初始化推理model
    seg_session = YOLO_Segment()

    cls_session = RGBD_Classify()

    pose_session = Pose_Estimation()

    # 初始化点云注册
    cloudpoint_registration = CloudpointRegistration()

    # 初始化姿态发送
    posture_send = PostureSend()
    
    # 初始化机器人上所有相机坐标
    atfl = AxisTransformLift()
    atfl.setFrontCam2VehicleCalib(Pose3D(0.3215,0,0.275,-90,0,-90))   #前相机相对于车底盘
    #atfl.setBackCam2FrontCamCalib(Pose3D(11,0,0,0,0,0))   #后相机相对于前相机
    #atfl.setLeftCam2FrontCamCalib(Pose3D(12,0,0,0,0,0))   #左相机相对于前相机
    #atfl.setRightCam2FrontCamCalib(Pose3D(13,0,0,0,0,0))   #右相机相对于前相机
    atfl.setBodyCamWaistFrontCamCalib(Pose3D(0.152048, 0.006249, -0.834961, -89.593761, 1.224339, -90.022001),Pose3D(0.155194, 0.000000, 0.071213, -89.477214, -0.978883, -89.920517))#前相机-腰部-胸部相机标定结果
    atfl.setBodyCam2LeftArmBaseCalib(Pose3D(0.303720, 0.00797, -0.28052,-89.1536, -0.802274, -94.1855))           #胸部相机相对于左手手臂基座
    atfl.setBodyCam2RightArmBaseCalib(Pose3D(0.2979, 0.02368, -0.2746,-89.2253, 0.304938, -94.4154))           #胸部相机相对于右手手臂基座
    atfl.setHeadCamNeckBodyCamCalib(Pose3D(0.303720, 0.00797, -0.28052,-89.1536, -0.802274, -94.1855), Pose3D(0.365743, 0.009235, 0.2422,-90.3135, -0.389206, -122.633))      #胸部相机-脖子-头部相机标定结果
    atfl.setHeadVar(0)
    # 这份标定值就这么用，头部的角度始终设置为0    setHeadVar(0)

    AXIS_LEVEL_index_list = [AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.BODY_CAM_AXIS, AXIS_LEVEL.FRONT_CAM_AXIS, AXIS_LEVEL.BACK_CAM_AXIS, AXIS_LEVEL.LEFT_CAM_AXIS, AXIS_LEVEL.RIGHT_CAM_AXIS]
    # AXIS_LEVEL_index_list = [AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS]

    system_info = platform.system().lower()
    print(f"当前系统: {system_info}")

    coordinate_frame = cloudpoint_registration.set_coordinate(np.array([0,0,0])) # 获得一个坐标轴, 原点是 [0,0,0]
    box_size = "355-355-410" # 原箱尺寸，单位mm
    y_length, x_length, z_length = [float(num)/1000 for num in box_size.split('-')]
    target_pcd = cloudpoint_registration.create_cuboid_with_surface_points(x_length=x_length, y_length=y_length, z_length=z_length, density=10000)
    tag_size = 0.12
    tag_3d = np.array([ # 原点是tag中心点
        [-tag_size/2, -tag_size/2, 0],
        [tag_size/2, -tag_size/2, 0],
        [tag_size/2, tag_size/2, 0],
        [-tag_size/2, tag_size/2, 0]
    ])
    at_detector = Detector(families='tag16h5', nthreads=1, quad_decimate=1.0, quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25, debug=0)
    t_local = np.array([0,0,-z_length]).reshape(3, 1)

    # 用于可视化的原点坐标系
    point_center = [0,0,0]
    special_points = [point_center]
    special_points.append(point_center + np.array([0.2, 0, 0]))
    special_points.append(point_center + np.array([0, 0.2, 0]))
    special_points.append(point_center + np.array([0, 0, 0.2]))
    pointright = np.array(special_points) # 需要显示的坐标系

    pcd_point_center = o3d.geometry.PointCloud()
    pcd_point_center.points = o3d.utility.Vector3dVector(np.asarray(special_points))

    cameras_init_success = 0
    if system_info != "windows":
        from basic.multi_camera import *
        
        cameras = Cameras() # 获得相机数据
        if cameras.init_cameras():
            print("camera init success")
            cameras_init_success = 1
        else:
            print("camera init falid")
            os._exit(0)
        # 获取相机内参
        intrinsic_dict = cameras.get_intrinsics()

    if system_info == "windows" or not cameras_init_success: # 初始化错误, 用假数据
        image = cv2.imread("resources/pose_tag/color_000001.png")
        depth = cv2.imread("resources/pose_tag/depth_000001.png", -1)
        fx = 389.1874084472656
        fy = 389.1874084472656
        cx = 318.0937805175781
        cy = 200.7767181396484
        intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
        # imgs_dict =     {0: image, 1: image, 2: image, 3: image, 4: image, 5: image}
        # depths_dict =   {0: depth, 1: depth, 2: depth, 3: depth, 4: depth, 5: depth}
        # intrinsic_dict = {0: intrinsic, 1: intrinsic, 2: intrinsic, 3: intrinsic, 4: intrinsic, 5: intrinsic}
        imgs_dict =     {0: image}
        depths_dict =   {0: depth}
        intrinsic_dict = {0: intrinsic}

    # 相机内参
    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float64)
    dist = np.zeros((5, 1))  # 如果无畸变，也可以置为0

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
    wait_camera_times = 10 # 相机一开始没有数据

    real_locs_dict = {}
    real_loc_index = 0
    kernel = np.ones((3, 3), np.uint8)

    while True:
        # 这里要获取逻辑模块发过来的目标ID, 如果有的话, 并且三种数据要要尽可能同步
        target_box_id = posture_send.get_target_id()
        RT_base_to_real, x, y, vech_angle = posture_send.get_base_rt()
        lift, body_angle, head_angle = posture_send.get_lift_angle()
        atfl.setVehiclePose(x, y, vech_angle) # 车定位
        atfl.setWaistVar(lift, body_angle) # 腰部升降
        atfl.setHeadVar(head_angle) # 头部俯仰
        vech_loc = atfl.getRelativePose(AXIS_LEVEL.VEHICLE_AXIS, AXIS_LEVEL.MAP_AXIS)._pos.getArray() # 获取地盘相对于的地图的位姿
        # print("车辆定位 ", atfl.getRelativePose(AXIS_LEVEL.VEHICLE_AXIS, AXIS_LEVEL.MAP_AXIS))
        # print("腰部相机定位 ", atfl.getRelativePose(AXIS_LEVEL.BODY_CAM_AXIS, AXIS_LEVEL.MAP_AXIS))

        if system_info != 'windows':
            timer.start("get images")
            imgs_dict, depths_dict = cameras.get_frames(show=False)
            timer.stop("get images")
            if wait_camera_times > 0:
                wait_camera_times -= 1 # 相机启动获得画面需要一点时间
                time.sleep(0.1)
                continue
            if len(depths_dict) != 3:
                continue

        imgs = []
        depths = []
        intrinsics = []
        timer.start("images list prepare")
        for idx, img in imgs_dict.items():
            if idx < 2:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # 地盘相机是RGB格式
                imgs.append(img)
            else:
                imgs.append(img)
        
        for idx, depth in depths_dict.items(): # id为0和1为博升相机，深度需要除以8000
            if idx < 2:
                depth = depth / 8000.0 # 博升相机 # 这里其实是深拷贝, 要考虑性能
            else:
                depth = depth / 1000.0 # 
            depths.append(depth)
        
        for idx, intrinsic in intrinsic_dict.items():
            intrinsics.append(intrinsic)
        timer.stop("images list prepare")

        batchPoint_dict = {}
        batchPoint_dict_index = 0
        
        for i in range(len(imgs)): # 获取所有的目标
            gray_image = cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY)
            detections = at_detector.detect(gray_image)
            check_tags = []
            for tag in detections:
                h, w = imgs[i].shape[:2]
                if 0 >= int(tag.center[0]) or int(tag.center[0]) >= w or 0 >= int(tag.center[1]) or int(tag.center[1]) >= h:
                    continue
                # 置信度
                if tag.decision_margin < 20:
                    continue
                length_1, length_2, length_3, length_4 = np.linalg.norm(tag.corners[0] - tag.corners[1]), np.linalg.norm(tag.corners[1] - tag.corners[2]), np.linalg.norm(tag.corners[2] - tag.corners[3]), np.linalg.norm(tag.corners[3] - tag.corners[0])
                if np.min(np.array((length_1, length_2, length_3, length_4))) < 10:
                    continue
                check_tags.append(tag)

                # color_image_copy = imgs[i].copy()
                # for tag in check_tags:
                #     # print("Tag ID:", tag.tag_id)
                #     # print("中心坐标（像素）:", tag.center)         # (x, y) 中心点坐标
                #     # print("角点坐标（顺时针）:", tag.corners)     # 4 个角点 [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
                #     draw_tag(color_image_copy, tag)
                
            for tag in check_tags:
                print("Tag ID:", tag.tag_id)
                print("中心坐标（像素）:", tag.center)         # (x, y) 中心点坐标
                print("角点坐标（顺时针）:", tag.corners)     # 4 个角点 [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]

                object_points = []  # 存储所有标签的3D角点
                image_points = []   # 存储所有标签的2D角点

                object_points.extend(tag_3d)
                image_points.extend(tag.corners)  # 提取2D角点

                object_points = np.array(object_points, dtype=np.float32)
                image_points = np.array(image_points, dtype=np.float32)

                # 通过 solvePnP 估计外参
                success, rvec, tvec = cv2.solvePnP(object_points, image_points, K, dist)
                R, _ = cv2.Rodrigues(rvec)
                rt = np.eye(4, 4)
                rt[:3, :3] = R
                rt[:3, 3] = tvec.reshape(3)
                R_local = np.eye(3, 3)

                # 判断是不是正确的朝向

                inv_rt = np.linalg.inv(rt)
                x = inv_rt[0, 3]
                y = inv_rt[1, 3]

                if x <= 0 and abs(x) >= abs(y):
                    R_local = np.array([[1.,  0., 0.],
                                        [0.,  1., 0.],
                                        [0.,  0., 1.]])
                elif x >= 0 and abs(x) >= abs(y): # 旋转180度
                    R_local = np.array([[-1., 0., 0.],
                                        [0., -1., 0.],
                                        [0.,  0., 1.]])
                elif y <= 0 and abs(y) >= abs(x): # 旋转90度
                    R_local = np.array([[0., -1., 0.],
                                        [1.,  0., 0.],
                                        [0.,  0., 1.]])
                elif y >= 0 and abs(y) >= abs(x): # 旋转-90度
                    R_local = np.array([[0.,  1., 0.],
                                        [-1., 0., 0.],
                                        [0.,  0., 1.]])
                else:
                    print("没有计算出合适的位姿")
                    continue
            
                rt[:3, :3] = R @ R_local
                t_new = R @ t_local + tvec
                rt[:3, 3] = t_new.reshape(3)
                
                # 每个箱子的中心的(粗略估计)
                x, y, z = t_new[0][0], t_new[1][0], t_new[2][0]
                # 获取车身姿态, RT矩阵
                p3d_vehicle = atfl.getRelativePose(AXIS_LEVEL_index_list[i], AXIS_LEVEL.VEHICLE_AXIS)
                p3d_map = atfl.getRelativePose(AXIS_LEVEL_index_list[i], AXIS_LEVEL.MAP_AXIS)
                RT_camera_to_vehicle = atfl.get_rt(p3d_vehicle) # 相机到地盘
                RT_camera_to_map = atfl.get_rt(p3d_map) # 相机到地图
                # 转换到底座坐标系
                xyz_to_vehicle = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RT_camera_to_vehicle)
                # 转换到世界坐标系
                xyz_to_map = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RT_camera_to_map)
                if system_info == "windows":
                    xyz_to_vehicle = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RTs_camera_to_base_fake[i])
                    xyz_to_map = cloudpoint_registration.transform_to_base(xyz_to_vehicle, RT_base_to_map_fake)

                # 筛选比较近距离的目标
                if np.linalg.norm(xyz_to_vehicle) < 5: # 近距离的, 可信
                    batchPoint_dict[batchPoint_dict_index] = {
                        'camera_id': i, 
                        'RT_camera_to_vehicle': RT_camera_to_vehicle, 
                        'RT_camera_to_map': RT_camera_to_map, 
                        "RT_box_to_camera_axis": rt.tolist(),
                        'intrinsic': intrinsic, 
                        'box_mask_id': None, 
                        "xyz_to_vehicle": xyz_to_vehicle, 
                        "xyz_to_map": xyz_to_map, 
                        # "cloud_point": cloud_point, 
                        "source_pcd": None, 
                        "crop_rgb": None, 
                        "crop_depth": None, 
                        "counts": 2, 
                        "category": -1,
                        "RT_box_to_camera": rt.tolist(),
                        "RT_box_to_map": (RT_camera_to_map @  rt).tolist(),
                        "RT_box_to_vehicle": (RT_camera_to_vehicle @  rt).tolist(),
                        # "bbox": np.array([x1, y1, x2, y2], np.int32),
                        "Fitness": None
                        }
                    batchPoint_dict_index += 1
                    print(f"近目标 -> batchId {i} 相机系 [{x:.3f}, {y:.3f}, {z:.3f}], 底盘系 {xyz_to_vehicle}, 地图系 {xyz_to_map}")
                else:
                    print(f"--------- batchId {i} 相机系 [{x:.3f}, {y:.3f}, {z:.3f}], 底盘系 {xyz_to_vehicle}, 地图系 {xyz_to_map}")
                
        timer.start("track")
        # 先进行自我重合判断
        fidx = 0
        batch_point_len = len(batchPoint_dict.keys())
        while fidx < batch_point_len:
            if fidx not in batchPoint_dict.keys():
                fidx += 1
                continue
            sample = batchPoint_dict[fidx]
            for sidx in range(fidx+1, batch_point_len):
                if sidx not in batchPoint_dict.keys():
                    continue
                second_sample = batchPoint_dict[sidx]
                print(second_sample['xyz_to_map'], sample['xyz_to_map'], np.linalg.norm(second_sample['xyz_to_map'] - sample['xyz_to_map']))
                if np.linalg.norm(second_sample['xyz_to_map'] - sample['xyz_to_map']) <= 0.2:
                    if sample['camera_id'] < second_sample['camera_id']:
                        batchPoint_dict.pop(sidx)
                    else:
                        batchPoint_dict.pop(fidx)
            fidx += 1
        
        # 简单跟踪, 用距离作为匹配, 0.4m
        if len(real_locs_dict) > 0:
            for ridx, rsample in real_locs_dict.items(): # 历史世界坐标的位置
                get_same_sample_flag = 0
                for fidx, fsample in batchPoint_dict.items(): # 当前帧中的box
                    print(f"相对距离 {ridx}-{fidx} {np.linalg.norm(rsample['xyz_to_map'] - fsample['xyz_to_map'])}")
                    if np.linalg.norm(rsample['xyz_to_map'] - fsample['xyz_to_map']) <= 0.2: # 在世界坐标中位置一致, 同一个目标
                        get_same_sample_flag = 1
                        # if fsample[5].shape[0] > rsample[5].shape[0]: # 更新条件
                        if fsample['camera_id'] <= rsample['camera_id']: # 优先使用头部和腰部相机, 序列较小
                            real_locs_dict[ridx] = copy.deepcopy(fsample)
                        batchPoint_dict.pop(fidx) # 已经跟踪到了, 删除掉
                        break
                if not get_same_sample_flag: # 如果没有匹配上, 说明可能当前位置上没有了, 计数减一, (需要考虑距离)
                    real_locs_dict[ridx]['counts'] -= 1 # 计数减一
            for fidx, fsample in batchPoint_dict.items(): # 当前帧中的剩余的box
                real_locs_dict[real_loc_index] = copy.deepcopy(fsample)
                real_loc_index += 1
        else:
            for fidx, fsample in batchPoint_dict.items(): # 当前帧中的剩余的box
                real_locs_dict[real_loc_index] = copy.deepcopy(fsample)
                real_loc_index += 1
        # 删除超时的残留目标
        for ridx in list(real_locs_dict.keys()):
            if real_locs_dict[ridx]['counts'] <= 0:
                real_locs_dict.pop(ridx)
        timer.stop("track")

        color_image_copy = imgs_dict[0].copy()
        for ridx, rsample in real_locs_dict.items():
            if rsample["camera_id"] == 0:
                rt = np.array(rsample["RT_box_to_camera"])

                pcd_point_center_show = copy.deepcopy(pcd_point_center)
                pcd_point_center_show.transform(rt) # 把坐标系转移到tag上
                orign_point = np.asarray(pcd_point_center_show.points)

                # 在color中的位置
                uv_s = cloudpoint_registration.pointcloud_to_depth(
                    orign_point, intrinsic
                )  # 把坐标系从空间转移到相机二维画面上
                draw_coordinate(color_image_copy, uv_s)
        cv2.imshow(f"color_image_{i}", color_image_copy)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # redis发送位姿
        posture_send.send_posture(real_locs_dict)

        # timer.summary()
        
        ch = cv2.waitKey(1) & 0xFF
        if ch == 27 or ch == 81 or ch == 113:
            break
    # cameras.destroy_cameras()
    cv2.destroyAllWindows()
    # 清理trt缓存, 否则程序退出会报错
    if hasattr(seg_session, 'trt_engine'):
        del seg_session.trt_engine

    if hasattr(cls_session, 'trt_engine'):
        del cls_session.trt_engine

    if hasattr(pose_session, 'trt_engine'):
        del pose_session.trt_engine

