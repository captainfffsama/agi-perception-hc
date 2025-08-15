# 流程测试
import platform
import copy
import math
import platform
from basic.berxel_video import *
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

    # 初始化相机
    depthView = HawkDepth()
    if depthView.openDevice() == False:
        print("open device failed")
        exit()
    if depthView.startStream() == False:
        print("start stream failed")
        exit()
    depthView.get_intrinsic()  # 获取相机内参
    fx = depthView.fx  # 焦距
    fy = depthView.fy  # 焦距
    cx = depthView.cx  # 主点 x 坐标
    cy = depthView.cy  # 主点 x 坐标
    intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}

    # 相机内参
    K = np.array([[fx, 0, cx],
                [0, fy, cy],
                [0,  0,  1]], dtype=np.float64)
    dist = np.zeros((5, 1))  # 如果无畸变，也可以置为0

    coordinate_frame = cloudpoint_registration.set_coordinate(np.array([0,0,0])) # 获得一个坐标轴, 原点是 [0,0,0]

    # 人为规定的抓取点, 左右
    point1 = np.array([0, 0.25, 0.085]).reshape(3,)
    special_points = []
    point = point1
    special_points.append(point)
    point = point1 + np.array([0.2, 0, 0]) # x轴
    special_points.append(point)
    point = point1 + np.array([0, 0.2, 0]) # y轴
    special_points.append(point)
    point = point1 + np.array([0, 0, 0.2]) # z轴
    special_points.append(point)
    pointleft = np.array(special_points)
    point2 = np.array([0, -0.25, 0.085]).reshape(3,)
    special_points = []
    point = point2
    special_points.append(point)
    point = point2 + np.array([0.2, 0, 0]) # x轴
    special_points.append(point)
    point = point2 + np.array([0, 0.2, 0]) # y轴
    special_points.append(point)
    point = point2 + np.array([0, 0, 0.2]) # z轴
    special_points.append(point)
    pointright = np.array(special_points)
    
    image = cv2.imread("resources/picture/color.png")
    depth = cv2.imread("resources/picture/depth.png", -1)
    # fx = 389.1874084472656
    # fy = 389.1874084472656
    # cx = 318.0937805175781
    # cy = 200.7767181396484
    # intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    # imgs_dict =     {0: image, 1: image, 2: image, 3: image, 4: image, 5: image}
    # depths_dict =   {0: depth, 1: depth, 2: depth, 3: depth, 4: depth, 5: depth}
    # intrinsic_dict = {0: intrinsic, 1: intrinsic, 2: intrinsic, 3: intrinsic, 4: intrinsic, 5: intrinsic}

    # roll_t_xyz_fake = {
    #     0: [ [0, 90, 0], np.array([0.2, 0, 0]).reshape(-1, 1)],
    #     1: [ [0, 180, 0], np.array([0, 0, -0.2]).reshape(-1, 1)],
    #     2: [ [0, 270, 0], np.array([-0.2, 0, 0]).reshape(-1, 1)],
    #     3: [ [0, 0, 0], np.array([0, 0, 0.2]).reshape(-1, 1)],
    #     4: [ [0, 90, 30], np.array([0.1, 0.8, 0]).reshape(-1, 1)],
    #     5: [ [0, 90, 30], np.array([0.15, 1, 0]).reshape(-1, 1)],
    # }

    # RTs_camera_to_base_fake = {} # 假的 会被真的覆盖
    # for idx, rt in roll_t_xyz_fake.items():
    #     # 1. 定义欧拉角（单位为度）
    #     euler_deg = rt[0]  # 旋转角度，单位为度
    #     # 2. 转换为旋转矩阵
    #     rot = Rotation.from_euler('xyz', euler_deg, degrees=True)
    #     R_mat = rot.as_matrix()  # 3x3
    #     # 3. 定义平移向量
    #     t_vec = rt[1]  # 3x1
    #     # 4. 构建 [R | t] 矩阵
    #     RT_3x4 = np.hstack((R_mat, t_vec))  # 3x4
    #     # 5. 扩展为 4x4 齐次变换矩阵
    #     RT_4x4 = np.vstack((RT_3x4, np.array([[0, 0, 0, 1]])))  # 4x4
    #     # print("RT matrix (4x4):\n", RT_4x4)
    #     RTs_camera_to_base_fake[idx] = RT_4x4
    
    # RT_base_to_map_fake = np.array([[ 1.,   0.,   0.,   5. ], # 假的
    #                             [ 0.,   1.,   0.,   0. ],
    #                             [ 0.,   0.,   1.,   5. ],
    #                             [ 0.,   0.,   0.,   1. ]])
    wait_camera_times = 10 # 相机一开始没有数据

    real_locs_dict = {}
    real_loc_index = 0
    kernel = np.ones((3, 3), np.uint8)

    point_center = [0,0,0]
    special_points = [point_center]
    special_points.append(point_center + np.array([0.2, 0, 0]))
    special_points.append(point_center + np.array([0, 0.2, 0]))
    special_points.append(point_center + np.array([0, 0, 0.2]))
    pointright = np.array(special_points) # 需要显示的坐标系

    pcd_point_center = o3d.geometry.PointCloud()
    pcd_point_center.points = o3d.utility.Vector3dVector(np.asarray(special_points))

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

    while True:
        # 这里要获取逻辑模块发过来的目标ID, 如果有的话, 并且三种数据要要尽可能同步
        # target_box_id = posture_send.get_target_id()
        # RT_base_to_real, x, y, vech_angle = posture_send.get_base_rt()
        # lift, body_angle, head_angle = posture_send.get_lift_angle()

        img, depth_img = depthView.get_ready_frame()
        depth_img = depth_img / 8000.0 # 博升相机

        color_image_copy = img.copy() # 用于可视化

        cv2.imshow("img", img)
        if cv2.waitKey(1) == 27:
            break
        
        # depth_img = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # 转换成RGB
        imgs = [img]
        depths = [depth_img]
        intrinsics = [intrinsic]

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

            color_image_copy = imgs[i].copy()
            for tag in check_tags:
                # print("Tag ID:", tag.tag_id)
                # print("中心坐标（像素）:", tag.center)         # (x, y) 中心点坐标
                # print("角点坐标（顺时针）:", tag.corners)     # 4 个角点 [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
                draw_tag(color_image_copy, tag)
            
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

            

        cv2.imshow("color_image_copy", color_image_copy)

        


            # if o3d_visualization: # 可视化配准后的点云, pose estimate model
            #     source_pcd_show = copy.deepcopy(source_pcd)
            #     cloudpoint_registration.apply_RT(source_pcd_show, pose_estimate_RT_inv) # 把点云投影回模板
            #     cloudpoint_registration.show_pcd([source_pcd_show, target_pcd[batchPoint_dict[key]['category']], coordinate_frame], window_name="pose estimate").run()

            # # ICP, 需要用头部或者胸部相机
            # timer.start("ICP")
            # icp_RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd[batchPoint_dict[key]['category']], pose_estimate_RT_inv) # source_pcd -> target_pcd
            # timer.stop("ICP")
            # print(f"Fitness: {Fitness}, RMSE: {RMSE}")
            # T_inv = np.linalg.inv(icp_RT) # 相机到目标
            # if Fitness > 0.8:
            #     batchPoint_dict[key]['RT_box_to_camera'] = T_inv.tolist()
            #     batchPoint_dict[key]['RT_box_to_map'] = (batchPoint_dict[key]['RT_camera_to_map'] @  T_inv).tolist()
            #     batchPoint_dict[key]['RT_box_to_vehicle'] = (batchPoint_dict[key]['RT_camera_to_vehicle'] @  T_inv).tolist()
            #     batchPoint_dict[key]['Fitness'] = Fitness
            #     # euler_label = Rotation.from_matrix(icp_RT[:3, :3]).as_euler('zyx', degrees=True)
            #     # print("euler_tRT     欧拉角 (Z-Y-X 顺序):", euler_label)
            #     # euler_label = Rotation.from_matrix(T_inv[:3, :3]).as_euler('zyx', degrees=True)
            #     # print("euler_tRT     欧拉角 (Z-Y-X 顺序):", euler_label)
        
            # if o3d_visualization: # 可视化配准后的点云, ICP
            #     cloudpoint_registration.apply_RT(source_pcd, icp_RT) # 不要使用target转换进行可视化
            #     cloudpoint_registration.show_pcd([source_pcd, target_pcd[batchPoint_dict[key]['category']], coordinate_frame], window_name="source_pcd icp_RT").run()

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

