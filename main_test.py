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

np.set_printoptions(precision=4, suppress=True)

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


if __name__ == '__main__':

    timer = TimerManager()

    # 初始化推理model
    seg_session = YOLO_Segment()

    pose_session = Pose_Estimation()

    # 初始化点云注册
    cloudpoint_registration = CloudpointRegistration()

    AXIS_LEVEL_index_list = [AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.BODY_CAM_AXIS, AXIS_LEVEL.FRONT_CAM_AXIS, AXIS_LEVEL.BACK_CAM_AXIS, AXIS_LEVEL.LEFT_CAM_AXIS, AXIS_LEVEL.RIGHT_CAM_AXIS]
    # AXIS_LEVEL_index_list = [AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.HEAD_CAM_AXIS]

    system_info = platform.system().lower()
    print(f"当前系统: {system_info}")

    coordinate_frame = cloudpoint_registration.set_coordinate(np.array([0,0,0])) # 获得一个坐标轴, 原点是 [0,0,0]
    # 载入模板点云
    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface_tag_0.ply")

    point_center = [0,0,0]
    special_points = [point_center]
    special_points.append(point_center + np.array([0.2, 0, 0]))
    special_points.append(point_center + np.array([0, 0.2, 0]))
    special_points.append(point_center + np.array([0, 0, 0.2]))
    pointright = np.array(special_points) # 需要显示的坐标系

    pcd_point_center = o3d.geometry.PointCloud()
    pcd_point_center.points = o3d.utility.Vector3dVector(np.asarray(special_points))

    # 初始化相机
    depthView = HawkDepth()
    if depthView.openDevice() == False:
        print("open device failed")
        exit()
    if depthView.startStream() == False:
        print("start stream failed")
        exit()
    depthView.get_intrinsic()  # 获取相机内参
    
    intrinsic = {"fx": depthView.fx, "fy": depthView.fy, "cx": depthView.cx, "cy": depthView.cy}
    
    
    wait_camera_times = 10 # 相机一开始没有数据

    real_locs_dict = {}
    real_loc_index = 0
    kernel = np.ones((3, 3), np.uint8)

    while True:

        img, depth_img = depthView.get_ready_frame()
        color_image_copy = img.copy()
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # 地盘相机是RGB格式
        depth_point_img = depth_img.copy() / 8000.0
        
        batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict([img], [depth_img]) # 分割

        batchBox, batchScore, batchMask, batchLabel = batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0]

        # 只保留第0类
        if len(batchBox) == 0:
            continue
        batchMask = batchMask[batchLabel == 1]
        batchBox = batchBox[batchLabel == 1]
        batchScores = batchScores[batchLabels == 1]
        batchLabels = batchLabels[batchLabels == 1]
        seg_session.visualize(img, batchBox, batchScore, batchMask, batchLabel, True, True, index=0)
        
        for j in range(len(batchMask)):
            mask = batchMask[j].astype(np.uint8)
            mask = cv2.erode(mask, kernel, iterations=5) # 简单过滤离群点
            # mask = cv2.dilate(mask, kernel, iterations=10)

            # 从原图从裁剪出rgb和depth, 用于分类
            x1, y1, x2, y2 = batchBox[j]

            # seg_center = (int((x1+x2)/2), int((y1+y2)/2)) # 这样只能粗略估计中心点, 但是减少了计算量
            # x, y, z = cloudpoint_registration.xy_to_uvz(seg_center, intrinsic, depth_img) #  目前只有一类目标

            # 用于位姿估计模型
            source_pcd, cloud_point_orign = cloudpoint_registration.depth_to_pointcloud(depth_point_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
            if cloud_point_orign.shape[0] < 100:
                continue
            source_pcd = source_pcd.voxel_down_sample(0.01)
            cloud_point = pose_session.preprocess(cloud_point_orign) # 统一处理成500个点(模型输入)

            # 每个箱子的中心的(粗略估计)
            x, y, z = cloudpoint_registration.get_cloud_points_center(cloud_point)
            if np.linalg.norm([x, y, z]) > 5: # 过滤掉异常点
                continue
            timer.start("pose estimate")
            RT = pose_session.predict(cloud_point)[0] # 位姿模型
            timer.stop("pose estimate")
                
            pose_estimate_RT = RT # 相机到目标
            pose_estimate_RT_inv = np.linalg.inv(pose_estimate_RT) # 目标到相机

            pcd_point_center_show = copy.deepcopy(pcd_point_center)
            pcd_point_center_show.transform(pose_estimate_RT) # 把坐标系转移到tag上
            orign_point = np.asarray(pcd_point_center_show.points)

            # 在color中的位置
            uv_s = cloudpoint_registration.pointcloud_to_depth(
                orign_point, intrinsic
            )  # 把坐标系从空间转移到相机二维画面上

            # 在color中的位置
            uv_s = cloudpoint_registration.pointcloud_to_depth(
                orign_point, intrinsic
            )  # 把坐标系从空间转移到相机二维画面上
            cloudpoint_registration.draw_coordinate(color_image_copy, uv_s)

        cv2.imshow("color_image_copy", color_image_copy)

        ch = cv2.waitKey(1) & 0xFF
        if ch == 27 or ch == 81 or ch == 113:
            break
    # cameras.destroy_cameras()
    cv2.destroyAllWindows()
    # 清理trt缓存, 否则程序退出会报错
    if hasattr(seg_session, 'trt_engine'):
        del seg_session.trt_engine

    if hasattr(pose_session, 'trt_engine'):
        del pose_session.trt_engine

