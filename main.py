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
    atfl.setFrontCam2VehicleCalib(Pose3D(10,0,0,0,0,0))   #前相机相对于车底盘
    atfl.setBackCam2FrontCamCalib(Pose3D(11,0,0,0,0,0))   #后相机相对于前相机
    atfl.setLeftCam2FrontCamCalib(Pose3D(12,0,0,0,0,0))   #左相机相对于前相机
    atfl.setRightCam2FrontCamCalib(Pose3D(13,0,0,0,0,0))   #右相机相对于前相机
    atfl.setBodyCamWaistFrontCamCalib(Pose3D(-3,0,0,0,0,0), Pose3D(7,0,0,0,0,0))   #前相机-腰部-胸部相机标定结果
    atfl.setBodyCam2ArmBaseCalib(Pose3D(-11,0,0,0,0,0))           #胸部相机相对于手臂基座
    atfl.setHeadCamNeckBodyCamCalib(Pose3D(-5,0,0,0,0,0), Pose3D(5,0,0,0,0,0))      #胸部相机-脖子-头部相机标定结果

    AXIS_LEVEL_index_list = [AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.BODY_CAM_AXIS, AXIS_LEVEL.FRONT_CAM_AXIS, AXIS_LEVEL.RIGHT_CAM_AXIS, AXIS_LEVEL.BACK_CAM_AXIS, AXIS_LEVEL.LEFT_CAM_AXIS]

    system_info = platform.system().lower()
    print(f"当前系统: {system_info}")

    # 载入模板点云
    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")
    # 模板先绕x轴90, 再绕z轴-90
    transform = np.identity(4)
    pre_RT = np.array([
            [0,  0, -1], 
            [-1, 0,  0], 
            [0,  1,  0]
            ])
    transform[0:3, 0:3] = pre_RT
    target_pcd.transform(transform)

    point1 = np.array([0.25, -0.085, 0]).reshape(3,)
    point1 = pre_RT @ point1
    point2 = np.array([-0.25, -0.085, 0]).reshape(3,)
    point2 = pre_RT @ point2

    # coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0]) # 获得一个坐标轴, 原点是 [0,0,0]
    # cloudpoint_registration.show_pcd([target_pcd, coordinate_frame]).run()

    if system_info != "windows":
        from basic.multi_camera import *
        
        cameras = Cameras()
        if cameras.init_cameras():
            print("camera init success")
        else:
            print("camera init falid")
            os._exit(0)
        # 获取相机内参
        intrinsic_dict = cameras.get_intrinsics()
    else:
        image = cv2.imread("resources/picture/color_000085.png")
        depth = cv2.imread("resources/picture/depth_000085.png", -1)
        # label_RT = np.load("resources/picture/RT_000092.npz")
        # cv2.imshow("image", image)
        # cv2.waitKey(1)
        fx = 389.1874084472656
        fy = 389.1874084472656
        cx = 318.0937805175781
        cy = 200.7767181396484
        intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
        imgs_dict =     {0: image, 1: image, 2: image, 3: image, 4: image, 5: image}
        depths_dict =   {0: depth, 1: depth, 2: depth, 3: depth, 4: depth, 5: depth}
        intrinsic_dict = {0: intrinsic, 1: intrinsic, 2: intrinsic, 3: intrinsic, 4: intrinsic, 5: intrinsic}

    roll_t_xyz = {
        0: [ [0, 90, 0], np.array([0.2, 0, 0]).reshape(-1, 1)],
        1: [ [0, 180, 0], np.array([0, 0, -0.2]).reshape(-1, 1)],
        2: [ [0, 270, 0], np.array([-0.2, 0, 0]).reshape(-1, 1)],
        3: [ [0, 0, 0], np.array([0, 0, 0.2]).reshape(-1, 1)],
        4: [ [0, 90, 30], np.array([0.1, 0.8, 0]).reshape(-1, 1)],
        5: [ [0, 90, 30], np.array([0.15, 1, 0]).reshape(-1, 1)],
    }

    RTs_camera_to_base = {}
    for idx, rt in roll_t_xyz.items():
        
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

        print("RT matrix (4x4):\n", RT_4x4)
        RTs_camera_to_base[idx] = RT_4x4
    
    RT_base_to_real = np.array([[ 1.,   0.,   0.,   5. ],
                                [ 0.,   1.,   0.,   0. ],
                                [ 0.,   0.,   1.,   5. ],
                                [ 0.,   0.,   0.,   1. ]])
    wait_camera_times = 20

    # 存储格式
    # 唯一ID - 点云 - 局部rgb - 局部depth - RT - 类别
    real_locs_dict = {}
    real_loc_index = 0
    origin_point = np.array([0, 0, 0])
    kernel = np.ones((3, 3), np.uint8)

    while True:

        # 这里要获取逻辑模块发过来的目标ID, 如果有的话
        target_box_id = posture_send.get_target_id()
        # RT_base_to_real = posture_send.get_base_rt()
        lift, angle = posture_send.get_lift_angle()

        if system_info != 'windows':
            timer.start("get images")
            imgs_dict, depths_dict = cameras.get_frames(show=False)
            timer.stop("get images")
            if wait_camera_times > 0:
                wait_camera_times -= 1
                continue

        imgs = []
        depths = []
        intrinsics = []
        ids = imgs_dict.keys()  # id为0和1为博升相机，深度需要除以8
        timer.start("images list prepare")
        for idx, img in imgs_dict.items():
            imgs.append(img)
            # cv2.imshow(f"{idx}", img)
        
        for idx, depth in depths_dict.items():
            if idx < 2:
                depth = depth / 8000.0 # 博升相机
            else:
                depth = depth / 1000.0 # 
            depths.append(depth)
        
        for idx, intrinsic in intrinsic_dict.items():
            intrinsics.append(intrinsic)

        timer.stop("images list prepare")
        timer.start("yolo-seg inference")
        batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(imgs)
        timer.stop("yolo-seg inference")

        timer.start("seg result process")
        for i in range(len(batchBoxes)):
            seg_session.visualize(imgs[i], batchBoxes[i], batchScores[i], batchMasks[i], batchLabels[i], True, index=i)
            # 只保留第0类
            if len(batchBoxes[i]) == 0:
                continue
            batchMasks[i] = batchMasks[i][batchLabels[i] == 0]
            batchBoxes[i] = batchBoxes[i][batchLabels[i] == 0]
            batchScores[i] = batchScores[i][batchLabels[i] == 0]
            batchLabels[i] = batchLabels[i][batchLabels[i] == 0]
        
        batchLength = [0]   # 每个batch结果的起始索引
        CropRgbs, CropDepths = [], [] # 根据预测Box和掩码从原图中crop出rgb和depth

        batchPoint_dict = {}
        batchPoint_dict_index = 0
        
        for i in range(len(batchMasks)): # 获取所有的目标
            depth_img, img, intrinsic = depths[i], imgs[i], intrinsics[i]
            
            batchLength.append(len(batchMasks[i]))    # 记录起始索引
            # print(f"camera {i} get {len(batchMasks[i])} boxes")
            for j in range(len(batchMasks[i])):
                mask = batchMasks[i][j].astype(np.uint8)
                mask = cv2.erode(mask, kernel, iterations=5) # 计算初始RT的时候, 如果边缘离群点太多, 会影响PCA计算三轴
                # mask = cv2.dilate(mask, kernel, iterations=10)

                # 从原图从裁剪出rgb和depth, 用于分类
                x1, y1, x2, y2 = batchBoxes[i][j]
                crop_rgb = (img*(mask>0)[:, :, None])[y1:y2, x1:x2]
                crop_depth = (depth_img*(mask>0))[y1:y2, x1:x2]

                seg_center = (int((x1+x2)/2), int((y1+y2)/2))
                
                CropRgbs.append(crop_rgb)
                CropDepths.append(crop_depth)
                # 用于位姿估计模型
                # source_pcd, cloud_point_orign = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
                x, y, z = cloudpoint_registration.xy_to_uvz(seg_center, intrinsic, depth_img) #  目前只有一类目标
                # cloud_point = pose_session.preprocess(cloud_point_orign) # 统一处理成500个点

                # 每个箱子的中心的(粗略估计)
                # x, y, z = cloudpoint_registration.get_cloud_points_center(cloud_point)
                # 转换到底座坐标系
                p3d_vehicle = atfl.getRelativePose(AXIS_LEVEL_index_list[i], AXIS_LEVEL.VEHICLE_AXIS)
                p3d_map = atfl.getRelativePose(AXIS_LEVEL_index_list[i], AXIS_LEVEL.MAP_AXIS)
                RT_camera_to_base = atfl.get_rt(p3d_vehicle)
                # RT_base_to_real = atfl.get_rt(p3d_map)
                xyz_to_base = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RT_camera_to_base)
                # xyz_to_base = cloudpoint_registration.transform_to_base(np.array([x, y, z]), RTs_camera_to_base[i])
                # 转换到世界坐标系
                xyz_to_real = cloudpoint_registration.transform_to_base(xyz_to_base, RT_base_to_real)
                # 筛选比较近距离的目标
                if np.linalg.norm(xyz_to_base) < 50: # 近距离的, 可信
                    batchPoint_dict[batchPoint_dict_index] = {'camera_id': i, 'box_mask_id': j, "base_xyz": xyz_to_base, "world_xyz": xyz_to_real, "crop_rgb": crop_rgb, "crop_depth": crop_depth, "counts": 10, "RT": None, "category": None}
                    batchPoint_dict_index += 1

        timer.stop("seg result process")
        timer.start("track")
        # 简单跟踪, 用距离作为匹配
        if len(real_locs_dict) > 0:
            for ridx, rsample in real_locs_dict.items(): # 历史世界坐标的位置
                get_same_sample_flag = 0
                for fidx, fsample in batchPoint_dict.items(): # 当前帧中的box
                    if np.linalg.norm(rsample['world_xyz'] - fsample['world_xyz']) <= 0.4: # 在世界坐标中位置一致, 同一个目标
                        get_same_sample_flag = 1
                        # if fsample[5].shape[0] > rsample[5].shape[0]: # 更新条件
                        if fsample['camera_id'] <= rsample['camera_id']: # 优先使用头部和腰部相机, 序列较小
                            real_locs_dict[ridx] = copy.deepcopy(fsample)
                        if fsample['camera_id'] == 1: # 优先使用腰部相机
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
        # 
        for ridx in list(real_locs_dict.keys()):
            if real_locs_dict[ridx]['counts'] <= 0:
                real_locs_dict.pop(ridx)
        # print("batchLength ", batchLength)
        timer.stop("track")
        
        timer.start("pose and classify")
        # 如果有ID, 则给出这个ID尽可能准的位姿, 需要获得具体某一个相机的分割实例
        # 需要具体判断位姿的那个目标box, 暂定一个目标
        # 只对胸部和头部的进行估计
        if target_box_id and target_box_id in real_locs_dict.keys() and real_locs_dict[target_box_id]['camera_id'] in [0, 1]:
            camera_id = real_locs_dict[target_box_id]['camera_id']
            mask_id = real_locs_dict[target_box_id]['box_mask_id']
            mask = batchMasks[camera_id][mask_id]
            intrinsic = intrinsic_dict[camera_id]
            depth_img = depths[camera_id]

            source_pcd, cloud_point_orign = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
            cloud_point = pose_session.preprocess(cloud_point_orign).astype(np.float32)  # 转换为float32类型, 统一处理成500个点
            # 把点存起来供可视化
            real_locs_dict[target_box_id]['point'] = cloud_point
            real_locs_dict[target_box_id]['source_pcd'] = source_pcd
            RT = pose_session.predict(cloud_point)
            real_locs_dict[target_box_id]['RT'] = RT[0]
            # print(RT)
            batchScores, batchLabels = cls_session.predict(real_locs_dict[target_box_id]['crop_rgb'], real_locs_dict[target_box_id]['crop_depth'])
            # print(batchScores, batchLabels)
            real_locs_dict[target_box_id]['category'] = batchLabels[0]
        timer.stop("pose and classify")

        # ICP, 需要用头部或者胸部相机
        source_pcd = real_locs_dict[target_box_id]['source_pcd']
        depth_img_show = depths_dict[real_locs_dict[target_box_id]['camera_id']]
        RT = real_locs_dict[target_box_id]['RT']

        T_inv = np.linalg.inv(RT)

        coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0]) # 获得一个坐标轴, 原点是 [0,0,0]
        cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()

        cloudpoint_registration.apply_RT(source_pcd, T_inv)
        if o3d_visualization:
            # 可视化配准后的点云
            cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()
        
        continue

        t = time.time()
        icp_RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd) # 基本上已经对其到原点
        # print(f"配准时间: {time.time() - t}")
        print(f"Fitness: {Fitness}, RMSE: {RMSE}")
        # if o3d_visualization:
        #     coordinate_frame = cloudpoint_registration.set_coordinate(origin_point) # 获得一个坐标轴, 原点是 [0,0,0]
        #     cloudpoint_registration.show_pcd([source_pcd, coordinate_frame]).run()

        timer.start("send redis")
        send_box_json = {}
        for idx, sample in real_locs_dict.items():
            send_box_json[idx] = {"global_idx": idx, "base_xyz": sample['base_xyz'][0].tolist(), "world_xyz": sample['world_xyz'][0].tolist(), "RT": sample['RT'].tolist(), "category": sample['category']} # id - 基于底座 - 基于世界坐标 - 基于底座RT - box类别
        # redis发送位姿
        send_box_json = json.dumps(send_box_json)
        posture_send.send_posture(send_box_json)
        timer.stop("send redis")

        # timer.summary()

        # # 平面可视化
        # show_locs = np.zeros((1000, 1000, 3))
        # cv2.circle(show_locs, (500, 500), 1, (0, 255, 255), 2)
        # cv2.putText(show_locs, "base", (500, 500), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 255, 30*idx), 1)

        # for idx, box in real_locs_dict.items():
        #     xyz = box['world_xyz'][0]
        #     cv2.circle(show_locs, (int(xyz[0]*10), int(xyz[2]*10)), radius=3, color=(255, 255, 30*idx), thickness=2)
        #     RT = box['RT']
        #     RT_str = "None"
        #     if RT != None:
        #         r = Rotation.from_matrix(np.array(RT)[:3, :3])
        #         euler_rad = r.as_euler('xyz', degrees=False)
        #         RT_str = (euler_rad * (180 / 3.1415926)).tolist()
        #         RT_str = 'xyz:' + '-'.join(str(int(num)) for num in RT_str)
        #         print(RT_str)
        #     cv2.putText(show_locs, f"id_{idx}_{RT_str}", (int(xyz[0]*10), int(xyz[2]*10-10)), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 255, 30*idx), 1)
        # cv2.imshow("show_locs", show_locs)
        # cv2.waitKey(1)

        # t = time.time()
        # RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd) # 基本上已经对其到原点
        # # print(f"配准时间: {time.time() - t}")
        # print(f"Fitness: {Fitness}, RMSE: {RMSE}")

        # 应用配准结果
        # cloudpoint_registration.apply_RT(source_pcd, icp_RT)
        
        T_inv = np.linalg.inv(icp_RT)
        print(f"T_inv: {T_inv}")
        cloudpoint_registration.apply_RT(target_pcd, T_inv)
        
        # R = T_inv[:3, :3]
        # T = T_inv[:3, 3:].reshape(3,)

        # point1 = np.array([0.25, -0.085, 0]).reshape(3,)
        # point1 = R @ point1 + T
        # point2 = np.array([-0.25, -0.085, 0]).reshape(3,)
        # point2 = R @ point2 + T

        # R = np.reshape(R, (-1))
        # T = np.reshape(T, (-1))
        # message = np.append(R, [T, point1, point2])
        # message = message.tolist()

        # posture_send.send_posture(message)

        if o3d_visualization:
            # 可视化配准后的点云
            coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0]) # 获得一个坐标轴, 原点是 [0,0,0]
            cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()
            
        if visualization:
            # 在深度图中可视化位姿, 因为在o3d库中, y轴朝下, 所以抓取点是负的
            catch_point, catch_point_axis = cloudpoint_registration.set_coordinate_depth(point1, intrinsic, T_inv)
            for i in range(catch_point_axis.shape[0]):
                depth_img_show = cv2.arrowedLine(depth_img_show, catch_point, catch_point_axis[i], 255, 1)
                if i == 0:
                    depth_img_show = cv2.putText(depth_img_show, f"x", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                elif i == 1:
                    depth_img_show = cv2.putText(depth_img_show, f"y", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    depth_img_show = cv2.putText(depth_img_show, f"z", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            catch_point, catch_point_axis = cloudpoint_registration.set_coordinate_depth(point2, intrinsic, T_inv)
            for i in range(catch_point_axis.shape[0]):
                depth_img_show = cv2.arrowedLine(depth_img_show, catch_point, catch_point_axis[i], 255, 1)
                if i == 0:
                    depth_img_show = cv2.putText(depth_img_show, f"x", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                elif i == 1:
                    depth_img_show = cv2.putText(depth_img_show, f"y", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    depth_img_show = cv2.putText(depth_img_show, f"z", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow("depth", depth_img_show)
            # if save_pictures and time.time() - save_time_gap > 1:
            #     save_time_gap = time.time()
            #     cv2.imwrite("save_pictures/depth_6D_show.jpg", depth_img_show)

            # ch = cv2.waitKey(100) & 0xFF
            # if ch == 27 or ch == 81 or ch == 113:
            #     break

        # cv2.imshow("depth", depth_img_show)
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

