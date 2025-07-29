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
    # 载入模板点云
    target_pcd = {}
    target_pcd[0] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_0.ply")
    target_pcd[1] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_0.ply")
    target_pcd[2] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    target_pcd[3] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    target_pcd[4] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")
    target_pcd[5] = o3d.io.read_point_cloud("resources/model/registered_surface_tag_2.ply")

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
        image = cv2.imread("resources/picture/color.png")
        depth = cv2.imread("resources/picture/depth.png", -1)
        fx = 389.1874084472656
        fy = 389.1874084472656
        cx = 318.0937805175781
        cy = 200.7767181396484
        intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
        imgs_dict =     {0: image, 1: image, 2: image, 3: image, 4: image, 5: image}
        depths_dict =   {0: depth, 1: depth, 2: depth, 3: depth, 4: depth, 5: depth}
        intrinsic_dict = {0: intrinsic, 1: intrinsic, 2: intrinsic, 3: intrinsic, 4: intrinsic, 5: intrinsic}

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

        timer.start("yolo-seg inference")
        batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(imgs) # 分割
        timer.stop("yolo-seg inference")

        timer.start("seg result process")
        for i in range(len(batchBoxes)):
            seg_session.visualize(imgs[i], batchBoxes[i], batchScores[i], batchMasks[i], batchLabels[i], True, True, index=i)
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
                mask = cv2.erode(mask, kernel, iterations=10) # 简单过滤离群点
                # mask = cv2.dilate(mask, kernel, iterations=10)

                # 从原图从裁剪出rgb和depth, 用于分类
                x1, y1, x2, y2 = batchBoxes[i][j]
                crop_rgb = (img*(mask>0)[:, :, None])[y1:y2, x1:x2]
                crop_depth = (depth_img*(mask>0))[y1:y2, x1:x2]

                # seg_center = (int((x1+x2)/2), int((y1+y2)/2)) # 这样只能粗略估计中心点, 但是减少了计算量
                # x, y, z = cloudpoint_registration.xy_to_uvz(seg_center, intrinsic, depth_img) #  目前只有一类目标
                
                CropRgbs.append(crop_rgb)
                CropDepths.append(crop_depth)
                # 用于位姿估计模型
                source_pcd, cloud_point_orign = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
                if cloud_point_orign.shape[0] < 100:
                    continue
                source_pcd = source_pcd.voxel_down_sample(0.01)
                cloud_point = pose_session.preprocess(cloud_point_orign) # 统一处理成500个点(模型输入)

                # 每个箱子的中心的(粗略估计)
                x, y, z = cloudpoint_registration.get_cloud_points_center(cloud_point)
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
                        "RT_box_to_camera_axis": None,
                        'intrinsic': intrinsic, 
                        'box_mask_id': j, 
                        "xyz_to_vehicle": xyz_to_vehicle, 
                        "xyz_to_map": xyz_to_map, 
                        "cloud_point": cloud_point, 
                        "source_pcd": source_pcd, 
                        "crop_rgb": crop_rgb, 
                        "crop_depth": crop_depth, 
                        "counts": 2, 
                        "RT_box_to_camera": None, 
                        "category": None,
                        "RT_box_to_map": None,
                        "RT_box_to_vehicle": None,
                        "bbox": np.array([x1, y1, x2, y2], np.int32),
                        "Fitness": None
                        }
                    batchPoint_dict_index += 1
                    print(f"近目标 -> batchId {i} 相机系 [{x:.3f}, {y:.3f}, {z:.3f}], 底盘系 {xyz_to_vehicle}, 地图系 {xyz_to_map}")
                else:
                    print(f"--------- batchId {i} 相机系 [{x:.3f}, {y:.3f}, {z:.3f}], 底盘系 {xyz_to_vehicle}, 地图系 {xyz_to_map}")
        timer.stop("seg result process")
        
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
                if np.linalg.norm(second_sample['xyz_to_map'] - sample['xyz_to_map']) <= 0.4:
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
                    if np.linalg.norm(rsample['xyz_to_map'] - fsample['xyz_to_map']) <= 0.4: # 在世界坐标中位置一致, 同一个目标
                        get_same_sample_flag = 1
                        # if fsample[5].shape[0] > rsample[5].shape[0]: # 更新条件
                        if fsample['camera_id'] <= rsample['camera_id']: # 优先使用头部和腰部相机, 序列较小
                            real_locs_dict[ridx] = copy.deepcopy(fsample)
                        # if fsample['camera_id'] == 1: # 优先使用腰部相机
                        #     real_locs_dict[ridx] = copy.deepcopy(fsample)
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

        # 如果只是调试, 直接自动选最近的发送
        most_close = 100
        target_box_id = 0
        for idx, sample in real_locs_dict.items():
            if most_close > np.linalg.norm(sample['xyz_to_vehicle']):
                most_close = np.linalg.norm(sample['xyz_to_vehicle'])
                target_box_id = idx
        print("debug: target_box_id = ", target_box_id, most_close, real_locs_dict[target_box_id]['xyz_to_map'])

        # 如果有ID, 则给出这个ID尽可能准的位姿, 需要获得具体某一个相机的分割实例
        # 需要具体判断位姿的那个目标box, 暂定一个目标
        # 只对胸部和头部的进行估计
        try: # 可能没有需要发送的位姿, 就直接continue跳过
            print(f"target_box_id [{target_box_id}] , ids: [{real_locs_dict.keys()}], camera_id :[{real_locs_dict[target_box_id]['camera_id']}]")
        except:
            print("\n--------target_box_id error 结果中没有目标id\n---------\n")
            timer.start("send redis")
            send_box_json = {}
            for idx, sample in real_locs_dict.items():
                send_box_json[idx] = {
                    "global_idx": idx, 
                    "xyz_to_vehicle": sample['xyz_to_vehicle'][0].tolist(), 
                    "xyz_to_map": sample['xyz_to_map'][0].tolist()
                    } # id - 基于底座 - 基于世界坐标
            # redis发送位姿
            posture_send.send_posture(send_box_json)
            timer.stop("send redis")
            continue
        
        if target_box_id >= 0 and target_box_id in real_locs_dict.keys() and real_locs_dict[target_box_id]['camera_id'] in [0, 1]: # 推理位姿和类别
            # 如果在这里转换点云， 可以省一部分资源， 不然在前面需要把所有的目标点云都先处理保存好
            # camera_id = real_locs_dict[target_box_id]['camera_id']
            # mask_id = real_locs_dict[target_box_id]['box_mask_id']
            # mask = batchMasks[camera_id][mask_id]
            # intrinsic = intrinsic_dict[camera_id]
            # depth_img = depths[camera_id]

            # source_pcd, cloud_point_orign = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
            # cloud_point = pose_session.preprocess(cloud_point_orign).astype(np.float32)  # 转换为float32类型, 统一处理成500个点
            # 把点存起来供可视化
            # real_locs_dict[target_box_id]['point'] = cloud_point
            # real_locs_dict[target_box_id]['source_pcd'] = source_pcd
            
            cloud_point = real_locs_dict[target_box_id]['cloud_point']
            # source_pcd = real_locs_dict[target_box_id]['source_pcd']
            timer.start("pose estimate")
            RT = pose_session.predict(cloud_point)[0] # 位姿模型
            RT[1, 3] -= 0.08
            timer.stop("pose estimate")
            real_locs_dict[target_box_id]['RT_box_to_camera'] = RT.tolist()

            # try: 
            #     batchScores, batchLabels = cls_session.predict(real_locs_dict[target_box_id]['crop_rgb'], real_locs_dict[target_box_id]['crop_depth']) # 类别模型
            #     real_locs_dict[target_box_id]['category'] = batchLabels[0]
            # except:
            #     real_locs_dict[target_box_id]['category'] = 0
            
            real_locs_dict[target_box_id]['category'] = 2


            if system_info == "windows": # depth_img_show上画了东西会导致深度图转换点云异常， 必须复制
                depth_img_show = copy.deepcopy(imgs_dict[real_locs_dict[target_box_id]['camera_id']])
                source_pcd = copy.deepcopy(real_locs_dict[target_box_id]['source_pcd'])
            else:
                print(f"camera_id {real_locs_dict[target_box_id]['camera_id']}/{depths_dict.keys()}")
                depth_img_show = imgs_dict[real_locs_dict[target_box_id]['camera_id']]
                source_pcd = real_locs_dict[target_box_id]['source_pcd']
                
            pose_estimate_RT = np.array(real_locs_dict[target_box_id]['RT_box_to_camera']) # 相机到目标
            pose_estimate_RT_inv = np.linalg.inv(pose_estimate_RT) # 目标到相机

            if o3d_visualization: # 可视化配准后的点云, pose estimate model
                source_pcd_show = copy.deepcopy(source_pcd)
                cloudpoint_registration.apply_RT(source_pcd_show, pose_estimate_RT_inv) # 把点云投影回模板
                cloudpoint_registration.show_pcd([source_pcd_show, target_pcd[real_locs_dict[target_box_id]['category']], coordinate_frame], window_name="pose estimate").run()

            # ICP, 需要用头部或者胸部相机
            timer.start("ICP")
            icp_RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd[real_locs_dict[target_box_id]['category']], pose_estimate_RT_inv) # source_pcd -> target_pcd
            timer.stop("ICP")
            print(f"Fitness: {Fitness}, RMSE: {RMSE}")
            T_inv = np.linalg.inv(icp_RT) # 相机到目标
            if Fitness > 0.8:
                real_locs_dict[target_box_id]['RT_box_to_camera'] = T_inv.tolist()
                real_locs_dict[target_box_id]['RT_box_to_map'] = (real_locs_dict[target_box_id]['RT_camera_to_map'] @  T_inv).tolist()
                real_locs_dict[target_box_id]['RT_box_to_vehicle'] = (real_locs_dict[target_box_id]['RT_camera_to_vehicle'] @  T_inv).tolist()
                real_locs_dict[target_box_id]['Fitness'] = Fitness

                # euler_label = Rotation.from_matrix(icp_RT[:3, :3]).as_euler('zyx', degrees=True)
                # print("euler_tRT     欧拉角 (Z-Y-X 顺序):", euler_label)
                # euler_label = Rotation.from_matrix(T_inv[:3, :3]).as_euler('zyx', degrees=True)
                # print("euler_tRT     欧拉角 (Z-Y-X 顺序):", euler_label)
            
            if o3d_visualization: # 可视化配准后的点云, ICP
                cloudpoint_registration.apply_RT(source_pcd, icp_RT) # 不要使用target转换进行可视化
                cloudpoint_registration.show_pcd([source_pcd, target_pcd[real_locs_dict[target_box_id]['category']], coordinate_frame], window_name="source_pcd icp_RT").run()
            
            if visualization:
                T_inv = np.linalg.inv(icp_RT) # target_pcd -> source_pcd 把抓取点投到目标位置
                pointright_trans = cloudpoint_registration.transform_to_base(pointright, T_inv)
                poinleft_trans = cloudpoint_registration.transform_to_base(pointleft, T_inv)
                depth_right_points = cloudpoint_registration.pointcloud_to_depth(pointright_trans, real_locs_dict[target_box_id]['intrinsic'])
                depth_left_points = cloudpoint_registration.pointcloud_to_depth(poinleft_trans, real_locs_dict[target_box_id]['intrinsic'])

                for i in range(1, depth_right_points.shape[0]):
                    depth_img_show = cv2.arrowedLine(depth_img_show, depth_right_points[0], depth_right_points[i], 255, 1)
                    if i == 1:
                        depth_img_show = cv2.putText(depth_img_show, f"x", depth_right_points[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    elif i == 2:
                        depth_img_show = cv2.putText(depth_img_show, f"y", depth_right_points[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    elif i == 3:
                        depth_img_show = cv2.putText(depth_img_show, f"z", depth_right_points[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                for i in range(1, depth_left_points.shape[0]):
                    depth_img_show = cv2.arrowedLine(depth_img_show, depth_left_points[0], depth_left_points[i], 255, 1)
                    if i == 1:
                        depth_img_show = cv2.putText(depth_img_show, f"x", depth_left_points[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    elif i == 2:
                        depth_img_show = cv2.putText(depth_img_show, f"y", depth_left_points[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    elif i == 3:
                        depth_img_show = cv2.putText(depth_img_show, f"z", depth_left_points[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                bbox = real_locs_dict[target_box_id]['bbox']
                center = (bbox[:2] + bbox[2:]) // 2
                cv2.putText(depth_img_show, f"id:{target_box_id},cat:{real_locs_dict[target_box_id]['category']}", center, cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 255), 1)
                cv2.imshow("depth", depth_img_show)

                if save_pictures and time.time() - save_time_gap > 1:
                    save_time_gap = time.time()
                    cv2.imwrite("save_pictures/depth_6D_show.jpg", depth_img_show)

            timer.start("send redis")
            send_box_json = {}
            for idx, sample in real_locs_dict.items():
                send_box_json[idx] = {
                    "global_idx": idx, 
                    "xyz_to_vehicle": sample['xyz_to_vehicle'][0].tolist(), 
                    "xyz_to_map": sample['xyz_to_map'][0].tolist(), 
                    "RT_box_to_camera": sample['RT_box_to_camera'],
                    "category": sample['category'],
                    "RT_box_to_map": sample['RT_box_to_map'],
                    "RT_box_to_vehicle": sample['RT_box_to_vehicle'],
                    # "RT_box_to_camera_axis": sample['RT_box_to_camera_axis'],
                    "bbox": sample['bbox'].tolist(),
                    "Fitness": sample['Fitness']
                    } # id - 基于底座 - 基于世界坐标 - 基于底座RT - box类别
            # redis发送位姿
            send_box_json = json.dumps(send_box_json)
            posture_send.send_posture(send_box_json)
            timer.stop("send redis")

        timer.summary()
        
        w, h = 350, 350
        ratio = 2 * w / 20
        arrow_len = 30
        show_locs = np.zeros((2 * w, 2 * h, 3), dtype=np.uint8)
        show_locs = cv2.line(show_locs, (0, h), (2*w, h), (50,50,50), thickness=3, lineType=cv2.LINE_4)
        show_locs = cv2.line(show_locs, (w, 0), (w, 2*h), (50,50,50), thickness=3, lineType=cv2.LINE_4)
        cx = int(w - ratio * vech_loc[1])
        cy = int(h - ratio * vech_loc[0])
        theta = np.deg2rad(vech_angle + 90)
        x1 = int(cx - (arrow_len/2) * np.cos(theta))
        y1 = int(cy + (arrow_len/2) * np.sin(theta))
        x2 = int(cx + (arrow_len/2) * np.cos(theta))
        y2 = int(cy - (arrow_len/2) * np.sin(theta))
        cv2.arrowedLine(show_locs, (x1, y1), (x2, y2), (50, 50, 205), thickness=2, tipLength=0.2)
        cv2.circle(show_locs, (cx, cy), 7, (85, 220, 105), 1)
        for idx, box in real_locs_dict.items():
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
                x1 = int(cx - (arrow_len/2) * np.cos(theta))
                y1 = int(cy + (arrow_len/2) * np.sin(theta))
                x2 = int(cx + (arrow_len/2) * np.cos(theta))
                y2 = int(cy - (arrow_len/2) * np.sin(theta))
            if box['camera_id'] == 0:
                cv2.circle(show_locs, (cx, cy), radius=10, color=(205, 205, 205), thickness=2)
                if RT_flag:
                    # cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (205, 205, 205), 1)
                    cv2.line(show_locs, (x1, y1), (x2, y2), (205, 205, 205), 2) # 50像素 = 1m
            if box['camera_id'] == 1:
                cv2.circle(show_locs, (cx, cy), radius=10, color=(0, 205, 0), thickness=2)
                if RT_flag:
                    # cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 205, 0), 1)
                    cv2.line(show_locs, (x1, y1), (x2, y2), (0, 205, 0), 2) # 50像素 = 1m
            if box['camera_id'] == 2:
                cv2.circle(show_locs, (cx, cy), radius=10, color=(0, 0, 205), thickness=3)
                if RT_flag:
                    # cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (cx, cy), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 0, 205), 1)
                    cv2.line(show_locs, (x1, y1), (x2, y2), (0, 0, 205), 2) # 50像素 = 1m


        # 平面可视化
        # show_locs = np.zeros((1000, 1000, 3))
        # show_locs = cv2.line(show_locs, (0, 499), (999, 499), (50,50,50), thickness=3, lineType=cv2.LINE_4)
        # show_locs = cv2.line(show_locs, (499, 0), (499, 999), (50,50,50), thickness=3, lineType=cv2.LINE_4)
        # cv2.circle(show_locs, (int(vech_loc[0] * 50+500), int(vech_loc[1] * 50+500)), 25, (0, 255, 255), 3) # 50像素 = 1m
        # # cv2.putText(show_locs, str(int(vech_angle)), (500, 490), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 255), 1)
        # # cv2.line(show_locs, (int(vech_loc[0] * 50+500), int(vech_loc[1] * 50+500)), (int(vech_loc[0] * 50+500 + 50*np.cos(vech_angle/(180 / np.pi))), int(vech_loc[1] * 50+500+50*np.sin(vech_angle/(180 / np.pi)))), (0, 255, 255), 1) # 50像素 = 1m

        # for idx, box in real_locs_dict.items():
        #     RT = box['RT_box_to_camera']
        #     RT_flag = 0
        #     if RT != None:
        #         RT_flag = 1
        #         RT = box['RT_camera_to_map'] @ RT
        #         r = Rotation.from_matrix(np.array(RT)[:3, :3])
        #         euler_rad = r.as_euler('xyz', degrees=False)
        #     xyz = box['xyz_to_map'][0]
        #     if box['camera_id'] == 0:
        #         cv2.circle(show_locs, (int(xyz[0]*50+500), int(xyz[1]*50+500)), radius=19, color=(255, 255, 255), thickness=3)
        #         if RT_flag:
        #             cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (int(xyz[0] * 50+500), int(xyz[1] * 50+500-10)), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 255, 255), 1)
        #             # cv2.line(show_locs, (int(xyz[0] * 50+500), int(xyz[1] * 50+500)), (int(xyz[0] * 50+500 + 50*np.cos(euler_rad[2])), int(xyz[1] * 50+500+50*np.sin(euler_rad[2]))), (0, 255, 255), 1) # 50像素 = 1m
        #     if box['camera_id'] == 1:
        #         cv2.circle(show_locs, (int(xyz[0]*50+500), int(xyz[1]*50+500)), radius=19, color=(0, 255, 0), thickness=3)
        #         if RT_flag:
        #             cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (int(xyz[0] * 50+500), int(xyz[1] * 50+500-10)), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 0), 1)
        #             # cv2.line(show_locs, (int(xyz[0] * 50+500), int(xyz[1] * 50+500)), (int(xyz[0] * 50+500 + 50*np.cos(euler_rad[2])), int(xyz[1] * 50+500+50*np.sin(euler_rad[2]))), (0, 255, 255), 1) # 50像素 = 1m
        #     if box['camera_id'] == 2:
        #         cv2.circle(show_locs, (int(xyz[0]*50+500), int(xyz[1]*50+500)), radius=19, color=(0, 0, 255), thickness=3)
        #         if RT_flag:
        #             cv2.putText(show_locs, str(int(euler_rad[2]*180/np.pi)), (int(xyz[0] * 50+500), int(xyz[1] * 50+500-10)), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 0, 255), 1)
        #             # cv2.line(show_locs, (int(xyz[0] * 50+500), int(xyz[1] * 50+500)), (int(xyz[0] * 50+500 + 50*np.cos(euler_rad[2])), int(xyz[1] * 50+500+50*np.sin(euler_rad[2]))), (0, 255, 255), 1) # 50像素 = 1m
        cv2.imshow("show_locs", show_locs)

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

