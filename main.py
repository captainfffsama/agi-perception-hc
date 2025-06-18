# 流程测试
import platform
import copy
import math

# from basic.berxel_video import *
import open3d as o3d
import numpy as np
from basic.cloudpoint_registration import *
from basic.posture_send import *
from basic.pose_estimate import *
from basic.yolo_segment import *
from basic.rgbd_classify import *
from basic.multi_camera import *

save_pictures = False
visualization = True
o3d_visualization = False

try:
    cv2.imshow("test", np.zeros((3, 3)))
    cv2.destroyAllWindows()
except:
    visualization = False
    o3d_visualization = False
    save_pictures = True
    save_time_gap = time.time()


if __name__ == '__main__':

    # 初始化推理model
    seg_session = YOLO_Segment()

    cls_session = RGBD_Classify()

    pose_session = Pose_Estimation()

    # 初始化点云注册
    cloudpoint_registration = CloudpointRegistration()

    # 初始化姿态发送
    posture_send = PostureSend()

    # 载入模板点云
    # target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")

    # cameras = Cameras()

    # if cameras.init_cameras():
    #     print("camera init success")
    # else:
    #     print("camera init falid")
    #     os._exit(0)
    
    # 获取相机内参
    # intrinsic_dict = cameras.get_intrinsics()

    system_info = platform.system()
    print(f"当前系统: {system_info}")

    origin_point = np.array([0, 0, 0])

    kernel = np.ones((3, 3), np.uint8)

    image = cv2.imread("resources/picture2/img.jpg")
    depth = cv2.imread("resources/picture2/depth_img.png", -1)
    cv2.imshow("image", image)
    cv2.waitKey(1)
    fx = 389.1874084472656
    fy = 389.1874084472656
    cx = 318.0937805175781
    cy = 200.7767181396484
    intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    imgs_dict =     {0: image, 1: image, 2: image, 3: image, 4: image, 5: image}
    depths_dict =   {0: depth, 1: depth, 2: depth, 3: depth, 4: depth, 5: depth}
    intrinsic_dict = {0: intrinsic, 1: intrinsic, 2: intrinsic, 3: intrinsic, 4: intrinsic, 5: intrinsic}
    # wait_camera_times = 20

    locs_dict = {}
    loc_index = 0

    while True:

        
        # t = time.time()
        # imgs_dict, depths_dict = cameras.get_frames(show=True)
        # print(f"获取图像时间: {time.time() - t}")

        # if wait_camera_times > 0:
        #     wait_camera_times -= 1
        #     continue
        imgs = []
        depths = []
        intrinsics = []
        ids = imgs_dict.keys()  # id为0和1为博升相机，深度需要除以8
        for idx, img in imgs_dict.items():
            imgs.append(img)
            # cv2.imshow(str(idx), img)
            # cv2.waitKey(1)
        
        for idx, depth in depths_dict.items():
            depths.append(depth)
        
        for idx, intrinsic in intrinsic_dict.items():
            intrinsics.append(intrinsic)

        batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(imgs)

        for i in range(len(batchBoxes)):
            seg_session.visualize(imgs[i], batchBoxes[i], batchScores[i], batchMasks[i], batchLabels[i], True, index=i)

        for i in range(len(batchBoxes)): # 只保留第0类
            if len(batchBoxes[i]) == 0:
                continue
            batchMasks[i] = batchMasks[i][batchLabels[i] == 0]
            batchBoxes[i] = batchBoxes[i][batchLabels[i] == 0]
            batchScores[i] = batchScores[i][batchLabels[i] == 0]
            batchLabels[i] = batchLabels[i][batchLabels[i] == 0]
        
        batchPoints = []
        batchPcd = []
        batchLength = [0]   # 每个batch结果的起始索引
        CropRgbs, CropDepths = [], [] # 根据预测Box和掩码从原图中crop出rgb和depth
        # depth_img = depth_img / 8000.0
        for i in range(len(batchMasks)): # 获取所有的目标
            depth_img, img, intrinsic = depths[i], imgs[i], intrinsics[i]
            print(f"view {i} get {len(batchMasks[i])} boxes")
            for j in range(len(batchMasks[i])):
                mask = batchMasks[i][j].astype(np.uint8)
                # mask = cv2.erode(mask, kernel, iterations=10) # 计算初始RT的时候, 如果边缘离群点太多, 会影响PCA计算三轴
                # mask = cv2.dilate(mask, kernel, iterations=10)

                # 从原图从裁剪出rgb和depth
                x1, y1, x2, y2 = batchBoxes[i][j]
                crop_rgb = (img*(mask>0)[:, :, None])[y1:y2, x1:x2]
                crop_depth = (depth_img*(mask>0))[y1:y2, x1:x2] * 1000 # 模型输入为mm
                CropRgbs.append(crop_rgb)
                CropDepths.append(crop_depth)
                source_pcd, cloud_point = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
                cloud_point = pose_session.preprocess(cloud_point) # 统一处理成500个点
                batchPoints.append(cloud_point)
                batchPcd.append(source_pcd)
            
            batchLength.append(len(batchMasks[i]))    # 记录起始索引
        print("batchLength ", batchLength)
        # 这里要获取逻辑模块发过来的目标ID
        target_box_id = posture_send.get_target_id()

        # 如果没有获取到ID, 那么需要给出所有id的大致方位

        frame_box_locs = []
        for point in batchPoints: # get all box loc in currunt frame
            x, y, z = cloudpoint_registration.get_cloud_points_center(point)
            frame_box_locs.append([x, y, z])
        frame_box_locs = np.array(frame_box_locs)
        
        # easy track by centers dis
        for bidx, loc in locs_dict.items():
            centers_dis = np.abs(frame_box_locs - loc)
            




        # 如果有ID, 则给出这个ID尽可能准的位姿, 需要获得具体某一个相机的分割实例

        # cls_session.predict

        # pose_session.predict 大约在3m以内开始给出比较准确的位姿, 从这开始调整机器人的夹抱位

        # ICP

        # redis发送位姿


        # 分类模型batch推理
        maxbatchsize = 32
        cates, scores= cls_session.predict(CropRgbs[:maxbatchsize], CropDepths[:maxbatchsize])

        # for i in range(0, math.ceil(len(CropRgbs)/maxbatchsize)):
        #     tempcates, tempscores= cls_session.predict(CropRgbs[i*maxbatchsize:min((i+1)*maxbatchsize, len(CropRgbs))], 
        #                                                CropDepths[i*maxbatchsize:min((i+1)*maxbatchsize, len(CropRgbs))])
        #     cates.extend(tempcates)
        #     scores.extend(tempscores)

        # 将分类结果分配回每张图
        batchCates = []             # 料箱分类结果
        batchCateScores = []        # 料箱分类分数
        for i in range(len(batchLength)-1):
            start_idx = batchLength[i]
            end_idx = batchLength[i+1]
            batchCates.append(cates[start_idx:end_idx])
            batchCateScores.append(scores[start_idx:end_idx])

        # if o3d_visualization:
        #     coordinate_frame = cloudpoint_registration.set_coordinate(origin_point) # 获得一个坐标轴, 原点是 [0,0,0]
        #     cloudpoint_registration.show_pcd([source_pcd, coordinate_frame]).run()

        # if len(batchPoints) > 0:
        #     batchPoints = np.array(batchPoints, dtype=np.float32) # 统一处理成2000个点
        #     batchRT = pose_session.predict(batchPoints) # 预测位姿
        #     # classify
        #     print("RT:", batchRT)

            # for i in range(len(batchPoints)):

        # t = time.time()
        # RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd) # 基本上已经对其到原点
        # # print(f"配准时间: {time.time() - t}")
        # print(f"Fitness: {Fitness}, RMSE: {RMSE}")

        # # 应用配准结果
        # cloudpoint_registration.apply_RT(source_pcd, RT)
        # T_inv = np.linalg.inv(RT)
        # print(f"T_inv: {T_inv}")
        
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

        # if o3d_visualization:
        #     # 可视化配准后的点云
        #     coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0]) # 获得一个坐标轴, 原点是 [0,0,0]
        #     cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()
            
        # if visualization:
        #     # 在深度图中可视化位姿, 因为在o3d库中, y轴朝下, 所以抓取点是负的
        #     catch_point, catch_point_axis = cloudpoint_registration.set_coordinate_depth([0.25, -0.085, 0], intrinsic, T_inv)
        #     for i in range(catch_point_axis.shape[0]):
        #         depth_img_show = cv2.arrowedLine(depth_img_show, catch_point, catch_point_axis[i], 255, 1)
        #         if i == 0:
        #             depth_img_show = cv2.putText(depth_img_show, f"x", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        #         elif i == 1:
        #             depth_img_show = cv2.putText(depth_img_show, f"y", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        #         else:
        #             depth_img_show = cv2.putText(depth_img_show, f"z", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        #     catch_point, catch_point_axis = cloudpoint_registration.set_coordinate_depth([-0.25, -0.085, 0], intrinsic, T_inv)
        #     for i in range(catch_point_axis.shape[0]):
        #         depth_img_show = cv2.arrowedLine(depth_img_show, catch_point, catch_point_axis[i], 255, 1)
        #         if i == 0:
        #             depth_img_show = cv2.putText(depth_img_show, f"x", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        #         elif i == 1:
        #             depth_img_show = cv2.putText(depth_img_show, f"y", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        #         else:
        #             depth_img_show = cv2.putText(depth_img_show, f"z", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        #     cv2.imshow("depth", depth_img_show)
        #     if save_pictures and time.time() - save_time_gap > 1:
        #         save_time_gap = time.time()
        #         cv2.imwrite("save_pictures/depth_6D_show.jpg", depth_img_show)

        #     ch = cv2.waitKey(100) & 0xFF
        #     if ch == 27 or ch == 81 or ch == 113:
        #         break

        # cv2.imshow("depth", depth_img_show)
        ch = cv2.waitKey(100) & 0xFF
        if ch == 27 or ch == 81 or ch == 113:
            break
    # cameras.destroy_cameras()
    cv2.destroyAllWindows()

