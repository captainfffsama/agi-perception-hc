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
    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")

    cameras = Cameras()

    if cameras.init_cameras():
        print("camera init success")
    else:
        print("camera init falid")
        os._exit(0)
    
    # 获取相机内参
    intrinsic = cameras.get_intrinsics()

    system_info = platform.system()
    print(f"当前系统: {system_info}")

    origin_point = np.array([0, 0, 0])

    kernel = np.ones((3, 3), np.uint8)

    print(' test icp ')
    while True:

        t = time.time()
        imgs_dict, depths_dict = cameras.get_frames()
        print(f"获取图像时间: {time.time() - t}")
        imgs = []
        ids = imgs_dict.keys()  # id为0和1为博升相机，深度需要除以8
        for idx, img in imgs_dict.items():
            imgs.append(img)
            cv2.imshow(f'{idx}_color', img)
        
        for idx, depth in depths_dict.items():
            depth_display = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)  # 伪彩色映射
            cv2.imshow(f"{idx}_depth", depth_display)
        
        # if cv2.waitKey(1) == ord('q'):
        #     break
        # imgs = np.stack(imgs, axis=0)
        t = time.time()
        batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(img)
        print(f"{ids} 推理时间: {time.time() - t}")
        batch_preds_num = [] # 用来记录每一个相机中目标的数量
        for i in range(len(batchBoxes)): # 只保留第0类
            batch_preds_num.append(len(batchBoxes[i]))
            if len(batchBoxes[i]) == 0:
                continue
            batchMasks[i] = batchMasks[i][batchLabels[i] == 0]
            batchBoxes[i] = batchBoxes[i][batchLabels[i] == 0]
            batchScores[i] = batchScores[i][batchLabels[i] == 0]
            batchLabels[i] = batchLabels[i][batchLabels[i] == 0]
        
        if visualization:
            seg_session.visualize(img, batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0], vis=True)

        batchPoints = []
        batchPcd = []
        batchLength = [0]   # 每个batch结果的起始索引
        depth_img = depth_img / 8000.0
        for i in range(len(batchMasks)): # 获取所有的目标
            CropRgbs, CropDepths = [], [] # 根据预测Box和掩码从原图中crop出rgb和depth
            for j in range(batchMasks[i].shape[0]):
                mask = batchMasks[i][j].astype(np.uint8)

                # 从原图从裁剪出rgb和depth
                x1, y1, x2, y2 = batchBoxes[i][j]
                crop_rgb = (img*(mask>0)[:, :, None])[y1:y2, x1:x2]
                crop_depth = (depth_img*(mask>0))[y1:y2, x1:x2] * 1000 # 模型输入为mm
                CropRgbs.append(crop_rgb)
                CropDepths.append(crop_depth)

                # mask = cv2.erode(mask, kernel, iterations=5) # 计算初始RT的时候, 如果边缘离群点太多, 会影响PCA计算三轴
                # mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=5)
                source_pcd, cloud_point = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask=mask, need_points=True) #  目前只有一类目标
                cloud_point = pose_session.preprocess(cloud_point) # 统一处理成2000个点
                batchPoints.append(cloud_point)
                batchPcd.append(source_pcd)
            
            batchLength.append(len(CropRgbs))    # 记录起始索引
        
        # 这里要获取逻辑模块发过来的目标ID

        # 如果没有获取到ID, 那么需要给出所有id的大致方位

        # 如果有ID, 则给出这个ID尽可能准的位姿, 需要获得具体某一个相机的分割实例

        # cls_session.predict

        # pose_session.predict 大约在3m以内开始给出比较准确的位姿, 从这开始调整机器人的夹抱位

        # ICP

        # redis发送位姿


        # 分类模型batch推理
        cates, scores = [], []
        maxbatchsize = 32
        for i in range(0, math.ceil(len(CropRgbs)/maxbatchsize)):
            tempcates, tempscores= cls_session.predict(CropRgbs[i*maxbatchsize:min((i+1)*maxbatchsize, len(CropRgbs))], 
                                                       CropDepths[i*maxbatchsize:min((i+1)*maxbatchsize, len(CropRgbs))])
            cates.extend(tempcates)
            scores.extend(tempscores)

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

        if len(batchPoints) > 0:
            batchPoints = np.array(batchPoints, dtype=np.float32) # 统一处理成2000个点
            batchRT = pose_session.predict(batchPoints) # 预测位姿
            # classify
            print("RT:", batchRT)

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

        cv2.imshow("depth", depth_img_show)
        ch = cv2.waitKey(100) & 0xFF
        if ch == 27 or ch == 81 or ch == 113:
            break
    cameras.destroy_cameras()
    cv2.destroyAllWindows()

