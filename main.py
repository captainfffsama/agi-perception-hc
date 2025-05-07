# 流程测试
import platform
import copy

from basic.berxel_video import *
import open3d as o3d
import numpy as np
from basic.cloudpoint_registration import *
from basic.posture_send import *

if __name__ == '__main__':

    max_attempts = 5

    # 初始化相机
    depthView = HawkDepth()
    if depthView.openDevice() == False:
        print("open device failed")
        exit()
    if depthView.startStream() == False:
        print("start stream failed")
        exit()
    time.sleep(1)

    # 获取相机内参
    intrinsic = depthView.get_intrinsic()

    # 初始化点云注册
    cloudpoint_registration = CloudpointRegistration()

    # 初始化姿态发送
    posture_send = PostureSend()

    # 载入模板点云
    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")

    # 初始化推理
    system_info = platform.system()
    print(f"当前系统: {system_info}")

    if system_info.lower() == "windows":
        print(' test onnxruntime yolo-seg ')
        try:
            from basic.yolo_segment import *

            seg_session = YOLO_Segment()

        except Exception as e:
            print(f"onnxruntime error: {e}")
    else:
        print(' test tensorrt yolo-seg ')
        try:
            import tensorrt as trt

            seg_session = YOLO_Segment()

        except Exception as e:
            print(f"tensorrt error: {e}")

    special_point = np.array([0, 0, 0])

    print(' test icp ')
    try:
        while True:
            RT_total = np.eye(4)

            attempts = 0

            t = time.time()
            img, depth_img = depthView.get_ready_frame()
            print(f"获取图像时间: {time.time() - t}")

            depth_img_show = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            t = time.time()
            batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(img)
            print(f"推理时间: {time.time() - t}")

            if len(batchMasks[0]) == 0 or batchMasks[0][0].sum() < 1000:
                print("没有检测到目标")
                continue

            # seg_session.visualize(img, batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0], vis=True)

            t = time.time()
            kernel = np.ones((3, 3), np.uint8)
            mask = batchMasks[0][0].astype(np.uint8)
            mask = cv2.erode(mask, kernel, iterations=5) # 计算初始RT的时候, 如果边缘离群点太多, 会影响PCA计算三轴
            # mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=5)
            source_pcd = cloudpoint_registration.depth_to_pointcloud(depth_img / 8000.0, intrinsic, mask=mask) #  目前只有一类目标
            print(f"点云转换时间: {time.time() - t}")
            # cloudpoint_registration.show_pcd([source_pcd, target_pcd]).run()
            # cloudpoint_registration.show_pcd([source_pcd]).run()
            
            t = time.time()
            RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd) # 基本上已经对其到原点
            print(f"配准时间: {time.time() - t}")
            print(f"Fitness: {Fitness}, RMSE: {RMSE}")
            # while Fitness < 0.95 and attempts < max_attempts:
            #     attempts += 1
            #     print("配准失败, 可能是底面有问题, 尝试y轴翻转再配准")
            #     # cloudpoint_registration.apply_RT(source_pcd, RT)
            #     # 尝试y轴翻转再配准
            #     trans_y_RT = np.array([ 
            #         [1, 0, 0, 0],
            #         [0, -1, 0, 0],
            #         [0, 0, 1, 0],
            #         [0, 0, 0, 1]
            #         ])
                
            #     RT_total = RT @ trans_y_RT @ RT_total # 把翻转累计到 RT_total

            #     source_pcd_current = copy.deepcopy(source_pcd) # 深拷贝初始位姿
            #     cloudpoint_registration.apply_RT(source_pcd_current, RT_total) # 应用累计位姿, 相当于先平移到原点, 再翻转 (右乘)

            #     # 再次配准
            #     RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd_current, target_pcd)
            #     RT = RT @ RT_total # 把尝试后续配准累计到 RT
            #     print(f"Fitness: {Fitness}, RMSE: {RMSE}")

            # 应用配准结果
            cloudpoint_registration.apply_RT(source_pcd, RT)
            T_inv = np.linalg.inv(RT)

            # 可视化配准后的点云
            coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0]) # 获得一个坐标轴, 原点是 [0,0,0]
            # cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()

            # 在深度图中可视化位姿, 因为在o3d库中, y轴朝下, 所以抓取点是负的
            catch_point, catch_point_axis = cloudpoint_registration.set_coordinate_depth([0.25, -0.085, 0], intrinsic, T_inv)
            for i in range(catch_point_axis.shape[0]):
                depth_img_show = cv2.arrowedLine(depth_img_show, catch_point, catch_point_axis[i], 255, 1)
                if i == 0:
                    depth_img_show = cv2.putText(depth_img_show, f"x", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                elif i == 1:
                    depth_img_show = cv2.putText(depth_img_show, f"y", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    depth_img_show = cv2.putText(depth_img_show, f"z", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            catch_point, catch_point_axis = cloudpoint_registration.set_coordinate_depth([-0.25, -0.085, 0], intrinsic, T_inv)
            for i in range(catch_point_axis.shape[0]):
                depth_img_show = cv2.arrowedLine(depth_img_show, catch_point, catch_point_axis[i], 255, 1)
                if i == 0:
                    depth_img_show = cv2.putText(depth_img_show, f"x", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                elif i == 1:
                    depth_img_show = cv2.putText(depth_img_show, f"y", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    depth_img_show = cv2.putText(depth_img_show, f"z", catch_point_axis[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow("depth", depth_img_show)
            # cv2.imshow("color", img)
            ch = cv2.waitKey(100) & 0xFF
            if ch == 27 or ch == 81 or ch == 113:
                break

            R = RT[:3, :3]
            T = RT[:3, 3:].reshape(3,)

            point1 = np.array([0.25, -0.085, 0]).reshape(3,)
            point1 = R @ point1 + T
            point2 = np.array([-0.25, -0.085, 0]).reshape(3,)
            point2 = R @ point2 + T


            R = np.reshape(R, (-1))
            T = np.reshape(T, (-1))
            message = np.append(R, [T, point1, point2])
            message = message.tolist()
            # RTs = np.array2string(RT)

            posture_send.send_posture(message)
                
    except Exception as e:
        print(f"icp error: {e}")
    except KeyboardInterrupt:
        print("KeyboardInterrupt")

    cv2.destroyAllWindows()

    depthView.shoutdown()

    # 推理时间: 0.11749148368835449
    # 点云转换时间: 0.005006074905395508
    # 配准时间: 0.08313488960266113