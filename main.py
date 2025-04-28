# 流程测试
import platform

from basic.berxel_video import *


if __name__ == '__main__':

    # 初始化相机
    print(' test berxel depth camera ')
    depthView = HawkDepth()
    if depthView.openDevice() == False:
        print("open device failed")
        exit()
    if depthView.startStream() == False:
        print("start stream failed")
        exit()

    img, depth_img = depthView.get_ready_frame()

    # depth_img = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    # cv2.imshow("depth", depth_img)
    # cv2.imshow("color", img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    depthView.shoutdown()

    # 获取当前系统信息
    system_info = platform.system()
    print(f"当前系统: {system_info}")

    if system_info == "Windows":

        print(' test onnxruntime yolo-seg ')
        try:
            from basic.yolo_segment import *

            ort_seg_session = YOLO_Segment()
            result = ort_seg_session.predict(img)

        except Exception as e:
            print(f"onnxruntime error: {e}")

    if system_info == "Linux":

        print(' test tensorrt yolo-seg ')
        try:
            import tensorrt as trt

        except Exception as e:
            print(f"tensorrt error: {e}")

    print(' test icp ')
    try:
        import open3d as o3d
        import numpy as np
        from basic.cloudpoint_registration import *

        cloudpoint_registration = CloudpointRegistration()

        source_pcd = cloudpoint_registration.depth_to_pointcloud(depth_img, mask=result)
        target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")

        RT = cloudpoint_registration.registration(source_pcd, target_pcd)

        # 应用配准结果
        cloudpoint_registration.apply_RT(source_pcd, RT)

        # 获得一个坐标轴, 原点是 [0,0,0]
        coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0])

        # 可视化配准后的点云
        cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()
            
    except Exception as e:
        print(f"icp error: {e}")



    print(' test posture send ')
    try:
        from basic.posture_send import *

        posture_send = PostureSend()
        posture_send.send_posture([1,2,3])
    except Exception as e:
        print(f"posture send error: {e}")
