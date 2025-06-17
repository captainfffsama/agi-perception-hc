#coding=utf-8
import struct
import sys
import os
# from pupil_apriltags import Detector
from scipy.spatial.transform import Rotation
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append('thirdpart/BerxelSdkDriver/')
from basic.cloudpoint_registration import *
# 注意, 博升的相机参数目前就使用默认的640*400, 不同的分辨率, 它内部涉及到裁剪, 因此不能简单的倍数去对应内外参
from pathlib import Path
import shutil


from thirdpart.BerxelSdkDriver.BerxelHawkDefines import *
from thirdpart.BerxelSdkDriver.BerxelHawkFrame import *
from thirdpart.BerxelSdkDriver.BerxelHawkDevice import *
from thirdpart.BerxelSdkDriver.BerxelHawkContext import *
from thirdpart.BerxelSdkDriver.icp_process import *

import datetime
import time
import threading

import numpy as np
import cv2
from tqdm import tqdm

class HawkDepth(object):

    def __init__(self):
        self.__context = None
        self.__device = None
        self.__deviceList = []
        self.fx = 0.0
        self.fy = 0.0
        self.cx = 0.0
        self.cy = 0.0
        self.fx_depth = 0.0
        self.fy_depth = 0.0
        self.cx_depth = 0.0
        self.cy_depth = 0.0
        self.img_width = None
        self.img_height = None

    def get_img_size(self):
        return self.img_width, self.img_height

    def get_intrinsic(self):
        intrinsicParams = BerxelHawkDeviceIntrinsicParams()
        intrinsicParams = self.__device.getDeviceIntriscParams()

        self.fx = intrinsicParams.colorIntrinsicParams.fx / 2
        self.fy = intrinsicParams.colorIntrinsicParams.fy / 2
        self.cx = intrinsicParams.colorIntrinsicParams.cx / 2
        self.cy = intrinsicParams.colorIntrinsicParams.cy / 2

        self.fx_depth = intrinsicParams.liteIrIntrinsicParams.fx / 2
        self.fy_depth = intrinsicParams.liteIrIntrinsicParams.fy / 2
        self.cx_depth = intrinsicParams.liteIrIntrinsicParams.cx / 2
        self.cy_depth = intrinsicParams.liteIrIntrinsicParams.cy / 2
        print(f"fx: {self.fx}, fy: {self.fy}, cx: {self.cx}, cy: {self.cy}\n"
              f"fx_depth: {self.fx_depth}, fy_depth: {self.fy_depth}, cx_depth: {self.cx_depth}, cy_depth: {self.cy_depth}")
        
        return {'fx': self.fx, 'fy': self.fy, 'cx': self.cx, 'cy': self.cy, 
                'fx_depth': self.fx_depth, 'fy_depth': self.fy_depth, 'cx_depth': self.cx_depth, 'cy_depth': self.cy_depth}

    # Step 1 open device

    def openDevice(self):

        self.__context = BerxelHawkContext()

        if self.__context is None:
            print("init failed")
            return  False

        self.__context.initCamera()

        self.__deviceList = self.__context.getDeviceList()

        if len(self.__deviceList) <  1:
            print("can not find device")
            return False

        print("vid : ", self.__deviceList[0].vendorId)
        print("pid : ", self.__deviceList[0].productId)
        print("device addres : ", self.__deviceList[0].deviceAddress)


        self.__device = self.__context.openDevice(self.__deviceList[0])

        if self.__device is None:
            return False

        return True

    # Step 2 ： open Stream

    def startStream(self):

        if self.__device is None:
            return  False

        self.__device.setRegistrationEnable(True)
        # self.__device.setFrameSync(True)
        #self.__device.setSystemClock()
        # self.__device.setStreamMirror(True)
        self.__device.setDenoiseStatus(True)
        # self.__device.setStreamFlagMode(BerxelHawkStreamFlagMode.forward_dict['BERXEL_HAWK_MIX_HD_STREAM_FLAG_MODE'])

        # color
        # 779.53955078125
        # 779.53955078125
        # 638.068603515625
        # 405.6641845703125
        # depth
        # 834.5926513671875
        # 834.5926513671875
        # 619.0315551757812
        # 415.58343505859375

        #获取的是1280 * 800的相机内参，若是需要640的，可以除以2.
        #下列代码获取的是未配准的深度相机的内参，若深度图配准后，相机内参应该使用彩色相机内参 intrinsicParams.colorIntrinsicParams
        if self.cx == 0:
            intrinsicParams = BerxelHawkDeviceIntrinsicParams()
            intrinsicParams = self.__device.getDeviceIntriscParams()

            self.fx = intrinsicParams.colorIntrinsicParams.fx / 2
            self.fy = intrinsicParams.colorIntrinsicParams.fy / 2
            self.cx = intrinsicParams.colorIntrinsicParams.cx / 2
            self.cy = intrinsicParams.colorIntrinsicParams.cy / 2

            self.fx_depth = intrinsicParams.liteIrIntrinsicParams.fx / 2
            self.fy_depth = intrinsicParams.liteIrIntrinsicParams.fy / 2
            self.cx_depth = intrinsicParams.liteIrIntrinsicParams.cx / 2
            self.cy_depth = intrinsicParams.liteIrIntrinsicParams.cy / 2

        # print(intrinsicParams.rotateIntrinsicParams)
        # print(intrinsicParams.translationIntrinsicParams)

        # # 解析相机参数
        # rotate_matrix, translation_vector = self.parse_camera_params(
        #     intrinsicParams.rotateIntrinsicParams,
        #     intrinsicParams.translationIntrinsicParams
        # )
        
        # print("\n旋转矩阵:")
        # for i in range(0, 9, 3):
        #     print(f"{rotate_matrix[i]:.6f} {rotate_matrix[i+1]:.6f} {rotate_matrix[i+2]:.6f}")
        
        # print("\n平移向量:")
        # print(f"X: {translation_vector[0]:.6f}")
        # print(f"Y: {translation_vector[1]:.6f}")
        # print(f"Z: {translation_vector[2]:.6f}")

        frameMode = self.__device.getCurrentFrameMode(BerxelHawkStreamType.forward_dict['BERXEL_HAWK_DEPTH_STREAM'])
        self.__device.setFrameMode(BerxelHawkStreamType.forward_dict['BERXEL_HAWK_DEPTH_STREAM'] ,frameMode)

        ret = self.__device.startStreams(BerxelHawkStreamType.forward_dict['BERXEL_HAWK_DEPTH_STREAM'] | BerxelHawkStreamType.forward_dict['BERXEL_HAWK_COLOR_STREAM'])

        if ret == 0:
            print("start stream succeed")
            return True
        else:
            print("start stream failed")
            return False

    # def parse_camera_params(self, rotate_data, translation_data):
    #     # 解析旋转矩阵 (3x3)
    #     rotate_matrix = []
    #     for i in range(0, 36, 4):
    #         value = struct.unpack('f', rotate_data[i:i+4])[0]
    #         rotate_matrix.append(value)
        
    #     # 解析平移向量 (3x1)
    #     translation_vector = []
    #     for i in range(0, 12, 4):
    #         value = struct.unpack('f', translation_data[i:i+4])[0]
    #         translation_vector.append(value)
        
    #     return rotate_matrix, translation_vector

    # 3: read Frame

    def get_frame_data(self, hawkDepthFrame, hawkColorFrame):
        depthWidth  = hawkDepthFrame.getWidth()
        depthHeight = hawkDepthFrame.getHeight()
        depthFrameBuffer = hawkDepthFrame.getDataAsUint16()

        colorWidth = hawkColorFrame.getWidth()
        colorHeight = hawkColorFrame.getHeight()
        colorFrameBuffer = hawkColorFrame.getDataAsUint8()

        color_array = np.ndarray(shape=(colorHeight, colorWidth, 3), dtype=np.uint8, buffer=colorFrameBuffer)
        img = cv2.cvtColor(np.uint8(color_array), cv2.COLOR_RGB2BGR)

        depth_img = np.ndarray(shape=(depthHeight, depthWidth), dtype=np.uint16, buffer=depthFrameBuffer)

        return img, depth_img
    
    # 主动获取一帧
    def get_ready_frame(self):

        # print ("try to get one Frame...")
        # time.sleep(1)
        while 1:
            hawkDepthFrame = self.__device.readDepthFrame(30)
            if hawkDepthFrame is None:
                continue
            hawkColorFrame = self.__device.readColorFrame(30)
            if hawkColorFrame is None:
                self.__device.releaseFrame(hawkDepthFrame)
                continue
            break
        
        # print ("get one Frame succeed")

        img, depth = self.get_frame_data(hawkDepthFrame, hawkColorFrame)

        self.__device.releaseFrame(hawkDepthFrame)
        self.__device.releaseFrame(hawkColorFrame)
        
        return img, depth
    
    # 关闭设备 step 3
    def shoutdown(self):
        self.closeStream()
        self.clsoeDevice()
        return 1
    
    #4 : closeStream
    def closeStream(self):
        if self.__device is None:
            return  False

        ret = self.__device.stopStream(BerxelHawkStreamType.forward_dict['BERXEL_HAWK_DEPTH_STREAM'] | BerxelHawkStreamType.forward_dict['BERXEL_HAWK_COLOR_STREAM'] )

        if ret == 0:
            print("close stream succeed")
            # 在关闭流时分析抖动数据
            # self.analyze_jitter()
            return True
        else:
            print("clsoe stream failed")
            return False

    def clsoeDevice(self):
        if self.__context is None:
            return False

        if self.__device is None:
            return  False

        ret = self.__context.clsoeDevice(self.__device)
        if ret == 0:
            print("clsoe device succeed")
        else:
            print("close device Failed")

        self.__context.destroyCamera()


    def StartTest(self):

        if self.openDevice() == False:
            return
        #
        if self.startStream() == False:
            return

        tShowFrame = threading.Thread(target=self.ShowFrame)
        tShowFrame.start()

if __name__ == '__main__':
    time_index = int(datetime.datetime.now().strftime("%Y%m%d%H%M%S"))
    print('berxel depth camera test')
    # detector = Detector(families='tag16h5')
    target_pcd_ = o3d.io.read_point_cloud("resources/model/registered_surface.ply")
    R = np.array([
            [1, 0, 0], 
            [0, 0, -1], 
            [0, 1, 0]
            ])
    # transform_RT = np.identity(4)
    # transform_RT[0:3, 0:3] = R
    # target_pcd_.transform(transform_RT)

    from basic.yolo_segment import *

    seg_session = YOLO_Segment()
    cloudpoint_registration = CloudpointRegistration()

    # # 初始化相机
    # depthView = HawkDepth()
    # if depthView.openDevice() == False:
    #     print("open device failed")
    #     exit()
    # if depthView.startStream() == False:
    #     print("start stream failed")
    #     exit()
    # depthView.get_intrinsic()  # 获取相机内参
    # fx = depthView.fx  # 焦距
    # fy = depthView.fy  # 焦距
    # cx = depthView.cx  # 主点 x 坐标
    # cy = depthView.cy  # 主点 x 坐标
    # intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    fx = 389.1874084472656
    fy = 389.1874084472656
    cx = 318.0937805175781
    cy = 200.7767181396484
    intrinsic = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}

    # 相机内参
    K = np.array([[fx, 0, cx],
                [0, fy, cy],
                [0,  0,  1]], dtype=np.float64)
    dist = np.zeros((5, 1))  # 如果无畸变，也可以置为0
    # tag_size = 0.06  # 以米为单位，例如每个标签为 6cm
    tag_size = 0.313  # 以米为单位，例如每个标签为 6cm

    # R_bo = R # np.eye(3)  # 举例：无旋转
    R_bo = np.eye(3)  # 举例：无旋转
    # t_bo = np.array([0.235, -0.175, 0.0])  # 举例：目标在标定板右侧10cm
    t_bo = np.array([0.685, 0.90, -1.715])  # 举例：目标在标定板右侧10cm

    RT_board_object = np.eye(4)
    RT_board_object[:3, :3] = R_bo
    RT_board_object[:3, 3] = t_bo

    # root_dir = "C:/Users/Admin/Downloads/6.13/6.13/Images/record"
    root_dir = "D:/workspace/datasets/psoe_close616/class6/Images/record"
    cls_label = 5
    images_path = []
    depths_path = []
    irs_path = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if "color_" in filename and filename.endswith(".png"):
                images_path.append(os.path.join(dirpath, filename))
                depths_path.append(os.path.join(dirpath, filename.replace("color", "depth")))
                irs_path.append(os.path.join(dirpath, filename.replace("color", "ir")))

    # while True:
    for image_path, depth_path, ir_path in tqdm(zip(images_path, depths_path, irs_path)):
        # shutil.move(image_path, f"D:/workspace/datasets/pose-close-all4/{time_index}_color.png")
        # shutil.move(depth_path, f"D:/workspace/datasets/pose-close-all4/{time_index}_depth.png")
        # shutil.move(ir_path, f"D:/workspace/datasets/pose-close-all4/{time_index}_ir.png")
        # time_index += 1
        # continue
        # 获取一帧数据
        img, depth_img = cv2.imread(image_path), cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        # img, depth_img = depthView.get_ready_frame()

        cv2.imshow('img', img)
        cv2.imshow('depth_img', depth_img)

        batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(img)

        batchScores = batchScores[batchLabels == 0]
        batchBoxes = batchBoxes[batchLabels == 0]
        batchMasks = batchMasks[batchLabels == 0]
        batchLabels = batchLabels[batchLabels == 0]

        if len(batchMasks) == 0:
            print("object error! ", image_path)
            os.remove(image_path)
            os.remove(depth_path)
            os.remove(ir_path)
            try:
                os.remove(image_path.replace('color_', 'RT_').replace('.png', '.npz'))
            except:
                pass
            continue

        score_argmax = np.argsort(batchScores)[::-1]
        max_score_index = score_argmax[0] if len(score_argmax) > 0 else -1

        batchMasks = batchMasks[max_score_index]
        batchBoxes = batchBoxes[max_score_index]
        batchScores = batchScores[max_score_index]
        batchLabels = batchLabels[max_score_index]

        if batchBoxes[0] <= 5 or batchBoxes[2] >= 475:
            print("太靠近边缘! ", image_path)
            os.remove(image_path)
            os.remove(depth_path)
            os.remove(ir_path)
            try:
                os.remove(image_path.replace('color_', 'RT_').replace('.png', '.npz'))
            except:
                pass
            continue

        mask = batchMasks.astype(np.uint8) * 255
        cv2.imshow('mask', mask)
        _, points = cloudpoint_registration.depth_to_pointcloud(depth_img / 8000.0, intrinsic, mask, need_points=True)
        np.savez(Path(image_path).parent / Path(image_path).name.replace('color', 'point').replace('.png', '.npz'), xyz=points, cls=cls_label)
        cv2.imwrite(Path(image_path).parent / Path(image_path).name.replace('color', 'mask'), mask)

        # depth_img[mask == 0] = 0
        # img[mask == 0] = 0
        
        
        
        if cv2.waitKey(1) == ord('q'):
            break
        
        # if batchBoxes[0][0][0] <= 5 or batchBoxes[0][0][2] >= 475:
        #     print(f"太靠近边缘: {points.shape}")
        #     shutil.move(image_path, image_path.replace('pose-close-all6', 'pose-close-all5'))
        #     shutil.move(depth_path, depth_path.replace('pose-close-all6', 'pose-close-all5'))
        #     shutil.move(ir_path, ir_path.replace('pose-close-all6', 'pose-close-all5'))
        # elif points.shape[0] < 500:
        #     print(f"点云数量不足 points shape: {points.shape}")
        #     shutil.move(image_path, image_path.replace('pose-close-all6', 'pose-close-all5'))
        #     shutil.move(depth_path, depth_path.replace('pose-close-all6', 'pose-close-all5'))
        #     shutil.move(ir_path, ir_path.replace('pose-close-all6', 'pose-close-all5'))

        # elif points.shape[0] < 10000:
            
        #     shutil.move(image_path, image_path.replace('pose-close-all6', 'pose-close-all4'))
        #     shutil.move(depth_path, depth_path.replace('pose-close-all6', 'pose-close-all4'))
        #     shutil.move(ir_path, ir_path.replace('pose-close-all6', 'pose-close-all4'))
            
        #     time_index += 1

        continue
















        cv2.imshow('img', img)
        img_show = img.copy()
        img_tag = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detections = detector.detect(img_tag)
        ids, corners = [], []
        for detection in detections:
            # print("Detection:", detection.decision_margin)
            if detection.decision_margin < 25:
                continue
            ids.append(detection.tag_id)
            corners.append(detection.corners)
            # if detection.tag_id == 7:
            # print("Tag ID:", detection.tag_id)
            # print("中心坐标（像素）:", detection.center)         # (x, y) 中心点坐标
            # print("角点坐标（顺时针）:", detection.corners)     # 4 个角点 [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
            img_show = cv2.circle(img_show, (int(detection.center[0]), int(detection.center[1])), 5, (0, 0, 255), -1)
            img_show = cv2.polylines(img_show, [np.int32(detection.corners)], isClosed=True, color=(0, 255, 0), thickness=2)
            img_show = cv2.putText(img_show, str(detection.tag_id), (int(detection.center[0]), int(detection.center[1])), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            img_show = cv2.putText(img_show, str(0), (np.int32(detection.corners)[0][0], np.int32(detection.corners)[0][1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            img_show = cv2.putText(img_show, str(1), (np.int32(detection.corners)[1][0], np.int32(detection.corners)[1][1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            img_show = cv2.putText(img_show, str(2), (np.int32(detection.corners)[2][0], np.int32(detection.corners)[2][1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            img_show = cv2.putText(img_show, str(3), (np.int32(detection.corners)[3][0], np.int32(detection.corners)[3][1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        object_points = []  # 存储所有标签的3D角点
        image_points = []   # 存储所有标签的2D角点

        for i in range(len(ids)):
            tag_id = ids[i]
            tag_3d = np.zeros((4, 3), dtype=np.float32)  # 初始化4个角点的3D坐标
            if True:
                if tag_id == 21:
                    tag_3d = np.array([
                        [tag_size,         tag_size,        0],
                        [tag_size,         0,               0],
                        [0,                0,               0],
                        [0,                 tag_size,       0]
                    ])
                elif tag_id == 26:
                    tag_3d = np.array([
                        [tag_size,         tag_size,        0],
                        [tag_size,         0,               0],
                        [0,                0,               0],
                        [0,                 tag_size,       0]
                    ]) + np.array([0.471, 0, 0])
                elif tag_id == 20:
                    tag_3d = np.array([
                        [tag_size,         tag_size,        0],
                        [tag_size,         0,               0],
                        [0,                0,               0],
                        [0,                 tag_size,       0]
                    ]) + np.array([0, 0.473, 0])
                elif tag_id == 25:
                    tag_3d = np.array([
                        [tag_size,         tag_size,          0],
                        [tag_size,  0,          0],
                        [0,  0,                 0],
                        [0,         tag_size,                 0]
                    ]) + np.array([0.471, 0.473, 0])

                elif tag_id == 27:
                    tag_3d = np.array([
                        [1.316,         0,          0],
                        [1.316,  tag_size,          0],
                        [1.316+tag_size,  tag_size,                 0],
                        [1.316+tag_size,         0,                 0]
                    ])
                elif tag_id == 22:
                    tag_3d = np.array([
                        [1.316,         0,          0],
                        [1.316,  tag_size,          0],
                        [1.316+tag_size,  tag_size,                 0],
                        [1.316+tag_size,         0,                 0]
                    ]) + np.array([0.471, 0, 0])
                elif tag_id == 28:
                    tag_3d = np.array([
                        [1.316,         0,          0],
                        [1.316,  tag_size,          0],
                        [1.316+tag_size,  tag_size,                 0],
                        [1.316+tag_size,         0,                 0]
                    ]) + np.array([0, 0.473, 0])
                elif tag_id == 23:
                    tag_3d = np.array([
                        [1.316,         0,          0],
                        [1.316,  tag_size,          0],
                        [1.316+tag_size,  tag_size,                 0],
                        [1.316+tag_size,         0,                 0]
                    ]) + np.array([0.471, 0.473, 0])

                elif tag_id == 8:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947],
                        [2.825,         0,          -0.634],
                        [2.825,         tag_size,   -0.634],
                        [2.825,         tag_size,   -0.947]
                    ])
                elif tag_id == 7:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947],
                        [2.825,         0,          -0.634],
                        [2.825,         tag_size,   -0.634],
                        [2.825,         tag_size,   -0.947]
                    ]) + np.array([0, 0, -0.471])
                elif tag_id == 3:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947],
                        [2.825,         0,          -0.634],
                        [2.825,         tag_size,   -0.634],
                        [2.825,         tag_size,   -0.947]
                    ]) + np.array([0, 0.471, 0])
                elif tag_id == 2:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947],
                        [2.825,         0,          -0.634],
                        [2.825,         tag_size,   -0.634],
                        [2.825,         tag_size,   -0.947]
                    ]) + np.array([0, 0.471, -0.471])

                elif tag_id == 16:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947-1.60],
                        [2.825,         0,          -0.634-1.60],
                        [2.825,         tag_size,   -0.634-1.60],
                        [2.825,         tag_size,   -0.947-1.60]
                    ])
                elif tag_id == 15:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947-1.60],
                        [2.825,         0,          -0.634-1.60],
                        [2.825,         tag_size,   -0.634-1.60],
                        [2.825,         tag_size,   -0.947-1.60]
                    ]) + np.array([0, 0, -0.471])
                elif tag_id == 11:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947-1.60],
                        [2.825,         0,          -0.634-1.60],
                        [2.825,         tag_size,   -0.634-1.60],
                        [2.825,         tag_size,   -0.947-1.60]
                    ]) + np.array([0, 0.471, 0])
                elif tag_id == 10:
                    tag_3d = np.array([
                        [2.825,         0,          -0.947-1.60],
                        [2.825,         0,          -0.634-1.60],
                        [2.825,         tag_size,   -0.634-1.60],
                        [2.825,         tag_size,   -0.947-1.60]
                    ]) + np.array([0, 0.471, -0.471])
                else:
                    print(f"未知标签 ID: {tag_id}")
                    continue

            if False:
            # 标签角点顺序: 左上, 右上, 右下, 左下
                if tag_id == 7:
                    tag_3d = np.array([
                        [0,         tag_size,          0],
                        [tag_size,  tag_size,          0],
                        [tag_size,  0,                 0],
                        [0,         0,                 0]
                    ])
                else:
                    # print(f"未知标签 ID: {tag_id}")
                    continue
            object_points.extend(tag_3d)
            image_points.extend(corners[i])  # 提取2D角点

        # print(f"object_points: {object_points}")
        # print(f"image_points: {image_points}")

        if len(object_points) > 0:
            object_points = np.array(object_points, dtype=np.float32)
            image_points = np.array(image_points, dtype=np.float32)

            # 通过 solvePnP 估计外参
            success, rvec, tvec = cv2.solvePnP(object_points, image_points, K, dist)
            R, _ = cv2.Rodrigues(rvec)
            RT_camera_board = np.eye(4)
            RT_camera_board[:3, :3] = R
            RT_camera_board[:3, 3] = tvec.flatten()

            RT_camera_object = RT_camera_board @ RT_board_object  # 相机到目标的变换矩阵
            # print("RT_camera_object:\n", RT_camera_board, '\n' , RT_board_object, '\n' , RT_camera_object)

            # print("inv(RT_camera_object):\n", np.linalg.inv(RT_camera_object))

            # 转换为欧拉角（单位为度），顺序是 ZYX（yaw, pitch, roll）
            r = Rotation.from_matrix(RT_camera_object[:3, :3])
            euler_angles = r.as_euler('zyx', degrees=True)

            # print("RT:\n", rvec * 180 / 3.1415, tvec, np.sqrt(tvec[0]**2 + tvec[1]**2 + tvec[2]**2))
            # print("dis:\n", np.sqrt(RT_camera_object[0][3]**2 + RT_camera_object[1][3]**2 + RT_camera_object[2][3]**2))
            euler_angles = r.as_euler('zyx', degrees=True)
            # print("RT_camera_board 欧拉角 (Yaw, Pitch, Roll):", euler_angles)
            # print("RT_camera_object 欧拉角 (Yaw, Pitch, Roll):", euler_angles)
            r = Rotation.from_matrix(RT_camera_board[:3, :3])
            

            cv2.imshow('AprilTag Detection', img_show)
            batchBoxes, batchScores, batchMasks, batchLabels = seg_session.predict(img)

            batchMasks = batchMasks[batchLabels == 0]
            batchLabels = batchLabels[batchLabels == 0]
            print("batchLabels", batchLabels)

            if len(batchMasks) == 0 or batchMasks[0].sum() < 1000:
                print("没有检测到目标")
                # time.sleep(0.5)
                continue
            
            mask = batchMasks[0].astype(np.uint8) * 255
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=5)

            # depth_img[mask == 0] = 0
            # img[mask == 0] = 0
            
            cv2.imshow('img', img)
            cv2.imshow('depth_img', depth_img)
            cv2.imshow('mask', mask)
            # print(f"{Path(image_path).parent}/{Path(image_path).stem}_tag.png")

            # cv2.imwrite(f"{Path(image_path).parent}/{Path(image_path).stem}_tag.png", img_show)
            # cv2.imwrite(f"{Path(image_path).parent}/{Path(image_path).stem}_mask.png", mask)

            # target_pcd = o3d.geometry.PointCloud()
            # target_pcd.points = o3d.utility.Vector3dVector(np.asarray(target_pcd_.points))
            # target_pcd.transform(RT_camera_object)  # 将目标点云转换到相机坐标系

            # source_pcd = o3d.geometry.PointCloud()
            # _, points = cloudpoint_registration.depth_to_pointcloud(depth_img / 8000.0, intrinsic, mask, need_points=True)
            # source_pcd.points = o3d.utility.Vector3dVector(points)

            # coordinate = cloudpoint_registration.set_coordinate([0, 0, 0])  # 设置坐标轴原点
            # cloudpoint_registration.show_pcd([target_pcd, source_pcd, target_pcd_, coordinate]).run()
            # cloudpoint_registration.show_pcd([source_pcd]).run()
            print(depth_img.shape)
            _, points = cloudpoint_registration.depth_to_pointcloud(depth_img / 8000.0, intrinsic, mask, need_points=True)
            print(f"points shape: {points.shape}")
            if 1000 < points.shape[0] < 10000:
                
                np.savez(f'D:/workspace/datasets/pose-close-all2/{time_index}.npz', xyz=points, label=RT_camera_object)
                cv2.imwrite(f"D:/workspace/datasets/pose-close-all2/{time_index}_tag.png", img_show)
                cv2.imwrite(f"D:/workspace/datasets/pose-close-all2/{time_index}_color.png", img)
                cv2.imwrite(f"D:/workspace/datasets/pose-close-all2/{time_index}_depth.png", depth_img)
                cv2.imwrite(f"D:/workspace/datasets/pose-close-all2/{time_index}_mask.png", mask)
            
                time_index += 1

        # 可视化
        # depth_img = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # cv2.imshow("depth", depth_img)
        # cv2.imshow("color", img)

        # num_index = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        # cv2.imwrite(f"f"{Path(image_path).parent}/{num_index}_color.jpg", img)
        # cv2.imwrite(f"f"{Path(image_path).parent}/{num_index}_depth.png", depth_img)
        # cv2.imwrite(f"f"{Path(image_path).parent}/{num_index}_mask.png", mask)
        # f.writelines(f"{num_index} {rvec[0]:.2f} {rvec[1]:.2f} {rvec[2]:.2f} {tvec[0]:.2f} {tvec[1]:.2f} {tvec[2]:.2f}\n")

        ch = cv2.waitKey(1)

        if ch == 27:
            break

    cv2.destroyAllWindows()

    # 关闭相机
    depthView.shoutdown()
