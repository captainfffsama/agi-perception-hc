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
    
    while True:
        img, depth_img = depthView.get_ready_frame()

        depth_img = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        cv2.imshow('img', img)
        cv2.imshow('depth_img', depth_img)
        
        ch = cv2.waitKey(1)

        if ch == 27:
            break

    cv2.destroyAllWindows()

    # 关闭相机
    depthView.shoutdown()
