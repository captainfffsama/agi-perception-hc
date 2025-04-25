#coding=utf-8
import struct
import sys
import os
import onnxruntime

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append('3dpart/BerxelSdkDriver/')


from BerxelSdkDriver.BerxelHawkDefines import *
from BerxelSdkDriver.BerxelHawkFrame import *
from BerxelSdkDriver.BerxelHawkDevice import *
from BerxelSdkDriver.BerxelHawkContext import *

from BerxelSdkDriver.icp_process import *



import time
import datetime
import threading

import numpy as np
import cv2
import open3d as o3d


fx = 0.0
fy = 0.0
cx = 0.0
cy = 0.0

bFirst = True

def onnx_run(session, image, resize_H, resize_W, input_name, output_names, show_out_shape=False):
    
    image_infer = image.copy()
    image_infer = cv2.resize(image_infer, (resize_W, resize_H))
    image_infer = cv2.cvtColor(image_infer, cv2.COLOR_BGR2RGB)
    image_infer = np.array(image_infer).astype(np.float32) / 255.0
    image_infer = image_infer.transpose(2, 0, 1)
    image_infer = np.expand_dims(image_infer, axis=0)
    
    pred, proto = session.run(output_names, {input_name: image_infer})
    if show_out_shape:
        print(pred.shape)
        print(proto.shape)

    return pred, proto

class HawkDepth(object):

    def __init__(self):
        self.__context = None
        self.__device = None
        self.__deviceList = []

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

        # self.__device.setRegistrationEnable(True)
        # self.__device.setFrameSync(True)
        #self.__device.setSystemClock()

        self.__device.setDenoiseStatus(False)

        global  fx, fy, cx ,cy


        # 779.53955078125
        # 779.53955078125
        # 638.068603515625
        # 405.6641845703125

        # 834.5926513671875
        # 834.5926513671875
        # 619.0315551757812
        # 415.58343505859375

        # self.__device.setStreamMirror(True)

        #获取的是1280 * 800的相机内参，若是需要640的，可以除以2.
        #下列代码获取的是未配准的深度相机的内参，若深度图配准后，相机内参应该使用彩色相机内参 intrinsicParams.colorIntrinsicParams
        intrinsicParams = BerxelHawkDeviceIntrinsicParams()
        intrinsicParams = self.__device.getDeviceIntriscParams()

        fx = intrinsicParams.colorIntrinsicParams.fx / 2
        fy = intrinsicParams.colorIntrinsicParams.fy / 2
        cx = intrinsicParams.colorIntrinsicParams.cx / 2
        cy = intrinsicParams.colorIntrinsicParams.cy / 2

        print(fx)
        print(fy)
        print(cx)
        print(cy)


        # print(intrinsicParams.liteIrIntrinsicParams.fx)
        # print(intrinsicParams.liteIrIntrinsicParams.fy)
        # print(intrinsicParams.liteIrIntrinsicParams.cx)
        # print(intrinsicParams.liteIrIntrinsicParams.cy)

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

    def parse_camera_params(self, rotate_data, translation_data):
        # 解析旋转矩阵 (3x3)
        rotate_matrix = []
        for i in range(0, 36, 4):
            value = struct.unpack('f', rotate_data[i:i+4])[0]
            rotate_matrix.append(value)
        
        # 解析平移向量 (3x1)
        translation_vector = []
        for i in range(0, 12, 4):
            value = struct.unpack('f', translation_data[i:i+4])[0]
            translation_vector.append(value)
        
        return rotate_matrix, translation_vector

    # 3: read Frame

    def displayImage(self):

        hawkDepthFrame = self.__device.readDepthFrame(30)
        if hawkDepthFrame is None:
            return 1

        hawkColorFrame = self.__device.readColorFrame(30)
        if hawkColorFrame is None:
            self.__device.releaseFrame(hawkDepthFrame)
            return 1
        
        


        depthWidth  = hawkDepthFrame.getWidth()
        depthHeight = hawkDepthFrame.getHeight()
        depthFrameBuffer = hawkDepthFrame.getDataAsUint16()

        colorWidth = hawkColorFrame.getWidth()
        colorHeight = hawkColorFrame.getHeight()
        colorFrameBuffer = hawkColorFrame.getDataAsUint8()

        color_array = np.ndarray(shape=(colorHeight, colorWidth, 3), dtype=np.uint8, buffer=colorFrameBuffer)
        img = cv2.cvtColor(np.uint8(color_array), cv2.COLOR_BGR2RGB)

        depth_img = np.ndarray(shape=(depthHeight, depthWidth), dtype=np.uint16, buffer=depthFrameBuffer)
        depth_img_show = depth_img.copy()
        # depth_array_disp = ((depth_img / 10000.) * 255).astype(np.uint8)
        depth_img = depth_img / 8000.0

        cv2.namedWindow("Color", cv2.WINDOW_AUTOSIZE)
        cv2.imshow('Color', img)
        cv2.moveWindow('Color', 0, 0)

        cv2.namedWindow("Depth", cv2.WINDOW_AUTOSIZE)
        cv2.imshow('Depth', np.uint8(depth_array_disp))
        cv2.moveWindow('Depth', 0, 0)

        ch = 0xFF & cv2.waitKey(1000)

        if ch == 27 or ch == 81 or ch == 113:
            return -1
        
        if ch == ord('s'):
            cv2.imwrite("depth.png", depth_img)
            cv2.imwrite("color.png", img)

        self.__device.releaseFrame(hawkColorFrame)
        self.__device.releaseFrame(hawkDepthFrame)

        return 1

    def ShowFrame(self):

        print ("Sart Show Frame...")

        time.sleep(1)
        while 1:
            ret = self.displayImage()
            if ret != 1:
                break

        self.closeStream()
        self.clsoeDevice()
        return


    #4 : closeStream
    def closeStream(self):
        if self.__device is None:
            return  False

        ret = self.__device.stopStream(BerxelHawkStreamType.forward_dict['BERXEL_HAWK_DEPTH_STREAM'] | BerxelHawkStreamType.forward_dict['BERXEL_HAWK_COLOR_STREAM'] )

        if ret == 0:
            print("close stream succeed")
            # 在关闭流时分析抖动数据
            self.analyze_jitter()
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
    print('PyCharm')
    depthView = HawkDepth()
    depthView.StartTest()
