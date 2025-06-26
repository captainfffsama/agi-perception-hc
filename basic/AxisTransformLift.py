from basic.Pose3dUtils import *
from enum import IntEnum
import numpy as np


class AXIS_LEVEL(IntEnum):
    NONE_AXIS = -20 # 
    MAP_AXIS = -10 # 全局地图
    VEHICLE_AXIS = 0 # 地盘
    FRONT_CAM_AXIS = 10
    BACK_CAM_AXIS = 21
    LEFT_CAM_AXIS = 22
    RIGHT_CAM_AXIS = 23
    BODY_CAM_AXIS = 20
    LEFT_ARM_BASE_AXIS = 31
    RIGHT_ARM_BASE_AXIS = 32
    HEAD_CAM_AXIS = 30

class AxisTransformLift:
    def __init__(self):
        pose = Pose3D(0,0,0,0,0,0)
        self.__poseArr = np.empty(4,  dtype=object)
        self.__poseArr[0] = np.array([pose])
        self.__poseArr[1] = np.array([pose])
        self.__poseArr[2] = np.array([pose, pose, pose, pose])
        self.__poseArr[3] = np.array([pose, pose, pose])
        self.__poseWaistBottom2FrontCam = pose
        self.__poseBodyCam2Waist = pose
        self.__poseNeck2BodyCam = pose
        self.__poseHeadCam2Head = pose
        
    def __getAxisRelativePose(self, axis_level:AXIS_LEVEL):
        if axis_level.value < 0:
            return Pose3D(0,0,0,0,0,0)
        return self.__poseArr[int(axis_level.value/10)][axis_level.value%10]
    def __setAxisRelativePose(self, axis_level:AXIS_LEVEL, pose:Pose3D):
        if axis_level.value >= 0:
            self.__poseArr[int(axis_level.value/10)][axis_level.value%10] = pose
    
    def __getRelativePoseHight2Low(self, axis_level_high:AXIS_LEVEL, axis_level_low:AXIS_LEVEL):
        pose_from = self.__getAxisRelativePose(axis_level_high)

        result = pose_from
        next_level = AXIS_LEVEL(int(axis_level_high.value/10)*10 -10)
        while next_level.value >= int(axis_level_low.value/10)*10:
            result = self.__getAxisRelativePose(next_level)*result
            next_level = AXIS_LEVEL(next_level - 10)

        pose_to = self.__getAxisRelativePose(axis_level_low)
        return result / pose_to

    def getRelativePose(self, axis_level_from:AXIS_LEVEL, axis_level_to:AXIS_LEVEL):
        if axis_level_from.value/10 == axis_level_to.value/10:
            return self.__getAxisRelativePose(axis_level_from) / self.__getAxisRelativePose(axis_level_to)
        elif axis_level_from.value > axis_level_to.value:
            return self.__getRelativePoseHight2Low(axis_level_from, axis_level_to)
        elif axis_level_from.value < axis_level_to.value:
            return self.__getRelativePoseHight2Low(axis_level_to, axis_level_from).getInvPose()
        else:
            return Pose3D(0,0,0,0,0,0)
        
    def setVehiclePose(self, x, y, yaw_deg):
        vehiclePose = Pose3D(x, y, 0, yaw_deg, 0, 0)
        self.__setAxisRelativePose(AXIS_LEVEL.VEHICLE_AXIS, vehiclePose)
    def setFrontCam2VehicleCalib(self, pose_calib:Pose3D):
        self.__setAxisRelativePose(AXIS_LEVEL.FRONT_CAM_AXIS, pose_calib)
    def setBackCam2FrontCamCalib(self, pose_calib:Pose3D):
        self.__setAxisRelativePose(AXIS_LEVEL.BACK_CAM_AXIS, pose_calib)
    def setLeftCam2FrontCamCalib(self, pose_calib:Pose3D):
        self.__setAxisRelativePose(AXIS_LEVEL.LEFT_CAM_AXIS, pose_calib)
    def setRightCam2FrontCamCalib(self, pose_calib:Pose3D):
        self.__setAxisRelativePose(AXIS_LEVEL.RIGHT_CAM_AXIS, pose_calib)
    def setBodyCamWaistFrontCamCalib(self, pose_calib_frontcam2waistbottom:Pose3D, pose_calib_bodycam2waist:Pose3D):
        self.__poseWaistBottom2FrontCam = pose_calib_frontcam2waistbottom.getInvPose()
        self.__poseBodyCam2Waist = pose_calib_bodycam2waist
    def setWaistVar(self, lifting_height, pitch_var_deg):
        pose_waistvar2bottom = Pose3D(0, 0, lifting_height, 0, pitch_var_deg, 0)
        pose_BodyCam2FrontCam = self.__poseWaistBottom2FrontCam*pose_waistvar2bottom*self.__poseBodyCam2Waist
        self.__setAxisRelativePose(AXIS_LEVEL.BODY_CAM_AXIS, pose_BodyCam2FrontCam)
    def setBodyCam2LeftArmBaseCalib(self, pose_calib_bodycam2leftarmbase:Pose3D):
        self.__setAxisRelativePose(AXIS_LEVEL.LEFT_ARM_BASE_AXIS, pose_calib_bodycam2leftarmbase.getInvPose())
    def setBodyCam2RightArmBaseCalib(self, pose_calib_bodycam2Righttarmbase:Pose3D):
        self.__setAxisRelativePose(AXIS_LEVEL.RIGHT_ARM_BASE_AXIS, pose_calib_bodycam2Righttarmbase.getInvPose())
    def setHeadCamNeckBodyCamCalib(self, pose_calib_bodycam2neck:Pose3D, pose_calib_headcam2head:Pose3D):
        self.__poseNeck2BodyCam = pose_calib_bodycam2neck.getInvPose()
        self.__poseHeadCam2Head = pose_calib_headcam2head
    def setHeadVar(self, pitch_var_deg):
        pose_headvar2neck = Pose3D(0,0,0,0,pitch_var_deg,0)
        pose_HeadCam2BodyCam = self.__poseNeck2BodyCam*pose_headvar2neck*self.__poseHeadCam2Head
        self.__setAxisRelativePose(AXIS_LEVEL.HEAD_CAM_AXIS, pose_HeadCam2BodyCam)
    
    def get_rt(self, p3d: Pose3D):
        t_vec = p3d._pos.getArray().reshape(-1, 1)
        r_mat = p3d._orient._rotationMatrix
        RT_3x4 = np.hstack((r_mat, t_vec))  # 3x4
        RT = np.vstack((RT_3x4, np.array([[0, 0, 0, 1]])))  # 4x4
        return RT

        
if __name__ == '__main__':
    print("AxisTransformLift test")
    #第一步：创建AxisTransformLift对象，设置标定参数
    atfl = AxisTransformLift()
    atfl.setFrontCam2VehicleCalib(Pose3D(0.3215,0,0.275,-90,0,-90))   #前相机相对于车底盘
    #atfl.setBackCam2FrontCamCalib(Pose3D(11,0,0,0,0,0))   #后相机相对于前相机
    #atfl.setLeftCam2FrontCamCalib(Pose3D(12,0,0,0,0,0))   #左相机相对于前相机
    #atfl.setRightCam2FrontCamCalib(Pose3D(13,0,0,0,0,0))   #右相机相对于前相机
    atfl.setBodyCamWaistFrontCamCalib(Pose3D(0.706718, -0.001740, 0.082252,-91.318356, -0.982992, 2.836413), Pose3D(-0.083715, 0.000000, 0.109798, -90.786257, -0.136914, 0.001879))   #前相机-腰部-胸部相机标定结果
    atfl.setBodyCam2LeftArmBaseCalib(Pose3D(0.29911,0.0046122,-0.2803071,-90.2224, -0.455735, -94.2677))           #胸部相机相对于左手手臂基座
    atfl.setBodyCam2RightArmBaseCalib(Pose3D(0.2999,0.02109,-0.2764,-89.8953, 0.147941, -95.1454))           #胸部相机相对于右手手臂基座
    atfl.setHeadCamNeckBodyCamCalib(Pose3D(-0.260363, 0.002825, -0.311891,-88.348341, 0.925250, -143.996652), Pose3D(0.171577, 0.000000, -0.037970,-89.028194, 0.878450, -179.985100))      #胸部相机-脖子-头部相机标定结果
    
    #第二步：设置当前机器人定位，腰部的抬升和角度，头部的角度
    atfl.setVehiclePose(-10,0,0) # 车定位
    atfl.setWaistVar(0,0) # 升降
    atfl.setHeadVar(0) # 俯仰
    
    #第三步：可获取各个坐标系之间的相对pose
    print(atfl.getRelativePose(AXIS_LEVEL.HEAD_CAM_AXIS, AXIS_LEVEL.MAP_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.LEFT_ARM_BASE_AXIS, AXIS_LEVEL.MAP_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.BODY_CAM_AXIS, AXIS_LEVEL.MAP_AXIS))
    
    print(atfl.getRelativePose(AXIS_LEVEL.FRONT_CAM_AXIS, AXIS_LEVEL.MAP_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.BACK_CAM_AXIS, AXIS_LEVEL.MAP_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.VEHICLE_AXIS, AXIS_LEVEL.MAP_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.LEFT_CAM_AXIS, AXIS_LEVEL.RIGHT_ARM_BASE_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.RIGHT_ARM_BASE_AXIS, AXIS_LEVEL.RIGHT_CAM_AXIS))
    print(atfl.getRelativePose(AXIS_LEVEL.BACK_CAM_AXIS, AXIS_LEVEL.RIGHT_CAM_AXIS))
    
    
    
    
    