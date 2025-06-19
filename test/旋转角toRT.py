
from scipy.spatial.transform import Rotation
import numpy as np
import cv2

np.set_printoptions(precision=6, suppress=True)

# 1. 定义欧拉角（单位为度）
euler_deg = [0, 0, 30]  # 旋转角度，单位为度
# 2. 转换为旋转矩阵
rot = Rotation.from_euler('xyz', euler_deg, degrees=True)
R_mat = rot.as_matrix()  # 3x3

# 3. 定义平移向量
t_vec = np.array([[0], [0.7], [0]])  # 3x1

# 4. 构建 [R | t] 矩阵
RT_3x4 = np.hstack((R_mat, t_vec))  # 3x4

# 5. 扩展为 4x4 齐次变换矩阵
RT_4x4 = np.vstack((RT_3x4, np.array([[0, 0, 0, 1]])))  # 4x4

print("RT matrix (4x4):\n", RT_4x4)
