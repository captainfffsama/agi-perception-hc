import open3d as o3d
import numpy as np
import random
import cv2
# icp 点云配准

class CloudpointRegistration:
    def __init__(self):

        self.colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]

    def apply_RT(self, pcd, RT):
        pcd.transform(RT)
        # 点云是浅拷贝, 所以source_pcd不需要被return
        
    def registration(self, source_pcd, target_pcd, init_transform):
        # 两个点云最好经过降采样预处理
        source_pcd = self.preprocess(source_pcd)
        target_pcd = self.preprocess(target_pcd)

        # 确保两个点云都有法向量
        if not source_pcd.has_normals():
            source_pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
        if not target_pcd.has_normals():
            target_pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
        
        # # 计算基于PCA的初始对齐
        # init_transform = self.compute_initial_alignment(source_pcd, target_pcd)

        # 多阶段ICP配准
        # 1. 点到点ICP（粗略配准）
        reg_p2p = o3d.pipelines.registration.registration_icp(
            source_pcd, target_pcd, max_correspondence_distance=0.05,
            init=init_transform, 
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100, relative_fitness=1e-6, relative_rmse=1e-6)
        )

        # 2. 点到面ICP（精细配准）
        reg_p2l = o3d.pipelines.registration.registration_icp(
            source_pcd, target_pcd, max_correspondence_distance=0.02,
            init=reg_p2p.transformation, 
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100, relative_fitness=1e-6, relative_rmse=1e-6)
        )

        T = reg_p2l.transformation
        Fitness = reg_p2l.fitness
        RMSE = reg_p2l.inlier_rmse
        # print("Final transformation:\n", T)
        # print(f"Fitness: {reg_p2p.fitness}, Inlier RMSE: {reg_p2p.inlier_rmse}")

        return T, Fitness, RMSE
    
    def preprocess(self, pcd, voxel_size=0.001):
        # 预处理（可选但推荐）
        # voxel_size 体素大小, 单位为米
        # 如果输入是NumPy数组，转换为PointCloud对象
        if isinstance(pcd, np.ndarray):
            pcd_o3d = o3d.geometry.PointCloud()
            pcd_o3d.points = o3d.utility.Vector3dVector(pcd)
            pcd = pcd_o3d
        # 体素下采样
        pcd_down = pcd.voxel_down_sample(voxel_size)
        
        # 估计法向量
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
        
        return pcd_down
    
    # @classmethod
    def show_pcd(self, pcds, window_name="Point Cloud", width=640, height=480, left=0, top=50, size=5):
        # pcds 是一个列表, 列表中每个元素是一个PointCloud对象, 或是单独一个PointCloud对象
        # show_pcd之后必须跟上.run(), 如 show_pcd(pcds).run(), 不然不会显示

        vis3 = o3d.visualization.Visualizer()
        vis3.create_window(window_name=window_name, width=width, height=height, left=left, top=top)
        opt = vis3.get_render_option()
        opt.point_size = size
        if isinstance(pcds, list):
            for i, pcd in enumerate(pcds):
                # if i < 2:
                #     vis3.add_geometry(pcd.paint_uniform_color(self.colors[i]))
                # else:
                vis3.add_geometry(pcd)
        else:
            vis3.add_geometry(pcds)
        
        return vis3
    
    import numpy as np

    def align_pca_axes(self, eigvecs):
        global_axes = np.eye(3)  # X, Y, Z
        similarity = np.abs(global_axes @ eigvecs)  # 3x3

        # 为每个 global axis 找最接近的 eigvecs 列索引（确保不重复）
        axis_map = [-1, -1, -1]
        used = set()
        for i in range(3):
            best = np.argmax(similarity[i])
            while best in used:
                similarity[i, best] = -1  # 避免冲突，贪心法
                best = np.argmax(similarity[i])
            axis_map[i] = best
            used.add(best)

        # 重新排列 eigvecs 的列顺序
        aligned = eigvecs[:, axis_map]

        # 确保方向一致：朝向正 X/Y/Z
        for i in range(3):
            if np.dot(aligned[:, i], global_axes[i]) < 0:
                aligned[:, i] = -aligned[:, i]

        # 强制保证右手系：z = x × y，并与当前 z 一致
        x, y, z = aligned[:, 0], aligned[:, 1], aligned[:, 2]
        z_new = np.cross(x, y)
        if np.dot(z_new, z) < 0:
            z_new = -z_new
        aligned[:, 2] = z_new

        return aligned

    # 计算基于PCA的初始对齐
    def compute_initial_alignment(self, source, target):
        # 计算重心
        source_center = source.get_center()
        target_center = target.get_center()
        
        # # 计算协方差矩阵
        # source_points = np.asarray(source.points)
        # target_points = np.asarray(target.points)
        
        # # 中心化点云
        # source_centered = source_points - source_center
        # target_centered = target_points - target_center
        
        # # 计算协方差矩阵
        # source_cov = np.dot(source_centered.T, source_centered)# / (source_points.shape[0] - 1)
        # target_cov = np.dot(target_centered.T, target_centered)# / (target_centered.shape[0] - 1)
        
        # # 计算特征值和特征向量
        # source_eigvals, source_eigvecs = np.linalg.eigh(source_cov)
        # target_eigvals, target_eigvecs = np.linalg.eigh(target_cov)

        # ---
        # 排序特征向量（按特征值降序）
        # source_idx = source_eigvals.argsort()[::-1]
        # target_idx = target_eigvals.argsort()[::-1]
        # source_eigvecs = source_eigvecs[:, source_idx]
        # target_eigvecs = target_eigvecs[:, target_idx]

        # source_eigvecs_aligned = self.align_pca_axes(source_eigvecs)
        # coordinate_frame_source = self.set_coordinate(source_center) # 获得一个坐标轴, 原点是 [0,0,0]
        # coordinate_frame_source.rotate(source_eigvecs_aligned, center=source_center)

        # target_eigvecs_aligned = self.align_pca_axes(target_eigvecs)
        # coordinate_frame_target = self.set_coordinate(target_center) # 获得一个坐标轴, 原点是 [0,0,0]
        # coordinate_frame_target.rotate(target_eigvecs_aligned, center=target_center)

        # self.show_pcd([source, target, coordinate_frame_source, coordinate_frame_target]).run()

        # 这里可视化PCA主轴分析
        # print(source_eigvecs)
        # print(target_eigvecs)

        # coordinate_frame_source = self.set_coordinate(source_center) # 获得一个坐标轴, 原点是 [0,0,0]
        # coordinate_frame_source.rotate(source_eigvecs, center=source_center)

        # coordinate_frame_target = self.set_coordinate(target_center) # 获得一个坐标轴, 原点是 [0,0,0]
        # coordinate_frame_target.rotate(target_eigvecs, center=target_center)
        # self.show_pcd([source, target, coordinate_frame_source, coordinate_frame_target]).run()

        # x_axis = source_eigvecs[:, 0]
        # y_axis = source_eigvecs[:, 1]
        # z_axis = np.cross(x_axis, y_axis)
        # # 重新正交化并组装右手系旋转矩阵
        # source_eigvecs = np.stack([x_axis, y_axis, z_axis], axis=1)
        # # 如果不是右手系（行列式为负），翻转 z 轴
        # if np.linalg.det(source_eigvecs) < 0:
        #     z_axis = -z_axis
        #     source_eigvecs = np.stack([x_axis, y_axis, z_axis], axis=1)
        
        # x_axis = target_eigvecs[:, 0]
        # y_axis = target_eigvecs[:, 1]
        # z_axis = np.cross(x_axis, y_axis)
        # # 重新正交化并组装右手系旋转矩阵
        # target_eigvecs = np.stack([x_axis, y_axis, z_axis], axis=1)
        # # 如果不是右手系（行列式为负），翻转 z 轴
        # if np.linalg.det(target_eigvecs) < 0:
        #     z_axis = -z_axis
        #     target_eigvecs = np.stack([x_axis, y_axis, z_axis], axis=1)

        # coordinate_frame_source = self.set_coordinate(source_center) # 获得一个坐标轴, 原点是 [0,0,0]
        # coordinate_frame_source.rotate(source_eigvecs, center=source_center)

        # coordinate_frame_target = self.set_coordinate(target_center) # 获得一个坐标轴, 原点是 [0,0,0]
        # coordinate_frame_target.rotate(target_eigvecs, center=target_center)
        # self.show_pcd([source, target, coordinate_frame_source, coordinate_frame_target]).run()

        # ---

        # 计算旋转矩阵
        # R = np.dot(target_eigvecs, source_eigvecs.T)
        # 绕x轴旋转Roll -22°
        # [1, 0, 0]
        # [0 cos, -sin]
        # [0 sin, cos]
        # R = np.array([
        #     [1, 0, 0], 
        #     [0, 0.927, 0.3746], 
        #     [0, -0.3746, 0.927]
        #     ])

        # y Pitch
        # [cos, 0, sin]
        # [0, 1, 0]
        # [-sin, 0, cos]

        # z Yaw
        # [cos, -sin, 0]
        # [sin, cos, 0]
        # [0, 0, 1]

        # # 确保是正交矩阵
        # U, S, Vh = np.linalg.svd(R)
        # R = np.dot(U, Vh)
        
        # 创建变换矩阵
        transform = np.identity(4)
        # transform[0:3, 0:3] = R
        transform[0:3, 3] = target_center - source_center
        
        return transform

    # 设置一个坐标轴(用于可视化)
    def set_coordinate(self, origin):
        coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.5,  # 坐标轴大小为物体最大尺寸的20%
            origin=origin  # 原点位置
        )
        # 设置坐标轴颜色：X轴红色，Y轴绿色，Z轴蓝色
        # 获取坐标轴的顶点和面
        vertices = np.asarray(coordinate_frame.vertices)
        triangles = np.asarray(coordinate_frame.triangles)
        # 创建新的顶点颜色数组
        vertex_colors = np.zeros((len(vertices), 3))
        # 根据顶点位置设置颜色
        for i, vertex in enumerate(vertices):
            # 检查顶点是否在X轴上（X坐标最大）
            if abs(vertex[0]) > abs(vertex[1]) and abs(vertex[0]) > abs(vertex[2]):
                vertex_colors[i] = [1, 0, 0]  # 红色
            # 检查顶点是否在Y轴上（Y坐标最大）
            elif abs(vertex[1]) > abs(vertex[0]) and abs(vertex[1]) > abs(vertex[2]):
                vertex_colors[i] = [0, 1, 0]  # 绿色
            # 检查顶点是否在Z轴上（Z坐标最大）
            elif abs(vertex[2]) > abs(vertex[0]) and abs(vertex[2]) > abs(vertex[1]):
                vertex_colors[i] = [0, 0, 1]  # 蓝色
            else:
                # 对于原点或连接点，设置为白色
                vertex_colors[i] = [1, 1, 1]
        coordinate_frame.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)

        return coordinate_frame

    def set_coordinate_depth(self, origin, intrinsic, T_inv):
        # 特殊点 - 抓取点
        if isinstance(origin, list):
            origin = np.array(origin)
        special_points = []
        point = origin
        special_points.append(point)
        point = origin + np.array([0.2, 0, 0]) # x轴
        special_points.append(point)
        point = origin + np.array([0, 0.2, 0]) # y轴
        special_points.append(point)
        point = origin + np.array([0, 0, 0.2]) # z轴
        special_points.append(point)

        # 创建Open3D抓取点点云
        pcd_special_points = o3d.geometry.PointCloud()
        pcd_special_points.points = o3d.utility.Vector3dVector(special_points)
        pcd_special_points.transform(T_inv)
        pcd_special_points_depths = self.pointcloud_to_depth(pcd_special_points, intrinsic)
        origin = pcd_special_points_depths[0][1:].astype(np.int32)
        axis = pcd_special_points_depths[1:, 1:].astype(np.int32)
        
        return origin, axis

    def depth_to_pointcloud(self, depth_img, intrinsic, mask=None, need_points=False):
        # 把深度图转换为点云
        h, w = depth_img.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_img
        x = (u - intrinsic['cx']) * z / intrinsic['fx']
        y = (v - intrinsic['cy']) * z / intrinsic['fy']
        valid = (z > 0.001) if mask is None else (z > 0.001) & (mask > 0)
        points = np.stack((x[valid], y[valid], z[valid]), axis=-1)
        pcd_o3d = o3d.geometry.PointCloud()
        pcd_o3d.points = o3d.utility.Vector3dVector(points)
        source_pcd = pcd_o3d
        if need_points:
            return source_pcd, points
        return source_pcd
    
    def xy_to_uvz(self, point, intrinsic, depth_img):
        # 把深度图转换为点云
        z = depth_img[point[1], point[0]]
        x = (point[0] - intrinsic['cx']) * z / intrinsic['fx']
        y = (point[1] - intrinsic['cy']) * z / intrinsic['fy']
        return x, y, z

    def get_cloud_points_center(self, points):
        x = points[:, 0].mean()
        y = points[:, 1].mean()
        z = points[:, 2].mean()
        return x, y, z
    
    def transform_to_base(self, points, RT):
        """
        将点云坐标从当前坐标系转换到基准坐标系
        
        参数:
            points: 点云坐标，可以是numpy数组或Open3D的PointCloud对象
            RT: 4x4变换矩阵
        
        返回:
            numpy.ndarray: 转换后的点云坐标
        """
        # 如果输入是Open3D的PointCloud对象，转换为numpy数组
        if isinstance(points, o3d.geometry.PointCloud):
            points = np.asarray(points.points)
        if isinstance(points, list):
            points = np.array(points)
        if len(points.shape) == 1:
            points = points.reshape(1, -1)
        # 添加齐次坐标
        ones = np.ones((points.shape[0], 1))
        points_homogeneous = np.hstack((points, ones))
        
        # 应用变换矩阵
        transformed_points = points_homogeneous @ RT.T
        
        return transformed_points[:, :3]
    
    def pointcloud_to_depth(self, points, intrinsic):
        """
        将点云坐标转换为深度图坐标
        
        参数:
            points: 点云坐标，可以是numpy数组或Open3D的PointCloud对象
            fx, fy: 相机焦距
            cx, cy: 相机主点坐标
        
        返回:
            numpy.ndarray: 深度图坐标，形状为(N, 3)，每行为(depth, u, v)
        """
        # 如果输入是Open3D的PointCloud对象，转换为numpy数组
        if isinstance(points, o3d.geometry.PointCloud):
            points = np.asarray(points.points)
        
        # 获取点云坐标
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        
        # 计算深度图坐标
        u = (x * intrinsic['fx'] / z) + intrinsic['cx']
        v = (y * intrinsic['fy'] / z) + intrinsic['cy']
        
        # 组合深度和像素坐标
        depth_coords = np.column_stack((u.astype(np.int32), v.astype(np.int32)))
        
        return depth_coords

    def draw_coordinate(self, color_image_copy, uv_s):
        for i in range(1, uv_s.shape[0]):
            if i == 1:
                color_image_copy = cv2.arrowedLine(color_image_copy, uv_s[0], uv_s[i], (0, 0, 255), 1)
                color_image_copy = cv2.putText(color_image_copy, f"x", uv_s[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1)
            elif i == 2:
                color_image_copy = cv2.arrowedLine(color_image_copy, uv_s[0], uv_s[i], (0, 255, 0), 1)
                color_image_copy = cv2.putText(color_image_copy, f"y", uv_s[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
            elif i == 3:
                color_image_copy = cv2.arrowedLine(color_image_copy, uv_s[0], uv_s[i], (255, 0, 0), 1)
                color_image_copy = cv2.putText(color_image_copy, f"z", uv_s[i], cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 1)

    def create_cuboid_with_surface_points(self, x_length=0.1, y_length=0.1, z_length=0.1, density=10000):
        """
        创建一个以原点为中心的长方体点云
        
        参数:
            x_length: 宽度（米）
            y_length: 高度（米）
            z_length: 深度（米）
            density: 点密度（每平方米点数）
        
        返回:
            open3d.geometry.PointCloud: 长方体表面点云
        """
        # 计算表面积
        surface_area = 2 * (x_length * y_length + x_length * z_length + y_length * z_length)
        
        # 计算总点数
        total_points = int(surface_area * density)
        
        # 生成随机点
        points = []
        
        # 计算偏移量，使长方体以原点为中心
        x_offset = -x_length/2
        y_offset = -y_length/2
        z_offset = 0
        
        # 上下
        for _ in range(int(total_points / 3)):
            # # 下
            # x = np.random.uniform(x_offset, x_offset + x_length)
            # y = np.random.uniform(y_offset, y_offset + y_length)
            # z = z_offset
            # points.append([x, y, z])
            
            # 上
            x = np.random.uniform(x_offset, x_offset + x_length)
            y = np.random.uniform(y_offset, y_offset + y_length)
            z = z_offset + z_length
            points.append([x, y, z])
        
        # 前后
        for _ in range(int(total_points / 3)):
            # 后
            x = x_offset
            y = np.random.uniform(y_offset, y_offset + y_length)
            z = np.random.uniform(z_offset, z_offset + z_length)
            points.append([x, y, z])
            
            # # 前
            # x = x_offset + x_length
            # y = np.random.uniform(y_offset, y_offset + y_length)
            # z = np.random.uniform(z_offset, z_offset + z_length)
            # points.append([x, y, z])
        
        # 左右
        for _ in range(int(total_points / 3)):
            # 右
            x = np.random.uniform(x_offset, x_offset + x_length)
            y = y_offset
            z = np.random.uniform(z_offset, z_offset + z_length)
            points.append([x, y, z])
            
            # 左
            x = np.random.uniform(x_offset, x_offset + x_length)
            y = y_offset + y_length
            z = np.random.uniform(z_offset, z_offset + z_length)
            points.append([x, y, z])
        
        # 转换为numpy数组
        points = np.array(points)
        
        # 创建Open3D点云对象
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # 估计法向量
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))

        return pcd

if __name__ == "__main__":

    import cv2

    intrinsic = {
        "fx": 390.5946044921875, "fy": 390.5946044921875, "cx": 318.7165222167969, "cy": 201.91709899902344,
        "fx_depth": 417.17425537109375, "fy_depth": 417.17425537109375, "cx_depth": 317.2719421386719, "cy_depth": 200.32754516601562
        }
    # 初始化
    cloudpoint_registration = CloudpointRegistration()

    # 读取点云, 也可以从numpy数组生成
    # source_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")
    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")

    # # 随机化一个旋转矩阵
    # RT = np.array([[ 0.50775107,  0.50914097, -0.69495634,  0.8018824 ],
    #                [-0.09485969,  0.83481438,  0.54229751, -0.70351088],
    #                [-0.85626543,  0.2094288,  -0.47217485,  0.59934669],
    #                [ 0.        ,  0.        ,  0.        ,  1.        ]])
    # # 把目标移动一下
    # target_pcd.transform(RT)

    # 可视化点云, 会阻塞
    # cloudpoint_registration.show_pcd([source_pcd, target_pcd]).run()

    depth_img = cv2.imread("resources/picture2/depth_img.png", cv2.IMREAD_UNCHANGED) / 8000.0
    mask = cv2.imread("resources/picture2/mask.png", cv2.IMREAD_UNCHANGED)

    source_pcd = cloudpoint_registration.depth_to_pointcloud(depth_img, intrinsic, mask)

    cloudpoint_registration.show_pcd([source_pcd, target_pcd]).run()

    # 进行配准, 这里会打印出配准结果RT, 和上面的RT对比一下就行
    RT, Fitness, RMSE = cloudpoint_registration.registration(source_pcd, target_pcd)

    # 应用配准结果
    cloudpoint_registration.apply_RT(source_pcd, RT)

    # 获得一个坐标轴, 原点是 [0,0,0]
    coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0])

    # 可视化配准后的点云
    cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()


