import open3d as o3d
import numpy as np
import random
# icp 点云配准

class CloudpointRegistration:
    def __init__(self):

        self.colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]

    def apply_RT(self, pcd, RT):
        pcd.transform(RT)
        # 点云是浅拷贝, 所以source_pcd不需要被return
        
    def registration(self, source_pcd_path, target_pcd_path):
        # 两个点云最好经过降采样预处理
        source_pcd_path = self.preprocess(source_pcd_path)
        target_pcd_path = self.preprocess(target_pcd_path)

        # 确保两个点云都有法向量
        if not source_pcd_path.has_normals():
            source_pcd_path.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
        if not target_pcd_path.has_normals():
            target_pcd_path.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
        
        # 计算基于PCA的初始对齐
        init_transform = self.compute_initial_alignment(source_pcd_path, target_pcd_path)

        # 多阶段ICP配准
        # 1. 点到点ICP（粗略配准）
        reg_p2p = o3d.pipelines.registration.registration_icp(
            source_pcd_path, target_pcd_path, max_correspondence_distance=0.1,
            init=init_transform, 
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50, relative_fitness=1e-6, relative_rmse=1e-6)
        )

        # 2. 点到面ICP（精细配准）
        reg_p2l = o3d.pipelines.registration.registration_icp(
            source_pcd_path, target_pcd_path, max_correspondence_distance=0.002,
            init=reg_p2p.transformation, 
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50, relative_fitness=1e-6, relative_rmse=1e-6)
        )

        T = reg_p2l.transformation
        print("Final transformation:\n", T)
        print(f"Fitness: {reg_p2p.fitness}, Inlier RMSE: {reg_p2p.inlier_rmse}")

        return T
    
    def preprocess(self, pcd, voxel_size=0.01):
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
    
    def show_pcd(self, pcds, window_name="Point Cloud", width=640, height=480, left=640, top=0, size=5):
        # pcds 是一个列表, 列表中每个元素是一个PointCloud对象, 或是单独一个PointCloud对象
        # show_pcd之后必须跟上.run(), 如 show_pcd(pcds).run(), 不然不会显示

        vis3 = o3d.visualization.Visualizer()
        vis3.create_window(window_name=window_name, width=width, height=height, left=left, top=top)
        opt = vis3.get_render_option()
        opt.point_size = size
        if isinstance(pcds, list):
            for i, pcd in enumerate(pcds):
                if i < 2:
                    vis3.add_geometry(pcd.paint_uniform_color(self.colors[i]))
                else:
                    vis3.add_geometry(pcd)
        else:
            vis3.add_geometry(pcds)
        
        return vis3
    
    # 计算基于PCA的初始对齐
    def compute_initial_alignment(self, source, target):
        # 计算重心
        source_center = source.get_center()
        target_center = target.get_center()
        
        # 计算协方差矩阵
        source_points = np.asarray(source.points)
        target_points = np.asarray(target.points)
        
        # 中心化点云
        source_centered = source_points - source_center
        target_centered = target_points - target_center
        
        # 计算协方差矩阵
        source_cov = np.dot(source_centered.T, source_centered)
        target_cov = np.dot(target_centered.T, target_centered)
        
        # 计算特征值和特征向量
        source_eigvals, source_eigvecs = np.linalg.eigh(source_cov)
        target_eigvals, target_eigvecs = np.linalg.eigh(target_cov)
        
        # 排序特征向量（按特征值降序）
        source_idx = source_eigvals.argsort()[::-1]
        target_idx = target_eigvals.argsort()[::-1]
        source_eigvecs = source_eigvecs[:, source_idx]
        target_eigvecs = target_eigvecs[:, target_idx]
        
        # 计算旋转矩阵
        R = np.dot(target_eigvecs, source_eigvecs.T)
        
        # 确保是正交矩阵
        U, S, Vh = np.linalg.svd(R)
        R = np.dot(U, Vh)
        
        # 创建变换矩阵
        transform = np.identity(4)
        transform[0:3, 0:3] = R
        transform[0:3, 3] = target_center - np.dot(R, source_center)
        
        return transform

    # 设置一个坐标轴(用于可视化)
    def set_coordinate(self, origin):
        coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.25,  # 坐标轴大小为物体最大尺寸的20%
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

    def depth_to_pointcloud(self, depth_img, mask=None):
        # 把深度图转换为点云
        h, w = depth_img.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_img
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        valid = (z > 0) if mask is None else (z > 0) & (mask > 0)
        points = np.stack((x[valid], y[valid], z[valid]), axis=-1)
        return points

if __name__ == "__main__":
    # 初始化
    cloudpoint_registration = CloudpointRegistration()

    # 读取点云, 也可以从numpy数组生成
    source_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")
    target_pcd = o3d.io.read_point_cloud("resources/model/registered_surface.ply")

    # 随机化一个旋转矩阵
    RT = np.array([[ 0.50775107,  0.50914097, -0.69495634,  0.8018824 ],
                   [-0.09485969,  0.83481438,  0.54229751, -0.70351088],
                   [-0.85626543,  0.2094288,  -0.47217485,  0.59934669],
                   [ 0.        ,  0.        ,  0.        ,  1.        ]])
    # 把目标移动一下
    target_pcd.transform(RT)

    # 可视化点云, 会阻塞
    # cloudpoint_registration.show_pcd([source_pcd, target_pcd]).run()

    # 进行配准, 这里会打印出配准结果RT, 和上面的RT对比一下就行
    RT = cloudpoint_registration.registration(source_pcd, target_pcd)

    # 应用配准结果
    cloudpoint_registration.apply_RT(source_pcd, RT)

    # 获得一个坐标轴, 原点是 [0,0,0]
    coordinate_frame = cloudpoint_registration.set_coordinate([0,0,0])

    # 可视化配准后的点云
    cloudpoint_registration.show_pcd([source_pcd, target_pcd, coordinate_frame]).run()


