import cv2
import numpy as np
import matplotlib.pyplot as plt

class DepthRefiner:
    """
    用于深度图补全与平滑的处理类。
    提供形态学空洞填补与联合双边滤波两个步骤。
    """

    def __init__(self, morph_iterations=5, kernel_size=3,
                 bilateral_d=9, sigma_color=20, sigma_space=5):
        """
        构造函数，初始化处理参数。

        参数:
            morph_iterations (int): 形态学填补迭代次数。
            kernel_size (int): 膨胀核大小（如 3 表示 3x3）。
            bilateral_d (int): 联合双边滤波的窗口直径。
            sigma_color (float): 双边滤波中颜色空间的标准差。
            sigma_space (float): 双边滤波中空间距离的标准差。
        """
        self.morph_iterations = morph_iterations
        self.kernel_size = kernel_size
        self.bilateral_d = bilateral_d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def morphological_fill(self, depth):
        """
        使用形态学膨胀填补深度图中的空洞（NaN或0）。

        参数:
            depth (np.ndarray): 原始深度图，空洞以0或NaN表示。

        返回:
            np.ndarray: 填补后的深度图。
        """
        # 将 NaN 转换为 0，以便参与计算
        depth = np.where(np.isnan(depth), 0, depth).astype(np.float32)
        filled = depth.copy()

        # 创建结构元素（如3x3膨胀核）
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.kernel_size, self.kernel_size))

        for _ in range(self.morph_iterations):
            # 有效深度掩码（非0为有效像素）
            mask = (filled > 0).astype(np.uint8)

            # 对深度图进行膨胀
            dilated = cv2.dilate(filled, kernel)

            # 用膨胀值填补空洞区域，保留已有值
            filled = np.where(mask, filled, dilated)

        return filled

    def joint_bilateral_filter(self, guidance, depth):
        """
        使用联合双边滤波对填补后的深度图进行边缘保留平滑。

        参数:
            guidance (np.ndarray): 引导图像（灰度或RGB图）。
            depth (np.ndarray): 待平滑的深度图。

        返回:
            np.ndarray: 平滑后的深度图。
        """
        guidance = guidance.astype(np.float32)
        depth = depth.astype(np.float32)

        return cv2.ximgproc.jointBilateralFilter(
            guidance, depth,
            d=self.bilateral_d,
            sigmaColor=self.sigma_color,
            sigmaSpace=self.sigma_space
        )

    def refine(self, depth, guidance_image):
        """
        执行整体深度图处理流程：填补 → 平滑。

        参数:
            depth (np.ndarray): 原始深度图（含空洞）。
            guidance_image (np.ndarray): 引导图（灰度或RGB）。

        返回:
            tuple: (填补后的深度图, 平滑后的深度图)
        """
        # 步骤1：形态学填补
        filled_depth = self.morphological_fill(depth)

        # 步骤2：RGB 转灰度（如果需要）
        if guidance_image.ndim == 3 and guidance_image.shape[2] == 3:
            guidance_gray = cv2.cvtColor(guidance_image, cv2.COLOR_BGR2GRAY)
        else:
            guidance_gray = guidance_image

        # 步骤3：联合双边滤波
        filtered_depth = self.joint_bilateral_filter(guidance_gray, filled_depth)

        return filled_depth, filtered_depth

    @staticmethod
    def visualize(original, filled, refined, title='Depth Refinement Result'):
        """
        可视化三个阶段的深度图对比：原始、填补后、平滑后。

        参数:
            original (np.ndarray): 原始深度图。
            filled (np.ndarray): 填补后的深度图。
            refined (np.ndarray): 最终平滑后的深度图。
            title (str): 图像窗口标题。
        """
        plt.figure(figsize=(15, 5))

        images = [original, filled, refined]
        titles = ['Original Depth', 'After Morphological Fill', 'After Joint Bilateral Filter']

        for i in range(3):
            plt.subplot(1, 3, i + 1)
            plt.imshow(images[i], cmap='jet')  # 使用 jet 颜色映射增强深度对比
            plt.title(titles[i])
            plt.axis('off')

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()


# 入口判断
if __name__ == "__main__":
    """
    主函数：演示深度图补全与可视化流程。
    """
    # 读取深度图（注意格式必须是 float 类型）
    depth = cv2.imread("resources\picture\depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32)

    # 读取引导图（RGB 或灰度图都可以）
    guidance = cv2.imread("resources\picture\color.png")

    # 可选：将 0 设置为 NaN，统一空洞表示方式
    depth[depth == 0] = np.nan

    # 初始化深度处理器（可以自定义参数）
    refiner = DepthRefiner(morph_iterations=5, kernel_size=3)

    # 执行补全与平滑处理
    filled_depth, refined_depth = refiner.refine(depth, guidance)

    # 由于还没有完善jbf，所以目前只使用膨胀补全是完全正收益

    # 可视化三个阶段的对比效果
    DepthRefiner.visualize(depth, filled_depth, refined_depth)
