[toc]

# agi-感知模块-V2

## 特别注意

1. 料箱的位置采用全局坐标, 相机 -> 地盘 -> 地图
2. 料箱数据分为粗和细, 首先发送粗略的方位, 用于给策略决定去拿哪个箱子
3. 精细位姿由策略发过来具体料箱的ID
4. 所有料箱在全局中进行跟踪

## 感知模块待开发组件 


| 负责人 | 模块名称                                | 输入 | 输出 | 进度 | 备注 |
| ------ | --------------------------------------- | ---- | ---- | ---- | ---- |
| 暂  定 | 控制字解析模块                          |      |      |      |      |
| 宋鸿章 | 多相机多线程图像获取                    |      |      | √    |      |
| 杜  超 | 位姿估计模型-及数据                     |      |      | √    |      |
| 张鸣磊 | 推理模型优化-多batch-分类模型           |      |      | √    |      |
| 俞元杰 | AI数据工程-服务器训练-分类模型          |      |      | √    |      |
| 黄嘉祺 | 单帧点云预处理模块 (**重建/滤波/补全**) |      |      | 测试 |      |
| 王臣臣 | 点云重建                                |      |      | 编译 |      |
| 杜  超 | 全局跟踪                                |      |      | √    |
| 杜  超 | 整合模块-位姿输出(**跨进程跨系统**)     |      |      | √    |      |


### 模块要求
1. 适配不同类型的料箱
2. 多个料箱的粗略位置
3. 特定料箱的精确位姿-ICP
4. 重建获取更精确的位姿
5. 使用点云预处理

# redis 存储格式
```json
{
    "camera_id": i, 
    "RT_camera_to_vehicle": RT_camera_to_vehicle, 
    "RT_camera_to_map": RT_camera_to_map, 
    "RT_box_to_camera_axis": None,
    "intrinsic": intrinsic, 
    "box_mask_id": j, 
    "xyz_to_vehicle": xyz_to_vehicle, 
    "xyz_to_map": xyz_to_map, 
    "cloud_point": cloud_point, 
    "source_pcd": source_pcd, 
    "crop_rgb": crop_rgb, 
    "crop_depth": crop_depth, 
    "counts": 2, 
    "RT_box_to_camera": None, 
    "category": None,
    "RT_box_to_map": None,
    "RT_box_to_vehicle": None
}
```
### orin上运行
- 启动感知代码
```python
cd /agibot/data/home/agi/agi-perception
python main.py
```

- 获取位姿, 获得的是json格式
```text
redis-cli
LRANGE thread_safe_queue 0 1

{
    0: [0, array([[1.011042, 0.063677, 0.113449]]), array([[6.011042, 5.063677, 5.113449]]), []],
    1: [1, array([[ 0.095263,  0.068925, -1.000761]]), array([[5.095263, 5.068925, 3.999239]]), [array([[ 0.90555 ,  0.447743, -0.016391, -0.10743 ],
        [ 0.05364 , -0.151263, -0.98681 , -0.022954],
        [-0.420835,  0.881275, -0.16105 , -0.025843],
        [ 0.      ,  0.      ,  0.      ,  1.      ]], dtype=float32), 4]],
    2: [2, array([[-6.736172,  0.561735, -0.807216]]), array([[-1.736172,  5.561735,  4.192784]]), []],
    3: [3, array([[-0.850855,  0.509868,  6.597196]]), array([[ 4.149145,  5.509868, 11.597196]]), []],
    4: [4, array([[5.444474, 4.451928, 0.831263]]), array([[10.444474,  9.451928,  5.831263]]), []],
    5: [5, array([[5.482073, 4.747971, 0.836495]]), array([[10.482073,  9.747971,  5.836495]]), []],
}
# 其中, 编号为1的料箱为重点目标, 有详细的位姿和类别输出
```

- 后台持续运行和杀死进程
```bash
nohup python main.py > output.log 2>&1 &
pkill -f "python main.py"
```

## 项目启动

### 1. 配置git

这部分在test/阿里云git和ssh配置.md

### 2. 免密设置
    

### 3. 克隆代码
```bash
git clone git@hc-agi-02:hc_agi_algorithm/agi-perception.git
```

然后切换到新分支, 一般是要完成什么功能, 尽可能清晰
```bash
git checkout -b new_name
```

开发完成之后, 推送到云端
```bash
git push
```
    
### 4. 申请合并
assigned 可以写自己, reviewer 工具情况, 自己的模块更新了会对谁有影响, 也可以写自己.

完成功能合并之后, 一般云端的分支会自动删除, 但是本地的还会保留, 此时本地应切换回 main 分支, 同时与远程同步.

```bash
# 1. 切换回主分支
git checkout main

# 2. 拉取主分支最新代码（保持与远程同步）
git pull origin main

# 3. 创建新的功能分支
git checkout -b feature-new

# 4. 开始新的功能的开发
...

# 5. 也删除已合并的本地分支
git branch -d feature-x  # 如果你不确定是否已经合并，建议用 -d（不是 -D）安全一些。
```

### 5. 处理合并

## 前期协同

**及时沟通库, 插件的版本**

前期先完成模块的主要功能, 一般情况是要求封装在class里面, 对于供别的模块调用的接口函数, 须明输入和返回

必要情况下, 重要函数或者逻辑 (如博升sdk获取视频等), 须在test提供历程, 所需资源放置于resource中

``` python
class module:

    def fun(self, input, f)
        # 输入
        # input: [3, h, w] numpy数组
        # f: [fx, fy, cx, cy] 相机内参
        # 输出
        # output: [[x, y, z] * n ] 点云列表

        return output

```


## 模块使用方法

## 模块测试结果

测试可以现在 xxx.py 文件下面先构建 
```python
if __name__ == "__main__":
    # test_code
    print()
```
进行局部测试


### 后续重点泛化性优化方向

1. 所有种类
2. 精确位姿
3. 空间障碍物感知


