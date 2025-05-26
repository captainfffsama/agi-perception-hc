# agi-感知模块

## 特别注意

1. 目前ICP之前的粗配准是写死的, R矩阵为绕X轴旋转30度, T矩阵为中心点距离

---
## 感知模块待开发组件 


| 负责人 | 模块名称           | 输入                | 输出              | 进度|备注                                      |
|-|-|-|-|-|-|
| 暂 定 | 控制字解析模块 | json配置或者xml配置 | 各种控制条件 | 无 |细节未定 |
| 杜 超 | 图像获取模块       | RGBD传感器配置      | RGBD图           | 主视角相机测试完成|可能是多个相机 (list)                     |
| 张鸣磊 | 模型训练-掩码推理及后处理模块 | RGBD图              | 目标掩码区域      |单帧推理+后处理输出| 多帧需要确定 同一个target |
| 黄嘉祺 | 单帧点云预处理模块 (**重建/滤波/补全**)         | target掩码 区域+RGBD           | 点云结构          |JBF初步实现| 侧重空洞补全的实际质量, 到底是补到地面还是箱体            |
| 杜 超 | 模板配准模块           | 2组以上点云结构            | 6维位姿           | 特定相对位置下相对理论误差5mm以内|可能多个预设模板 (目前1个)                       |
|俞元杰|AI数据工程-服务器训练|数据收集管理|数据集|2W+料箱/2W公开原箱| 考虑密集对象和更大丰富度的数据集采集 |
|王臣臣|点云重建|多帧RGBD|精确点云数据|实验+精度提升| 考虑根据实际情况对源码进行调优 |
| 杜 超 | 位姿输出模块(**跨进程跨系统**)           | 点云+模板    |   抓取点6维位姿   | redis传输和数据格式初步约定 | 无 |
---

### 前期要求
1. 可解释,有依据
2. 输入输出明确
3. 稳定复现
4. 有问题及时沟通
---

### orin上运行
- 配置IP网段和相机一致
```
# 已经写在启动项里, 如有问题检查 ip
sudo ip addr add 192.168.10.1/24 dev eth0
sudo ip link set eth0 up
```


- 启动感知代码
```
cd /agibot/data/home/agi/agi-perception
python main.py
```

- 获取位姿
```
redis-cli
LRANGE thread_safe_queue 0 1
"[
1.0, 
0.7784558855062021, 0.227651081978922, -0.5849627502624334, 
0.014738538323134284, 0.9250295093838168, 0.37960924943586, 
-0.6275262622463408, 0.30413055032828334, -0.7167394216506883, 
0.5804889914519962, -0.6578281144952958, 0.6464262336092342, 
0.7557526208603383, -0.7327709882121366, 0.463693571269745, 
0.36652467810723727, -0.7401402573737038, 0.7774567023929153
]"
0 配准置信度 必须大于0.96以上
1-9 R矩阵[[1,2,3], [4,5,6], [7,8,9]]
10-12 T矩阵[1,2,3]
13-15 抓取点1
16-18 抓取点2
```

- 后台持续运行和杀死进程
```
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

---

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


## 工具集成

- [ ] [Set up project integrations](http://hc-agi-02/hc_agi_algorithm/agi-perception/-/settings/integrations)

## 团队合作

- [ ] [Invite team members and collaborators](https://docs.gitlab.com/ee/user/project/members/)
- [ ] [Create a new merge request](https://docs.gitlab.com/ee/user/project/merge_requests/creating_merge_requests.html)
- [ ] [Automatically close issues from merge requests](https://docs.gitlab.com/ee/user/project/issues/managing_issues.html#closing-issues-automatically)
- [ ] [Enable merge request approvals](https://docs.gitlab.com/ee/user/project/merge_requests/approvals/)
- [ ] [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## 测试和部署

使用 GitLab 中的内置持续集成。

- [ ] [Get started with GitLab CI/CD](https://docs.gitlab.com/ee/ci/quick_start/)
- [ ] [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/ee/user/application_security/sast/)
- [ ] [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/ee/topics/autodevops/requirements.html)
- [ ] [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/ee/user/clusters/agent/)
- [ ] [Set up protected environments](https://docs.gitlab.com/ee/ci/environments/protected_environments.html)


---

### 后续重点泛化性优化方向

1. 种类
2. 位姿
3. 堆叠

### 后续重点精度优化方向

