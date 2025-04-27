# agi-感知模块

---
## 感知模块待开发组件 


| 负责人 | 模块名称           | 输入                | 输出              | 备注                                      |
|-|-|-|-|-|
| 暂 定 | 控制字解析模块 | json配置或者xml配置 | 各种控制条件 | 细节未定 |
| 暂 定 | 图像获取模块       | RGBD传感器配置      | RGBD图           | 可能是多个相机 (list)                     |
| 暂 定 | 掩码推理及后处理模块 | RGBD图              | 目标掩码区域      | 多帧需要确定 同一个target |
| 暂 定 | 单帧点云预处理模块 (**重建/滤波/补全**)         | target掩码 区域+RGBD           | 点云结构          | 多帧可以复用模板配准模块,因此这里不做多帧            |
| 暂 定 | 模板配准模块           | 2组以上点云结构            | 6维位姿           | 可能多个预设模板 (目前两个)                       |
| 暂 定 | 位姿输出模块(**跨进程跨系统**)           | 点云+模板    |   抓取点6维位姿   |  如何确定输出可靠程度 |
---
### 前期要求
1. 可解释,有依据
2. 输入输出明确
3. 稳定复现
4. 有问题及时沟通
---
## 项目启动

### 1. 配置本地git

    config配置
    ```bash
    git config --global user.name "your_name"
    git config --global user.email "your_email"
    ```
    hosts加入域名解析, 如果没有hosts文件, 自己建立一个, 如果是linux系统方法差不多
    ```bash
    C:\Windows\System32\drivers\etc\hosts
    120.26.150.43    hc-agi-02
    ```
    C:/Users/Admin/.ssh/config 配置
    ```
    Host hc-agi-02
        HostName 120.26.150.43
        User 名字
        Port 40022
    ```

### 2. 免密设置
    生成本地密钥
    ```bash
    ssh-keygen -t rsa -b 4096 -C "your_name"
    ```
    在服务器的 ```~/.ssh/authorized_keys``` 添加公钥, ```C:/Users/Admin/.ssh/id_rsa.pub```里面的内容全选, 注意是新的一行追加, 原先的不要删除.
    测试 ```ssh -T -p 40022 your_name@hc-agi-02```, 这一步应该不需要密码了, 因为已经添加了公钥了.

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

