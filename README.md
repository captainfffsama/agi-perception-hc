# agi-感知模块

---
| 感知模块组件 |
|--------------------------------------------------------------------------------|

| 模块名称           | 输入                | 输出              | 备注                                      |
|--------------------|---------------------|-------------------|-------------------------------------------|
| 控制字解析模块 | json配置或者xml配置 | 各种控制条件 | 细节未定 |
| 图像获取模块       | RGBD传感器配置      | RGBD图           | 可能是多个相机 (list)                     |
| 掩码推理及后处理模块 | RGBD图              | 目标掩码区域      | 多帧需要确定 同一个target |
| 单帧点云预处理模块 (**重建/滤波/补全**)         | target掩码 区域+RGBD           | 点云结构          | 多帧可以复用模板配准模块,因此这里不做多帧            |
| 模板配准模块           | 2组以上点云结构            | 6维位姿           | 可能多个预设模板 (目前两个)                       |
| 位姿输出模块(**跨进程跨系统**)           | 点云+模板    |   抓取点6维位姿   |  如何确定输出可靠程度 |
---

## 启动

- 1. 生成本地密钥 ```ssh-keygen -t rsa -b 4096 -C "名字"```.

- 2. ```C:\Windows\System32\drivers\etc\hosts``` 加入域名解析 ```120.26.150.43    hc-agi-02``` 如果没有hosts文件, 自己建立一个.
.
- 3. 在服务器的 ```~/.ssh/authorized_keys``` 添加公钥, ~/.ssh/idrsa_pub或者里面的内容注意是新的一行追加.

- 4. 测试 ```ssh -T -p 40022 名字@hc-agi-02```, 这一步应该不需要密码了, 因为已经添加了公钥了.
- 5. git clone git@hc-agi-02:hc_agi_algorithm/agi-perception.git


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

***

## 模块使用方法

## 模块测试结果
