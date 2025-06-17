## 1. 配置本地git

    1. hosts加入域名解析, 如果没有hosts文件, 自己建立一个, 如果是linux系统方法差不多

        ```
        C:\Windows\System32\drivers\etc\hosts
        120.26.150.43    hc-agi-02
        ```

    2. config配置, 建议全称小写

        ```
        git config --global user.name "duchao"
        git config --global user.email "duchao@.com"
        ```
    
    3. C:/Users/Admin/.ssh/config 配置
        ```
        Host hc-agi-02
            HostName 120.26.150.43
            User duchao
            Port 40022
        ```
    4. 生成本地密钥
        ```
        ssh-keygen -t rsa -b 4096 -C "duchao"
        ```

    5. 添加公钥到gitlab的SSH KEY, 位置在头像-set profile- SSH KEY
        ```
        C:/Users/Admin/.ssh/id_rsa.pub
        ```



## 2. 阿里云服务器登录免密设置
    
    在服务器的 ```~/.ssh/authorized_keys``` 添加公钥, ```C:/Users/Admin/.ssh/id_rsa.pub```里面的内容全选, 注意是新的一行追加, 原先的不要删除(如果有的话).

    测试 ```ssh -T -p 40022 duchao@hc-agi-02```, 这一步应该不需要密码了, 因为已经添加了公钥了.
    会提示
    ```
        Welcome to Alibaba Cloud Elastic Compute Service !
        Authorized users only.  All activity may be monitored and reported
    ```



## 在01和03拉取02号git上的代码设置

### 1. 设置git config
```
    git config --global user.name "duchao"
    git config --global user.email "duchao@.com"
```
### 2. hosts加入域名解析

- 位置 cat /etc/hosts
```
127.0.0.1 localhost

120.26.150.43    hc-agi-02
10.0.2.35    hc-agi-02
```

### 3. 配置本地 ~/.ssh/config
方便自动登录, **注意这里要写内网ip**
如果不知道内网ip, 可以登录进去 ifconfig 查看
这里查到是 10.0.2.35

```
    vi ~/.ssh/config
    Host hc-agi-02
        HostName 10.0.2.35
        User duchao
        Port 40022
```
### 4. 配置免密clone
生成本地密钥
```
    ssh-keygen -t rsa -b 4096 -C "duchao"
```
添加公钥到gitlab的SSH KEY, 位置在头像-set profile- SSH KEY
```
~/.ssh/id_rsa.pub
```

### 5. 测试链接和克隆
```
ssh -T git@hc-agi-02 -p 40022
git clone git@hc-agi-02:hc_agi_algorithm/agi-perception.git
```




