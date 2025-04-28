### 1. 配置本地git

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



### 2. 阿里云服务器登录免密设置
    
    在服务器的 ```~/.ssh/authorized_keys``` 添加公钥, ```C:/Users/Admin/.ssh/id_rsa.pub```里面的内容全选, 注意是新的一行追加, 原先的不要删除(如果有的话).

    测试 ```ssh -T -p 40022 duchao@hc-agi-02```, 这一步应该不需要密码了, 因为已经添加了公钥了.
    会提示
    ```
        Welcome to Alibaba Cloud Elastic Compute Service !
        Authorized users only.  All activity may be monitored and reported
    ```
