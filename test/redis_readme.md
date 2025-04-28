
## Windows系统安装Redis（推荐使用安装包）：

```
# 1. 下载Redis Windows版本
# 访问：https://github.com/microsoftarchive/redis/releases
# 下载最新版本的 Redis-x64-xxx.msi 安装包

# 2. 运行安装包
# - 选择安装路径（默认 C:\Program Files\Redis）
# - 选择是否添加到系统环境变量
# - 选择是否安装为Windows服务

# 3. 验证安装
# 打开命令提示符
redis-cli
ping  # 如果返回 PONG 表示安装成功
```

## Linux系统安装Redis（以Ubuntu为例）：

```
# 1. 更新包管理器
sudo apt update

# 2. 安装Redis
sudo apt install redis-server

# 3. 启动Redis服务
sudo systemctl start redis-server

# 4. 设置开机自启
sudo systemctl enable redis-server

# 5. 检查Redis状态
sudo systemctl status redis-server

# 6. 测试Redis
redis-cli
ping  # 如果返回 PONG 表示安装成功
```

## 基本配置（所有系统通用）：

```
# 配置文件位置：
# Windows: C:\Program Files\Redis\redis.windows.conf
# Linux: /etc/redis/redis.conf
# macOS: /usr/local/etc/redis.conf

# 常用配置项：
bind 127.0.0.1        # 绑定IP地址
port 6379            # 端口号
requirepass your_password  # 设置密码
maxmemory 100mb      # 最大内存限制
```


## 使用Python连接Redis：

```
# 1. 安装Python Redis客户端
pip install redis

# 2. 测试连接
import redis

# 创建连接
r = redis.Redis(
    host='localhost',
    port=6379,
    password='your_password',  # 如果有密码
    decode_responses=True  # 自动解码响应
)

# 测试连接
try:
    r.ping()
    print("Redis连接成功")
except redis.ConnectionError:
    print("无法连接到Redis服务器")
```

## 常见问题解决：

```
# 1. 端口被占用
# 检查端口占用
netstat -ano | findstr 6379  # Windows
netstat -tulpn | grep 6379   # Linux/macOS

# 2. 服务无法启动
# 检查日志文件
# Windows: C:\Program Files\Redis\logs\redis.log
# Linux: /var/log/redis/redis-server.log
# macOS: /usr/local/var/log/redis.log

# 3. 连接被拒绝
# 检查防火墙设置
# 检查bind配置
# 检查密码是否正确
```

## 性能优化配置：

```
# 编辑配置文件
# 内存管理
maxmemory 100mb
maxmemory-policy allkeys-lru

# 持久化配置
save 900 1
save 300 10
save 60 10000

# 连接池配置
maxclients 10000
timeout 0
tcp-keepalive 300
```

## 监控和管理：

```
# 查看Redis信息
redis-cli info

# 查看内存使用
redis-cli info memory

# 查看客户端连接
redis-cli client list

# 查看慢查询
redis-cli slowlog get
```

## 卸载Redis：

```
# Windows:
# 1. 通过控制面板卸载
# 2. 或运行安装包选择卸载

# Linux (Ubuntu):
sudo apt remove redis-server
sudo apt autoremove

# macOS:
brew uninstall redis
brew cleanup
```

## 安装完成之后启动服务

redis-server --service-start
redis-server --service-stop
redis-server --service-uninstall



