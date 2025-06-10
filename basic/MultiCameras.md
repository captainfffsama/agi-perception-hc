## 多相机库

## 数据结构

### 相机参数和顺序

定义相机如下，相机位置固定，`IP`地址和端口号需要根据实际情况修改：

| 序号 |  相机类型   | 接口类型 | 相机位置 |     分辨率      |  `IP`/端口号   |
| :--: | :---------: | :------: | :------: | :-------------: | :------------: |
|  0   |  `berxel`   | 百兆网口 |   头部   | $640\times 400$ | `192.168.2.10` |
|  1   |  `berxel`   | 百兆网口 |   胸部   | $640\times 400$ | `192.168.2.11` |
|  2   |  `berxel`   | 百兆网口 |   左臂   | $640\times 400$ | `192.168.2.12` |
|  3   |  `berxel`   | 百兆网口 |   右臂   | $640\times 400$ | `192.168.2.13` |
|  4   | `angstrong` | `USB2.0` | 底盘：前 | $640\times 480$ |   一：`2.3`    |
|  5   | `angstrong` | `USB2.0` | 底盘：后 | $640\times 480$ |   二：`4.1`    |
|  6   | `angstrong` | `USB2.0` | 底盘：左 | $640\times 480$ |   三：`4.4`    |
|  7   | `angstrong` | `USB2.0` | 底盘：右 | $640\times 480$ |   四：`4.3`    |

### 获取相机`ID`

运行`~/Programs/MultiCamera/build/get_camera_id`程序，可以获取已连接的`berxel`和`angstrong`相机的`ID`，依次插拔每个相机，并运行该程序便可以获取相机和`ID`的对应关系。

```shell
cd ~/Programs/MultiCamera/build
./get_camera_id
```



## `Python`接口

需要两个文件：`multi_camera_module.so`和`hp60c.json`，其中`multi_camera_module.so`和实际调用的`python`文件（假设为`python_example.py`）在同一文件夹中，`hp60c.json`记住路径即可。

在`python_example.py`中修改

* `config_file`：实际的路径`hp60c.json`。

* `configs`：需要打开的相机参数列表：

  * `enabled`：是否打开该相机，`True`或者`False`；

  * `type`：相机类型，`berxel`或者`angstrong`；
  * `id`：相机`ID`，`berxel`相机为`IP`地址，`angstrong`相机为端口号；
  * `other`：其他参数，`berxel`相机可以为空，`angstrong`相机为相机配置文件地址，如`/home/mic-733ao/Documents/hp60c.json`；
  * `width`：图像宽，`berxel`和`angstrong`相机都为`640`；
  * `height`：图像高，`berxel`相机为`400`，`angstrong`相机为`480`。

终端运行下述指令即可打开相机，在图像窗口按`q`或者终端按`ctrl+C`退出。

```shell
python python_example.py
```

**注意：**

|        |              `berxel`博升相机               | `angstrong`安思疆相机 |
| :----: | :-----------------------------------------: | :-------------------: |
| 彩色图 |                  `BGR`格式                  |       `RGB`格式       |
| 深度图 | 前$13$位表示整数部分<br>后$3$位表示小数部分 |      单位为`1mm`      |
|  帧率  |                   `30fps`                   |       `12.5fps`       |

**`berxel`博升相机深度图转换为深度值**

每帧`Raw`数据共$16$位,前面$13$位为整数部分，单位是`1mm`，后面$3$位为小数部分，单位是`0.125mm`，转换步骤如下：
① 获取$16$位深度数据：`uint16_t depthOri = pDepth[i]; //pDepth代表深度数据指针`
② 获取整数部分：`float depthFront = depthOri >> 3;`
③ 获取小数点部分：`float depthTail = (depthOri & 0x0007)/8;`
④ 完整深度值：`float depth = depthFront + depthTail;`

