# Jetson环境配置(by 张鸣磊)


## jeckpack: 6.1

1. 已有环境
tensorRT10.3.0

2. 需要安装的环境

### torch
      
https://developer.nvidia.com/embedded/downloads 下载torch==2.5.0版本（jetpack6.1对应版本）

用 pip install 安装即可，如果遇到报错：

ImportError: libcusparseLt.so.0: cannot open shared object file: No such file or directory

说明缺少cuSPARSELt，使用以下指令安装：

wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install libcusparselt0 libcusparselt-dev

### torchvision

torchvision需要源码进行安装：


sudo apt-get install libjpeg-dev zlib1g-dev libpython3-dev libopenblas-dev libavcodec-dev libavformat-dev libswscale-dev
wget https://codeload.github.com/pytorch/vision/tar.gz/refs/tags/v0.20.0
tar zvxf v0.20.0
cd vision-0.20.0
export BUILD_VERSION=0.20.0
_GLIBCXX_USE_CXX11_ABI=0 python3 setup.py install

如果有权限报错问题，根据报错修改一些文件夹的权限：

sudo chmod 777 -R /usr/local/lib/python3.10/dist-packages/ 
sudo chmod 777 -R /usr/local/bin/

安装成功后再修改回来：

sudo chmod 755 -R /usr/local/lib/python3.10/dist-packages/ 
sudo chmod 755 -R /usr/local/bin/

### pycuda

配置cuda环境变量，如果已有配置则不用管


export PATH=/usr/local/cuda/bin:$PATH
export CUDA_ROOT=/usr/local/cuda 

pip install pycuda==2025.1安装