import os
import cv2
import numpy as np
from glob import glob
from typing import Tuple, Callable, Any, List, Dict
from collections import namedtuple, OrderedDict

import torch
from torch.nn import functional as F

import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))


class TRTEngine:
    def __init__(self, 
                 onnx_file_path: str, 
                 engine_file_path: str, 
                 fp16_mode: bool=False, 
                 int8_mode: bool=False, 
                 image_dir: str="", 
                 cache_file: str="", 
                 input_shape: Tuple[int, int, int, int]=(5, 3, 320, 512), 
                 use_dynamic_batch: bool=False,
                 dynamic_batch: Tuple[int, int, int]=(1, 2, 8), 
                 preprecess_fun: Callable=None):
        """
        初始化参数
        
        参数:
            onnx_file_path (str): 输入的 ONNX 文件路径
            engine_file_path (str): 输出的 TensorRT 引擎文件路径
            fp16_mode (bool): 是否启用 FP16 模式
            int8_mode (bool): 是否启用 INT8 模式, 如果同时启动 FP16 和 INT8, 则优先使用 INT8
            image_dir (str): 校准数据集路径
            cache_file (str): 缓存保存路径
            input_shape (Tuple[int, int, int, int]): 预设推理尺寸
            use_dynamic_batch (bool): 是否使用动态batch
            dynamic_batch (Tuple[int, int, int]): 动态batch的min,opt,max设置
            preprecess_fun (Callable): 预处理函数, 用于量化处理数据
        """
        cuda.init()
        self.ctx = cuda.Device(0).make_context()

        self.onnx_file_path = onnx_file_path
        self.engine_file_path = engine_file_path
        self.fp16_mode = fp16_mode
        self.int8_mode = int8_mode
        self.image_dir = image_dir
        self.cache_file = cache_file
        self.input_shape = input_shape
        self.use_dynamic_batch = use_dynamic_batch
        self.dynamic_batch = dynamic_batch
        self.preprecess_fun = preprecess_fun
        if self.int8_mode:
            assert os.path.exists(self.image_dir)
        self.logger = trt.Logger(trt.Logger.WARNING)

        self.engine = None
        self.context = None
        self.runtime = None
        self.device = "cuda:0"

        # 准备输入输出缓冲区
        self.bindings = OrderedDict()
        self.binding_addrs = OrderedDict()
        self.input_names = set()
        self.output_names = []
        
        self.initlize_trt()
        
    def build_engine_from_onnx(self):
        """
        将 ONNX 模型转换为 TensorRT 引擎并序列化保存
        """
        try:
            # 初始化 TensorRT 构建器和网络
            builder = trt.Builder(self.logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, self.logger)
            
            # 读取 ONNX 文件
            with open(self.onnx_file_path, 'rb') as model:
                if not parser.parse(model.read()):
                    print("Failed to parse the ONNX file.")
                    for error in range(parser.num_errors):
                        print(parser.get_error(error))
                    return None
            
            # 构建配置
            config = builder.create_builder_config()

            # 设置工作空间（只和构建引擎有关，与推理无关）
            workspace = 1 << 30 # 1GB
            if self.use_dynamic_batch:
                if self.dynamic_batch[2] >= 16:
                   workspace = 32 * workspace  # 32G
            else:
                if self.input_shape[0] >= 16:
                    workspace = 32 * workspace # 32G
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)  

            # 设置动态batch
            if self.use_dynamic_batch:
                profile = builder.create_optimization_profile()
                # 设置各输入batch
                for i in range(network.num_inputs):
                    input_tensor = network.get_input(i)
                    input_shape = input_tensor.shape
                    
                    # 设置动态范围 (最小batch, 最优batch, 最大batch)
                    min_shape = (self.dynamic_batch[0],) + input_shape[1:]
                    opt_shape = (self.dynamic_batch[1],) + input_shape[1:]
                    max_shape = (self.dynamic_batch[2],) + input_shape[1:]
                    
                    profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
                config.add_optimization_profile(profile)

            if self.int8_mode and builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                
                # 创建图片校准器
                calibrator = INT8Calibrator(
                    image_dir=self.image_dir,
                    input_shape=self.input_shape,
                    cache_file=self.cache_file,
                    preprocess_func=self.preprecess_fun
                )
                config.int8_calibrator = calibrator
            elif self.fp16_mode and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            
            # 构建引擎
            print("Wait for a while to build engine...")
            serialized_engine = builder.build_serialized_network(network, config)
            
            # 保存序列化引擎到文件
            with open(self.engine_file_path, 'wb') as f:
                f.write(serialized_engine)
            
            print("TensorRT engine has been serialized and saved to:", self.engine_file_path)
            
            return 0
        except Exception as e:
            print(f"Error building engine: {e}")
            return -1

    def load_engine_from_file(self):
        """
        从文件加载序列化的 TensorRT 引擎
        """
        try:
            # 创建运行时
            self.runtime = trt.Runtime(self.logger)
            
            # 从文件加载引擎
            with open(self.engine_file_path, 'rb') as f:
                engine_data = f.read()
            
            # 反序列化引擎
            self.engine = self.runtime.deserialize_cuda_engine(engine_data)

            # 创建context
            self.context = self.engine.create_execution_context()

            print("TensorRT engine has been deserialized from", self.engine_file_path)

            return 0
        except Exception as e:
            print(f"Error loading engine: {e}")
            return -1
    
    def initlize_trt(self):
        """
        初始化trt
        """
        # 构建并序列化引擎
        if not os.path.exists(self.engine_file_path):
            res = self.build_engine_from_onnx()
        else:
            res = 0
        
        if res == -1:
            return res
        
        res = self.load_engine_from_file()

        if res == -1:
            return res
        
        # 获取绑定信息的正确方式（TensorRT 10+）
        for binding in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(binding)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = self.engine.get_tensor_shape(name)
            
            # 动态batch处理
            if shape[0] == -1:
                shape[0] = 1 if not self.dynamic_batch else self.input_shape[0]
            
            im = torch.Tensor(np.empty(shape, dtype=dtype)).to(self.device)
            self.bindings[name] = Binding(name, dtype, shape, im, int(im.data_ptr()))
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.add(name)

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)

        self.binding_addrs = OrderedDict((n, d.ptr) for n, d in self.bindings.items())

    def set_binding_shape(self, batch_size):
        """
        设置动态batch的输入形状
        
        参数:
            batch_size (int): 当前batch大小
        """
        if not self.dynamic_batch:
            return
            
        # 设置输入形状
        for binding in self.bindings.values():
            shape = list(binding.shape)
            shape[0] = batch_size

            if self.engine.get_tensor_mode(binding.name) == trt.TensorIOMode.INPUT:
                self.context.set_input_shape(binding.name, shape)

            # 更新绑定数据
            im = torch.Tensor(np.empty(shape, dtype=binding.dtype)).to(self.device)
            self.bindings[binding.name] = Binding(binding.name, binding.dtype, shape, im, int(im.data_ptr()))
            self.binding_addrs[binding.name] = int(im.data_ptr())
            

    def infer(self, 
              input_dict: Dict[str, np.ndarray],
              ) -> List[torch.Tensor]:
        """
        执行推理
        
        参数:
            input_data (Dict[str, np.ndarray]): 输入字典, 一般包含图像和其他信息，图像shape为BCHW
            
        返回:
            outputs (List[torch.Tensor]): 输出数据列表
        """
        # 获取batch size
        batch_size = len(list(input_dict.values())[0])
        
        # 设置动态batch形状
        if self.dynamic_batch:
            self.set_binding_shape(batch_size)

        # 设置每个输入
        for input_name in self.input_names:
            input_data = torch.Tensor(input_dict[input_name]).to(self.device)
            self.binding_addrs[input_name] = int(input_data.data_ptr())
        
        # 调用计算核心执行计算过程
        self.ctx.push()
        self.context.execute_v2(list(self.binding_addrs.values()))
        outputs = [self.bindings[x].data for x in sorted(self.output_names)]
        self.ctx.pop()
        return outputs
    
    def __del__(self):
        if hasattr(self, 'context'):
            del self.context
        if hasattr(self, 'engine'):
            del self.engine
        if hasattr(self, 'runtime'):
            del self.runtime
        
        if hasattr(self, 'ctx'):
            self.ctx.detach()
            del self.ctx


class INT8Calibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, 
                 image_dir: str, 
                 input_shape: Tuple[int, int], 
                 cache_file:str, 
                 preprocess_func: Callable) -> None:
        """
        INT8 图片文件夹校准器
        
        Args:
            image_dir (str): 图片文件夹路径.
            input_shape (Tuple[int, int]): 模型输入形状 (BCHW).
            cache_file (str): 校准缓存文件路径.
            preprocess_func (Callable): 自定义预处理函数.
        """
        trt.IInt8MinMaxCalibrator.__init__(self)
        self.image_files = sorted(glob(os.path.join(image_dir, "*")))
        self.input_shape = input_shape[1:]
        self.batch_size = input_shape[0]
        self.cache_file = cache_file
        self.preprocess_func = preprocess_func
        self.current_index = 0
        
        # 检查图片文件
        if not self.image_files:
            raise ValueError(f"在 {image_dir} 中未找到任何图片文件")
        
        # 分配设备内存 (按最大可能大小)
        self.device_input = cuda.mem_alloc(
            trt.volume(self.input_shape) * self.batch_size * np.float32().itemsize
        )
        
        # 预加载第一张图片检查形状
        sample = self.load_and_preprocess_image(self.image_files[0])
        if sample.shape != self.input_shape:
            print(f"警告: 预处理后图片形状 {sample.shape} 与输入形状 {self.input_shape} 不匹配")

    def load_and_preprocess_image(self, 
                                  image_path: str) -> np.ndarray:
        """
        加载并预处理单张图片

        Args:
            image_path (str): 图片路径.
        
        Returns:
            pre_img (np.ndarray): 预处理后的图片.
        """
        # 使用OpenCV加载
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法加载图片: {image_path}")
        
        # 预处理
        pre_img = self.preprocess_func(img, self.input_shape[-2:])
        pre_img = pre_img[0] if isinstance(pre_img, tuple) else pre_img
        if len(pre_img.shape) == 4:
            pre_img = pre_img[0]
        return pre_img
        
    def get_batch_size(self) -> int:
        """
        获取批次大小

        Returns:
            batch_size (int): 批次大小.
        """
        return self.batch_size

    def get_batch(self, names: List[str]) -> Any:
        """
        获取数据

        Args:
            names (List[str]): 一个batch内的图片数量

        Return:
            device_input (Any): 如果读取到图片, 则返回在GPU上的地址, 否则返回None.
        """
        if self.current_index >= len(self.image_files):
            return None
        
        batch_images = []
        for _ in range(self.batch_size):
            if self.current_index >= len(self.image_files):
                break
            
            img = self.load_and_preprocess_image(self.image_files[self.current_index])
            batch_images.append(img)
            self.current_index += 1
        
        if not batch_images:
            return None
        
        # 堆叠批量数据
        batch = np.stack(batch_images, axis=0)
        
        # 拷贝到设备
        cuda.memcpy_htod(self.device_input, np.ascontiguousarray(batch, dtype=np.float32))
        return [int(self.device_input)]

    def read_calibration_cache(self) -> Any:
        """
        读取量化缓存

        Returns:
            fstream (Any): 如果缓存文件存在, 则返回缓存, 否则返回None.
        """
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, 
                                cache: Any) -> None:
        """
        读取量化缓存

        Args:
            cache (Any): 保存的缓存
        """
        with open(self.cache_file, "wb") as f:
            f.write(cache)

    def __del__(self) -> None:
        """
        资源释放
        """
        self.device_input.free()