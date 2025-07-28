# from basic.control_word import ControlWord
import redis
import threading
import time
import random
import json
import numpy as np
import platform
from scipy.spatial.transform import Rotation

class PostureSend:
    def __init__(self, max_size=1):
        if 'win' in platform.system().lower():
            self.r = redis.Redis(host='localhost', port=6379)
        else:
            self.r = redis.Redis(host='192.168.0.3', port=6379)
            # self.r = redis.Redis(host='192.168.0.3', port=6379, password='123456')
        self.queue_key = 'thread_safe_queue'
        self.max_size = max_size

    def send_posture(self, data):
        try:
            data = json.dumps(data)
            # 使用事务确保原子性
            pipe = self.r.pipeline()
            pipe.lpush(self.queue_key, data)
            pipe.llen(self.queue_key)
            _, queue_length = pipe.execute()
            
            if queue_length > self.max_size:
                # 如果超过最大长度，删除最旧的数据
                self.r.rpop(self.queue_key)
                
            # print(f"生产者: 写入数据，当前长度: {queue_length}, 数据: {data}")
            time.sleep(0.005)         
        except Exception as e:
            print(f"生产者错误: {e}")
            time.sleep(1)
        
    def producer_thread(self):
        """生产者线程"""
        while True:
            try:
                # 使用事务确保原子性
                pipe = self.r.pipeline()
                data = f'data_{random.randint(1, 100)}'
                pipe.lpush(self.queue_key, data)
                pipe.llen(self.queue_key)
                _, queue_length = pipe.execute()
                
                if queue_length > self.max_size:
                    # 如果超过最大长度，删除最旧的数据
                    self.r.rpop(self.queue_key)
                    
                print(f"生产者: 写入数据，当前长度: {queue_length}, 数据: {data}")
                # time.sleep(random.uniform(1, 5))
                time.sleep(0.005)
                
            except Exception as e:
                print(f"生产者错误: {e}")
                time.sleep(1)
                
    def consumer_thread(self):
        """消费者线程"""
        while True:
            try:
                # 使用BRPOP确保原子性
                # 会阻塞直到有数据
                _, data = self.r.brpop(self.queue_key, timeout=30)
                
                if data:
                    print(f"消费者: 读取数据: {data.decode()}")
                    # 处理数据...
                    time.sleep(random.uniform(0.1, 0.5))
                    
            except redis.TimeoutError:
                print("消费者: 等待超时")
            except Exception as e:
                print(f"消费者错误: {e}")
                time.sleep(0.1)
                
    def start(self):
        """启动生产者和消费者线程"""
        producer = threading.Thread(target=self.producer_thread)
        consumer = threading.Thread(target=self.consumer_thread)
        
        producer.daemon = True
        consumer.daemon = True
        
        producer.start()
        consumer.start()
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("程序退出")

    def get_target_id(self):
        data_back = 0
        value = self.r.get("select_box")
        if value is not None:
            value = value.decode()
            value = json.loads(value)
            data_back = value['boxId']
            # print(f"取出的值是：{data_back}")
        else:
            print("键不存在")
        return data_back

    def get_base_rt(self):
        x, y, angle = 0, 0, 45
        try:
            retrieved_data = self.r.get('agvState')
            data_back = json.loads(retrieved_data)["position"]
            x, y, angle = data_back['x'], data_back['y'], data_back['angle'] * (180 / np.pi)
        except: 
            x, y, angle = 0, 0, 45
        
        rot = Rotation.from_euler('xyz', (0, 0, angle), degrees=True)
        R_mat = rot.as_matrix()
        t_vec = np.array([x, y, 0]).reshape(-1, 1)
        RT_3x4 = np.hstack((R_mat, t_vec))  # 3x4
        RT_base_to_real = np.vstack((RT_3x4, np.array([[0, 0, 0, 1]])))  # 4x4

        return RT_base_to_real, x, y, angle

    def get_lift_angle(self):
        lift, angle, head_angle = 0, 0, 0
        try:
            retrieved_data = self.r.get('actionStatus')
            lift = - json.loads(retrieved_data)["LiftHeight"] / 10000
            angle = json.loads(retrieved_data)["waistAngle"] / 100
            head_angle = json.loads(retrieved_data)["PitchAngle"] / 100
        except: 
            lift, angle, head_angle = 0, 0, 0
        return lift, angle, head_angle

if __name__ == "__main__":
    queue = PostureSend()
    queue.start()

