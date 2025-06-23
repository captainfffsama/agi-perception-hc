# from basic.control_word import ControlWord
import redis
import threading
import time
import random
import json

class PostureSend:
    def __init__(self, max_size=1):
        self.r = redis.Redis(host='localhost', port=6379)
        # self.r = redis.Redis(host='192.168.158.94', port=6379, password='123456')
        self.queue_key = 'thread_safe_queue'
        self.max_size = max_size

    def send_posture(self, data):
        try:
            # 使用事务确保原子性
            pipe = self.r.pipeline()
            # 发送
            arr_pickle = json.dumps(data)
            # # 接收
            # arr_recv = pickle.loads(r.get('my_array'))
            pipe.lpush(self.queue_key, arr_pickle)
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
        key = 'select_box'
        data_back = -1
        try:
            value = self.get(key)
            if value is not None:
                data_back = value['boxId']
                self.delete(key)
                print(f"取出的值是：{value.decode()}")
            else:
                print("键不存在")
        except: 
            data_back = -1
            print('get redis error')
        return data_back

if __name__ == "__main__":
    queue = PostureSend()
    queue.start()

