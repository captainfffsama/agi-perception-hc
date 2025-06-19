import time
from collections import defaultdict

class TimerManager:
    def __init__(self):
        self.start_times = {}  # 正在计时的项目
        self.total_times = defaultdict(float)  # 每个项目累计耗时
        self.call_counts = defaultdict(int)    # 每个项目调用次数

    def start(self, task_name: str):
        if task_name in self.start_times:
            raise RuntimeError(f"Task '{task_name}' already started.")
        self.start_times[task_name] = time.time()

    def stop(self, task_name: str):
        if task_name not in self.start_times:
            raise RuntimeError(f"Task '{task_name}' has not been started.")
        duration = time.time() - self.start_times.pop(task_name)
        self.total_times[task_name] += duration
        self.call_counts[task_name] += 1
        return duration

    def get_total_time(self, task_name: str):
        return self.total_times.get(task_name, 0.0)

    def get_call_count(self, task_name: str):
        return self.call_counts.get(task_name, 0)

    def get_average_time(self, task_name: str):
        count = self.call_counts.get(task_name, 0)
        if count == 0:
            return 0.0
        return self.total_times[task_name] / count

    def summary(self):
        print("=== Timer Summary ===")
        for task in self.total_times:
            total = self.total_times[task]
            count = self.call_counts[task]
            avg = total / count if count > 0 else 0
            print(f"Task: {task:20s} | Total: {total:.6f}s | Count: {count} | Avg: {avg:.6f}s")

if __name__ == "__main__":
    timer = TimerManager()

    # 记录任务A
    timer.start("load_data")
    time.sleep(0.3)
    timer.stop("load_data")

    # 再来一次任务A
    timer.start("load_data")
    time.sleep(0.2)
    timer.stop("load_data")

    # 记录任务B
    timer.start("inference")
    time.sleep(0.1)
    timer.stop("inference")

    timer.summary()
