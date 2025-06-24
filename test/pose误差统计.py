import json
import math
from collections import defaultdict

def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def max_angle_error(a, b):
    return max(abs(x - y) for x, y in zip(a, b))

# 加载你的 JSON 数据（假设是一个 list，每个元素是一个 dict）
with open("test/data.json", "r", encoding="utf-8") as f:
    data_json = json.load(f)

# 统计结构: {range_bin: {"trans": Counter, "angle": Counter}}
results = defaultdict(lambda: {"trans": defaultdict(int), "angle": defaultdict(int)})

for item, value in data_json.items():
    translation = item["translation"]
    translation_predict = item["translation_predict"]
    euler_label = item["euler_label"]
    euler_predict = item["euler_predict"]

    # 计算真实距离（用 translation）
    real_dist = euclidean_distance(translation, [0, 0, 0])
    range_bin = round(real_dist / 0.5) * 0.5  # 0.5m 挡位

    # 计算预测误差
    trans_error = euclidean_distance(translation, translation_predict)
    angle_error = max_angle_error(euler_label, euler_predict)

    # 子挡位（0.1m 和 1度）
    trans_bucket = round(trans_error / 0.1, 1) * 0.1
    angle_bucket = int(angle_error)

    results[range_bin]["trans"][trans_bucket] += 1
    results[range_bin]["angle"][angle_bucket] += 1

# 输出统计结果
for dist_bin in sorted(results.keys()):
    print(f"=== 距离挡位: {dist_bin:.1f}m ===")
    
    print("位置误差分布 (0.1m 档):")
    for tb in sorted(results[dist_bin]["trans"].keys()):
        print(f"  {tb:.1f}m: {results[dist_bin]['trans'][tb]}")

    print("角度误差分布 (1° 档):")
    for ab in sorted(results[dist_bin]["angle"].keys()):
        print(f"  {ab}°: {results[dist_bin]['angle'][ab]}")
    
    print()
