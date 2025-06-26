
from basic.yolo_segment import YOLO_Segment
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append('thirdpart/BerxelSdkDriver/')

# python -m basic.yolo_segment
if __name__ == "__main__":

    image_fold = "D:/workspace/datasets/zips/6.17/26.5cm/class6/Images/record"
    images_path = []
    depths_path = []
    irs_path = []
    for dirpath, dirnames, filenames in os.walk(image_fold):
        for filename in filenames:
            if "color" in filename:
                images_path.append(os.path.join(dirpath, filename))
                depths_path.append(os.path.join(dirpath, filename.replace("color", "depth")))
                irs_path.append(os.path.join(dirpath, filename.replace("color", "ir")))

    model = YOLO_Segment()
    batchBoxes, batchScores, batchMasks, batchLabels = model.predict([image, image, image, image, image, image])
    if len(batchBoxes[0]) == 0:
        print("No object were detected!")
    model.visualize(image, batchBoxes[0], batchScores[0], batchMasks[0], batchLabels[0], vis=True)

    # 清理trt缓存, 否则程序退出会报错
    if hasattr(model, 'trt_engine'):
        del model.trt_engine