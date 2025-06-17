import multi_camera_module as cam_module
import time
import cv2
import numpy as np
import threading
manager = cam_module.MultiCameraManager()

reso = [(640, 400), (640, 480)]
config_file = '/home/mic-733ao/Programs/MultiCamera/hp60c.json'

configs = [
    cam_module.CameraConfig(enabled=True, type="berxel", id="192.168.2.10", other="", width=reso[0][0], height=reso[0][1]),
    cam_module.CameraConfig(enabled=True, type="berxel", id="192.168.2.11", other="", width=reso[0][0], height=reso[0][1]),
    cam_module.CameraConfig(enabled=True, type="angstrong", id="2.3", other=config_file, width=reso[1][0], height=reso[1][1]),
    cam_module.CameraConfig(enabled=True, type="angstrong", id="4.1", other=config_file, width=reso[1][0], height=reso[1][1]),
    cam_module.CameraConfig(enabled=True, type="angstrong", id="4.4", other=config_file, width=reso[1][0], height=reso[1][1]),
    cam_module.CameraConfig(enabled=True, type="angstrong", id="4.3", other=config_file, width=reso[1][0], height=reso[1][1])
]

print("Python main thread ID:", threading.get_native_id())

try:
    if manager.start(configs):
        print("Cameras started successfully.")
        params = manager.get_all_cameras_parameters()
        for idx, param in params.items():
            print(f"\nCamera {idx} Parameters: ")
            print('rgb_intrinsics: ')
            print(param['rgb_intrinsics']['fx'], param['rgb_intrinsics']['fy'], 
                param['rgb_intrinsics']['cx'], param['rgb_intrinsics']['cy'])
            for i in range(5):
                print(param['rgb_intrinsics']['coeffs'][i], end=', ')
            print('\ndep_intrinsics: ')
            print(param['dep_intrinsics']['fx'], param['dep_intrinsics']['fy'], 
                param['dep_intrinsics']['cx'], param['dep_intrinsics']['cy'])
            for i in range(5):
                print(param['dep_intrinsics']['coeffs'][i], end=', ')
            print('\nextrinsics: ')
            for i in range(9):
                print(param['extrinsics']['rotation'][i], end=', ')
            print("\n")
            for i in range(3):
                print(param['extrinsics']['translation'][i], end=', ')
        print("\n")

        manager.run_synchronized_capture(40)  

        # diff_ms = 0
        prev_times   = [time.time() for _ in configs]
        frame_counts = [0 for _ in configs]
        fps_texts    = [f"FPS: 0.00" for _ in configs]
        fps_update_interval = 1.0  # 每秒更新一次 FPS 显示
        last_ts = {}
        curr_ts = {}
        ang_ts  = {}
        while True:
            frames = {}
            manager.get_current_frames(frames)
            # print(f"Frame {len(frames)}")
            for idx, info in frames.items():
                # print(f"Camera {idx}: Timestamp={info['timestamp']}")
                if not info['data_ready']:
                    continue
                ts = info['timestamp']
                curr_ts[idx] = ts
                if(idx > 1):
                    ang_ts[idx] = ts
                # 处理彩色和深度图数据
                color_data = bytes(info['color'])
                depth_data = bytes(info['depth'])

                color_img = np.frombuffer(color_data, dtype=np.uint8).reshape(configs[idx].height, configs[idx].width, 3)
                depth_img = np.frombuffer(depth_data, dtype=np.uint16).reshape(configs[idx].height, configs[idx].width)

                current_time = time.time()
                frame_counts[idx] += 1
                elapsed_time = current_time - prev_times[idx]
                if elapsed_time >= fps_update_interval:
                    fps = frame_counts[idx] / elapsed_time
                    # print(f"camera{idx}: frame_counts={frame_counts[idx]}, time={elapsed_time}, FPS: {fps:.2f}")
                    prev_times[idx] = current_time
                    frame_counts[idx] = 0
                    fps_texts[idx] = f"FPS: {fps:.2f}"
                if(configs[idx].type == 'berxel'):
                    rgb_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
                    cv2.putText(rgb_img, fps_texts[idx], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    # cv2.putText(rgb_img, f'TS: {diff_ms:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    cv2.imshow(f'Color Camera {idx}-{configs[idx].type}', rgb_img)
                else:
                    cv2.putText(color_img, fps_texts[idx], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    cv2.imshow(f'Color Camera {idx}-{configs[idx].type}', color_img)

                # 可视化深度图（归一化到 0~255 以便显示）
                depth_display = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)  # 伪彩色映射
                cv2.imshow(f'Depth Camera {idx}-{configs[idx].type}', depth_display)
                
                current_time = time.time() * 1e6
                diff_ms = abs(current_time - ts) / 1e3  # 转换为毫秒
                # print(f"current time: {current_time}us, camera ts: {ts}us . Diff: {diff_ms:.2f}ms")

            if len(curr_ts) >= 2:
                # 按相机索引排序确保顺序一致
                l = len(curr_ts)
                diff_ms_ang = 0
                if len(ang_ts) > 1:
                    sorted_ang = sorted(ang_ts.items(), key=lambda x: x[1])
                    diff_ms_ang = abs(sorted_ang[-1][1] - sorted_ang[0][1])
                sorted_curr = sorted(curr_ts.items(), key=lambda x: x[1])
                diff_ms = abs(sorted_curr[-1][1] - sorted_curr[0][1])
                current_time = time.time() * 1e3

                print(f"current: {int(current_time % 100000):5d}", end=', ')
                for cam_id, ts in curr_ts.items():
                    prev_ts = last_ts.get(cam_id, 0)
                    delta = ts - prev_ts
                    print(f"{cam_id}:{delta:3d}-{ts % 100000:5d}", end=', ')
                print(f" Diff: {diff_ms:5.1f} ms, Diff_ang: {diff_ms_ang:5.1f} ms")
                last_ts = dict(curr_ts)  

            if cv2.waitKey(1) == ord('q'):
                break

            time.sleep(0.08)
    else:
        print("Failed to start cameras.")

    manager.stop()
    cv2.destroyAllWindows()
except KeyboardInterrupt:
    print("Waiting for threads to exit...")
    manager.stop()
    print("All threads stopped.")