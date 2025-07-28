import time
import cv2
import numpy as np
import threading
import os

# resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "basic")
# print(os.environ.get('PATH'))
# os.environ['PATH'] = resources_dir + os.pathsep + os.environ.get('PATH')
# print(os.environ.get('PATH'))

import basic.multi_camera_module as cam_module


reso = [(640, 400), (640, 480)]

print("Python main thread ID:", threading.get_native_id())

class Cameras:
    def __init__(self):
        resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "basic")
        config_file = f'{resources_dir}/hp60c.json'
        self.manager = cam_module.MultiCameraManager()
        self.configs = [
            cam_module.CameraConfig(enabled=True, type="berxel", id="192.168.2.10", other="", width=reso[0][0], height=reso[0][1]),
            cam_module.CameraConfig(enabled=True, type="berxel", id="192.168.2.11", other="", width=reso[0][0], height=reso[0][1]),
            cam_module.CameraConfig(enabled=True, type="angstrong", id="2.3", other=config_file, width=reso[1][0], height=reso[1][1]),
            cam_module.CameraConfig(enabled=True, type="angstrong", id="4.1", other=config_file, width=reso[1][0], height=reso[1][1]),
            cam_module.CameraConfig(enabled=True, type="angstrong", id="4.4", other=config_file, width=reso[1][0], height=reso[1][1]),
            cam_module.CameraConfig(enabled=True, type="angstrong", id="4.3", other=config_file, width=reso[1][0], height=reso[1][1])
        ]
        self.rgb_intrinsics = {}
        self.tof_intrinsics = {}
        self.rgb_tof_r = {}
        self.rgb_tof_t = {}
        self.rgb_coeffs = {}
        self.tof_coeffs = {}
        self.params = {}
        self.frame_counts = [0 for _ in self.configs]
        self.prev_times   = [time.time() for _ in self.configs]
        self.fps_texts    = [f"FPS: 0.00" for _ in self.configs]

    def init_cameras(self):
        if self.manager.start(self.configs):
            params = self.manager.get_all_cameras_parameters()
            for idx, param in params.items():
                self.rgb_intrinsics[idx] = {
                   'fx': param['rgb_intrinsics']['fx'],
                   'fy': param['rgb_intrinsics']['fy'],
                   'cx': param['rgb_intrinsics']['cx'],
                   'cy': param['rgb_intrinsics']['cy']
                }
                self.tof_intrinsics[idx] = {
                    'fx': param['dep_intrinsics']['fx'],
                    'fy': param['dep_intrinsics']['fy'],
                    'cx': param['dep_intrinsics']['cx'],
                    'cy': param['dep_intrinsics']['cy']
                }
                self.rgb_coeffs[idx] = [param['rgb_intrinsics']['coeffs'][i] for i in range(5)]
                self.tof_coeffs[idx] = [param['dep_intrinsics']['coeffs'][i] for i in range(5)]
                self.rgb_tof_r[idx] = [param['extrinsics']['rotation'][i] for i in range(9)]
                self.rgb_tof_t[idx] = [param['extrinsics']['translation'][i] for i in range(3)]

                self.params[idx] = {
                    'rgb_intrinsics': {
                        'fx': param['rgb_intrinsics']['fx'],
                        'fy': param['rgb_intrinsics']['fy'],
                        'cx': param['rgb_intrinsics']['cx'],
                        'cy': param['rgb_intrinsics']['cy'],
                        'coeffs': param['rgb_intrinsics']['coeffs'].tolist()
                    },
                    'dep_intrinsics': {
                        'fx': param['dep_intrinsics']['fx'],
                        'fy': param['dep_intrinsics']['fy'],
                        'cx': param['dep_intrinsics']['cx'],
                        'cy': param['dep_intrinsics']['cy'],
                        'coeffs': param['dep_intrinsics']['coeffs'].tolist()
                    },
                    'extrinsics': {
                        'rotation': param['extrinsics']['rotation'].tolist(),
                        'translation': param['extrinsics']['translation'].tolist()
                    }
                }
            self.manager.run_synchronized_capture(40)
            return 1
        else:
            print("Failed to start cameras.")
            self.manager.stop()
            return 0
    
    def get_frames(self, show=False):
        frames = {}
        self.manager.get_current_frames(frames)
        images, depths, timestamps = {}, {}, {}
        for idx, info in frames.items():
            if not info['data_ready']:
                continue
            color_data = bytes(info['color'])
            depth_data = bytes(info['depth'])
            color_img = np.frombuffer(color_data, dtype=np.uint8).reshape(self.configs[idx].height, self.configs[idx].width, 3)
            depth_img = np.frombuffer(depth_data, dtype=np.uint16).reshape(self.configs[idx].height, self.configs[idx].width)
            self.frame_counts[idx] += 1
            current_time = time.time()
            elapsed_time = current_time - self.prev_times[idx]
            if elapsed_time >= 1:
                fps = self.frame_counts[idx] / elapsed_time
                self.prev_times[idx] = current_time
                self.frame_counts[idx] = 0
                self.fps_texts[idx] = f"FPS: {fps:.2f}"
            # 可视化深度图（归一化到 0~255 以便显示）
            if show:
                depth_display = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)  # 伪彩色映射
                color_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
                cv2.imshow(f'Color Camera {idx}-{self.configs[idx].type}', color_img)
                cv2.imshow(f'Depth Camera {idx}-{self.configs[idx].type}', depth_display)
                cv2.waitKey(1)
            images[idx] = color_img
            depths[idx] = depth_img
            timestamps[idx] = info['timestamp']
        return images, depths
    
    def get_intrinsics(self):
        return self.rgb_intrinsics
    
    def get_params(self):
        return self.params
            
    def destroy_cameras(self):
        self.manager.stop()

    def depth_to_pointcloud(self, depth_img, intrinsic, mask=None):
        # 把深度图转换为点云
        h, w = depth_img.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_img
        x = (u - intrinsic['cx']) * z / intrinsic['fx']
        y = (v - intrinsic['cy']) * z / intrinsic['fy']
        valid = (z > 0) if mask is None else (z > 0) & (mask > 0)
        points = np.stack((x[valid], y[valid], z[valid]), axis=-1)

        return points


if __name__ == "__main__":

    cameras = Cameras()

    if cameras.init_cameras():
        while True:
            cameras.get_frames(show=True)
            if cv2.waitKey(100) == ord('q'):
                break
        cameras.destroy_cameras()
    
    


# try:
#     if manager.start(configs):
#         print("Cameras started successfully.")
#         params = manager.get_all_cameras_parameters()
#         for idx, param in params.items():
#             print(f"\nCamera {idx} Parameters: ")
#             print('rgb_intrinsics: ')
#             print(param['rgb_intrinsics']['fx'], param['rgb_intrinsics']['fy'], 
#                 param['rgb_intrinsics']['cx'], param['rgb_intrinsics']['cy'])
#             for i in range(5):
#                 print(param['rgb_intrinsics']['coeffs'][i], end=', ')
#             print('\ndep_intrinsics: ')
#             print(param['dep_intrinsics']['fx'], param['dep_intrinsics']['fy'], 
#                 param['dep_intrinsics']['cx'], param['dep_intrinsics']['cy'])
#             for i in range(5):
#                 print(param['dep_intrinsics']['coeffs'][i], end=', ')
#             print('\nextrinsics: ')
#             for i in range(9):
#                 print(param['extrinsics']['rotation'][i], end=', ')
#             print("\n")
#             for i in range(3):
#                 print(param['extrinsics']['translation'][i], end=', ')
#         print("\n")

#         manager.run_synchronized_capture(40)  

#         # diff_ms = 0
#         prev_times   = [time.time() for _ in configs]
#         frame_counts = [0 for _ in configs]
#         fps_texts    = [f"FPS: 0.00" for _ in configs]
#         fps_update_interval = 1.0  # 每秒更新一次 FPS 显示
#         while True:
#             frames = {}
#             manager.get_current_frames(frames)
#             timestamps = []
#             # print(f"Frame {len(frames)}")
#             for idx, info in frames.items():
#                 # print(f"Camera {idx}: Timestamp={info['timestamp']}")
#                 if not info['data_ready']:
#                     continue
#                 # ts = info['timestamp']
#                 # timestamps.append((idx, ts))
#                 # 处理彩色和深度图数据
#                 color_data = bytes(info['color'])
#                 depth_data = bytes(info['depth'])

#                 color_img = np.frombuffer(color_data, dtype=np.uint8).reshape(configs[idx].height, configs[idx].width, 3)
#                 depth_img = np.frombuffer(depth_data, dtype=np.uint16).reshape(configs[idx].height, configs[idx].width)

#                 current_time = time.time()
#                 frame_counts[idx] += 1
#                 elapsed_time = current_time - prev_times[idx]
#                 if elapsed_time >= fps_update_interval:
#                     fps = frame_counts[idx] / elapsed_time
#                     print(f"camera{idx}: frame_counts={frame_counts[idx]}, time={elapsed_time}, FPS: {fps:.2f}")
#                     prev_times[idx] = current_time
#                     frame_counts[idx] = 0
#                     fps_texts[idx] = f"FPS: {fps:.2f}"
#                 if(configs[idx].type == 'berxel'):
#                     rgb_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
#                     cv2.putText(rgb_img, fps_texts[idx], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#                     # cv2.putText(rgb_img, f'TS: {diff_ms:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#                     cv2.imshow(f'Color Camera {idx}-{configs[idx].type}', rgb_img)
#                 else:
#                     cv2.putText(color_img, fps_texts[idx], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#                     cv2.imshow(f'Color Camera {idx}-{configs[idx].type}', color_img)

#                 # 可视化深度图（归一化到 0~255 以便显示）
#                 depth_display = cv2.normalize(depth_img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
#                 depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)  # 伪彩色映射
#                 cv2.imshow(f'Depth Camera {idx}-{configs[idx].type}', depth_display)
                
#                 # current_time = time.time() * 1e6
#                 # diff_ms = abs(current_time - ts) / 1e3  # 转换为毫秒
#                 # print(f"current time: {current_time}us, camera ts: {ts}us . Diff: {diff_ms:.2f}ms")

#             # if len(timestamps) >= 2:
#             #     # 按相机索引排序确保顺序一致
#             #     timestamps.sort(key=lambda x: x[0])
#             #     ts0 = timestamps[0][1]
#             #     ts1 = timestamps[1][1]
#             #     diff_ms = abs(ts0 - ts1) / 1e3  # 转换为毫秒
#             #     current_time = time.time() * 1e6

#                 # print(f"current time: {current_time}, camera ts: {ts0}, {ts1}. Diff: {diff_ms:.3f} ms")

#             if cv2.waitKey(1) == ord('q'):
#                 break

#             time.sleep(0.03)
#     else:
#         print("Failed to start cameras.")

#     manager.stop()
#     cv2.destroyAllWindows()
# except KeyboardInterrupt:
#     print("Waiting for threads to exit...")
#     manager.stop()
#     print("All threads stopped.")

