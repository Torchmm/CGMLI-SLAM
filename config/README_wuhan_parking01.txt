武汉大学 i2Nav-Robot parking01：MID360 + ADIS16465 FLU + 左右目

配置：config/wuhan_parking01_estimator.yaml
数据：H:/数据集/武汉大学/parking01/converted_mid360_adis16465_flu
直接运行：.\config\run_wuhan_parking01.ps1
无窗口运行：.\config\run_wuhan_parking01.ps1 -Headless
脚本内部定义路径，默认使用当前 CGMLI-SLAM/x64/Release/CGMLI-SLAM.exe。
每次结果保存至 results/wuhan_parking01_时间戳，不覆盖原结果。

默认 slam_mode: "lio"（MID360 + ADIS16465）。
改为 "vio" 使用双目 + IMU；改为 "lvio" 同时使用双目、LiDAR 和 IMU。
双目标定、1600x1200 图像尺寸、原五项畸变系数和对应主题均已配置。

IMU 已在数据转换阶段由 FRD 转为 FLU，本配置 B=S=ADIS FLU，T_BS 为单位阵。
T_SL、左右相机 T_SC 使用转换后的 FLU 标定；不得再次对 IMU 翻转 Y/Z。
LiDAR 点时间已经使用同步 ROS 头时间加 offset_time，头时间为最后一点。
td_lidar_s=0，不再额外补偿原始时间基准的约 37 秒差值。
相机保留曝光开始时间戳，初始 image_delay=0，沿用在线相机时间偏移估计。

当前算法配置：连续 2 秒静止初始化、IMU-only ZUPT、初始化后至少 0.5 秒
静止完整点云建图、100 米地图半径、动态体素容量、VIO 关键帧锚点迁移。
不满足启动静止条件时继续等待，不自动切换动态初始化。
IMU 噪声沿用此前工程对照基线，不是 ADIS16465 实测 Allan 标定。

本次只新增数据集配置、启动脚本和说明；未修改算法或原始数据。
标定核验及当前 EXE 的短段回放记录：results/wuhan_config_20261208。
