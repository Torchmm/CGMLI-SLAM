# 当前工程代码阅读导航

本导航对应当前自有生产源码，建议结合新增的中文文件导引、函数契约和步骤注释阅读。注释说明已有实现，不表示这些策略已经通过全序列精度验证。`legacy`、测试和工具脚本不属于本轮源码注释覆盖范围。

## 1. 先掌握这些约定

| 名称 | 含义与阅读注意事项 |
|---|---|
| `T_AB` | 将 B 系坐标变到 A 系；复合按 `T_AC = T_AB * T_BC` 阅读 |
| W / B / S / C / L | 世界、后端刚体、IMU、相机、LiDAR；B 与 S 不应默认相同 |
| `T_WB` / `T_WS` | 后端状态与外部传感器状态；由 `T_WS = T_WB * T_BS` 联系 |
| `SpeedAndBias` | `[v_W(3), b_g(3), b_a(3)]`；速度在世界系，bias 在 IMU 测量系 |
| 地标 `rho` | 原始锚定射线上的逆距离；不是简单的相机光轴逆 z 深度 |
| `gravityDirection` | 结合动力学中的符号阅读：传播中减去 `g * direction`，不要仅凭名称把它直接当作下落加速度向量 |
| 绝对时间 | 数据适配尽量保存整数纳秒；持续时间、时差通常以秒参与计算 |
| `image_delay` / 相机 `td` | 固定图像校正与在线残余时差，应沿调用链检查，不能重复施加 |
| LiDAR 点时间 | 点有自己的物理采样时刻；扫描头时间与所有点同时采样不是一回事 |
| 白化残差 | 已通过测量噪声变换后的量；NIS 是它的平方范数，不是原始米/像素误差 |
| 左扰动 | 位姿局部增量与全局参数的关系见 `LeftSE3Manifold`，雅可比必须遵从同一约定 |

先读 [公共状态](../src/common/ViInterface.hpp)、[观测键与身份](../src/common/FrameTypedefs.hpp)、[参数模型](../src/common/Parameters.hpp)、[后端类型](../src/backend/BackendTypes.hpp) 和 [状态输出适配](../src/pipeline/StateOutput.cpp)。

## 2. 推荐阅读顺序

### 第一遍：跟踪一帧如何从输入走到接受结果

1. [offline_main.cpp](../src/app/offline_main.cpp)：应用如何读取配置、连接输入回调、驱动估计器和关闭线程。
2. [HiltiBinReader](../src/offline/HiltiBinReader.cpp)：记录索引、原始时间、图像与点云解码、多相机组包。
3. [HiltiDatasetReader](../src/offline/HiltiDatasetReader.cpp)：生产者、下一组预取、有界队列反压及 IMU 覆盖。
4. [ThreadedSlam.hpp](../src/pipeline/ThreadedSlam.hpp)：先认清 prepared、pending、checkpoint、accepted cache 和各队列。
5. [ThreadedSlam.cpp](../src/pipeline/ThreadedSlam.cpp)：依次读 `initialize → processFrame → stage → optimizeAndPublish → finishOptimization/publishStep`。
6. [StateOutput.cpp](../src/pipeline/StateOutput.cpp)：Body→IMU、杆臂速度、后验覆盖率、文件格式。

读完后应能回答：哪些输入已到达但不能积分；哪些特征已提取但没有插入图；哪些帧仅完成前端提交；哪些已经过后端验收并允许发布。

### 第二遍：视觉前端如何形成观测

1. [OrbFrontendFeatures](../src/frontend/OrbFrontendFeatures.cpp)：相机提取器、重力参考、描述子 profile、关键点与描述子行的一致性。
2. [OrbFeatureExtractor](../src/visual/features/OrbFeatureExtractor.cpp)：金字塔、FAST、候选有效域、空间均衡和描述子生成。
3. [OrbMatcher](../src/visual/features/OrbMatcher.cpp)：几何引导、Hamming、ratio、反向 ratio、mutual、唯一性。
4. [FrontendAssociation](../src/frontend/FrontendAssociation.cpp)：历史来源、成熟点/种子/双目候选、身份冲突处理、时间 bearing 和三角化。
5. [Frontend](../src/frontend/Frontend.cpp)：把C版匹配、共识求解与按需回退串起来的实际主入口。
6. [FrontendPoseAdapter](../src/frontend/FrontendPoseAdapter.cpp) 与 [pose_solver](../src/visual/pose_solver/PoseSolverTypes.hpp)：广义相机射线、独立对应关系、绝对/相对/纯旋转求解。

当前主入口的实际流程为：

```text
IMU/运动预测
  → 启动全量匹配；尺度稳定并有图像运动后允许分阶段匹配
  → 地图点与可靠种子续接、绝对/相对位姿共识求解
  → 按需完整匹配回退，同帧精确重复输入复用求解结果
  → 共识筛选、关键帧判断、三角化、统一事务提交
  → 联合后端验收与边缘化
```

阅读时特别注意：

- 主流程采用2026-12-10移植的C版策略：可靠种子优先续接、精确同帧求解缓存、相对求解共享预算及启动尺度保护。`matching_prediction` 保留 IMU/常速/无预测搜索；连续12帧尺度支持且有明显图像运动后才允许分阶段调度。
- 绝对位姿求解恢复自适应采样预算；视觉验收仍要求独立内点、比例和合法几何，真实IMU边存在时还检查与预测的一致性。
- 相对位姿参与绝对求解失败后的恢复；旋转、相对求解和同帧重试共用80ms协作式截止时间（要求开启 `enforce_realtime`）。正在执行的最小内核不能被中途抢占。
- [FixedLagBackend::refineFrontendState](../src/backend/FixedLagBackend.cpp) 仍保留为后端API和独立测试对象，C版前端主入口已不再调用。
- 前端接纳取决于几何共识及适用的IMU一致性检查；匹配数、已初始化标记和后端幸存成熟地标数仍是不同统计口径。

### 第三遍：后端如何接受、拒绝、保留历史信息

1. [ViSlamBackend](../src/backend/ViSlamBackend.cpp)：连接前端模型与通用后端的适配层。
2. [FixedLagBackend](../src/backend/FixedLagBackend.cpp)：事务、标定变量门控、局部/联合求解、验收与快照。
3. [BackendOptimizer](../src/backend/BackendOptimizer.cpp)：变量绑定、残差构建、CPU/GPU 路径、NIS、外点重拟合与预算终止。
4. [FrameStore](../src/backend/FrameStore.cpp)、[LandmarkStore](../src/backend/LandmarkStore.cpp)、[SlidingWindowData](../src/backend/SlidingWindowData.cpp)：测量冻结、权威索引及数据结构不变量。
5. [SlidingWindowManager](../src/backend/SlidingWindowManager.cpp)：移除哪个状态、哪些观测已消费、旧 IMU 边跨接、地标迁移与退休。
6. [Marginalizer](../src/backend/Marginalizer.cpp)、[MarginalizationPrior](../src/backend/MarginalizationPrior.cpp)：线性化、消元、秩截断、平方根先验和参考点。
7. [LandmarkReanchoring](../src/backend/LandmarkReanchoring.cpp)：锚点/逆距离坐标变换，区别于旧 rho 被消元后新建坐标。
8. [GlobalSlamGraph](../src/backend/GlobalSlamGraph.cpp)：独立全局图、回环和最终优化，不能与局部边缘化先验混为一体。

重点回答以下问题：

- `TrackingOnly`、`LiveFactor`、`Absorbed`、Rejected 等状态何时转换？
- “仍有观测”是否意味着那些观测还能形成新的有效约束？
- VINS 迁移如何消去旧 rho、保留对状态的信息，再迁移几何并创建新坐标？
- 因子删除、地标退休、轨迹身份重设、历史先验保留分别意味着什么？
- 失败时何处恢复数值，何处恢复图拓扑，谁负责发布？

### 第四遍：读实际数学模型

- [BodyImuFactor](../src/factor/BodyImuFactor.cpp)：后端刚体、IMU 外参与重力方向的组合。
- [ImuError](../src/factor/ImuError.cpp)：积分、bias 一阶修正、协方差传播、静止初始化。
- [WindowVisualFactor](../src/backend/WindowVisualFactor.cpp)：锚定逆距离与球面视觉误差。
- [LeftSE3Manifold](../src/backend/LeftSE3Manifold.cpp)、[GravityDirection](../src/backend/GravityDirection.hpp)：局部参数化和重力二维切空间。
- [VisualSphereBatchMath](../src/backend/VisualSphereBatchMath.hpp)、[VisualCudaBatch](../src/backend/VisualCudaBatch.cu)：视觉批处理和设备求解，不同模式的支持范围与缓存刷新。
- [cameras](../src/cameras/CameraBase.hpp)：投影状态、反投影、畸变、有效域及雅可比。
- [Transformation](../src/kinematics/Transformation.hpp)、[operators](../src/kinematics/operators.hpp)：位姿组合、四元数/李群工具。

### 第五遍：LiDAR 作为另一种观测来源

1. [PointCloud](../src/lidar/PointCloud.cpp)：字段布局、字节序、点时间解释与非法点。
2. [LidarFrontend](../src/lidar/LidarFrontend.cpp)：点环缓存、扫描/epoch、锚状态与虚拟扫描。
3. [Deskew](../src/lidar/Deskew.cpp)：根据真实点时间和 IMU 运动补偿。
4. [LocalMap](../src/lidar/LocalMap.cpp)：关联、后验检查、地图提交与保留范围。
5. [HierarchicalHashMap](../src/lidar/HierarchicalHashMap.cpp)：分层哈希体素、平面统计和邻域查询。
6. [PointPlaneFactor](../src/lidar/PointPlaneFactor.cpp)：点面误差、时间/外参与状态导数。
7. [CudaHashMap](../src/lidar/CudaHashMap.cu)：设备存储及主机接口边界。

地图更新与因子构建不是同一步。必须跟踪候选关联如何成为接受后的地图提交，防止把未接受预测当作地图依据。

### 第六遍：并发与展示

- [ThreadsafeQueue](../src/utils/ThreadsafeQueue.hpp)：有界阻塞、丢弃政策、关闭唤醒。
- [RuntimeStationarity](../src/pipeline/RuntimeStationarity.hpp)：运行期 IMU/可选视觉静止检查和 ZUPT。
- [ViInterface](../src/common/ViInterface.cpp)：外部轨迹查询和传播器，不是另一套滑窗优化。
- [ImageSynchronizer](../src/ros2/ImageSynchronizer.hpp)、[SlamNode](../src/ros2/SlamNode.cpp)：ROS 输入适配。
- [ViVisualizer](../src/visualization/ViVisualizer.cpp)、[SlamVizVisualizationOutput](../src/visualization/SlamVizVisualizationOutput.cpp)：绘图副本、接受轨迹与显示流。
- [ModuleDebug](../src/debug/ModuleDebug.cpp)：独立模块验证与误差证据产物，不属于在线算法环路。

## 3. 读日志时不要混用的统计

| 字段或阶段 | 实际含义 |
|---|---|
| `mature_matches` | MatureMap 提案阶段的成熟观测数，不是最终独立幸存地标数 |
| `reprojection_px` | 初始预测下成熟点平均投影误差，不是联合求解后的误差 |
| `pixel_outliers` | 前端像素剔除计数；与初始候选集合可能不同，不宜直接相减当最终支撑数 |
| `TrackingPath inliers` | 前端有历史的匹配观测数，包含种子，不是绝对位姿 RANSAC 的几何内点 |
| `map_refined` | 代码路径标签，不能单独证明成功绝对地图定位 |
| `quality_gate=passed` | 接受候选通过当前实际启用的验收，不表示目标已收敛或真值误差小 |
| 低后验视觉 RMS | 仅反映幸存测量集合，剔除很多观测后也可能很小 |
| `retired_mature_with_live_views` | 退休时仍有部分 live 观测，不直接等于所有对应历史信息丢失 |
| `step_ms` / `ceres_ms` | 后端步骤墙钟 / Ceres 累积求解时间；不能互相替代 |
| `submit_block_ms` | 输入提交反压，可能主要在等估计器，而不是磁盘慢 |

另外，Pipeline/Frontend/Input 等日志会额外打印慢帧。性能对比需使用一致周期样本，内部计时有嵌套或并行时不能简单全部相加。

## 4. 建议的阅读记录方式

对每个关键函数记录：调用者、输入所属坐标与时刻、读写的数据、修改发生在哪个副本、输出是否已接受、失败恢复点、涉及的日志字段。先串起正常路径，再分别追踪初始化、低视差、成熟点失跟、IMU 缺口、求解预算耗尽和停止线程。

本轮以任务开始时工作区为基准做注释外 token 一致性检查，保留已有修改。覆盖清单和验证结果见 `results/code_annotation_20261208/verification.json`；该目录还保存本轮原始字节快照，便于审阅。
