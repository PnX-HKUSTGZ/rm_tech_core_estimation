# tech_core_estimation_ros

ROS 2 组件 `tech_core_estimation_ros::EstimatorNode` 同步相机图像和标定，调用推理库与解算库，发布单帧世界系位姿、调试图和诊断。相机驱动提供原图和标定，TF 树提供相机光学系在世界系中的位姿。

## 数据流

1. 节点启动时加载 [TechCoreModel](../tech_core_estimation_model/Readme.md)，按发布目录中的点序取出核心系三维点。`start_estimation_init` 决定启动时是否订阅相机数据。
2. 同步消息通过时间戳、图像尺寸和畸变模型检查后，节点用三维点和首份标定创建 [TechCoreEstimator](../tech_core_estimation/Readme.md)。换算后的内参或畸变系数改变时重新创建。
3. 模型库处理原图。检出目标后，节点按原顺序把像素坐标和有效标记传给解算器。解算器使用畸变系数求得 `camera_from_core`。
4. 解算成功后，节点按图像时间戳查询 `world_from_camera`，合成并发布 `world_from_core = world_from_camera · camera_from_core`。

## 构建与启动

按[部署端安装与构建](../Readme.md#安装与构建)编译两个库和节点。rosdep 安装 [package.xml](package.xml) 中的 `generate_parameter_library`、组件、图像传输、消息转换、TF、诊断及 launch 测试依赖。按[模型回放](../Readme.md#模型回放)设置 `MODEL_DIR`，在仓库根目录运行下列命令。正常推理无需 `golden/`。

```bash
ros2 launch tech_core_estimation_ros tech_core_estimation.launch.py \
  model_dir:="$MODEL_DIR" image:=/camera/image_raw camera_info:=/camera/camera_info
```

[启动文件](launch/tech_core_estimation.launch.py)运行独立可执行文件 `tech_core_estimation_node`，节点名为 `tech_core_estimation`。它加载[运行配置](config/tech_core_estimation.yaml)，接收 `model_dir` 和两个话题重映射参数 `image`、`camera_info`，后两者默认与参数同名。

## 话题与坐标系

| 默认话题 | 方向和类型 | 数据约定 |
|---|---|---|
| `~/enable_estimation` | 订阅 `std_msgs/msg/Bool` | `true` 开始识别，`false` 停止识别。QoS 为 reliable、transient_local、深度 1 |
| `image` | 订阅 `sensor_msgs/msg/Image` | 非空 `bgr8` 或 `rgb8` 原图，`header.frame_id` 为相机光学系，时间戳非零 |
| `camera_info` | 订阅 `sensor_msgs/msg/CameraInfo` | 与图像时间戳、光学系和有效分辨率一致。`k` 为全分辨率针孔内参，`d` 为 OpenCV 畸变系数 |
| `~/core_pose` | 发布 `geometry_msgs/msg/PoseStamped` | 核心系在世界系中的位姿，平移单位 m，时间戳沿用图像 |
| `~/debug_image` | 发布 `sensor_msgs/msg/Image` | 有订阅者时在 BGR8 副本上绘制检测框、有效点和解算成功后的模型重投影 |
| `/diagnostics` | 发布 `diagnostic_msgs/msg/DiagnosticArray` | `Pose estimation` 报告识别状态 `estimating`、同步帧率（Hz）、累计发布和失败计数、最近的推理与解算耗时（s） |

控制发布者使用同一 QoS 并保持在线，后启动的节点就能收到最近一条指令。停止识别时，节点注销 `image` 和 `camera_info` 订阅，保留已加载的模型。此时节点不解码图像、不运行推理和 PnP，也不发布位姿、TF 和调试图。重新开始识别时重建两项订阅。重复指令不改变订阅。

`image_transport` 使用 raw 传输和传感器数据 QoS。畸变模型接受空字符串、`plumb_bob`、`rational_polynomial`。主点、焦距和 ROI 偏移以 pixel 为单位。主点先减去 ROI 偏移，再与焦距一起除以各轴的像素合并因子，因子 0 按 1 处理。

有效宽高取 ROI 对应尺寸（值为 0 时取 `CameraInfo` 的全分辨率尺寸），分别整除 `binning_x`、`binning_y`。与图像尺寸不符时，节点丢弃该帧，递增 `invalid_calibration`，每 5 s 最多输出一次含两组尺寸的错误日志。

TF 树须能在采集时刻从图像的相机光学系变换到 `world_frame`。零时间戳、标定被拒绝、图像转换报错、未检出、解算未通过或 TF 查询异常时，该帧不发布位姿和 TF。

停止识别时诊断为 `OK`。识别期间按诊断周期统计，无同步输入为 `STALE`，有输入但无位姿为 `WARN`，有位姿为 `OK`。

## 启动参数

唯一必填项为模型发布目录 `model_dir`。参数说明、默认值和取值约束见 [estimator_parameters.yaml](src/estimator_parameters.yaml)。

## 测试

[默认测试](../Readme.md#测试)覆盖启动时拒绝非法解算参数、标定换算、编码、点序、位姿合成和调试图。

[模型回放](../Readme.md#模型回放)用同一可解帧检查初始停用、开始识别、再次停用时的相机订阅、诊断、位姿和 TF。回放样本须含可解帧，且模型须把全黑图判为无目标。逐帧测试检查位姿和 TF，平移差小于 1e-3 m、旋转差小于 1e-3 rad，并检查零时间戳、TF 不连通、无效标定及恢复后的诊断和输出。
