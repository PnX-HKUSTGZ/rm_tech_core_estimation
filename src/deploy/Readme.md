# C++ 部署

两个 C++17 共享库分别负责推理和解算，彼此独立，可以单独链接到应用程序。两者只在构建时使用 ament，不依赖 ROS 运行时。ROS 2 组件连接两个库，处理同步、消息转换和 TF。

| 包 | 输入与输出 |
|---|---|
| [tech_core_estimation_model](tech_core_estimation_model/Readme.md) | BGR8 原图和模型发布目录 → 检测框与 16 个有序关键点 |
| [tech_core_estimation](tech_core_estimation/Readme.md) | 逐点观测、核心系几何和相机标定 → `camera_from_core` |
| [tech_core_estimation_ros](tech_core_estimation_ros/Readme.md) | 同步图像、标定和采集时刻的 TF → 世界系位姿、TF、调试图和诊断 |

## 数据约定

部署时，三维点和点序取自 `model_meta.yaml`。模型库的原图观测与解算库的核心系三维点按下标配对，缺失点保留原下标。相机内参与畸变系数来自相机标定，外参来自采集时刻的 TF。

变换按 `<目标系>_from_<源系>` 命名。`camera_from_core` 将核心系中的点变换到相机光学系。长度用 m，角度用 rad，时间用 s，图像坐标、焦距、主点和重投影误差用 pixel。

## 安装与构建

以下命令在仓库根目录运行。环境为 Ubuntu 24.04、ROS 2 Jazzy、已初始化的 rosdep 和 colcon。先按[模型包的安装步骤](tech_core_estimation_model/Readme.md#安装-openvino)安装 OpenVINO，再由 rosdep 安装三个包的其余依赖。

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/deploy --ignore-src -y
colcon build --base-paths src/deploy
source install/setup.bash
```

## 测试

默认构建包含单帧解算、图像处理和 ROS 消息转换测试。运行全部已配置的测试并查看结果。

```bash
colcon test --base-paths src/deploy --return-code-on-test-failure
colcon test-result --verbose
```

## 模型回放

基准程序、ROS 节点和回放测试共用 `MODEL_DIR`。将它设为[模型发布目录](../train/model_train/Readme.md#模型交付契约)的绝对路径。以下示例使用 `output/demo/release`。

```bash
export MODEL_DIR="$PWD/output/demo/release"
```

回放测试还会读取 `golden/cases.yaml` 和对应 PNG。在默认构建之后，给模型包和 ROS 包配置该目录，再运行上面的[测试命令](#测试)。`TECH_CORE_GOLDEN_DIR` 保存在这两个包的 CMake 缓存中，空值关闭回放。

```bash
colcon build --base-paths src/deploy \
  --packages-select tech_core_estimation_model tech_core_estimation_ros \
  --cmake-args -DTECH_CORE_GOLDEN_DIR="$MODEL_DIR"
```
