# rm_tech_core_estimation

本仓库用单帧图像估计 RoboMaster 2027 科技核心在世界系中的位姿。每帧只处理一个目标，标识板固定在初始位置。YOLO11n 检测目标，LiteHRNet-18 定位 16 个关键点，PnP 根据相机标定解算核心系在相机光学系中的位姿。ROS 2 节点再用采集时刻的 TF 将结果变换到世界系（机械臂基座系）。

## 使用入口

| 任务 | 从这里开始 |
|---|---|
| 从仿真数据训练模型 | [Python 工作区](src/train/Readme.md)给出环境安装、数据生成、增强、训练、评价和导出顺序 |
| 使用已有发布目录 | [C++ 部署](src/deploy/Readme.md)给出依赖安装、构建、测试和模型回放步骤。接入相机见 [ROS 2 节点](src/deploy/tech_core_estimation_ros/Readme.md) |

[几何与数据集格式](src/train/data_generator/Readme.md#几何与数据集格式)定义点序、核心系坐标和逐帧标注。[模型交付契约](src/train/model_train/Readme.md#模型交付契约)定义训练端交给部署端的两个 ONNX、元数据和回放样本。

## 模块与数据流

```mermaid
flowchart TB
    generator["data_generator"] -->|Blender 数据集| enhancement["data_enhancement"]
    enhancement -->|增强后的数据集| trainer["model_train"]
    generator -->|MuJoCo 开发集与验收集| trainer
    trainer --> release["ONNX + model_meta.yaml"]
    camera["相机原图与标定"] --> ros["tech_core_estimation_ros"]
    tf["采集时刻的 TF"] --> ros
    ros -.->|调用推理| model["tech_core_estimation_model"]
    ros -.->|调用解算| estimator["tech_core_estimation"]
    ros -->|发布| pose["世界系位姿"]
    release --> model
```

| 目录 | 职责 | 语言与构建工具 |
|---|---|---|
| [src/train](src/train/Readme.md) | 渲染与增强数据，训练和评价模型，导出发布目录 | Python 3.12，uv 工作区，Hatchling 构建各包 |
| [src/deploy](src/deploy/Readme.md) | 执行模型推理与单帧位姿解算，通过 ROS 2 发布世界系位姿 | C++17，colcon、CMake、ament_cmake |

## 跨模块契约

| 契约 | 持有者 | 内容 | 使用方 |
|---|---|---|---|
| 几何 [keypoints.yaml](src/train/data_generator/src/tech_core_data_generator/keypoints.yaml) | `data_generator` | 配置名、16 个关键点的名称、顺序、分组及核心系坐标（m） | `data_generator` 投影标注，`data_enhancement` 通过清单核对几何，`model_train` 用于参考解算与导出 |
| 数据集 `manifest.yaml` | `data_generator` | 几何与指纹、图像与掩膜路径、标定、位姿真值、框、关键点与可见性、来源视角、划分及渲染与增强参数 | `data_enhancement` 读写清单，`model_train` 训练与评价，`data_generator` 排除已用视角 |
| 模型交付 ONNX + `model_meta.yaml` | `model_train` | `detector.onnx`、`keypoints.onnx`、预处理参数、冻结门限、有序几何与指纹 | `tech_core_estimation_model` 加载模型，`tech_core_estimation_ros` 经模型库将三维点交给 `tech_core_estimation` |

### 几何指纹核对

[几何指纹](src/train/data_generator/src/tech_core_data_generator/geometry.py)是 `profile`、`names`、`groups` 和 `points_m` 规范化后的 SHA-256。坐标舍入到小数点后 9 位，数组保留点序，对象按键排序后编码为紧凑的 UTF-8 JSON。

- [加载数据集](src/train/data_generator/src/tech_core_data_generator/dataset.py)时，`manifest.yaml` 的 `geometry.sha256` 必须同时等于已安装生成器的几何指纹和按清单内几何重算的指纹。
- 训练包[加载检查点或选择文件](src/train/model_train/src/tech_core_model_train/labels.py)时，检查点和 `selection.yaml` 中的 `geometry_sha256` 都必须与已安装生成器的几何指纹一致。
- 导出时启用 `--verify`，[校验程序](src/train/model_train/src/tech_core_model_train/export.py)先将 `model_meta.yaml` 中的完整 `geometry` 与已安装生成器的几何及指纹逐项比对，再用同一指纹核对两个 ONNX 的 `geometry_sha256`。
- [C++ 模型库](src/deploy/tech_core_estimation_model/src/tech_core_model.cpp)加载时要求两个 ONNX 都含 `geometry_sha256`，且均与 `model_meta.yaml` 声明的 `geometry.sha256` 相等。部署端不读取 `keypoints.yaml`，也不根据 YAML 中的点名、分组和坐标重算指纹。

## 验证范围

[评价协议](src/train/model_train/Readme.md#评价协议)按仿真帧统计检测、关键点和位姿误差。位姿误差在相机光学系中计算。**单帧达标判据**为核心系原点的平移误差 ≤ 0.01 m 且旋转测地误差 ≤ 0.0873 rad。达标率以全部目标帧为分母，包括漏检和未解算帧。

训练和评价数据均来自仿真，原图的畸变系数为零，未做实拍验收。三维点使用模型的名义核心系，模型原点与实物装配柱前表面中心之间的偏移未经标定。

## 不纳入版本管理的目录

- `output/` 保存仿真与增强数据集、训练权重、评价结果和导出的发布目录。
- 根目录 `models/` 存放从训练机拷贝的交付模型 `expanded48k` 和 `imagenet20k`。
- `processing/` 保存各任务的清单、进度和审查记录。
- `build/` 保存各部署包的 CMake 构建目录和测试结果。
- `install/` 保存 colcon 安装的库、头文件、节点、配置和环境脚本。
- `log/` 保存 colcon 每次构建和测试的日志。
- `src/train/.venv/` 是 uv 为三个训练包创建的共享 Python 虚拟环境。
