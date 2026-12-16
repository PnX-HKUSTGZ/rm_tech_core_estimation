# tech_core_estimation_model

`TechCoreModel` 用 OpenVINO 执行单目标检测和关键点推理。模型库先等比缩放并填充原图，取最高分候选框。检出目标后再从原图裁剪正方形区域，解码热图并将 16 个关键点还原到原图坐标（pixel）。

框和关键点门限由[训练包](../../train/model_train/Readme.md#模型交付契约)随模型冻结。模型库应用门限，输出检测框、关键点、置信度和有效标记。[解算库](../tech_core_estimation/Readme.md)处理相机畸变和位姿解算，[ROS 2 节点](../tech_core_estimation_ros/Readme.md)处理消息和 TF。

## 安装 OpenVINO

在 Ubuntu 24.04 上按 [Intel 的 APT 安装说明](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-apt.html)导入签名密钥，添加 `ubuntu24` 软件源，更新软件包索引并安装 `openvino`。构建需要 C++ Runtime 的 CMake 配置，运行需要 ONNX 前端和所选设备的插件。OpenVINO 由 Intel 软件源提供，不在 `package.xml` 中。

OpenCV 的 core、imgproc、imgcodecs、dnn 模块、yaml-cpp 和测试用 GTest 由[部署端安装与构建](../Readme.md#安装与构建)步骤安装。共享库的 CMake 导入目标为 `tech_core_estimation_model::tech_core_estimation_model`。

## 调用

传输完成后，在发布目录中执行 `sha256sum -c SHA256SUMS` 核对模型、元数据和金标准文件的完整性。

`TechCoreModel::load` 读取 `model_meta.yaml`，按 FP32 精度提示编译两个 ONNX，并在发布目录下写入 `cache/openvino/`。运行账户需要该缓存的创建和写入权限。加载返回空指针时从 `error` 读取原因。

每个推理线程使用独立实例。向 `infer` 传入非空 BGR8 图像，库内转换为 RGB。`detected` 为真时，按 `geometry()` 中的顺序把原图观测与核心系三维点（m）配对。加载选项、字段和有效条件见 [tech_core_model.hpp](include/tech_core_estimation_model/tech_core_model.hpp)。

## 基准与测试

构建后按[模型回放](../Readme.md#模型回放)设置 `MODEL_DIR`。基准程序将金标准图读入内存，全部预热一遍，再逐帧计时一遍。`--device` 默认 `CPU`，`--backend` 只接受 `openvino`。输出帧数、耗时中位数 `median_s` 和第 95 百分位 `p95_s`，单位 s。

```bash
ros2 run tech_core_estimation_model tech_core_model_benchmark "$MODEL_DIR" --device CPU --backend openvino
```

[默认测试](../Readme.md#测试)覆盖缩放填充、框还原、裁剪和热图解码。启用回放后，[金标准测试](test/test_golden.cpp)还检查发布目录错误、每帧检出状态、框和置信度，要求至少一帧检出，逐点欧氏偏差小于 0.5 pixel。
