# tech_core_estimation

`TechCoreEstimator` 从一帧关键点观测解算核心系在相机光学系中的位姿 `camera_from_core`，平移单位 m。模型点数由调用方给定，部署模型使用 16 点。每帧独立求解，不做时间滤波。

[模型库](../tech_core_estimation_model/Readme.md)按置信度和图像边界筛选有效点。解算器只用这些点，结合相机内参与畸变系数，按重投影误差判定内点并给出解算诊断。[ROS 2 节点](../tech_core_estimation_ros/Readme.md)负责查询 TF 和转换到世界系。

## 构建与调用

依赖 Eigen3、OpenCV ≥ 4.5.3 的 core 和 calib3d 模块，测试还使用 GTest 和 yaml-cpp。按[部署端安装与构建](../Readme.md#安装与构建)安装依赖并编译。该包提供共享库，CMake 导入目标为 `tech_core_estimation::tech_core_estimation`。

1. 在 [pnp_estimator.hpp](include/tech_core_estimation/pnp_estimator.hpp) 中查阅 `PnPConfig` 默认值、标定格式和 `PoseFailure`。用 `TechCoreEstimator::create` 绑定核心系三维点（m）、相机标定和参数。创建返回空值时从 `error` 读取原因。
2. 每帧按模型下标填充原图坐标（pixel）和有效标记。两个数组均保留全部点的位置，缺失点只清除有效标记。调用 `estimate`，仅在 `failure == PoseFailure::kNone` 时读取位姿、内点和误差。
3. 模型或标定改变后重新创建实例。完整调用见[单帧测试](test/test_pnp_estimator.cpp)。

## 单帧解算流程

1. 筛选有效点，排除少于 4 点、三维点共线或图像点共线的观测。
2. 对非共线点集生成 SQPnP 候选，共面时加入 IPPE。至少 5 点时加入 AP3P RANSAC，共面点通过去畸变后的单应性筛选支持集，非共面点使用 SQPnP RANSAC。5 或 6 点时还逐一去掉一个点生成子集。
3. 对候选做 LM 拟合，按原图重投影误差更新内点并重拟合。所有参与点须在相机前方，至少 4 个非共线内点须落在配置半径内。按全部参与点的残差平方和排序，至少 5 点时每项截断到半径的平方。
4. 启用 Huber 细化且至少有 5 个参与点时，取两倍半径内的观测细化最优解。细化结果失去内点共识时保留原解。平面几何存在姿态二义性，重投影误差不能单独判定姿态正误。

## 测试

[部署端测试](../Readme.md#测试)包含退化、畸变、丢点、离群点和参数边界。另用[固定的 40 帧](test/data/pnp_cases.yaml)比对 Python 参考结果。成功状态与内点标记须一致，成功帧平移差小于 1e-3 m、旋转差小于 1e-3 rad，两项重投影均方根误差的差值均不超过 1e-4 pixel。
