# data_generator

本包维护[几何与数据集格式](#几何与数据集格式)，按采样视角渲染静止的科技核心，生成 RGB 原图、目标掩膜、相机标定、位姿与关键点真值。灯效随状态和时刻变化，角度指示只改变灯条显示，标识板保持初始位姿。

Blender Cycles 生成训练、验证和测试图，支持渲染时的光照与材质随机化。MuJoCo 生成独立的开发集和验收集，不接受外观覆盖参数。渲染后，[data_enhancement](../data_enhancement/Readme.md) 负责离线增强和纯背景负样本，[model_train](../model_train/Readme.md) 生成模型专用标签。

## 渲染环境

按[工作区安装与测试](../Readme.md#安装与测试)构建安装 NumPy、Pillow、MuJoCo、PyYAML 和本包，并设置 `EXP`。网格和 MJCF 位于[模型目录](src/tech_core_data_generator/models/tech_core/SOURCE.md)。在 Linux 上解压 [Blender 的官方发行包](https://docs.blender.org/manual/en/latest/getting_started/installing/linux.html)，将可执行文件的路径写入 `BLENDER_EXECUTABLE`，或把所在目录加入 `PATH`。示例使用 Blender 4.5.3 LTS，工作进程使用 CPU 和 4 个线程。

## 训练图与开发集

```bash
uv run --locked python -m tech_core_data_generator blender \
  --out "$EXP/raw" --train 64 --val 8 --test 8 --samples 2
uv run --locked python -m tech_core_data_generator mujoco \
  --out "$EXP/dev" --regular 8 --stress 4 --exclude "$EXP/raw"
```

`--width`、`--height` 默认 320、240 pixel，`--fovy` 默认 π/3 rad。针孔模型要求正整数尺寸和 `0 < fovy < π`。Blender 4.5.3 的两边尺寸各限于 4 至 65536 pixel，垂直视场角受镜头焦距下限约束，须满足 `fovy ≤ 2 atan(12)` rad。各划分的视角数和随机种子为非负整数，每次生成至少一帧。

| 子命令 | 参数与默认值 | 用途 |
|---|---|---|
| `blender` | `--train 1024`、`--val 96`、`--test 64`、`--seed 2026111804` | 各划分的独立视角数和随机种子 |
| `blender` | `--appearance random` | `random` 随机化光照、曝光、材质和色调映射，`default` 使用固定影棚 |
| `blender`、`preview` | `--samples 8` | Cycles 每像素采样数，正整数，只对 Blender 生效 |
| `mujoco` | `--regular 160`、`--stress 64`、`--seed 2026111802` | 常规、边界视角数和随机种子 |
| `mujoco` | `--exclude` 默认无目录 | 接收一个或多个数据集目录，排除其中所有目标帧的位姿。比较时把 `camera_from_core` 的元素舍入到小数点后 12 位 |

## 验收集

[微调](../model_train/Readme.md#两阶段训练)选定权重与门限后，用新种子并排除训练和开发视角，生成独立的评价输入。

```bash
uv run --locked python -m tech_core_data_generator mujoco \
  --out "$EXP/accept" --regular 8 --stress 4 --seed 2026111803 --exclude "$EXP/raw" "$EXP/dev"
```

## 单帧预览

```bash
uv run --locked python -m tech_core_data_generator preview --out "$EXP/preview"
```

输出原图 `frame.png` 和标注图 `overlay.png`。绿色圆环表示可见点，紫色叉表示遮挡点。`--backend` 默认为 `mujoco`，也接受 `blender`。

| 参数 | 默认值与约定 |
|---|---|
| `--r`、`--target` | 光心到核心系原点的距离 `0.8` m，须为正。注视点为核心系中的 `(-0.112, 0, 0.2046324834)` m，不能与光心重合 |
| `--theta`、`--alpha`、`--roll` | 均为 0 rad，依次为核心系内绕 +Z 从 +X 向 +Y 的方位角、相对 XY 平面的仰角和绕光轴的滚转角 |
| `--state`、`--team`、`--time` | 默认 `ready`、`red`、`0` s。九种灯效与红蓝阵营见 [LightState 和 Team](src/tech_core_data_generator/lighting.py)，时刻为有限非负数 |
| `--target-angle`、`--current-angle` | 默认均为 0 rad，绕核心系 +X，显示范围为 [−π/2, π/2] rad。`step5_rotating` 使用两者，`step5_complete` 只使用目标角 |

Python 调用使用 [TechCoreSimulator](src/tech_core_data_generator/simulator.py) 上下文管理器。`render` 接收 [Viewpoint](src/tech_core_data_generator/camera.py)，默认灯效为 `idle`，返回的 [Frame](src/tech_core_data_generator/frame.py) 还包含相机光学系深度（m，背景为 0）。

## 视角采样

[采样器](src/tech_core_data_generator/camera.py)对下表各区间均匀采样。Blender 三个划分共用两行混合分布。注视点的核心系 X 坐标固定为 −0.112 m。

| 分布 | 距离（m） | 方位角（rad） | 仰角（rad） | 滚转角（rad） | 注视点 Y、Z（m） |
|---|---|---|---|---|---|
| Blender 85% | 0.4 到 1 | ±1.13 | −0.52 到 0.79 | ±π/12 | ±0.03、0.17 到 0.24 |
| Blender 15% | 0.25 到 1 | ±1.40 | ±0.96 | ±π/12 | ±0.03、0.17 到 0.24 |
| MuJoCo `regular` | 0.45 到 1 | ±0.96 | −0.35 到 0.61 | ±π/18 | ±0.025、0.18 到 0.23 |
| MuJoCo `stress` | 0.2 到 1 | ±1.57 | ±1.05 | ±π/18 | ±0.025、0.18 到 0.23 |

## 几何与数据集格式

[keypoints.yaml](src/tech_core_data_generator/keypoints.yaml) 定义核心系中的 16 个三维点（m）。下标从 0 开始，贯穿投影标注、网络输出和 PnP 对应点。

| 下标 | 分组 | 几何位置 |
|---|---|---|
| 0–4 | `shell` | 外壳上部折线的三个顶点和两侧竖段的下端 |
| 5–14 | `marker` | 初始位姿下标识板上的十个角点 |
| 15 | `pillar` | 装配柱中心轴与可见端面的交点 |

[geometry_contract 和 geometry_sha256](src/tech_core_data_generator/geometry.py) 提供 `profile`、`names`、`groups`、`points_m` 和规范化摘要。[load_manifest](src/tech_core_data_generator/dataset.py) 核对[几何指纹](../../../Readme.md#几何指纹核对)，并拒绝跨划分复用的 `source_view`。

生成时逐条追加 YAML 多文档日志 `records.partial.yaml`。全部完成后才发布 `manifest.yaml`，顶层为 `schema_version: 1`、`geometry`、`generator` 和 `records`。`generator` 保存包版本 `version`、命令行 `argv`、`seed` 和 `blender_version`，使用 MuJoCo 时 `blender_version` 为 `null`。

| 原始记录字段 | 数据格式 |
|---|---|
| `id`、`source_view`、`split`、`renderer` | 记录名在清单内唯一，原始记录的 `source_view` 与 `id` 相同。`blender` 使用 `train`、`val`、`test`，`mujoco` 使用 `regular`、`stress` |
| `image`、`mask` | 相对数据集根目录的 `images/`、`masks/` 下的 PNG。RGB8 原图，掩膜背景 0、目标 255 |
| `width`、`height`、`camera_matrix`、`distortion` | 图像宽高（pixel）、3×3 内参（焦距、主点单位 pixel），原始畸变为 5 个零 |
| `camera_from_core` | 4×4 齐次矩阵，核心系在相机光学系中的位姿，平移单位 m |
| `pixels`、`visibility` | 16 个有序原图坐标对（pixel），非正深度为 `null`。0 表示出界或超出裁剪深度，1 表示遮挡，2 表示可见 |
| `bbox_xyxy` | 轮廓与画内标注的外接框 `[左, 上, 右, 下]`（pixel），右、下界不含。两者均为空时为 `null` |
| `light_state`、`team`、`time`、`appearance` | 灯效、阵营、绝对时刻（s）和 Blender 外观覆盖参数。固定影棚及 MuJoCo 的外观字段为 `null` |
| `augmentation`、`source`、`negative` | 原始帧依次为 `null`、`null`、`false`，派生记录见[离线增强](../data_enhancement/Readme.md#离线增强) |

## 测试

```bash
uv run --locked pytest -q data_generator
```

用例覆盖几何指纹、采样、灯效、投影与遮挡、清单约束及两种渲染器的轮廓和深度。找不到 Blender 可执行文件时，依赖它的用例标记为跳过。
