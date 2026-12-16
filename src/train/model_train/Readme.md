# model_train

本包将数据集清单转换为 YOLO 标签和 LiteHRNet 裁剪样本，训练网络、选择权重与门限，维护[模型交付契约](#模型交付契约)。

| 识别路线 | 从原图到关键点 | 用途 |
|---|---|---|
| [两阶段](#两阶段训练) | 按 YOLO11 的最高分框裁剪，解码 LiteHRNet 输出的热图，把 16 点还原到原图 | 训练、评价和部署导出 |
| [直接预测](#对照路线) | YOLO11-pose 一次预测目标框和 16 点 | 训练和评价对照模型 |

两条路线共用 [Python 参考 PnP](src/tech_core_model_train/pnp.py)，按点序配对原图观测与核心系三维点，评价核心系在相机光学系中的位姿。导出的计算图只执行网络推理。[部署端](../../deploy/Readme.md)用 C++ 解码预测、解算位姿并转换到世界系。

## 环境与输入

按[工作区安装与测试](../Readme.md#安装与测试)构建安装并设置 `EXP`。[依赖清单](pyproject.toml)固定 PyTorch 2.7.1、torchvision 0.22.1、Ultralytics 8.3.228、mmengine 0.10.7 和 mmcv-lite 2.2.0。uv 同时安装两个数据包、OpenCV、PyYAML、ONNX 与 ONNX Runtime。首次训练从 Ultralytics 和 OpenMMLab 下载 COCO 权重，缓存到输出目录同级的 `pretrained/`。

除 `export` 外，各子命令都要求 `--data` 指向[数据集目录](../data_generator/Readme.md#几何与数据集格式)，`--device` 在 CUDA 可用时默认 `cuda:0`，其余环境默认 `cpu`。训练使用含 `train`、`val` 的 Blender 数据，示例接续[离线增强](../data_enhancement/Readme.md#离线增强)。

## 两阶段训练

```bash
uv run --locked python -m tech_core_model_train detect --data "$EXP/train" --out "$EXP/detect"
uv run --locked python -m tech_core_model_train keypoints --data "$EXP/train" --out "$EXP/lite18"
uv run --locked python -m tech_core_model_train finetune --data "$EXP/train" \
  --initial "$EXP/lite18" --dev-data "$EXP/dev" --detector "$EXP/detect" --out "$EXP/finetune"
```

四个训练入口的 `--seed` 默认 `20261118`。`--epochs` 是训练轮数，`--batch` 是每批图像数。下表列出各入口的默认值。

| 入口 | `--epochs` | `--batch` | 其他参数与样本 |
|---|---|---|---|
| `detect`、`pose` | 20 | 8 | `--size n`，可选 `n/s/m/l/x`。`--imgsz 320` 是正方形输入边长（pixel）。检测保留背景，pose 只取有框的正样本 |
| `keypoints` | 40 | 16 | `--variant 18`，可选 18 或 30。`--learning-rate 0.001`。按 Blender val 裁剪图中的平均关键点误差选轮次 |
| `finetune` | 30 | 16 | `--learning-rate 0.0001`。必填 `--initial` 初训权重、`--detector` 冻结检测器、`--dev-data` 独立 MuJoCo 开发集 |

LiteHRNet 要求至少两条有框的 Blender 训练正样本、批量至少 2、轮数至少 1、学习率为正。训练按真值框抖动裁剪，画内可见点和遮挡点都参与热图监督。初训验证集须有裁剪图内的标注。微调启用在线光度增强，每轮用检测框在开发集上选门限，再以达标帧数、PCK 依次比较轮次。

训练目录的 `experiment.yaml` 记录训练任务、种子、超参数、版本和所选轮次。下游参数接受实验目录或检查点文件，YOLO 目录解析到 `weights/best.pt`，LiteHRNet 目录解析到 `best.pt`。微调将所选轮次、关键点门限及其来源写入 `selection.yaml`。

## 评价与导出

先生成[独立验收集](../data_generator/Readme.md#验收集)。两阶段评价同时传 `--detector` 和 `--keypoints`。等比缩放后的短边须大于 0.5 pixel。检测器输入边长为 320 pixel 时，原图长短边之比须小于 640。导出还要求 `--evaluation`、原评价数据及检测器训练目录中的 `experiment.yaml`。导出与 ONNX 校验均使用 CPU。

```bash
uv run --locked python -m tech_core_model_train evaluate --data "$EXP/accept" \
  --detector "$EXP/detect" --keypoints "$EXP/finetune" --out "$EXP/evaluation" --device cpu
uv run --locked python -m tech_core_model_train export --detector "$EXP/detect" \
  --keypoints "$EXP/finetune" --evaluation "$EXP/evaluation" --out "$EXP/release" --verify
```

`evaluate` 的 `--selection`、`--keypoint-threshold` 和 `--dev-data` 互斥。显式 `--selection` 指向冻结文件，未指定时自动查找关键点权重旁的 `selection.yaml`。已有冻结选择时，禁止另传开发集，显式门限必须与冻结值相同。

没有冻结文件时，可指定 `(0, 1]` 内的固定门限，或在 `--dev-data` 的 MuJoCo `regular`、`stress` 上选门限。两者均省略时使用 `--data` 中的 Blender `val`。候选值为 0.05、0.1、0.25、0.5，按达标帧数、PCK、门限值依次取大。生成验收集时用 `--exclude` 排除开发集视角。

## 对照路线

`--pose` 与两阶段模型参数互斥。下例训练一轮，在同一 Blender 清单的 `val` 选门限，在 `test` 计分。

```bash
uv run --locked python -m tech_core_model_train pose --data "$EXP/train" --out "$EXP/pose" --epochs 1
uv run --locked python -m tech_core_model_train evaluate --data "$EXP/train" \
  --pose "$EXP/pose" --out "$EXP/pose-evaluation" --device cpu
```

## 评价协议

`evaluate` 在计分前写出 `selection.yaml`，只评价 `test`、`regular`、`stress`。`frames.yaml` 保存逐帧预测、位姿和失败类别，`summary.yaml` 按渲染器和划分汇总。真值只用于监督和计分。

- 检测正确要求 IoU ≥ 0.5。召回率以目标帧为分母，精确率以全部检出为分母。纯背景误检率只统计负样本，分母为零的比率写作 `null`。示例仅在 `train` 加入负样本，验收集的纯背景误检率为 `null`。
- PCK 的分母为可见性为 2 的点数，计入正确点要求通过有效性筛选且原图误差 ≤ 5 pixel。
- 同一帧的核心系原点平移误差 ≤ 0.01 m 且旋转测地误差 ≤ 0.0873 rad 才达标。解算率和达标率以全部目标帧为分母，达标率附 Wilson 95% 区间。失败分类为 `no_box`、`box_unsolved`、`solved_out_of_tolerance`。
- 平移和旋转误差的中位数与第 95 百分位只统计已解算的目标帧。`elapsed_s` 统计所有帧的识别和解算耗时（s），不含读图。

## 模型交付契约

`export` 只接受 320 pixel 的 YOLO11n 检测器与 LiteHRNet-18。两个 ONNX 均使用 opset 17，输入名为 `rgb`，数据类型为 float32，布局为 NCHW，通道顺序为 RGB。

| 文件 | 格式 |
|---|---|
| `detector.onnx` | 输入 1×3×320×320，等比缩放、居中补灰度 114、除以 255。`candidates` 为 1×5×2100，依次为中心坐标和宽高（填充图 pixel）、得分。取最高分，门限 0.25，不做 NMS |
| `keypoints.onnx` | 按框长边的 1.25 倍裁成正方形，输入 1×3×256×256，取值 0 至 255，图内归一化。输出 `heatmaps` 1×16×128×128、`logits` 1×16。置信度为 `sigmoid(logit) × clip(热图峰值, 0, 1)` |
| `model_meta.yaml` | `schema_version: 1`。`geometry` 保存有序几何，`detector`、`keypoints` 保存预处理参数和冻结门限，`provenance` 保存评价分域结果与导出时间 |
| `golden/` | 从不同渲染器、划分和检出状态交替抽取至多 16 帧。`cases.yaml` 记录图像、内参、畸变、CPU PyTorch 预测、有效标记和参考 `camera_from_core`（平移单位 m），未解算的位姿为 `null` |

`--verify` 默认关闭。开启后用 ONNX Runtime 回放金标准，至少一帧须有检出，检出状态须一致。框坐标逐项绝对差与逐点欧氏距离均须小于 0.5 pixel。得分、逐点置信度和门限附近的有效性比较见 [verify_release](src/tech_core_model_train/export.py)。校验通过后才发布整个目录。

`export` 最后为两个 ONNX、`model_meta.yaml` 和 `golden/` 下的全部文件生成 `SHA256SUMS`，传输后在发布目录中执行 `sha256sum -c SHA256SUMS` 核对文件完整性。

## 测试

```bash
uv run --locked pytest -q model_train
```

测试覆盖标签、裁剪和热图、两种网络深度、PnP、评价分母及 ONNX 导出回放。
