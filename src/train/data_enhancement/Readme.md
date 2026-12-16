# data_enhancement

本包在图像空间生成训练变体和纯背景负样本，并为 LiteHRNet 微调提供在线光度增强。离线变体沿用原始三维几何和点序。几何契约未定义镜像后的点名置换，增强操作不含镜像翻转。

[生成器](../data_generator/Readme.md)控制渲染时的光照和材质。[训练包](../model_train/Readme.md#两阶段训练)在微调时对真值框施加抖动，裁剪图像后调用在线增强并生成监督热图。在线增强只作用于裁剪图，不写回数据集。

依赖生成器、NumPy、OpenCV 和 PyYAML，按[工作区安装与测试](../Readme.md#安装与测试)构建安装并设置 `EXP`。

## 离线增强

`--data` 指向带图像和掩膜的[生成器数据集](../data_generator/Readme.md#几何与数据集格式)。`--out` 写出相同格式的完整数据集。

```bash
uv run --locked python -m tech_core_data_enhancement --data "$EXP/raw" --out "$EXP/train"
```

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--policy` | `standard` | `standard` 生成变体，`none` 将变体数置零。两种策略都按比例增加负样本 |
| `--copies` | `1` | 每条 `train` 目标记录额外生成的变体数，非负整数 |
| `--negatives` | `0.05` | 新背景数与输出训练目标数的比值，使用有限非负数 |
| `--seed` | `20261118` | 非负整数，控制变体和背景的种子序列 |

新背景数为 `round(比例 × 输出训练目标数)`，恰好居中的数取偶数。示例的 64 张训练原图得到 128 张训练目标图和 6 张背景图。原始记录全部保留，其他划分与已有负样本不生成变体。同一文件系统内原图和掩膜使用硬链接，原地修改这些文件也会改变源数据。跨挂载点返回 `EXDEV` 时逐字节复制，其他链接错误直接上报。

变体通过等比缩放和平移同步更新相机内参、关键点和包围框（pixel），将背景替换为程序生成的纹理并施加随机遮挡与光度增强。`camera_from_core`、`source_view` 和 `split` 不变。移入画面的原图外投影和被遮挡点标为 1，移出画面或无投影的点标为 0。合成遮挡保留目标轮廓。

`generator.enhancement` 保存运行参数。派生记录的 `source` 指向原记录 ID，`augmentation` 记录种子与操作参数。背景记录使用 `negative: true` 和全零掩膜，位姿、点、可见性、框、灯效、阵营、时刻和外观均为 `null`，保留来源视角和相机标定。

## 在线增强与测试

[photometric](src/tech_core_data_enhancement/photometric.py) 接收 `uint8` 的 H×W×3 RGB 图和 NumPy 随机数生成器，返回同尺寸的新图，不改变投影。离线变体与在线调用共用曝光、颜色、渐变照明、噪声、模糊和 JPEG 压缩逻辑。

```bash
uv run --locked pytest -q data_enhancement
```

测试覆盖仿射重投影、出界与遮挡、来源和划分、负样本计数、跨文件系统复制及按种子复现。
