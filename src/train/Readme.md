# Python 训练工作区

三个包共用 Python 3.12 和 [uv.lock](uv.lock)。`COLCON_IGNORE` 将这个工作区排除在 ROS 构建之外。

| 包 | Python 导入名 | 职责 |
|---|---|---|
| [data_generator](data_generator/Readme.md) | `tech_core_data_generator` | 维护关键点几何和数据集格式，渲染并标注仿真图像 |
| [data_enhancement](data_enhancement/Readme.md) | `tech_core_data_enhancement` | 生成训练变体和负样本，提供在线光度增强 |
| [model_train](model_train/Readme.md) | `tech_core_model_train` | 训练网络，选择权重与门限，评价位姿并导出模型 |

增强包和训练包都通过生成器的 `load_manifest` 读取数据集。训练包还在 LiteHRNet 微调时直接调用增强包的 `photometric`。

## 安装与测试

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 并将可执行文件加入 `PATH`。在 Ubuntu 24.04 上用系统包管理器安装 `libosmesa6`，供 MuJoCo 在无显示器环境中离屏渲染。生成训练图还需安装 [Blender](data_generator/Readme.md#渲染环境)。

从仓库根目录执行，后续三份包文档的命令共用这个终端和 `EXP` 路径。

```bash
cd src/train
export MUJOCO_GL=osmesa
export EXP=../../output/demo
uv sync --locked
uv run --locked pytest -q
```

`uv sync --locked` 按[工作区配置](pyproject.toml)构建并可编辑安装三个包及开发依赖到 `.venv`。PyTorch 和 torchvision 使用 `pytorch-cu128` 索引。全部数据和模型子命令都要求 `--out` 指向新目录或空目录。重跑整套示例时为 `EXP` 换一个新路径。

## 运行顺序

示例只用 Blender 的 `train` 划分更新权重。MuJoCo 的 `dev` 和 `accept` 目录都含 `regular`、`stress` 两个划分。`dev` 用于选择微调轮次和关键点门限，`accept` 只用于冻结后的验收与导出回放。

| 顺序 | 入口 | 输出目录（相对 `EXP`） |
|---|---|---|
| 1 | [渲染训练图与开发集](data_generator/Readme.md#训练图与开发集) | `raw`、`dev` |
| 2 | [离线增强](data_enhancement/Readme.md#离线增强) | `train` |
| 3 | [训练检测器与关键点网络](model_train/Readme.md#两阶段训练) | `detect`、`lite18`、`finetune` |
| 4 | [冻结选择后生成验收集](data_generator/Readme.md#验收集) | `accept` |
| 5 | [评价与导出](model_train/Readme.md#评价与导出) | `evaluation`、`release` |

各包文档也提供单包测试。将 `release` 交给[部署端](../deploy/Readme.md#模型回放)时使用其绝对路径。
