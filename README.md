# 基于 YOLOv8 的工业表面缺陷检测系统

一个面向校招 / 社招初级岗位展示的计算机视觉项目，聚焦工业表面缺陷检测完整流程，覆盖数据清洗、标注规范、YOLOv8 训练调参、指标评估、误检漏检分析、推理脚本和 Gradio Demo 部署。项目默认以钢板表面缺陷检测为例，兼容 NEU-DET 风格数据集，也预留了替换为自定义数据集的接口。

## 1. 项目简介

工业质检场景中，钢板、铝板、玻璃、PCB、纺织品等材料表面常出现划痕、裂纹、夹杂、凹坑等缺陷。传统人工质检存在效率低、标准不统一、漏检率高的问题。本项目基于 Ultralytics YOLOv8 构建一个完整、可运行、适合简历和面试展示的工业缺陷检测系统，重点展示以下能力：

- 数据清洗与标注质量控制
- 目标检测模型训练与基础调参
- Precision / Recall / mAP 指标评估
- 误检、漏检、类别混淆分析
- 批量推理与可视化输出
- Gradio 快速部署 Demo

## 2. 项目亮点

- 工程化结构清晰：从数据检查到训练、评估、推理、部署全部拆分为独立模块。
- 可直接替换数据集：默认兼容 YOLO 标注格式，也支持将 NEU-DET 等公开数据集转换后接入。
- 数据质量可追踪：自动输出空标签、坏图、类别越界、框异常等问题报告。
- 结果分析可落地：不仅给指标，还能输出 bad cases，帮助解释误检漏检原因。
- 展示友好：含 Gradio Web Demo，可快速用于答辩、简历作品集和面试现场演示。

## 3. 技术栈

- Python 3.10+
- Ultralytics YOLOv8
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyYAML
- Gradio

## 4. 项目结构

```text
industrial_defect_detection/
├── data/
│   ├── raw/
│   │   ├── images/
│   │   └── labels/
│   ├── processed/
│   └── dataset_report/
├── models/
├── outputs/
│   ├── eval/
│   ├── infer/
│   └── badcases/
├── src/
│   ├── __init__.py
│   ├── convert_voc_to_yolo.py
│   ├── data_check.py
│   ├── data_split.py
│   ├── train.py
│   ├── evaluate.py
│   ├── error_analysis.py
│   ├── infer.py
│   └── utils.py
├── app.py
├── requirements.txt
└── README.md
```

### 核心脚本说明

- `src/data_check.py`：检查图片和标签是否一一对应，识别坏图、空标签、类别越界和异常框。
- `src/convert_voc_to_yolo.py`：将 Pascal VOC XML 标注转换为 YOLO txt，适配官方 NEU-DET 等数据集。
- `src/data_split.py`：按 train / val / test 划分数据，并生成 `data.yaml`。
- `src/train.py`：调用 YOLOv8 训练，保存日志、曲线和权重。
- `src/evaluate.py`：输出 Precision、Recall、mAP50、mAP50-95，并生成混淆矩阵和 PR 曲线。
- `src/error_analysis.py`：分析漏检、误检、类别混淆，并保存典型 bad cases。
- `src/infer.py`：支持单图和文件夹批量推理，输出带框结果图和预测表格。
- `app.py`：Gradio Web Demo。

## 5. 数据集说明

### 5.1 默认场景

本项目默认以“钢板表面缺陷检测”为示例，假设缺陷类别为：

1. `scratch`
2. `crack`
3. `inclusion`
4. `pitted_surface`
5. `rolled_in_scale`
6. `patch`

### 5.2 推荐数据组织方式

原始数据建议整理为以下结构：

```text
data/raw/
├── images/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
└── labels/
    ├── img_001.txt
    ├── img_002.txt
    └── ...
```

标签采用 YOLO 格式，每行一个目标：

```text
class_id x_center y_center width height
```

示例：

```text
0 0.512 0.384 0.112 0.096
2 0.238 0.625 0.074 0.081
```

### 5.3 兼容公开数据集

如果你没有本地工业缺陷数据集，可以用下面两种方式准备：

1. 使用公开数据集，例如 NEU-DET、KolektorSDD、磁瓦缺陷数据集等。
2. 从 Roboflow、Kaggle 或 GitHub 上下载已转换为 YOLO 格式的数据集。

如果数据集原始格式不是 YOLO，需要先转换成：

- 图片放到 `data/raw/images/`
- 标签放到 `data/raw/labels/`
- 标签文件名与图片文件名一一对应

如果你下载的是官方 NEU-DET 原始检测标注，常见情况是图片 + XML 标注，这时可以直接使用项目内置转换脚本：

```bash
python -m src.convert_voc_to_yolo ^
  --image-dir your_neu_det_images ^
  --xml-dir your_neu_det_xml ^
  --output-image-dir data/raw/images ^
  --output-label-dir data/raw/labels ^
  --classes "crazing,inclusion,patches,pitted_surface,rolled-in_scale,scratches"
```

如果你想统一成 README 中更贴近业务的名称，也可以使用：

```bash
python -m src.convert_voc_to_yolo ^
  --image-dir your_neu_det_images ^
  --xml-dir your_neu_det_xml ^
  --output-image-dir data/raw/images ^
  --output-label-dir data/raw/labels ^
  --classes "scratch,crack,inclusion,pitted_surface,rolled_in_scale,patch"
```

注意：这两组类名本质上是“命名映射”问题，训练时只要标签 id 与 `data.yaml` 的 `names` 顺序一致即可。

### 5.4 如何替换成自己的数据集

只需要做三件事：

1. 把自己的图片放入 `data/raw/images/`
2. 把自己的 YOLO 标签放入 `data/raw/labels/`
3. 根据自己的类别修改命令中的 `--classes`

例如：

```bash
python -m src.data_check --classes "scratch,crack,inclusion,pitted_surface,rolled_in_scale,patch"
```

如果你的类别更多，比如：

```bash
python -m src.data_check --classes "hole,oil_spot,breakage,stain"
```

后续 `data_split.py` 会自动把新的类别名写入 `data.yaml`。

## 6. 标注规范设计

### 6.1 缺陷类别定义

| 类别 | 含义 | 典型视觉特征 |
|---|---|---|
| scratch | 划痕 | 细长线状、方向明显、长度通常大于宽度 |
| crack | 裂纹 | 断裂状纹理，边界更不规则，通常较深 |
| inclusion | 夹杂 | 材料内部异物暴露到表面，斑块感较强 |
| pitted_surface | 麻点 / 凹坑 | 小而密集的点状凹陷 |
| rolled_in_scale | 氧化铁皮压入 | 条带状或片状压入痕迹，纹理粗糙 |
| patch | 斑块 | 局部块状异常，边缘相对完整但材质不一致 |

### 6.2 标注原则

- 边界框要尽量紧贴缺陷主体，避免把大面积正常背景框进去。
- 缺陷轮廓不规则时，以“覆盖主要异常区域”为原则，不必强行贴合边缘噪声。
- 对于细长裂纹 / 划痕，优先完整覆盖目标长度方向，宁可少量保留上下背景，也不要切断目标。
- 同一张图中多个独立缺陷必须分别标注，不要合并成一个大框。
- 不确定是否为缺陷的弱纹理样本，建议暂时不标或单独复核，避免引入噪声标签。

### 6.3 多目标重叠处理原则

- 如果两个缺陷在空间上独立但局部重叠，分别标注两个框。
- 如果多个小缺陷紧密成簇，并且在业务上希望按“一个缺陷区域”处理，可以框成一个较大目标，但要在全数据集中保持一致。
- 如果类别不同且发生交叉覆盖，优先根据主要缺陷区域分别标注，避免同一目标出现多类别多框混乱标注。

### 6.4 小目标处理建议

- 对于小缺陷，尽量在高清图上标注，不建议先强压缩后标注。
- 小目标边界框可以适当保留极少量背景，以保证框不至于过小难以学习。
- 训练阶段建议尝试更大的 `imgsz`，例如 `640 -> 960`，提升小目标召回。
- 如果小目标占比较高，可以增加此类样本比例，或扩充 close-up 样本。

### 6.5 易混类别说明

- `scratch` 与 `crack`：都可能呈现线状，但 crack 往往更深、更断裂、纹理更不连续。
- `patch` 与 `inclusion`：都可能是块状异常，但 inclusion 更偏“异物夹杂”，patch 更偏局部材质变化或附着异常。
- `pitted_surface` 与 `rolled_in_scale`：前者更偏点状凹坑，后者更偏片状 / 条带状压入纹理。

统一建议：先写一版标注规范文档，再进行多人标注和抽样复核，尽量降低类别定义漂移。

## 7. 训练方法

### 7.1 数据清洗

先检查原始数据：

```bash
python -m src.data_check
```

输出结果：

- `data/dataset_report/dataset_check_report.json`
- `data/dataset_report/dataset_issues.csv`
- `data/dataset_report/valid_pairs.csv`

### 7.2 数据划分

```bash
python -m src.data_split --train-ratio 0.7 --val-ratio 0.2 --test-ratio 0.1
```

输出结果：

- `data/processed/images/train`
- `data/processed/images/val`
- `data/processed/images/test`
- `data/processed/labels/train`
- `data/processed/labels/val`
- `data/processed/labels/test`
- `data/processed/data.yaml`

### 7.3 开始训练

```bash
python -m src.train ^
  --data data/processed/data.yaml ^
  --model yolov8n.pt ^
  --epochs 100 ^
  --batch 16 ^
  --imgsz 640 ^
  --lr0 0.01 ^
  --device 0
```

可调参数说明：

- `--model`：基础模型，可选 `yolov8n.pt`、`yolov8s.pt` 等
- `--epochs`：训练轮数
- `--batch`：批大小
- `--imgsz`：输入尺寸
- `--lr0`：初始学习率
- `--device`：`0` 表示 GPU，`cpu` 表示 CPU
- `--optimizer`：优化器，默认 `auto`
- `--patience`：早停轮数

训练输出保存在：

- `models/<run_name>/weights/best.pt`
- `models/<run_name>/weights/last.pt`
- `models/<run_name>/results.png`
- `models/<run_name>/train_summary.json`

## 8. 评估方法

### 8.1 常规评估

```bash
python -m src.evaluate ^
  --model models/steel_defect_yolov8_xxx/weights/best.pt ^
  --data data/processed/data.yaml ^
  --split val ^
  --imgsz 640 ^
  --batch 16 ^
  --device 0
```

输出指标包括：

- Precision
- Recall
- mAP50
- mAP50-95

评估结果会保存到：

- `outputs/eval/<run_name>/metrics_summary.json`
- `outputs/eval/<run_name>/metrics_summary.csv`
- `outputs/eval/<run_name>/confusion_matrix.png`
- `outputs/eval/<run_name>/PR_curve.png`

### 8.2 如何看指标

- Precision 高：误检少，模型更“谨慎”
- Recall 高：漏检少，模型更“敏感”
- mAP50：IoU=0.5 下检测效果
- mAP50-95：多个 IoU 阈值上的综合指标，更严格，更适合面试展示

### 8.3 误检漏检分析

```bash
python -m src.error_analysis ^
  --model models/steel_defect_yolov8_xxx/weights/best.pt ^
  --data data/processed/data.yaml ^
  --split test ^
  --conf 0.25 ^
  --iou-match 0.5 ^
  --device 0
```

输出内容：

- `outputs/badcases/badcase_summary.json`
- `outputs/badcases/badcase_report.md`
- `outputs/badcases/badcase_details.csv`
- `outputs/badcases/missed_detection/`
- `outputs/badcases/false_positive/`
- `outputs/badcases/class_confusion/`

这个模块非常适合在面试中讲“模型为什么会错、我是怎么分析问题的”。

## 9. 推理与部署方法

### 9.1 单张图片推理

```bash
python -m src.infer ^
  --model models/steel_defect_yolov8_xxx/weights/best.pt ^
  --source demo.jpg ^
  --conf 0.25 ^
  --device 0
```

### 9.2 文件夹批量推理

```bash
python -m src.infer ^
  --model models/steel_defect_yolov8_xxx/weights/best.pt ^
  --source your_test_images ^
  --conf 0.25 ^
  --device 0
```

推理结果保存在：

- `outputs/infer/`：带检测框图片
- `outputs/infer/predictions.csv`：逐目标预测结果
- `outputs/infer/infer_summary.csv`：逐图片结果概览

### 9.3 启动 Gradio Demo

```bash
python app.py
```

启动后浏览器访问：

```text
http://127.0.0.1:7860
```

页面支持：

- 上传一张图片
- 返回检测结果图
- 返回检测到的缺陷类别
- 返回每个框的置信度
- 自动加载 `models/` 目录下最新的 `best.pt`

如果想指定模型路径，可以直接在页面文本框里填写。

## 10. 常见问题

### Q1：没有 GPU，可以跑吗？

可以。把命令里的 `--device 0` 改成 `--device cpu` 即可。但训练会慢很多，建议先跑一个小数据集做演示。

### Q2：训练时报 CUDA / torch 安装问题怎么办？

优先根据自己显卡和 CUDA 版本安装对应的 PyTorch，再执行：

```bash
pip install -r requirements.txt
```

### Q3：评估目录下没看到混淆矩阵？

请确认使用了 `src.evaluate.py`，该脚本会调用 YOLOv8 的 `plots=True`。如果版本较旧，建议升级 `ultralytics`。

### Q4：标签为空一定是错吗？

在“检测缺陷”任务里，如果一张图片明确是无缺陷样本，也可以保留空标签作为负样本。但本项目默认把空标签当作需要人工复核的样本，以保证演示场景更规范。

### Q5：为什么 bad case 分析很重要？

因为面试官不只关心你会“跑训练”，更关心你是否知道模型错在哪里，以及下一步怎么优化。

### Q6：公开数据集类别和我的项目类别不一致怎么办？

你可以替换成自己的类别名，只要保证 YOLO 标签中的 `class_id` 和 `--classes` 顺序一致即可。

### Q7：可以换成 Streamlit 吗？

可以，但 Gradio 更适合快速展示上传图片和返回结果图，因此这里优先使用 Gradio。

## 11. 简历写法建议

这一类项目在简历里不要只写“用 YOLOv8 做了检测”，而要强调完整链路和你的工程贡献。建议按“数据治理 + 模型训练 + 结果分析 + 部署展示”的逻辑写。

推荐写法要点：

- 写清楚场景：工业表面缺陷检测 / 钢板缺陷检测
- 写清楚模型：YOLOv8
- 写清楚你做了什么：数据清洗、标注规范、训练调参、误检漏检分析、部署 Demo
- 写清楚结果：使用了哪些指标评估，是否有精度提升或系统化输出

## 12. 面试讲解思路

建议按以下顺序讲项目：

1. 业务背景：工业质检对漏检很敏感，希望替代部分人工检查。
2. 数据准备：先定义缺陷类别，再做数据清洗和标注规范统一。
3. 模型选择：YOLOv8 推理速度快，工程上容易部署，适合工业检测 Demo。
4. 训练策略：从 `yolov8n.pt` 起步，逐步调 batch、imgsz、lr0 等参数。
5. 评估指标：不仅看 mAP，也看 Precision / Recall 和 bad cases。
6. 结果分析：重点讲误检、漏检和类别混淆分别是什么原因。
7. 工程落地：最后用 Gradio 做一个上传图片即可演示的页面。

---

## 本地运行步骤

### 1. 创建虚拟环境

```bash
python -m venv .venv
```

Windows 激活：

```bash
.venv\Scripts\activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 准备数据

将图片放到：

```text
data/raw/images/
```

将标签放到：

```text
data/raw/labels/
```

### 4. 数据检查

```bash
python -m src.data_check
```

### 5. 划分数据

```bash
python -m src.data_split
```

### 6. 训练模型

```bash
python -m src.train --model yolov8n.pt --epochs 100 --batch 16 --imgsz 640 --device 0
```

### 7. 评估模型

```bash
python -m src.evaluate --model models/<run_name>/weights/best.pt --data data/processed/data.yaml --split val
```

### 8. 误检漏检分析

```bash
python -m src.error_analysis --model models/<run_name>/weights/best.pt --data data/processed/data.yaml --split test
```

### 9. 推理

```bash
python -m src.infer --model models/<run_name>/weights/best.pt --source your_image_or_folder
```

### 10. 启动 Demo

```bash
python app.py
```

---

## 如果没有数据集，该如何准备

### 方案 1：直接使用公开数据集

- 搜索并下载 NEU-DET 或其他钢板缺陷数据集
- 将标注统一转成 YOLO 格式
- 放入 `data/raw/images` 和 `data/raw/labels`

### 方案 2：找 YOLO 格式现成数据

- 从 Roboflow / Kaggle 搜索 “steel defect detection yolo”
- 下载后直接替换 `data/raw/` 内容

### 方案 3：自制小型演示集

- 手动收集几十到几百张工业表面图片
- 使用 LabelImg、Label Studio、CVAT 完成标注
- 先完成一个小型版本，确保项目可以完整跑通

对于求职展示来说，优先保证：

- 数据结构规范
- 工程脚本可运行
- 能解释误检漏检
- 有 Demo 可展示

---

## 3 条适合写进简历的项目描述

1. 基于 Ultralytics YOLOv8 独立搭建工业表面缺陷检测系统，完成数据清洗、YOLO 格式标注规范设计、模型训练、评估分析和 Gradio Demo 部署，形成完整工程闭环。
2. 针对钢板表面划痕、裂纹、夹杂等 6 类缺陷实现目标检测流程，编写数据质量检查脚本，自动识别坏图、空标签、类别越界和异常框，提升训练数据可用性与标注一致性。
3. 构建 Precision、Recall、mAP50、mAP50-95 指标评估与 bad case 分析模块，支持漏检、误检、类别混淆样本自动归档和可视化输出，提升模型问题定位效率。

## 1 分钟项目介绍口述稿

这个项目是我为了模拟真实工业质检场景做的一个工业表面缺陷检测系统，主要采用 YOLOv8 做目标检测。项目不只是训练一个模型，而是从数据整理开始做了完整闭环，包括原始图片和标签的一一对应检查、空标签和异常框清洗、标注规范设计、训练调参、指标评估、误检漏检分析，以及最后的 Gradio Demo 部署。  
在工程实现上，我把数据检查、数据划分、训练、评估、bad case 分析和推理都拆成了独立脚本，便于复用和后续扩展。  
如果面试官关注落地能力，我会重点讲我是怎么通过 bad case 分析去定位漏检和类别混淆问题，以及为什么工业项目里数据质量和标注一致性往往比单纯换模型更重要。

## 面试官可能会追问的 10 个问题及回答要点

### 1. 为什么选择 YOLOv8，而不是 Faster R-CNN 或 YOLOv5？

- YOLOv8 上手快、社区成熟、训练与推理一体化
- 对求职展示来说，能兼顾精度、速度和工程实现效率
- 后续部署 Demo 更方便

### 2. 这个项目里你觉得最重要的部分是什么？

- 不是单纯训练模型，而是数据治理和 bad case 分析
- 工业检测中，数据质量直接决定模型上限

### 3. 空标签为什么要检查？

- 空标签可能是真负样本，也可能是漏标
- 如果来源不明确，会干扰训练
- 本项目默认先做复核，再决定是否保留为空样本

### 4. Precision 和 Recall 如何权衡？

- 工业场景通常更关心 Recall，避免漏检
- 但 Precision 太低会增加人工复检成本
- 所以要结合业务成本和 bad case 一起看

### 5. 漏检通常是什么原因导致的？

- 小目标太小
- 缺陷对比度低
- 训练集同类样本不足
- 标注框不一致导致学习困难

### 6. 误检通常怎么优化？

- 增加无缺陷负样本
- 增加 hard negative 样本
- 调整置信度阈值
- 优化类别定义，减少语义重叠

### 7. 类别混淆怎么处理？

- 先看是否是类别定义本身重叠
- 再看标注边界是否不一致
- 必要时合并类别或增加更有区分度的数据

### 8. 你在这个项目里做了哪些工程化工作？

- 脚本模块化
- 报告自动导出
- 推理结果结构化保存
- Gradio 快速部署演示

### 9. 如果要继续优化，你下一步会做什么？

- 做更细的类别分布分析
- 针对小目标调大输入尺寸
- 加入更强的数据增强
- 按 bad case 定向补样本

### 10. 如果落地到真实产线，还要补什么？

- 与相机 / 产线系统对接
- 模型压缩与推理加速
- 在线监控和日志告警
- 持续数据回流和主动学习机制
