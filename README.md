# DogDefender - 犬种识别与疾病咨询系统

## 项目简介

**DogDefender** 是浙大城市学院智能物联网创新实践基地的学生团队在华为昇思MindSpore创新训练营开发的犬种识别与疾病咨询系统。项目结合基于YOLOv10的犬种检测和由大语言模型驱动的专家咨询服务。

### 核心功能模块

1. **犬种检测** (`inference/` 和 `predict_aipro/`):
   - 基于YOLOv10模型，支持识别120种犬类品种
   - 多推理后端：MindSpore (CPU/NPU)、ONNX Runtime、华为昇腾ACL
   - 通过Gradio网页界面实现实时检测
   - 支持MQTT协议的物联网集成

2. **疾病专家咨询服务** (`ask_online/`):
   - 基于DeepSeek-R1-Distill-Qwen-1.5B的兽医咨询系统
   - 使用LoRA微调实现犬类疾病专业知识
   - 提供Gradio网页界面和MQTT服务两种模式
   - 支持查询哈希缓存，实现响应追踪

3. **华为昇腾部署** (`predict_aipro/ACLLite/`):
   - ACLLite高层封装，简化CANN ACL接口调用
   - 在昇腾310B/310P/910B硬件上进行OM模型推理
   - DVPP硬件加速图像预处理

## 快速开始

### 环境要求

**核心依赖：**
- MindSpore（模型推理和训练）
- MindNLP（大语言模型和分词器）
- MindYOLO（YOLOv10实现）

**推理依赖：**
- Gradio（网页界面）
- OpenCV（图像处理）
- Pillow（图像读写）
- paho-mqtt（物联网通信）

**昇腾环境：**
- CANN 8.0RC2+（ACL运行时）
- ACLLite（通过`predict_aipro/ACLLite/build_so.sh`安装）
- ffmpeg（DVPP媒体处理）

### 安装依赖

```bash
# 安装推理依赖
pip install -r inference/requirements.txt

# 安装昇腾推理依赖
pip install -r predict_aipro/requirements.txt
```

## 使用指南

### 1. 犬种识别（MindSpore + Gradio网页界面）

```bash
cd inference
python app.py
# 在浏览器访问 http://localhost:7860
```

**功能特点：**
- 支持拖拽上传图片
- 实时显示检测结果和置信度
- 可调节置信度阈值
- 自动标注边界框和品种名称

### 2. 犬种识别（昇腾NPU + ACLLite）

```bash
cd predict_aipro

# 单张图片推理
python yolov10_acllite.py

# MQTT服务模式
python mqtt_predict.py
```

### 3. 疾病专家咨询服务

```bash
cd ask_online

# 交互式模式（Gradio网页界面）
python ask_base.py

# MQTT服务模式（带LoRA微调）
python ask_lora.py
```

**专家系统功能：**
- 专业的犬类疾病诊断建议
- 寄生虫防治指导
- 疫苗接种时间安排
- 常见症状处理方案

### 4. 测试模型检查点

```bash
cd tools
python ckpt_model_test.py
```

## 系统架构

### 模型训练与部署流程

```
MindSpore训练 (.ckpt) → ONNX导出 (.onnx) → 昇腾转换 (.om)
         ↓                    ↓                    ↓
    模型定义YAML        ONNX Runtime推理      ACLLite推理
```

- **配置文件：** `inference/`目录下的YAML文件定义模型架构和训练超参数
- **AIPP配置：** `predict_aipro/aipp.cfg`处理NPU预处理

### 坐标系统转换

YOLOv10输出格式为`[x1, y1, x2, y2, conf, class_id]`，坐标位于640x640输入空间。

**转换流程**（`inference/app.py:139-236`和`predict_aipro/yolov10_acllite.py:51-67`）：

1. **去除填充** - 减去letterbox的`left`和`top`偏移量
2. **反缩放** - 除以缩放比例`r`
3. **裁剪边界** - 限制在原始图像范围内

⚠️ **注意：** 后处理时不要交换x/y轴或转换为中心点+宽高格式。

### MQTT集成架构

检测服务和专家服务都支持MQTT，通过查询哈希实现消息匹配：

```
客户端 → dog/input (图片) → 检测服务
                                ↓
检测服务 → dog/output (品种名称) → 客户端
                                ↓
客户端 → dog/expert/input (问题+品种+哈希) → 专家服务
                                              ↓
专家服务 → dog/expert/output (建议+哈希) → 客户端
```

### ACLLite资源管理

`predict_aipro/yolov10_acllite.py:17-76`中的`SampleYOLOV10`类遵循ACL生命周期：

```python
init_resource()  # 初始化ACL资源和模型
    ↓
preprocess()     # 图像预处理（letterbox + 归一化）
    ↓
infer()          # 模型推理
    ↓
postprocess()    # 后处理（NMS + 坐标转换）
    ↓
release_resource()  # 释放资源（必须调用，防止内存泄漏）
```

### 大语言模型专家系统

使用DeepSeek-R1-Distill-Qwen-1.5B，通过LoRA在犬类疾病问答数据上微调：

- **训练数据：** `ask_online/dog.json`（症状 → 治疗方案对）
- **系统提示词：** 强制兽医专业角色（`ask_online/ask_lora.py:54`）
- **响应清理：** 移除`<think>`标签，隐藏推理过程
- **流式输出：** MindNLP的`TextIteratorStreamer`在Gradio中实现流式响应

### 犬种类别

120种犬类品种定义在以下文件中：
- `inference/app.py:52-73`
- `predict_aipro/classes.py`
- `predict_aipro/mqtt_predict.py:29-50`

添加新类别时需确保所有文件的一致性。

## 昇腾NPU部署指南

### 环境配置

1. **设置环境变量：**
```bash
export DDK_PATH=/usr/local/Ascend/ascend-toolkit/latest
export NPU_HOST_LIB=$DDK_PATH/runtime/lib64/stub
```

2. **ONNX转OM格式：**
```bash
atc --model=dog.onnx \
    --framework=5 \
    --output=dog \
    --soc_version=Ascend310B4 \
    --insert_op_conf=aipp.cfg
```

3. **放置模型文件：**
```bash
mv dog.om predict_aipro/models/dog.om
```

### 验证部署

```bash
cd predict_aipro
python yolov10_acllite.py
```

成功输出示例：
```
正在加载模型...
preprocess time: 15.2 ms
infer time: 8.3 ms
postprocess time: 2.1 ms
```

## 配置文件说明

| 文件 | 用途 |
|------|------|
| `inference/yolov10n.yaml` | 模型架构定义（YOLOv10-n变体） |
| `inference/hyp.scratch.low.yaml` | 训练超参数 |
| `predict_aipro/aipp.cfg` | 昇腾ATC的AIPP预处理配置 |
| `ask_online/dog.json` | 疾病专家微调数据集 |

## 重要实现细节

### Letterbox预处理

MindSpore和ACL流水线使用相同的letterbox逻辑。填充计算采用四舍五入避免1像素偏差：

```python
dw = (640 - new_w) / 2
dh = (640 - new_h) / 2
top = int(round(dh - 0.1))
left = int(round(dw - 0.1))
```

### 置信度阈值

- **Gradio界面默认阈值：** `0.25`（可通过滑块调节）
- **NPU推理阈值：** `0.5`（`predict_aipro/`中，提升性能）

### MindSpore上下文

Gradio应用使用CPU的图模式：

```python
ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")
```

NPU训练时将`device_target`改为`"Ascend"`。

## 已知问题与注意事项

1. **MQTT代理地址：** 代码中为空字符串，需手动配置
2. **模型路径：** DeepSeek模型路径硬编码为`../ask/DeepSeek-R1-Distill-Qwen-1.5B`
3. **字体路径：** Windows字体路径硬编码为`C:/Windows/Fonts/arial.ttf`（`inference/app.py:267`）

## 项目结构

```
DogDefender/
├── inference/              # MindSpore推理（Gradio网页界面）
│   ├── app.py             # 主应用程序
│   ├── yolov10n.yaml      # 模型配置
│   └── requirements.txt   # Python依赖
├── predict_aipro/         # 昇腾NPU推理
│   ├── ACLLite/           # ACL高层封装库
│   ├── yolov10_acllite.py # ACL推理脚本
│   ├── mqtt_predict.py    # MQTT服务
│   └── models/            # OM模型文件
├── ask_online/            # 疾病专家咨询
│   ├── ask_base.py        # 基础专家（Gradio）
│   ├── ask_lora.py        # LoRA微调专家（MQTT）
│   └── dog.json           # 微调数据集
├── dataset/               # 数据集下载脚本
├── tools/                 # 工具脚本
└── CLAUDE.md              # 开发者文档（英文）
```

## 技术栈

- **深度学习框架：** MindSpore
- **目标检测：** YOLOv10（MindYOLO实现）
- **大语言模型：** DeepSeek-R1-Distill-Qwen-1.5B（MindNLP）
- **网页界面：** Gradio
- **硬件加速：** 华为昇腾NPU（CANN + ACLLite）
- **通信协议：** MQTT（paho-mqtt）

## 贡献指南

欢迎提交Issue和Pull Request！在开发时请遵循：

1. 修改犬种类别时，同步更新所有相关文件
2. 添加新功能时，确保ACL资源正确释放
3. 更新坐标转换逻辑时，保持与letterbox预处理的一致性
4. 提交前测试MindSpore和ACL两种推理后端

## 许可证

Apache 2.0

---

**项目作者：** 2025年华为昇思MindSpore大模型创新训练营参赛团队

**技术支持：** 如有问题，请查阅`CLAUDE.md`获取详细的架构说明。
