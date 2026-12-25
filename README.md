<div align="center">

# Basetao-215M

**中文大语言模型系列 · Base & Instruct**

[Hugging Face](https://huggingface.co/tao565/Basetao-215M) · [模型下载](#模型下载) · [快速开始](#快速开始) · [评测结果](#评测结果) · [架构设计](#架构设计) · [分词器](#tokenizer) · [训练方法](#训练方法) · [联系我们](#联系我们)

</div>

## 模型概览

Basetao-215M 是面向中文文本生成与指令跟随的稠密语言模型系列。分词器与模型均从零训练。模型采用 18 层解码器架构，结合分组查询注意力、旋转位置编码与共享词嵌入，在 2.15 亿参数规模下提供两种可独立部署的模型。

- **Basetao-215M-Base · 基座大语言模型**　通过自回归预训练学习中文文本分布，面向开放式续写、领域继续预训练和下游微调。
- **Basetao-215M-Instruct · 指令大语言模型**　在 Base 上进行全参数监督微调，面向单轮问答与指令跟随。在相同中文指令验证集上，参考回答的困惑度较 Base 降低 **40.3%**。

两个版本共享分词器和推理接口。仓库提供从分词器训练、模型预训练、指令微调到评测的 PyTorch 实现。

## 模型下载

[Hugging Face 文件列表](https://huggingface.co/tao565/Basetao-215M/tree/main) · [SHA-256 校验值](https://huggingface.co/tao565/Basetao-215M/raw/main/SHA256SUMS.txt) · [快速开始](#快速开始)

Instruct 包含微调后的完整参数。单轮问答仅需下载 Instruct 权重，使用 --chat 启动。

| 模型 | 用途 | 权重下载 | 放入项目目录 |
| --- | --- | --- | --- |
| **Basetao-215M-Instruct** | 单轮问答、指令跟随 | [sft_best.pth](https://huggingface.co/tao565/Basetao-215M/resolve/main/sft_best.pth) | `sft_model_215M/` |
| **Basetao-215M-Base** | 文本续写、继续预训练、重新微调 | [pretrain_1024_18_6144.pth](https://huggingface.co/tao565/Basetao-215M/resolve/main/pretrain_1024_18_6144.pth) | `base_model_215M/` |

每份权重约 861 MB，采用 PyTorch `state_dict` 格式。两个模型共用仓库内的[分词器](tokenizer_tao/)和[推理脚本](code/inference.py)。

## 评测结果

对两个检查点使用相同的输入和计分位置。在 953 条指令验证样本上，Instruct 的回答 PPL 从 13.38 降至 **7.99**（下降 40.3%）。在通用文本抽样上，PPL 从 14.15 升至 15.23（上升 7.6%）。

| 评测任务 | 样本 | 计分 token | Base Loss ↓ | Base PPL ↓ | Instruct Loss ↓ | Instruct PPL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seq-Monkey 文本续写 | 512 | 196,579 | **2.6494** | **14.15** | 2.7230 | 15.23 |
| Alpaca 中文指令回答 | 953 | 152,857 | 2.5938 | 13.38 | **2.0784** | **7.99** |

- **通用文本**　以 Python 随机种子 42，从 Seq-Monkey 无放回抽取 512 行。样本可能与预训练数据重叠，用于同语料对照。
- **指令回答**　使用 SFT 期间选取最佳权重的验证集。两个模型都接收相同的对话模板，仅对参考回答及结束符计分。

两行的文本分布和监督范围不同。请在同一行内比较模型。

## 训练曲线

### 预训练 · Base

![预训练损失、困惑度和学习率随训练步数的变化](docs/assets/pretrain.png)

[SwanLab · 基座预训练](https://swanlab.cn/@tao565/Basetao/runs/tcrpt8ud)　图示为继续预训练之前的实验。浅色线为原始记录，深色线为 50 点移动平均。

### 指令微调 · Instruct

![早期 SFT 的训练损失和学习率，以及两次实验的逐轮验证损失](docs/assets/sft.png)

[SwanLab · 指令微调](https://swanlab.cn/@tao565/Basetao/runs/w9nnhmlu)　左图与中图展示首次实验的训练损失和学习率，深色损失曲线为 15 点移动平均。右表在同一验证集上比较两次实验，Final 对应本次发布的 Instruct 模型。

## 架构设计

模型含 **215,127,040** 个独立参数，按共享权重去重统计。Basetao 使用 **Pre-Norm Decoder-only Transformer**。每层依次执行因果自注意力与门控前馈网络，两条分支均在计算前应用 RMSNorm，并通过残差连接保留输入。

| 组件 | 配置 | 实现 |
| --- | --- | --- |
| 主干 | 18 层，隐藏维度 1,024 | 稠密 Transformer，无 MoE 路由 |
| 分组查询注意力 | 16 个查询头，8 个 KV 头，头维度 64 | 每两个查询头共享一组键和值 |
| 位置编码 | RoPE，θ = 10,000 | 在查询与键上施加旋转，训练序列上限 512 |
| 前馈网络 | SwiGLU，2,752 中间维度 | 两路上投影，SiLU 门控后投影回 1,024 维 |
| 归一化 | RMSNorm，ε = 1e-5 | 层内两次，输出投影前一次 |
| 词嵌入 | Byte-level BPE，6,144 个词元 | 输入嵌入与输出投影共享权重 |

GQA 将 K、V 的投影宽度分别从 1,024 减至 512。实现中会在注意力计算前展开 KV 头，因此不能据此推断整层显存减半。共享输入输出权重省去一张 6,144 × 1,024 的矩阵，减少 6,291,456 个独立参数。

[模型实现](code/model.py) · [分词器训练](code/train_tokenizer.py) · [数据与损失掩码](code/Dataset.py)

## Tokenizer

Basetao 采用**自主训练的 Byte-level BPE 分词器**，基于 Seq-Monkey 中文通用语料从零构建包含 6,144 个词元的专属词表。基座预训练、指令后训练与模型推理共用同一套词表和合并规则。

| 配置项 | Basetao Tokenizer |
| --- | --- |
| 分词算法 | Byte-level BPE |
| 词表规模 | 6,144 个词元，含特殊标记 |
| 对话格式 | ChatML 风格，支持 system、user、assistant 角色 |
| 消息边界 | <code>&lt;&#124;im_start&#124;&gt;</code> 和 <code>&lt;&#124;im_end&#124;&gt;</code> |

[训练代码](https://github.com/tao565/Basetao/blob/main/code/train_tokenizer.py) · [词表与合并规则](https://huggingface.co/tao565/Basetao-215M/blob/main/tokenizer.json) · [对话模板](https://huggingface.co/tao565/Basetao-215M/blob/main/tokenizer_config.json)

## 快速开始

在仓库根目录执行。以下命令适用于 Windows PowerShell 和支持 CUDA 12.8 的 NVIDIA 环境。推理只需所选模型的权重和仓库内的分词器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers==5.27.0 numpy==2.5.5
```

**下载权重**　从项目根目录运行，按需选择一条。命令会写入上表中的推理路径，已有同名本地权重时请先备份。

`powershell
# 单轮问答
.\.venv\Scripts\hf.exe download tao565/Basetao-215M sft_best.pth --local-dir sft_model_215M
# 文本续写
.\.venv\Scripts\hf.exe download tao565/Basetao-215M pretrain_1024_18_6144.pth --local-dir base_model_215M
`

**单轮问答**

```powershell
.\.venv\Scripts\python.exe .\code\inference.py --chat
```

一次本地采样的输出如下。默认采样温度为 0.7，Top-K 为 40，最多生成 100 个新 token。

```text
你：你是谁
Basetao：我是一个人工智能助手,我致力于帮助用户解决问题。
```

**文本续写**

```powershell
.\.venv\Scripts\python.exe .\code\inference.py
```

输入 `exit` 或 `quit` 退出。PyCharm 直接运行默认进入续写模式。使用 Instruct 时，在运行配置中传入 `--chat`。当前推理入口每次只处理一条用户消息，不保留历史对话。

## 训练方法

### 基座预训练 · Pre-training

Basetao-215M-Base 在中文通用语料上优化自回归语言建模目标。Byte-level BPE 分词器将文档映射为词元序列，模型通过因果注意力预测下一个词元。训练使用有效词元上的平均交叉熵，排除填充位置。

继续预训练阶段继承基座参数，对文档索引进行全局随机打乱，再按索引无放回读取语料。该设计将采样顺序与文件存储顺序解耦，无需将完整语料常驻内存。

### 指令后训练 · Post-training

Basetao-215M-Instruct 以基座权重初始化，在 [Alpaca GPT-4 中文指令数据](https://github.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/blob/main/data/alpaca_gpt4_data_zh.json) 上进行全参数监督微调。数据处理流程按用户消息去重，过滤空样本与超出上下文窗口的对话。

训练和推理共享[对话模板](tokenizer_tao/tokenizer_config.json)。模型读取完整的用户指令和角色标记，仅对助手回答及其结束符计算损失。每轮结束后，按验证集上的平均交叉熵选择发布权重。

| 优化配置 | Base · 继续预训练 | Instruct · 监督微调 |
| --- | ---: | ---: |
| 优化器 | AdamW | AdamW |
| 计算精度 | BF16 混合精度 | BF16 混合精度 |
| 有效批量 | 16 | 32 |
| 峰值学习率 | 1 × 10⁻⁴ | 2 × 10⁻⁵ |
| 学习率调度 | 余弦退火 | 线性预热 + 余弦退火 |
| 梯度裁剪范数 | 1.0 | 1.0 |

<details>
<summary>训练入口与数据格式</summary>

[预训练脚本](code/pretrain.py) 读取 data/mobvoi_seq_monkey_general_open_corpus.jsonl 的 	ext 字段。[微调脚本](code/sft.py) 读取 data/alpaca_gpt4_data_zh.json 的 instruction、input 和 output 字段。

`powershell
.\.venv\Scripts\python.exe .\code\pretrain.py --no-use_swanlab
.\.venv\Scripts\python.exe .\code\sft.py --epochs 2
`

以上为训练入口示例。发布权重的继续预训练采用全局索引采样和按时间调度的学习率，仓库默认脚本采用随机子集和按迭代步数调度的学习率。训练会覆盖同名权重，请先备份。

</details>

## 复现评测

准备两份权重、原顺序的 Seq-Monkey 文件和中文 Alpaca 文件，再运行[评测脚本](code/evaluate.py)。评测不更新参数，首次读取会顺序扫描语料。

```powershell
.\.venv\Scripts\python.exe .\code\evaluate.py
```

评测使用 `eval()` 和教师强制，批量为 2。CUDA 环境启用 BF16 混合精度。脚本汇总所有计分位置的负对数似然，再除以有效 token 总数。PPL 等于平均交叉熵的自然指数。比较不同检查点时应固定分词器、样本和掩码。

## 联系我们

欢迎交流模型架构、训练方法与评测结果。技术问题可提交至 [GitHub Issues](https://github.com/tao565/Basetao/issues)，研究交流与合作请联系 [tao.code.66@gmail.com](mailto:tao.code.66@gmail.com)。
