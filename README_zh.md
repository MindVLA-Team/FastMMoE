# [CVPR 2026 Findings] FastMMoE: 基于动态专家激活与路由感知Token剪枝的多模态大模型加速框架



[[论文]](https://arxiv.org/abs/2511.17885) [[**🇺🇸 English**](./README.md)]

**FastMMoE** 是一个专为基于混合专家（MoE）架构的多模态大语言模型（MLLMs）设计的**训练无关（Training-free）**加速框架。通过**动态专家激活（Dynamic Expert Activation）**和**路由感知Token剪枝（Routing-Aware Token Pruning）**两大核心策略，FastMMoE 在保持模型性能的同时，显著降低了推理延迟和计算开销（FLOPs）。

本仓库包含 FastMMoE 的官方实现，支持 **InternVL3.5** 和 **DeepSeek-VL2**。

---

## 📂 代码结构

代码仓库主要分为三个文件夹，分别用于不同的测试目的：

```text
├── DeepSeek-VL2       # DeepSeek-VL2 实现代码（用于性能测试）
│   ├── DeepSeek_VL2_paper.pdf
│   ├── VLMEvalKit     # 适配 DeepSeek-VL2 的 VLMEvalKit
│   ├── deepseek_vl2   # 模型核心代码
│   └── ...
├── Internvl3_5        # InternVL3.5 实现代码（用于性能测试）
│   └── VLMEvalKit     # 适配 InternVL3.5 的 VLMEvalKit
├── lmms-eval          # 延迟/速度测试（支持 Batch Size > 1）
└── README_zh.md

```

* **Internvl3_5 & DeepSeek-VL2**: 这两个文件夹主要用于**性能指标测试**（如 MMMU, OCRBench 等），基于 `VLMEvalKit` 框架。
* **lmms-eval**: 该文件夹专门用于**延迟（Latency）测速**（特别是 Prefill 阶段），因为原版 `VLMEvalKit` 不支持 `batch_size > 1` 的情况。
* *注意：lmms-eval 仅用于测速，其输出的准确率指标不具有代表性，请勿参考。*



---

## 🛠️ 安装与环境配置

**重要提示：** 为了防止依赖冲突，这三个文件夹对应**三种独立的虚拟环境**。请分别配置。

### 1. InternVL3.5 环境

用于 InternVL3.5 的性能评估。

```bash
conda create -n internvl3 python=3.10 -y

cd Internvl3_5/VLMEvalKit
pip install -e .

pip install flash-attn --no-build-isolation
```

### 2. DeepSeek-VL2 环境

用于 DeepSeek-VL2 的性能评估。注意需要两步安装。

```bash
conda create -n deepseek_vl python=3.10 -y

cd DeepSeek-VL2
pip install -e .
cd VLMEvalKit
pip install -e .

pip install flash-attn --no-build-isolation

```

### 3. Latency 测速环境 (lmms-eval)

用于延迟测试。

```bash
conda create -n lmms_test python=3.10 -y

cd lmms-eval
pip install -e .

pip install flash-attn --no-build-isolation
```

---

## ⚙️ 路径配置

在运行测试之前，需要修改配置文件中的模型路径。

**对于 InternVL3.5:**
修改 `Internvl3_5/VLMEvalKit/vlmeval/config.py`:

```python
"InternVL3_5-30B-A3B": partial(
    InternVLChat, 
    model_path="/你的模型路径/opengvlab__internvl3_5-30b-a3b", # <--- 修改此处
    version="V2.0"
),

```

**对于 DeepSeek-VL2:**
修改 `DeepSeek-VL2/VLMEvalKit/vlmeval/config.py`:

```python
deepseekvl2_series = {
    "deepseek_vl2_tiny": partial(
        DeepSeekVL2, model_path="/你的模型路径/deepseek-vl2-tiny" # <--- 修改此处
    ),
    # ... 根据需要修改其他尺寸
    "deepseek_vl2": partial(DeepSeekVL2, model_path="/你的模型路径/deepseek-vl2"),
}

```

---

## 🚀 运行示例

### 1. InternVL3.5 性能评估

运行脚本位于 `Internvl3_5/VLMEvalKit/scripts/run_internvl.sh`。

**关键超参数说明：**

* `REDUCTION_LAYER_IDX`: 开始进行专家激活减少的层索引。
* `VISION_EXPERT_REDUCE_FACTOR`: 视觉 Token 的专家保留比例（如 0.5 表示减少一半激活专家）。
* `MERGE_RATIO`: Token 合并比例 。
* `KEEP_TOKEN_RATIO`: 剪枝后的 Token 总保留率（如 0.75, 0.5, 0.25）。

```bash
# run_internvl.sh 示例内容
export LMUData="your/data/path"
export REDUCTION_LAYER_IDX=2
export VISION_EXPERT_REDUCE_FACTOR=0.5
export TOKEN_MERGE_STRATEGY='hybrid' # 结合路由相似度和注意力权重
export BASE_ALPHA=0.5
export MERGE_RATIO=0.025
export TOKEN_MERGE_METHOD='mlerp'
export MERGE_LAYER_LOCS="5,8,12" # 在第 5, 8, 12 层进行剪枝
export KEEP_TOKEN_RATIO="0.75" 

# 脚本内部会自动将 0.75 转换为每阶段保留 "0.91,0.91,0.91"

GPU=8
torchrun --nproc-per-node=$GPU run.py --model InternVL3_5-30B-A3B --data MMMU_DEV_VAL --verbose --work-dir './outputs/InternVL3_5-30B-A3B'

```

### 2. DeepSeek-VL2 性能评估

运行脚本位于 `DeepSeek-VL2/VLMEvalKit/scripts/run_deepseek.sh`。

```bash
# run_deepseek.sh 示例内容
export LMUData="your/data/path"
export REDUCTION_LAYER_IDX=2
export VISION_EXPERT_REDUCE_FACTOR=0.5
export MERGE_LAYER_LOCS="2,5,8"
export TOKEN_MERGE_STRATEGY="hybrid"
export TOKEN_MERGE_METHOD='mlerp'
export BASE_ALPHA=0.3
export MERGE_RATIO=0.05
export KEEP_TOKEN_RATIO="0.91,0.91,0.91"
export ROUTING_SIMILARITY_WINDOW_SIZE=3

GPU=8
torchrun --nproc-per-node=$GPU run.py --model deepseek_vl2 --data OCRBench ScienceQA_TEST --verbose --work-dir ./outputs/deepseek_vl2 --reuse --judge exact_matching

```

### 3. Latency 测速 (lmms-eval)

我们使用 `mmmu_val` 任务进行测速，以支持 Batch 推理。

**数据路径配置：**
运行前请务必修改 `lmms-eval/lmms_eval/tasks/mmmu/mmmu_val.yaml` 中的 `dataset_path`：

```yaml
# 位于 lmms-eval/lmms_eval/tasks/mmmu/mmmu_val.yaml
dataset_path: /你的数据路径/lmms_data/llms_MMMU  # <--- 请修改为你的本地路径

```

**启动命令：**
使用以下命令启动测速：

```bash
bash lmms-eval/examples/models/internvl3.sh mmmu_val

```

**注意：** 此脚本主要用于测试 **Prefill 阶段延迟**，其输出的准确率指标不具有参考价值。


## 🧩 核心算法实现

本项目关于**动态专家激活**与**路由感知 Token 剪枝**的核心逻辑代码位于以下目录：

| 模型架构 | 代码路径 |
| :--- | :--- |
| **InternVL3.5** | [`Internvl3_5/VLMEvalKit/vlmeval/vlm/internvl`](./Internvl3_5/VLMEvalKit/vlmeval/vlm/internvl) |
| **DeepSeek-VL2** | [`DeepSeek-VL2/deepseek_vl2/models`](./DeepSeek-VL2/deepseek_vl2/models) |

## 🙏 致谢

我们衷心感谢以下开源项目为本研究提供的代码基础和对比基线：

* [**VLMEvalKit**](https://github.com/open-compass/VLMEvalKit)
* [**lmms-eval**](https://github.com/EvolvingLMMs-Lab/lmms-eval)
* [**FastV**](https://github.com/pkunlp-icler/FastV)
* [**SparseVLMs**](https://github.com/Gumpest/SparseVLMs)
* [**PyramidDrop**](https://github.com/Cooperx521/PyramidDrop)

---

## 📜 引用

如果您觉得 FastMMoE 对您的研究有帮助，请引用我们的论文：

```bibtex
@article{xia2025fastmmoe,
  title={FastMMoE: Accelerating Multimodal Large Language Models through Dynamic Expert Activation and Routing-Aware Token Pruning},
  author={Xia, Guoyang and Ding, Yifeng and Li, Fengfa and Ren, Lei and Chen, Wei and Feng, Fangxiang and Wang, Xiaojie},
  journal={arXiv preprint arXiv:2511.17885},
  year={2025}
}

```
