# MemoPilot-Rec

> **Prefix-Tree Generative Retrieval + Collaborative-Prior Frozen LLM Reranking + 3-Tier Memory Multi-Turn GRPO**

将 **MemoPilot**（*From Player to Master: Enhancing Test-Time Learning of LLM Agents via Reinforcement Learning over Memory*, arXiv:2606.08656）与 **MiniOneRec**（*An Open-Source Framework for Scaling Generative Recommendation*, arXiv:2510.24431）深度融合的多轮推荐系统：

1. **离线前缀树约束召回（`retriever/`）**：复用 `MiniOneRec` 预训练 3 层语义 ID（SID）生成模型（`Industrial_ckpt` / `Office_ckpt`），通过 `SIDPrefixTrie` + `ConstrainedLogitsProcessor` 严格束搜索，为每轮交互离线召回 100% 合法且过滤已购历史的候选商品池。
2. **协同先验融合的零 SFT 冻结重排器（`env/rerank_player.py`）**：原生冻结的 `Qwen2.5-Instruct`（兼容本地 `hf` 批量推理与远程 `vllm` 服务）读取商品文本与 Copilot 策略做 Listwise 重排；采用**确定性候选打散（防位置偏置）+ 三档粗粒度协同置信标签 `[CF-Prior: High/Medium/Exploratory]`**，兼顾协同过滤先验与细粒度语义重排，并支持动态调节重排池大小 `--rerank_pool_size`。
3. **3-Tier 记忆副驾驶 + Multi-Turn GRPO（`train/train_grpo_recpilot.py`）**：轻量 LoRA Copilot 跨轮维护 `<reasoning>` + `<knowledge_base>` + `<final_strategy_prompt>` 三层 `<cheatsheet>`；以相对 `No Memory` 的反事实 `NDCG@10` 净增量为奖励（结合 `'None'` 安全弃权、动作成本与防 SID 泄露约束），零人工标注端到端训练。

---

## 目录结构

```text
memopilot-rec/
├── data/
│   └── build_episodes.py         # 多轮 Episode 切分、相邻去重与用户序列长度统计
├── retriever/
│   ├── prefix_trie.py            # 3 层 SID 前缀树与约束解码 LogitsProcessor
│   └── cache_candidates.py       # MiniOneRec 离线前缀树束搜索候选缓存
├── env/
│   ├── memory_template.py        # 3-Tier <cheatsheet> (Hypothesis-Verify-Confirm) 提示模板
│   ├── rerank_player.py          # 零 SFT 冻结重排器 (确定性洗牌 + CF-Prior 分档 + HF/vLLM 双后端)
│   ├── metrics_and_parser.py     # 标签校验、防 SID 泄露、Hit/NDCG/MRR 与 GRPO Advantage 计算
│   └── copilot_utils.py          # Copilot 批量采样生成工具
├── train/
│   └── train_grpo_recpilot.py    # Multi-Turn GRPO 训练脚本 (单卡共享底座 disable_adapter KL)
├── eval/
│   └── eval_recpilot.py          # 5 组基线对比、Active-Only 胜率诊断、JSON 与 Case Study 落盘
└── tests/
    └── test_core.py              # 核心模块单元测试
```

---

## 快速开始与四大核心实验矩阵

### 0. 环境准备与单元测试

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

### 实验一：标准 4 轮多轮推荐主实验（`Industrial_and_Scientific`）

```bash
# 1. 构建 4 轮多轮 Episode 与商品元数据 (无需 GPU)
python -m data.build_episodes \
  --minirec_dir ../MiniOneRec-main \
  --category Industrial_and_Scientific \
  --out_dir outputs/industrial \
  --init_hist_len 2 \
  --num_turns 4

# 2. 离线前缀树束搜索缓存 Top-30 合法候选 (需 GPU)
python -m retriever.cache_candidates \
  --ckpt_path ../MiniOneRec-main/ckpt/Industrial_ckpt \
  --data_dir outputs/industrial \
  --num_beams 35 \
  --top_k 30

# 3. Multi-Turn GRPO 训练 3-Tier Memory Copilot
python -m train.train_grpo_recpilot \
  --data_dir outputs/industrial \
  --copilot_model Qwen/Qwen2.5-3B-Instruct \
  --player_model Qwen/Qwen2.5-3B-Instruct \
  --recall_prior tiered \
  --rerank_pool_size 30 \
  --output_dir outputs/recpilot_lora \
  --gamma 0.0

# 4. 评测 5 组基线并导出指标 JSON 与典型用户 <cheatsheet> 演化案例
python -m eval.eval_recpilot \
  --data_dir outputs/industrial \
  --copilot_model Qwen/Qwen2.5-3B-Instruct \
  --lora_path outputs/recpilot_lora \
  --player_model Qwen/Qwen2.5-3B-Instruct \
  --recall_prior tiered \
  --rerank_pool_size 30 \
  --save_json outputs/industrial/eval_main.json \
  --save_cases outputs/industrial/eval_cases.json
```

### 实验二：协同先验分档与重排候选池大小消融

```bash
# 纯文本盲排消融 (--recall_prior none) vs 协同先验融合 (--recall_prior tiered)
python -m eval.eval_recpilot \
  --data_dir outputs/industrial \
  --lora_path outputs/recpilot_lora \
  --recall_prior none \
  --rerank_pool_size 20 \
  --save_json outputs/industrial/eval_ablation_noprior_pool20.json
```

### 实验三：长序列多轮压力测试（`num_turns=6`，验证上下文压缩与抗陈旧历史噪声）

```bash
python -m data.build_episodes \
  --minirec_dir ../MiniOneRec-main \
  --category Industrial_and_Scientific \
  --out_dir outputs/industrial_long \
  --init_hist_len 2 \
  --num_turns 6

python -m retriever.cache_candidates \
  --ckpt_path ../MiniOneRec-main/ckpt/Industrial_ckpt \
  --data_dir outputs/industrial_long \
  --num_beams 35 \
  --top_k 30

python -m eval.eval_recpilot \
  --data_dir outputs/industrial_long \
  --lora_path outputs/recpilot_lora \
  --save_json outputs/industrial_long/eval_long_horizon.json
```

### 实验四：跨类目零样本迁移（`Industrial` 训练的 Memory LoRA 直接迁移到 `Office_Products`）

```bash
python -m data.build_episodes \
  --minirec_dir ../MiniOneRec-main \
  --category Office_Products \
  --out_dir outputs/office \
  --init_hist_len 2 \
  --num_turns 4

python -m retriever.cache_candidates \
  --ckpt_path ../MiniOneRec-main/ckpt/Office_ckpt \
  --data_dir outputs/office \
  --num_beams 35 \
  --top_k 30

# 不重新训练，直接挂载 Industrial 训练出的 outputs/recpilot_lora 在 Office_Products 上零样本评测
python -m eval.eval_recpilot \
  --data_dir outputs/office \
  --lora_path outputs/recpilot_lora \
  --save_json outputs/office/eval_zeroshot_transfer.json \
  --save_cases outputs/office/eval_zeroshot_cases.json
```
