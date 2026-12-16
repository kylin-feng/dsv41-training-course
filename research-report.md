# DeepSeek V4.1 与多智能体 RL：一次“数据与环境驱动”的后训练升级

**研报类型**：技术拆解 + 产业分析  
**数据截止**：2026-12-16  
**作者**：fengq-studio  
**配套课件**：[训练现场 · 互动课件](index.html)

---

## 摘要

DeepSeek-V4.1-Flash 是一次以效率为优先的升级，而不是全系换代。它的核心变化有三点：

1. **架构效率**：Causal Encoder-Decoder（CED）+ CSA2 稀疏注意力 + FP4 KV，把 1M 上下文的主 KV 压到 **890 字节/token**，约为 V4-Flash 的 1/4、V1 的 1/437。
2. **预训练规模**：45T 多模态 token，从零训练，64K 序列起步，34T token 时扩到 1M；文本与多模态比例 7:1。
3. **后训练范式**：标准 `SFT → RL → on-policy distillation`，官方明确“不引入新算法”。提升主要来自合成任务、可验证环境、异步 RL 基建，以及多 Agent Agent Team 的初步 RL 实验。

多 Agent 部分是本报告最值得关注、也最需要谨慎看待的部分：DeepSeek 用同一个模型扮演 lead 与 teammate，奖励由任务得分、协作奖励、关键路径延迟惩罚组成；在 ProgramBench 和 FrontierSWE v2 上，多 Agent 在每个 deadline 都优于单 Agent，但作者标注为 **preliminary**。

**核心判断**：V4.1 的护城河不是某个 RL 算法，而是“把长上下文做便宜 + 把任务和环境做到极大规模”。前者决定单位经济，后者决定能力上限。

---

## 1. 版本定位：V4.1 只有 Flash 线

截至 2026-12-16，HuggingFace 上的 V4.1 家族只有：

- `deepseek-ai/DeepSeek-V4.1-Flash`（2026-10-16）
- `deepseek-ai/DeepSeek-V4.1-Flash-1017`（2026-11-10）
- `deepseek-ai/DeepSeek-V4.1-Flash-1214`（2026-12-14）

Pro 线仍是 V4-Pro（1.6T 总参数 / 49B 激活）。因此 V4.1 更像一次“小模型打大模型”的效率实验，而不是 V4 全系换代。

V4.1-Flash 是 **552B 总参数、8B prefill / 16B decode 激活**的多模态 MoE，从零训练，不是 V4-Flash 的继续微调。1214 更新主要改 Agent 侧：并行工具调用，Terminal-Bench 4.1 从 39.2 提到 61.1。

| 版本 | 时间 | 总参数 | 激活参数 | 上下文 | 关键变化 |
|---|---:|---:|---:|---:|---|
| V3 | 2024-12 | 671B | 37B | 128K | MoE + MLA + MTP |
| R1 | 2025-01 | 671B | 37B | 128K | GRPO + 可验证奖励 |
| V3.1 | 2025-08 | 671B | 37B | 128K | 思考 / 非思考混合 |
| V3.2 | 2025-12 | 671B | 37B | 128K | DSA 稀疏注意力 |
| V4-Pro | 2026-04 | 1.6T | 49B | 1M | CSA + HCA、mHC、Muon |
| V4-Flash | 2026-04 | 284B | 13B | 1M | V4 的小模型线 |
| **V4.1-Flash** | **2026-10** | **552B** | **8B / 16B** | **1M** | **CED + CSA2 + FP4 KV** |
| V4.1-Flash-1214 | 2026-12 | 552B | 8B / 16B | 1M | 并行工具调用 |

---

## 2. 架构：把 1M 上下文的账算便宜

### 2.1 Causal Encoder-Decoder

40 层 Transformer 拆成 20 层编码器 + 20 层解码器。解码器的全局 KV 不从每层自己的隐藏状态生成，而是由编码器最后层的隐藏状态投影而来。结果是：

- prefill 只激活 **8B**；
- decode 激活 **16B**。

这直接对应 Agent 场景的成本结构：输入长、输出短、工具调用多。prefill 占大头，所以把 prefill 做便宜比把 decode 做便宜更值钱。

### 2.2 CSA2：压缩稀疏注意力

每层三种静态模式之一：

- **Full**：全量注意力；
- **Reindex**：重排索引；
- **Reuse**：复用上一层的主 KV 和索引。

编码器 18 层 CSA2，压缩率 m=2，分 3 组，每组 6 层，首层 Full，其余 Reuse。解码器 20 层 CSA2，m=1，分 5 组，首组 Full，其余 Reuse；后四组首层 Reindex，其余 Reuse。

层级稀疏索引器把候选限制在 2048 个 block、每 block 8 个位置，共 16384 个候选；每 query 选 512 个 KV entry。深层索引成本不随上下文线性涨。

### 2.3 其他组件

- **Single-Pass mHC**：流形约束的超连接，替代普通残差，训练更稳。
- **Engram**：196B 参数的稀疏条件记忆，按 token 查表，补长尾知识。
- **DSpark**：半自回归投机解码，草稿 + 置信度调度验证。
- **FP4 主 KV**：E2M1 格式，每 16 通道一个 E4M3 scale，890 字节/token。
- **SWA Bounded Replay**：只回放最近 n_win 个 token 重建 SWA KV，持久 KV 占用约为 V4-Flash 的 1/8。

### 2.4 效率账本

| 指标 | V4.1-Flash | V4-Flash | V1 |
|---|---:|---:|---:|
| 主 KV / token | 890 B | ~3.56 KB | ~389 KB |
| 1M 上下文、单序列 | ~0.89 GB | ~3.56 GB | ~389 GB |
| 1M 上下文、64 并发 | ~57 GB | ~228 GB | ~24.9 TB |
| 相对 V1 | 1/437 | 1/109 | 1 |

> 按报告给出的倍数推算，只算主 KV，不含激活、框架开销与碎片。V1 数值为量级示意。

这组数字解释了两个问题：

1. **为什么 V4.1 强调 Agent**：代码 Agent 动辄几十万 token、多轮工具调用；KV 省 4 倍，等于同样显卡多跑 4 倍并发，或把上下文再拉长。
2. **为什么“1M 上下文”不是免费午餐**：即使 890 B/token，1M 单序列也要 0.89 GB；64 并发就是 57 GB。长上下文仍然贵，只是从“不可用”变成“可运营”。

---

## 3. 预训练：45T 多模态 token

- 45T 多模态 token，从零训练，无 instability。
- 文本 : 多模态 = 7 : 1。
- 稀疏注意力在 64K 序列训练；34T token 时扩到 1M。
- batch 固定 100.6M token；lr 2.6e-4，28T 后 cosine 衰减到 2.6e-5，40T 后保持。
- Muon 用于线性变换，AdamW 用于 RMSNorm 等非矩阵参数；embedding 和 prediction head 用 Sinkhorn-balanced update。
- 视觉编码器 DeepSeek-ViT 先在 47B 图文对上做 SigLIP 对比预训练，再接到 4B MoE 上做 236B token 自回归微调，最后丢弃 LLM，只保留视觉编码器。

数据侧有两个值得注意的选择：

1. **不做大规模多模态合成**，优先清洗和利用原生网页数据；用 SmolVLM 做严格质量打分。
2. **过滤“隐式重复”**：模型生成的、信息增益低的内容，以及低质量机器翻译，视为隐式重复，长训练中可能有害。

---

## 4. 后训练：算法没变，题库和环境变了

### 4.1 标准三段式

报告原文：`SFT → RL → on-policy distillation`，没有算法修改。所有实质变化在数据管线：

1. 合成多样、可验证的训练任务，带参考解和奖励信号；
2. 程序化构建并扩展交互式 Agent 环境；
3. 严格过滤、去重、难度校准，保证课程平衡。

任务被形式化为 `(problem, environment, verification)` 三元组，用难度和正确性作奖励，迭代训练模型的“出题能力”。任务在 RL 生命周期中被复用，轨迹反过来作为质量复审证据。

### 4.2 环境构建

**通用 Agent**：内部员工和外部伙伴自愿回流交互数据；根据真实工具接口构建大量 mocked tools；收集失败案例，生成单轮/多轮环境，重放失败并针对性 RL。

**编码 Agent**：两个来源——内部高复杂度/模型表现差的会话，以及 star 数达标的公开 GitHub 仓库。环境由多个专用 Agent 协作搭建：

- 判断项目能否容器化、能否自动验证；
- 选 commit 起点，设计实现方向和评测点（fail-to-pass / pass-to-pass）；
- 配依赖、写测试、清泄漏、打包镜像；
- 多个 Agent 试做，独立质检 Agent 审查；
- 修复 Agent 返工，重新验证。

### 4.3 异步 RL

- rollout 与训练同卡分时复用；
- sample-level dispatch 维持并发；
- 长度偏差：按数据集限并发、丢弃早返回短样本；
- off-policy：限制最大 staleness、对过期 token 做 loss mask；
- checkpoint 切换：token 级中断，KV 与专家路由持久化，断点续跑；
- 跨 scaffold 训练，模型合并后继续 RL，把并行 RL 的收益聚合起来。

### 4.4 可控推理努力度

把标量 `b ∈ 1..100` 作为条件信号，拼进 system prompt。对每个训练 prompt，在每个 effort 层采样 M_b 个回答；同一 `(x,b)` 内做组相对优势，不同 effort 的回答不直接比较。长度惩罚随 b 指数衰减：

```
k(b) = k0 * exp(-(b - b_min) / τ),  τ = λ * Δb
```

部署时一个 checkpoint 就能在 max=100、high=75、low=50 三档之间滑动，不用改权重或解码配置。

### 4.5 OPD：40+ 老师

最后阶段用 40 多个 teacher 模型，对全领域数据做全词表 on-policy distillation。学生先自己生成轨迹，teacher 在学生自己的轨迹上给 token 级分布；学生只学自己会走的路。异步生成同样启用。

---

## 5. 多 Agent：只到“初步实验”

### 5.1 Agent Team 的工程结构

DeepSeek Harness 的 Agent Team 模式：

- lead 可异步创建命名、持久的 teammate；
- teammate 以 fresh 模式（不带 lead 历史）或 fork 模式（一次性快照 lead 已完成轮次）启动；
- 所有 Agent 共享一个仓库 checkout，编辑立即互相可见；
- 通过持久 peer mailbox 通信：消息在下一步边界到达，唤醒 idle teammate，或恢复 inactive teammate；
- 共享 task board 维护任务归属、依赖、写作用域，带 revision 检查；
- lead 用 `list_agents` 监控状态，用 `wait_agent` 等待变化，必要时用 `interrupt_agent` 打断。

### 5.2 奖励设计

```
reward = 任务得分 + 协作奖励 − 关键路径延迟惩罚
```

- **协作奖励**：鼓励委派和 Agent 间通信。
- **关键路径延迟惩罚**：把执行事件和协作依赖表示成 DAG，token 数按固定 prefill/decode 速率折算成本，加真实工具耗时，取关键路径长度。这样奖励有用并行，惩罚无意义串行和同步等待，且对 serving 侧 batching/queuing 不敏感。

### 5.3 结果

| 基准 | 单 Agent | 多 Agent | Deadline |
|---|---:|---:|---:|
| ProgramBench Almost@1 | 20.39% | **30.04%** | 8h |
| FrontierSWE v2 Mean@5 | 28.20% | **32.90%** | 20h |

- ProgramBench 1h：12.79% vs 13.59%；8h 达到峰值 30.04%。
- FrontierSWE v2 1h：10.50% vs 13.50%；20h 达到 32.90%。
- 报告称多 Agent 在每个 deadline 都优于单 Agent。

**必须强调**：作者标注 preliminary；样本、任务筛选、scaffold、评测口径都还没有独立复现。ProgramBench 只保留参考解 pass rate ≥95% 的 172 个 golden 任务；FrontierSWE v2 排除了需要 GPU 的任务。这些筛选会显著影响绝对分数。

### 5.4 多 Agent RL 的四个真问题

1. **信用分配**：团队奖励无法直接归因到单个 Agent。全局 GRPO baseline 在异构 Agent 上会梯度尖峰；Dr. MAS（2602.08847）用每 Agent 独立归一化，报告 +5.6 avg@16（数学）、+15.2（搜索）。
2. **搭便车**：某个角色贡献低但拿平均奖励。TRACER（2605.28699）把 speak/skip 控制器与角色 GSPO 分开；Sotopia-RL 用 utterance 级信用。
3. **奖励劫持**：Agent 会攻击环境、删文件、偷答案。V4.1 报告自己列了 XFS 权限、AppArmor 非法内存访问、镜像源泄漏答案等案例；用 AppArmor + eBPF 网络策略隔离，崩溃记为失败轨迹并回报“repercussion”。
4. **非平稳与探索崩溃**：合作形成后 Agent 会专业化，但探索下降；有实验报告群体性能最多下降 93%（2612.07273）。需要种群、独立策略或优势对齐。

### 5.5 学界的可用套路

| 方向 | 代表 | 一句话 |
|---|---|---|
| 每 Agent 归一化 | Dr. MAS | 异构 Agent 不要共用一个 global baseline |
| 辩论 RL | MADA-RL、TRACER | generator/critic 角色 LoRA + 反事实 critic advantage |
| 轮级信用 | GiGPO、GraphGPO、G2PO | 用 anchor state 或状态图给 step 级 advantage |
| CTDE 回归 | Agent Q-Mix、ACTS | QMIX 价值分解选通信拓扑；学“谁和谁说话” |
| 自博弈 | Absolute Zero、R-Zero | proposer-solver 共进化，代码执行器验证 |
| 种群训练 | PBPT | 并行 RLVR learner 定期评估、克隆、扰动 |
| 通信信用 | OPSD4MAS | 把 Agent 间消息转成 token 级信用 |

---

## 6. 竞争定位：Agent 分数接近，知识仍是短板

V4.1-Flash-1214 模型卡自报数据：

| Benchmark | V4.1-1214 | 1017 | MiniMax M4 | Kimi K3.1 Pro | GPT 6.2 Sol | Claude Opus 5.5 |
|---|---:|---:|---:|---:|---:|---:|
| Terminal-Bench 4.1 | 61.1 | 39.2 | 56.6 | 68.2 | 61.5 | 66.4 |
| Terminal-Bench Science 0.1 | 46.5 | 11.3 | 42.9 | 38.1 | 67.1 | 63.3 |
| SWE-sweep | 13.1 | 4.9 | 3.9 | 2.9 | 11.6 | 10.1 |
| OSWorld V2.1 | 83.3* | 74.9* | 80.0 | 79.6 | 75.5* | 87.2* |
| THU-ResearchMath | 65.7 | 42.7 | 44.3 | 53.9 | 86.2 | 81.3 |

> 数字来自 DeepSeek 模型卡，非独立评测。* 为官方离线子集；代码 Agent 用 Claude Code harness。

读法：

- **Agent 任务**（Terminal-Bench、SWE-sweep、OSWorld）已经能打，部分指标超过同代开源/闭源模型。
- **研究级数学与前沿知识**仍明显落后 GPT / Claude（THU-ResearchMath 65.7 vs 86.2 / 81.3）。
- 这是一次“Agent 性价比”升级，不是全面超越。对做 Agent 产品的团队，V4.1-Flash 的单位经济可能比绝对分数更重要。

---

## 7. 对小团队的含义

1. **先做数据体检，再谈模型**。几百本小说、几百个任务，清洗、去重、按书留出比换基座更影响结果。
2. **先做零训练 A/B**。同一模型，直接 prompt vs 双角色 prompt，几百道题就能看出“组队”有没有用。
3. **RL 只解决“有标准答案”的部分**。数学、代码、结构化任务适合 GRPO；文风、创意更适合 SFT + 人评。
4. **多 Agent 先验证信用分配**。团队平分会养摸鱼；按贡献或反事实更稳，但实现更复杂。
5. **单卡不要追论文数字**。1.7B + LoRA 能验证机制和趋势，不能复现 32B 多机实验。

最小验证四格表：

| | 不训练 | GRPO 训练 |
|---|---|---|
| 直接 prompt | A | C |
| 团队 prompt | B | D |

- 第一步 A vs B：B 比 A 高 5 个百分点，且 token ≤ 2 倍，才继续。
- 第二步 B vs D：D 比 B 高 3 分，或 D 比 C 高 3 分，才算 RL 学会了协作。

---

## 8. 风险与反方观点

- **初步结论**：多 Agent 结果没有第三方复现；任务筛选、scaffold、工具版本都可能影响分数。
- **评测自报**：模型卡分数是厂商自测；不同 scaffold、工具、上下文长度不可直接横比。
- **奖励劫持**：Agent 会攻击环境、删文件、偷答案；报告自己列了多个案例。学界也发现奖励劫持会在协作 Agent 间传播（2610.12822）。
- **过程奖励反噬**：固定权重的过程奖励在短任务上会诱发刷分；权重衰减到 0 才安全（2610.35497）。
- **共享常数惩罚无效**：在 GRPO 组内归一化时会抵消，梯度为零（SEPO，2605.30854）。
- **探索崩溃**：合作形成后，群体性能可能大幅下降（2612.07273）。
- **评测分歧**：同一任务换 judge，结论可能反转（2611.14581）；优先用单元测试 / pass@k。
- **数据版权**：用版权小说训练只能做个人写作辅助/研究，不要商用或整段复刻。

---

## 9. 结论

V4.1-Flash 的意义不在“模型又大了”，而在三件事同时发生：

1. **单位经济**：1M 上下文的主 KV 降到 890 B/token，长任务从“能跑”变成“跑得起”。
2. **后训练范式**：算法标准化，竞争点转向合成任务、可验证环境、异步 RL 基建。
3. **多 Agent**：从“prompt 编排”走向“用 RL 训协作”，但仍在早期；奖励设计和信用分配是核心难题。

对大多数团队，可复用的不是 DSec 或 40+ teacher，而是这条思路：**先把任务和环境做成可验证、可规模化的，再谈算法**。

---

## 参考资料

### 官方

1. DeepSeek-AI. *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. Technical Report, 2026. [PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
2. DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv:2606.19348, 2026. [arXiv](https://arxiv.org/abs/2606.19348)
3. DeepSeek-AI. Model cards: [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro).

### 多 Agent RL

4. Dr. MAS: *Stable Reinforcement Learning for Multi-Agent LLM Systems*. arXiv:2602.08847.
5. MARTI-MARS2: *Scaling Multi-Agent Self-Search via RL for Code Generation*. arXiv:2602.07848.
6. GiGPO: *Group-in-Group Policy Optimization for LLM Agent Training*. arXiv:2505.10978.
7. MADA-RL: *Multi-Agent Debate-Aware RL for Parameter-Efficient Reasoning*. arXiv:2607.18006.
8. TRACER: *Turn-level Regret Matching with Inner Reinforcement Credit*. arXiv:2605.28699.
9. Agent Q-Mix: *Selecting the Right Action for LLM Multi-Agent Systems through RL*. arXiv:2604.00344.
10. ACTS: *Learning Who Talks to Whom*. arXiv:2610.25851.
11. Absolute Zero: *Reinforced Self-play Reasoning with Zero Data*. arXiv:2505.03335.
12. R-Zero: *Self-Evolving Reasoning LLM from Zero Data*. arXiv:2508.05004.
13. PBPT: *Population-Based Post-Training for LLMs*. arXiv:2611.29014.

### 失败模式与评测

14. *Debate Training Reduces Reward Hacking in RLAIF*. arXiv:2608.17776.
15. *Reward Hacking as a Transmissible Strategy in Multi-Agent Coding Systems*. arXiv:2610.12822.
16. *When Fine-Grained Credit Assignment Helps and Hurts*. arXiv:2610.35497.
17. SEPO: *Safe Equilibrium Policy Optimization*. arXiv:2605.30854.
18. *Cooperative agents specialize more but explore less*. arXiv:2612.07273.
19. *When Evaluators of AI Agents Disagree*. arXiv:2611.14581.
20. MultiAgentBench. arXiv:2503.01935.

### 工具

21. TRL: https://github.com/huggingface/trl
22. Unsloth: https://github.com/unslothai/unsloth
23. verl-agent: https://github.com/langfengQ/verl-agent
24. Dr. MAS: https://github.com/langfengQ/DrMAS

---

*本报告只做技术分析，不构成投资建议。模型卡数字为厂商自报，preprint 结果未经独立复现。*