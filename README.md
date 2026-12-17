# 训练现场 · Training Field Notes

**从 DeepSeek V4.1 技术报告出发的互动课件与研报分析。**

把“预训练、GRPO 强化学习、多 Agent 协作”这些论文里的词，拆成可以点、可以拖、可以自己试一遍的小实验。

**在线预览**：https://kylin-feng.github.io/dsv41-training-course/
**作品广场**：https://aigcbox.com.cn/works/training-field-notes/

![封面](assets/cover.png)

---

## 这是什么

一份单页互动课件，适合：

- 想弄懂大模型到底怎么练出来，但一看论文就头大的产品、运营、创作者；
- 想给团队做 AI 训练科普的人；
- 想在小显卡上验证“多 Agent 到底有没有用”的独立开发者。

它不是模型，也不是训练框架。所有交互都是**教学示意**，用固定数据演示机制，不冒充模型实时输出。

---

## 你会看到什么

| 章节 | 内容 | 可以动手的地方 |
|---|---|---|
| 00 开场 | 模型不是被教会的，是被奖励出来的 | 点 token 看下一个词的概率 |
| 01 流水线 | 预训练 → SFT → RL → OPD | 切阶段，看“跳过会怎样” |
| 02 RL 游乐场 | GRPO 的组内比较、advantage、策略更新 | 切组大小、全对组、格式奖励，看 reward hacking |
| 03 多 Agent | 组长 / 写手 / 审查，奖金怎么分 | 拖难度、协作、窝工惩罚，切信用分配方式 |
| 04 V4.1 拆解 | CED、CSA2、mHC、Engram、DSpark、FP4 KV | 点架构方块看解释 |
| 05 3D 实验室 | 训练工厂 token 传送带 + 三代模型 KV 内存墙 | 切 A/B 场景，拖拽旋转、滚轮/双指缩放，点平台和塔，改上下文与并发 |
| 06 研报 | 版本定位、效率账本、后训练、竞争定位、风险 | KV 成本计算器 |
| 07 最小实验 | 一张四格表验证组队有没有用 | 配置清单、通过标准、避坑 |
| 08 自测 | 五道题 | 即时判分与解释 |

### 关键截图

![3D 实验室 · 训练工厂](assets/screenshots/3d-lab.png)

![3D 实验室 · KV 内存墙](assets/screenshots/3d-kv.png)

![GRPO 游乐场](assets/screenshots/grpo.png)

![多 Agent 信用分配](assets/screenshots/team.png)

![V4.1 架构拆解](assets/screenshots/v41.png)

---

## 核心结论

1. **V4.1 没有后训练算法创新。** 官方技术报告写的是标准 `SFT → RL → on-policy distillation`，提升主要来自合成任务、可验证环境、异步 RL 基建。
2. **V4.1 的卖点是效率。** 1M 上下文的主 KV 降到 890 字节/token，约为 V4-Flash 的 1/4；prefill 只激活 8B，decode 16B。
3. **多 Agent 只到初步实验。** Agent Team 用同一个模型演 lead/teammate，奖励 = 任务得分 + 协作奖励 − 关键路径延迟惩罚。ProgramBench 30.04% vs 20.39%，FrontierSWE v2 32.90% vs 28.20%，作者标注 preliminary。
4. **单卡能验证机制，不能复现规模。** Qwen3-1.7B + 4bit QLoRA + GRPO，先做零训练 A/B，再做四格表。

---

## 本地运行

纯静态页面，没有构建步骤，没有外部依赖。

直接双击 `index.html`，或起一个本地服务器：

```bash
python -m http.server 8000
```

然后打开 `http://localhost:8000`。

### 截图模式

页面支持 `?shot=` 参数，用于生成干净的章节截图：

```text
index.html?shot=hero
index.html?shot=grpo
index.html?shot=team
index.html?shot=v41
index.html?shot=3d
index.html?shot=3d&scene=kv
index.html?shot=report
index.html?shot=lab
```

### 重新生成图片

封面在 `assets/cover.html`，截图模式在 `index.html?shot=...`。用 Chrome headless 截图：

```bash
chrome --headless=new --disable-gpu --hide-scrollbars \
  --window-size=1600,900 \
  --screenshot=assets/cover.png \
  assets/cover.html
```

---

## 文件结构

```text
dsv41-course/
├── index.html                 # 课件主体
├── styles.css                 # 全部样式
├── app.js                     # 交互：token / GRPO / 多 Agent / 架构 / 成本 / 测验
├── lab3d.js                   # 3D 实验室：Canvas 渲染器、双场景、交互、shot / selftest
├── research-report.md         # 研报全文（Markdown）
├── README.md
├── LICENSE                    # 代码 MIT
└── assets/
    ├── cover.html             # 封面源文件
    ├── cover.png              # 1600×900 封面
    └── screenshots/
        ├── hero.png
        ├── grpo.png
        ├── team.png
        ├── v41.png
        ├── report.png
        ├── lab.png
        └── 3d-lab.png
```

---

## 数据口径与边界

- **官方事实**：参数、token 数、KV 大小、benchmark 数字来自 DeepSeek V4.1 技术报告与 HuggingFace 模型卡。
- **推算**：KV 成本计算器按报告倍数推算，只算主 KV，不含激活、框架开销与碎片。3D 内存墙按 1M = 10^6 token 计；80GB 单卡只作常见规格参照，不是报告结论。
- **示意**：token 概率、GRPO 奖励、多 Agent 分数、梯度噪声、3D 工厂传送带都是教学示意，不是真实训练日志。
- **preprint**：多 Agent RL 的论文结果多为预印本，未经独立复现；引用时保留 arXiv 编号。
- **版权**：如果要用版权小说做微调，只做个人写作辅助/研究，不要商用或整段复刻。

---

## 主要来源

- [DeepSeek-V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [DeepSeek V4.1 技术报告 PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- [DeepSeek-V4 技术报告 arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- [Dr. MAS arXiv:2602.08847](https://arxiv.org/abs/2602.08847)
- [GiGPO arXiv:2505.10978](https://arxiv.org/abs/2505.10978)
- [MADA-RL arXiv:2607.18006](https://arxiv.org/abs/2607.18006)
- [Agent Q-Mix arXiv:2604.00344](https://arxiv.org/abs/2604.00344)
- [Absolute Zero arXiv:2505.03335](https://arxiv.org/abs/2505.03335)

完整参考见 [`research-report.md`](research-report.md)。

---

## 在线预览与发布

- GitHub Pages（直接打开 HTML）：https://kylin-feng.github.io/dsv41-training-course/
- 麟鸣科技作品广场（课程项目 #60）：https://aigcbox.com.cn/gallery.html#cat=course&page=3
- 作品直达：https://aigcbox.com.cn/works/training-field-notes/
- 研报全文：本仓库 `research-report.md`

---

## 许可

- 代码（HTML / CSS / JS）：MIT，见 [`LICENSE`](LICENSE)。
- 文字与图片内容：CC BY-NC-SA 4.0。商用或改编请保留来源链接并注明作者。

---

作者：fengq-studio · 2026.12