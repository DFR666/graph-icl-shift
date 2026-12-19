# v4 升级方案：从单边定律到带符号定律与理论触发的融合规则

日期：2026-12-19
定位：v3 稿件已完成（`D1_GraphICL_manuscript_v3.docx`，41 页 / 25 表 / 9 图，仓库 tag `v0.3`）。本方案只做“换主张”级别的改进，不做零散补实验。

## 0. 一句话

v3 的定律是**单边的**：它只预测结构何时有益，不能预测结构何时有害。E11 低上下文 120 格中，公式预测负增益 0 格，实际负增益 48 格。而“结构何时有害”既是审稿人最想问的问题，也是融合规则真正需要的判据。v4 把有限上下文定律升级为**带符号的有限上下文定律**，并由它推出**理论触发的融合/弃权规则**，同时把稿件从 41 页压到 26–30 页。

## 1. 诊断：现有数据已经给出的线索

E11 的 3000 条（200 个设计格，每格 3 seeds 均值）按判别符号 alpha = (C h - 1)/(C - 1) 拆分：

| 区制 | n | 平均观测增益 | 负增益比例 | 当前公式预测为负的格数 |
| --- | --- | --- | --- | --- |
| alpha < 0, k <= 5 | 36 | -2.9 pp | 61% | 0 |
| alpha < 0, k >= 10 | 24 | +4.0 pp | 4% | 0 |
| alpha > 0, k <= 5 | 84 | +9.1 pp | 31% | 0 |
| alpha > 0, k >= 10 | 56 | +16.0 pp | 0% | 0 |

按 k 的细目：alpha < 0 时 k=1 为 10/12 负、k=3 为 7/12、k=5 为 5/12、k=10 与 k=20 均为 0/12 负；alpha > 0 时 k=1 为 16/26 负、k=3 为 6/26、k=5 为 2/26、k>=10 为 0/26。

三条事实：

1. 当前公式在 200 格里预测 0 个负增益，符号一致率 143/200；低上下文只有 68/120。
2. 负增益集中在两种情形：(a) k = 1 的原型噪声（与 alpha 符号无关）；(b) alpha < 0（邻居均值方向与类均值相反，即 h < 1/C）且上下文不足以让模型学会反向使用邻居。
3. k 足够大时 alpha < 0 也能转为正增益（+4.0 pp，96% 为正），说明模型在上下文充足时可以部分反转传播方向；k 小时不能。

v2 的“增益对 |alpha| 单调”是在高预算（n_context 约 500）下得到的，与上表不矛盾；它说明 v3 定律的适用域比稿件写的更窄，也说明“为何低上下文失效”有一个可检验的机制答案，而不是“公式在这里不灵”。

## 2. v4 主张

> Graph structure helps in-context learning only when neighbors are class-informative in the direction the model propagates, and when the context is large enough to estimate that direction; otherwise it hurts. A signed finite-context law predicts both conditions, and the same law tells a training-free rule when to fuse and when to abstain.

贡献改写为三条：

1. **带符号有限上下文定律**：Prop 5 给出固定正传播器的符号律（增益符号由 alpha 决定，alpha < 0 时正传播稀释类信号）；Prop 6 给出有限 k 的有效权重与有害边界 k*(alpha, s, C)。高上下文沿用 v3 的定量结果，低上下文给出符号与边界的定量预测。
2. **理论触发的融合/弃权规则**：用 label-free 的 h_feat 估计 alpha 的符号与大小，结合 k、C 与 plug-in 方差给出触发条件，替代 F2R 的 3 个手调阈值；预测有害时弃权（或切换到无图预测）。
3. **适度的证据广度**：2–3 个中型/异配图 + WebKB 补到 5 seeds；第三骨干若可得则加，否则在局限中限定。

## 3. WP1：带符号定律（最高优先，先用现有数据）

### 3.1 推导

- **Prop 5（固定正传播的符号律）**：设传播权重 beta >= 0，查询表示均值为 gamma mu_c，gamma = (1 - beta) + beta alpha；判别信噪比正比于 gamma^2。相对无图（beta = 0）的增益符号由 gamma^2 - (1 - beta)^2 的符号决定，即 alpha < 0 时固定正传播稀释类信号。Remark 写清与 Prop 1–2 的区别：Bayes 参照允许分类器用最优符号（增益正比于 |alpha|），Ephris 是受限传播器（增益正比于 alpha 的符号）。
- **Prop 6（有限 k 的有效权重与有害边界）**：上下文估计传播权重与原型时，权重误差方差正比于 V(k)/(k * signal)；有效 gamma_eff(k) = (1 - beta) + beta alpha + eta_k。增益 > 0 当且仅当 k > k*(alpha, s, C)，k* 随 |alpha| 减小、随 s 增大，alpha < 0 时更大（需要反转）。给出闭式或一维数值解；若需 1–2 个共享常数，明确标注为半解析。

### 3.2 先注册的预测

- P1：符号准确率 >= 85%（当前 71.5%）。
- P2：alpha < 0 的翻转点在 (5, 10] 内，alpha > 0 在 (1, 5] 内（对应上表 5/12 -> 0/12 与 2/26 -> 0/26）。
- P3：低上下文 MAE 从 8.84 降到 < 5 pp，高上下文不退化（MAE <= 4 pp）。
- P4：k = 1 的负增益由 V(1) 项解释，不引入新参数。

### 3.3 实验

- 用现有 3000 条做符号与边界验证（0 新 GPU）。
- 需要时补 k in {7, 8, 12, 15} x C in {2, 3, 5, 7} x h in {0.1, 0.3} x s in {0.5, 1.0} x 3 seeds 的边界格（约 E11 的 1/3，GPU < 1 h）。
- 产物：`scripts/e14_signed_law.py`、`outputs/e14_signed_law.json/.md`、`fig10_v4_sign`（alpha x k 的观测符号与预测边界）。
- 门 G8a：P1–P3 达成则定律升级成立；P1 不达则降级为“机制解释 + 经验边界”，不硬写 law。

## 4. WP2：理论触发的规则（让规则真正赢一次）

现状：plug-in 精度与网格打平（-1.10 / +1.43 pp，符号翻转），GILT 上更差；唯一胜出点是 WebKB 误触发（-0.40 vs -1.97 pp）。v4 的规则必须在一个可证伪维度上显著胜出。

- **R1 理论触发 + lambda\***：触发条件 = 预测有益（k 与 alpha_hat 满足 k > k*(alpha_hat)）且 lambda* > 0；alpha_hat 由 h_feat、C 估计（label-free）。预测：WebKB 误触发 <= 2/18、损失 <= 0.2 pp；引文图保持 +8 pp 左右。
- **R2 per-query 自适应 lambda**：用 OOF 的置信度/分歧把全局 lambda 换成 lambda(z)（1–2 个参数的 gate），目标为 accuracy 或 Brier；与全局 lambda 和网格比较 accuracy 与 ECE。若显著更好，这是第二个胜出点。
- **R3 有害时切换**：预测有害时不用图（若能取得无图预测），把“结构有害”变成可操作动作，而不只是弃权融合。

评测：E12 六图 + GILT；需重跑并保存 per-query OOF 预测（约 1–2 h GPU 每配置）。

门 G8b：R1 在误触发/弃权维度显著优于网格（至少 1 项 p < 0.05，或决策数减半且损失 <= 0.2 pp），且引文图不退化超过 1 pp；R2 需在至少 2/3 指标上显著优于全局 lambda 与网格。

## 5. WP3：证据广度（防拒稿，不是主线）

- 图：Actor、Chameleon 或 Squirrel、WikiCS（或 Amazon-Photo）中选 2–3 个，5 seeds，k3/k5；WebKB 补到 5 seeds。
- 骨干：第三骨干若可得则加；否则把 GILT 复现差异（3–12 pp）查清并在局限中写透。
- 门 G8c：方向不矛盾即可，不要求新方法在每个图都赢。

## 6. WP4：稿件重构（41 -> 26–30 页）

- 标题候选：*When Does Graph Structure Hurt Graph In-Context Learning? A Signed Finite-Context Law and a Theory-Triggered Fusion Rule*。
- 结构：1 引言（一个问题：何时有益、何时有害）-> 2 相关工作 -> 3 设定 -> 4 理论（Prop 1–2 作 Bayes 参照、Prop 5–6 带符号定律、Prop 4 规则）-> 5 合成证据（判别律、符号相图与边界、效率因子）-> 6 真实图（压到 4–5 页）-> 7 偏移与归一化（压到 4–5 页或移附录）-> 8 规则（理论触发、plug-in、GILT 边界）-> 9 讨论与局限 -> 10 结论。
- 删减：六族 shift 的明细表移附录，正文只留结论表；图 9 -> 6 左右；摘要只讲一件事。
- 保留：匹配对照、加固基线、L1 归一化控制、负结果，这些是当前稿件的信誉来源。

## 7. 风险与回退

- 带符号定律若推不出闭式 k*：用一维数值解 + 共享常数，明确写“半解析”，不称精确 law。
- 符号准确率 < 75%：回退为“机制发现”（alpha 符号与 k 的交互），不把定律作为主贡献。
- per-query 自适应只在 1 个图上赢：不写进贡献，只放附录。
- 中型图/第三骨干超时：砍 WP3，保 WP1 + WP2。

## 8. 顺序与工作量

1. WP1 分析与边界补格：0.5–1 天，GPU < 1 h
2. WP2 R1：1–2 天，GPU 2–4 h
3. WP2 R2/R3：1–2 天，GPU 2–4 h
4. WP3：2–3 天，GPU 4–8 h
5. 重构稿件 + docx + 校验：2–3 天

判定门：G8a（WP1）、G8b（WP2）、G8c（WP3）；每个门在 `EXPERIMENT_PLAN.md` 第 15 节登记，结果写入 `EXPERIMENT_LOG.md` 复盘卡。
