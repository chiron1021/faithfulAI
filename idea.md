# 基于「Locate, Steer, Improve」综述的论文选题建议

> 参考：*Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic Interpretability in LLMs* (arXiv:2601.14004)  
> 以下选题聚焦较小方向，突出**创新性**与**可执行性**。

---

## Idea 1：定位方法忠实性评估基准（Localization Faithfulness Benchmark）

**问题**：综述指出该领域缺乏统一、可复现的评估框架，难以判断定位结果是否真正对应因果机制。

**思路**：构建带** Ground-Truth 机制**的合成任务与基准模型，系统评估各定位方法的忠实性。

**具体做法**：

- 设计可解析的「透明」任务（如模加、语法依赖、简单事实召回），使真实因果电路可人工推导或验证；
- 在小模型（如 GPT-2 Small）上植入已知机制，或用合成数据训练可解释的玩具模型；
- 在同一任务上对比 Magnitude、Gradient、Causal Attribution、Probing 等方法的定位结果与 Ground-Truth 的一致性；
- 定义指标：召回率（是否找到所有关键组件）、精确率（是否误报）、定位粒度等。

**创新点**：首次系统量化不同定位方法的因果忠实性，为方法选择与改进提供依据。

---

## Idea 2：OV-Only 知识编辑（仅修改「传什么」的知识编辑）

**问题**：现有知识编辑多同时改动 FFN 或整个注意力头，易产生 unintended side effects；综述强调 OV 负责「传什么」，QK 负责「往哪看」。

**思路**：仅编辑 OV 单元（$W^{OV} = W^V W^O$），在尽量不改变注意力模式的前提下，修改传递的内容。

**具体做法**：

- 用 Causal Attribution 定位与某事实（如 “A 的首都是 B”）相关的关键 head；
- 仅对该头的 OV 做低秩更新或向量加减，保持 QK 不变；
- 对比 OV-only 与全头编辑：在目标事实上的成功率、在相关/不相关事实上的泛化与副作用；
- 分析哪些类型的知识适合 OV-only（如实体关系 vs 语法）。

**创新点**：利用 QK/OV 解耦做**最小干预**编辑，有望降低跨任务干扰。

---

## Idea 3：跨语言 SAE 特征对齐（Cross-Lingual SAE Feature Alignment）

**问题**：SAE 多基于英语激活训练；多语言模型的同一概念在不同语言下是否对应相同 SAE 特征尚不清楚。

**思路**：研究多语言 LLM 中「概念—SAE 特征」的跨语言一致性，并构建跨语言特征对齐方法。

**具体做法**：

- 在多语言模型（如 Qwen、LLaMA 多语言版）上，对中/英/日等语言的平行概念（如“苹果”/“apple”）提取 SAE 特征激活；
- 定义跨语言特征相似度（如余弦相似度、对齐损失），检验是否存在跨语言共享的“概念特征”；
- 对共享程度低的语言对，设计对齐算法（如 CCA、最优传输、对比学习）建立特征映射；
- 评估：对齐后的特征能否支持跨语言引导（如用英文提取的 steering vector 引导中文生成）。

**创新点**：填补跨语言可解释性空白，为多语言可控生成提供机制视角。

---

## Idea 4：层自适应定位方法选择（Layer-Adaptive Localization Method Selection）

**问题**：不同层编码的信息类型不同（早层偏语法/浅层，晚层偏语义/推理），但现有工作大多对所有层使用同一定位方法。

**思路**：根据层深度或中间表示统计特性，**自动选择**最合适的定位方法，在保证效果的同时降低计算成本。

**具体做法**：

- 用 Probing 或 Vocabulary Projection 得到各层主要编码的信号类型（如词性、句法、事实、推理）；
- 构建「层—方法」性能表：在每层分别用 Magnitude、Gradient、Causal 做定位，记录效率与准确性；
- 训练轻量级「方法选择器」：输入层索引、任务类型、资源约束，输出推荐定位方法；
- 验证：在知识编辑、风格迁移等任务上，对比「固定方法」与「自适应选择」的定位成本与下游表现。

**创新点**：首次系统研究层级与方法匹配，提升定位流程的自动化与效率。

---

## Idea 5：Steering Vector 鲁棒性诊断与增强（Steering Vector Robustness）

**问题**：综述指出基于 MI 的干预（如 steering）往往缺乏鲁棒性，同一向量在不同 prompt 或任务上表现不稳定。

**思路**：系统分析 steering vector 失效模式，并设计更鲁棒的提取与组合策略。

**具体做法**：

- **失效模式分类**：在同一模型上，对同一行为（如“更谨慎”“更creative”）提取多个 steering vector（不同层、不同对比对、不同池化方式），在不同 prompt 集合上测试，总结失效模式（如层敏感、主题敏感、长度敏感）；
- **鲁棒性度量**：定义跨 prompt、跨任务的 consistency 与 effect size 指标；
- **增强策略**：如多源 vector 集成、层加权组合、对抗性 prompt 下的鲁棒训练、或「条件 steering」（根据 prompt 特征动态调整注入强度）；
- 在安全对齐、人格控制等场景验证增强后的鲁棒性。

**创新点**：聚焦综述明确提出的「干预鲁棒性」短板，提供可量化的诊断与改进方案。

---

## Idea 6：注意力头功能的无前向预测（Forward-Free Head Role Prediction）

**问题**：判断一个 head 的功能（如 Induction、Copy、Syntax）通常需要大量前向与注意力模式分析，成本高。

**思路**：仅基于 **$W^{QK}$ 与 $W^{OV}$ 的静态结构**，用轻量分类器预测该头的功能角色，无需运行前向传播。

**具体做法**：

- 在小模型上，用已有方法（如 Causal Attribution、手工标注）为每个 head 标注功能类别；
- 从 $W^{QK}$、$W^{OV}$ 提取特征：奇异值分布、与恒等阵的偏差、行/列稀疏度、与已知模板的相似度等；
- 训练分类器（如小 MLP 或简单线性模型）预测 head 角色；
- 在大模型上做零样本或少样本迁移，验证预测准确率；
- 应用：快速筛出「安全头」「推理头」等，为电路发现提供初筛，显著降低搜索成本。

**创新点**：将 head 功能判定从「动态分析」转为「静态结构预测」，提升可扩展性。

---

## Idea 7：长上下文下的位置感知 Steering（Position-Aware Steering for Long Context）

**问题**：现有 steering 多为在固定位置（如 last token）注入单一向量；长上下文下，不同位置可能需要不同的引导强度或方向。

**思路**：设计**位置依赖**的 steering 策略，使注入的强度或方向随上下文位置动态变化。

**具体做法**：

- 分析长文档问答、检索增强等任务中，模型在哪些位置最易偏离期望行为；
- 设计位置相关 steering：如 $v_{\text{steer}}(i) = \alpha(i) \cdot v$，其中 $\alpha(i)$ 为位置相关的标量或轻量网络；
- 或按「上下文类型」分段（如问题段 vs 文档段 vs 生成段）使用不同 steering vector；
- 在 8K～32K context 任务上评估： faithfulness、hallucination 抑制、与短上下文的一致性。

**创新点**：将 steering 从「全局单一向量」扩展到「位置感知」，适配长上下文场景。

---

## Idea 8：定位—引导的自动化流水线（Auto Locate-to-Steer Pipeline）

**问题**：综述提出 Locate → Steer → Improve，但「定位结果如何自动转化为具体干预」多为人工设计。

**思路**：给定行为描述（如“减少幻觉”“增强推理”），自动完成「定位 → 干预方式选择 → 参数设定」的端到端流水线。

**具体做法**：

- 定义行为空间与对应数据集（正例/反例或成功/失败）；
- 自动选择定位方法（可结合 Idea 4 的层自适应），得到候选对象集合；
- 学习「定位结果 → 干预类型」映射：如高幅度神经元 → Amplitude Manipulation，残差流方向 → Vector Arithmetic，关键 head → Targeted Optimization；
- 用验证集自动调参（注入层、强度、范围）；
- 在多个行为目标上评估端到端成功率与人工调参的差距。

**创新点**：降低 MI 应用门槛，实现「描述目标 → 自动干预」的闭环。

---

## 推荐优先级（按创新性 + 可行性）


| 优先级 | Idea                 | 理由                         |
| --- | -------------------- | -------------------------- |
| ⭐⭐⭐ | Idea 2（OV-Only 编辑）   | 切入点小，理论清晰（QK/OV 解耦），易做对比实验 |
| ⭐⭐⭐ | Idea 5（Steering 鲁棒性） | 综述明确痛点，问题定义清晰，工程与理论都有空间    |
| ⭐⭐  | Idea 1（评估基准）         | 社区刚需，但构建成本较高，适合有资源时推进      |
| ⭐⭐  | Idea 6（无前向 head 预测）  | 实用性强，可与电路发现结合，易于投稿         |
| ⭐⭐  | Idea 3（跨语言 SAE）      | 多语言+可解释性交叉方向，需多语言数据与模型     |
| ⭐   | Idea 4、7、8           | 更偏系统/框架，适合作为后续延伸工作         |


---

## 文献与资源建议

- **SAE**：Bricken et al. (2023) Monosemantic features；Gemma/Llama Scope 预训练 SAE
- **Causal Tracing**：Meng et al. (2022) ROME；Goldowsky-Dill et al. Path Patching
- **Circuit Discovery**：Conmy et al. ACDC；Hanna et al. Circuit-Tracer
- **Steering**：Turner et al. Activation Addition；Rimsky et al. Contrastive Activation
- **Survey**：Awesome-Actionable-MI-Survey（GitHub）

