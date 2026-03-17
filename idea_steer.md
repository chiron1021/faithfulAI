## Steering 的"副作用图谱"（Side Effect Topology）

**source**：综述指出 steering 会产生 unintended side effects，但现有工作主要关注效果，很少系统研究哪些行为会被连带影响，以及影响的规律。

**main**：构建 steering 干预的**副作用图谱**：对多种 steering 向量（如"更诚实""更拒绝""更创意"）做系统性评估，记录每种 steering 对哪些其他能力/行为有提升或损害，形成"副作用矩阵"。

**method**：

- 定义 10–20 种目标行为（安全、诚实、创意、风格、情感、多语言等）及对应评估数据集；
- 对每种行为提取 steering vector，注入模型；
- 评估注入后所有其他行为的变化，填写副作用矩阵 $M \in \mathbb{R}^{n \times n}$（$M_{ij}$ 表示 steering $i$ 对行为 $j$ 的影响）；
- 分析矩阵结构：哪些行为互相正交（可独立 steering），哪些存在强耦合（难以单独调控）；
- 探索副作用与 steering vector 在残差流中的方向夹角的关系。

**available**：高。矩阵填写劳动密集但无技术壁垒，可以分模块完成；副作用矩阵本身就是极有价值的贡献。

**creative**：系统性、图谱化的 steering 副作用分析，为安全 steering 提供理论工具。



## Steering Vector 鲁棒性诊断与增强（Steering Vector Robustness）

**q**：综述指出基于 MI 的干预（如 steering）往往缺乏鲁棒性，同一向量在不同 prompt 或任务上表现不稳定。

**main**：系统分析 steering vector 失效模式，并设计更鲁棒的提取与组合策略。

**method**：

- **失效模式分类**：在同一模型上，对同一行为（如“更谨慎”“更creative”）提取多个 steering vector（不同层、不同对比对、不同池化方式），在不同 prompt 集合上测试，总结失效模式（如层敏感、主题敏感、长度敏感）；
- **鲁棒性度量**：定义跨 prompt、跨任务的 consistency 与 effect size 指标；
- **增强策略**：如多源 vector 集成、层加权组合、对抗性 prompt 下的鲁棒训练、或「条件 steering」（根据 prompt 特征动态调整注入强度）；
- 在安全对齐、人格控制等场景验证增强后的鲁棒性。

**creative**：聚焦综述明确提出的「干预鲁棒性」短板，提供可量化的诊断与改进方案。

---
