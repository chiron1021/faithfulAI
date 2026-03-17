import matplotlib.pyplot as plt
import numpy as np

# L0 从 0 增加到 150 (向右为正)
l0 = np.linspace(0, 150, 500)

# Baseline: 
# 在 L0 较小时 (左侧)，由于特征吸收，MCS 极低
# 随着 L0 增加，解耦空间变大，MCS 逐渐上升并饱和
def baseline_mcs(x):
    # 模拟在 L0=40 附近发生相变
    return 0.9 / (1 + np.exp(-(x-40)/8)) + 0.05

# FAR: 
# 在更小的 L0 (更靠左) 就能达到高 MCS
def far_mcs(x):
    # 模拟在 L0=20 附近就能完成解耦
    return 0.92 / (1 + np.exp(-(x-20)/10)) + 0.06

y_baseline = baseline_mcs(l0)
y_far = far_mcs(l0)

plt.figure(figsize=(9, 6))

# 绘制曲线
plt.plot(l0, y_far, label='Proposed: FAR-SAE', color='#1f77b4', linewidth=2.5)
plt.plot(l0, y_baseline, label='Baseline: Vanilla SAE', color='#d62728', linestyle='--', linewidth=2)

# 标注相变区间 (Baseline 开始崩塌的区域)
plt.axvspan(25, 50, color='gray', alpha=0.15, label='Phase Transition Region')

# 设置坐标轴 (向右为正)
plt.xlim(0, 150)
plt.ylim(0, 1.0)
plt.xlabel('Sparsity ($L_0$)', fontsize=12)
plt.ylabel('Mechanistic Completeness (MCS)', fontsize=12)
plt.title('Pareto Frontier: Impact of Feature Absorption', fontsize=14)

# 添加视觉引导标注
plt.annotate('Feature Absorption\n(Semantic Collapse)', xy=(35, 0.4), xytext=(60, 0.2),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1),
             fontsize=10, color='red')

plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()