# 第1讲：优化的难与易——复杂性、凸性与对偶

2027 年《凸优化与非线性优化》第1讲（取代原“凸优化与下降方法”）。完整版包含原第1讲的 GD 收敛、Newton、预条件与最小范数解等内容，后续各讲引用“第一讲”的结论可在完整版中找到。

| 版本 | PDF | 页数 | 用途 |
|---|---|---:|---|
| 精简版 | [first_class_short.pdf](first_class_short.pdf) | 55 | 课堂主讲 |
| 完整版 | [first_class_full.pdf](first_class_full.pdf) | 133 | 课后阅读；★ 为选读 |

## 内容

0. **课程总述**：课程地图（流程图），包括凸优化、非线性优化、噪声地板、critical batch size、μP 学习率迁移、训练阶段动力学、Muon、MoE、神经网络优化理论。考核方式为期末 55、小测 15、大作业竞赛 30，竞赛由助教介绍。
1. **优化是复杂的**：图灵机，停机问题，哥德巴赫猜想如何变成停机问题，P/NP，SAT、3-SAT、2-SAT，上限–下限框架。算法思想部分讲贪心与 TSP、动态规划（最短路 = Bellman 方程）、分治（Strassen）、松弛、随机化。
2. **凸优化基础**：为什么凸是简单的，GD 的收敛速率，Newton 法。LP、QP、SOCP、SDP 的例子。单纯形法（用生产计划例子手算）与内点法（中心路径）。
3. **Lagrange 乘子与 KKT**：对偶函数，弱对偶与强对偶（Slater），KKT 四组条件，影子价格，SVM，MDP 的 LP 对偶。原始对偶方法、增广 Lagrangian、对偶间隙。

## 编译

需要 XeLaTeX 和 ctex。

```bash
cd short   # 或 full
xelatex main.tex && xelatex main.tex
```

`main.tex` 依次 `\input` `part0`（总述）、`part1`（复杂性与算法思想）、`part2a`（凸基础）、`part2b`（单纯形与内点）、`part3`（Lagrange/KKT/对偶）。版式沿用 2026 年讲义的 ctexart 样式。
