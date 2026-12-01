# Algorithm and Optimization for Learning

课程材料按年度组织。原有仓库内容已完整归档到 **[2026](2026/)**；新版五讲位于 **[2027 / nonlinear optimization](2027/nonlinear%20optimization/)**。

## 2027：凸优化与非线性优化

五次课，共 16 学时（12 学时理论、4 学时实验），从凸优化与 KKT 出发，连接随机优化、矩阵更新几何与神经网络参数化。

| 讲次 | 主题 | PDF |
|---|---|---|
| 0 | 第一课：优化的难与易（课程总述、复杂性、凸性与对偶） | [精简版](2027/nonlinear%20optimization/lecture00_first_class/first_class_short.pdf) · [完整版](2027/nonlinear%20optimization/lecture00_first_class/first_class_full.pdf) |
| 1 | 凸优化与下降方法 | [第一讲](2027/nonlinear%20optimization/lecture01_convex.pdf) |
| 2 | 对偶、KKT 与约束优化 | [第二讲](2027/nonlinear%20optimization/lecture02_kkt.pdf) |
| 3 | 随机优化、动量与非凸收敛 | [第三讲](2027/nonlinear%20optimization/lecture03_stochastic.pdf) |
| 4 | 预条件、自适应优化与矩阵更新 | [第四讲](2027/nonlinear%20optimization/lecture04_optimizers.pdf) |
| 5 | 参数化、有效几何与跨宽度迁移 | [第五讲](2027/nonlinear%20optimization/lecture05_parameterization.pdf) |

- **[五讲合订本](2027/nonlinear%20optimization/course_notes.pdf)**：推导、例题、习题与解答、参考文献。
- **[课程使用说明](2027/nonlinear%20optimization/README.md)**：内容索引、环境准备与编译方法。
- **[授课建议](2027/nonlinear%20optimization/TEACHING_GUIDE.md)**：课堂核心、课后选读与实验安排。
- **[交互实验](2027/nonlinear%20optimization/notebooks/)** / **[实验脚本](2027/nonlinear%20optimization/experiments/)**。

## 2026：原有材料归档

**[进入原版目录](2026/)**，或阅读 **[原版说明](2026/readme.md)**。

本次整理将迁移前仓库根目录的完整 Git 文件树作为 `2026/` 子树保存，原有文件内容不作修改。归档基准提交为 [`0a6b61cf965e1c3f0bff3f2928c908350f82905a`](https://github.com/kelvinfkr/algorithm_and_optimization_for_learning/commit/0a6b61cf965e1c3f0bff3f2928c908350f82905a)，归档树哈希为 `1d0c9ad81959ddf5cfbaad3338978319cf94b8fb`。因此原有相对目录关系保持完整；历史根路径的外部链接可在路径前加 `2026/`，或继续使用旧提交链接。
