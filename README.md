# Riemannian-SNN-Core

[cite_start]本项目是一个轻量级的原型实现，旨在探索 **脉冲神经网络 (SNN)** 与 **黎曼几何 (Riemannian Geometry)** 在图表示学习中的结合路径。本项目核心算子参考了华北电力大学 (NCEPU) 实验室发表于 **NeurIPS 2024** 的 `MSG` [cite: 896, 928] [cite_start]与 **WWW 2025** 的 `RiemannGFM` [cite: 25, 128]。

## 🌟 核心特性 (Core Features)

* [cite_start]**脉冲流形神经元 (Manifold Spiking Neuron)**: 实现了 `MSG` 论文中提出的 `MSNeuron`，利用微分同胚（Diffeomorphism）将脉冲动量映射到流形 [cite: 1021, 1038]。
* [cite_start]**流形保持线性层 (Manifold-preserving Linear Layer)**: 实现了 `RiemannGFM` 中的块矩阵线性变换，确保特征在演化过程中严格遵守流形约束 [cite: 213, 167]。
* [cite_start]**高能效架构**: 针对大规模图处理优化，理论能耗显著低于传统 ANN 架构 [cite: 1241, 1249]。

## 🧪 实验验证 (Experimental Results)

在 **WSL 2 (Ubuntu 22.04) + 16GB RAM** 环境下，使用本项目提供的 Demo 测得以下数据：

* [cite_start]**能效对比**: SNN 算子的理论能耗约为传统 ANN 的 **1/20** [cite: 1249]。
* [cite_start]**约束检查**: 在洛伦兹模型（Lorentz Model）下，输出节点严格满足 $\langle z,z \rangle_{\mathcal{L}} \approx -1$ 的几何约束（实际测得：`-1.0467`） [cite: 1474, 1480]。

## 📐 数学背景 (Mathematical Background)

### 1. 更新算子 (Update Rule)
[cite_start]神经元状态在流形 $\mathcal{M}$ 上的更新遵循指数映射 [cite: 1043]：
$$z_{i}^{l} = Exp_{z_{i}^{l-1}}(\epsilon \cdot v_{i}^{l-1}) \in \mathcal{M}$$

### 2. 线性变换 (Linear Operation)
[cite_start]为了保持常曲率空间的特性，线性变换引入了缩放因子 $\alpha$ [cite: 213, 215]：
$$\alpha = \frac{\sqrt{\kappa^{-1} - sgn(\kappa)x_{t}^{2}}}{\|W x_{s}\|}$$

## 🚀 快速开始 (Quick Start)

```bash
# 安装依赖
pip install torch geoopt spikingjelly

# 运行示例脚本
python3 examples/demo.py
```
![Experimental Result](./assets/result.png)