# FDSUR

本仓库提供 FDSUR 的匿名参考实现，用于联邦多任务黑盒优化。
实现保留原 MeanFusion 的双代理等权 LCB 评分、分阶段本地搜索和服务器进化候选机制。
运行采用进程内同步调用。

核心流程包括：

- 在各客户端本地训练 DACE 和 RBF 核 GaussianProcessRegressor。
- 上传已真实评价的历史最优解坐标及轮次信息。
- 服务器对归一化坐标进行交叉、变异，生成候选。
- 客户端比较本地候选与服务器候选，只真实评价最终选择的一个点。
- 更新本地观测、代理模型和下一轮上传状态。

## 算法包布局

- `fdsur/client.py`：客户端搜索循环、代理训练、均值评分与候选选择。
- `fdsur/server.py`：同步聚合与服务器交叉、变异。
- `fdsur/utils.py`：通信动作及版本化数据包。
- `fdsur/framework.py`：运行算法核心所需的最小进程内接口。
- `examples/minimal_demo.py`：三个平移 Sphere 任务的同步示例。

## 安装

建议使用 Python 3.12，在仓库根目录安装依赖：

```bash
pip install -r requirements.txt
```

依赖为 NumPy、SciPy、scikit-learn 和 pydacefit。
requirements.txt 固定本次验证版本；算法包可独立于 PyFMTO 运行。

## 最小示例

在仓库根目录执行：

```bash
python examples/minimal_demo.py
```

示例创建三个 3D 客户端，每个客户端先记录 12 条初始观测，再执行 12 轮真实评价，
总预算为 FE24，最后打印各客户端的评价次数和最优目标值。
它用于演示完整决策循环，论文实验协议和历史结果另行维护。

## 接口与算法说明

使用 `FdsurClient(problem, **kwargs)` 和 `FdsurServer(**kwargs)`，
通过 `client.bind_server(server)` 连接。
所有客户端初始化并上传后执行 `server.aggregate()`；
随后每轮让全部客户端优化一次，再执行一次服务器聚合。
示例展示了此调用顺序。同一同步组使用相同维度与评价预算，
`expected_clients` 应等于实际客户端数。

问题接口提供坐标归一化、反归一化、目标评价与观测档案。
`problem.evaluate(x)` 返回目标值；客户端随后调用 `solutions.append(x, y)`。
接入自己的问题时应避免在 evaluate 中再次追加同一观测。
初始观测计入真实评价预算。

候选评分为：
score(x) = 0.5 × (μ_DACE − κσ_DACE) + 0.5 × (μ_RBF − κσ_RBF)。
两个 LCB 使用原目标量纲。后期 L-BFGS-B 本地搜索仍单独优化 RBF-LCB，
其结果再用均值评分与服务器候选比较。
`fusion_strategy=min` 保留为原基类兼容键，公开客户端固定采用均值评分。
原模拟加性掩码机制保留；服务器可恢复上传坐标。

本次接口适配没有改动原核心类及均值评分函数。
三个客户端覆盖三个搜索阶段时，与原实现的 X/Y、候选池及随机数状态完全一致。
独立示例在禁止导入 PyFMTO 的进程中运行通过。
模型拟合的原有收敛警告和失效处理保留。

论文引用与许可证后续补充。
