# SETA_GitHub

简化 RAO-MARL 的离线训练源码与 IEEE 33 节点仿真输入。仓库提供两条运行路径。首次使用请执行快速验证，它仅使用仓库内的文件。复跑论文训练配置需要另外取得论文使用的固定训练 replay。

## 1. 安装环境

使用 Windows x64、Conda 和 Python 3.10。在支持 `conda activate` 的终端中进入包含本 README 的目录，执行：

```powershell
conda env create -f environment.yml
conda activate seta
python -m pip check
python scripts/check_install.py
```

`environment.yml` 调用 `requirements.txt` 安装固定版本的直接依赖。默认使用 CPU。初次安装需要网络连接，恢复数据另需约 1 GiB 可用磁盘空间。导入与配置检查结束时应显示 `PASS: imports, simplified configuration and physical split separation`。

## 2. 恢复输入并运行快速验证

```powershell
python scripts/prepare_data.py --verify-only
python scripts/prepare_data.py
python scripts/smoke_test.py
```

第一条命令校验初始网络和 16 个压缩分片。第二条在 `data/case33_3min_final/` 恢复三个 CSV 并检查原始 SHA256。对同一目录重新执行恢复命令时，已有且一致的文件会直接通过验证。输入来源和单位见 [DATA_README.md](DATA_README.md)。

快速验证在第一个训练窗口用固定 Droop 对照采集 8 条过渡并写为快速验证用 replay，然后调用训练入口所用的函数在 CPU 上完成 2 次离线更新。它从写出的检查点恢复策略，使用保存的训练归一化与时间预算选出动作，再执行一步潮流计算。输出包含：

```text
Epoch 1/1; updates=2
PASS: 8 transitions collected, 2 offline updates, checkpoint reloaded, 1 power-flow step.
```

结果写入 `runs/smoke_test/`，其中 `replay/` 保存短轨迹，`model/` 保存检查点、训练统计、运行配置和训练历史。再次运行请指定新路径，例如：

```powershell
python scripts/smoke_test.py --output-dir runs/smoke_test_2
```

快速验证仅作安装与接口检查。它的运行结果不用于论文统计。Git 会忽略 `runs/` 和恢复的三个 CSV。

## 3. 使用论文配置训练

准备论文对应的固定、仅训练日期 replay。把 300 个 `ep_*.npz` 直接放在同一目录，每个文件包含 479 条过渡：

| 字段 | 每个文件的数组形状 |
| --- | --- |
| `obs`、`next_obs` | `(479, 6, 50)` |
| `state`、`next_state` | `(479, 144)` |
| `actions` | `(479, 6, 1)` |
| `rewards`、`costs`、`dones` | `(479,)` 或 `(479, 1)`，终止标记取 0 或 1 |

论文 replay 包含 30 条随机、150 条带噪规则和 120 条在线策略采集轨迹，共 143,700 条过渡。训练窗口由 `configs/splits.json` 定义。恢复出的 CSV 是仿真外生输入。完整论文 replay、历史在线采集策略、检查点、外部基准评价脚本和结果需另行取得。结构符合要求的替代 replay 可用于同一训练入口，所得结果对应替代数据。

取得所需 replay 后，将下面命令中的路径替换成实际目录。每次运行选择新的 `--save-dir`：

```powershell
python train.py --replay "D:/path/to/verified_train_replay" --save-dir runs/seed_1 --seed 1 --device cpu
```

可选训练种子为 1、2、3。训练固定 24 个 epoch、批大小 256，共 13,464 次更新。训练期间从固定 replay 读取数据，无环境交互，并在每个 epoch 更新 `model_latest.pt` 和 `train_history.json`。同一目录中的 `dataset_stats.json` 应随检查点一起使用，`run_config.json` 记录解释器、版本和设置。

## 4. 文件与实现约定

| 路径 | 内容 |
| --- | --- |
| `train.py`、`seta/` | 训练入口、离线更新、replay 加载、物理环境和部署适配器 |
| `configs/` | 简化配置、IEEE 33 节点环境和场景切分 |
| `data/case33_3min_final/` | 初始电网、压缩时序和数据 SHA256 |
| `scripts/` | 依赖检查、数据恢复和快速验证 |
| `SOURCE_PROVENANCE.json`、`SHA256SUMS.txt` | 基础源码来源和发布文件 SHA256 |

- 训练与快速验证均使用简化配置 `cost_weight_coef=0`。双奖励与成本 critic、行为 VAE、乘子、预算和候选评分沿用导出的实现。
- 物理安全成本为 `10 × destroy + 电压越限母线比例`，电压区间为 `[0.95, 1.05]` pu。无功项在原奖励中处理。
- 自建物理运行时使用 `SplitVoltageControl`、显式时间切分和仓库内数据的绝对路径。设备容量和扰动幅度从训练窗口标定。部署调用 `RAOPolicy`，直接读取训练生成的统计量并使用混合时间预算 `0.7 b_t + 0.3 d`。该策略对 20 个候选做集中评分，多候选分支会采样潜变量。交给环境的动作是形状为 `(6,)` 的向量，可取策略输出的 `action[:, 0]`。
- Droop 是独立的传统对照。随包的短流程使用它采集示例轨迹，部署时由载入的 RAO 策略提供动作。

## 5. 来源与许可

物理网络与时序来自 MAPDN 的 IEEE 33 节点输入。代码来源见 `SOURCE_PROVENANCE.json`，数据来源及归属见 [DATA_README.md](DATA_README.md)。保留上游署名与适用许可。公开再分发前，请确认加工时序和第三方代码的发布权限。
