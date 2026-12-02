# IEEE 33 节点初始仿真输入

| 文件 | 内容 | 仿真缩放 |
| --- | --- | --- |
| `load_active.csv` | 32 列有功负荷，MW | `demand_scale=1.0` |
| `load_reactive.csv` | 32 列无功负荷，Mvar | `demand_scale=1.0` |
| `pv_active.csv` | 6 列光伏有功输入，MW | `pv_scale=0.6` |
| `model.p` | 初始 pandapower 电网对象，含拓扑与设备参数 | — |

CSV 使用 MAPDN 的节点映射。每份有 526,080 条记录，采样间隔为 3 分钟。原时标为 2012-01-01 00:03:00 至 2015-01-01 00:00:00，时标未提供时区。表头、字节数、首末时标和 SHA256 见 [DATA_MANIFEST.json](data/case33_3min_final/DATA_MANIFEST.json)。

三个 CSV 的 gzip 流共拆为 16 个片段，每片最多 20 MiB。按 [README.md](README.md) 运行恢复脚本，可得到与原件逐字节一致的 CSV。恢复仅解压并校验，因此不改变单位、数值或精度。初始网络对象随包直接提供。

## 来源与归属

这些输入取自 MAPDN 的 `environments/var_voltage_control/data/case33_3min_final/`。MAPDN 文献记载了负荷与光伏时序的数据家族。节点映射和加工后的输入以随包的清单为准。

- [MAPDN 论文](https://arxiv.org/abs/2110.14300)
- [UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
- [Elia 开放数据](https://opendata.elia.be/)

UCI 数据家族的许可按其来源页说明执行。加工时序及其他上游内容的再分发权限应按各自来源确认。
