# RAO-MARL for Voltage Control in PV-Rich Distribution Networks

This repository accompanies the manuscript *Risk-Aware Offline Multi-Agent Reinforcement Learning for Coordinated Voltage Regulation in PV-Rich Distribution Networks*. It provides the simplified risk-aware offline multi-agent reinforcement learning (RAO-MARL) controller, training entry point, and IEEE 33-bus simulation inputs.

The voltage-control environment and feeder inputs are adapted from the original [MAPDN repository](https://github.com/Future-Power-Networks/MAPDN). The implementation uses behavior-constrained candidate generation, separate twin reward and cost critics, and a replay-derived budget for policy optimization and centralized joint-action selection.

The included quick-start test demonstrates data restoration, offline training, checkpoint loading, and closed-loop voltage control. Full reproduction of the numerical results requires the original fixed training replay and the corresponding evaluation materials, as described in [Section 4](#4-offline-training).

## 1. Installation

The documented quick-start environment uses Windows x64, Python 3.10, and CPU execution. Install the dependencies from the repository root using Conda:

```bash
conda env create -f environment.yml
conda activate seta
python -m pip check
python scripts/check_install.py
```

The direct dependencies are pinned in [`requirements.txt`](requirements.txt). Installation requires network access. Allow approximately 1 GiB of additional disk space for restoring the simulation inputs.

The installation check should report:

```text
PASS: imports, simplified configuration and physical split separation
```

If shell activation is unavailable, use `conda run -n seta` before each Python command, for example:

```bash
conda run -n seta python scripts/check_install.py
```

The reference environment and the CPU quick-start environment are documented in [`ENVIRONMENT_INFO.json`](ENVIRONMENT_INFO.json). CUDA execution requires a compatible PyTorch build and hardware.

## 2. Simulation data

### 2.1. IEEE 33-bus input files

The simulation inputs are derived from the IEEE 33-bus case in [MAPDN](https://github.com/Future-Power-Networks/MAPDN). In the source project, the processed case is located under `environments/var_voltage_control/data/case33_3min_final/`. The inputs supplied here are stored in [`data/case33_3min_final/`](data/case33_3min_final/).

| File | Description | Unit | Simulator scaling |
| --- | --- | --- | --- |
| `load_active.csv` | Active load at 32 buses | MW | `demand_scale=1.0` |
| `load_reactive.csv` | Reactive load at 32 buses | MVAr | `demand_scale=1.0` |
| `pv_active.csv` | Available active PV power for six inverters | MW | `pv_scale=0.6` |
| `model.p` | Initial pandapower network, including feeder topology and device parameters | — | — |

Each CSV contains 526,080 records on a three-minute simulation grid, covering timestamps from `2012-01-01 00:03:00` to `2015-01-01 00:00:00`. The timestamps have no time-zone field. The column names, file sizes, timestamp ranges, and SHA-256 hashes are documented in [`DATA_MANIFEST.json`](data/case33_3min_final/DATA_MANIFEST.json).

These time series describe exogenous load and PV inputs, not the state–action–reward transitions of the offline training replay. The latter must be supplied separately.

### 2.2. Data restoration and verification

To accommodate repository file-size limits, the three CSVs are distributed as 16 gzip-stream parts, each no larger than 20 MiB. The base network file is supplied directly.

From the repository root, verify and restore the inputs:

```bash
python scripts/prepare_data.py --verify-only
python scripts/prepare_data.py
```

The first command checks the network file and all compressed parts. The second reconstructs the three CSVs and verifies their SHA-256 hashes against the data manifest. Restoration preserves the original file bytes, units, and numerical precision. Existing restored files are verified before reuse.

The restored CSVs and generated `runs/` directories are excluded from Git tracking.

### 2.3. Data sources

The upstream publication describes the load and PV data sources used in the benchmark. The following resources provide the original implementation, benchmark documentation, and source datasets:

- [MAPDN — original source repository](https://github.com/Future-Power-Networks/MAPDN)
- [MAPDN — Multi-Agent Reinforcement Learning for Active Voltage Control on Power Distribution Networks](https://arxiv.org/abs/2110.14300)
- [UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
- [Elia open data](https://opendata.elia.be/)

The data manifest identifies the processed files distributed with this repository. Refer to the original sources for their respective data-use and redistribution terms.

## 3. Quick-start test

After restoring the simulation inputs, run:

```bash
python scripts/smoke_test.py
```

The test uses the first training window and a fixed droop controller to collect eight transitions. It then performs two offline updates on CPU, reloads the checkpoint together with its normalization statistics and time budget, and executes one closed-loop power-flow step.

The expected output includes:

```text
Epoch 1/1; updates=2
PASS: 8 transitions collected, 2 offline updates, checkpoint reloaded, 1 power-flow step.
```

The example replay and checkpoint are saved in `runs/smoke_test/`. These outputs are intended to verify installation and interfaces; they do not reproduce the manuscript's numerical results. To repeat the test, use a new output directory:

```bash
python scripts/smoke_test.py --output-dir runs/smoke_test_2
```

## 4. Offline training

### 4.1. Fixed training replay

The manuscript configuration uses 300 training episodes, each containing 479 control transitions, for a total of 143,700 transitions. The replay comprises 30 random-policy episodes, 150 noisy-rule episodes, and 120 episodes collected using an online-trained policy. Training dates are specified in [`configs/splits.json`](configs/splits.json).

Place the original training-only `ep_*.npz` files directly in a single directory. Each episode must contain the following arrays:

| Field | Shape per episode |
| --- | --- |
| `obs`, `next_obs` | `(479, 6, 50)` |
| `state`, `next_state` | `(479, 144)` |
| `actions` | `(479, 6, 1)` |
| `rewards`, `costs`, `dones` | `(479,)` or `(479, 1)` |

All values must be finite, and `dones` must contain only zeros and ones. The episode count, transition count, and array shapes are checked by the training entry point.

The original fixed replay, historical collection policy, trained checkpoints, and external benchmark evaluation materials are separate from the bundled simulation inputs. Access to the relevant original artifacts is necessary to reproduce the reported comparisons. A replacement replay satisfying the same requirements can be used with the training entry point, but the resulting performance is specific to that replay.

### 4.2. Training command

Once the verified training replay is available, replace the example path below with its location. Choose a new output directory for each run.

```bash
python train.py --replay "D:/path/to/verified_train_replay" --save-dir runs/seed_1 --seed 1 --device cpu
```

The entry point supports seeds `1`, `2`, and `3`, and the devices `cpu` and `cuda`. The simplified configuration is stored in [`configs/simplified_rao.json`](configs/simplified_rao.json).

| Training setting | Value |
| --- | ---: |
| Episodes | 300 |
| Transitions per episode | 479 |
| Batch size | 256 |
| Epochs | 24 |
| Update calls per epoch | 561 |
| Total update calls | 13,464 |
| Discount factor | 0.99 |
| `cost_weight_coef` | 0 |

All policy updates use the fixed replay; no new environment interactions occur during training. The final checkpoint corresponds to epoch 24.

### 4.3. Training outputs

| File | Description |
| --- | --- |
| `dataset_stats.json` | Training-replay statistics used for normalization and budget construction |
| `run_config.json` | Training configuration, seed, device, and runtime information |
| `model_latest.pt` | Model checkpoint updated after each epoch |
| `train_history.json` | Epoch-level training metrics |

Load a checkpoint together with the statistics saved by the same run. Do not recompute normalization statistics from evaluation data.

## 5. IEEE 33-bus environment

### 5.1. Inverter configuration

The feeder configuration is based on the IEEE 33-bus case in [MAPDN](https://github.com/Future-Power-Networks/MAPDN). It contains 32 load buses and six PV inverter agents at buses 13, 18, 22, 25, 29, and 33.

The simulator first applies `pv_scale=0.6` to the active PV profiles and then determines each inverter's apparent-power rating from the maximum scaled active PV power in the training windows:

$$S_{\max,i}=1.2P_{\max,i}.$$

The following values are rounded to six decimal places. The simulator uses full-precision values. Feeder buses use one-based numbering, whereas agent indices follow the zero-based order in the implementation.

| Agent index | Feeder bus | Observed zone buses | $P_{\max}$ (MW) | $S_{\max}$ (MVA) | Local features before padding |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 13 | 7–18 | 0.835183 | 1.002219 | 50 |
| 1 | 18 | 7–18 | 0.835183 | 1.002219 | 50 |
| 2 | 22 | 19–22 | 1.058146 | 1.269776 | 18 |
| 3 | 25 | 23–25 | 1.463864 | 1.756637 | 14 |
| 4 | 29 | 26–33 | 0.155153 | 0.186184 | 34 |
| 5 | 33 | 26–33 | 0.155153 | 0.186184 | 34 |

The training split, including the episode history and next-observation margin, determines the rows used for calibration. The base network's inverter `sn_mva` entries are unset. Ratings and training-derived noise levels are computed by `SplitVoltageControl` in [`seta/split_environment.py`](seta/split_environment.py).

The normalized action $a_i\in[-0.8,0.8]$ is converted to an inverter reactive-power command as follows:

$$Q_i=a_i\sqrt{S_{\max,i}^{2}-P_i^{2}},$$

where $P_i$ denotes the current active PV power.

### 5.2. Local observations

The local observations follow the concatenation order implemented in [`seta/environment.py`](seta/environment.py). Let `N_zone` denote the number of buses in an agent's observation zone. Bus blocks are ordered by ascending bus index.

| Observation block, in order | Width |
| --- | ---: |
| Zone bus active-power results with zone PV active injections added back (MW) | `N_zone` |
| Zone bus reactive-power results with zone PV reactive injections added back (MVAr) | `N_zone` |
| Agent's own inverter active power (MW) | 1 |
| Agent's own inverter reactive power (MVAr) | 1 |
| Zone bus voltage magnitudes (pu) | `N_zone` |
| Zone bus voltage angles (radians) | `N_zone` |
| Trailing zero padding | `50 - (4 × N_zone + 2)` |

The six local observations form a `(6, 50)` array. Agents in the same zone share the bus-level observation blocks but have separate inverter power entries. The supplied configuration uses one time step of observation history.

### 5.3. Global state

The global state contains 144 elements and includes all 33 buses, including the reference bus. Global inverter blocks follow the agent order in Section 5.1.

| State block, in order | Zero-based indices | Width |
| --- | ---: | ---: |
| Bus active-power results (MW) | 0–32 | 33 |
| Bus reactive-power results (MVAr) | 33–65 | 33 |
| Inverter active power (MW) | 66–71 | 6 |
| Inverter reactive power (MVAr) | 72–77 | 6 |
| Bus voltage magnitudes (pu) | 78–110 | 33 |
| Bus voltage angles (degrees) | 111–143 | 33 |

Note that local voltage angles are expressed in radians, whereas global voltage angles are expressed in degrees. Both observations and states are normalized using training-replay statistics before policy evaluation.

## 6. Controller and closed-loop execution

The simplified RAO-MARL configuration sets `cost_weight_coef=0`, removing the additional cost-to-go-based weighting from cost temporal-difference learning. All critic transitions remain available, including unsafe experience. The controller retains the behavior variational autoencoder (VAE), twin reward and twin cost critics, Lagrange multiplier, replay-derived budget, and risk-aware candidate ranking.

The safety cost is defined separately from the operational reward:

$$c_t=10I_{\mathrm{destroy},t}+v_t^{\mathrm{out}},$$

where $I_{\mathrm{destroy},t}$ indicates a power-flow failure and $v_t^{\mathrm{out}}$ is the fraction of buses outside the voltage limits of 0.95–1.05 pu. The operational reward includes a reactive-power penalty.

For a closed-loop simulation:

1. Instantiate `SplitVoltageControl` with an explicit data split and an absolute path to the restored simulation inputs.
2. Load the checkpoint and corresponding training statistics using `RAOPolicy` in [`seta/policy.py`](seta/policy.py).
3. Generate and rank 20 candidate joint actions using the reward and cost estimates and the mixed time budget $0.7b_t+0.3d$.
4. Pass `action[:, 0]` from the returned `(6, 1)` action array to the environment.

Candidate generation uses local observations and latent sampling, while joint-action selection requires global state information. The policy remains frozen during evaluation. The cost-based ranking mechanism does not constitute a hard voltage-feasibility guarantee. Droop control is a separate conventional comparator and is used to generate the example replay in the quick-start test.

## 7. Repository structure

| Path | Contents |
| --- | --- |
| [`train.py`](train.py) | Offline training entry point |
| [`seta/`](seta/) | Controller, network modules, replay loader, simulation environment, metrics, and policy adapter |
| [`configs/`](configs/) | Training settings, environment configuration, and data splits |
| [`data/case33_3min_final/`](data/case33_3min_final/) | Base network, compressed profiles, and data manifest |
| [`scripts/`](scripts/) | Installation checks, data restoration, and quick-start test |
| [`environment.yml`](environment.yml), [`requirements.txt`](requirements.txt) | Environment and dependency specifications |
| [`ENVIRONMENT_INFO.json`](ENVIRONMENT_INFO.json) | Reference and quick-start environment information |
| [`SOURCE_PROVENANCE.json`](SOURCE_PROVENANCE.json) | Source-file provenance and recorded modifications |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | Release-file checksums |

## 8. Attribution and reference

The simulation environment, voltage-barrier components, and feeder inputs build on the original [MAPDN implementation](https://github.com/Future-Power-Networks/MAPDN). The corresponding publication is:

> Wang, J., Xu, W., Gu, Y., Song, W., and Green, T. C. (2021). Multi-Agent Reinforcement Learning for Active Voltage Control on Power Distribution Networks. *Advances in Neural Information Processing Systems*, 34, 3271–3284. [Paper](https://arxiv.org/abs/2110.14300).

Source-file provenance and recorded modifications are provided in [`SOURCE_PROVENANCE.json`](SOURCE_PROVENANCE.json). Retain upstream attribution and comply with the applicable license and data-use terms when using or redistributing the code and data.
