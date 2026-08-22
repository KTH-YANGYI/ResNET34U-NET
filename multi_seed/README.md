# Multi-seed 实验交接说明

## 1. 内容概览

本目录是从 Alvis 服务器筛选下来的 811 fixed-split 多随机种子实验交接包。

- 服务器源目录：`<ALVIS_PROJECT_ROOT>/outputs/experiments/811_fixed_split/phase2_architecture_full_multiseed`
- 本地整理日期：2026-08-20
- 实验范围：16 个模型方案 × 3 个 seed，共 48 个 run
- seeds：`20260610`、`20260611`、`20260612`
- 48 个 run 在服务器汇总表中均标记为“完成”
- 本地完整交接包：816 个文件，约 390 MB 磁盘占用

### GitHub 与本地包的区别

GitHub 只保存便于审阅和复现的 67 个小文件：本说明、SHA-256、两份总汇总、
51 份可移植配置、最佳 M8 run 的 6 份汇总指标，以及
6 个复现脚本。

以下内容仍完整保存在本地和 Alvis，但不会进入普通 Git：

- 157 份训练、validation、holdout `.log`，以及相应 GPU 监控文件；
- 其余 47 个 run 的逐图结果和训练历史；
- 最佳 M8 run 的逐图 validation/holdout 清单；
- 393,089,132 字节的 `best_stage2.pt`。

这样可以在 GitHub 上直接看结论、配置和最佳 run，同时避免再次把仓库
变成训练输出盘。本地目录没有因为 Git 忽略规则而删除任何文件。

## 2. 目录结构

```text
multi_seed/
├── README.md
├── SHA256SUMS.txt                 # 最优 checkpoint 的完整性校验值
├── experiment_results/
│   ├── summary_zh.md
│   ├── results_summary.csv
│   ├── configs/                    # 48 个 run 配置 + 3 个 Stage1 配置
│   ├── logs/                       # 本地完整包；GitHub 忽略原始日志
│   └── <run_name>/
│       └── stage2/
│           ├── history.csv
│           ├── resolved_config.json
│           ├── val_metrics.json
│           ├── val_postprocess_search.csv
│           └── holdout/
│               ├── holdout_metrics.json
│               └── holdout_group_metrics.csv
├── best_checkpoint/
│   └── 811_m8_tbn_selfattn_d4d3_s20260612/
│       └── best_stage2.pt          # 本地完整包；GitHub 不保存大权重
└── reproduction_code/
    └── scripts/                    # 服务器原始 extra-combo 复现脚本
```

`experiment_results/` 当前包含 807 个正式结果和日志文件，约 15 MB 磁盘占用：

- 447 个 CSV
- 157 个训练、验证或推理 `.log`
- 151 个 JSON
- 51 个 YAML
- 1 个服务器原始中文汇总 Markdown

## 3. 本地完整包的保留与排除范围

保留：

- 官方汇总 `summary_zh.md` 和 `results_summary.csv`
- 所有 run 配置和最终 resolved config
- Stage1/Stage2 训练日志及 GPU 监控 CSV
- validation 和 holdout 推理日志
- 每个 run 的 history、validation 指标、后处理搜索和逐图结果
- 每个 run 的 holdout 指标、分组指标和逐图推理结果
- 一份按官方综合分数选出的最佳 checkpoint

为避免把服务器约 39 GB 的完整目录全部复制下来，本次没有保留：

- 其余 104 个 `.pt` 文件，包括普通 best/last checkpoint 和 prototype bank
- 11,520 张预测 PNG、probability map 和 mask
- 每轮生成的 `hard_normal/`、Stage1 `replay/` 中间采样快照
- `logs/batch_probes/` 中的 batch-size/显存探测记录
- 服务器任务状态文件和 `.codex*` 标记

## 4. 最佳 checkpoint 的选择口径

本交接包保留：

```text
run:      811_m8_tbn_selfattn_d4d3_s20260612
variant:  tbn_d1_selfattn_d4d3
seed:     20260612
file:     best_checkpoint/811_m8_tbn_selfattn_d4d3_s20260612/best_stage2.pt
size:     393,089,132 bytes（约 374.88 MiB）
SHA-256:  e787eb493e1dd1e8c43b2a5399f49181b2df6a70f0780de8b46d63dc47d9743c
```

选择依据是服务器官方 `summary_zh.md` 和 `results_summary.csv` 中的单个 run 排名：该 run 的 validation `stage2_score` 最高。

主要指标：

| 指标 | 数值 |
| --- | ---: |
| validation stage2 score | 0.480795 |
| validation Dice | 0.574913 |
| validation IoU | 0.462111 |
| validation normal FPR | 0.147059 |
| validation threshold / min area | 0.90 / 0 |
| holdout defect Dice | 0.564545 |
| holdout defect IoU | 0.456316 |

不同“最优”口径不能混用：

- 单个 run 综合分数最高：M8，seed 20260612，因此本包下载它的 checkpoint。
- 单个 run validation Dice 最高：M5，seed 20260612，Dice 为 0.651819，但 normal FPR 较高，为 0.294118。
- 按三个 seed 的平均 `stage2_score` 比较，M9 `tbn_d1_skipgate_d4d3` 平均最高，约 0.2173。
- M16 的三 seed 平均 validation Dice 约 0.6007、平均 holdout Dice 约 0.5781，但平均 normal FPR 约 0.3529。

因此，介绍时应说明“本包 checkpoint 是官方表中单 run 综合分数第一”，不要笼统表述为所有指标都第一。

## 5. 结果从哪里看

- 总体中文结论：[`experiment_results/summary_zh.md`](experiment_results/summary_zh.md)
- 48 个 run 的完整指标：[`experiment_results/results_summary.csv`](experiment_results/results_summary.csv)
- 最优 run 的配置：[`experiment_results/configs/811_m8_tbn_selfattn_d4d3_s20260612.yaml`](experiment_results/configs/811_m8_tbn_selfattn_d4d3_s20260612.yaml)
- 最优 run 的最终完整配置：[`experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/resolved_config.json`](experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/resolved_config.json)
- 最优 run 的训练曲线：[`experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/history.csv`](experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/history.csv)
- 最优 run 的 validation 指标：[`experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/val_metrics.json`](experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/val_metrics.json)
- 最优 run 的 holdout 指标：[`experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/holdout/holdout_metrics.json`](experiment_results/811_m8_tbn_selfattn_d4d3_s20260612/stage2/holdout/holdout_metrics.json)
- 训练日志：`experiment_results/logs/*_stage1.log`、`*_stage2.log`
- validation 日志：`experiment_results/logs/*_val.log`
- holdout 推理日志：`experiment_results/logs/*_holdout.log`

## 6. checkpoint 加载注意事项

M8 使用的是组合模型 `tbn_d1_selfattn_d4d3`，即：

- ResNet34-UNet baseline
- 1 层 Transformer bottleneck
- decoder d4、d3 两层 spatial-reduction self-attention

当前仓库已在 `src/models/registry.py` 和
`src/models/variants/attention.py` 中注册兼容的 M8/M9 实现，因此可通过
标准的 `train_stage2.py`、`evaluate_val.py` 和 `infer_holdout.py` 入口加载。
服务器原始相关脚本仍保存在：

```text
reproduction_code/scripts/
```

其中最关键的是：

- `phase2_extra_combo_models.py`
- `train_stage2_extra_combos.py`
- `evaluate_val_extra_combos.py`
- `infer_holdout_extra_combos.py`

这些文件按服务器原样保存，仅用于追溯当时的运行环境和实现来源。它们
原本位于服务器项目根目录的 `scripts/`，不能直接在
`reproduction_code/` 内独立运行，也不应覆盖当前仓库已经整理好的实现。

GitHub 版本已将服务器生成的 YAML `extends` 改成相对路径
`../../../configs/canonical_baseline.yaml`，可直接从当前项目结构解析；本地
日志和输出中的机器路径仍按服务器原始记录保留。

## 7. 评估限制

当前 holdout 共推理 80 张图，但只有 45 张裂缝图被标记为 `is_labeled=True` 并进入指标计算；35 张 test normal 没有进入 holdout 指标。因此：

- holdout `defect_dice` 和 `defect_iou` 可用于比较裂缝分割表现；
- holdout 文件中的 `normal_fpr=0` 对应 `normal_count=0`，不能解释为模型在正常测试图上完全没有误报；
- 正常图误报能力应主要参考 validation 的 `normal_fpr`，或修正标签状态后重新评估 test normal。

## 8. 完整性校验

本地完整包下载完成后，在项目根目录运行：

```bash
shasum -a 256 multi_seed/best_checkpoint/811_m8_tbn_selfattn_d4d3_s20260612/best_stage2.pt
```

也可以直接使用交接包内的校验清单：

```bash
cd multi_seed
shasum -a 256 -c SHA256SUMS.txt
```

期望结果：

```text
e787eb493e1dd1e8c43b2a5399f49181b2df6a70f0780de8b46d63dc47d9743c
```

GitHub checkout 中没有权重文件，因此校验命令需要在持有本地完整交接包
或从服务器重新下载权重后运行。
