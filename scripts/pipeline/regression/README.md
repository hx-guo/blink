# HXMT 回归用例

共享代码（core、workflows、`blink_search`、catalog、vet、exposure）改动之后，确认 HXMT 的产物没变。
8 个固定日期（`hxmt_days.txt`，每天写了选它的原因），在 IHEP 集群上跑真实数据：
`search → vet → exposure --force → catalog`；另用 `vet --list` 复核一张固定的候选表
（`hxmt_vet_list.csv`：28 个 GRB、7 个电子束、算不出 Z 的、机箱时标错的、20 个普通 TGF），
因为 8 天里过显著性的候选只有 9 个。

## 用法（lxlogin 上）

```bash
K=/scratchfs2/gecam/guohx/round2612/hxmt/regression/kit
$K/regress.sh submit /path/to/blink /path/to/run_dir   # 9 个作业：每天一个，加候选表
hep_q -u guohx | grep job_regress                      # 等它们跑完
$K/regress.sh finish /path/to/run_dir                  # 目录、校验和、与参考逐项比较
```

- `run_dir` 要在 /scratchfs2 上（作业要写）。一次运行约 55 个文件，比完可删。
- `finish` 先查 8 天和候选表是否都有 `DAY_DONE`，缺一个就退出（状态 2），不出结论。
- 退出状态 0：字节相同，或只多了新字段；1：有值变了或少了产物，逐条打印。
- 环境变量：`REGRESS_REF`（参考目录）、`REGRESS_MEM`（MB，默认 8000；实测峰值 5.1 GB）、`REGRESS_GROUP`。
- 每天实测 8–20 分钟（搜索 5–15 分钟），另加排队。

## 比较什么

- 每天的 `signals`、`hours`、`exposure`、`vet` 四个 JSON；8 天合成的 `catalog.csv`、`rejected.csv`、
  `exposure.json`、`manifest.json`（去掉 `generated_at` 和 `blink_git`）。
- `blink exposure --force` 必须与搜索顺带写的 `exposure.json` 逐字节相同，不同则这一天的作业失败。
- 候选按 `start` 配对，多一个少一个不会让后面全部错位。
- 每天 1K、1B 输入文件的名字、大小、日期也记下（`log/<day>.inputs`）；归档重处理过就会提示，
  那时差别不一定来自代码。

## 参考

`hxmt_reference.sha256` 是 main `2e136f9` 的校验和，产物在 `ref-main/`。有意改变语义之后要重跑参考、
更新这个文件，并在提交信息里写清楚变了什么。

multi-instrument 分支 `34bd371` 对参考：37 个产物 36 个相同，只有 `manifest.json` 的判据说明文字 `grb_rule` 改写过。

8 天的目录不等于全量目录里的这 8 天：相邻的天不在，靠近零点的事件会是 provisional
（`neighbors_unsearched`）。这是预期行为，参考里也一样。
