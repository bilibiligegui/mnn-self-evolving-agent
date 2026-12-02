# 公开数据方法演习（eval_public）

本目录与教学图分离，只做清单第 3.1–3.2 节规定的公开数学数据方法演习。
不能代替 GeoThink 学生作答，也不能支持「在 GeoThink 上已经更好」。

## 复现

在项目虚拟环境中：

```bash
cd /workspace/geothink/eval_public
../venv/bin/python run_frac20.py
../venv/bin/python run_assistments.py
```

预登记划分、种子和留出题见 `protocol.py`，划分结果写入 `splits/`，评测日志写入 `logs/`。
汇总见 `REPORT.md`。

frac20 矩阵已按 GDINA 2.13.2 `realdata_Tatsuoka1990`（与 2.9.4 `frac20` 完全一致）放在 `data/frac20/`。
ASSISTments 官方修正版需从数据页的官方 Drive 文件获取，本地文件为
`data/assistments/skill_builder_data_2009_2010.csv`（Drive id `1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE`）。

## Junyi 2015

官方入口为 DataShop datasetId=1198。本次未能在无需登录的情况下取得文件，也未能在 Dataset Info 的 Terms of Use 上确认项目附加条款，因此停止，没有使用非官方镜像。许可原文禁止任何形式的商业使用。详见 `REPORT.md`。

## 许可提醒

- frac20 / GDINA：CRAN 包 GPL-3；须写明 Q 矩阵版本与 Tatsuoka / Ma & de la Torre 文献。
- ASSISTments 2009–2010：按官方数据页使用，引用 Feng、Heffernan 与 Koedinger（2009）。本目录中的 CSV 仅供本次非商业方法演习，不要再分发超出原数据提供方允许的范围。
- Junyi 2015：*Any form of commercial usage is not allowed*。不得用于 GeoThink 商业产品训练、部署或对外商业评测宣传。
