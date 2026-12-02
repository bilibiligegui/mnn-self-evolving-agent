# mnn-self-evolving-agent
An experimental agent that uses MNN for local inference and explores how task feedback can improve its strategy.

# GeoThink 第一阶段：单轮教学助手

按 `phase1-langgraph-design.md` 与 `phase1-prompts.md` 落地的终端对话入口。主助手、解题、验证三个角色默认走 DeepSeek，经统一入口 `generate(role, messages, prompt_version)`。日常教学路径不调用 Ollama。

认知诊断为可扩展混合入口。起步组合是 DINA + A-CDM 等权，可 `register_model` 按清单加路，键名和路数不写死。诊断用普通 Python，不走 `generate()`。结果写入 `state["diagnosis"]`（DiagnosisSummary），不进入 v1 模型输出，也不念给学生。

加路顺序与条件、对照评测对象，以 `/workspace/geothink-cdm-inventory/GeoThink-CDM清单与草案评审.md` **第 3 节**为准（特别是 **3.1 加路顺序与条件**、**3.2 基线清单与指标**），不要另写一套。每一路默认先当对照，通过留出检验后再进入混合器。学权重、公开数据演习和其余对照基线的算法实现，排在单轮教学实跑之后，当前只预留名称与日志占位，不下载数据集。

## 安装

```bash
cd /workspace/geothink
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

实跑对话默认需要环境变量 `DEEPSEEK_API_KEY`（只从环境读取，不要写进代码或仓库）。缺少密钥时，入口仍可启动，但每轮会提示重试；本地测试不依赖该密钥。

### 临时切换到 Grok（可选，不是永久默认）

未设置切换变量时，教学模型仍走 DeepSeek（`https://api.deepseek.com`，默认 `deepseek-chat`，密钥只读 `DEEPSEEK_API_KEY`）。

若要临时把主助手 / 解题 / 验证都改走 xAI Chat Completions，设置：

```bash
export GEOTHINK_LLM_PROVIDER=grok
export XAI_API_KEY=...          # 只从环境读取，不要写进代码或仓库
# 可选：覆盖默认模型
# export GEOTHINK_GROK_MODEL=grok-4.7
./venv/bin/python geothink_tutor.py
```

- `GEOTHINK_LLM_PROVIDER` 仅当值为 `grok` 时生效（忽略大小写，例如 `GROK`、`Grok` 同样有效）。未设置、为空或其他值时，一律仍走 DeepSeek。
- 请求发往 `https://api.x.ai/v1/chat/completions`（Chat Completions，不是 Responses API）。密钥只读 `XAI_API_KEY`。
- 默认模型为 `grok-4.7`（当前官方稳定对话模型；依据 https://x.ai/api 与 https://docs.x.ai/developers/models，2026-12 查阅）。可用 `GEOTHINK_GROK_MODEL` 覆盖。
- 这是临时路由，不要把 DeepSeek 改成永久默认之外的选择；日常教学路径仍禁止调用 Ollama。缺 `XAI_API_KEY` 时与缺 DeepSeek 密钥一样返回认证错误，不会编造回复。

## 入口用法

```bash
# 默认开启验证
./venv/bin/python geothink_tutor.py

# 显式开 / 关验证
./venv/bin/python geothink_tutor.py --verify
./venv/bin/python geothink_tutor.py --no-verify

# 等价环境变量（命令行优先）
GEOTHINK_VERIFY=0 ./venv/bin/python geothink_tutor.py

# 可选
./venv/bin/python geothink_tutor.py --student-id default --thread-id my-session --log-path logs/geothink_runs.jsonl
```

终端中输入题目或追问，`quit` / `exit` / `q` 或 Ctrl-D 结束。同一进程内的后续轮次由 LangGraph checkpointer 按 `thread_id` 恢复工作记忆。

## 诊断演示与对照评测

```bash
./venv/bin/python hybrid_diagnosis.py
```

会打印合成面积比示例，只做机制检查：有独立证据的技能（K1）估计会更新，证据为 0 的技能（K2）不得被断言掌握。当混合含 DINA 且该路用演示参数时，DINA 分项 K1 约从 0.50 升到 0.82、K2 仍约 0.50——这是 DINA 分项对照，不是混合结果的验收门槛。

同一入口也会把等权混合与分项（单独 DINA、单独 A-CDM）的对数损失、Brier、ECE 写入 `logs/diagnosis_eval.jsonl`，并预留第 3.2 节的学权重混合（仅在验证集上学非负权重、必要时再校准，测试集只评一次；尚未实现）以及基线占位：经验正确率（题目边缘正确率、该技能相关题的历史正确率）、DINO、饱和 G-DINA、2PL-IRT、标准单技能 BKT、合取知识追踪（或联合 BKT）、MS-DINA、NeuralCDM、DKT。没有足够序列的数据上，BKT / 合取 KT / DKT 标明「不适用」，不硬跑分数。按清单第 3.2 节，合成数据不能用来比较模型优劣，也不能支持「明显优于」。在按学生划分的真实或公开评测、且测试集只评一次之前，不要声称混合已经明显优于现有模型。缺 `DEEPSEEK_API_KEY` 并完成实跑复测之前，也不要声称教学路径已在真实 DeepSeek 上验收。



## 可选：MNN-Pocket-0.3B（权重可用时默认开启）

用于减少云端大模型调用：本地调用已有工具、在历史超过 token 预算时压缩较早对话、以及在独立流程里起草可复用 C++ 函数。日常教学动作选择仍走现有 `generate()`（DeepSeek，或按原开关临时走 Grok），**不会**改成 Ollama，也不会让 Pocket 覆盖 `select_action` 的教学动作选择。

未设置 `GEOTHINK_POCKET` 时，只要本机官方权重可用且能 `import MNN`，产品路径默认走 Pocket（本地工具 / 既有压缩与决策逻辑）。可用下面的方式强制关闭，或指定权重目录：

```bash
# 强制关闭（即使权重和运行时都在）
export GEOTHINK_POCKET=0
# 可选：指向已合法下载的端侧权重目录（须含官方 .mnn 文件）
# export GEOTHINK_POCKET_WEIGHTS=/path/to/MNN-Pocket-0.3B-MNN
```

- 显式 `GEOTHINK_POCKET=0`（以及 `false` / `off` / `no` 等既有假值）必须强制关闭，即使权重和运行时都在。
- 无权重或无法 import MNN 时自动关闭并走原云端教学路径，不会假装已经加载模型。
- 端侧权重请只从官方仓库获取：https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN （模型卡：https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B）。不要走非官方镜像，也不要绕过许可或登录墙。
- 可选：`GEOTHINK_POCKET_COMPRESS=0` 只启用本地工具、不压缩历史；`GEOTHINK_POCKET_COMPRESS_TOKENS` 控制压缩预算（默认 2048）；`GEOTHINK_POCKET_KEEP_TURNS` 控制保留最近几轮原文（默认 2）。
- 测试可注入假后端以演练 Pocket 逻辑；假后端**不等于**真实权重已加载。

## 本地测试

```bash
./venv/bin/python -m pytest
```

测试用 mock 覆盖教学路由、中文 JSON 解析、可见历史、黄金话术、诊断数据边界和用例 14–20，不调用真实 API。真实 DeepSeek 实跑复测须等密钥到位后再做。

## 评测日志

- 教学：`logs/geothink_runs.jsonl`（`turn_id`、动作、验证开关、模型名、提示词版本 v1、耗时）
- 诊断评测：`logs/diagnosis_eval.jsonl`（等权混合与分项的 log_loss / brier / ece，以及第 3.2 节基线与学权重混合的占位状态）
