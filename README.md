# mnn-self-evolving-agent
An experimental agent that uses MNN for local inference and explores how task feedback can improve its strategy.

这个代理有两条分开的流程。在线流程回答当前用户。后台流程补工具，并可能改进小模型；用户不用等编译或测试。

Pocket 是系统内建、始终启用的一部分。第一次启动时，官方权重会从 https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN 自动下载到 `models/MNN-Pocket-0.3B-MNN/`，不进入 git。

## 在线流程

```mermaid
flowchart TD
    A["用户消息"] --> B["C++ Agent 读取当前原话、必要上下文和工具列表"]
    B --> C{"MNN-Pocket 判断如何处理"}

    C -->|"缺少必要参数"| D["向用户追问"]
    D -->|"用户补充"| A

    C -->|"已有工具可用"| E{"C++ 校验工具名、参数和权限"}
    E -->|"通过"| F["执行已注册的 C++ 函数"]
    F --> G{"工具结果能直接回答吗？"}
    G -->|"能"| H["本地回复 · 本轮云端调用为 0"]
    G -->|"需要解释"| I["准备云端请求，附已有工具结果"]

    C -->|"复杂任务或没有合适工具"| I
    E -->|"工具名或参数无效"| I

    I --> J{"较早的对话需要压缩吗？"}
    J -->|"需要"| K["Pocket 压缩旧消息，保存摘要和原文引用"]
    J -->|"无需更新"| L["沿用已有摘要或原始历史"]
    K --> M["组装上下文，保留最近对话和当前用户原话"]
    L --> M
    M --> N["调用大模型 API"]
    N --> O["回复用户"]
```

## 后台流程

```mermaid
flowchart TD
    A["回看运行记录"] --> B{"发现了什么问题？"}

    B -->|"同类请求反复缺少工具"| C["定义 C++ 函数签名、预期行为和测试反例"]
    C --> D["Pocket 起草函数"]
    D --> E{"隔离编译并运行测试"}
    E -->|"编译或测试失败"| F["大模型根据编译错误或失败样例修正代码"]
    F -->|"限次重试"| E
    F -->|"仍未通过"| G["保留失败样例，该类请求继续走云端"]
    E -->|"通过"| H["随正常构建注册工具，后续可本地调用"]

    B -->|"发现摘要遗漏或工具选错"| I["大模型对照原始对话提出修正"]
    I --> J["用原文或测试核验修正结果"]
    H --> K["积累已验证样例"]
    J -->|"核验通过"| K
    K --> L["更新提示示例，或积累数据后微调 Pocket"]
    L --> M{"用未参与训练的对话评测"}
    M -->|"有提升"| N["上线新版提示或模型"]
    M -->|"没有提升"| O["保留当前版本"]
```

能直接回答的本地函数，这一轮不调用云端。历史摘要可以沿用。新工具只有在隔离编译和测试通过后才注册。新提示或新模型只有在未参与训练的对话评测显示有提升时才上线。

教学动作仍由 `generate()` 选择，默认是 DeepSeek，不走 Ollama。Pocket 不代替教学动作选择。Grok 只是临时开关：设置 `GEOTHINK_LLM_PROVIDER=grok` 和 `XAI_API_KEY` 时才用，不是默认。

## 安装与运行

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

对话需要环境变量 `DEEPSEEK_API_KEY`（只从环境读取）。然后：

```bash
./venv/bin/python geothink_tutor.py
```

`quit` 结束。本地测试：

```bash
./venv/bin/python -m pytest
```

接到教学站时，用 `geothink_phase1.site_port.wrap_model_call` 包住网站现有的那一次模型 API 调用。学生回复始终是网站原来的发送结果。Pocket 不在这条回复路径上。网站自己的准入、计价、用量和响应格式保持原样。`geothink_phase1.admission` 的内存 SQLite 只留给本地单测。钩子说明在 `deploy/ccnu-pocket.md`。

工具生成、训练、评测、切换和回滚也可以单独跑。对话里的新工具仍然从 `TutorSession.run_turn` 进入后台，不从命令行绕过教学路径。

```bash
python -m geothink_phase1.pocket.cli generate-tool
python -m geothink_phase1.pocket.cli train --snapshot logs/pocket_state/train_snapshots/<version> --output /tmp/pocket-train
python -m geothink_phase1.pocket.cli eval --candidate /tmp/pocket-train/mnn --report /tmp/pocket-eval.json
python -m geothink_phase1.pocket.cli deploy --candidate /tmp/pocket-train/mnn --report /tmp/pocket-eval.json
python -m geothink_phase1.pocket.cli rollback
```

微调依赖在 `requirements-train.txt`，不是对话运行所必需的。可训练权重来自 https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B 。`models/MNN-Pocket-0.3B-MNN/` 里的 INT4 包只用于在线推理，不能改名当成训练结果。导出需要 MNN 自带的 `llmexport.py`，用环境变量 `GEOTHINK_MNN_EXPORT` 指向它，不要把整棵 MNN 树放进本仓库。训练会经 `geothink_phase1.pocket.llmexport_guard` 调用它，并传入 `--dst_path`（写到本次输出目录，而不是 llmexport 默认的 `./model`）以及 `train_config.json` 的 `export_args`。默认带 `--disable_transformer_c4`，避免 pymnn 3.6.2 在 RoPE 上拒绝 C4 图。`removeDupOps` 若把 `llm.mnn.weight` 截短，会退回这一步之前的图和权重。权重不完整，或试加载失败（包括被信号杀掉），不会留下 `mnn/`，也不记录 `weights_produced`。
