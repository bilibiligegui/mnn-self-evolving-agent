# GeoThink 底层 C/C++ 接口设计（供项目经理核对）

整理时间：2026-12-02（Asia/Shanghai）。工作目录：`/workspace/geothink`。

**本文仅接口设计，不是已核对设计，也不是开工许可。** 实现须项目经理核对本文后再由代码手开工。本轮只写设计，不改现有实现代码、提示词或协议，不新建 `include/` / `src/` 实现树，不安排代码手，不在用户的 Mac 上改任何文件，不索要密钥。

切分由项目经理已定，本文严格遵守：LangGraph、提示词、`generate()`、临时 Grok 路由仍留 Python；动作选择（`select_action`）、提示词和 HTTP 调用都不得搬进 C/C++。要搬进本地库的是：混合诊断（线上仍是等权 DINA + A-CDM）、官方评分点判分（S1 / S1′ / S2 / S2′ / C1）、可识别证据与已确认缺口装配。

本文依据（只读，不改）：

- `/workspace/geothink/phase1-langgraph-design.md`（活设计；已经项目经理核对）
- `/workspace/geothink/hybrid_diagnosis.py`、`/workspace/geothink/cognitive_diagnosis.py`
- `/workspace/geothink/geothink_phase1/scoring.py`、`geothink_phase1/graph.py`、`geothink_phase1/state.py`、`geothink_phase1/policy.py`
- `/workspace/geothink/交互式认知诊断-修改v2协议.md`（只作依据，不改）

头文件与函数签名以代码块展示，供代码手按图实现；核对前不要在仓库里真正新建这些文件。

---

## 0. 必须守住的不变约束

下列约定必须在实现与验收中保持，不得借「换底层」改语义或改名：

- 对外 `diagnose()` 参数与返回键不变。参数仍是 `skills, items, answers, target, weights=None, external_predictions=None`。官方返回键仍且仅是 `mixed_prediction`、`model_predictions`、`skill_estimates`、`evidence_counts`。不得增加、删除或改名官方返回键。
- `diagnose()` **不**返回 `identifiable_evidence` / `confirmed_gaps`，也不返回 `available`、`target_item_id`、`evidence_sources`、`claimable_skills`。后两组字段仍由 graph 节点装配进 `DiagnosisSummary`（见活设计 2.2、3.1.2、第 8 节）。
- 搬进本地库的是装配逻辑本身，但 Python 侧仍须提供 graph 节点可直接调用的同名装配函数（`assemble_identifiable_evidence`、`assemble_confirmed_gaps`），内部改为转发本地库。不得把这两个键塞进 `diagnose()` 的官方返回。
- v1 `generate()` 对外字段不变：主助手七个中文字段（`动作`、`教学要求`、`题目`、`已确认条件`、`已确认步骤`、`学生卡住的位置`、`给学生的说明`），以及解题三字段、验证三字段。诊断结果不得加进这些字段。
- 黄金用例 1–13 金标准不变。
- 混合器策略不变：线上等权 DINA + A-CDM；不按 `mixed_prediction` 自动选题；不把 `evidence_count=0` 当成「未掌握、必须讲这个」；不得改命或增加官方 `diagnose()` 字段。
- 现有 `hybrid_diagnosis.diagnose` 与 scoring 装配仍要能被 graph 节点用起来：Python 方向同名接口保持兼容，内部改为调本地库。
- 教学路径官方评分点以活设计 2.4.1 为准。单技能行的 Q 不得改成「两技能都需要」。
- `collect_scorable` 边界不变：只有独立且判分明确的作答才能进入 `scorable_events` 并调用 `diagnose`。跳题、复述、已提示、判分存疑、「我懂了」、校验器返工、未发送草稿、「关键推导」、辅导违规之后的学生附和，一律不进诊断。

---

## 1. 范围与非范围

### 1.1 搬进本地库（公开面为稳定 C ABI，实现以 C++ 为主）

1. **混合诊断数值核心与混合器**
   - DINA：技能组合上的贝叶斯更新、成功率、目标题预测、由组合后验得到技能掌握概率（对应现有 `update_dina`、`dina_success_prob`、`predict_dina`、`skill_estimates_from_weights`）。
   - A-CDM：等份额（或题目给出的份额）可加成功率、同样的贝叶斯更新与预测（对应 `acdm_success_prob`、`update_acdm`、`predict_acdm`、`_item_shares`）。
   - 题目查找与 Q / 失误率 / 猜对率解析（对应 `find_item`、`item_q_vector`、`item_slip_guess`）。语义必须与现有 Python 逐条对齐，见第 4 节。
   - 独立证据计数（对应 `evidence_counts`）。
   - 等权（或缺省等权、传入非负权重）混合，组装官方返回四键（对应 `diagnose`、`_normalize_weights`）。线上默认仍是已启用的 DINA + A-CDM 等权。
   - `external_predictions` 仍按现有规则并入 `model_predictions` 再参与混合；本阶段不在库内训练或加载网络。

2. **官方评分点判分**
   - 对应现有 `score_official_item` 与 `normalize_probe_id`，以及其内部的 `_score_s1` / `_score_s1p` / `_score_s2`。
   - 覆盖 S1 / S1′ / S2 / S2′ / C1；并保持现有别名：`I1_AD_AB` 走 S1 规则，`I2_ADC_ABC_height` 走 S2 规则（`primed=False`），`I3_transfer` 走 C1 规则。
   - 标识规范化：下列三种写法视为同一官方标识（与现有 `normalize_probe_id` 一致）：ASCII 单引号（U+0027，如 S1'、S2'）、ASCII 反引号（U+0060，如 S1`、S2`）、Unicode 撇号（U+2032，如 S1′、S2′）。写入与返回时的规范标识是 S1′ / S2′（U+2032）。
   - 本库只接收「评分点标识 + 学生文本」，返回三态对错（对 / 错 / 无法判分）。不接收 LangGraph `TutorState`，不判断是否已提示、复述、跳题或违规后附和。

3. **可识别证据与已确认缺口装配**
   - 对应 `assemble_identifiable_evidence`、`assemble_confirmed_gaps`。输入是已经过滤的 `scorable_events`（或等价的 answers）以及 skills / items。规则按活设计 2.4.2 与现有 Python，见第 5.3 节。

### 1.2 明确留在 Python（不得搬进 C/C++）

- LangGraph 图、节点与状态：`ingest_turn`、`collect_scorable`、`diagnose_node`、`select_action`、`draft`、`verify`、`compose_*`、`finalize`、路由与 checkpointer。
- 提示词、`generate()`、临时 Grok 路由、任何 HTTP / LLM 调用。
- 动作选择与教学政策：`select_action`、`enforce_action`、2.4.3 判断顺序、先修选题、`recommendation_reason`、`diagnosis_influenced_action`、追问上限与 `probe_streak` / `clarify_streak`。本地库不得根据 `mixed_prediction` 或估计阈值选题或推荐。
- `collect_scorable` 整段筛选与 `classify_attempt`：这两者依赖 `TutorState`（可见历史、`last_taught_step`、`pending_probe_item_id`、`last_output_violation` 等），属图上边界，不进本地库。`classify_attempt` 在需要按官方评分点判分时，仍调用 Python 同名 `score_official_item`（内部转发本地库）。
- 仍留 Python 的 scoring 辅助：`upsert_scorable`、`teaching_items`、`next_target_item`、`evidence_sources_from_answers`、`exclusion_record`、`sanitize_confirmed_steps`、`has_independent_first_step` 以及各类「是否已提示 / 是否详解后复述」判断。
- `claimable_skills_from_counts`（在 `geothink_phase1.policy`）仍由 graph 节点按 `evidence_counts` 装配，默认门槛 ≥1；不进 `diagnose()` 返回，也不进本阶段 C ABI。
- 离线评测与加路登记：`log_loss`、`brier_score`、`expected_calibration_error`、`walk_forward_predictions`、`evaluate_predictions`、`append_eval_log`、`run_comparison_eval`、`run_area_ratio_demo`、`register_model` / `register_baseline` / 第 3.1–3.2 节占位基线。它们可继续在 Python 里调用同名 `diagnose()`。本阶段 C ABI 不为任意 Python 回调做插件接口。
- 计算工具、解析、记忆、日志、出口检查。

### 1.3 本阶段 C ABI 的模型范围

公开 C ABI 第一版只实现线上已采纳的两路：DINA 与 A-CDM。`model_predictions` 的键名仍为现有字符串 `"DINA"`、`"A-CDM"`（加上调用方经 `external_predictions` 传入的键）。不在本阶段把 DINO、G-DINA、BKT、2PL-IRT、NeuralCDM、DKT 搬进库内。`register_model` 仍留在 Python，供日后加路；加路条件仍以清单第 3 节为准，不得因换底层改混合器名单。

---

## 2. 建议目录结构与头文件职责

下列路径是核对通过后的建议实现树，**本轮不创建**。现有 Python 文件保持原位、原名。

```
/workspace/geothink/
  C-C++底层接口设计.md          ← 本稿（仅设计）
  hybrid_diagnosis.py            ← 保持同名 diagnose()；核对后内部转发（本轮不改）
  cognitive_diagnosis.py         ← 本轮不改；核对后可作为对照参考或薄封装
  geothink_phase1/scoring.py     ← 保持同名判分与装配入口（本轮不改）
  geothink_phase1/graph.py       ← 仍 import 上述同名函数（本轮不改）
  native/                        ← 建议实现根目录（核对后再建）
    CMakeLists.txt
    include/geothink/
      geothink.h                 ← 唯一公开头：稳定 C ABI
    src/
      abi.cpp                    ← C ABI 包装、分配与释放、误码
      qmatrix.cpp                ← find_item / Q 向量 / slip-guess / shares
      dina.cpp                   ← DINA 数值核心（必要处可改为 .c）
      acdm.cpp                   ← A-CDM 数值核心
      mixer.cpp                  ← 等权/加权混合、evidence_counts、diagnose 组装
      score_official.cpp         ← 官方评分点规则（行为对齐现有正则）
      evidence_assemble.cpp      ← 可识别证据与已确认缺口
    tests/                       ← 可选：对照现有 Python 的 C 侧用例（核对后）
```

头文件职责：

| 文件 | 责任 |
|---|---|
| `native/include/geothink/geothink.h` | 唯一对外头文件。只暴露 C 语言可链接的类型、误码、函数。用 `extern "C"` 包裹。不导出 C++ 类、模板、`std::` 类型或内联命名空间。 |
| 实现 `.cpp` / 必要的 `.c` | 不对外发布。数值核心可在 `.cpp` 内用 C++，热点循环必要时用 C；全部经 `abi.cpp` 走到 C ABI。 |

建议产物名：`libgeothink.so`（Linux 共享库，SONAME `libgeothink.so.1`）。工作目录仍是 `/workspace/geothink`，构建产物建议放在 `/workspace/geothink/native/build/`，不要写到用户 Mac 上。

---

## 3. 稳定 C ABI

### 3.1 通则

- 编码：所有 `char*` 均为 UTF-8，以 `'\0'` 结尾。技能名、评分点标识（含 `S1′`）、学生作答文本均按此处理。
- 整数：`int32_t` / `size_t`。布尔在 ABI 上用 `int32_t`：`0` 假，非 `0` 真。
- 浮点：`double`。概率与混合结果的数学定义与现有 Python 相同（见 5.1），不得改成另一套参数或另一套更新公式。
- 公开函数全部 `extern "C"`，无名称改编。
- 输入缓冲区由调用方持有，函数返回后库不得再读；库必须在返回前复制需要保留的内容。
- 输出结构由库分配，必须用对应的 `geothink_*_free` 释放。不得对输出指针使用 `free()`。空指针传入 `*_free` 须安全无操作。
- 调用失败时：返回误码，`out` 指针写 `NULL`（若适用），不泄露半成品。可用可选的 `errbuf` 写入简短 UTF-8 说明（例如找不到的评分点标识）；`errbuf` 可为空。
- 线程安全：公开函数在「无进程级可变登记表」前提下可重入。同一输出对象不可并行写。本阶段库内不为模型注册保留全局可变状态；线上两路写死为 DINA + A-CDM。不提供 `geothink_last_error()` 一类线程不安全的全局错误串。
- 技能数实践上限：建议 `GEOTHINK_MAX_SKILLS = 16`（组合数为 `2^n`）。第一阶段面积比单元 `n = 2`，远低于此限。超出返回 `GEOTHINK_ERR_TOO_MANY_SKILLS`。这是实现保护，不改变现有 Python 调用约定。

### 3.2 误码

```c
enum {
    GEOTHINK_OK                  = 0,
    GEOTHINK_ERR_INVALID_ARG     = 1,  /* 空指针、计数不一致、非法 UTF-8 使用方式等 */
    GEOTHINK_ERR_ITEM_NOT_FOUND  = 2,  /* 对齐 find_item 的 KeyError */
    GEOTHINK_ERR_TOO_FEW_MODELS  = 3,  /* 目标题上可用分项预测少于两路，或权重实际只混合一路 */
    GEOTHINK_ERR_WEIGHTS         = 4,  /* 对齐 _normalize_weights 的 ValueError */
    GEOTHINK_ERR_NO_MEMORY       = 5,
    GEOTHINK_ERR_TOO_MANY_SKILLS = 6,
    GEOTHINK_ERR_INTERNAL        = 7
};
```

`GEOTHINK_ERR_ITEM_NOT_FOUND` 对应现有 `find_item`：作答或 `target` 找不到评分点。`GEOTHINK_ERR_TOO_FEW_MODELS` / `GEOTHINK_ERR_WEIGHTS` 对应现有 `diagnose()` / `_normalize_weights` 在「少于两路」或「只传一路 / 实际只一路正权重」时抛出的异常。Python 包装须把这些误码转成同样类型的异常与文案语义，以免 graph 节点的失败处理行为改变。

判分函数在「对不上规则、无法判分」时返回 `GEOTHINK_OK`，并把三态写成「无法判分」，**不要**把「无法判分」当成误码。

### 3.3 公共常量与三态

```c
#define GEOTHINK_DEFAULT_S 0.10
#define GEOTHINK_DEFAULT_G 0.20

/* 官方评分点判分三态，对齐 Python 的 True / False / None */
enum {
    GEOTHINK_SCORE_INDETERMINATE = -1, /* None：无法判分 */
    GEOTHINK_SCORE_INCORRECT     = 0,
    GEOTHINK_SCORE_CORRECT       = 1
};
```

演示用失误率、猜对率与等先验只用于机制检查，不是学生身上的真实参数（活设计 2.4.2）。缺省值必须与 `cognitive_diagnosis.py` 的 `DEFAULT_S` / `DEFAULT_G` 一致。

### 3.4 输入类型（调用方持有）

结构体按 C 布局，不做虚函数、不嵌套 STL。字段名与现有 Python 键对应关系见第 4 节。Python 包装负责把 `dict` 填进这些结构；C 层不再解析 JSON（避免再定义一套字段名）。

```c
typedef struct GeothinkItem {
    const char *id;          /* item["id"]，可空 */
    const char *item_id;     /* item["item_id"]，可空 */
    const char *label;       /* item["label"]，可空；查找时也可匹配 */
    /* Q 矩阵：优先用密集数组（与 skills 对齐）。若 q 为 NULL，再用 q_keys/q_vals 表示 dict。 */
    const int32_t *q;        /* 长度 n_skills，0/1；可空 */
    const char **q_keys;     /* 可空 */
    const int32_t *q_vals;   /* 与 q_keys 等长，可空 */
    size_t n_q_pairs;
    int32_t q_from_capital_q; /* 非 0 表示来源键是 "Q" 而不是 "q"（解析规则略有不同，见 4.2） */
    int32_t has_s;           /* 非 0 表示调用方提供了 s / slip */
    double s;
    int32_t has_g;
    double g;
    const double *shares;    /* 可选；对应 item["shares"] 或 item["acdm_shares"] 的列表；dict 形式视为未提供 */
    size_t n_shares;
} GeothinkItem;

typedef struct GeothinkAnswer {
    const char *event_id;    /* 可空（诊断计数不强制；装配时按现有逻辑读取） */
    const char *item_id;     /* 已在 Python 层从 item_id / item / 「评分点」三者归一 */
    const char *turn_id;     /* 装配可忽略；evidence_sources 仍由 Python 整理 */
    int32_t has_correct;     /* 非 0 表示提供了 correct / is_correct */
    int32_t correct;         /* 1 对，0 错 */
    int32_t has_is_correct;
    int32_t is_correct;
} GeothinkAnswer;

typedef struct GeothinkKvF64 {
    const char *key;
    double value;
} GeothinkKvF64;

typedef struct GeothinkDiagnoseIn {
    const char **skills;
    size_t n_skills;
    const GeothinkItem *items;
    size_t n_items;
    const GeothinkAnswer *answers;
    size_t n_answers;
    const char *target;              /* 空指针或空串表示无目标题：mixed_prediction 为无 */
    const double *weights;           /* 可空：等权 */
    size_t n_weights;
    const GeothinkKvF64 *external_predictions; /* 可空 */
    size_t n_external_predictions;
} GeothinkDiagnoseIn;
```

Python 包装在填 `GeothinkAnswer` 时应保留原始「是否提供了对错字段」的信息，以便 C 层复现现有默认规则（见 4.3）。不得在包装层提前改写默认值而导致与参考实现不一致。

### 3.5 输出类型（库分配，调用方必须释放）

```c
typedef struct GeothinkKvI32 {
    char *key;       /* 库内复制的 UTF-8 */
    int32_t value;
} GeothinkKvI32;

typedef struct GeothinkKvF64Owned {
    char *key;
    double value;
} GeothinkKvF64Owned;

typedef struct GeothinkDiagnoseOut {
    int32_t has_mixed_prediction;    /* 0 表示 Python 的 None */
    double mixed_prediction;
    GeothinkKvF64Owned *model_predictions;
    size_t n_model_predictions;
    GeothinkKvF64Owned *skill_estimates;
    size_t n_skill_estimates;
    GeothinkKvI32 *evidence_counts;
    size_t n_evidence_counts;
} GeothinkDiagnoseOut;

typedef struct GeothinkIdentSkill {
    char *skill;
    int32_t has_identifiable;
    int32_t correct;                 /* -1 / 0 / 1 对齐 None / False / True */
    char **item_ids;
    size_t n_item_ids;
    char **event_ids;
    size_t n_event_ids;
} GeothinkIdentSkill;

typedef struct GeothinkIdentOut {
    GeothinkIdentSkill *skills;
    size_t n_skills;                 /* 与输入 skills 顺序一致 */
} GeothinkIdentOut;

typedef struct GeothinkGapsOut {
    char **skills;
    size_t n_skills;                 /* 按可识别表的技能顺序，仅含已确认缺口 */
} GeothinkGapsOut;
```

`GeothinkDiagnoseOut` **不得**包含 `identifiable_evidence` 或 `confirmed_gaps` 字段。

### 3.6 公开函数清单

```c
const char *geothink_version(void);           /* 静态字符串，调用方不释放 */
const char *geothink_strerror(int err);       /* 静态字符串，调用方不释放 */

void geothink_diagnose_out_free(GeothinkDiagnoseOut *out);
void geothink_ident_out_free(GeothinkIdentOut *out);
void geothink_gaps_out_free(GeothinkGapsOut *out);

int geothink_diagnose(
    const GeothinkDiagnoseIn *in,
    GeothinkDiagnoseOut **out,
    char *errbuf,
    size_t errbuf_n
);

/* 标识规范化。*out_id 为库分配，须 geothink_string_free。空或未知标识原样规范化规则见 4.5。 */
int geothink_normalize_probe_id(
    const char *item_id,
    char **out_id,
    char *errbuf,
    size_t errbuf_n
);
void geothink_string_free(char *s);

/* *out_score 取 GEOTHINK_SCORE_* ；无法判分时仍返回 GEOTHINK_OK 且 *out_score = -1 */
int geothink_score_official_item(
    const char *item_id,
    const char *text_utf8,
    int32_t *out_score,
    char *errbuf,
    size_t errbuf_n
);

int geothink_assemble_identifiable_evidence(
    const char **skills,
    size_t n_skills,
    const GeothinkItem *items,
    size_t n_items,
    const GeothinkAnswer *answers,
    size_t n_answers,
    GeothinkIdentOut **out,
    char *errbuf,
    size_t errbuf_n
);

int geothink_assemble_confirmed_gaps(
    const GeothinkIdentOut *identifiable,
    GeothinkGapsOut **out,
    char *errbuf,
    size_t errbuf_n
);
```

不提供「按混合分数选题」「把证据为 0 写成未掌握」的函数。不提供 HTTP、提示词或 `select_action` 入口。

`geothink_assemble_identifiable_evidence` 在某个作答找不到对应评分点时，对齐现有 Python：跳过该条（`except KeyError: continue`），不把整个调用判失败。`geothink_diagnose` 则必须在 `find_item` 失败时返回 `GEOTHINK_ERR_ITEM_NOT_FOUND`，对齐现有异常。

---

## 4. 与现有 Python 的映射表（逐一对齐，不得腰断或改名）

### 4.1 `diagnose()` 参数

Python 签名（`hybrid_diagnosis.diagnose` 与活设计第 8 节一致）：

```python
def diagnose(
    skills: list[str],
    items: list[dict],
    answers: list[dict],
    target: str,
    weights: list[float] | None = None,
    external_predictions: dict[str, float] | None = None,
) -> dict:
```

| Python 参数 | C 字段 | 语义（必须保持） |
|---|---|---|
| `skills` | `in->skills`, `n_skills` | 本小单元技能标识。面积比黄金题为 `["K1_分段比转整边比", "K2_同高面积比等于底边比"]`（`AREA_SKILLS`）。每名学生、每个小单元单独调用。 |
| `items` | `in->items`, `n_items` | 题库，须为各评分机会和目标题提供标识、Q 或技能标注，以及 s / g / shares（若有）。图上教学路径传入 `teaching_items()`（`AREA_ITEMS` + 官方 2.4.1 评分点）。 |
| `answers` | `in->answers`, `n_answers` | 按发生顺序、且调用方已按 3.1.1 过滤的独立且判分明确的作答。 |
| `target` | `in->target` | 尚未作答的目标评分点标识。空指针或空串：不产预测，`mixed_prediction` 为无（`has_mixed_prediction=0`）。 |
| `weights` | `in->weights`, `n_weights` | 与已启用模型（加上 `external_predictions` 中的键，如有）对应的非负权重；缺省（`NULL` / 长度为 0）为等权。不允许只传一路，也不允许实际只有一路正权重。 |
| `external_predictions` | `in->external_predictions` | 预留。键为模型名，值为目标题作答前的答对概率。值为空的键跳过（对齐现有 `if value is None: continue`）。本阶段不在库内训练网络，也不得把未传入的深度模型擅自加入混合。 |

### 4.2 `items[]` 字段

| Python 键 | C 字段 | 规则 |
|---|---|---|
| `id` / `item_id` / `label` | `id` / `item_id` / `label` | `find_item` 匹配顺序：作答标识等于 `id` 或 `item_id` 或 `label`。 |
| `q` 或 `Q` | `q` 或 `q_keys`/`q_vals`，并设 `q_from_capital_q` | 若存在 `q`：列表则按顺序转 0/1；字典则对每个 skill 取 `q.get(skill, q.get(skill.split("_", 1)[0], 0))`（允许用 `K1` 这种前缀匹配 `K1_分段比转整边比`）。若无 `q` 而有 `Q`：列表同样按顺序；字典只取完整技能名 `Q.get(skill, 0)`，**不做**前缀回退。两者都没有则为全 0。此差异必须保持。 |
| `s` 或 `slip` | `has_s`, `s` | 缺省 `0.10`。 |
| `g` 或 `guess` | `has_g`, `g` | 缺省 `0.20`。 |
| `shares` 或 `acdm_shares` | `shares`, `n_shares` | 仅当为列表且长度等于该题所需技能数、总和 > 0 时使用，并归一化；字典或不合规则视为未提供，A-CDM 改用所需技能等份额。 |

官方评分点（`OFFICIAL_PROBE_ITEMS`）当前只有 `id` / `label` / `q`，没有 s / g，包装与库都必须走缺省 `0.10` / `0.20`。其 Q 行必须保持：

| 评分点 `id` | Q（对 `AREA_SKILLS`） |
|---|---|
| `S1` | `[1, 0]` |
| `S1′` | `[1, 0]` |
| `S2` | `[0, 1]` |
| `S2′` | `[0, 1]` |
| `C1` | `[1, 1]` |

合成机制检查矩阵（`AREA_ITEMS`）同样保持：`I1_AD_AB` `[1,0]`，`I2_ADC_ABC_height` `[0,1]`，`I3_transfer` `[1,1]`，并带演示用 `s`/`g`。不得用合成矩阵替代 2.4.1 的判分规则。

### 4.3 `answers[]` 字段

| Python 键 | C 字段 / 处理 | 规则 |
|---|---|---|
| `item_id` 或 `item` 或 `评分点` | 包装层归一到 `GeothinkAnswer.item_id` | 对齐 `find_item`：三者按此优先序取值。若值为 dict（整题对象），包装层把它展开为一条 `GeothinkItem` 供查找，行为须与现有「直接返回该 dict」一致。 |
| `correct` / `is_correct` | `has_correct` / `correct`，`has_is_correct` / `is_correct` | 现有公式为 `bool(answer.get("correct", answer.get("is_correct", True)))`：先看 `correct`，否则看 `is_correct`，**两者都缺省时视为对**。必须保持，不得改成「缺省为错」。 |
| `event_id` | `event_id` | 一次评分机会的唯一标识。同一事件改判时原位替换后再传入，不要追加新证据。 |
| `turn_id` | `turn_id` | `diagnose()` 官方返回不用此键；`evidence_sources` 仍由 Python 装配。 |

### 4.4 `diagnose()` 官方返回键（必须一字不差）

| 键 | 类型 | 语义 |
|---|---|---|
| `mixed_prediction` | `float` 或 `None` | 至少两路按非负权重混合后，对 `target` 的答对概率。无目标时为 `None`（C：`has_mixed_prediction=0`）。不得把单路预测直接当作混合结果。 |
| `model_predictions` | `dict[str, float]` | 各路分项预测。线上默认键为 `"DINA"`、`"A-CDM"`，外加 `external_predictions` 中非空的键。键名不写死为草案六路。无目标或该路无预测时，该路不进入此字典（对齐现有：仅当 `target` 且 `prediction is not None` 时写入）。 |
| `skill_estimates` | `dict[str, float]` | 各技能掌握概率。DINA 已启用时取 DINA 后验（现有实现始终如此）；这是为了合成示例中的 DINA 分项对照。无 DINA 时才对已启用模型的技能估计做等权平均。 |
| `evidence_counts` | `dict[str, int]` | 各技能独立证据数。现有实现：对每条已过滤作答，若其 Q 在该技能上为 1，则计数加 1（**复合题会同时增加两个技能的计数**）。未出现过的技能为 0。不要改成「只计可识别证据」——那会改变官方返回语义。可识别与否由装配函数另算。 |

不得返回的键（强调）：`identifiable_evidence`、`confirmed_gaps`、`available`、`target_item_id`、`evidence_sources`、`claimable_skills`、`profile_weights`。

图节点组装 `DiagnosisSummary` 的方式保持现状（`graph._build_diagnosis_summary`）：读取上述四键，再在 Python 侧调用装配函数与 `evidence_sources_from_answers`、`claimable_skills_from_counts`。

### 4.5 评分点判分映射

| Python | C | 返回 |
|---|---|---|
| `normalize_probe_id(item_id)` | `geothink_normalize_probe_id` | 将 S1'/S1`/S1′ 规范为 S1′（U+2032），将 S2'/S2`/S2′ 规范为 S2′；其余标识去首尾空白后原样返回。 |
| `score_official_item(item_id, text)` | `geothink_score_official_item` | Python：`True` / `False` / `None`；C：`1` / `0` / `-1`。未知标识返回无法判分（`None` / `-1`），不是误码。 |

`classify_attempt`、`collect_scorable` 的 kind（`independent_clear` / `recited` / `hinted` / `skipped` / `ambiguous` / `acknowledged` / `internal` / `after_violation` / `none`）不进入 C ABI。

### 4.6 装配映射

| Python | C | 结构 |
|---|---|---|
| `assemble_identifiable_evidence(events, skills=..., items=...)` | `geothink_assemble_identifiable_evidence` | 对每个 skill：`has_identifiable`（bool）、`correct`（`None`/`True`/`False`）、`item_ids`（list[str]）、`event_ids`（list[str]）。技能顺序与输入 `skills` 相同。缺省 skills / items 时，Python 包装仍传入 `AREA_SKILLS` 与 `teaching_items()`，与现函数默认值一致。 |
| `assemble_confirmed_gaps(identifiable)` | `geothink_assemble_confirmed_gaps` | `list[str]`：`has_identifiable` 且 `correct is False` 的技能。只有复合题答错、尚未被识别到单一技能时，不得把两个技能都写入。 |

---

## 5. 各 API 边界与必须复现的算法

### 5.1 混合诊断（`geothink_diagnose`）

**输入边界：** 只接受已经过滤的作答。库不负责 `collect_scorable`。不做教学决策。

**DINA 成功率**（`dina_success_prob`）：所需技能（Q 为 1 的下标）全部掌握，或题目不要求任何技能时，成功率为 `1-s`；否则为 `g`。

**A-CDM 成功率**（`acdm_success_prob`）：无所需技能时为 `1-s`。否则将已掌握的所需技能份额相加（缺省每项 `1/len(required)`，或用题目 shares），截断到 `[0,1]`，成功率为 `g + (1-s-g) * mastered_share`。

**更新：** 对 `2^n` 个 0/1 组合，缺省等先验 `1/2^n`。按作答顺序做贝叶斯更新：似然为 `p`（答对）或 `1-p`（答错）。若某步归一化总和 `<= 0`，重置为等先验。技能估计是各组合后验中该技能为 1 的质量之和。目标题预测是各组合后验乘该组合成功率之和。

**混合：**

1. 依次跑 DINA、A-CDM（键名 `"DINA"`、`"A-CDM"`）。
2. 若 `target` 非空且该路 `prediction` 非空，写入 `model_predictions`。
3. 并入 `external_predictions` 中的非空项。
4. 若有 `target`：`model_predictions` 必须至少两个键，否则误码（对齐 `RuntimeError("目标题上可用的分项预测少于两路，无法混合")`）。
5. 权重：`None` 则对当前 `model_predictions` 的键等权。传入时先把负数截成 0；长度不足则补 0，过长则截断；正权重路数必须 ≥ 2，总和必须 > 0（对齐 `_normalize_weights`）。`mixed = sum(w_i * p_i) / sum(w_i)`。
6. `skill_estimates`：有 DINA 则用 DINA；否则对提供了 `skill_estimates` 的路等权平均。
7. `evidence_counts` 按 4.4。

合成示例对照（不是对所有实现另定门槛，而是在沿用演示参数时必须对上现有测试）：四种组合等先验，`s=0.10`、`g=0.20`，独立答对 I1 后，DINA 分项 K1 从 0.50 更新到约 0.82，K2 仍为 0.50，K2 证据数仍为 0。等权混合预测须等于 `(DINA + A-CDM) / 2`。现有 `tests/test_diagnosis.py` 仍是验收依据。

### 5.2 官方评分点判分（`geothink_score_official_item`）

只复现 `geothink_phase1/scoring.py` 现行规则，不得改用未验收的云端抽取或另写一套宽松匹配。建议用与现正则等价的 UTF-8 匹配（C++ `std::regex` 或手写），行为须与下列一致（斜杠含 `/` 与 `／`，比号含 `:` 与 `：`，空白可有可无）：

**S1 / `I1_AD_AB`（`_score_s1`）：** 出现 `2/5` 且未出现 `2/3` 为对；出现 `2/3`，或出现 `2:3` 且没有 `2/5`，为错；否则无法判分。

**S1′（`_score_s1p`）：** 出现 `3/7` 且未出现 `3/4` 为对；出现 `3/4`，或出现 `3:4` 且没有 `3/7`，为错；否则无法判分。

**S2 / `I2_ADC_ABC_height`（`_score_s2(..., primed=False)`）：** 空文本无法判分。对象绑成 ADE 与 ABC（双向，忽略大小写）且（比值正确或文中出现「面积比」）为错。比值为 `2/5` 且理由落到「同高」或「高相同」或「面积比等于底边」，且未绑错对象，为对。比值正确但说不出同高为错。若文中有「面积比」或正确比值或「同高」，但尚未判出对错：绑错对象则错，否则无法判分。其余无法判分。

**S2′：** 同上，但正确比值为 `3/7`（`primed=True`）。

**C1 / `I3_transfer`：** 先按 S1 规则看整边比；三角形对象须匹配 ADC…ABC 或 ABC…ADC（间隔最多 12 个字符，忽略大小写）。S1 为对且对象配对正确则为对。S1 为错，或 S1 为对但对象未配对且（出现「面积比」或同高理由），则为错。否则无法判分。

活设计 2.4.1 的文字判分标准与上表一致，实现以现有函数为准，避免「只按表格口述」漏掉正则边界。

### 5.3 可识别证据与已确认缺口（装配 API）

**输入边界：** 只使用已经进入 `scorable_events` 的作答。库不过滤已提示 / 复述；若调用方错误地传入此类作答，库会按 Q 行计算——因此 Python 的 `collect_scorable` 边界必须继续守住。

**可识别装配（对齐现函数，两遍扫描）：**

1. 为每个 skill 初始化：`has_identifiable=False`，`correct=None`，`item_ids=[]`，`event_ids=[]`。
2. 第一遍：对每条作答查找题目；找不到则跳过。按 Q 收集所需技能。若所需恰好 1 项，将该作答标到该技能。若所需 ≥ 2，进入复合列表。
3. 标记规则 `_mark`：`has_identifiable=True`；`item_id` / `event_id` 按首次出现追加、去重；若该作答正确，仅当当前 `correct` 不是 `False` 时写成 `True`；若该作答错误，则 `correct=False`（错误优先）。
4. 第二遍：对每个复合作答，在所需技能中：已有可识别且正确的跳过；已有可识别且错误的将本条复合视为受阻；其余列入未决。仅当未受阻且未决恰好 1 项时，把该复合作答标到这一个剩余技能。这样，「只有复合题答错」不会把两个技能都写成可识别错误，因而也不会进入已确认缺口。

**已确认缺口：** 遍历可识别表，将 `has_identifiable and correct is False` 的技能按表中顺序写入。这就是活设计 2.4.2 的「可识别的错误才能写入 `confirmed_gaps`」。

装配结果只回到 Python 同名函数，再由 `diagnose_node` / `_build_diagnosis_summary` 写入 `state["diagnosis"]`，不回写 `diagnose()`。

---

## 6. Python 调用路径

graph 节点的 import 与函数名保持不变，核对后只改这些函数的内部实现（本轮不动代码）：

| 调用方 | 继续使用的模块与函数 | 内部转发 |
|---|---|---|
| `geothink_phase1.graph.diagnose_node` | `from hybrid_diagnosis import diagnose as hybrid_diagnose`，调用 `hybrid_diagnose(list(AREA_SKILLS), teaching_items(), events, target=target)` | `hybrid_diagnosis.diagnose` 加载 `libgeothink.so`，把六个参数填入 `GeothinkDiagnoseIn`，调用 `geothink_diagnose`，把四键还原为现有 `dict`。异常类型与「少于两路 / 找不到评分点」语义保持不变。 |
| `geothink_phase1.graph._build_diagnosis_summary` | `assemble_identifiable_evidence`、`assemble_confirmed_gaps`（`geothink_phase1.scoring`），以及仍留 Python 的 `evidence_sources_from_answers`、`claimable_skills_from_counts` | 两个装配函数转发 `geothink_assemble_*`。返回的 dict / list 键名与现实现完全一致。 |
| `geothink_phase1.scoring.classify_attempt` | `score_official_item`、`normalize_probe_id` | 这两个函数转发 `geothink_score_official_item` / `geothink_normalize_probe_id`。`classify_attempt` 本身留在 Python。 |
| 直接执行 `python3 hybrid_diagnosis.py`、`tests/test_diagnosis.py` | 仍调用 `hybrid_diagnosis.diagnose` 等 | 走同一包装，金标准与机制检查继续有效。 |

**绑定方式：推荐 `ctypes`（或 `cffi`），不把 pybind11 / C++ ABI 当作公开面。**

理由：公开 API 已定义为稳定 C ABI。`ctypes` / `cffi` 按 C 调用约定与符号名加载 `.so`，不依赖编译器的 C++ 名称改编、异常 ABI 或 `std::` 布局，便于以后更换编译器或独立升级库。pybind11 会把扩展模块锁到某一份 C++ ABI 与编译工具链，且容易把 C++ 类型直接泄漏到 Python 扩展界面。若实现阶段确需用 pybind11 做内部便利封装，也必须：

- 仍以 `geothink.h` 的 C ABI 为唯一公开链接面；
- Python 教学路径默认经 `ctypes`/`cffi` 调用 C 函数，而不是把 pybind11 模块当作 graph 的依赖面；
- 不得用 pybind11 另导出一套与第 4 节不一致的函数名或返回键。

建议（核对后再添加，本轮不建文件）增加薄模块如 `geothink_native.py`，专责找库、声明原型、做 `dict` ↔ 结构体转换。`hybrid_diagnosis.py` 与 `scoring.py` 只在内部调用它，对外签名不变。

**库路径发现（按此顺序，找到即用）：**

1. 环境变量 `GEOTHINK_NATIVE_LIB`（绝对路径或相对于仓库根的路径）。
2. `/workspace/geothink/native/build/libgeothink.so`（CMake 默认产物）。
3. 与 `hybrid_diagnosis.py` 同目录、以及 `native/build/lib/libgeothink.so` 等常见 CMake 布局。
4. `ctypes.util.find_library("geothink")`。

找不到库时：不要静默改诊断语义。建议明确报错（或仅在显式开发开关 `GEOTHINK_NATIVE=0` 下回退到仍保留在树内的 Python 参考实现）。线上意图路径是加载 `.so`。回退开关不是改官方 API，只为对照验证。数值结果必须与现有 Python 及黄金用例 1–13、诊断相关测试一致。

---

## 7. 构建方式

建议 CMake，工作目录仍是 `/workspace/geothink`：

```text
cmake -S /workspace/geothink/native -B /workspace/geothink/native/build
cmake --build /workspace/geothink/native/build
```

要求（供核对后的实现使用，不是本轮任务）：

- C++17（若数值核心用 C，则为 C11），`-fPIC`，生成共享库 `libgeothink.so`，SONAME `libgeothink.so.1`。
- 公开头：`native/include/geothink/geothink.h`。安装前缀若需要，也只建议装到仓库内 `native/build/install`，不作为本阶段对用户机器的要求。
- 链接：不依赖 Python 头文件、不在 `.so` 里链 libpython（避免把库绑死到某一 Python ABI）。Python 只在运行时用 `ctypes` 加载。
- 不在库内链 HTTP 客户端，不读密钥，不访问网络。
- 可选：`BUILD_TESTING` 下加 C 侧冒烟，对照「I1 答对后 K1≈0.82、K2=0.50、证据数 1/0」。正式验收仍以现有 `pytest` 经 Python 同名接口为准。

本阶段不要求用户在 Mac 上安装编译器或在其本机出包。

---

## 8. 实现阶段的验收指向（不是开工）

项目经理核对并允许代码手开工之后，实现应满足（此处只列指向，不提前开工）：

- `diagnose()` 六个参数、四个返回键与现测试一致；不得新增官方键。
- `identifiable_evidence` / `confirmed_gaps` 仍只出现在 `DiagnosisSummary`，由节点调用 Python 同名装配函数得到。
- 官方评分点规则与 2.4.1 / 现 `score_official_item` 一致。
- 混合器仍为等权 DINA + A-CDM；不按 `mixed_prediction` 选题；不把证据为 0 写成未掌握。
- 黄金用例 1–13 金标准不变；v1 `generate()` 对外字段不变；提示词与协议文件不被修改。
- `collect_scorable` / `classify_attempt` / `select_action` 仍在 Python。

---

## 9. 本稿声明

- 本文只是接口设计，供项目经理核对。
- **不要把本稿当作已核对设计，也不要据此开工。**
- 本轮未改任何现有实现、提示词、协议或活设计文件，包括但不限于：`phase1-langgraph-design.md`、`phase1-prompts.md`、`交互式认知诊断-修改v2协议.md`、`hybrid_diagnosis.py`、`cognitive_diagnosis.py`、`geothink_phase1/scoring.py` 及其他 Python 源码。
- 本轮未新建 `native/include` 或任何 `.c` / `.cpp` / `CMakeLists.txt`。
- 未安排代码手，未在用户 Mac 上修改文件，未索要密钥。

---

## 项目经理核对结论（2026-12-02，Asia/Shanghai）

已核对，可以通过，代码手按本文实现。下列增补与本文同等效力，实现时必须遵守：

1. **加路登记不得在走本地库时静默失效。** 当启用模型恰好是 DINA + A-CDM 时，`hybrid_diagnosis.diagnose` 走 C ABI。若 `register_model` / `set_active_models` 使启用名单超出这两路，C 库仍计算其中仍启用的 DINA / A-CDM，额外模型在 Python 运行，再按现有 `_normalize_weights` 与混合规则合并；`model_predictions` 的键顺序须与现实现一致（先按当前启用顺序，再追加 `external_predictions` 的插入顺序），以便位置权重对齐。
2. **作答中的整题对象。** 若 `item` / `评分点` 的值是整题 `dict`，Python 包装必须保持现有 `find_item`「直接返回该 dict」的行为（例如仅在这次调用中加入临时条目），不能只靠标识在题库里查找以致找不到或改语义。
3. **评分与数值。** 官方评分点以 `/workspace/geothink/geothink_phase1/scoring.py` 现行正则为准，不得另写一套更宽或更窄的匹配。DINA / A-CDM 公式、缺省 `s=0.10` / `g=0.20`、等先验与更新顺序须与现有 Python 一致。Q 列表的长度与缺失处理也须与 `item_q_vector` 一致。
4. **库加载。** 找不到 `libgeothink.so` 必须明确报错，不得静默改语义。只有显式 `GEOTHINK_NATIVE=0` 才允许回退到树内 Python 参考实现。默认验收路径必须实际加载本地库。在 `/workspace/geothink` 编出 `native/build/libgeothink.so`。不在用户的 Mac 上改文件，不索要密钥。
5. **冻结项。** 不改提示词、协议、活设计、v1 对外字段、黄金用例 1–13、线上等权 DINA + A-CDM 策略，也不把 `identifiable_evidence` / `confirmed_gaps` 写入 `diagnose()` 返回。`select_action`、`collect_scorable`、`classify_attempt` 仍留 Python。验收以现有 `pytest` 经同名 Python 接口为准（当前全部收集用例均须通过）。
