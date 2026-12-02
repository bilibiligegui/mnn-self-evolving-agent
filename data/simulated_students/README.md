# GeoThink 模拟学生对话数据（修改 v2 试用）

**这是模拟数据，不是真实学生。** 所有记录和元数据均标明 `simulated=true`。学生编号为 `student_01` 这类标识，不含真实姓名或其他可识别信息。

- 生成日期：2026-12-02（Asia/Shanghai）
- 用途：供 GeoThink 修改 v2「交互式认知诊断」后续试用与夹具编写：在黄金题上覆盖主要对话情形。只是一小组成套模拟对话，不是题库，也不是验收金标准。

## 禁止用途

- 不得用于比较混合器优劣，也不得用于模型排名或模型对比。
- 不得用于声称教学效果、推荐效果或学习路径已经验证或验收。
- 不得当作真实学生数据或真实测评结果。
- 本批未使用 Junyi、DataShop 或其他需登录/受限的真实数据集，也未做爬取。

## 黄金题、技能与评分点

题目（`item_id`：`golden_ade_area_175`）：△ABC 的面积为 175，D 在 AB 上，E 在 AC 上，AD:DB＝2:3，AE:EC＝3:4，求 △ADE 的面积。

- K1：分段比转整边比（例如 2:3 → 2/5，3:4 → 3/7）
- K2：同高时面积比等于底边比
- 先修关系：先 K1，再 K2

评分点名称与协议一致：S1、S1′、S2、S2′、C1。S1 / S1′ 只考 K1，S2 / S2′ 只考 K2，C1 同时需要两技能。正确关系与判分标准见 `manifest.json` 的 `item` 字段（写给夹具作者，不要当作学生可见讲解稿）。

## 学生与情形覆盖

共 10 名模拟学生、22 条学生轮次。必覆盖情形均已出现；`student_03` 同时覆盖「S1 答对且 K2 尚未诊断」，`student_10` 为附加的 S1′ 错答。

| student_id | 轮数 | 主要情形 | scenario_tag |
|---|---:|---|---|
| student_01 | 2 | 证据不足时说「不会」 | `insufficient_evidence_wont` |
| student_02 | 2 | K1 答错（AD/AB 写成 2/3） | `k1_error_s1` |
| student_03 | 2 | K1 答对后问「下一步呢？」；S1 正确且 K2 未诊断 | `k1_correct_asks_next` |
| student_04 | 2 | 详解后说「我懂了」（原因码：详解后声称懂了） | `post_solution_claimed_understood` |
| student_05 | 2 | 详解后复述 2/5（原因码：复述） | `post_solution_restatement` |
| student_06 | 3 | 已确认只要提示，然后继续探索 | `hints_only_then_explore` |
| student_07 | 3 | 连续两轮诊断追问后仍无线索 | `two_probes_still_no_evidence` |
| student_08 | 2 | 已提示同高法则后再说出 2/5（原因码：已提示） | `hinted_same_height_then_ratio` |
| student_09 | 2 | 只有综合步骤答错：把 2/5 绑成 ADE 与 ABC | `c1_wrong_binding` |
| student_10 | 2 | S1′ 答错（AE/AC 写成 3/4） | `s1p_error_ae_ac` |

## 文件

- `README.md`：本说明
- `manifest.json`：数据集级元数据（含 `simulated=true`、禁止用途、技能与评分点、覆盖表、字段说明）
- `conversations.jsonl`：一行一条**学生**轮次记录
- `conversations.json`：完整对话（含教师上下文，便于阅读）

`conversations.json` 里的教师话语只为提供上下文，**不是**修改 v2 的金标准回复，也不改、不替代用例 1–13。

## 学生轮次字段

每条学生记录至少包含：`simulated`、`student_id`、`turn`、`student_utterance`、`scoring_point`、`scenario_tag`。

同时提供：`item_id`、`skill_focus`（K1 / K2 / both / none）、`diagnosable`、`exclusion_reason`（`详解后声称懂了` / `复述` / `已提示` 或空字符串）、`prior_tutor_utterance`、`notes`（仅供夹具作者）、`attempt_correct`、`is_key_turn`。

完整字段说明见 `manifest.json` 的 `schema`。评分点写法优先使用 Unicode 撇号：`S1′`、`S2′`（可用 ASCII `S1'`、`S2'` 作为别名）。

## 使用提醒

- 学生原话为中学生口吻的中文短句，不含「未掌握故推此题」、模型名、概率或内部字段名。
- 详解后的「我懂了」或复述、以及已提示后再说出的 2/5，均不可作为掌握证据。
- 只有 C1 答错时，不能识别是哪一个技能的缺口。
- 连续两次诊断追问后仍无线索，第三次不应再追问，也不得把证据为 0 写成未掌握。
