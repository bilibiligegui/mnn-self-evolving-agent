#ifndef GEOTHINK_H
#define GEOTHINK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GEOTHINK_OK                  = 0,
    GEOTHINK_ERR_INVALID_ARG     = 1,
    GEOTHINK_ERR_ITEM_NOT_FOUND  = 2,
    GEOTHINK_ERR_TOO_FEW_MODELS  = 3,
    GEOTHINK_ERR_WEIGHTS         = 4,
    GEOTHINK_ERR_NO_MEMORY       = 5,
    GEOTHINK_ERR_TOO_MANY_SKILLS = 6,
    GEOTHINK_ERR_INTERNAL        = 7
};

#define GEOTHINK_DEFAULT_S 0.10
#define GEOTHINK_DEFAULT_G 0.20
#define GEOTHINK_MAX_SKILLS 16

enum {
    GEOTHINK_SCORE_INDETERMINATE = -1,
    GEOTHINK_SCORE_INCORRECT     = 0,
    GEOTHINK_SCORE_CORRECT       = 1
};

typedef struct GeothinkItem {
    const char *id;
    const char *item_id;
    const char *label;
    const int32_t *q;
    const char **q_keys;
    const int32_t *q_vals;
    size_t n_q_pairs;
    int32_t q_from_capital_q;
    int32_t has_s;
    double s;
    int32_t has_g;
    double g;
    const double *shares;
    size_t n_shares;
} GeothinkItem;

typedef struct GeothinkAnswer {
    const char *event_id;
    const char *item_id;
    const char *turn_id;
    int32_t has_correct;
    int32_t correct;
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
    const char *target;
    const double *weights;
    size_t n_weights;
    const GeothinkKvF64 *external_predictions;
    size_t n_external_predictions;
} GeothinkDiagnoseIn;

typedef struct GeothinkKvI32 {
    char *key;
    int32_t value;
} GeothinkKvI32;

typedef struct GeothinkKvF64Owned {
    char *key;
    double value;
} GeothinkKvF64Owned;

typedef struct GeothinkDiagnoseOut {
    int32_t has_mixed_prediction;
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
    int32_t correct;
    char **item_ids;
    size_t n_item_ids;
    char **event_ids;
    size_t n_event_ids;
} GeothinkIdentSkill;

typedef struct GeothinkIdentOut {
    GeothinkIdentSkill *skills;
    size_t n_skills;
} GeothinkIdentOut;

typedef struct GeothinkGapsOut {
    char **skills;
    size_t n_skills;
} GeothinkGapsOut;

const char *geothink_version(void);
const char *geothink_strerror(int err);

void geothink_diagnose_out_free(GeothinkDiagnoseOut *out);
void geothink_ident_out_free(GeothinkIdentOut *out);
void geothink_gaps_out_free(GeothinkGapsOut *out);

int geothink_diagnose(
    const GeothinkDiagnoseIn *in,
    GeothinkDiagnoseOut **out,
    char *errbuf,
    size_t errbuf_n
);

int geothink_normalize_probe_id(
    const char *item_id,
    char **out_id,
    char *errbuf,
    size_t errbuf_n
);
void geothink_string_free(char *s);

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

enum {
    GEOTHINK_TOOL_OK = 0,
    GEOTHINK_TOOL_UNKNOWN = 1,
    GEOTHINK_TOOL_MISSING = 2,
    GEOTHINK_TOOL_FORBIDDEN = 3
};

/* 在线路径：执行已注册 C++ 函数之前，校验工具名、必填参数和权限。 */
int geothink_validate_tool_call(
    const char *tool_name,
    const char *allowed_csv,
    const char *required_csv,
    const char *provided_csv,
    int32_t requires_confirmation,
    int32_t confirmed,
    char *errbuf,
    size_t errbuf_n
);

#ifdef __cplusplus
}
#endif

#endif /* GEOTHINK_H */
