#include "internal.hpp"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace geothink {

int evidence_counts(const char *const *skills, size_t n_skills, const GeothinkItem *items,
                    size_t n_items, const GeothinkAnswer *answers, size_t n_answers,
                    std::vector<int32_t> *counts, char *errbuf, size_t errbuf_n) {
    if (!counts) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    counts->assign(n_skills, 0);
    for (size_t a = 0; a < n_answers; ++a) {
        const GeothinkItem *item = nullptr;
        const int rc =
            find_item(items, n_items, answer_ident(&answers[a]), &item, errbuf, errbuf_n);
        if (rc != GEOTHINK_OK) {
            return rc;
        }
        const auto q = item_q_vector(item, skills, n_skills);
        for (size_t i = 0; i < n_skills && i < q.size(); ++i) {
            if (q[i]) {
                (*counts)[i] += 1;
            }
        }
    }
    return GEOTHINK_OK;
}

int normalize_weights(size_t n_names, const double *weights, size_t n_weights,
                      std::vector<double> *out, char *errbuf, size_t errbuf_n) {
    if (!out) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    if (n_names < 2) {
        set_err(errbuf, errbuf_n, "混合诊断至少需要两路模型，不允许只传一路");
        return GEOTHINK_ERR_WEIGHTS;
    }
    if (!weights || n_weights == 0) {
        out->assign(n_names, 1.0);
        return GEOTHINK_OK;
    }
    if (n_weights < 2) {
        set_err(errbuf, errbuf_n, "weights 不允许只传一路；至少需要两个非负权重");
        return GEOTHINK_ERR_WEIGHTS;
    }
    std::vector<double> values;
    values.reserve(n_names);
    for (size_t i = 0; i < n_weights && i < n_names; ++i) {
        const double v = weights[i];
        values.push_back(v < 0.0 ? 0.0 : v);
    }
    while (values.size() < n_names) {
        values.push_back(0.0);
    }
    int nonzero = 0;
    double total = 0.0;
    for (double v : values) {
        if (v > 0.0) {
            ++nonzero;
        }
        total += v;
    }
    if (nonzero < 2) {
        set_err(errbuf, errbuf_n, "weights 必须让至少两路模型获得正权重，不允许实际只混合一路");
        return GEOTHINK_ERR_WEIGHTS;
    }
    if (total <= 0.0) {
        set_err(errbuf, errbuf_n, "weights 的和必须为正");
        return GEOTHINK_ERR_WEIGHTS;
    }
    *out = std::move(values);
    return GEOTHINK_OK;
}

static void free_kvf64(GeothinkKvF64Owned *arr, size_t n) {
    if (!arr) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        std::free(arr[i].key);
    }
    std::free(arr);
}

static void free_kvi32(GeothinkKvI32 *arr, size_t n) {
    if (!arr) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        std::free(arr[i].key);
    }
    std::free(arr);
}

int run_diagnose(const GeothinkDiagnoseIn *in, GeothinkDiagnoseOut **out, char *errbuf,
                 size_t errbuf_n) {
    if (!in || !out) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (in->n_skills > GEOTHINK_MAX_SKILLS) {
        set_err(errbuf, errbuf_n, "too many skills");
        return GEOTHINK_ERR_TOO_MANY_SKILLS;
    }
    if ((in->n_skills > 0 && !in->skills) || (in->n_items > 0 && !in->items) ||
        (in->n_answers > 0 && !in->answers)) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }

    std::vector<double> dina_w;
    int rc = update_dina(in->skills, in->n_skills, in->items, in->n_items, in->answers,
                         in->n_answers, &dina_w, errbuf, errbuf_n);
    if (rc != GEOTHINK_OK) {
        return rc;
    }
    std::vector<double> acdm_w;
    rc = update_acdm(in->skills, in->n_skills, in->items, in->n_items, in->answers,
                     in->n_answers, &acdm_w, errbuf, errbuf_n);
    if (rc != GEOTHINK_OK) {
        return rc;
    }

    const bool has_target = !cstr_empty(in->target);
    double dina_pred = 0.0;
    double acdm_pred = 0.0;
    if (has_target) {
        const GeothinkItem *target_item = nullptr;
        rc = find_item(in->items, in->n_items, in->target, &target_item, errbuf, errbuf_n);
        if (rc != GEOTHINK_OK) {
            return rc;
        }
        dina_pred = predict_dina(dina_w, target_item, in->skills, in->n_skills);
        acdm_pred = predict_acdm(acdm_w, target_item, in->skills, in->n_skills);
    }

    std::vector<std::pair<std::string, double>> preds;
    if (has_target) {
        preds.emplace_back("DINA", dina_pred);
        preds.emplace_back("A-CDM", acdm_pred);
        if (in->external_predictions && in->n_external_predictions > 0) {
            for (size_t i = 0; i < in->n_external_predictions; ++i) {
                const GeothinkKvF64 *kv = &in->external_predictions[i];
                if (!kv->key) {
                    continue;
                }
                preds.emplace_back(kv->key, kv->value);
            }
        }
        if (preds.size() < 2) {
            set_err(errbuf, errbuf_n, "目标题上可用的分项预测少于两路，无法混合");
            return GEOTHINK_ERR_TOO_FEW_MODELS;
        }
    }

    std::vector<double> mix_w;
    double mixed = 0.0;
    int32_t has_mixed = 0;
    if (has_target) {
        rc = normalize_weights(preds.size(), in->weights, in->n_weights, &mix_w, errbuf,
                               errbuf_n);
        if (rc != GEOTHINK_OK) {
            return rc;
        }
        double total = 0.0;
        for (double w : mix_w) {
            total += w;
        }
        mixed = 0.0;
        for (size_t i = 0; i < preds.size(); ++i) {
            mixed += mix_w[i] * preds[i].second;
        }
        mixed /= total;
        has_mixed = 1;
    }

    const auto estimates = skill_estimates_from_weights(in->n_skills, dina_w);
    std::vector<int32_t> ev;
    rc = evidence_counts(in->skills, in->n_skills, in->items, in->n_items, in->answers,
                         in->n_answers, &ev, errbuf, errbuf_n);
    if (rc != GEOTHINK_OK) {
        return rc;
    }

    auto *result = static_cast<GeothinkDiagnoseOut *>(std::calloc(1, sizeof(GeothinkDiagnoseOut)));
    if (!result) {
        set_err(errbuf, errbuf_n, "out of memory");
        return GEOTHINK_ERR_NO_MEMORY;
    }
    result->has_mixed_prediction = has_mixed;
    result->mixed_prediction = mixed;

    if (!preds.empty()) {
        auto *arr = static_cast<GeothinkKvF64Owned *>(
            std::calloc(preds.size(), sizeof(GeothinkKvF64Owned)));
        if (!arr) {
            std::free(result);
            set_err(errbuf, errbuf_n, "out of memory");
            return GEOTHINK_ERR_NO_MEMORY;
        }
        for (size_t i = 0; i < preds.size(); ++i) {
            arr[i].key = dup_string(preds[i].first);
            arr[i].value = preds[i].second;
            if (!arr[i].key) {
                free_kvf64(arr, i);
                std::free(result);
                set_err(errbuf, errbuf_n, "out of memory");
                return GEOTHINK_ERR_NO_MEMORY;
            }
        }
        result->model_predictions = arr;
        result->n_model_predictions = preds.size();
    }

    if (in->n_skills > 0) {
        auto *arr = static_cast<GeothinkKvF64Owned *>(
            std::calloc(in->n_skills, sizeof(GeothinkKvF64Owned)));
        if (!arr) {
            free_kvf64(result->model_predictions, result->n_model_predictions);
            std::free(result);
            set_err(errbuf, errbuf_n, "out of memory");
            return GEOTHINK_ERR_NO_MEMORY;
        }
        for (size_t i = 0; i < in->n_skills; ++i) {
            arr[i].key = dup_utf8(in->skills[i] ? in->skills[i] : "");
            arr[i].value = i < estimates.size() ? estimates[i] : 0.0;
            if (!arr[i].key) {
                free_kvf64(arr, i);
                free_kvf64(result->model_predictions, result->n_model_predictions);
                std::free(result);
                set_err(errbuf, errbuf_n, "out of memory");
                return GEOTHINK_ERR_NO_MEMORY;
            }
        }
        result->skill_estimates = arr;
        result->n_skill_estimates = in->n_skills;
    }

    if (in->n_skills > 0) {
        auto *arr =
            static_cast<GeothinkKvI32 *>(std::calloc(in->n_skills, sizeof(GeothinkKvI32)));
        if (!arr) {
            free_kvf64(result->skill_estimates, result->n_skill_estimates);
            free_kvf64(result->model_predictions, result->n_model_predictions);
            std::free(result);
            set_err(errbuf, errbuf_n, "out of memory");
            return GEOTHINK_ERR_NO_MEMORY;
        }
        for (size_t i = 0; i < in->n_skills; ++i) {
            arr[i].key = dup_utf8(in->skills[i] ? in->skills[i] : "");
            arr[i].value = i < ev.size() ? ev[i] : 0;
            if (!arr[i].key) {
                free_kvi32(arr, i);
                free_kvf64(result->skill_estimates, result->n_skill_estimates);
                free_kvf64(result->model_predictions, result->n_model_predictions);
                std::free(result);
                set_err(errbuf, errbuf_n, "out of memory");
                return GEOTHINK_ERR_NO_MEMORY;
            }
        }
        result->evidence_counts = arr;
        result->n_evidence_counts = in->n_skills;
    }

    *out = result;
    return GEOTHINK_OK;
}

}  /* namespace geothink */
