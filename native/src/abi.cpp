#include "geothink/geothink.h"
#include "internal.hpp"

#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

namespace {

const char *kVersion = "1.0.0";

void free_string_list(char **arr, size_t n) {
    if (!arr) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        std::free(arr[i]);
    }
    std::free(arr);
}

}  /* namespace */

extern "C" {

const char *geothink_version(void) { return kVersion; }

const char *geothink_strerror(int err) {
    switch (err) {
        case GEOTHINK_OK:
            return "OK";
        case GEOTHINK_ERR_INVALID_ARG:
            return "invalid argument";
        case GEOTHINK_ERR_ITEM_NOT_FOUND:
            return "item not found";
        case GEOTHINK_ERR_TOO_FEW_MODELS:
            return "too few models to mix";
        case GEOTHINK_ERR_WEIGHTS:
            return "invalid weights";
        case GEOTHINK_ERR_NO_MEMORY:
            return "out of memory";
        case GEOTHINK_ERR_TOO_MANY_SKILLS:
            return "too many skills";
        case GEOTHINK_ERR_INTERNAL:
            return "internal error";
        default:
            return "unknown error";
    }
}

void geothink_string_free(char *s) { std::free(s); }

void geothink_diagnose_out_free(GeothinkDiagnoseOut *out) {
    if (!out) {
        return;
    }
    if (out->model_predictions) {
        for (size_t i = 0; i < out->n_model_predictions; ++i) {
            std::free(out->model_predictions[i].key);
        }
        std::free(out->model_predictions);
    }
    if (out->skill_estimates) {
        for (size_t i = 0; i < out->n_skill_estimates; ++i) {
            std::free(out->skill_estimates[i].key);
        }
        std::free(out->skill_estimates);
    }
    if (out->evidence_counts) {
        for (size_t i = 0; i < out->n_evidence_counts; ++i) {
            std::free(out->evidence_counts[i].key);
        }
        std::free(out->evidence_counts);
    }
    std::free(out);
}

void geothink_ident_out_free(GeothinkIdentOut *out) {
    if (!out) {
        return;
    }
    if (out->skills) {
        for (size_t i = 0; i < out->n_skills; ++i) {
            std::free(out->skills[i].skill);
            free_string_list(out->skills[i].item_ids, out->skills[i].n_item_ids);
            free_string_list(out->skills[i].event_ids, out->skills[i].n_event_ids);
        }
        std::free(out->skills);
    }
    std::free(out);
}

void geothink_gaps_out_free(GeothinkGapsOut *out) {
    if (!out) {
        return;
    }
    if (out->skills) {
        for (size_t i = 0; i < out->n_skills; ++i) {
            std::free(out->skills[i]);
        }
        std::free(out->skills);
    }
    std::free(out);
}

int geothink_diagnose(const GeothinkDiagnoseIn *in, GeothinkDiagnoseOut **out, char *errbuf,
                      size_t errbuf_n) {
    try {
        return geothink::run_diagnose(in, out, errbuf, errbuf_n);
    } catch (const std::bad_alloc &) {
        geothink::set_err(errbuf, errbuf_n, "out of memory");
        if (out) {
            *out = nullptr;
        }
        return GEOTHINK_ERR_NO_MEMORY;
    } catch (...) {
        geothink::set_err(errbuf, errbuf_n, "internal error");
        if (out) {
            *out = nullptr;
        }
        return GEOTHINK_ERR_INTERNAL;
    }
}

int geothink_normalize_probe_id(const char *item_id, char **out_id, char *errbuf,
                                size_t errbuf_n) {
    if (!out_id) {
        geothink::set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    *out_id = nullptr;
    try {
        const std::string norm = geothink::normalize_probe_id_str(item_id);
        *out_id = geothink::dup_string(norm);
        if (!*out_id) {
            geothink::set_err(errbuf, errbuf_n, "out of memory");
            return GEOTHINK_ERR_NO_MEMORY;
        }
        return GEOTHINK_OK;
    } catch (const std::bad_alloc &) {
        geothink::set_err(errbuf, errbuf_n, "out of memory");
        return GEOTHINK_ERR_NO_MEMORY;
    } catch (...) {
        geothink::set_err(errbuf, errbuf_n, "internal error");
        return GEOTHINK_ERR_INTERNAL;
    }
}

int geothink_score_official_item(const char *item_id, const char *text_utf8, int32_t *out_score,
                                 char *errbuf, size_t errbuf_n) {
    if (!out_score) {
        geothink::set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    try {
        const std::string ident = geothink::normalize_probe_id_str(item_id);
        *out_score = geothink::score_official_item_impl(ident, text_utf8 ? text_utf8 : "");
        return GEOTHINK_OK;
    } catch (...) {
        geothink::set_err(errbuf, errbuf_n, "internal error");
        *out_score = GEOTHINK_SCORE_INDETERMINATE;
        return GEOTHINK_ERR_INTERNAL;
    }
}

int geothink_assemble_identifiable_evidence(const char **skills, size_t n_skills,
                                            const GeothinkItem *items, size_t n_items,
                                            const GeothinkAnswer *answers, size_t n_answers,
                                            GeothinkIdentOut **out, char *errbuf,
                                            size_t errbuf_n) {
    try {
        return geothink::run_assemble_identifiable(skills, n_skills, items, n_items, answers,
                                                   n_answers, out, errbuf, errbuf_n);
    } catch (const std::bad_alloc &) {
        geothink::set_err(errbuf, errbuf_n, "out of memory");
        if (out) {
            *out = nullptr;
        }
        return GEOTHINK_ERR_NO_MEMORY;
    } catch (...) {
        geothink::set_err(errbuf, errbuf_n, "internal error");
        if (out) {
            *out = nullptr;
        }
        return GEOTHINK_ERR_INTERNAL;
    }
}

int geothink_assemble_confirmed_gaps(const GeothinkIdentOut *identifiable, GeothinkGapsOut **out,
                                     char *errbuf, size_t errbuf_n) {
    try {
        return geothink::run_assemble_gaps(identifiable, out, errbuf, errbuf_n);
    } catch (const std::bad_alloc &) {
        geothink::set_err(errbuf, errbuf_n, "out of memory");
        if (out) {
            *out = nullptr;
        }
        return GEOTHINK_ERR_NO_MEMORY;
    } catch (...) {
        geothink::set_err(errbuf, errbuf_n, "internal error");
        if (out) {
            *out = nullptr;
        }
        return GEOTHINK_ERR_INTERNAL;
    }
}

}  /* extern "C" */
