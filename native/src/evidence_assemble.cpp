#include "internal.hpp"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace geothink {

namespace {

struct SkillAcc {
    std::string skill;
    int32_t has_identifiable = 0;
    int32_t correct = -1; /* None */
    std::vector<std::string> item_ids;
    std::vector<std::string> event_ids;
};

void mark(SkillAcc &info, const GeothinkAnswer *event, const std::string &item_id) {
    info.has_identifiable = 1;
    if (!item_id.empty()) {
        bool seen = false;
        for (const auto &x : info.item_ids) {
            if (x == item_id) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            info.item_ids.push_back(item_id);
        }
    }
    /* ev = str(event.get("event_id") or "") */
    std::string ev;
    if (event && event->event_id && event->event_id[0] != '\0') {
        ev = event->event_id;
    }
    if (!ev.empty()) {
        bool seen = false;
        for (const auto &x : info.event_ids) {
            if (x == ev) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            info.event_ids.push_back(ev);
        }
    }
    /* assemble uses event.get("correct") only; missing => falsy => False */
    const bool is_correct = event && event->has_correct && event->correct;
    if (is_correct) {
        if (info.correct != 0) {
            info.correct = 1;
        }
    } else {
        info.correct = 0;
    }
}

void free_string_list(char **arr, size_t n) {
    if (!arr) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        std::free(arr[i]);
    }
    std::free(arr);
}

char **dup_string_list(const std::vector<std::string> &xs) {
    if (xs.empty()) {
        return nullptr;
    }
    auto *arr = static_cast<char **>(std::calloc(xs.size(), sizeof(char *)));
    if (!arr) {
        return nullptr;
    }
    for (size_t i = 0; i < xs.size(); ++i) {
        arr[i] = dup_string(xs[i]);
        if (!arr[i]) {
            free_string_list(arr, i);
            return nullptr;
        }
    }
    return arr;
}

}  /* namespace */

int run_assemble_identifiable(const char *const *skills, size_t n_skills,
                              const GeothinkItem *items, size_t n_items,
                              const GeothinkAnswer *answers, size_t n_answers,
                              GeothinkIdentOut **out, char *errbuf, size_t errbuf_n) {
    if (!out) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (n_skills > 0 && !skills) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }

    std::vector<SkillAcc> result(n_skills);
    for (size_t i = 0; i < n_skills; ++i) {
        result[i].skill = skills[i] ? skills[i] : "";
    }

    struct Comp {
        const GeothinkAnswer *event;
        std::vector<size_t> required;
        std::string item_id;
    };
    std::vector<Comp> composites;

    for (size_t a = 0; a < n_answers; ++a) {
        const GeothinkItem *item = nullptr;
        const int rc =
            find_item(items, n_items, answer_ident(&answers[a]), &item, errbuf, errbuf_n);
        if (rc == GEOTHINK_ERR_ITEM_NOT_FOUND) {
            continue;
        }
        if (rc != GEOTHINK_OK) {
            return rc;
        }
        const auto q = item_q_vector(item, skills, n_skills);
        std::vector<size_t> required;
        for (size_t i = 0; i < n_skills && i < q.size(); ++i) {
            if (q[i]) {
                required.push_back(i);
            }
        }
        std::string item_id;
        if (answers[a].item_id && answers[a].item_id[0] != '\0') {
            item_id = answers[a].item_id;
        } else if (item->id && item->id[0] != '\0') {
            item_id = item->id;
        }
        if (required.size() == 1) {
            mark(result[required[0]], &answers[a], item_id);
        } else if (required.size() >= 2) {
            composites.push_back(Comp{&answers[a], std::move(required), std::move(item_id)});
        }
    }

    for (const auto &comp : composites) {
        std::vector<size_t> unresolved;
        bool blocked = false;
        for (size_t idx : comp.required) {
            SkillAcc &info = result[idx];
            if (info.has_identifiable && info.correct == 1) {
                continue;
            }
            if (info.has_identifiable && info.correct == 0) {
                blocked = true;
                continue;
            }
            unresolved.push_back(idx);
        }
        if (!blocked && unresolved.size() == 1) {
            mark(result[unresolved[0]], comp.event, comp.item_id);
        }
    }

    auto *ident = static_cast<GeothinkIdentOut *>(std::calloc(1, sizeof(GeothinkIdentOut)));
    if (!ident) {
        set_err(errbuf, errbuf_n, "out of memory");
        return GEOTHINK_ERR_NO_MEMORY;
    }
    if (n_skills > 0) {
        auto *arr =
            static_cast<GeothinkIdentSkill *>(std::calloc(n_skills, sizeof(GeothinkIdentSkill)));
        if (!arr) {
            std::free(ident);
            set_err(errbuf, errbuf_n, "out of memory");
            return GEOTHINK_ERR_NO_MEMORY;
        }
        for (size_t i = 0; i < n_skills; ++i) {
            arr[i].skill = dup_string(result[i].skill);
            arr[i].has_identifiable = result[i].has_identifiable;
            arr[i].correct = result[i].correct;
            arr[i].n_item_ids = result[i].item_ids.size();
            arr[i].item_ids = dup_string_list(result[i].item_ids);
            arr[i].n_event_ids = result[i].event_ids.size();
            arr[i].event_ids = dup_string_list(result[i].event_ids);
            if (!arr[i].skill || (arr[i].n_item_ids > 0 && !arr[i].item_ids) ||
                (arr[i].n_event_ids > 0 && !arr[i].event_ids)) {
                /* partial; free already-written + current */
                for (size_t j = 0; j <= i; ++j) {
                    std::free(arr[j].skill);
                    free_string_list(arr[j].item_ids, arr[j].n_item_ids);
                    free_string_list(arr[j].event_ids, arr[j].n_event_ids);
                }
                std::free(arr);
                std::free(ident);
                set_err(errbuf, errbuf_n, "out of memory");
                return GEOTHINK_ERR_NO_MEMORY;
            }
        }
        ident->skills = arr;
        ident->n_skills = n_skills;
    }
    *out = ident;
    return GEOTHINK_OK;
}

int run_assemble_gaps(const GeothinkIdentOut *identifiable, GeothinkGapsOut **out, char *errbuf,
                      size_t errbuf_n) {
    if (!out) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    *out = nullptr;
    std::vector<std::string> gaps;
    if (identifiable && identifiable->skills) {
        for (size_t i = 0; i < identifiable->n_skills; ++i) {
            const GeothinkIdentSkill *info = &identifiable->skills[i];
            if (info->has_identifiable && info->correct == 0) {
                gaps.push_back(info->skill ? info->skill : "");
            }
        }
    }
    auto *go = static_cast<GeothinkGapsOut *>(std::calloc(1, sizeof(GeothinkGapsOut)));
    if (!go) {
        set_err(errbuf, errbuf_n, "out of memory");
        return GEOTHINK_ERR_NO_MEMORY;
    }
    if (!gaps.empty()) {
        auto *arr = static_cast<char **>(std::calloc(gaps.size(), sizeof(char *)));
        if (!arr) {
            std::free(go);
            set_err(errbuf, errbuf_n, "out of memory");
            return GEOTHINK_ERR_NO_MEMORY;
        }
        for (size_t i = 0; i < gaps.size(); ++i) {
            arr[i] = dup_string(gaps[i]);
            if (!arr[i]) {
                for (size_t j = 0; j < i; ++j) {
                    std::free(arr[j]);
                }
                std::free(arr);
                std::free(go);
                set_err(errbuf, errbuf_n, "out of memory");
                return GEOTHINK_ERR_NO_MEMORY;
            }
        }
        go->skills = arr;
        go->n_skills = gaps.size();
    }
    *out = go;
    return GEOTHINK_OK;
}

}  /* namespace geothink */
