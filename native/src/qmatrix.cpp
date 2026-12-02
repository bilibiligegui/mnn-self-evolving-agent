#include "internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace geothink {

void set_err(char *errbuf, size_t errbuf_n, const char *msg) {
    if (!errbuf || errbuf_n == 0) {
        return;
    }
    if (!msg) {
        errbuf[0] = '\0';
        return;
    }
    std::snprintf(errbuf, errbuf_n, "%s", msg);
}

char *dup_utf8(const char *s) {
    if (!s) {
        s = "";
    }
    const size_t n = std::strlen(s);
    char *out = static_cast<char *>(std::malloc(n + 1));
    if (!out) {
        return nullptr;
    }
    std::memcpy(out, s, n + 1);
    return out;
}

char *dup_string(const std::string &s) { return dup_utf8(s.c_str()); }

bool cstr_eq(const char *a, const char *b) {
    if (a == b) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    return std::strcmp(a, b) == 0;
}

bool cstr_empty(const char *s) { return !s || s[0] == '\0'; }

const char *answer_ident(const GeothinkAnswer *ans) {
    if (!ans) {
        return nullptr;
    }
    return ans->item_id;
}

int find_item(const GeothinkItem *items, size_t n_items, const char *ident,
              const GeothinkItem **found, char *errbuf, size_t errbuf_n) {
    if (!found) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    *found = nullptr;
    if (!items && n_items > 0) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < n_items; ++i) {
        const GeothinkItem *item = &items[i];
        if (cstr_eq(item->id, ident) || cstr_eq(item->item_id, ident) ||
            cstr_eq(item->label, ident)) {
            *found = item;
            return GEOTHINK_OK;
        }
    }
    std::string msg = "找不到评分点：";
    if (!ident) {
        msg += "None";
    } else {
        msg.push_back('\'');
        msg += ident;
        msg.push_back('\'');
    }
    set_err(errbuf, errbuf_n, msg.c_str());
    return GEOTHINK_ERR_ITEM_NOT_FOUND;
}

static int32_t q_from_dict(const GeothinkItem *item, const char *skill) {
    if (!item->q_keys || !item->q_vals || !skill) {
        return 0;
    }
    for (size_t i = 0; i < item->n_q_pairs; ++i) {
        if (cstr_eq(item->q_keys[i], skill)) {
            return item->q_vals[i] ? 1 : 0;
        }
    }
    if (!item->q_from_capital_q) {
        /* prefix fallback: skill.split("_", 1)[0] */
        const char *us = std::strchr(skill, '_');
        if (us && us != skill) {
            const std::string prefix(skill, us);
            for (size_t i = 0; i < item->n_q_pairs; ++i) {
                if (cstr_eq(item->q_keys[i], prefix.c_str())) {
                    return item->q_vals[i] ? 1 : 0;
                }
            }
        }
    }
    return 0;
}

std::vector<int32_t> item_q_vector(const GeothinkItem *item, const char *const *skills,
                                   size_t n_skills) {
    std::vector<int32_t> q(n_skills, 0);
    if (!item) {
        return q;
    }
    if (item->q) {
        /* ABI: dense array is aligned to n_skills (wrapper pads/truncates). */
        for (size_t i = 0; i < n_skills; ++i) {
            q[i] = item->q[i] ? 1 : 0;
        }
        return q;
    }
    if (item->q_keys && item->q_vals && item->n_q_pairs > 0) {
        for (size_t i = 0; i < n_skills; ++i) {
            q[i] = q_from_dict(item, skills ? skills[i] : nullptr);
        }
        return q;
    }
    return q;
}

std::pair<double, double> item_slip_guess(const GeothinkItem *item) {
    double s = GEOTHINK_DEFAULT_S;
    double g = GEOTHINK_DEFAULT_G;
    if (item && item->has_s) {
        s = item->s;
    }
    if (item && item->has_g) {
        g = item->g;
    }
    return {s, g};
}

bool answer_correct(const GeothinkAnswer *ans) {
    if (!ans) {
        return true;
    }
    if (ans->has_correct) {
        return ans->correct != 0;
    }
    if (ans->has_is_correct) {
        return ans->is_correct != 0;
    }
    return true;
}

std::vector<double> item_shares(const GeothinkItem *item, const std::vector<int32_t> &q) {
    std::vector<int32_t> required;
    for (size_t i = 0; i < q.size(); ++i) {
        if (q[i]) {
            required.push_back(static_cast<int32_t>(i));
        }
    }
    if (!item || !item->shares || item->n_shares == 0 || required.empty()) {
        return {};
    }
    if (item->n_shares != required.size()) {
        return {};
    }
    std::vector<double> values(item->n_shares);
    double total = 0.0;
    for (size_t i = 0; i < item->n_shares; ++i) {
        values[i] = item->shares[i];
        total += values[i];
    }
    if (total <= 0.0) {
        return {};
    }
    for (double &v : values) {
        v /= total;
    }
    return values;
}

}  /* namespace geothink */
