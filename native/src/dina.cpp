#include "internal.hpp"

namespace geothink {

std::vector<std::vector<int32_t>> skill_profiles(size_t n) {
    const size_t nprof = static_cast<size_t>(1u) << n;
    std::vector<std::vector<int32_t>> out(nprof, std::vector<int32_t>(n, 0));
    for (size_t i = 0; i < nprof; ++i) {
        for (size_t k = 0; k < n; ++k) {
            /* itertools.product: last index varies fastest */
            const size_t shift = n - 1 - k;
            out[i][k] = static_cast<int32_t>((i >> shift) & 1u);
        }
    }
    return out;
}

double dina_success_prob(const std::vector<int32_t> &profile, const std::vector<int32_t> &q,
                         double s, double g) {
    std::vector<size_t> required;
    const size_t n = q.size();
    for (size_t i = 0; i < n; ++i) {
        if (q[i]) {
            required.push_back(i);
        }
    }
    if (required.empty()) {
        return 1.0 - s;
    }
    bool all_mastered = true;
    for (size_t idx : required) {
        if (idx >= profile.size() || profile[idx] != 1) {
            all_mastered = false;
            break;
        }
    }
    return all_mastered ? (1.0 - s) : g;
}

static int update_generic(
    const char *const *skills, size_t n_skills, const GeothinkItem *items, size_t n_items,
    const GeothinkAnswer *answers, size_t n_answers, std::vector<double> *weights_out,
    char *errbuf, size_t errbuf_n, bool acdm) {
    if (!weights_out) {
        set_err(errbuf, errbuf_n, "invalid argument");
        return GEOTHINK_ERR_INVALID_ARG;
    }
    if (n_skills > GEOTHINK_MAX_SKILLS) {
        set_err(errbuf, errbuf_n, "too many skills");
        return GEOTHINK_ERR_TOO_MANY_SKILLS;
    }
    const size_t nprof = static_cast<size_t>(1u) << n_skills;
    std::vector<double> weights(nprof, 1.0 / static_cast<double>(nprof));
    const auto profiles = skill_profiles(n_skills);
    for (size_t a = 0; a < n_answers; ++a) {
        const GeothinkItem *item = nullptr;
        const int rc = find_item(items, n_items, answer_ident(&answers[a]), &item, errbuf,
                                 errbuf_n);
        if (rc != GEOTHINK_OK) {
            return rc;
        }
        const auto q = item_q_vector(item, skills, n_skills);
        const auto sg = item_slip_guess(item);
        const double s = sg.first;
        const double g = sg.second;
        const std::vector<double> shares = acdm ? item_shares(item, q) : std::vector<double>{};
        const bool correct = answer_correct(&answers[a]);
        std::vector<double> updated(nprof, 0.0);
        double total = 0.0;
        for (size_t p = 0; p < nprof; ++p) {
            const double p_correct =
                acdm ? acdm_success_prob(profiles[p], q, s, g, shares.empty() ? nullptr : &shares)
                     : dina_success_prob(profiles[p], q, s, g);
            const double val = weights[p] * (correct ? p_correct : (1.0 - p_correct));
            updated[p] = val;
            total += val;
        }
        if (total <= 0.0) {
            const double u = 1.0 / static_cast<double>(nprof);
            weights.assign(nprof, u);
        } else {
            for (size_t p = 0; p < nprof; ++p) {
                weights[p] = updated[p] / total;
            }
        }
    }
    *weights_out = std::move(weights);
    return GEOTHINK_OK;
}

int update_dina(const char *const *skills, size_t n_skills, const GeothinkItem *items,
                size_t n_items, const GeothinkAnswer *answers, size_t n_answers,
                std::vector<double> *weights_out, char *errbuf, size_t errbuf_n) {
    return update_generic(skills, n_skills, items, n_items, answers, n_answers, weights_out,
                          errbuf, errbuf_n, false);
}

int update_acdm(const char *const *skills, size_t n_skills, const GeothinkItem *items,
                size_t n_items, const GeothinkAnswer *answers, size_t n_answers,
                std::vector<double> *weights_out, char *errbuf, size_t errbuf_n) {
    return update_generic(skills, n_skills, items, n_items, answers, n_answers, weights_out,
                          errbuf, errbuf_n, true);
}

double predict_dina(const std::vector<double> &weights, const GeothinkItem *item,
                    const char *const *skills, size_t n_skills) {
    const auto q = item_q_vector(item, skills, n_skills);
    const auto sg = item_slip_guess(item);
    const auto profiles = skill_profiles(n_skills);
    double acc = 0.0;
    for (size_t p = 0; p < weights.size() && p < profiles.size(); ++p) {
        acc += weights[p] * dina_success_prob(profiles[p], q, sg.first, sg.second);
    }
    return acc;
}

std::vector<double> skill_estimates_from_weights(size_t n_skills,
                                                 const std::vector<double> &weights) {
    const auto profiles = skill_profiles(n_skills);
    std::vector<double> estimates(n_skills, 0.0);
    for (size_t k = 0; k < n_skills; ++k) {
        double acc = 0.0;
        for (size_t p = 0; p < weights.size() && p < profiles.size(); ++p) {
            if (profiles[p][k] == 1) {
                acc += weights[p];
            }
        }
        estimates[k] = acc;
    }
    return estimates;
}

}  /* namespace geothink */
