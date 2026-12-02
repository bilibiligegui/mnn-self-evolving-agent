#include "internal.hpp"

namespace geothink {

double acdm_success_prob(const std::vector<int32_t> &profile, const std::vector<int32_t> &q,
                         double s, double g, const std::vector<double> *shares) {
    std::vector<size_t> required;
    for (size_t i = 0; i < q.size(); ++i) {
        if (q[i]) {
            required.push_back(i);
        }
    }
    if (required.empty()) {
        return 1.0 - s;
    }
    std::vector<double> sh;
    if (shares && shares->size() == required.size()) {
        sh = *shares;
    } else {
        sh.assign(required.size(), 1.0 / static_cast<double>(required.size()));
    }
    double mastered_share = 0.0;
    for (size_t req_index = 0; req_index < required.size(); ++req_index) {
        const size_t skill_index = required[req_index];
        if (skill_index < profile.size() && profile[skill_index] == 1) {
            mastered_share += sh[req_index];
        }
    }
    if (mastered_share < 0.0) {
        mastered_share = 0.0;
    }
    if (mastered_share > 1.0) {
        mastered_share = 1.0;
    }
    return g + (1.0 - s - g) * mastered_share;
}

double predict_acdm(const std::vector<double> &weights, const GeothinkItem *item,
                    const char *const *skills, size_t n_skills) {
    const auto q = item_q_vector(item, skills, n_skills);
    const auto sg = item_slip_guess(item);
    const auto shares = item_shares(item, q);
    const auto profiles = skill_profiles(n_skills);
    double acc = 0.0;
    for (size_t p = 0; p < weights.size() && p < profiles.size(); ++p) {
        acc += weights[p] * acdm_success_prob(profiles[p], q, sg.first, sg.second,
                                              shares.empty() ? nullptr : &shares);
    }
    return acc;
}

}  /* namespace geothink */
