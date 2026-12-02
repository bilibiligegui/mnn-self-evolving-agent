#pragma once

#include "geothink/geothink.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace geothink {

struct ItemView {
    const GeothinkItem *raw;
};

struct AnswerView {
    const GeothinkAnswer *raw;
};

void set_err(char *errbuf, size_t errbuf_n, const char *msg);

char *dup_utf8(const char *s);
char *dup_string(const std::string &s);

bool cstr_eq(const char *a, const char *b);
bool cstr_empty(const char *s);

const char *answer_ident(const GeothinkAnswer *ans);

/* find_item: 0 ok, ITEM_NOT_FOUND, INVALID_ARG */
int find_item(const GeothinkItem *items, size_t n_items, const char *ident,
              const GeothinkItem **found, char *errbuf, size_t errbuf_n);

std::vector<int32_t> item_q_vector(const GeothinkItem *item, const char *const *skills,
                                   size_t n_skills);

std::pair<double, double> item_slip_guess(const GeothinkItem *item);

bool answer_correct(const GeothinkAnswer *ans);

/* shares for required skills; empty means equal shares */
std::vector<double> item_shares(const GeothinkItem *item, const std::vector<int32_t> &q);

std::vector<std::vector<int32_t>> skill_profiles(size_t n);

double dina_success_prob(const std::vector<int32_t> &profile, const std::vector<int32_t> &q,
                         double s, double g);
double acdm_success_prob(const std::vector<int32_t> &profile, const std::vector<int32_t> &q,
                         double s, double g, const std::vector<double> *shares);

int update_dina(const char *const *skills, size_t n_skills, const GeothinkItem *items,
                size_t n_items, const GeothinkAnswer *answers, size_t n_answers,
                std::vector<double> *weights_out, char *errbuf, size_t errbuf_n);
int update_acdm(const char *const *skills, size_t n_skills, const GeothinkItem *items,
                size_t n_items, const GeothinkAnswer *answers, size_t n_answers,
                std::vector<double> *weights_out, char *errbuf, size_t errbuf_n);

double predict_dina(const std::vector<double> &weights, const GeothinkItem *item,
                    const char *const *skills, size_t n_skills);
double predict_acdm(const std::vector<double> &weights, const GeothinkItem *item,
                    const char *const *skills, size_t n_skills);

std::vector<double> skill_estimates_from_weights(size_t n_skills,
                                                 const std::vector<double> &weights);

int evidence_counts(const char *const *skills, size_t n_skills, const GeothinkItem *items,
                    size_t n_items, const GeothinkAnswer *answers, size_t n_answers,
                    std::vector<int32_t> *counts, char *errbuf, size_t errbuf_n);

int normalize_weights(size_t n_names, const double *weights, size_t n_weights,
                      std::vector<double> *out, char *errbuf, size_t errbuf_n);

int run_diagnose(const GeothinkDiagnoseIn *in, GeothinkDiagnoseOut **out, char *errbuf,
                 size_t errbuf_n);

std::string normalize_probe_id_str(const char *item_id);
int32_t score_official_item_impl(const std::string &ident, const char *text);

int run_assemble_identifiable(const char *const *skills, size_t n_skills,
                              const GeothinkItem *items, size_t n_items,
                              const GeothinkAnswer *answers, size_t n_answers,
                              GeothinkIdentOut **out, char *errbuf, size_t errbuf_n);
int run_assemble_gaps(const GeothinkIdentOut *identifiable, GeothinkGapsOut **out,
                      char *errbuf, size_t errbuf_n);

/* UTF-8 helpers used by scoring and normalize */
bool next_codepoint(const char *&p, const char *end, uint32_t &cp);
bool is_py_space(uint32_t cp);
std::string utf8_strip(const char *s);
bool utf8_contains(const char *text, const char *needle);
bool search_ratio(const char *text, char d1, const uint32_t *seps, size_t n_seps, char d2);
bool search_pair_gap(const char *text, const char *left, const char *right, int max_between,
                     bool icase);

}  /* namespace geothink */
