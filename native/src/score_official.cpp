#include "internal.hpp"

#include <string>

namespace geothink {

namespace {

const uint32_t kSlash[2] = {static_cast<uint32_t>('/'), 0xFF0F}; /* / ／ */
const uint32_t kColon[2] = {static_cast<uint32_t>(':'), 0xFF1A}; /* : ： */

bool ratio_25(const char *text) { return search_ratio(text, '2', kSlash, 2, '5'); }
bool ratio_13(const char *text) { return search_ratio(text, '2', kSlash, 2, '3'); }
bool ratio_23(const char *text) { return search_ratio(text, '2', kColon, 2, '3'); }
bool ratio_37(const char *text) { return search_ratio(text, '3', kSlash, 2, '7'); }
bool ratio_14(const char *text) { return search_ratio(text, '3', kSlash, 2, '4'); }
bool ratio_34(const char *text) { return search_ratio(text, '3', kColon, 2, '4'); }

bool height_reason(const char *text) {
    return utf8_contains(text, "同高") || utf8_contains(text, "高相同") ||
           utf8_contains(text, "面积比等于底边");
}

bool wrong_pair_ade_abc(const char *text) {
    return search_pair_gap(text, "ADE", "ABC", 12, true) ||
           search_pair_gap(text, "ABC", "ADE", 12, true);
}

bool pair_adc_abc(const char *text) {
    return search_pair_gap(text, "ADC", "ABC", 12, true) ||
           search_pair_gap(text, "ABC", "ADC", 12, true);
}


int32_t score_s1(const char *text) {
    const bool has_25 = ratio_25(text);
    const bool has_wrong = ratio_13(text) || (ratio_23(text) && !has_25);
    if (has_25 && !ratio_13(text)) {
        return GEOTHINK_SCORE_CORRECT;
    }
    if (has_wrong) {
        return GEOTHINK_SCORE_INCORRECT;
    }
    return GEOTHINK_SCORE_INDETERMINATE;
}

int32_t score_s1p(const char *text) {
    const bool has_37 = ratio_37(text);
    const bool has_wrong = ratio_14(text) || (ratio_34(text) && !has_37);
    if (has_37 && !ratio_14(text)) {
        return GEOTHINK_SCORE_CORRECT;
    }
    if (has_wrong) {
        return GEOTHINK_SCORE_INCORRECT;
    }
    return GEOTHINK_SCORE_INDETERMINATE;
}

int32_t score_s2(const char *text, bool primed) {
    if (utf8_strip(text).empty()) {
        return GEOTHINK_SCORE_INDETERMINATE;
    }
    const bool wrong_pair = wrong_pair_ade_abc(text);
    const bool ratio_ok = primed ? ratio_37(text) : ratio_25(text);
    const bool has_reason = height_reason(text);
    if (wrong_pair && (ratio_ok || utf8_contains(text, "面积比"))) {
        return GEOTHINK_SCORE_INCORRECT;
    }
    if (ratio_ok && has_reason && !wrong_pair) {
        return GEOTHINK_SCORE_CORRECT;
    }
    if (ratio_ok && !has_reason) {
        return GEOTHINK_SCORE_INCORRECT;
    }
    if (utf8_contains(text, "面积比") || ratio_ok || utf8_contains(text, "同高")) {
        return wrong_pair ? GEOTHINK_SCORE_INCORRECT : GEOTHINK_SCORE_INDETERMINATE;
    }
    return GEOTHINK_SCORE_INDETERMINATE;
}

int32_t score_c1(const char *text) {
    const int32_t s1 = score_s1(text);
    const bool pair_ok = pair_adc_abc(text);
    const bool reason = height_reason(text);
    if (s1 == GEOTHINK_SCORE_CORRECT && pair_ok) {
        return GEOTHINK_SCORE_CORRECT;
    }
    if (s1 == GEOTHINK_SCORE_INCORRECT ||
        (s1 == GEOTHINK_SCORE_CORRECT && !pair_ok &&
         (utf8_contains(text, "面积比") || reason))) {
        return GEOTHINK_SCORE_INCORRECT;
    }
    return GEOTHINK_SCORE_INDETERMINATE;
}

}  /* namespace */

std::string normalize_probe_id_str(const char *item_id) {
    const std::string text = utf8_strip(item_id);
    if (text == "S1'" || text == "S1`" || text == "S1′") {
        return "S1′";
    }
    if (text == "S2'" || text == "S2`" || text == "S2′") {
        return "S2′";
    }
    return text;
}

int32_t score_official_item_impl(const std::string &ident, const char *text) {
    if (!text) {
        text = "";
    }
    if (ident == "S1" || ident == "I1_AD_AB") {
        return score_s1(text);
    }
    if (ident == "S1′") {
        return score_s1p(text);
    }
    if (ident == "S2" || ident == "I2_ADC_ABC_height") {
        return score_s2(text, false);
    }
    if (ident == "S2′") {
        return score_s2(text, true);
    }
    if (ident == "C1" || ident == "I3_transfer") {
        return score_c1(text);
    }
    return GEOTHINK_SCORE_INDETERMINATE;
}

}  /* namespace geothink */
