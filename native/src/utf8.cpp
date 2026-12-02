#include "internal.hpp"

#include <cctype>
#include <cstring>

namespace geothink {

bool next_codepoint(const char *&p, const char *end, uint32_t &cp) {
    if (p >= end) {
        return false;
    }
    const unsigned char c = static_cast<unsigned char>(*p);
    int need = 0;
    if (c < 0x80) {
        cp = c;
        ++p;
        return true;
    }
    if ((c & 0xE0) == 0xC0) {
        cp = c & 0x1F;
        need = 1;
    } else if ((c & 0xF0) == 0xE0) {
        cp = c & 0x0F;
        need = 2;
    } else if ((c & 0xF8) == 0xF0) {
        cp = c & 0x07;
        need = 3;
    } else {
        cp = c;
        ++p;
        return true;
    }
    ++p;
    for (int i = 0; i < need; ++i) {
        if (p >= end) {
            return true;
        }
        const unsigned char cc = static_cast<unsigned char>(*p);
        if ((cc & 0xC0) != 0x80) {
            return true;
        }
        cp = (cp << 6) | (cc & 0x3F);
        ++p;
    }
    return true;
}

bool is_py_space(uint32_t cp) {
    if (cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D) {
        return true;
    }
    if (cp >= 0x1C && cp <= 0x1F) {
        return true;
    }
    if (cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680) {
        return true;
    }
    if (cp >= 0x2000 && cp <= 0x200A) {
        return true;
    }
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) {
        return true;
    }
    return false;
}

std::string utf8_strip(const char *s) {
    if (!s) {
        return {};
    }
    const char *begin = s;
    const char *end = s + std::strlen(s);
    const char *p = begin;
    const char *first = end;
    const char *last = begin;
    while (p < end) {
        const char *here = p;
        uint32_t cp = 0;
        if (!next_codepoint(p, end, cp)) {
            break;
        }
        if (!is_py_space(cp)) {
            if (first == end) {
                first = here;
            }
            last = p;
        }
    }
    if (first >= last) {
        return {};
    }
    return std::string(first, last);
}

bool utf8_contains(const char *text, const char *needle) {
    if (!text || !needle) {
        return false;
    }
    if (needle[0] == '\0') {
        return true;
    }
    return std::strstr(text, needle) != nullptr;
}

bool search_ratio(const char *text, char d1, const uint32_t *seps, size_t n_seps, char d2) {
    if (!text) {
        return false;
    }
    const char *end = text + std::strlen(text);
    const char *p = text;
    while (p < end) {
        const char *save = p;
        uint32_t cp = 0;
        if (!next_codepoint(p, end, cp)) {
            break;
        }
        if (cp != static_cast<unsigned char>(d1)) {
            continue;
        }
        const char *q = p;
        uint32_t c2 = 0;
        /* skip whitespace */
        const char *r = q;
        bool ok = true;
        for (;;) {
            const char *here = r;
            if (r >= end) {
                ok = false;
                break;
            }
            if (!next_codepoint(r, end, c2)) {
                ok = false;
                break;
            }
            if (!is_py_space(c2)) {
                r = here;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        uint32_t sep = 0;
        if (!next_codepoint(r, end, sep)) {
            continue;
        }
        bool sep_ok = false;
        for (size_t i = 0; i < n_seps; ++i) {
            if (sep == seps[i]) {
                sep_ok = true;
                break;
            }
        }
        if (!sep_ok) {
            continue;
        }
        /* skip whitespace */
        ok = true;
        for (;;) {
            const char *here = r;
            if (r >= end) {
                ok = false;
                break;
            }
            if (!next_codepoint(r, end, c2)) {
                ok = false;
                break;
            }
            if (!is_py_space(c2)) {
                r = here;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        uint32_t last = 0;
        if (!next_codepoint(r, end, last)) {
            continue;
        }
        if (last == static_cast<unsigned char>(d2)) {
            return true;
        }
        (void)save;
    }
    return false;
}

static bool match_ascii_icase(const char *&p, const char *end, const char *lit, bool icase) {
    const char *q = p;
    for (const char *s = lit; *s; ++s) {
        if (q >= end) {
            return false;
        }
        uint32_t cp = 0;
        if (!next_codepoint(q, end, cp)) {
            return false;
        }
        uint32_t want = static_cast<unsigned char>(*s);
        if (icase && want < 128 && cp < 128) {
            if (std::tolower(static_cast<int>(cp)) != std::tolower(static_cast<int>(want))) {
                return false;
            }
        } else if (cp != want) {
            return false;
        }
    }
    p = q;
    return true;
}

bool search_pair_gap(const char *text, const char *left, const char *right, int max_between,
                     bool icase) {
    if (!text || !left || !right) {
        return false;
    }
    const char *end = text + std::strlen(text);
    const char *p = text;
    while (p < end) {
        const char *start = p;
        uint32_t skip = 0;
        const char *after = p;
        if (!next_codepoint(after, end, skip)) {
            break;
        }
        const char *try_p = p;
        if (match_ascii_icase(try_p, end, left, icase)) {
            const char *q = try_p;
            int seen = 0;
            const char *cursor = q;
            if (match_ascii_icase(cursor, end, right, icase)) {
                return true;
            }
            while (seen < max_between && q < end) {
                uint32_t cp = 0;
                const char *here = q;
                if (!next_codepoint(q, end, cp)) {
                    break;
                }
                if (cp == 0x0A) {
                    /* Python '.' does not match newline; this gap dies */
                    break;
                }
                ++seen;
                cursor = q;
                if (match_ascii_icase(cursor, end, right, icase)) {
                    return true;
                }
                (void)here;
            }
        }
        p = after;
        (void)start;
    }
    return false;
}

}  /* namespace geothink */
