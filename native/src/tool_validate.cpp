#include "geothink/geothink.h"

#include <cstring>
#include <string>

namespace {

bool csv_has(const char *csv, const char *token) {
    if (csv == nullptr || token == nullptr || token[0] == '\0') {
        return false;
    }
    const size_t n = std::strlen(token);
    const char *p = csv;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        const char *start = p;
        while (*p != '\0' && *p != ',') {
            ++p;
        }
        size_t len = static_cast<size_t>(p - start);
        while (len > 0 && start[len - 1] == ' ') {
            --len;
        }
        if (len == n && std::memcmp(start, token, n) == 0) {
            return true;
        }
    }
    return false;
}

void write_err(char *errbuf, size_t errbuf_n, const char *msg) {
    if (errbuf == nullptr || errbuf_n == 0) {
        return;
    }
    if (msg == nullptr) {
        errbuf[0] = '\0';
        return;
    }
    std::strncpy(errbuf, msg, errbuf_n - 1);
    errbuf[errbuf_n - 1] = '\0';
}

}  // namespace

extern "C" int geothink_validate_tool_call(
    const char *tool_name,
    const char *allowed_csv,
    const char *required_csv,
    const char *provided_csv,
    int32_t requires_confirmation,
    int32_t confirmed,
    char *errbuf,
    size_t errbuf_n) {
    if (tool_name == nullptr || tool_name[0] == '\0') {
        write_err(errbuf, errbuf_n, "missing tool name");
        return GEOTHINK_TOOL_UNKNOWN;
    }
    if (!csv_has(allowed_csv, tool_name)) {
        write_err(errbuf, errbuf_n, "unknown tool");
        return GEOTHINK_TOOL_UNKNOWN;
    }
    if (requires_confirmation && !confirmed) {
        write_err(errbuf, errbuf_n, "permission denied");
        return GEOTHINK_TOOL_FORBIDDEN;
    }
    const char *req = required_csv == nullptr ? "" : required_csv;
    const char *p = req;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        const char *start = p;
        while (*p != '\0' && *p != ',') {
            ++p;
        }
        size_t len = static_cast<size_t>(p - start);
        while (len > 0 && start[len - 1] == ' ') {
            --len;
        }
        if (len == 0) {
            continue;
        }
        std::string token(start, len);
        if (!csv_has(provided_csv, token.c_str())) {
            write_err(errbuf, errbuf_n, "missing parameter");
            return GEOTHINK_TOOL_MISSING;
        }
    }
    write_err(errbuf, errbuf_n, "");
    return GEOTHINK_TOOL_OK;
}
