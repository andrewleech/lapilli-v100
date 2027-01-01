// src/core/diag.cpp - the diagnostic switches that carry a name or a path (diag_names.hpp), and the experiment gates' values.
#include "basalt/core/diag_names.hpp"

#include <cstdlib>

namespace basalt::core {

DiagNames& diagnostic_names() {
    static DiagNames d;
    return d;
}

bool read_exp(const std::string& list) {
    DiagNames& d = diagnostic_names();
    for (size_t at = 0; at < list.size();) {
        size_t end = list.find(',', at);
        if (end == std::string::npos) end = list.size();
        const std::string kv = list.substr(at, end - at);
        at = end + 1;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) return false;
        if (kv.substr(0, eq) == "dmtp_case") d.exp_case = kv.substr(eq + 1);   // a path, not a number
        else d.exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
    }
    return true;
}

double exp_flag(const char* name, double def) {
    const auto& m = diagnostic_names().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
