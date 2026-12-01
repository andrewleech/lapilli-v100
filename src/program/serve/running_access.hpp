// src/program/serve/running_access.hpp - a session's running-state regions used inside its access bracket.
#pragma once

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"

#include <utility>

namespace basalt::program::serve {

/// Runs `use` between the session's running_access_begin and running_access_end. The end runs on every exit; its failure
/// is returned, or appended to the failure of `use`.
template <class F>
basalt::model::Result with_running_access(basalt::model::ModelSession& session, F&& use) {
    basalt::model::Result begin = session.running_access_begin();
    if (!begin.ok()) return begin;
    struct End {
        basalt::model::ModelSession& session;
        bool held = true;
        ~End() {
            if (!held) return;
            const basalt::model::Result r = session.running_access_end();
            if (!r.ok()) basalt::log::error("basalt serve", "%s", r.message.c_str());
        }
    } end{session};
    basalt::model::Result result = use();
    end.held = false;
    const basalt::model::Result drained = session.running_access_end();
    if (!drained.ok()) {
        if (result.ok()) return drained;
        result.message += "; " + drained.message;
    }
    return result;
}

}  // namespace basalt::program::serve
