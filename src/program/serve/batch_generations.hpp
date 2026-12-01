#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

namespace basalt::program::serve {

struct BatchGeneration {
    std::atomic<bool> stop{false};
};

class BatchGenerations {
public:
    bool add(int slot, uint64_t rid) {
        std::lock_guard<std::mutex> lock(mu_);
        if (have_rid_ && rid <= last_rid_) return false;
        last_rid_ = rid;
        have_rid_ = true;
        generations_.emplace(std::make_pair(slot, rid), std::make_shared<BatchGeneration>());
        return true;
    }

    std::shared_ptr<BatchGeneration> get(int slot, uint64_t rid) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = generations_.find({slot, rid});
        return it == generations_.end() ? nullptr : it->second;
    }

    void stop(int slot, uint64_t rid) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = generations_.find({slot, rid});
        if (it != generations_.end()) it->second->stop.store(true);
    }

    void erase(int slot, uint64_t rid) {
        std::lock_guard<std::mutex> lock(mu_);
        generations_.erase({slot, rid});
    }

private:
    std::mutex mu_;
    std::map<std::pair<int, uint64_t>, std::shared_ptr<BatchGeneration>> generations_;
    uint64_t last_rid_ = 0;
    bool have_rid_ = false;
};

}  // namespace basalt::program::serve
