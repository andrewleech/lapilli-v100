#include "program/serve/batch_generations.hpp"

#include <cstdio>
#include <thread>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}

int main() {
    using basalt::program::serve::BatchGenerations;
    BatchGenerations generations;

    check(generations.add(0, 10), "register first generation");
    auto first = generations.get(0, 10);
    check(first && !first->stop.load(), "new generation is not stopped");
    generations.stop(0, 10);
    check(first && first->stop.load(), "stop before admission remains published");
    check(generations.get(0, 10) == first, "admission receives the stopped generation");
    generations.erase(0, 10);

    check(generations.add(0, 11), "reuse the slot with a new identity");
    check(generations.add(1, 12), "register another active slot");
    auto reused = generations.get(0, 11);
    auto other = generations.get(1, 12);
    std::thread reader([&] {
        generations.stop(0, 10);
        generations.stop(1, 11);
        generations.stop(1, 12);
    });
    reader.join();
    check(reused && !reused->stop.load(), "old and wrong-slot stops do not cancel the reused slot");
    check(other && other->stop.load(), "matching stop cancels the other active slot");
    check(first && first->stop.load(), "erasing an identity does not invalidate a retained generation");

    check(generations.add(0, 13), "register a queued admission");
    auto rejected = generations.get(0, 13);
    generations.stop(0, 13);
    generations.erase(0, 13);  // admission rejected while the slot is occupied
    check(rejected && rejected->stop.load(), "queued stop remains attached to the rejected admission");
    generations.stop(0, 13);
    check(reused && !reused->stop.load(), "rejected admission cannot stop the occupying generation");
    check(!generations.get(0, 13), "rejected admission is removed");
    check(!generations.add(0, 13) && !generations.add(0, 9), "old or duplicate generation numbers are rejected");
    check(generations.add(0, 14), "later generation is accepted after a rejection");
    auto later = generations.get(0, 14);
    generations.stop(0, 13);
    check(later && !later->stop.load(), "delayed stop for the rejected admission leaves its successor running");

    return failures ? 1 : 0;
}
