// tests/program/image_stop_test.cpp - (Lapilli) a client that leaves while the pictures of its message are read: whose a STOP is, and
// what an ENC answers (src/program/serve/batch_identity.hpp). CPU only.
#include "batch_identity.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using Lines = std::vector<std::string>;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// a STOP read after the images' line is for the images, until a request's line; the others are Runtime::stop_request's
void whose_stop() {
    using basalt::program::serve::takes_image_stop;
    bool enc_stop = false, enc_last = false;
    std::vector<std::string> on;   // what goes on past it
    const auto read = [&](const std::string& line) { if (!takes_image_stop(line, enc_stop, enc_last)) on.push_back(line); };
    for (const std::string request : {"GEN 5 1,2", "GENI 5 a.sve 1,2", "GENT 5 2", "SGEN 0 5 1,2", "SGENI 0 5 a.sve 1,2", "SGENT 0 5 2",
                                      "BGEN 1 7 5 #1", "BGENI 1 7 5 a.sve #1", "BGENT 1 7 5 2"}) {
        read("ENC a b");
        read(request);
        on.clear();
        read("STOP");
        check(!enc_stop && on == std::vector<std::string>{"STOP"}, (request + ": a STOP after it is the request's").c_str());
    }
    for (const std::string images : {"ENC a b c d", "ENCM a b c d", "ENCV a b"}) {
        read("BGEN 1 7 5 #1");   // an answer under way in a slot
        read(images);
        for (const char* other : {"PFREE 3", "STATS", "BSTOP 1 7", "BYIELD 1", ""}) read(other);
        on.clear();
        read("STOP");   // its client left while the images are read
        check(enc_stop && on.empty(), (images + ": stopped by a STOP read after it, and no answer with it").c_str());
        read(images);
        check(!enc_stop, (images + ": the next one starts").c_str());
    }
}

// the server reads one line for each picture it asked for, or up to the refusal: a line more answers its next ENC
void answers() {
    using basalt::program::serve::enc_answer;
    const Lines both = {"ENC OK 1", "ENC OK 2"}, first = {"ENC OK 1"};
    check(enc_answer(both, 2, "", false) == both, "a line for each picture");
    check(enc_answer(both, 2, "", true) == both, "a STOP seen after the last picture adds none");
    check(enc_answer(first, 2, "", true) == (Lines{"ENC OK 1", "ENC ERR stopped"}), "one that left a picture out is said after the others' lines");
    check(enc_answer({}, 1, "", true) == Lines{"ENC ERR stopped"}, "a video that was stopped has no other line");
    check(enc_answer(first, 2, "no room", true) == Lines{"ENC ERR no room"}, "a refusal is said alone");
}
}  // namespace

int main() {
    whose_stop();
    answers();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
