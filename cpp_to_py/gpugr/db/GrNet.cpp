#include "GrNet.h"

namespace gr {

bool GrNet::needToRoute() {
    // No routing pin at all: nothing to connect. Both loops below are empty for this case, so it
    // used to fall through to `return true` and hand the router a net with no terminals.
    if (pins.empty()) return false;
    std::unordered_map<int, int> cnt;
    for (auto e : pins) {
        for (auto f : e) {
            cnt[f]++;
        }
    }
    for (auto e : pins) {
        for (auto f : e) {
            if (cnt[f] == pins.size()) return false;
        }
    }
    return true;
}

}