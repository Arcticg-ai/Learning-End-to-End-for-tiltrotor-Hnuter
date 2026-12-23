// C ABI for the frozen R18 controller. State is owned by a single consumer.
#include "controller.hpp"
#include <cstdio>
using namespace r18;
static thread_local char reason[512]{};
extern "C" const char *error_text() { return reason; }
extern "C" Controller *open_actor(const char *path) {
  try {
    return new Controller(path);
  } catch (const std::exception &e) {
    std::snprintf(reason, sizeof(reason), "%s", e.what());
    return nullptr;
  }
}
extern "C" void close_actor(Controller *x) { delete x; }
extern "C" void reset_actor(Controller *x) { x->reset(); }
extern "C" int infer(Controller *actor, const double *x, double *output) {
  try {
    for (int i = 0; i < 29; ++i)
      check(std::isfinite(x[i]), "Non-finite sample");
    Sample s{x[0],
             {x[1], x[2], x[3]},
             {x[4], x[5], x[6], x[7]},
             {x[8], x[9], x[10]},
             {x[11], x[12], x[13]},
             {x[14], x[15], x[16], x[17]},
             {x[18], x[19], x[20], x[21]},
             {x[22], x[23], x[24]},
             {x[25], x[26], x[27], x[28]}};
    auto p = actor->step(s);
    std::copy(p.obs.begin(), p.obs.end(), output);
    std::copy(p.action.begin(), p.action.end(), output + 84);
    std::copy(p.q.begin(), p.q.end(), output + 93);
    return 0;
  } catch (const std::exception &e) {
    actor->reset();
    std::snprintf(reason, sizeof(reason), "%s", e.what());
    return -1;
  }
}
