#pragma once

#include <optional>

namespace retarget {

class ActionAnchor {
 public:
  enum class Mode { FirstOnly, AbsoluteAtTakeover, ResidualAtTrim };

  void reset() { first.reset(); }

  V9 command(Mode mode, LegacyActor &actor, const std::array<float, 103> &observation,
             const V4 &held, const V9 &previous) {
    V9 prior;
    prior << held, previous.tail<5>();
    const V9 predicted = actor.infer(observation);
    const bool takeover = !first;
    if (takeover) first = Takeover{observation, prior, predicted};
    if (mode == Mode::FirstOnly) return takeover ? prior : predicted;
    if (mode == Mode::AbsoluteAtTakeover)
      return first->command + (predicted - first->predicted);

    // Evaluate the trim with this tick's action memory. Both actor outputs
    // already contain the same previous action, so their difference is a delta.
    auto trim = first->observation;
    std::copy_n(observation.begin() + 19, 9, trim.begin() + 19);
    std::copy_n(observation.begin() + 66, 4, trim.begin() + 66);
    for (int joint = 0; joint < 4; ++joint) {
      trim[70 + joint] = observation[70 + joint] +
          (observation[3 + joint] - trim[3 + joint]) / static_cast<float>(M_PI);
    }
    return prior + (predicted - actor.infer(trim));
  }

 private:
  struct Takeover {
    std::array<float, 103> observation;
    V9 command;
    V9 predicted;
  };
  std::optional<Takeover> first;
};

}  // namespace retarget
