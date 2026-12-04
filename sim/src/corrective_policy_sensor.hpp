#pragma once

#include "tracker.hpp"

#include <array>
#include <cstdint>
#include <random>

namespace retarget {
inline constexpr const char *correctivePolicySensorContract="corrective_policy_sensor_v1";

struct CorrectivePolicySensorSettings {
  int delaySteps{};
  double jointNoiseDeg{},positionNoiseM{},attitudeNoiseDeg{};
  double linearVelocityNoiseMS{},angularVelocityNoiseRadS{};
  std::uint64_t seed{};
};

class CorrectivePolicySensor {
  struct Packet { double time{}; State value; };
  CorrectivePolicySensorSettings settings;
  Packet previous,selected;
  bool ready{};
  std::mt19937_64 generator;
  std::normal_distribution<double> gaussian;

  V3 noiseVector() { return {gaussian(generator),gaussian(generator),gaussian(generator)}; }

 public:
  explicit CorrectivePolicySensor(const CorrectivePolicySensorSettings &profile)
      : settings(profile),generator(profile.seed) {
    const std::array<double,5> noise{settings.jointNoiseDeg,settings.positionNoiseM,settings.attitudeNoiseDeg,
                                    settings.linearVelocityNoiseMS,settings.angularVelocityNoiseRadS};
    if ((settings.delaySteps!=0 && settings.delaySteps!=1) ||
        !std::all_of(noise.begin(),noise.end(),[](double stddev){return std::isfinite(stddev) && stddev>=0.;}))
      throw std::runtime_error("Invalid corrective policy measurement delay or noise");
  }

  State update(const State &actual,double time) {
    const Packet fresh{time,actual};
    selected=ready && settings.delaySteps ? previous : fresh;
    previous=fresh; ready=true;
    State measured=selected.value;
    const double radians=std::acos(-1.)/180.;
    for (int i=0;i<4;++i) {
      const double noise=gaussian(generator);
      measured.angle[i]+=settings.jointNoiseDeg*radians*noise;
    }
    measured.position+=settings.positionNoiseM*noiseVector();
    const V3 angle=settings.attitudeNoiseDeg*radians*noiseVector();
    const double magnitude=angle.norm();
    if (magnitude>0.)
      measured.attitude=(Quaternion(Eigen::AngleAxisd(magnitude,angle/magnitude))*measured.attitude).normalized();
    measured.velocity+=settings.linearVelocityNoiseMS*noiseVector();
    measured.angularWorld+=settings.angularVelocityNoiseRadS*noiseVector();
    return measured;
  }

  double selectedTime() const { return selected.time; }
  const State &selectedState() const { return selected.value; }
};
}  // namespace retarget
