#pragma once

#include "tracker.hpp"

#include <deque>

namespace retarget {

// Optional simulation stress model. The PWM latch is external to this stage.
// Filtered applied torque is a causal load proxy, not a hardware identification.
class PwmServoResponse {
 public:
  PwmServoResponse(const Json::Value &profile, double physicsStep)
      : dt(physicsStep), baseTime(duration(profile,"unloaded_time_constant_s")),
        loadTime(duration(profile,"load_time_constant_increment_s")),
        loadFilter(duration(profile,"torque_filter_s")),
        speed(row<4>(profile["no_load_speed_rad_s"])), stall(row<4>(profile["stall_torque_Nm"])) {
    const double delay=duration(profile,"additional_transport_delay_s");
    if (!speed.allFinite() || !stall.allFinite() || speed.minCoeff()<=0. || stall.minCoeff()<=0.)
      throw std::runtime_error("Invalid PWM servo response profile");
    delaySteps=std::lround(delay/dt);
    if (std::abs(delaySteps*dt-delay)>1.e-9)
      throw std::runtime_error("PWM transport delay must be an integer number of physics steps");
  }

  void reset(const V4 &held) {
    internal=held;
    load.setZero();
    delayLine.assign(delaySteps,held);
  }

  const V4 &advance(const V4 &held,const V4 &previousEffort) {
    V4 target=held;
    if (delaySteps) {
      target=delayLine.front();
      delayLine.pop_front();
      delayLine.push_back(held);
    }
    const V4 fraction=previousEffort.cwiseAbs().cwiseQuotient(stall).cwiseMin(1.);
    load+=blend(loadFilter)*(fraction-load);
    for (int i=0;i<4;++i) {
      const double maxStep=dt*speed[i]*(1.-load[i]);
      const double step=blend(baseTime+loadTime*load[i])*(target[i]-internal[i]);
      internal[i]+=std::clamp(step,-maxStep,maxStep);
    }
    return internal;
  }

  const V4 &loadFraction() const { return load; }

 private:
  static double duration(const Json::Value &profile,const char *key) {
    if (!profile[key].isNumeric() || !std::isfinite(profile[key].asDouble()) || profile[key].asDouble()<0.)
      throw std::runtime_error(std::string("Invalid PWM response duration: ")+key);
    return profile[key].asDouble();
  }

  double blend(double tau) const { return tau>0. ? -std::expm1(-dt/tau) : 1.; }

  double dt,baseTime,loadTime,loadFilter;
  V4 speed,stall,internal,load;
  long delaySteps;
  std::deque<V4> delayLine;
};

}  // namespace retarget
