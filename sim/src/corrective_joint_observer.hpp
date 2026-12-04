#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace retarget {
struct CorrectiveObserverSettings {
  double tauMs;
  int delaySteps;
  double noiseDeg;
  std::uint64_t seed;
};

class CorrectiveJointObserver {
  using Sample = std::array<float,4>;
  Sample limits{},previous{},position{},rate{};
  float alpha{},noiseRadians{};
  std::vector<Sample> buffer;
  std::size_t cursor{};
  bool ready{};
  std::mt19937_64 generator;
  std::normal_distribution<float> gaussian;

 public:
  CorrectiveJointObserver(const CorrectiveObserverSettings &settings,const std::array<double,4> &scales)
      : generator(settings.seed) {
    if (!std::isfinite(settings.tauMs) || settings.tauMs<0. || settings.delaySteps<0 ||
        !std::isfinite(settings.noiseDeg) || settings.noiseDeg<0.)
      throw std::runtime_error("Invalid corrective joint observer timing or position noise");
    constexpr double dt=.01;
    alpha=dt/(dt+settings.tauMs/1000.);
    noiseRadians=settings.noiseDeg*std::acos(-1.)/180.;
    for (std::size_t i=0;i<limits.size();++i) {
      if (!std::isfinite(scales[i]) || scales[i]<=0.)
        throw std::runtime_error("Corrective joint observer requires positive rate limits");
      limits[i]=1.5*scales[i];
    }
    if (settings.delaySteps) buffer.resize(static_cast<std::size_t>(settings.delaySteps)+1);
  }

  const Sample &update(const float *observedPosition) {
    std::copy_n(observedPosition,position.size(),position.begin());
    if (noiseRadians>0.f)
      for (float &value:position) value+=noiseRadians*gaussian(generator);
    if (!ready) {
      previous=position;
      std::fill(buffer.begin(),buffer.end(),position);
      ready=true;
      return rate;
    }
    const Sample *delayed=&position;
    if (!buffer.empty()) {
      buffer[cursor]=position;
      cursor=(cursor+1)%buffer.size();
      delayed=&buffer[cursor];
    }
    for (std::size_t i=0;i<rate.size();++i) {
      const float difference=std::clamp(((*delayed)[i]-previous[i])/.01f,-limits[i],limits[i]);
      rate[i]+=alpha*(difference-rate[i]);
    }
    previous=*delayed;
    return rate;
  }

  const Sample &positionSample() const { return position; }
  const Sample &estimatedRates() const { return rate; }
};
struct CorrectiveModelObserverSettings {
  using Vector=std::array<float,2>;
  using Matrix=std::array<Vector,2>;
  struct Channel {
    Matrix ageTransition,remainingTransition;
    Vector ageCommand,remainingCommand,innovation;
  };
  std::array<Channel,4> channels;
  int delaySteps{};
  double noiseDeg{};
  std::uint64_t seed{};
};

class CorrectiveModelJointObserver {
  using Sample=std::array<float,4>;
  using Settings=CorrectiveModelObserverSettings;
  using Vector=Settings::Vector;
  using Matrix=Settings::Matrix;
  Settings settings;
  Sample limits{},position{},held{},offset{},rate{},previousCommand{},rawPosition{},delayedPosition{},previousPosition{};
  std::array<Vector,4> state{};
  float noiseRadians{};
  bool ready{};
  std::mt19937_64 generator;
  std::normal_distribution<float> gaussian;

  static Vector predict(const Vector &state,float command,const Matrix &transition,const Vector &inputGain) {
    return {
      transition[0][0]*state[0]+transition[0][1]*state[1]+inputGain[0]*command,
      transition[1][0]*state[0]+transition[1][1]*state[1]+inputGain[1]*command
    };
  }

 public:
  CorrectiveModelJointObserver(const Settings &profile,const std::array<double,4> &scales)
      : settings(profile),generator(profile.seed) {
    if ((profile.delaySteps!=0 && profile.delaySteps!=1) ||
        !std::isfinite(profile.noiseDeg) || profile.noiseDeg<0.)
      throw std::runtime_error("Invalid model-observer sensor delay or noise");
    noiseRadians=profile.noiseDeg*std::acos(-1.)/180.;
    for (std::size_t i=0;i<limits.size();++i) {
      if (!std::isfinite(scales[i]) || scales[i]<=0.)
        throw std::runtime_error("Corrective joint observer requires positive rate limits");
      limits[i]=1.5*scales[i];
    }
  }

  const Sample &update(const Sample &measurement,const Sample &heldCommand,const Sample &equilibriumOffset) {
    rawPosition=measurement;
    delayedPosition=ready && settings.delaySteps ? previousPosition : measurement;
    position=delayedPosition;
    previousPosition=measurement;
    if (noiseRadians>0.f)
      for (float &value:position) value+=noiseRadians*gaussian(generator);
    held=heldCommand;
    offset=equilibriumOffset;
    for (std::size_t i=0;i<state.size();++i) {
      const float effective=held[i]-offset[i];
      if (!ready) {
        state[i]={position[i],0.f};
      } else {
        const auto &c=settings.channels[i];
        const Vector preceding=predict(state[i],previousCommand[i],c.ageTransition,c.ageCommand);
        const Vector predicted=predict(preceding,effective,c.remainingTransition,c.remainingCommand);
        const float residual=position[i]-predicted[0];
        state[i]={predicted[0]+c.innovation[0]*residual,predicted[1]+c.innovation[1]*residual};
        const Vector current=predict(state[i],effective,c.ageTransition,c.ageCommand);
        rate[i]=std::clamp(current[1],-limits[i],limits[i]);
      }
      previousCommand[i]=effective;
    }
    ready=true;
    return rate;
  }

  const Sample &positionSample() const { return position; }
  const Sample &estimatedRates() const { return rate; }
  const Sample &rawMeasurement() const { return rawPosition; }
  const Sample &delayedMeasurement() const { return delayedPosition; }
  const Sample &heldCommand() const { return held; }
  const Sample &equilibriumOffset() const { return offset; }
};
}  // namespace retarget
