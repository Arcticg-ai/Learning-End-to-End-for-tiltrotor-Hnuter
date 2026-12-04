#pragma once

#include "tracker.hpp"
#include <array>
#include <cstdint>

// Logical actor order is fixed by the manifest. The slot selects the PX4 actuator function index.
struct ChannelMap {
  unsigned slot;
  std::vector<double> physical, normalized;

  ChannelMap(const Json::Value &entry, unsigned count, bool servo)
      : slot(entry["px4_index"].asUInt()) {
    if (!entry["px4_index"].isUInt() || slot>=count || !entry["points"].isArray() || entry["points"].size()<2)
      throw std::runtime_error("Each calibration channel needs a PX4 slot and at least two points");
    for (const auto &point:entry["points"]) {
      if (!point.isArray() || point.size()!=2 || !point[0].isNumeric() || !point[1].isNumeric())
        throw std::runtime_error("Expected calibration points [physical, normalized]");
      physical.push_back(point[0].asDouble());
      normalized.push_back(point[1].asDouble());
    }
    const bool increasing=normalized.back()>normalized.front();
    for (size_t i=0;i<physical.size();++i) {
      if (!std::isfinite(physical[i]) || !std::isfinite(normalized[i]) || std::abs(normalized[i])>1.
          || (i && (physical[i]<=physical[i-1] || (normalized[i]>normalized[i-1])!=increasing
                    || normalized[i]==normalized[i-1])))
        throw std::runtime_error("Calibration ranges must be finite and strictly monotone");
    }
    if (!servo && (!increasing || physical.back()<=0. || physical.front()>0. || std::abs(encode(0.))>1.e-6))
      throw std::runtime_error("A motor calibration must map zero thrust to zero command");
  }

  float encode(double value) const {
    const auto high=std::upper_bound(physical.begin(),physical.end(),value);
    if (high==physical.begin()) return normalized.front();
    if (high==physical.end()) return normalized.back();
    const size_t i=high-physical.begin();
    const double blend=(value-physical[i-1])/(physical[i]-physical[i-1]);
    return normalized[i-1]+blend*(normalized[i]-normalized[i-1]);
  }
};

struct Calibration {
  std::vector<ChannelMap> channels;
  retarget::V9 initial;
  uint16_t reversible{};

  Calibration(const Json::Value &config,const Json::Value &manifest)
      : initial(retarget::row<9>(config["initial_issued_command"])) {
    const auto &entries=config["channels"];
    if (!entries.isArray() || entries.size()!=9 || !initial.allFinite())
      throw std::runtime_error("Calibration needs nine channels and a finite initial issued command");
    unsigned servos=0,motors=0;
    for (int i=0;i<9;++i) {
      const bool servo=i<4;
      const auto expected=servo ? manifest["servos"][i]["joint"] : manifest["rotors"][i-4]["joint"];
      if (entries[i]["joint"]!=expected) throw std::runtime_error("Calibration joint order does not match the actor");
      const auto &map=channels.emplace_back(entries[i],servo ? 8 : 12,servo);
      auto &slots=servo ? servos : motors;
      const unsigned bit=1u<<map.slot;
      if (slots&bit) throw std::runtime_error("Duplicate PX4 actuator slot");
      slots|=bit;
      if (!servo) {
        const bool reverse=manifest["rotors"][i-4]["bidirectional"].asBool();
        if ((map.physical.front()<0.)!=reverse)
          throw std::runtime_error("Motor calibration direction differs from the actor's actuator contract");
        if (reverse) reversible|=bit;
      }
    }
  }
};
