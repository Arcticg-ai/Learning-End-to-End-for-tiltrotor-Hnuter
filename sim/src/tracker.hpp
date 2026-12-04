#pragma once

#include <Eigen/Geometry>
#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace retarget {
using V3 = Eigen::Vector3d;
using V4 = Eigen::Matrix<double,4,1>;
using V5 = Eigen::Matrix<double,5,1>;
using V9 = Eigen::Matrix<double,9,1>;
using V13 = Eigen::Matrix<double,13,1>;
using V25 = Eigen::Matrix<double,25,1>;
using Gain = Eigen::Matrix<double,9,25>;
using Quaternion = Eigen::Quaterniond;

template<int N> Eigen::Matrix<double,N,1> row(const Json::Value &source) {
  if (source.size() != N) throw std::runtime_error("Invalid reference array dimension");
  Eigen::Matrix<double,N,1> v;
  for (int i=0;i<N;++i) v[i]=source[i].asDouble();
  return v;
}

inline Quaternion quaternion(const Json::Value &source) {
  const auto q=row<4>(source);
  return Quaternion(q[0],q[1],q[2],q[3]).normalized();
}

struct Sample {
  V3 position, velocity, omega;
  Quaternion attitude;
  V9 trim;
  V4 command;
  Gain gain;
};

struct Plan {
  static constexpr double referenceStart = 1.;
  std::vector<double> knots;
  std::vector<Sample> samples;
  std::vector<V13> precisionGoals;
  std::string name;
  V3 goal;
  Quaternion finalAttitude;
  double length{};
  bool teacherMatchesComVelocity{};
  explicit Plan(const Json::Value &r) {
    name=r["name"].asString(); length=r["test_seconds"].asDouble();
    teacherMatchesComVelocity=r.get("teacher_matches_com_velocity",false).asBool();
    const auto t=row<7>(r["target"]);
    goal=t.head<3>(); finalAttitude=Quaternion(t[3],t[4],t[5],t[6]).normalized();
    for (Json::ArrayIndex j=0;j<r["timeline"].size();++j) {
      knots.push_back(r["timeline"][j].asDouble());
      Sample s{row<3>(r["position"][j]),row<3>(r["velocity"][j]),row<3>(r["omega"][j]),
        quaternion(r["quaternion"][j]),row<9>(r["trim"][j]),row<4>(r["command"][j]),Gain{}};
      if (r["gain"][j].size()!=9) throw std::runtime_error("Invalid feedback gain rows");
      for (int i=0;i<9;++i) s.gain.row(i)=row<25>(r["gain"][j][i]).transpose();
      samples.push_back(s);
    }
    if (knots.size()<2 || length<=knots.back()+1.) throw std::runtime_error("Invalid reference duration");
    for (size_t j=1;j<knots.size();++j)
      if (knots[j]<=knots[j-1]) throw std::runtime_error("Invalid reference knot order");
    if (r.isMember("precision_goal_100hz")) {
      for (const auto &frame:r["precision_goal_100hz"]) {
        const V13 target=row<13>(frame);
        if (!target.allFinite()) throw std::runtime_error("Nonfinite Isaac precision goal");
        precisionGoals.push_back(target);
      }
      if (precisionGoals.empty()) throw std::runtime_error("Empty Isaac precision goal stream");
    }
  }

  const V13 &precisionAt(size_t tick) const {
    if (precisionGoals.empty()) throw std::runtime_error("Missing 100 Hz Isaac precision goals");
    return precisionGoals[std::min(tick,precisionGoals.size()-1)];
  }

  struct Interval { size_t index; double w; };

  Interval interval(double time) const {
    const double t=std::clamp(time-referenceStart,knots.front(),knots.back());
    const size_t next=std::min<size_t>(std::upper_bound(knots.begin(),knots.end(),t)-knots.begin(),knots.size()-1);
    return {next-1,(t-knots[next-1])/(knots[next]-knots[next-1])};
  }

  V4 jointTrim(double time) const {
    const auto [i,w]=interval(time);
    return (1.-w)*samples[i].trim.head<4>()+w*samples[i+1].trim.head<4>();
  }

  Sample at(double time) const {
    const auto [i,w]=interval(time);
    const auto &a=samples[i]; const auto &b=samples[i+1];
    return {(1.-w)*a.position+w*b.position,(1.-w)*a.velocity+w*b.velocity,(1.-w)*a.omega+w*b.omega,
      a.attitude.slerp(w,b.attitude),(1.-w)*a.trim+w*b.trim,(1.-w)*a.command+w*b.command,
      (1.-w)*a.gain+w*b.gain};
  }

  Sample trackingAt(double time,const V3 &baseCom) const {
    auto reference=at(time);
    if (time<referenceStart || time>=referenceStart+knots.back()) {
      reference.velocity.setZero();
      reference.omega.setZero();
    } else {
      const V3 angularWorld=reference.attitude*reference.omega;
      reference.velocity+=angularWorld.cross(reference.attitude*baseCom);
    }
    return reference;
  }

  Sample teacherAt(double time,const V3 &baseCom) const {
    return teacherMatchesComVelocity ? trackingAt(time,baseCom) : at(time);
  }
};

inline V3 axisAngle(const Quaternion &q) {
  const Eigen::AngleAxisd a(q.normalized());
  return a.angle()*a.axis();
}

struct State {
  V3 position, velocity, angularWorld;
  Quaternion attitude;
  V4 angle, rate;
  V5 thrust;
};

inline V9 command(const Sample &ref,const V4 &jointVelocity,const V4 &kdOverKp,const State &actual) {
  V25 error;
  const Quaternion match=ref.attitude.conjugate()*actual.attitude;
  error << actual.position-ref.position,actual.velocity-ref.velocity,axisAngle(match),
      ref.attitude.conjugate()*actual.angularWorld-ref.omega,actual.angle-ref.trim.head<4>(),
      actual.rate-jointVelocity,actual.thrust-ref.trim.tail<5>();
  V9 result;
  result << ref.command+jointVelocity.cwiseProduct(kdOverKp),ref.trim.tail<5>();
  return result-ref.gain*error;
}

inline V9 slew(const V9 &last,const V9 &target) {
  V9 limit;
  limit << V4::Constant(.28*.25),V5::Constant(1.6*.5);
  return last+(target-last).cwiseMax(-limit).cwiseMin(limit);
}
}  // namespace retarget
