#pragma once

#include "total_wrench.hpp"

namespace retarget {

// Estimates an envelope for the reference. This probe never generates the
// nine commands sent to PX4. The actor remains responsible for allocation.
class HorizontalAuthority {
  TotalWrenchAllocator geometry;
  const V9 lower,upper;
  const V9 reserve{(V9()<<V4::Constant(.25),V5::Constant(5.4)).finished()};
  const V6 wrenchScale{(V6()<<24.,24.,24.,2.,2.,2.).finished()};
  WrenchJacobian jac;
  Eigen::Matrix<double,9,6> inverse;
  V9 positive,negative,spare;
  Quaternion attitude{Quaternion::Identity()};

 public:
  HorizontalAuthority(const Json::Value &description,const V9 &lo,const V9 &hi)
      :geometry(description),lower(lo),upper(hi) {}

  void update(const State &state,const V9 &act,const V4 &target) {
    attitude=state.attitude;
    const V9 bounded=act.cwiseMax(lower).cwiseMin(upper);
    spare=reserve;
    // Existing steering lag takes up some of the short-horizon travel budget.
    for (int i=0;i<4;++i)
      spare[i]=std::max(.075,reserve[i]-.40*std::abs(target[i]-bounded[i]));
    positive=(upper-bounded).cwiseMin(spare).cwiseMax(0.);
    negative=(bounded-lower).cwiseMin(spare).cwiseMax(0.);
    jac=wrenchScale.cwiseInverse().asDiagonal()*geometry.linearize(bounded)*spare.asDiagonal();
    const Eigen::Matrix<double,6,6> gram=jac*jac.transpose()+
        .004*.004*Eigen::Matrix<double,6,6>::Identity();
    inverse=spare.asDiagonal()*jac.transpose()*gram.ldlt().solve(Eigen::Matrix<double,6,6>::Identity());
  }

  double acceleration(const V3 &horizontal) const {
    const double norm=horizontal.head<2>().norm();
    if (norm<1e-8) return 2.4;
    V6 target=V6::Zero();
    target.head<3>()=geometry.vehicleMass()*(attitude.conjugate()*(horizontal/norm));
    const V6 normalized=target.cwiseQuotient(wrenchScale);
    const V9 response=inverse*normalized;
    if (!response.allFinite()) return 0.;
    const double mismatch=(jac*response.cwiseQuotient(spare)-normalized).norm()/normalized.norm();
    // A damped inverse can return almost no movement for an unavailable
    // direction. In that case a large amount of actuator travel is misleading.
    const double feasibility=std::clamp((.35-mismatch)/.25,0.,1.);
    double available=2.4;
    for (int i=0;i<9;++i) {
      if (response[i]>1e-5) available=std::min(available,positive[i]/response[i]);
      else if (response[i]<-1e-5) available=std::min(available,-negative[i]/response[i]);
    }
    return available*feasibility;
  }

  double speed(const V3 &horizontal) const {
    // Reserve comparable authority for acceleration and for braking.
    return std::min(1.6,.80*std::min(acceleration(horizontal),acceleration(-horizontal)));
  }
};
}  // namespace retarget
