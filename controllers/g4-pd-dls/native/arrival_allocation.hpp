#pragma once

namespace retarget {

// Solve the damped linearized wrench fit with actuator and per-tick bounds inside the fit.
inline V9 boxWrenchFit(const WrenchJacobian &a, const V6 &error, const V9 &lo,
                       const V9 &hi, double damping) {
  Eigen::Matrix<double,6,6> gram=a*a.transpose();
  gram.diagonal().array()+=damping*damping;
  V9 x=(a.transpose()*gram.ldlt().solve(error)).cwiseMax(lo).cwiseMin(hi);
  V6 residual=error-a*x;
  const V9 diagonal=a.colwise().squaredNorm().transpose().array()+damping*damping;
  for (int sweep=0;sweep<14;++sweep) {
    for (int i=0;i<9;++i) {
      const int j=sweep%2 ? 8-i : i;
      const double change=(a.col(j).dot(residual)-damping*damping*x[j])/diagonal[j];
      const double next=std::clamp(x[j]+change,lo[j],hi[j]);
      residual-=(next-x[j])*a.col(j);
      x[j]=next;
    }
  }
  return x;
}

inline V9 allocateArrival(TotalWrenchAllocator &geometry, const V9 &base, const V6 &desired,
                          const V3 &gravity, const V6 &scale, const V9 &change, const V9 &step,
                          const V9 &lo, const V9 &hi, const Json::Value &options) {
  const int iterations=options.get("fit_iterations",1).asInt();
  const double torqueWeight=options.get("torque_weight",1.).asDouble();
  const double verticalWeight=options.get("vertical_weight",1.).asDouble();
  const double damping=options.get("damping",.035).asDouble();
  const V9 low=(lo-base).cwiseMax(-step), high=(hi-base).cwiseMin(step);
  const V3 direction=gravity.normalized();
  Eigen::Matrix<double,6,6> objective=Eigen::Matrix<double,6,6>::Identity();
  objective.topLeftCorner<3,3>()+=(verticalWeight-1.)*direction*direction.transpose();
  objective.bottomRightCorner<3,3>()*=torqueWeight;
  objective=objective*scale.cwiseInverse().asDiagonal();
  V9 chosen=base.cwiseMax(lo).cwiseMin(hi);
  for (int i=0;i<iterations;++i) {
    WrenchJacobian derivative;
    const V6 error=objective*(desired-geometry.model(chosen,&derivative,nullptr,gravity));
    const WrenchJacobian j=objective*derivative*change.asDiagonal();
    const V9 delta=boxWrenchFit(j,error,(low+base-chosen).cwiseQuotient(change),
                              (high+base-chosen).cwiseQuotient(change),damping).cwiseProduct(change);
    const V9 proposed=chosen+delta;
    if ((objective*(desired-geometry.model(proposed,nullptr,nullptr,gravity))).squaredNorm()<=error.squaredNorm())
      chosen=proposed;
    else {
      const V9 half=chosen+.5*delta;
      if ((objective*(desired-geometry.model(half,nullptr,nullptr,gravity))).squaredNorm()<error.squaredNorm())
        chosen=half;
    }
  }
  return chosen;
}

}  // namespace retarget
