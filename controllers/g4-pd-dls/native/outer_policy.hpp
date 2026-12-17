#pragma once

namespace retarget {

class LearnedOuter {
  Eigen::Matrix<double,6,21> teacherFit;
  Eigen::Matrix<double,8,4> parameters;

public:
  explicit LearnedOuter(const Json::Value &spec) {
    for (int i=0;i<6;++i) teacherFit.row(i)=row<21>(spec["warm_weights"][i]).transpose();
    for (int i=0;i<8;++i) parameters.row(i)=row<4>(spec["adaptation"][i]).transpose();
  }

  V6 demand(const Eigen::Matrix<double,21,1> &features, const V3 &linear, const V3 &angular,
            const V6 &ff, const V6 &scale) const {
    const V3 vref=features.segment<3>(15), wref=features.tail<3>();
    const double lin=std::min(vref.norm()/.85,3.);
    const double rot=std::min(wref.norm()/1.2,3.);
    const double activity=std::clamp((std::max(lin,rot)-.33)/.67,0.,1.);
    const double amount=activity*activity*(3.-2.*activity);
    const Eigen::Vector4d inputs(1.,.5*lin,.5*rot,lin*rot/4.);
    const Eigen::Matrix<double,8,1> response=amount*(parameters*inputs).array().tanh().matrix();
    Eigen::Matrix<double,21,1> adjusted=features;
    adjusted.head<3>()=(1.+.70*response[0])*features.head<3>()+.20*response[6]*vref;
    adjusted.segment<3>(3)=(1.+.65*response[1])*features.segment<3>(3)+.20*response[6]*linear;
    adjusted.segment<3>(6)=(1.+.60*response[2])*features.segment<3>(6)+.18*response[7]*wref;
    adjusted.segment<3>(9)=(1.+.65*response[3])*features.segment<3>(9)+.18*response[7]*angular;
    V6 result=scale.cwiseProduct((teacherFit*adjusted).cwiseMax(-1.).cwiseMin(1.));
    result.head<3>()+=(1.+.55*response[4])*ff.head<3>();
    result.tail<3>()+=(1.+.55*response[5])*ff.tail<3>();
    return result;
  }
};

} // namespace retarget
