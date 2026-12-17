#pragma once
#include "total_wrench.hpp"
#include <optional>
#include "outer_policy.hpp"
#include "arrival_allocation.hpp"

namespace retarget {

class StressNativeDls {
  template<int Out, int In>
  struct Layer {
    Eigen::Matrix<float,Out,In> weights;
    Eigen::Matrix<float,Out,1> bias;
    explicit Layer(const Json::Value &data) {
      for (int i=0;i<Out;++i) weights.row(i)=row<In>(data["weight"][i]).template cast<float>().transpose();
      bias=row<Out>(data["bias"]).template cast<float>();
    }
    Eigen::Matrix<float,Out,1> operator()(const Eigen::Matrix<float,In,1> &input) const {
      return weights*input+bias;
    }
  };

  struct LearnedHead {
    Layer<128,12> first;
    Layer<128,128> second;
    Layer<54,128> third;
    explicit LearnedHead(const Json::Value &data):first(data[0]),second(data[1]),third(data[2]) {}
    static Eigen::Matrix<float,128,1> activate(const Eigen::Matrix<float,128,1> &x) {
      return (x.array()/(1.f+(-x.array()).exp())).matrix();
    }
    Eigen::Matrix<float,9,1> apply(const Eigen::Matrix<float,12,1> &input, const Eigen::Matrix<float,6,1> &err) const {
      const Eigen::Matrix<float,54,1> y=third(activate(second(activate(first(input)))));
      return Eigen::Map<const Eigen::Matrix<float,9,6,Eigen::RowMajor>>(y.data())*err;
    }
  };

  TotalWrenchAllocator geometry;
  std::optional<LearnedHead> nominal,roll;
  Eigen::Matrix<double,6,21> weights;
  V6 scale;
  V3 center,inertia;
  double mass,accelerationFactor;
  V9 offset,lo,hi;
  V4 kp;
  const V9 unit{(V9()<<V4::Constant(.25),V5::Constant(.5)).finished()};
  const V9 step{(V9()<<V4::Constant(.055),V5::Constant(.8)).finished()};
  const V9 change{(V9()<<V4::Constant(.15),V5::Constant(3.)).finished()};

  V9 increment(const V9 &point, const V3 &gravity, const V6 &desired,double weight) {
    WrenchJacobian jac;
    const V6 available=geometry.model(point,nominal ? nullptr : &jac,nullptr,gravity);
    const V6 error=(desired-available).cwiseQuotient(scale);
    if (nominal) {
      Eigen::Matrix<float,12,1> input;
      input<<point.head<4>().cast<float>(),(point.tail<5>()/14.).cast<float>(),(gravity/9.81).cast<float>();
      const auto err=error.cast<float>().eval();
      Eigen::Matrix<float,9,1> prediction;
      if (weight==0.) prediction=nominal->apply(input,err);
      else if (weight==1.) prediction=roll->apply(input,err);
      else {
        prediction=nominal->apply(input,err);
        prediction+=static_cast<float>(weight)*(roll->apply(input,err)-prediction);
      }
      const V9 delta=change.cwiseProduct(prediction.cast<double>());
      return delta.cwiseMax(-step).cwiseMin(step);
    }
    const WrenchJacobian normalized=scale.cwiseInverse().asDiagonal()*jac*change.asDiagonal();
    Eigen::Matrix<double,6,6> gram=normalized*normalized.transpose();
    gram.diagonal().array()+=.035*.035;
    const V9 delta=change.asDiagonal()*normalized.transpose()*gram.ldlt().solve(error);
    return delta.cwiseMax(-step).cwiseMin(step);
  }

  static double upperRollWeight(const Eigen::Matrix3d &reference) {
    const double tilt=std::clamp((.99-reference(2,2))/.12,0.,1.);
    const double alignment=std::clamp((.22-std::abs(reference(2,0)))/.13,0.,1.);
    const double w=tilt*alignment;
    return w*w*(3.-2.*w);
  }

public:
  void useLearnedHead(const Json::Value &model) {
    nominal.emplace(model["response"]);
    roll.emplace(model["roll_response"]);
  }

  StressNativeDls(const Json::Value &spec,const Json::Value &policy,const Json::Value &manifest,
                  const V4 &servoKp,const V9 &lower,const V9 &upper):
    geometry(spec),scale(row<6>(policy["wrench_scale"])),
    center(row<3>(manifest["base_link_com_urdf_m"])),inertia(row<3>(policy["inertia_diagonal"])),
    mass(policy["mass_kg"].asDouble()),accelerationFactor(policy["acceleration_factor"].asDouble()),
    lo(lower),hi(upper),kp(servoKp) {
    offset<<row<4>(manifest["hover_trim_servos_rad"]),row<5>(manifest["hover_trim_thrusts_N"]);
    for (int i=0;i<6;++i) weights.row(i)=row<21>(policy["weights"][i]).transpose();
  }

  V9 command(const std::array<float,103> &obs,const LearnedOuter *outer=nullptr,V6 *label=nullptr,const Json::Value *options=nullptr) {
    const auto v3=[&](int i) -> V3 {return Eigen::Map<const Eigen::Vector3f>(obs.data()+i).cast<double>();};
    Eigen::Matrix3d actual;
    actual.row(0)=v3(7);
    actual.row(1)=v3(10);
    actual.row(2)=v3(7).cross(v3(10));
    const Eigen::Matrix3d inverse=actual.transpose();
    const Eigen::Matrix3d reference=Quaternion(obs[93],obs[94],obs[95],obs[96]).normalized().toRotationMatrix();
    const Eigen::Matrix3d relative=inverse*reference;
    const V3 omega=inverse*v3(100);
    const V3 com=relative*center;
    const V3 vel=inverse*v3(97)+omega.cross(com);
    const V3 skew=.5*V3(relative(2,1)-relative(1,2),relative(0,2)-relative(2,0),relative(1,0)-relative(0,1));
    const double sin=skew.norm(), cos=.5*(relative.trace()-1.);
    const V3 attitudeError=skew*(sin>1.e-5 ? std::atan2(sin,cos)/sin : 1.);
    double positionGain=1.,velocityGain=1.;
    if (options && !options->empty()) {
      const double error=std::clamp((v3(0).norm()-.03)/.16,0.,1.);
      positionGain+=error*options->get("position_boost",0.).asDouble();
      velocityGain+=error*options->get("velocity_boost",0.).asDouble();
    }
    Eigen::Matrix<double,21,1> features;
    features<<positionGain*v3(0),velocityGain*(vel-v3(28)),attitudeError,omega-5.*v3(31),inverse.col(2),vel,omega;
    V6 desired=scale.cwiseProduct((weights*features).cwiseMax(-1.).cwiseMin(1.));
    const V3 linear=relative*v3(74), angular=relative*v3(77);
    V6 ff;
    ff.head<3>()=accelerationFactor*mass*(linear+angular.cross(com)+omega.cross(omega.cross(com)));
    ff.tail<3>()=accelerationFactor*(angular.cwiseProduct(inertia)+omega.cross(omega.cwiseProduct(inertia)));
    desired+=ff;
    if (outer) {
      double trust=1.;
      if (options && options->isMember("slew_accel")) {
        const double start=(*options)["slew_accel"].asDouble();
        const double span=options->get("slew_span",1.2).asDouble();
        const double rate=options->get("slew_rate",2.3).asDouble();
        const double risk=std::clamp(std::max((angular.norm()-start)/span,(omega.norm()-rate)/.65),0.,1.);
        trust=1.-risk*risk*(3.-2.*risk);
      }
      const V6 adaptive=outer->demand(features,linear,angular,ff,scale);
      desired+=trust*(adaptive-desired);
    }
    if (label) *label=desired;

    const V3 gravity=-9.81*v3(7).cross(v3(10));
    const V9 previous=offset+unit.cwiseProduct(Eigen::Map<const Eigen::Matrix<float,9,1>>(obs.data()+19).cast<double>());
    V4 holding;
    geometry.model(previous,nullptr,&holding,gravity);
    V9 midpoint=previous;
    midpoint.head<4>()-=holding.cwiseQuotient(kp);
    geometry.model(midpoint,nullptr,&holding,gravity);
    V9 baseline=previous;
    baseline.head<4>()-=holding.cwiseQuotient(kp);
    if (options && !options->empty()) {
      const bool inversionGuard=options->get("inversion_guard",false).asBool();
      const double inverted=std::clamp((-.65-reference(2,2))/.23,0.,1.);
      if (!inversionGuard || inverted>0.) {
      V9 lower=lo,upper=hi;
      if (options->get("hold_bias_in_bounds",true).asBool()) {
        lower.head<4>()-=holding.cwiseQuotient(kp);
        upper.head<4>()-=holding.cwiseQuotient(kp);
      }
      // The target can move to the closest feasible point if the previous model trim is already outside.
      const V9 start=baseline.cwiseMax(lower).cwiseMin(upper);
      V9 result=allocateArrival(geometry,start,desired,gravity,scale,change,step,lower,upper,*options);
      geometry.model(result,nullptr,&holding,gravity);
      result.head<4>()+=holding.cwiseQuotient(kp);
      if (inversionGuard && inverted<1.) {
        // Same wrench demand, with no constrained refinement in the interior.
        V9 prior=(baseline+increment(baseline,gravity,desired,upperRollWeight(reference))).cwiseMax(lo).cwiseMin(hi);
        V4 bias;
        geometry.model(prior,nullptr,&bias,gravity);
        prior.head<4>()+=bias.cwiseQuotient(kp);
        const double w=inverted*inverted*(3.-2.*inverted);
        result=prior+w*(result-prior);
      }
      if (options->get("gated",false).asBool()) {
        const V4 joint=offset.head<4>()+Eigen::Map<const Eigen::Vector4f>(obs.data()+3).cast<double>();
        const double margin=(joint-lo.head<4>()).cwiseMin(hi.head<4>()-joint).minCoeff();
        const double rotorMargin=(previous.segment<4>(4)-lo.segment<4>(4)).minCoeff();
        const double bend=std::clamp((.28-margin)/.23,0.,1.);
        const double thrust=std::clamp((4.-rotorMargin)/3.4,0.,1.);
        const double rapid=std::clamp((omega.norm()-1.1)/.85,0.,1.);
        const double activity=std::max({bend,thrust,rapid});
        const double blend=activity*activity*(3.-2.*activity);
        const V9 legacy=command(obs,outer,nullptr,nullptr);
        result=legacy+blend*(result-legacy);
      }
      return result;
      }
    }
    const double weight=upperRollWeight(reference);
    V9 target=(baseline+increment(baseline,gravity,desired,weight)).cwiseMax(lo).cwiseMin(hi);
    const V4 joint=offset.head<4>()+Eigen::Map<const Eigen::Vector4f>(obs.data()+3).cast<double>();
    const double margin=(joint-lo.head<4>()).cwiseMin(hi.head<4>()-joint).minCoeff();
    const double refine=.65*weight*std::clamp((.18-margin)/.14,0.,1.);
    if (refine>0.) {
      const V9 total=(target-baseline+refine*increment(target,gravity,desired,weight)).cwiseMax(-step).cwiseMin(step);
      target=(baseline+total).cwiseMax(lo).cwiseMin(hi);
    }
    geometry.model(target,nullptr,&holding,gravity);
    target.head<4>()+=holding.cwiseQuotient(kp);
    return target;
  }
};

} // namespace retarget
