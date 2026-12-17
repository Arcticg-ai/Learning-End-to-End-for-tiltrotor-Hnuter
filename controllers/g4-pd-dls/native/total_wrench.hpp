#pragma once

#include "tracker.hpp"
#include <Eigen/Cholesky>
#include <array>

namespace retarget {
using V6 = Eigen::Matrix<double,6,1>;
using WrenchJacobian = Eigen::Matrix<double,6,9>;

class TotalWrenchPolicy {
  Eigen::Matrix<double,6,21> weights;
  Eigen::Matrix<double,3,31> allocationWeights{Eigen::Matrix<double,3,31>::Zero()};
  V6 scale;
  bool allocationOutput{};

public:
  explicit TotalWrenchPolicy(const Json::Value &spec):scale(row<6>(spec["wrench_scale"])) {
    if (spec["weights"].size()!=6) throw std::runtime_error("Expected six total wrench outputs");
    weights.setZero();
    const auto width=spec["weights"][0].size();
    if (width!=15 && width!=21) throw std::runtime_error("Invalid total wrench observation width");
    if (width==15) {
      for (int i=0;i<6;++i) weights.row(i).head<15>()=row<15>(spec["weights"][i]).transpose();
    } else {
      for (int i=0;i<6;++i) weights.row(i)=row<21>(spec["weights"][i]).transpose();
    }
    if (!weights.allFinite() || !scale.allFinite() || scale.minCoeff()<=0.)
      throw std::runtime_error("Invalid total wrench policy");
    if (spec.isMember("allocation_weights")) {
      const auto &extra=spec["allocation_weights"];
      if (extra.size()!=3) throw std::runtime_error("Expected three allocation preferences");
      for (int i=0;i<3;++i) allocationWeights.row(i)=row<31>(extra[i]).transpose();
      if (!allocationWeights.allFinite()) throw std::runtime_error("Invalid allocation preferences");
      allocationOutput=true;
    }
  }

  bool hasAllocationOutput() const {return allocationOutput;}

  V6 evaluate(const Sample &ref,const State &state,V3 &preference) const {
    const Quaternion inverse=state.attitude.conjugate();
    Eigen::Matrix<double,21,1> observation;
    observation << inverse*(ref.position-state.position),inverse*(ref.velocity-state.velocity),
      axisAngle(inverse*ref.attitude),inverse*(ref.attitude*ref.omega-state.angularWorld),
      inverse*V3::UnitZ(),inverse*ref.velocity,inverse*(ref.attitude*ref.omega);
    preference.setZero();
    if (allocationOutput) {
      Eigen::Matrix<double,31,1> inputs;
      inputs << observation.head<12>(),observation.tail<6>(),state.angle/3.141592653589793,
                state.rate/10.,state.thrust/20.;
      const double activity=std::clamp(2.*ref.velocity.norm()+.5*ref.omega.norm()
          +2.*observation.head<3>().norm()+observation.segment<3>(6).norm()-.04,0.,1.);
      preference=activity*(allocationWeights*inputs).array().tanh().matrix();
    }
    return scale.cwiseProduct((weights*observation).cwiseMax(-1.).cwiseMin(1.));
  }
};

// Solve for all actuator channels from the requested wrench and the preceding
// actuator configuration. No path, reference pose or prepared command is an input.
class TotalWrenchAllocator {
  struct Link {
    int parent,servo;
    Eigen::Matrix3d rotation;
    V3 position,axis,com;
    double mass;
    unsigned descendantsOf;
  };
  struct Rotor {int link; V3 direction; double reaction;};
  struct Frame {Eigen::Matrix3d rotation; V3 origin,com;};
  std::vector<Link> links;
  std::vector<Frame> frames;
  std::array<Rotor,5> rotors;
  std::array<V3,4> axes,origins;
  double mass{};
  V9 last;
  const V6 scale{(V6()<<24.,24.,24.,2.,2.,2.).finished()};
  const V9 stepLimit{(V9()<<V4::Constant(.055),V5::Constant(.8)).finished()};
  const V9 stepScale{(V9()<<V4::Constant(.15),V5::Constant(3.)).finished()};

  V3 updateFrames(const V4 &angles) {
    V3 com=V3::Zero();
    for (size_t i=0;i<links.size();++i) {
      const auto &link=links[i];
      auto &frame=frames[i];
      if (link.parent<0) {
        frame.rotation=link.rotation;
        frame.origin=link.position;
      } else {
        const auto &parent=frames[link.parent];
        frame.rotation=parent.rotation*link.rotation;
        frame.origin=parent.origin+parent.rotation*link.position;
      }
      if (link.servo>=0) {
        axes[link.servo]=frame.rotation*link.axis;
        origins[link.servo]=frame.origin;
        frame.rotation*=Eigen::AngleAxisd(angles[link.servo],link.axis).toRotationMatrix();
      }
      frame.com=frame.origin+frame.rotation*link.com;
      com+=link.mass*frame.com;
    }
    return com/mass;
  }

public:
  V6 model(const V9 &act,WrenchJacobian *jac,V4 *holding,const V3 &gravity) {
    const V3 center=updateFrames(act.head<4>());
    V6 wrench=V6::Zero();
    std::array<V3,4> centerDerivative;
    if (jac) {
      jac->setZero();
      for (int j=0;j<4;++j) {
        centerDerivative[j].setZero();
        for (size_t i=0;i<links.size();++i)
          if (links[i].descendantsOf & (1u<<j))
            centerDerivative[j]+=(links[i].mass/mass)*axes[j].cross(frames[i].com-origins[j]);
      }
    }
    if (holding) holding->setZero();
    for (size_t i=0;i<rotors.size();++i) {
      const auto &rotor=rotors[i];
      const V3 p=frames[rotor.link].com,arm=p-center;
      const V3 direction=frames[rotor.link].rotation*rotor.direction;
      const V3 f=act[4+i]*direction;
      const V3 reaction=rotor.reaction*f;
      wrench.head<3>()+=f;
      wrench.tail<3>()+=arm.cross(f)+reaction;
      if (jac) {
        jac->col(4+i)<<direction,arm.cross(direction)+rotor.reaction*direction;
        for (int j=0;j<4;++j) {
          const bool attached=links[rotor.link].descendantsOf & (1u<<j);
          V3 dp=-centerDerivative[j], df=V3::Zero();
          if (attached) {
            dp+=axes[j].cross(p-origins[j]);
            df=axes[j].cross(f);
          }
          jac->col(j).head<3>()+=df;
          jac->col(j).tail<3>()+=dp.cross(f)+arm.cross(df)+rotor.reaction*df;
        }
      }
      if (holding)
        for (int j=0;j<4;++j)
          if (links[rotor.link].descendantsOf & (1u<<j))
            (*holding)[j]-=axes[j].dot((p-origins[j]).cross(f)+reaction);
    }
    if (holding)
      for (size_t i=0;i<links.size();++i)
        for (int j=0;j<4;++j)
          if (links[i].descendantsOf & (1u<<j))
            (*holding)[j]-=axes[j].dot((frames[i].com-origins[j]).cross(links[i].mass*gravity));
    return wrench;
  }

  V9 changeAllocation(const V9 &x,const V3 &preference,const V9 &lo,const V9 &hi,
                      const V6 &desired,const V3 &gravity) {
    WrenchJacobian jac;
    const V6 start=model(x,&jac,nullptr,gravity);
    const WrenchJacobian scaled=scale.cwiseInverse().asDiagonal()*jac*stepScale.asDiagonal();
    const Eigen::Matrix<double,6,6> gram=scaled*scaled.transpose()+
        .006*.006*Eigen::Matrix<double,6,6>::Identity();
    V9 bias;
    // Left-right preferences in the two tilt stages, plus center-rotor share.
    bias << preference[0],-preference[0],preference[1],-preference[1],
      -.25*preference[2],-.25*preference[2],-.25*preference[2],-.25*preference[2],preference[2];
    const V9 direction=.12*stepScale.asDiagonal()*(bias-scaled.transpose()*gram.ldlt().solve(scaled*bias));
    const double previousError=(desired-start).cwiseQuotient(scale).norm();
    for (double factor:{1.,.5,.25}) {
      const V9 candidate=(x+factor*direction).cwiseMax(lo).cwiseMin(hi);
      const V6 next=model(candidate,nullptr,nullptr,gravity);
      const V6 error=next-start;
      if (error.head<3>().norm()<=.08 && error.tail<3>().norm()<=.008 &&
          (desired-next).cwiseQuotient(scale).norm()<=previousError+.004)
        return candidate;
    }
    return x;
  }

public:
  explicit TotalWrenchAllocator(const Json::Value &geometry) {
    for (const auto &data:geometry["links"]) {
      const auto q=row<4>(data["quat"]);
      const Eigen::Matrix3d r=Quaternion(q[0],q[1],q[2],q[3]).normalized().toRotationMatrix();
      links.push_back({data["parent"].asInt(),data["servo"].asInt(),r,row<3>(data["position"]),
                       row<3>(data["axis"]),row<3>(data["com"]),data["mass"].asDouble(),
                       data["servo_mask"].asUInt()});
      mass+=links.back().mass;
    }
    frames.resize(links.size());
    if (links.empty() || mass<=0. || geometry["rotors"].size()!=rotors.size())
      throw std::runtime_error("Invalid wrench allocation geometry");
    for (Json::ArrayIndex i=0;i<rotors.size();++i) {
      const auto &rotor=geometry["rotors"][i];
      rotors[i]={rotor["link"].asInt(),row<3>(rotor["axis"]),rotor["reaction"].asDouble()};
    }
  }

  void reset(const V9 &initial) {last=initial;}
  const V9 &state() const {return last;}
  double vehicleMass() const {return mass;}

  V6 wrenchAt(const V9 &act,const V3 &gravity,WrenchJacobian *jac=nullptr,V4 *holding=nullptr) {
    return model(act,jac,holding,gravity);
  }

  WrenchJacobian linearize(const V9 &act) {
    WrenchJacobian jac;
    model(act,&jac,nullptr,V3::Zero());
    return jac;
  }

  V9 solve(const V6 &desired,const V3 &gravity,const V9 &lower,const V9 &upper,const V4 &kp,V6 &fit,
           const V3 &preference,V9 &allocationChange) {
    const V9 lo=lower.cwiseMax(last-stepLimit), hi=upper.cwiseMin(last+stepLimit);
    V9 x=last;
    for (int iteration=0;iteration<4;++iteration) {
      WrenchJacobian jac;
      const V6 error=(desired-model(x,&jac,nullptr,gravity)).cwiseQuotient(scale);
      const WrenchJacobian scaled=scale.cwiseInverse().asDiagonal()*jac*stepScale.asDiagonal();
      const Eigen::Matrix<double,6,6> gram=scaled*scaled.transpose()+.035*.035*Eigen::Matrix<double,6,6>::Identity();
      const V9 delta=stepScale.asDiagonal()*scaled.transpose()*gram.ldlt().solve(error);
      V9 candidate=(x+delta).cwiseMax(lo).cwiseMin(hi);
      if ((desired-model(candidate,nullptr,nullptr,gravity)).cwiseQuotient(scale).squaredNorm()>=error.squaredNorm()) {
        candidate=(x+.35*delta).cwiseMax(lo).cwiseMin(hi);
        if ((desired-model(candidate,nullptr,nullptr,gravity)).cwiseQuotient(scale).squaredNorm()>=error.squaredNorm())
          break;
      }
      x=candidate;
    }
    allocationChange.setZero();
    if (!preference.isZero(0.)) {
      const V9 altered=changeAllocation(x,preference,lo,hi,desired,gravity);
      allocationChange=altered-x;
      x=altered;
    }
    V4 holding;
    fit=model(x,nullptr,&holding,gravity);
    last=x;
    x.head<4>()+=holding.cwiseQuotient(kp);
    return x;
  }
};

}  // namespace retarget
