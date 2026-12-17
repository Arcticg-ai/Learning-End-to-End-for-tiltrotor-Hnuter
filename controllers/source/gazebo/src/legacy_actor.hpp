#pragma once

#include "tracker.hpp"
#include "corrective_joint_observer.hpp"
#include "../gazebo_84_validation/obs_extra.hpp"

#include <onnxruntime_cxx_api.h>
#include <array>
#include <optional>

namespace retarget {
// The frozen R18 input layout used by neural84.cpp, with ideal Gazebo measurements.
class LegacyActor {
  using ReferenceRates=Eigen::Matrix<double,6,1>;
  Ort::Env environment{ORT_LOGGING_LEVEL_WARNING,"hnuter-direct-comparison"};
  Ort::Session session{nullptr};
  std::string inputName, outputName, observerInputName, observerContract, offsetOutputName;
  int64_t inputWidth{};
  bool corrective{},observerInput{},wrenchOutput{};
  std::optional<CorrectiveJointObserver> observer;
  std::optional<CorrectiveModelJointObserver> modelObserver;
  bool alignedActuatorClock{};
  bool referenceAcceleration{};
  bool componentProbe{};
  bool previousReferenceReady{};
  ReferenceRates previousReferenceRates=ReferenceRates::Zero();
  int gyroDelayTicks{};
  V3 previousBodyGyro=V3::Zero();
  std::array<std::array<float,7>,4> history{};
  std::array<float,9> lastAction{};
  std::array<double,4> jointTrim{},velocityScale{};
  V5 thrustTrim;
  Extra84 extra;
  bool ready{};

 public:
  explicit LegacyActor(const Json::Value &manifest) : inputWidth(103) {
    for (int i=0;i<4;++i) {
      jointTrim[i]=manifest["hover_trim_servos_rad"][i].asDouble();
      velocityScale[i]=manifest["signal_velocity_reference_rad_s"][i].asDouble();
    }
    thrustTrim=row<5>(manifest["hover_trim_thrusts_N"]);
  }

  LegacyActor(const std::string &onnx,const Json::Value &manifest,bool wrench=false) : LegacyActor(manifest) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1); options.SetInterOpNumThreads(1);
    session=Ort::Session(environment,onnx.c_str(),options);
    Ort::AllocatorWithDefaultOptions allocator;
    inputName=session.GetInputNameAllocated(0,allocator).get();
    outputName=session.GetOutputNameAllocated(0,allocator).get();
    auto in=session.GetInputTypeInfo(0); auto dim=in.GetTensorTypeAndShapeInfo().GetShape();
    if (dim.size()!=2 || (dim[1]!=84 && dim[1]!=90 && dim[1]!=103))
      throw std::runtime_error("Expected an 84-input goal, 90-input path or corrective, or 103-input Isaac precision actor");
    inputWidth=dim[1];
    wrenchOutput=wrench;
    if (wrench && (inputWidth!=103 || session.GetOutputCount()!=1 || outputName!="body_wrench" ||
                   session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape().size()!=2 ||
                   session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape()[1]!=6))
      throw std::runtime_error("Expected the 103-input, 6-output body wrench graph");
    if (tracksReference()) {
      const auto metadata=session.GetModelMetadata();
      const auto layout=metadata.LookupCustomMetadataMapAllocated("observation_interface",allocator);
      corrective=inputWidth==90 && layout && std::string(layout.get())=="hnuter_corrective_isaac90_v1";
      componentProbe=tracksIsaacPrecision() && layout &&
        std::string(layout.get())=="hnuter_isaac_precision_component_probe_v1";
      referenceAcceleration=componentProbe || (tracksIsaacPrecision() && layout &&
        std::string(layout.get())=="hnuter_isaac_precision_reference_accel_v2");
      const char *expected=tracksIsaacPrecision() ? precisionInterface() :
        (corrective ? "hnuter_corrective_isaac90_v1" : "hnuter_path_tracking_v1");
      if (!layout || std::string(layout.get())!=expected)
        throw std::runtime_error(std::string("The actor must declare observation_interface=")+expected);
      const auto acceleration=metadata.LookupCustomMetadataMapAllocated("reference_acceleration",allocator);
      if (referenceAcceleration != bool(acceleration) ||
          (acceleration && std::string(acceleration.get())!="reference_body_velocity_difference_100hz_v1"))
        throw std::runtime_error("Unexpected actor reference acceleration contract");
      const auto feedback=metadata.LookupCustomMetadataMapAllocated("joint_feedback",allocator);
      if (feedback) {
        observerContract=feedback.get();
        if (!corrective || (observerContract!="causal_position_observer_v1" && !usesCorrectiveModelObserver()))
          throw std::runtime_error("Unexpected ONNX joint-feedback contract");
        observerInput=true;
      }
    }
    if (session.GetInputCount()!=(observerInput ? 2u : 1u))
      throw std::runtime_error("ONNX inputs disagree with the declared joint-feedback contract");
    if (observerInput) {
      observerInputName=session.GetInputNameAllocated(1,allocator).get();
      const auto type=session.GetInputTypeInfo(1);
      const auto shape=type.GetTensorTypeAndShapeInfo();
      if (observerInputName!="joint_velocity_rad_s" || shape.GetShape()!=std::vector<int64_t>{1,4}
          || shape.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected joint_velocity_rad_s float32 [1,4]");
    }
    if (usesCorrectiveModelObserver()) {
      if (session.GetOutputCount()!=2) throw std::runtime_error("Expected the onboard joint equilibrium offset");
      offsetOutputName=session.GetOutputNameAllocated(1,allocator).get();
      const auto type=session.GetOutputTypeInfo(1);
      const auto shape=type.GetTensorTypeAndShapeInfo();
      if (offsetOutputName!="joint_equilibrium_offset_rad" || shape.GetShape()!=std::vector<int64_t>{1,4}
          || shape.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected joint_equilibrium_offset_rad float32 [1,4]");
    }
  }

  void reset() {
    ready=false; lastAction.fill(0.f); extra.reset(); previousBodyGyro.setZero(); observer.reset(); modelObserver.reset();
    previousReferenceReady=false;
  }

  bool tracksReference() const { return inputWidth==90 || tracksIsaacPrecision(); }

  bool tracksIsaacPrecision() const { return inputWidth==103; }

  const char *precisionInterface() const {
    if (componentProbe) return "hnuter_isaac_precision_component_probe_v1";
    return referenceAcceleration ? "hnuter_isaac_precision_reference_accel_v2" : "hnuter_isaac_precision_v1";
  }

  bool usesComponentProbe() const { return componentProbe; }

  bool tracksCorrective() const { return corrective; }

  bool usesCorrectiveObserver() const { return observerInput; }
  bool usesCorrectiveModelObserver() const { return observerContract=="causal_model_joint_observer_v1"; }
  const std::string &correctiveObserverContract() const { return observerContract; }

  void setCorrectiveObserver(const CorrectiveObserverSettings &settings) {
    if (!usesCorrectiveObserver() || usesCorrectiveModelObserver())
      throw std::runtime_error("The actor has no corrective joint observer input");
    observer.emplace(settings,velocityScale);
  }

  void setCorrectiveModelObserver(const CorrectiveModelObserverSettings &settings) {
    if (!usesCorrectiveModelObserver())
      throw std::runtime_error("The actor has no model-based joint observer input");
    modelObserver.emplace(settings,velocityScale);
  }

  const CorrectiveJointObserver &correctiveObserver() const { return observer.value(); }
  const CorrectiveModelJointObserver &correctiveModelObserver() const { return modelObserver.value(); }

  int64_t observationWidth() const { return inputWidth; }

  void setPrecisionGyroDelay(int ticks) {
    if (!tracksIsaacPrecision() || (ticks!=0 && ticks!=1))
      throw std::runtime_error("precision_gyro_delay_ticks requires the 103-input precision actor and a value of 0 or 1");
    gyroDelayTicks=ticks;
  }

  int precisionGyroDelay() const { return gyroDelayTicks; }

  void setPrecisionAlignedActuatorClock(bool enabled) {
    if (!tracksIsaacPrecision())
      throw std::runtime_error("precision_aligned_actuator_clock requires the 103-input precision actor");
    alignedActuatorClock=enabled;
  }

  bool precisionAlignedActuatorClock() const { return alignedActuatorClock; }

  std::array<float,84> observe(const V3 &target,const Quaternion &targetQ,const State &state,const V4 &held,
                              bool stationary=true) {
    std::array<float,84> obs{};
    const Quaternion inv=state.attitude.conjugate();
    const V3 p=inv*(target-state.position), v=inv*state.velocity, measuredGyro=inv*state.angularWorld;
    const V3 omega=gyroDelayTicks ? previousBodyGyro : measuredGyro;
    previousBodyGyro=measuredGyro;
    const auto r=state.attitude.toRotationMatrix(), g=(inv*targetQ).toRotationMatrix();
    int at=0;
    for (double x:p) obs[at++]=x;
    for (int i=0;i<4;++i) obs[at++]=state.angle[i]-jointTrim[i];
    for (const auto &m:{r,g}) for (int i=0;i<2;++i) for (int j=0;j<3;++j) obs[at++]=m(i,j);
    for (float x:lastAction) obs[at++]=x;
    for (double x:v) obs[at++]=x;
    for (double x:omega) obs[at++]=.2*x;
    for (int i=0;i<at;++i) obs[i]=std::clamp(obs[i],-100.f,100.f);
    std::array<float,7> current{};
    for (int i=0;i<4;++i) current[i]=obs[3+i];
    for (int i=0;i<3;++i) current[4+i]=obs[31+i];
    if (!ready) {history.fill(current); ready=true;}
    for (const auto &step:history) for (float x:step) obs[at++]=x;
    for (int h=3;h>0;--h) history[h]=history[h-1];
    history[0]=current;
    extra.update(obs.data(),jointTrim,{held[0],held[1],held[2],held[3]},velocityScale,
                 {target.x(),target.y(),target.z()},{targetQ.w(),targetQ.x(),targetQ.y(),targetQ.z()},stationary);
    return obs;
  }

  V9 normalized(const V9 &physical) const {
    V9 value;
    for (int i=0;i<4;++i) value[i]=(physical[i]-jointTrim[i])/.25;
    value.tail<5>()=(physical.tail<5>()-thrustTrim)/.5;
    return value.cwiseMax(-100.).cwiseMin(100.);
  }

  void remember(const V9 &physical) {
    const V9 value=normalized(physical);
    for (int i=0;i<9;++i) lastAction[i]=value[i];
  }

  V9 command(const V3 &target,const Quaternion &targetQ,const State &state,const V4 &held) {
    return infer(observe(target,targetQ,state,held));
  }

  std::array<float,90> observeReference(const Sample &ref,const State &state,const V4 &held) {
    const bool stationary=ref.velocity.norm()<.05 && ref.omega.norm()<.1;
    const auto base=observe(ref.position,ref.attitude,state,held,stationary);
    const Quaternion inverse=state.attitude.conjugate();
    const V3 linear=inverse*ref.velocity;
    const V3 angular=.2*(inverse*(ref.attitude*ref.omega));
    std::array<float,90> obs{};
    std::copy(base.begin(),base.end(),obs.begin());
    // Position, attitude and both velocity errors use the current body axes.
    for (int i=0;i<3;++i) {
      obs[84+i]=linear[i];
      obs[87+i]=angular[i];
      obs[28+i]=obs[84+i]-base[28+i];
      obs[31+i]=obs[87+i]-base[31+i];
    }
    return obs;
  }

  std::array<float,90> observeIsaacReference(const V13 &reference,const State &state,const V4 &held) {
    const V3 position=reference.head<3>(), velocity=reference.segment<3>(7), omega=reference.tail<3>();
    const Quaternion attitude=Quaternion(reference[3],reference[4],reference[5],reference[6]).normalized();
    const bool stationary=velocity.norm()<.05 && omega.norm()<.1;
    const auto base=observe(position,attitude,state,held,stationary);
    const auto inverse=state.attitude.conjugate();
    const V3 linear=inverse*velocity, angular=inverse*omega;
    std::array<float,90> obs{};
    std::copy(base.begin(),base.end(),obs.begin());
    for (int i=0;i<3;++i) {
      obs[84+i]=linear[i];
      obs[87+i]=angular[i];
    }
    return obs;
  }

  std::array<float,103> observeIsaacPrecision(const V13 &reference,const State &state,const V4 &held,
                                             bool usePwmTarget=false) {
    const auto base=observeIsaacReference(reference,state,held);
    std::array<float,103> obs{};
    std::copy(base.begin(),base.end(),obs.begin());
    if (alignedActuatorClock)
      for (int i=0;i<4;++i) obs[19+i]=std::clamp((held[i]-jointTrim[i])/.25,-100.,100.);
    if (usePwmTarget) {
      if (!alignedActuatorClock) throw std::runtime_error("PWM observation requires the aligned actuator clock");
      for (int i=0;i<4;++i) obs[3+i]=.25f*obs[19+i];
    }
    for (int i=0;i<13;++i) obs[90+i]=reference[i];
    injectReferenceAcceleration(obs,reference);
    return obs;
  }

  void injectReferenceAcceleration(std::array<float,103> &obs,const V13 &reference) {
    if (!referenceAcceleration) return;
    const ReferenceRates rates=reference.tail<6>();
    ReferenceRates acceleration=ReferenceRates::Zero();
    if (previousReferenceReady) acceleration=100.*(rates-previousReferenceRates);
    const Quaternion orientation(reference[3],reference[4],reference[5],reference[6]);
    const Quaternion inverse=orientation.normalized().conjugate();
    const V3 linear=inverse*acceleration.head<3>(), angular=inverse*acceleration.tail<3>();
    for (int i=0;i<3;++i) {
      obs[74+i]=linear[i];
      obs[77+i]=angular[i];
    }
    previousReferenceRates=rates;
    previousReferenceReady=true;
  }

  std::array<float,90> observeCorrective(const V13 &reference,const State &state,const V4 &held,
                                        const Quaternion &initialReferenceAttitude) {
    auto obs=observeIsaacReference(reference,state,held);
    const auto rotation=initialReferenceAttitude.toRotationMatrix();
    Eigen::Vector2d heading=rotation.col(0).head<2>();
    // Isaac chooses the projected lateral axis when the nose is near vertical.
    if (heading.norm()<=.1) heading=Eigen::Vector2d(rotation(1,1),-rotation(0,1));
    heading.normalize();
    for (int i=0;i<3;++i) {
      const float x=obs[7+i], y=obs[10+i];
      obs[7+i]=heading.x()*x+heading.y()*y;
      obs[10+i]=-heading.y()*x+heading.x()*y;
    }
    return obs;
  }

  template<size_t N> V9 infer(std::array<float,N> obs,const V4 *held=nullptr) {
    if (!session || wrenchOutput || static_cast<int64_t>(N)!=inputWidth)
      throw std::runtime_error("Actor inference requires a loaded model with the matching observation width");
    const auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    const std::array<int64_t,2> shape{1,static_cast<int64_t>(N)};
    std::array<Ort::Value,2> tensors{
      Ort::Value::CreateTensor<float>(memory,obs.data(),obs.size(),shape.data(),shape.size()),Ort::Value{nullptr}};
    std::array<float,4> rates{};
    const char *inputs[]={inputName.c_str(),observerInputName.c_str()}, *outputs[]={outputName.c_str()};
    if (observerInput) {
      const std::array<int64_t,2> rateShape{1,4};
      tensors[1]=Ort::Value::CreateTensor<float>(memory,rates.data(),rates.size(),rateShape.data(),rateShape.size());
      if (usesCorrectiveModelObserver()) {
        if (!held) throw std::runtime_error("The model observer requires the current held servo command");
        const char *offsetOutput[]={offsetOutputName.c_str()};
        const auto evaluated=session.Run(Ort::RunOptions{nullptr},inputs,tensors.data(),2,offsetOutput,1);
        std::array<float,4> offset{},measurement{},heldCommand{};
        std::copy_n(evaluated[0].template GetTensorData<float>(),4,offset.begin());
        for (int i=0;i<4;++i) {
          measurement[i]=obs[3+i]+static_cast<float>(jointTrim[i]);
          heldCommand[i]=(*held)[i];
        }
        rates=modelObserver.value().update(measurement,heldCommand,offset);
      } else {
        rates=observer.value().update(obs.data()+3);
      }
    }
    const auto evaluated=session.Run(Ort::RunOptions{nullptr},inputs,tensors.data(),observerInput ? 2 : 1,outputs,1);
    const float *value=evaluated[0].template GetTensorData<float>();
    V9 physical;
    for (int i=0;i<9;++i) {
      const float action=corrective ? value[i] : std::clamp(value[i],-100.f,100.f);
      if (!corrective) lastAction[i]=action;
      physical[i]=i<4 ? jointTrim[i]+.25*action : thrustTrim[i-4]+.5*action;
    }
    return physical;
  }

  Eigen::Matrix<double,6,1> inferWrench(std::array<float,103> obs) {
    if (!wrenchOutput) throw std::runtime_error("Expected a body wrench session");
    const auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    const std::array<int64_t,2> shape{1,103};
    const auto tensor=Ort::Value::CreateTensor<float>(memory,obs.data(),obs.size(),shape.data(),shape.size());
    const char *inputs[]={inputName.c_str()}, *outputs[]={outputName.c_str()};
    const auto evaluated=session.Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
    return Eigen::Map<const Eigen::Matrix<float,6,1>>(evaluated[0].GetTensorData<float>()).cast<double>();
  }
};
}  // namespace retarget
