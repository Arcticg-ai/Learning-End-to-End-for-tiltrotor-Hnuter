// R18 from the original 84-input controller. No ROS, Gazebo or actuator transport.
#pragma once
#include "constants.hpp"
#include "../original/obs_extra.hpp"
#include <onnxruntime_cxx_api.h>
#include <Eigen/Geometry>
#include <stdexcept>
#include <string>
#include <vector>

namespace r18 {
using Joints = std::array<double,4>;
using Actions = std::array<float,9>;
using Observation = std::array<float,84>;
using Quaternion = Eigen::Quaterniond;
using Vector = Eigen::Vector3d;

struct Sample {
  double t;                            // monotonic seconds
  Vector position;                     // world, base origin
  Quaternion attitude;                 // body -> world
  Vector velocity;                     // world, at base link COM
  Vector gyro;                         // body, rad/s
  Joints measured, held;               // measured angles and latched setpoints
  Vector target;
  Quaternion target_attitude;
};

struct Packet {
  Observation obs{};
  Actions action{};
  Joints q{};
  std::array<double,5> thrust_n{};
};

inline void check(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}
inline Quaternion unit(const Quaternion& q) {
  check(std::abs(q.squaredNorm()-1.) < .002, "Invalid quaternion");
  return q.normalized();
}

class Controller {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"r18"};
  Ort::Session session{nullptr};
  Extra84 extra;
  std::array<std::array<float,7>,4> history{};
  Actions previous{};
  bool started=false;
  double previous_time=0.;

  void verify_io() {
    Ort::AllocatorWithDefaultOptions alloc;
    check(session.GetInputCount()==1 && session.GetOutputCount()==1, "Wrong number of tensors");
    check(std::string(session.GetInputNameAllocated(0,alloc).get())=="observations" &&
          std::string(session.GetOutputNameAllocated(0,alloc).get())=="actions", "Incorrect tensor names");
    for (bool is_input : {true,false}) {
      auto type=is_input ? session.GetInputTypeInfo(0) : session.GetOutputTypeInfo(0);
      auto info=type.GetTensorTypeAndShapeInfo();
      auto shape=info.GetShape();
      check(info.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
            shape.size()==2 && (shape[0]==-1 || shape[0]==1) &&
            shape[1]==(is_input ? 84 : 9), "Expected float32 [1,84] to [1,9]");
    }
  }

 public:
  explicit Controller(const std::string& model) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    session=Ort::Session(env,model.c_str(),options);
    verify_io();
    reset();
  }

  void reset() {
    started=false;
    previous.fill(0);
    previous_time=0.;
    extra.reset();
    history={};
  }

  Packet step(const Sample& s) {
    check(std::isfinite(s.t) && s.t>=0., "Invalid sample time");
    check(!started || std::abs((s.t-previous_time)-.01)<=.002, "Expected consecutive 100 Hz samples");
    check(s.position.allFinite() && s.velocity.allFinite() && s.gyro.allFinite() && s.target.allFinite(),
          "Invalid state or reference");
    for (int i=0;i<4;++i) {
      check(std::isfinite(s.measured[i]) && std::isfinite(s.held[i]), "Invalid servo data");
      check(s.measured[i]>=lo[i]-.0001 && s.measured[i]<=hi[i]+.0001 &&
            s.held[i]>=lo[i]-.0001 && s.held[i]<=hi[i]+.0001, "Joint value out of model range");
    }
    Packet pkt;
    auto& o=pkt.obs;
    const Quaternion actual=unit(s.attitude), goal=unit(s.target_attitude);
    const auto inv=actual.conjugate();
    const Vector p=inv*(s.target-s.position), vb=inv*s.velocity;
    const auto body=actual.toRotationMatrix(), delta=(inv*goal).toRotationMatrix();
    int k=0;
    for (double x:p) o[k++]=x;
    for (int i=0;i<4;++i) o[k++]=s.measured[i]-trim[i];
    for (const auto& m:{body,delta})
      for (int i=0;i<2;++i) for (int j=0;j<3;++j) o[k++]=m(i,j);
    for (float a:previous) o[k++]=a;
    for (double x:vb) o[k++]=x;
    for (double x:s.gyro) o[k++]=.2*x;
    for (int i=0;i<k;++i) {
      check(std::isfinite(o[i]),"Non-finite input");
      o[i]=std::clamp(o[i],-100.f,100.f);
    }
    std::array<float,7> now{o[3],o[4],o[5],o[6],o[31],o[32],o[33]};
    if (!started) history.fill(now);
    for (const auto& row:history) for (auto v:row) o[k++]=v;
    // Commit observer state only after successful inference.
    auto next=extra;
    next.update(o.data(),trim,s.held,vel,{s.target.x(),s.target.y(),s.target.z()},
                {goal.w(),goal.x(),goal.y(),goal.z()});
    for (float x:o) check(std::isfinite(x),"Non-finite observation");
    const std::array<int64_t,2> shape{1,84};
    auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    auto tensor=Ort::Value::CreateTensor<float>(memory,o.data(),o.size(),shape.data(),shape.size());
    const char* inputs[]={"observations"};
    const char* outputs[]={"actions"};
    auto result=session.Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
    check(result[0].GetTensorTypeAndShapeInfo().GetShape()==std::vector<int64_t>({1,9}),"Bad action shape");
    const auto* raw=result[0].GetTensorData<float>();
    for (int i=0;i<9;++i) {
      check(std::isfinite(raw[i]),"Non-finite action");
      pkt.action[i]=std::clamp(raw[i],-100.f,100.f);
      if (i<4) pkt.q[i]=std::clamp(trim[i]+.25*pkt.action[i],lo[i],hi[i]);
      else pkt.thrust_n[i-4]=std::clamp(thrust[i-4]+.5*pkt.action[i],min_n[i-4],max_n[i-4]);
    }
    for (int i=3;i>0;--i) history[i]=history[i-1];
    history[0]=now;
    previous=pkt.action;
    previous_time=s.t;
    extra=next;
    started=true;
    return pkt;
  }
};
}  // namespace r18
