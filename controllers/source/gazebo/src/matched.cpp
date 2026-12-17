#include "tracker.hpp"
#include "native_dls.hpp"
#include <chrono>
#include "pwm_servo_response.hpp"
#ifdef HNUTER_ONLINE_TRAJECTORY
#include "online_trajectory.hpp"
#endif
#ifdef HNUTER_WRENCH_POLICY
#include "wrench_policy.hpp"
#endif
#ifdef HNUTER_TOTAL_WRENCH
#include "total_wrench.hpp"
#endif
#ifdef HNUTER_NEURAL_ALLOC
#include "neural_allocation.hpp"
#endif
#ifdef HNUTER_DIRECT_COMPARE
#include "legacy_actor.hpp"
#include "action_anchor.hpp"
#include "corrective_policy_sensor.hpp"
#include "gamepad_reference.hpp"
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
#include "arrival_handoff.hpp"
#endif

#include <gz/plugin/Register.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/Events.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/Actuators.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <gz/sim/components/JointForceCmd.hh>
#include <gz/sim/components/JointPosition.hh>
#include <gz/sim/components/JointVelocity.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>

namespace retarget {
using namespace gz;
using namespace gz::sim;

static V3 vector(const math::Vector3d &v) {return {v.X(),v.Y(),v.Z()};}
static Quaternion rotation(const math::Quaterniond &q) {return {q.W(),q.X(),q.Y(),q.Z()};}
static math::Vector3d gzVector(const V3 &v) {return {v.x(),v.y(),v.z()};}
static math::Quaterniond gzRotation(const Quaternion &q) {return {q.w(),q.x(),q.y(),q.z()};}
static Json::Value read(const std::string &path) {
  std::ifstream f(path); Json::Value value;
  if (!f) throw std::runtime_error("Cannot open "+path);
  f>>value;
  return value;
}

struct ValidationPulse {
  int64_t tick{-1};
  V3 position{V3::Zero()}, linearVelocity{V3::Zero()}, angularVelocityBody{V3::Zero()};
  Quaternion attitude{Quaternion::Identity()};
};

class GazeboTracker final: public System, public ISystemConfigure, public ISystemPreUpdate {
  Model model;
  Link base;
  EventManager *events{};
  std::array<Entity,4> servos{};
  std::array<Entity,5> motors{};
  std::vector<Plan> plans;
  std::vector<ValidationPulse> pulses;
  V3 centerOfMass;
  V4 kp,kd,kdOverKp,effortMax,held;
  std::optional<PwmServoResponse> pwmResponse;
  Json::Value pwmProfile;
  V4 lastServoEffort=V4::Zero();
  V5 motorCoefficient,slowdown,direction;
  V9 minCmd,maxCmd,previous,raw;
  std::ofstream samples,actuators,pulseTrace,timing;
  std::optional<StressNativeDls> stressDls;
  bool compareShadow{};
  std::vector<std::optional<LearnedOuter>> outerVariants;
  std::ofstream outerCapture;
  std::vector<Json::Value> arrivalOptions;

  std::string output;
  size_t index{};
  uint64_t caseStart{};
  long holdSteps{};
  V3 priorVelocity=V3::Zero();
  V5 priorThrust=V5::Zero();

  std::ofstream gainLog;
  bool useHead=false;
  double W0[16][6], b0[16], w2[16], b2;
  double predictGain(double angle,double rate,double pending,int joint) const {
    const double x[6]={angle/3.,rate/3.,pending/.055,std::abs(rate)/3.,std::abs(pending)/.055,joint<2?1.:-1.};
    double z=b2;
    for(int i=0;i<16;++i){
      double h=b0[i];
      for(int r=0;r<6;++r)h+=x[r]*W0[i][r];
      z+=w2[i]*std::tanh(h);
    }
    return .6*(1.+std::tanh(z));
  }
  std::ifstream diagNoise;
  int option(const char *name,int fallback=0) {
    const char* text=std::getenv(name);
    return text ? std::atoi(text) : fallback;
  }

  bool started{},clearReset{},clearPulse{},nextCase{},failed{},finished{};
  Json::Value failures{Json::arrayValue};
  const double pi=std::acos(-1.);
#ifdef HNUTER_ONLINE_TRAJECTORY
  std::unique_ptr<OnlineTrajectory> trajectory;
  std::ofstream trajectoryLog;
#endif
#ifdef HNUTER_WRENCH_POLICY
  std::unique_ptr<WrenchPolicy> wrenchPolicy;
  std::vector<ScheduledAllocation> allocations;
  std::ofstream wrenchLog;
#endif
#ifdef HNUTER_TOTAL_WRENCH
  std::unique_ptr<TotalWrenchPolicy> totalPolicy;
  std::unique_ptr<TotalWrenchAllocator> totalAllocator;
  std::ofstream totalLog;
  V4 initialGimbal;
  bool disturbance{};
#endif
#ifdef HNUTER_NEURAL_ALLOC
  std::unique_ptr<NeuralAllocation> learnedAllocation;
  std::ofstream allocationSamples;
  bool recordAllocation{},stopOnFailure{};
#endif
#ifdef HNUTER_DIRECT_COMPARE
  std::unique_ptr<LegacyActor> direct,precisionTeacherObserver,precisionTeacherStudent;
  std::unique_ptr<LinuxGamepad> gamepad;
  GamepadReference gamepadReference;
  bool restartWasDown{},gustWasDown{},plotWasDown{};
  uint64_t flightEpoch{},plotToggles{};
  uint64_t scheduledGustTick{};
  unsigned gustTicks{};
  std::optional<CorrectivePolicySensorSettings> gamepadSensorSettings;
  bool compactFlightTelemetry{},endFlightOnFailure{};
  std::vector<int64_t> precisionPureTakeoverTicks;
  bool precisionPureTakeoverMode{};
  bool directFollowReference{};
  bool feedforwardOnly{};
  bool referenceTrackingActor{},recordReference{};
  ActionAnchor actionAnchor;
  std::optional<ActionAnchor::Mode> actionAnchorMode;
  bool usePwmTarget{};
  bool precisionRj1LatchAverage{},haveRj1RawLatch{};
  bool precisionStudentGate{},precisionStudentTightGate{};
  bool precisionRecoveryCollection{};
  bool precisionRecovering{};
  unsigned precisionRecoveryStableTicks{};
  double previousRj1RawLatch{};
  static constexpr int rj1Channel=2;
  std::ofstream referenceTrace,observerTrace,precisionTeacherTrace,policyMeasurementTrace;
  std::vector<std::optional<CorrectivePolicySensorSettings>> policySensorSettings;
  std::optional<CorrectivePolicySensor> policySensor;
  bool recordsPolicyMeasurement{};
  std::vector<std::optional<CorrectiveObserverSettings>> observerSettings;
  std::vector<std::optional<CorrectiveModelObserverSettings>> modelObserverSettings;

  static CorrectivePolicySensorSettings parsePolicySensor(const Json::Value &profile) {
    if (profile["contract"].asString()!=correctivePolicySensorContract || !profile["delay_steps"].isInt()
        || !profile["seed"].isUInt64())
      throw std::runtime_error("Invalid corrective policy sensor profile");
    const std::array<const char *,5> fields{"joint_noise_deg","position_noise_m","attitude_noise_deg",
                                           "linear_velocity_noise_m_s","angular_velocity_noise_rad_s"};
    std::array<double,5> noise;
    for (std::size_t i=0;i<fields.size();++i) {
      if (!profile[fields[i]].isNumeric()) throw std::runtime_error("Incomplete corrective policy sensor profile");
      noise[i]=profile[fields[i]].asDouble();
    }
    return {profile["delay_steps"].asInt(),noise[0],noise[1],noise[2],noise[3],noise[4],profile["seed"].asUInt64()};
  }

  static CorrectiveModelObserverSettings parseModelObserver(const Json::Value &coefficients) {
    using Settings=CorrectiveModelObserverSettings;
    auto vec=[](const Json::Value &item) {
      const auto values=row<2>(item);
      if (!values.allFinite()) throw std::runtime_error("Invalid model observer coefficients");
      return Settings::Vector{static_cast<float>(values[0]),static_cast<float>(values[1])};
    };
    auto matrix=[&](const Json::Value &item) {
      if (!item.isArray() || item.size()!=2) throw std::runtime_error("Invalid model observer transition");
      return Settings::Matrix{vec(item[0]),vec(item[1])};
    };
    for (const char *field:{"age_transition","remaining_transition","age_command","remaining_command","innovation"})
      if (!coefficients[field].isArray() || coefficients[field].size()!=4)
        throw std::runtime_error("Expected four model observer channels");
    Settings out;
    for (int i=0;i<4;++i) {
      out.channels[i]={matrix(coefficients["age_transition"][i]),matrix(coefficients["remaining_transition"][i]),
        vec(coefficients["age_command"][i]),vec(coefficients["remaining_command"][i]),vec(coefficients["innovation"][i])};
    }
    return out;
  }
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
  ArrivalHandoff handoff;
  bool hybrid{},recordTeacher{};
  double holdWeight{};
  std::ofstream handoffLog,demonstrations;
#endif

  template<typename Component, typename Data>
  void write(EntityComponentManager &ecm,Entity id,const Data &value) {
    if (auto c=ecm.Component<Component>(id)) c->Data()=value;
    else ecm.CreateComponent(id,Component(value));
  }

  void motorTarget(EntityComponentManager &ecm,const V5 &thrust) {
    msgs::Actuators values;
    for (int i=0;i<5;++i) values.add_velocity(std::copysign(std::sqrt(std::abs(thrust[i])/motorCoefficient[i]),thrust[i]));
    write<components::Actuators>(ecm,model.Entity(),values);
  }

  void clearVelocityCommands(EntityComponentManager &ecm) {
    ecm.RemoveComponent<components::LinearVelocityCmd>(base.Entity());
    ecm.RemoveComponent<components::AngularVelocityCmd>(base.Entity());
  }

  void applyPulse(EntityComponentManager &ecm,const State &current,const ValidationPulse &pulse) {
    const V3 position=current.position+pulse.position;
    const Quaternion attitude=(current.attitude*pulse.attitude).normalized();
    const V3 angular=current.angularWorld+attitude*pulse.angularVelocityBody;
    const V3 velocity=current.velocity+pulse.linearVelocity-angular.cross(attitude*centerOfMass);
    model.SetWorldPoseCmd(ecm,math::Pose3d(gzVector(position),gzRotation(attitude)));
    // Gazebo resolves link-frame velocity commands against the pre-step link pose.
    base.SetLinearVelocity(ecm,gzVector(current.attitude.conjugate()*velocity));
    base.SetAngularVelocity(ecm,gzVector(current.attitude.conjugate()*angular));
    clearPulse=true;
  }

  void reset(EntityComponentManager &ecm,uint64_t tick) {
    caseStart=tick+2;
    failed=false;
    const auto &initial=plans[index].samples.front();
    V4 initialAngles=initial.trim.head<4>(), initialCommand=initial.command;
    V5 initialThrust=initial.trim.tail<5>();
#ifdef HNUTER_TOTAL_WRENCH
    if (totalPolicy) {
      initialAngles=initialGimbal;
      initialCommand=initialAngles;
      initialThrust.setZero();
    }
#endif
    model.SetWorldPoseCmd(ecm,math::Pose3d(gzVector(initial.position),gzRotation(initial.attitude)));
    base.SetLinearVelocity(ecm,math::Vector3d::Zero);
    base.SetAngularVelocity(ecm,math::Vector3d::Zero);
    for (int i=0;i<4;++i) {
      Joint(servos[i]).ResetPosition(ecm,{initialAngles[i]});
      Joint(servos[i]).ResetVelocity(ecm,{0.});
      write<components::JointForceCmd>(ecm,servos[i],std::vector<double>{0.});
    }
    for (int i=0;i<5;++i) {
      const auto thrust=initialThrust[i];
      const double speed=std::copysign(std::sqrt(std::abs(thrust)/motorCoefficient[i]),thrust);
      Joint(motors[i]).ResetVelocity(ecm,{direction[i]*speed/slowdown[i]});
    }
    previous << initialCommand,initialThrust;
    raw=previous; held=initialCommand;
    priorVelocity.setZero(); priorThrust=initialThrust;
    if(const auto *path=std::getenv("LEARN_GAIN")){
      const auto h=read(path);
      if(h["0.weight"].size()!=16||h["2.weight"][0].size()!=16)throw std::runtime_error("bad gain head");
      for(int i=0;i<16;++i){
        for(int j=0;j<6;++j)W0[i][j]=h["0.weight"][i][j].asDouble();
        b0[i]=h["0.bias"][i].asDouble();
        w2[i]=h["2.weight"][0][i].asDouble();
      }
      b2=h["2.bias"][0].asDouble();
      gainLog.open(std::getenv("GAIN_LOG"));
      gainLog.precision(12);
      useHead=true;
    }
    if(std::getenv("D44_NOISE")) diagNoise.open(std::getenv("D44_NOISE"),std::ios::binary);

    lastServoEffort.setZero();
    if (pwmResponse) pwmResponse->reset(held);
#ifdef HNUTER_TOTAL_WRENCH
    if (totalAllocator) totalAllocator->reset(previous);
#endif
#ifdef HNUTER_NEURAL_ALLOC
    if (learnedAllocation) learnedAllocation->reset(previous);
#endif
#ifdef HNUTER_ONLINE_TRAJECTORY
    if (trajectory) trajectory->reset(plans[index]);
#endif
#ifdef HNUTER_DIRECT_COMPARE
    haveRj1RawLatch=false;
    actionAnchor.reset();
    if (gamepad) {
      gamepadReference.reset(initial.position,initial.attitude);
      gustTicks=0;
      ++flightEpoch;
    }
    if (precisionTeacherObserver) {
      precisionTeacherObserver->reset();
      precisionTeacherObserver->remember(previous);
    }
    if (precisionTeacherStudent) precisionTeacherStudent->reset();
    precisionStudentGate=false;
    precisionRecovering=false;
    precisionRecoveryStableTicks=0;
    if (direct) {
      direct->reset();
      if (direct->tracksIsaacPrecision() || direct->tracksCorrective()) direct->remember(previous);
      if (direct->usesCorrectiveModelObserver()) direct->setCorrectiveModelObserver(modelObserverSettings[index].value());
      else if (direct->usesCorrectiveObserver()) direct->setCorrectiveObserver(observerSettings[index].value());
      policySensor.reset();
      if (gamepadSensorSettings) policySensor.emplace(*gamepadSensorSettings);
      else if (policySensorSettings[index]) policySensor.emplace(*policySensorSettings[index]);
    }
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
    handoff.reset(); holdWeight=0.;
#endif
    motorTarget(ecm,initialThrust);
    clearReset=true; started=true;
  }

  bool state(EntityComponentManager &ecm,State &value) {
    const auto p=base.WorldPose(ecm);
    const auto v=base.WorldLinearVelocity(ecm,gzVector(centerOfMass));
    const auto w=base.WorldAngularVelocity(ecm);
    if (!p || !v || !w) return false;
    value.position=vector(p->Pos()); value.velocity=vector(*v);
    value.angularWorld=vector(*w); value.attitude=rotation(p->Rot()).normalized();
    for (size_t i=0;i<servos.size();++i) {
      auto pos=ecm.Component<components::JointPosition>(servos[i]);
      auto vel=ecm.Component<components::JointVelocity>(servos[i]);
      if (!pos || pos->Data().empty() || !vel || vel->Data().empty()) return false;
      value.angle[i]=pos->Data().front(); value.rate[i]=vel->Data().front();
    }
    for (size_t i=0;i<motors.size();++i) {
      auto vel=ecm.Component<components::JointVelocity>(motors[i]);
      if (!vel || vel->Data().empty()) return false;
      const float omega=vel->Data().front()*slowdown[i]*direction[i];
      value.thrust[i]=motorCoefficient[i]*omega*std::abs(omega);
    }
    return true;
  }

#ifdef HNUTER_DIRECT_COMPARE
  void writePolicyMeasurement(const Plan &plan,double time,const State &actual,const State &sent) {
    policyMeasurementTrace<<plan.name<<','<<time<<','<<policySensor->selectedTime();
    for (const State *packet:{&actual,&policySensor->selectedState(),&sent}) {
      for (double x:packet->position) policyMeasurementTrace<<','<<x;
      const auto &q=packet->attitude;
      policyMeasurementTrace<<','<<q.w()<<','<<q.x()<<','<<q.y()<<','<<q.z();
      for (double x:packet->angle) policyMeasurementTrace<<','<<x;
      for (double x:packet->velocity) policyMeasurementTrace<<','<<x;
      for (double x:packet->angularWorld) policyMeasurementTrace<<','<<x;
    }
    policyMeasurementTrace<<'\n';
  }

  template<size_t N> void writeReferenceInput(const Plan &plan,double time,const Sample &ref,const State &current,
                                               const std::array<float,N> &observation) {
    if (!recordReference) return;
    referenceTrace<<plan.name<<','<<time;
    for (double x:ref.position) referenceTrace<<','<<x;
    referenceTrace<<','<<ref.attitude.w()<<','<<ref.attitude.x()<<','<<ref.attitude.y()<<','<<ref.attitude.z();
    for (const auto &values:{V3(ref.velocity),V3(ref.attitude*ref.omega),V3(current.velocity),V3(current.angularWorld)})
      for (double x:values) referenceTrace<<','<<x;
    for (float x:observation) referenceTrace<<','<<x;
    referenceTrace<<'\n';
  }
#endif

  void stop(const char *reason) {
    samples.flush(); actuators.flush();
    if (pulseTrace.is_open()) pulseTrace.flush();
#ifdef HNUTER_ONLINE_TRAJECTORY
    if (trajectory) trajectoryLog.flush();
#endif
#ifdef HNUTER_WRENCH_POLICY
    if (wrenchPolicy) wrenchLog.flush();
#endif
#ifdef HNUTER_TOTAL_WRENCH
    if (totalPolicy) totalLog.flush();
#endif
#ifdef HNUTER_NEURAL_ALLOC
    if (recordAllocation) allocationSamples.flush();
#endif
#ifdef HNUTER_DIRECT_COMPARE
    if (recordReference) referenceTrace.flush();
    if (precisionTeacherObserver) precisionTeacherTrace.flush();
    if (observerTrace.is_open()) observerTrace.flush();
    if (policyMeasurementTrace.is_open()) policyMeasurementTrace.flush();
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
    if (hybrid) handoffLog.flush();
    if (recordTeacher) demonstrations.flush();
#endif
    timing.flush();
    outerCapture.flush();
    Json::Value result;
    result["status"]=reason;
    result["cases_scheduled"]=static_cast<int>(plans.size());
    result["failed_cases"]=failures;
    result["command_channels"]=9;
    result["precision_shared_command_clip"]=true;
    if (pwmResponse) result["pwm_servo_response"]=pwmProfile;
#ifdef HNUTER_NEURAL_ALLOC
    if (totalPolicy) {
      result["actuator_policy"]=learnedAllocation ? "neural" : "geometric";
      result["geometric_allocator_loaded"]=bool(totalAllocator);
      result["record_allocator_labels"]=recordAllocation;
    }
#endif
    result["observation_source"]="Gazebo link and joint state, COM linear velocity, measured rotor speed";
#ifdef HNUTER_DIRECT_COMPARE
    if (direct && direct->tracksIsaacPrecision()) {
      result["observation_interface"]=direct->precisionInterface();
      result["precision_gyro_delay_ticks"]=direct->precisionGyroDelay();
      result["precision_aligned_actuator_clock"]=direct->precisionAlignedActuatorClock();
      result["precision_rj1_latch_average"]=precisionRj1LatchAverage;
      if (usePwmTarget) result["servo_angle_observation"]="latched_pwm_target";
    }
    if (gamepad || gamepadSensorSettings) {
      const auto noise=gamepadSensorSettings.value_or(CorrectivePolicySensorSettings{});
      result["gamepad_position_noise_std_m"]=noise.positionNoiseM;
      result["gamepad_attitude_noise_std_deg"]=noise.attitudeNoiseDeg;
      result["gamepad_gyro_noise_std_rad_s"]=noise.angularVelocityNoiseRadS;
    }
    if (precisionTeacherObserver) {
      result["precision_teacher_telemetry"]=true;
      result["observation_interface"]="hnuter_isaac_precision_v1";
      result["precision_gyro_delay_ticks"]=1;
      result["precision_aligned_actuator_clock"]=true;
      if (precisionPureTakeoverMode) {
        result["precision_teacher_pure_takeover"]=true;
      } else if (precisionTeacherStudent) {
        result["precision_teacher_dagger"]=true;
        result["precision_recovery_collection"]=precisionRecoveryCollection;
        result["precision_teacher_student_burst_s"]=precisionStudentTightGate ? .16 : .4;
        result["precision_teacher_student_burst_period_s"]=1.2;
        result["precision_teacher_student_exit_position_m"]=.08;
        result["precision_teacher_student_exit_attitude_deg"]=4.;
        result["precision_teacher_student_reentry_position_m"]=.035;
        result["precision_teacher_student_reentry_attitude_deg"]=1.5;
        result["precision_teacher_student_velocity_gate"]=precisionStudentTightGate;
        if (precisionStudentTightGate) {
          result["precision_teacher_student_exit_velocity_m_s"]=.15;
          result["precision_teacher_student_exit_angular_velocity_rad_s"]=.25;
          result["precision_teacher_student_reentry_velocity_m_s"]=.12;
          result["precision_teacher_student_reentry_angular_velocity_rad_s"]=.22;
        }
      }
    }
    if (direct && direct->tracksCorrective()) {
      result["observation_interface"]="hnuter_corrective_isaac90_v1";
      if (recordsPolicyMeasurement) result["policy_measurement"]=correctivePolicySensorContract;
      if (direct->usesCorrectiveObserver()) result["joint_feedback"]=direct->correctiveObserverContract();
      result["actor_period_s"]=.01;
      result["servo_hold_s"]=holdSteps*.0025;
      result["physics_step_s"]=.0025;
    }
#endif
    std::ofstream(output+"/execution.json")<<result<<'\n';
    finished=true; events->Emit<events::Stop>();
  }

 public:
  void Configure(const Entity &entity,const std::shared_ptr<const sdf::Element> &sdf,
                 EntityComponentManager &ecm,EventManager &manager) override {
    model=Model(entity); base=Link(model.LinkByName(ecm,"base_link")); events=&manager;
    if (base.Entity()==kNullEntity) throw std::runtime_error("Missing Hnuter base link");
    base.EnableVelocityChecks(ecm);
    const auto config=read(sdf->Get<std::string>("manifest"));
    const auto contract=read(sdf->Get<std::string>("contract"));
    const auto plan=read(sdf->Get<std::string>("plan"));
    for (const auto &item:plan) {
      plans.emplace_back(item);
      arrivalOptions.push_back(item["arrival_options"]);
      outerVariants.push_back(item.isMember("outer_policy")
          ? std::optional<LearnedOuter>(std::in_place,item["outer_policy"]) : std::nullopt);

      ValidationPulse pulse;
      if (item.isMember("validation_pulse")) {
        const auto &spec=item["validation_pulse"];
        pulse.tick=spec["control_tick"].asInt64()*4;
        if (pulse.tick<0 || pulse.tick*.0025>=plans.back().length)
          throw std::runtime_error("Validation pulse is outside the scheduled trial");
        pulse.position=row<3>(spec["position_step_m"]);
        pulse.linearVelocity=row<3>(spec["velocity_step_m_s"]);
        pulse.angularVelocityBody=row<3>(spec["body_rate_step_rad_s"]);
        pulse.attitude=quaternion(spec["rotation_body_wxyz"]);
      }
      pulses.push_back(pulse);
#ifdef HNUTER_DIRECT_COMPARE
      const auto takeover=item.get("diagnostic_pure_takeover_tick",-1).asInt64();
      if (takeover>=0 && takeover*.01>=plans.back().length)
        throw std::runtime_error("Pure student takeover is outside the scheduled trial");
      precisionPureTakeoverTicks.push_back(takeover);
      precisionPureTakeoverMode=precisionPureTakeoverMode || takeover>=0;
      std::optional<CorrectiveObserverSettings> settings;
      std::optional<CorrectiveModelObserverSettings> modelSettings;
      if (item.isMember("gain_joint_observer")) {
        const auto &profile=item["gain_joint_observer"];
        const auto kind=profile.get("contract","causal_position_observer_v1").asString();
        if (kind=="causal_model_joint_observer_v1") {
          modelSettings=parseModelObserver(profile["coefficients"]);
          if (profile.isMember("delay_steps") && !profile["delay_steps"].isInt())
            throw std::runtime_error("Invalid model observer delay");
          if (profile.isMember("noise_deg") && !profile["noise_deg"].isNumeric())
            throw std::runtime_error("Invalid model observer noise");
          if (profile.isMember("seed") && !profile["seed"].isUInt64())
            throw std::runtime_error("Invalid model observer noise seed");
          modelSettings->delaySteps=profile.get("delay_steps",0).asInt();
          modelSettings->noiseDeg=profile.get("noise_deg",0.).asDouble();
          modelSettings->seed=profile.get("seed",0).asUInt64();
        } else if (kind=="causal_position_observer_v1") {
          if (!profile["tau_ms"].isNumeric() || !profile["delay_steps"].isInt() ||
              !profile["noise_deg"].isNumeric() || !profile["seed"].isUInt64())
            throw std::runtime_error("Invalid corrective joint observer settings");
          settings=CorrectiveObserverSettings{profile["tau_ms"].asDouble(),profile["delay_steps"].asInt(),
            profile["noise_deg"].asDouble(),profile["seed"].asUInt64()};
        } else {
          throw std::runtime_error("Unsupported joint observer plan contract");
        }
      }
      observerSettings.push_back(settings);
      modelObserverSettings.push_back(modelSettings);
      std::optional<CorrectivePolicySensorSettings> measurement;
      if (item.isMember("policy_measurement")) measurement=parsePolicySensor(item["policy_measurement"]);
      policySensorSettings.push_back(measurement);
#endif
    }
#ifdef HNUTER_ONLINE_TRAJECTORY
    if (sdf->HasElement("trajectory_policy"))
      trajectory=std::make_unique<OnlineTrajectory>(read(sdf->Get<std::string>("trajectory_policy")));
#endif
#ifdef HNUTER_WRENCH_POLICY
    if (sdf->HasElement("wrench_policy")) {
      wrenchPolicy=std::make_unique<WrenchPolicy>(read(sdf->Get<std::string>("wrench_policy")));
      for (const auto &item:plan)
        allocations.emplace_back(item["wrench_allocation"],item["timeline"].size());
    }
#endif
#ifdef HNUTER_TOTAL_WRENCH
    if (sdf->HasElement("total_wrench_policy")) {
      totalPolicy=std::make_unique<TotalWrenchPolicy>(read(sdf->Get<std::string>("total_wrench_policy")));
#ifdef HNUTER_NEURAL_ALLOC
      if (sdf->HasElement("neural_actuator_policy"))
        learnedAllocation=std::make_unique<NeuralAllocation>(sdf->Get<std::string>("neural_actuator_policy"));
      if (sdf->HasElement("record_allocation_labels"))
        recordAllocation=sdf->Get<bool>("record_allocation_labels");
      if (sdf->HasElement("terminate_failed_cases"))
        stopOnFailure=sdf->Get<bool>("terminate_failed_cases");
      if (!learnedAllocation || recordAllocation)
#endif
      totalAllocator=std::make_unique<TotalWrenchAllocator>(read(sdf->Get<std::string>("allocation_geometry")));
      initialGimbal=row<4>(config["hover_trim_servos_rad"]);
    }
    if (sdf->HasElement("wrench_disturbance")) disturbance=sdf->Get<bool>("wrench_disturbance");
#endif
#ifdef HNUTER_DIRECT_COMPARE
    if (sdf->HasElement("direct_actor")) direct=std::make_unique<LegacyActor>(sdf->Get<std::string>("direct_actor"),config);
    if (sdf->HasElement("direct_follow_reference")) directFollowReference=sdf->Get<bool>("direct_follow_reference");
    if (sdf->HasElement("feedforward_only")) feedforwardOnly=sdf->Get<bool>("feedforward_only");
    if (sdf->HasElement("reference_tracking_actor")) referenceTrackingActor=sdf->Get<bool>("reference_tracking_actor");
    if (sdf->HasElement("reference_telemetry")) recordReference=sdf->Get<bool>("reference_telemetry");
    if (sdf->HasElement("gamepad_device")) {
      if (!direct || !direct->tracksIsaacPrecision() || !referenceTrackingActor || plans.size()!=1)
        throw std::runtime_error("Gamepad reference requires a single direct precision actor case");
      gamepad=std::make_unique<LinuxGamepad>(sdf->Get<std::string>("gamepad_device"));
      if (sdf->HasElement("gamepad_gust_tick"))
        scheduledGustTick=sdf->Get<uint64_t>("gamepad_gust_tick");
    }
    compactFlightTelemetry=bool(gamepad) || sdf->Get<bool>("compact_flight_telemetry",false).first;
    endFlightOnFailure=sdf->Get<bool>("end_flight_on_failure",false).first;
    CorrectivePolicySensorSettings noise;
    noise.seed=sdf->Get<uint64_t>("gamepad_noise_seed",161).first;
    noise.positionNoiseM=sdf->Get<double>("gamepad_position_noise_std_m",0.).first;
    noise.attitudeNoiseDeg=sdf->Get<double>("gamepad_attitude_noise_std_deg",0.).first;
    noise.angularVelocityNoiseRadS=sdf->Get<double>("gamepad_gyro_noise_std_rad_s",0.).first;
    if (noise.positionNoiseM!=0. || noise.attitudeNoiseDeg!=0. || noise.angularVelocityNoiseRadS!=0.) {
      if (!direct || !direct->tracksIsaacPrecision() || !referenceTrackingActor)
        throw std::runtime_error("Pose and gyro noise require a direct precision actor");
      gamepadSensorSettings=noise;
    }
    if (sdf->HasElement("precision_gyro_delay_ticks")) {
      if (!direct) throw std::runtime_error("Gyro delay requires a direct Isaac precision actor");
      direct->setPrecisionGyroDelay(sdf->Get<int>("precision_gyro_delay_ticks"));
    }
    if (sdf->HasElement("precision_aligned_actuator_clock")) {
      if (!direct) throw std::runtime_error("Aligned actuator clock requires a direct Isaac precision actor");
      direct->setPrecisionAlignedActuatorClock(sdf->Get<bool>("precision_aligned_actuator_clock"));
    }
    usePwmTarget=sdf->HasElement("use_pwm_servo_target") && sdf->Get<bool>("use_pwm_servo_target");
    if (usePwmTarget && (!direct || !direct->tracksIsaacPrecision() || !direct->precisionAlignedActuatorClock()))
      throw std::runtime_error("PWM target observations require an aligned direct precision actor");
    if (sdf->HasElement("action_anchor")) {
      const auto mode=sdf->Get<std::string>("action_anchor");
      if (!direct || !referenceTrackingActor || !direct->tracksIsaacPrecision() ||
          direct->usesComponentProbe() ||
          (sdf->HasElement("stress_native_dls") && sdf->Get<bool>("stress_native_dls")))
        throw std::runtime_error("Action anchoring requires the direct precision actor");
      if (mode=="first_only") actionAnchorMode=ActionAnchor::Mode::FirstOnly;
      else if (mode=="start_absolute") actionAnchorMode=ActionAnchor::Mode::AbsoluteAtTakeover;
      else if (mode=="zero_residual") actionAnchorMode=ActionAnchor::Mode::ResidualAtTrim;
      else throw std::runtime_error("Unknown action anchor: "+mode);
    }
    if (sdf->HasElement("precision_rj1_latch_average")) {
      precisionRj1LatchAverage=sdf->Get<bool>("precision_rj1_latch_average");
      if (!direct || !direct->tracksIsaacPrecision() || config["servos"][rj1Channel]["joint"]!="rj1")
        throw std::runtime_error("rj1 latch averaging requires the 103-input Hnuter precision actor");
    }
    if (((directFollowReference || referenceTrackingActor) && !direct) || (feedforwardOnly && direct) ||
        (directFollowReference && referenceTrackingActor) || (recordReference && !referenceTrackingActor && !directFollowReference) ||
        (direct && direct->tracksReference()!=referenceTrackingActor))
      throw std::runtime_error("Incompatible reference-comparison controller options");
    const bool componentProbe=sdf->HasElement("precision_component_probe") && sdf->Get<bool>("precision_component_probe");
    if (componentProbe != (direct && direct->usesComponentProbe()))
      throw std::runtime_error("Component probes require an explicit diagnostic world and probe actor");
    recordsPolicyMeasurement=std::any_of(policySensorSettings.begin(),policySensorSettings.end(),
        [](const auto &profile){return profile.has_value();});
    if (recordsPolicyMeasurement && (!direct || !direct->tracksCorrective() ||
        direct->usesCorrectiveObserver() || !recordReference ||
        std::any_of(policySensorSettings.begin(),policySensorSettings.end(),
            [](const auto &profile){return !profile.has_value();})))
      throw std::runtime_error("Policy measurement trials require a single-input corrective actor, profiles and telemetry");
    const bool actorUsesModelObserver=direct && direct->usesCorrectiveModelObserver();
    const bool actorUsesDifferenceObserver=direct && direct->usesCorrectiveObserver() && !actorUsesModelObserver;
    if (std::any_of(observerSettings.begin(),observerSettings.end(),
        [&](const auto &settings){return settings.has_value()!=actorUsesDifferenceObserver;}) ||
        std::any_of(modelObserverSettings.begin(),modelObserverSettings.end(),
        [&](const auto &settings){return settings.has_value()!=actorUsesModelObserver;}))
      throw std::runtime_error("Each observer trial must declare gain_joint_observer for its matching actor");
    if (direct && direct->tracksIsaacPrecision() && std::any_of(plans.begin(),plans.end(),
        [](const Plan &item){return item.precisionGoals.empty();}))
      throw std::runtime_error("The Isaac precision actor requires precision_goal_100hz in each plan");
    if (sdf->HasElement("record_precision_teacher") && sdf->Get<bool>("record_precision_teacher")) {
      if (direct || feedforwardOnly || std::any_of(plans.begin(),plans.end(),
          [](const Plan &item){return item.precisionGoals.empty();}))
        throw std::runtime_error("Precision teacher telemetry requires the native feedback tracker and 100 Hz goals");
      precisionTeacherObserver=std::make_unique<LegacyActor>(config);
      precisionTeacherObserver->setPrecisionAlignedActuatorClock(true);
      precisionTeacherObserver->setPrecisionGyroDelay(1);
    }
    if (sdf->HasElement("precision_teacher_student")) {
      if (!precisionTeacherObserver || std::any_of(plan.begin(),plan.end(),
          [](const auto &item){return item["split"].asString()!="train";}))
        throw std::runtime_error("Precision teacher DAgger requires explicit train-only native feedback references");
      precisionTeacherStudent=std::make_unique<LegacyActor>(sdf->Get<std::string>("precision_teacher_student"),config);
      if (!precisionTeacherStudent->tracksIsaacPrecision() || precisionTeacherStudent->usesComponentProbe())
        throw std::runtime_error("Precision teacher DAgger requires a 103-feature student");
    }
    if (sdf->HasElement("precision_teacher_student_tight_gate")) {
      if (!precisionTeacherStudent) throw std::runtime_error("The student velocity gate requires DAgger telemetry");
      precisionStudentTightGate=sdf->Get<bool>("precision_teacher_student_tight_gate");
    }
    if (sdf->HasElement("precision_recovery_collection")) {
      precisionRecoveryCollection=sdf->Get<bool>("precision_recovery_collection");
      if (precisionRecoveryCollection && (!precisionTeacherStudent || precisionPureTakeoverMode || precisionStudentTightGate))
        throw std::runtime_error("Recovery collection needs a dedicated mixed teacher and student run");
    }
    if (precisionPureTakeoverMode && (!precisionTeacherStudent || precisionStudentTightGate ||
        std::any_of(precisionPureTakeoverTicks.begin(),precisionPureTakeoverTicks.end(),[](auto tick){return tick<0;})))
      throw std::runtime_error("Pure student takeover requires a training-only diagnostic switch in every trial");
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
    if (sdf->HasElement("arrival_handoff")) hybrid=sdf->Get<bool>("arrival_handoff");
    if (sdf->HasElement("record_teacher")) recordTeacher=sdf->Get<bool>("record_teacher");
    if ((hybrid || recordTeacher) &&
        (!direct || directFollowReference || referenceTrackingActor || feedforwardOnly || (hybrid && recordTeacher)))
      throw std::runtime_error("Incompatible arrival handoff settings");
#endif
    if (plans.empty()) throw std::runtime_error("No validation targets configured");
    centerOfMass=row<3>(config["base_link_com_urdf_m"]);
    holdSteps=std::lround(contract["target_hold_s"].asDouble()/.0025);
    if (holdSteps!=8) throw std::runtime_error("Unexpected servo hold period");
    if (sdf->HasElement("pwm_servo_response")) {
      pwmProfile=read(sdf->Get<std::string>("pwm_servo_response"));
      if (pwmProfile["joint_order"]!=contract["servo_names"])
        throw std::runtime_error("PWM response profile must use the actuator contract's servo order");
      pwmResponse.emplace(pwmProfile,.0025);
    }
    for (int i=0;i<4;++i) {
      const auto &s=contract["servos"][i];
      if (s["joint"]!=config["servos"][i]["joint"]) throw std::runtime_error("Servo channel order mismatch");
      servos[i]=model.JointByName(ecm,s["joint"].asString());
      if (servos[i]==kNullEntity) throw std::runtime_error("Missing Hnuter servo joint");
      Joint(servos[i]).EnablePositionCheck(ecm); Joint(servos[i]).EnableVelocityCheck(ecm);
      kp[i]=s["kp"].asDouble(); kd[i]=s["kd"].asDouble(); effortMax[i]=s["effort_max"].asDouble();
      minCmd[i]=s["lower"].asDouble(); maxCmd[i]=s["upper"].asDouble();
    }
    kdOverKp=kd.cwiseQuotient(kp);
    for (int i=0;i<5;++i) {
      const auto &m=config["rotors"][i];
      motors[i]=model.JointByName(ecm,m["joint"].asString());
      if (motors[i]==kNullEntity) throw std::runtime_error("Missing Hnuter motor joint");
      Joint(motors[i]).EnableVelocityCheck(ecm);
      motorCoefficient[i]=m["motorConstant"].asDouble(); slowdown[i]=m["rotorVelocitySlowdownSim"].asDouble();
      direction[i]=m["turning_direction"].asDouble();
      const double max=m["max_thrust_N"].asDouble(), nominal=config["hover_trim_thrusts_N"][i].asDouble();
      minCmd[4+i]=std::max(nominal-50.,m["bidirectional"].asBool()?-max:0.);
      maxCmd[4+i]=std::min(nominal+50.,max);
    }
    output=sdf->Get<std::string>("output");
    if (sdf->Get<bool>("stress_native_dls",false).first) {
      stressDls.emplace(read(sdf->Get<std::string>("stress_geometry")),read(sdf->Get<std::string>("stress_policy")),config,kp,minCmd,maxCmd);
      if (sdf->HasElement("stress_learned_weights"))
        stressDls->useLearnedHead(read(sdf->Get<std::string>("stress_learned_weights")));
      compareShadow=sdf->Get<bool>("stress_shadow_onnx",false).first;
    }
    if (sdf->Get<bool>("outer_record_teacher",false).first) {
      outerCapture.open(output+"/outer_teacher.csv");
      outerCapture<<std::setprecision(10)<<"case,t";
      for (int i=0;i<103;++i) outerCapture<<",obs"<<i;
      for (int i=0;i<6;++i) outerCapture<<",desired"<<i;
      for (int i=0;i<9;++i) outerCapture<<",raw_action"<<i;
      outerCapture<<'\n';
    }
    timing.open(output+"/timing.csv");
    timing<<std::setprecision(10)<<"case,t,controller_ns,shadow_max_rad,shadow_max_N\n";
    std::filesystem::create_directories(output);
    samples.open(output+"/samples.csv"); actuators.open(output+"/actuators.csv");
    if (!samples || !actuators) throw std::runtime_error("Cannot write Gazebo telemetry");
    samples<<std::setprecision(10)<<"case,t,ref_position_error_m,ref_attitude_error_deg,goal_position_error_m,goal_attitude_error_deg,failed,x,y,z,qw,qx,qy,qz";
    actuators<<std::setprecision(9)<<"case,t";
    for (const char *field:{"joint","rate","effort","target","raw"})
      for (int i=0;i<4;++i) actuators<<','<<field<<i;
    if (pwmResponse)
      for (const char *field:{"internal_target","load_fraction"})
        for (int i=0;i<4;++i) actuators<<','<<field<<i;
    for (const char *field:{"thrust","command"}) for (int i=0;i<5;++i) samples<<','<<field<<i;
#ifdef HNUTER_DIRECT_COMPARE
    if (direct && direct->tracksCorrective())
      for (int i=0;i<4;++i) samples<<",joint_command"<<i;
    if (gamepad) samples<<",flight_epoch,plot_toggles,ref_x,ref_y,ref_z,ref_qw,ref_qx,ref_qy,ref_qz";
#endif
    samples<<'\n'; actuators<<'\n';
#ifdef HNUTER_DIRECT_COMPARE
    if (precisionTeacherObserver) {
      precisionTeacherTrace.open(output+"/precision_teacher.csv");
      if (!precisionTeacherTrace) throw std::runtime_error("Cannot write precision teacher telemetry");
      precisionTeacherTrace<<std::setprecision(10)<<"case,t,phase";
      for (int i=0;i<103;++i) precisionTeacherTrace<<",obs"<<i;
      for (int i=0;i<9;++i) precisionTeacherTrace<<",action"<<i;
      for (int i=0;i<4;++i) precisionTeacherTrace<<",held"<<i;
      if (precisionTeacherStudent) {
        for (int i=0;i<9;++i) precisionTeacherTrace<<",issued"<<i;
        precisionTeacherTrace<<",student_authority";
      }
      precisionTeacherTrace<<'\n';
    }
#endif
#ifdef HNUTER_DIRECT_COMPARE
    if (recordsPolicyMeasurement || (gamepadSensorSettings && recordReference)) {
      policyMeasurementTrace.open(output+"/policy_measurement.csv");
      if (!policyMeasurementTrace) throw std::runtime_error("Cannot write policy measurement telemetry");
      policyMeasurementTrace<<std::setprecision(12)<<"case,t,source_t";
      for (const char *prefix:{"true_","source_","measured_"})
        for (const char *field:{"x","y","z","qw","qx","qy","qz","joint0","joint1","joint2","joint3",
                                "vx","vy","vz","wx","wy","wz"})
          policyMeasurementTrace<<','<<prefix<<field;
      policyMeasurementTrace<<'\n';
    }
    if (direct && direct->usesCorrectiveObserver() && recordReference) {
      observerTrace.open(output+"/joint_observer.csv");
      if (!observerTrace) throw std::runtime_error("Cannot write joint observer telemetry");
      observerTrace<<std::setprecision(10)<<"case,t";
      for (const char *field:{"sample","rate"}) for (int i=0;i<4;++i) observerTrace<<','<<field<<i;
      if (direct->usesCorrectiveModelObserver())
        for (const char *field:{"held","offset","raw_sensor","delayed_sensor"}) for (int i=0;i<4;++i) observerTrace<<','<<field<<i;
      observerTrace<<'\n';
    }
#endif
    if (std::any_of(pulses.begin(),pulses.end(),[](const ValidationPulse &p){return p.tick>=0;})) {
      pulseTrace.open(output+"/pulse.csv");
      if (!pulseTrace) throw std::runtime_error("Cannot write perturbation telemetry");
      pulseTrace<<std::setprecision(12)<<"case,t,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz\n";
    }
#ifdef HNUTER_ONLINE_TRAJECTORY
    if (trajectory) {
      trajectoryLog.open(output+"/trajectory.csv");
      if (!trajectoryLog) throw std::runtime_error("Cannot write trajectory policy telemetry");
      trajectoryLog<<std::setprecision(10)<<"case,t,phase_s,pace,position_offset_m,attitude_offset_rad"
                   <<",rpx,rpy,rpz,rqw,rqx,rqy,rqz,rvx,rvy,rvz,rwx,rwy,rwz\n";
    }
#endif
#ifdef HNUTER_WRENCH_POLICY
    if (wrenchPolicy) {
      wrenchLog.open(output+"/wrench.csv");
      if (!wrenchLog) throw std::runtime_error("Cannot write wrench policy telemetry");
      wrenchLog<<std::setprecision(9)<<"case,t,fx,fy,fz,mx,my,mz";
      for (int i=0;i<9;++i) wrenchLog<<",delta"<<i;
      wrenchLog<<'\n';
    }
#endif
#ifdef HNUTER_TOTAL_WRENCH
    if (totalAllocator) {
      totalLog.open(output+"/total_wrench.csv");
      if (!totalLog) throw std::runtime_error("Cannot write total wrench telemetry");
      totalLog<<std::setprecision(10)<<"case,t,fx,fy,fz,mx,my,mz,fit_fx,fit_fy,fit_fz,fit_mx,fit_my,fit_mz";
      for (int i=0;i<9;++i) totalLog<<",cmd"<<i;
      if (totalPolicy->hasAllocationOutput()) {
        for (int i=0;i<3;++i) totalLog<<",preference"<<i;
        for (int i=0;i<9;++i) totalLog<<",allocation_delta"<<i;
      }
      totalLog<<'\n';
    }
#endif
#ifdef HNUTER_NEURAL_ALLOC
    if (recordAllocation) {
      allocationSamples.open(output+"/allocation_samples.csv");
      if (!allocationSamples) throw std::runtime_error("Cannot write allocation dataset");
      allocationSamples<<std::setprecision(9)<<"case,t";
      for (int i=0;i<21;++i) allocationSamples<<",obs"<<i;
      for (int i=0;i<9;++i) allocationSamples<<",memory"<<i;
      for (int i=0;i<4;++i) allocationSamples<<",holding"<<i;
      allocationSamples<<'\n';
    }
#endif
#ifdef HNUTER_DIRECT_COMPARE
    if (recordReference) {
      referenceTrace.open(output+"/reference_inputs.csv");
      if (!referenceTrace) throw std::runtime_error("Cannot write reference telemetry");
      referenceTrace<<std::setprecision(10)<<"case,t,rpx,rpy,rpz,rqw,rqx,rqy,rqz,rvx,rvy,rvz,rwx,rwy,rwz,vx,vy,vz,wx,wy,wz";
      for (int i=0;i<direct->observationWidth();++i) referenceTrace<<",obs"<<i;
      referenceTrace<<'\n';
    }
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
    if (hybrid) {
      handoffLog.open(output+"/handoff.csv");
      if (!handoffLog) throw std::runtime_error("Cannot write handoff telemetry");
      handoffLog<<"case,t,hold_authority,hold_weight,terminal_joint_error_rad"<<'\n';
    }
    if (recordTeacher) {
      demonstrations.open(output+"/teacher.csv");
      if (!demonstrations) throw std::runtime_error("Cannot write teacher demonstrations");
      demonstrations<<std::setprecision(8)<<"case,t";
      for (int i=0;i<84;++i) demonstrations<<",obs"<<i;
      for (int i=0;i<9;++i) demonstrations<<",action"<<i;
      demonstrations<<'\n';
    }
#endif
  }

  void PreUpdate(const UpdateInfo &info,EntityComponentManager &ecm) override {
    if (info.paused || finished) return;
    const auto tick=info.iterations;
    if (clearPulse) {
      clearVelocityCommands(ecm);
      clearPulse=false;
    }
    if (!started || nextCase) { nextCase=false; reset(ecm,tick); return; }
    if (clearReset) {
      clearVelocityCommands(ecm);
      clearReset=false;
      return;
    }
    if (tick<caseStart) return;
    const auto age=tick-caseStart;
    const double time=age*.0025;
    const auto &plan=plans[index];
    if (time>=plan.length) {
      if (++index==plans.size()) stop("completed");
      else nextCase=true;
      return;
    }
    State current;
    if (!state(ecm,current)) { if (age>80) stop("missing_joint_or_link_state"); return; }
    if (!current.position.allFinite() || !current.attitude.coeffs().allFinite() ||
        !current.angle.allFinite() || !current.rate.allFinite() || !current.thrust.allFinite()) {
      stop("nonfinite_state"); return;
    }
    double failureHeight=.12;
#ifdef HNUTER_NEURAL_ALLOC
    if (stopOnFailure) failureHeight=.45;
#endif
    if (!failed && (current.position.z()<failureHeight || current.position.norm()>20.)) {
      failed=true; failures.append(plan.name);
    }
    const auto &pulse=pulses[index];
    if (pulse.tick>=0) {
      const auto pulseAge=static_cast<uint64_t>(pulse.tick);
      if (age==pulseAge || age==pulseAge+1) {
        pulseTrace<<plan.name<<','<<time;
        for (double x:current.position) pulseTrace<<','<<x;
        pulseTrace<<','<<current.attitude.w()<<','<<current.attitude.x()<<','<<current.attitude.y()<<','<<current.attitude.z();
        for (double x:current.velocity) pulseTrace<<','<<x;
        for (double x:current.angularWorld) pulseTrace<<','<<x;
        pulseTrace<<'\n';
      }
      if (!failed && age==pulseAge) applyPulse(ecm,current,pulse);
    }
#ifdef HNUTER_TOTAL_WRENCH
    if (disturbance && time>=28. && time<28.25)
      base.AddWorldWrench(ecm,math::Vector3d(6.,-3.,0.),math::Vector3d(.28,-.18,.15));
#endif
    if (age%4==0) {
      Sample ref=plan.at(time);
      V4 jointVelocity=time==0. ? (plan.jointTrim(.01)-plan.jointTrim(0.))/.01 :
        (plan.jointTrim(time+.01)-plan.jointTrim(time-.01))/.02;
#ifdef HNUTER_ONLINE_TRAJECTORY
      if (trajectory) {
        const V4 lower=minCmd.head<4>(), upper=maxCmd.head<4>();
        const double angleMargin=std::min({(current.angle-lower).minCoeff(),(upper-current.angle).minCoeff(),
                                           (held-lower).minCoeff(),(upper-held).minCoeff()});
        const double effortFraction=((kp.cwiseProduct(held-current.angle)-kd.cwiseProduct(current.rate))
                                      .cwiseQuotient(effortMax)).cwiseAbs().maxCoeff();
        trajectory->step(plan,current,time,age%40==0,angleMargin,effortFraction,ref,jointVelocity);
        trajectoryLog<<plan.name<<','<<time<<','<<trajectory->clock()<<','<<trajectory->pace()
                     <<','<<trajectory->positionOffset()<<','<<trajectory->attitudeOffset();
        for (double x:ref.position) trajectoryLog<<','<<x;
        trajectoryLog<<','<<ref.attitude.w()<<','<<ref.attitude.x()<<','<<ref.attitude.y()<<','<<ref.attitude.z();
        for (const auto &values:{V3(ref.velocity),V3(ref.attitude*ref.omega)})
          for (double x:values) trajectoryLog<<','<<x;
        trajectoryLog<<'\n';
      }
#endif
#ifdef HNUTER_DIRECT_COMPARE
      const V13 *precisionGoal=nullptr;
      V13 liveGoal;
      std::optional<State> liveMeasurement;
      const bool pureTakeover=precisionPureTakeoverMode && age/4>=static_cast<uint64_t>(precisionPureTakeoverTicks[index]);
      if (direct && (direct->tracksIsaacPrecision() || directFollowReference)) {
        if (gamepad) {
          const auto &input=gamepad->read();
          const bool restartDown=input.resetButton || input.restart;
          const bool restart=restartDown && !restartWasDown;
          const bool addGust=input.gust && !gustWasDown;
          restartWasDown=restartDown;
          gustWasDown=input.gust;
          if (input.plot && !plotWasDown) ++plotToggles;
          plotWasDown=input.plot;
          if (restart) {
            std::cout<<"Hnuter gamepad reset at "<<time<<" s\n"<<std::flush;
            reset(ecm,tick);
            return;
          }
          if (age>=400 && !failed && (addGust || age==scheduledGustTick)) {
            gustTicks=100;
            std::cout<<"Hnuter gamepad gust at "<<time<<" s\n"<<std::flush;
          }
          if (policySensor) liveMeasurement=policySensor->update(current,time);
          liveGoal=gamepadReference.step(age>=400 ? input : GamepadState{},liveMeasurement ? &*liveMeasurement : &current);
          precisionGoal=&liveGoal;
        } else {
          precisionGoal=&plan.precisionAt(age/4);
        }
        const auto &goal=*precisionGoal;
        ref.position=goal.head<3>();
        ref.attitude=Quaternion(goal[3],goal[4],goal[5],goal[6]).normalized();
        ref.velocity=goal.segment<3>(7);
        ref.omega=ref.attitude.conjugate()*goal.tail<3>();
      }
#endif
      const auto referencePosition=ref.position;
      const auto referenceAttitude=ref.attitude;
#ifdef HNUTER_ARRIVAL_HANDOFF
      const double previousWeight=holdWeight;
      std::array<float,84> teacherObs{};
      const V3 actorPosition=time<1. ? plan.samples.front().position : plan.goal;
      const Quaternion actorAttitude=time<1. ? plan.samples.front().attitude : plan.finalAttitude;
      if (recordTeacher) teacherObs=direct->observe(actorPosition,actorAttitude,current,held);
      if (hybrid) {
        Sample terminal=plan.samples.back();
        terminal.position=plan.goal; terminal.attitude=plan.finalAttitude;
        terminal.velocity.setZero(); terminal.omega.setZero();
        const V9 landing=command(terminal,V4::Zero(),kdOverKp,current);
        holdWeight=handoff.update(current,terminal,landing,minCmd,maxCmd,time,failed);
        const V9 actor=direct->command(actorPosition,actorAttitude,current,held);
        raw=holdWeight>0. && landing.allFinite() ? V9((1.-holdWeight)*actor+holdWeight*landing) : actor;
        handoffLog<<plan.name<<','<<time<<','<<handoff.hasAuthority()<<','<<holdWeight<<','
                  <<(current.angle-terminal.trim.head<4>()).cwiseAbs().maxCoeff()<<'\n';
      } else
#endif
#ifdef HNUTER_DIRECT_COMPARE
      if (direct
#ifdef HNUTER_ARRIVAL_HANDOFF
          && !recordTeacher
#endif
      ) {
        if (referenceTrackingActor) {
          if (direct->tracksCorrective()) {
            V13 published;
            published << ref.position,ref.attitude.w(),ref.attitude.x(),ref.attitude.y(),ref.attitude.z(),
                         ref.velocity,ref.attitude*ref.omega;
            const State measured=policySensor ? policySensor->update(current,time) : current;
            if (policyMeasurementTrace.is_open()) writePolicyMeasurement(plan,time,current,measured);
            const auto obs=direct->observeCorrective(published,measured,held,plan.samples.front().attitude);
            raw=direct->infer(obs,&held);
            writeReferenceInput(plan,time,ref,current,obs);
            if (observerTrace.is_open()) {
              observerTrace<<plan.name<<','<<time;
              if (direct->usesCorrectiveModelObserver()) {
                const auto &observer=direct->correctiveModelObserver();
                for (const auto &values:{observer.positionSample(),observer.estimatedRates(),
                    observer.heldCommand(),observer.equilibriumOffset(),observer.rawMeasurement(),observer.delayedMeasurement()})
                  for (float x:values) observerTrace<<','<<x;
              } else {
                const auto &observer=direct->correctiveObserver();
                for (float x:observer.positionSample()) observerTrace<<','<<x;
                for (float x:observer.estimatedRates()) observerTrace<<','<<x;
              }
              observerTrace<<'\n';
            }
          } else if (precisionGoal) {
            const State measured=liveMeasurement ? *liveMeasurement : (policySensor ? policySensor->update(current,time) : current);
            if (policyMeasurementTrace.is_open()) writePolicyMeasurement(plan,time,current,measured);
            State sensed=measured;
            if(option("D44_V")) sensed.velocity=priorVelocity;
            priorVelocity=measured.velocity;
            double dn[12]={};
            if(diagNoise.is_open()){
              if(!diagNoise.read(reinterpret_cast<char*>(dn),sizeof(dn))) throw std::runtime_error("noise trace exhausted");
              sensed.position+=V3(dn[0],dn[1],dn[2]);
              sensed.velocity+=V3(dn[3],dn[4],dn[5]);
              const V3 rot(dn[9],dn[10],dn[11]);
              if(rot.norm()>1.e-12) sensed.attitude=Quaternion(Eigen::AngleAxisd(rot.norm(),rot.normalized()))*measured.attitude;
              sensed.angularWorld=sensed.attitude*(measured.attitude.conjugate()*measured.angularWorld);
            }
            auto observation=direct->observeIsaacPrecision(*precisionGoal,sensed,held,usePwmTarget);
            for(int j=0;j<3;++j) {
              if(option("D44_NOW")) observation[31+j]=.2*(measured.attitude.conjugate()*measured.angularWorld)[j];
              observation[31+j]+=.2*dn[6+j];
            }

            // B receives the current axes' signed output-shaft rate (rad/s).
            // The 4 replaced slots used to hold a normalized velocity estimate.
            if(actionAnchorMode) for (int i=0;i<4;++i) observation[62+i]=float(measured.rate[i]);
            if (direct->usesComponentProbe()) {
              const Sample teacherReference=plan.teacherAt(time,centerOfMass);
              V9 nominal;
              nominal << teacherReference.command+jointVelocity.cwiseProduct(kdOverKp),teacherReference.trim.tail<5>();
              if (plan.teacherMatchesComVelocity)
                nominal+=teacherReference.gain.block<9,3>(0,3)*(teacherReference.velocity-plan.at(time).velocity);
              const V9 nativeNominal=direct->normalized(nominal);
              const V9 correction=direct->normalized(command(teacherReference,jointVelocity,kdOverKp,current))-nativeNominal;
              for (int i=0;i<9;++i) {
                observation[35+i]=nativeNominal[i];
                observation[44+i]=correction[i];
              }
            }
            const auto startedAt=std::chrono::steady_clock::now();
            if (stressDls) {
              V6 target;
              const auto &outer=outerVariants.at(index);
              raw=stressDls->command(observation,outer ? &*outer : nullptr,outerCapture.is_open() ? &target : nullptr,&arrivalOptions.at(index));
              if (outerCapture.is_open()) {
                outerCapture<<plan.name<<','<<time;
                for (float x:observation) outerCapture<<','<<x;
                for (double x:target) outerCapture<<','<<x;
                for (double x:raw) outerCapture<<','<<x;
                outerCapture<<'\n';
                if (age%400==0) outerCapture.flush();
              }
              direct->remember(raw);
            } else if (actionAnchorMode) {
              raw=actionAnchor.command(*actionAnchorMode,*direct,observation,held,previous);
              // Frozen B. Feed back actual motion only at each channel's update.
              // Gains are set once per comparison. No access to a future reference or true pose.
              if(age>0 && option("F14_ON")) {
                const double gain=option("F14_GAIN",60)*.01;
                const double rotor=option("F14_ROTOR",25)*.01;
                if(age%holdSteps==0) {
                  for(int j=0;j<4;++j){
                    const double travel=.020*measured.rate[j];
                    const double increment=raw[j]-held[j];
                    // Attenuate an additional push if the shaft is already in motion.
                    const double pending=held[j]-measured.angle[j];
                    const double load=std::min(1.,std::abs(pending*kp[j])/effortMax[j]);
                    const double learned=useHead?predictGain(measured.angle[j],measured.rate[j],pending,j):gain;
                    if(useHead) gainLog<<time<<","<<j<<","<<measured.angle[j]<<","<<measured.rate[j]<<","<<pending<<","<<learned<<"\n";
                    const double brake=std::clamp(learned*(1.+load)*travel,-.0275,.0275);
                    raw[j]=held[j]+std::clamp(increment-brake,-.055,.055);
                  }
                }
                for(int j=0;j<5;++j) {
                  const double pending=previous[j+4]-measured.thrust[j];
                  const double inc=raw[j+4]-previous[j+4];
                  if (pending*inc>0.) raw[j+4]-=std::copysign(std::min(std::abs(inc),rotor*std::abs(pending)),inc);
                }
              }
              direct->remember(raw.cwiseMax(minCmd).cwiseMin(maxCmd));
            } else {
              raw=direct->infer(observation);
            }
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-startedAt).count();
            V9 agreement=V9::Zero();
            if (compareShadow) {
              agreement=(direct->infer(observation)-raw).cwiseAbs();
              direct->remember(raw);
            }
            timing<<plan.name<<','<<time<<','<<ns<<','<<agreement.head<4>().maxCoeff()
                  <<','<<agreement.tail<5>().maxCoeff()<<'\n';
            if (age%400==0) timing.flush();
            writeReferenceInput(plan,time,ref,current,observation);
          } else {
            ref=plan.trackingAt(time,centerOfMass);
            const auto observation=direct->observeReference(ref,current,held);
            raw=direct->infer(observation);
            writeReferenceInput(plan,time,ref,current,observation);
          }
        } else {
          if (!directFollowReference) {
            ref.position=time<1. ? plan.samples.front().position : plan.goal;
            ref.attitude=time<1. ? plan.samples.front().attitude : plan.finalAttitude;
          }
          const auto obs84=direct->observe(ref.position,ref.attitude,current,held);
          const auto begin84=std::chrono::steady_clock::now();
          raw=direct->infer(obs84);
          const auto elapsed84=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin84).count();
          timing<<plan.name<<','<<time<<','<<elapsed84<<",0,0\n";
          writeReferenceInput(plan,time,ref,current,obs84);
        }
      } else
#endif
      {
#ifdef HNUTER_DIRECT_COMPARE
        if (feedforwardOnly) ref.gain.setZero();
#endif
#ifdef HNUTER_WRENCH_POLICY
        if (wrenchPolicy) {
          const Wrench feedback=wrenchPolicy->evaluate(ref,current,jointVelocity);
          const V9 correction=allocations[index].apply(plan,time,feedback);
          raw<<ref.command+jointVelocity.cwiseProduct(kdOverKp),ref.trim.tail<5>();
          raw+=correction;
          wrenchLog<<plan.name<<','<<time;
          for (double x:feedback) wrenchLog<<','<<x;
          for (double x:correction) wrenchLog<<','<<x;
          wrenchLog<<'\n';
        } else
#endif
#ifdef HNUTER_TOTAL_WRENCH
        if (totalPolicy) {
          const Sample motion=plan.trackingAt(time,centerOfMass);
          V3 preference;
          const V6 desired=totalPolicy->evaluate(motion,current,preference);
          const V3 gravity=current.attitude.conjugate()*V3(0.,0.,-9.81);
          V6 fit;
          V9 allocationChange;
#ifdef HNUTER_NEURAL_ALLOC
          const V9 previousMemory=learnedAllocation ? learnedAllocation->state() : totalAllocator->state();
          const auto features=allocationFeatures(previousMemory,desired,preference,gravity);
          if (learnedAllocation && recordAllocation) totalAllocator->reset(previousMemory);
#endif
          if (totalAllocator) {
            raw=totalAllocator->solve(desired,gravity,minCmd,maxCmd,kp,fit,preference,allocationChange);
            totalLog<<plan.name<<','<<time;
            for (double x:desired) totalLog<<','<<x;
            for (double x:fit) totalLog<<','<<x;
            for (double x:raw) totalLog<<','<<x;
            if (totalPolicy->hasAllocationOutput()) {
              for (double x:preference) totalLog<<','<<x;
              for (double x:allocationChange) totalLog<<','<<x;
            }
            totalLog<<'\n';
          }
#ifdef HNUTER_NEURAL_ALLOC
          if (recordAllocation && !failed) {
            allocationSamples<<plan.name<<','<<time;
            for (double x:features) allocationSamples<<','<<x;
            const auto &nextMemory=totalAllocator->state();
            for (double x:nextMemory) allocationSamples<<','<<x;
            for (int i=0;i<4;++i) allocationSamples<<','<<raw[i]-nextMemory[i];
            allocationSamples<<'\n';
          }
          if (learnedAllocation) raw=learnedAllocation->command(features);
#endif
        } else
#endif
        {
#ifdef HNUTER_DIRECT_COMPARE
          if (pureTakeover) raw=previous;
          else
#endif
          raw=command(plan.teacherMatchesComVelocity ? plan.teacherAt(time,centerOfMass) : ref,
                      jointVelocity,kdOverKp,current);
        }
      }
      if (!raw.allFinite()) { stop("nonfinite_command"); return; }
      const V9 target=raw.cwiseMax(minCmd).cwiseMin(maxCmd);
      previous=target;
      if (failed) previous.tail<5>().setZero();
#ifdef HNUTER_DIRECT_COMPARE
      if (precisionTeacherObserver && !failed) {
        const auto phase=age%holdSteps;
        const auto tick=age/4;
        const V13 &goal=plan.precisionAt(tick);
        const auto observation=precisionTeacherObserver->observeIsaacPrecision(goal,current,held);
        V9 teacher=previous;
        if (phase!=0) teacher.head<4>()=held;
        bool studentAuthority=false;
        if (precisionPureTakeoverMode) {
          studentAuthority=pureTakeover;
        } else if (precisionTeacherStudent) {
          const Quaternion target=Quaternion(goal[3],goal[4],goal[5],goal[6]).normalized();
          const double attitudeError=axisAngle(target.conjugate()*current.attitude).norm()*180./pi;
          const double positionError=(goal.head<3>()-current.position).norm();
          const V3 linkVelocity=current.velocity-current.angularWorld.cross(current.attitude*centerOfMass);
          const double velocityError=(goal.segment<3>(7)-linkVelocity).norm();
          const double angularVelocityError=(goal.tail<3>()-current.angularWorld).norm();
          if (precisionRecoveryCollection) {
            if (positionError>.075 || attitudeError>3. || velocityError>.45 || angularVelocityError>.80) {
              precisionRecovering=true;
              precisionRecoveryStableTicks=0;
            } else if (precisionRecovering) {
              const bool stable=positionError<=.04 && attitudeError<=1.6 && velocityError<=.15 && angularVelocityError<=.35;
              precisionRecoveryStableTicks=stable ? precisionRecoveryStableTicks+1 : 0;
              if (precisionRecoveryStableTicks>=45) precisionRecovering=false;
            }
            studentAuthority=tick>=100 && !precisionRecovering;
          } else {
            const bool velocityExit=precisionStudentTightGate && (velocityError>.15 || angularVelocityError>.25);
            const bool velocityEntry=!precisionStudentTightGate || (velocityError<=.12 && angularVelocityError<=.22);
            if (positionError>.08 || attitudeError>4. || velocityExit) precisionStudentGate=false;
            else if (positionError<=.035 && attitudeError<=1.5 && velocityEntry) precisionStudentGate=true;
            const uint64_t burstTicks=precisionStudentTightGate ? 16 : 40;
            studentAuthority=precisionStudentGate && tick>=100 && (tick-100)%120<burstTicks;
          }
        }
        auto studentObservation=observation;
        if (precisionTeacherStudent) precisionTeacherStudent->injectReferenceAcceleration(studentObservation,goal);
        if (studentAuthority) {
          raw=precisionTeacherStudent->infer(studentObservation);
          if (!raw.allFinite()) { stop("nonfinite_teacher_student_command"); return; }
          previous=raw.cwiseMax(minCmd).cwiseMin(maxCmd);
        }
        V9 issued=previous;
        if (phase!=0) issued.head<4>()=held;
        precisionTeacherTrace<<plan.name<<','<<time<<','<<phase;
        for (float x:observation) precisionTeacherTrace<<','<<x;
        for (double x:precisionTeacherObserver->normalized(teacher)) precisionTeacherTrace<<','<<x;
        for (double x:held) precisionTeacherTrace<<','<<x;
        if (precisionTeacherStudent) {
          for (double x:precisionTeacherObserver->normalized(issued)) precisionTeacherTrace<<','<<x;
          precisionTeacherTrace<<','<<studentAuthority;
        }
        precisionTeacherTrace<<'\n';
        precisionTeacherObserver->remember(pureTakeover ? raw : issued);
      }
      if (direct && direct->tracksCorrective()) direct->remember(previous);
#endif
#ifdef HNUTER_ARRIVAL_HANDOFF
      if (hybrid && (holdWeight>0. || previousWeight>0.)) direct->remember(previous);
      if (recordTeacher) {
        if (!failed) {
          demonstrations<<plan.name<<','<<time;
          for (float x:teacherObs) demonstrations<<','<<x;
          for (double x:direct->normalized(previous)) demonstrations<<','<<x;
          demonstrations<<'\n';
        }
        direct->remember(previous);
      }
#endif
      if(option("D44_T"))motorTarget(ecm,priorThrust);
      else motorTarget(ecm,previous.tail<5>());
      priorThrust=previous.tail<5>();
#ifdef HNUTER_DIRECT_COMPARE
      // Compact logs retain the same control and physics update rates.
      if (!compactFlightTelemetry || age%20==0 || (endFlightOnFailure && failed)) {
#endif
      const double ae=axisAngle(referenceAttitude.conjugate()*current.attitude).norm()*180./pi;
      const double finalAngle=axisAngle(plan.finalAttitude.conjugate()*current.attitude).norm()*180./pi;
      samples<<plan.name<<','<<time<<','<<(current.position-referencePosition).norm()<<','<<ae
          <<','<<(current.position-plan.goal).norm()<<','<<finalAngle<<','<<failed;
      for (double x:current.position) samples<<','<<x;
      samples<<','<<current.attitude.w()<<','<<current.attitude.x()<<','<<current.attitude.y()<<','<<current.attitude.z();
      for (double x:current.thrust) samples<<','<<x;
      for (int i=4;i<9;++i) samples<<','<<previous[i];
#ifdef HNUTER_DIRECT_COMPARE
      if (direct && direct->tracksCorrective())
        for (int i=0;i<4;++i) samples<<','<<previous[i];
      if (gamepad) {
        samples<<','<<flightEpoch<<','<<plotToggles;
        for (double x:referencePosition) samples<<','<<x;
        samples<<','<<referenceAttitude.w()<<','<<referenceAttitude.x()<<','<<referenceAttitude.y()<<','<<referenceAttitude.z();
      }
#endif
      samples<<'\n';
#ifdef HNUTER_DIRECT_COMPARE
      if (gamepad) samples.flush();
      }
      if (gamepad && age%400==0) actuators.flush();
#endif
    }
#ifdef HNUTER_DIRECT_COMPARE
    if (gustTicks>0) {
      base.AddWorldWrench(ecm,math::Vector3d(4.,0.,0.),math::Vector3d(0.,.15,0.));
      --gustTicks;
    }
#endif
    if (age%holdSteps==0) {
      held=previous.head<4>();
#ifdef HNUTER_DIRECT_COMPARE
      if (precisionRj1LatchAverage) {
        const double current=raw[rj1Channel];
        if (haveRj1RawLatch)
          held[rj1Channel]=std::clamp(.5*(previousRj1RawLatch+current),minCmd[rj1Channel],maxCmd[rj1Channel]);
        previousRj1RawLatch=current;
        haveRj1RawLatch=true;
      }
#endif
    }
    V4 internalTarget=pwmResponse ? pwmResponse->advance(held,lastServoEffort) : held;
    const int mask=option("D44_MASK",15);
    for (int j=0;j<4;++j) if(!(mask & (1<<j))) internalTarget[j]=held[j];
    const V4 effort=(kp.cwiseProduct(internalTarget-current.angle)-kd.cwiseProduct(current.rate)).cwiseMax(-effortMax).cwiseMin(effortMax);
    lastServoEffort=effort;
    for (int i=0;i<4;++i) write<components::JointForceCmd>(ecm,servos[i],std::vector<double>{effort[i]});
#ifdef HNUTER_DIRECT_COMPARE
    if (!compactFlightTelemetry || age%20==0) {
#endif
    actuators<<plan.name<<','<<time;
    for (const auto &values:{V4(current.angle),V4(current.rate),V4(effort),V4(held),V4(raw.head<4>())})
      for (double x:values) actuators<<','<<x;
    if (pwmResponse) {
      for (double x:internalTarget) actuators<<','<<x;
      for (double x:pwmResponse->loadFraction()) actuators<<','<<x;
    }
    actuators<<'\n';
#ifdef HNUTER_DIRECT_COMPARE
    }
    if (endFlightOnFailure && failed && age%4==0) {
      if (++index==plans.size()) stop("completed");
      else nextCase=true;
      return;
    }
#endif
#ifdef HNUTER_NEURAL_ALLOC
    if (stopOnFailure && failed && age%4==0) {
      if (++index==plans.size()) stop("completed");
      else nextCase=true;
    }
#endif
  }
};
}  // namespace retarget

GZ_ADD_PLUGIN(retarget::GazeboTracker,gz::sim::System,gz::sim::ISystemConfigure,gz::sim::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(retarget::GazeboTracker,"HnuterGazeboRetarget")
