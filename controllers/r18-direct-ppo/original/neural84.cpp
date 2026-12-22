// Actuator-level inference on the native Hnuter Gazebo 8 articulated model.
#include <gz/sim/System.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/Events.hh>
#include <gz/sim/components/Actuators.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <gz/sim/components/JointPosition.hh>
#include <gz/sim/components/JointVelocity.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/double.pb.h>
#include <gz/plugin/Register.hh>
#include <json/json.h>
#include <onnxruntime_cxx_api.h>
#include <fstream>
#include <iomanip>
#include <array>
#include <cmath>
#include <random>
#include <filesystem>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include "command_shaper.hpp"
#include "obs_extra.hpp"
#include <gz/sim/components/JointForceCmd.hh>

using namespace gz;using namespace gz::sim;
class HnuterR18Neural84:public System,public ISystemConfigure,public ISystemPreUpdate {
  Entity modelEntity{kNullEntity};Link base;Model model;
  std::array<Entity,4> servos;std::array<Entity,5> rotors;
  std::array<transport::Node::Publisher,4> pubs;transport::Node node;
  Json::Value config,protocol,failures{Json::arrayValue};
  EventManager *eventManager{};
  std::ofstream log;std::string directory;
  Ort::Env ortEnv{ORT_LOGGING_LEVEL_WARNING,"hnuter"};std::unique_ptr<Ort::Session> session;
  std::string inputName,outputName;
  std::vector<float> observations;int actorInputDim=34;std::array<std::array<float,7>,4> policyHistory{};bool policyHistoryReady=false;std::array<float,9> actions{};
  std::mt19937 rng;std::uniform_real_distribution<double> uniform{-1.,1.};
  int clearedVelocityOverrides{};double lastControl{-1},phaseStart{},duration{};int phase{-1};bool failed{},finished{},resetPending{};
  math::Vector3d reference;math::Quaterniond referenceQ;
  CommandShaper shaper;
  std::array<double,4> rawJoint{},jointFiltered{};
  bool jointFilterReady=false;Extra84 extra;std::array<double,4> estimatedHeld{},lastSent{};long long holdTick=-1;
  void setPhase(int index,EntityComponentManager &ecm,double now) {
    phase=index;phaseStart=now;failed=false;
    const auto &c=protocol["cases"][phase];duration=c["duration_s"].asDouble();
    if(c.isMember("diagnostic_seed"))rng.seed(c["diagnostic_seed"].asUInt());
    if(c.get("reset_before",false).asBool()){
      const auto initial=c.get("initial_state",Json::Value());bool custom=initial.isObject();
      math::Pose3d startPose(0,0,1.8,0,0,0);
      if(custom){const auto &p=initial["root_xyz_qwxyz"];startPose=math::Pose3d(math::Vector3d(p[0].asDouble(),p[1].asDouble(),p[2].asDouble()),math::Quaterniond(p[3].asDouble(),p[4].asDouble(),p[5].asDouble(),p[6].asDouble()));}
      model.SetWorldPoseCmd(ecm,startPose);
      base.SetLinearVelocity(ecm,math::Vector3d::Zero);base.SetAngularVelocity(ecm,math::Vector3d::Zero);
      actions.fill(0.f);
      for(int i=0;i<4;++i){
        double q=custom?initial["joint_positions_rad"][i].asDouble():(config.isMember("hover_trim_joint_positions_rad")?config["hover_trim_joint_positions_rad"][i]:config["hover_trim_servos_rad"][i]).asDouble();
        double command=custom?initial["joint_command_rad"][i].asDouble():config["hover_trim_servos_rad"][i].asDouble();
        Joint(servos[i]).ResetPosition(ecm,{q});Joint(servos[i]).ResetVelocity(ecm,{0.});msgs::Double value;value.set_data(command);pubs[i].Publish(value);
        if(custom)actions[i]=(command-config["hover_trim_servos_rad"][i].asDouble())/.25;
      }
      std::array<double,4> initialCommand{};
      for(int i=0;i<4;++i)initialCommand[i]=custom?initial["joint_command_rad"][i].asDouble():config["hover_trim_servos_rad"][i].asDouble();
      shaper.reset(initialCommand);jointFilterReady=false;policyHistoryReady=false;extra.reset();estimatedHeld=initialCommand;lastSent=initialCommand;
      msgs::Actuators trimCommand;
      for(int i=0;i<5;++i){
        double thrust=custom?initial["thrusts_N"][i].asDouble():config["hover_trim_thrusts_N"][i].asDouble();
        double speed=std::copysign(std::sqrt(std::abs(thrust)/config["rotors"][i]["motorConstant"].asDouble()),thrust);
        double v=config["rotors"][i]["turning_direction"].asDouble()*speed/config["rotors"][i]["rotorVelocitySlowdownSim"].asDouble();
        Joint(rotors[i]).ResetVelocity(ecm,{v});trimCommand.add_velocity(speed);
        if(custom)actions[4+i]=(thrust-config["hover_trim_thrusts_N"][i].asDouble())/.5;
      }
      auto component=ecm.Component<components::Actuators>(modelEntity);if(component)component->Data()=trimCommand;else ecm.CreateComponent(modelEntity,components::Actuators(trimCommand));
      resetPending=true;
    }
  }
  void finish(const std::string &status) {
    log.flush();Json::Value value;
    value["runtime_source_sha256"]=protocol["native_runtime_source_sha256"];value["command_shaping"]=protocol["command_shaping"];value["joint_filter_tau_s"]=protocol["joint_filter_tau_s"];value["status"]=status;value["velocity_override_resets_cleared"]=clearedVelocityOverrides;value["runtime_reset_semantics"]="One physics step velocity reset then remove command components";value["failed_cases"]=failures;
    value["scheduled_cases"]=protocol["cases"].size();value["actor_observations"]=actorInputDim;value["actions"]=9;
    value["policy_sha256"]=protocol["policy_sha256"];value["model_source_sha256"]=protocol["model_source_sha256"];value["trial"]=protocol["name"];value["seed"]=protocol["seed"];
    std::ofstream out(directory+"/execution.json");out<<value;out.close();
    finished=true;eventManager->Emit<gz::sim::events::Stop>();
  }
 public:
  void Configure(const Entity &entity,const std::shared_ptr<const sdf::Element> &sdf,EntityComponentManager &ecm,EventManager &manager) override {
    modelEntity=entity;model=Model(entity);eventManager=&manager;
    std::ifstream m(sdf->Get<std::string>("manifest"));m>>config;
    std::ifstream p(sdf->Get<std::string>("protocol"));p>>protocol;
    directory=protocol["output"].asString();std::filesystem::create_directories(directory);
    rng.seed(protocol["seed"].asUInt());
    Ort::SessionOptions options;options.SetIntraOpNumThreads(1);options.SetInterOpNumThreads(1);
    session=std::make_unique<Ort::Session>(ortEnv,protocol["onnx"].asCString(),options);
    Ort::AllocatorWithDefaultOptions allocator;
    inputName=session->GetInputNameAllocated(0,allocator).get();outputName=session->GetOutputNameAllocated(0,allocator).get();
    const auto inputShape=session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    actorInputDim=inputShape.at(1);if(actorInputDim!=84)throw std::runtime_error("Unsupported actor interface");observations.resize(actorInputDim,0.f);
    base=Link(model.LinkByName(ecm,"base_link"));base.EnableVelocityChecks(ecm);
    for(int i=0;i<4;++i){servos[i]=model.JointByName(ecm,config["servos"][i]["joint"].asString());Joint(servos[i]).EnableVelocityCheck(ecm);pubs[i]=node.Advertise<msgs::Double>("/model/hnuter/"+config["servos"][i]["topic"].asString());}
    for(int i=0;i<5;++i){rotors[i]=model.JointByName(ecm,config["rotors"][i]["joint"].asString());Joint(rotors[i]).EnableVelocityCheck(ecm);}
    log.open(directory+"/samples.csv");log<<std::setprecision(10);
    log<<"sim_time,case,case_time,ref_x,ref_y,ref_z,ref_qw,ref_qx,ref_qy,ref_qz,x,y,z,qw,qx,qy,qz,vx_com,vy_com,vz_com,wx,wy,wz,position_error_m,orientation_error_deg,failed";
    for(int i=0;i<4;++i)log<<",joint"<<i;
    for(int i=0;i<5;++i)log<<",thrust"<<i;
    for(int i=0;i<9;++i)log<<",action"<<i;
    for(int i=0;i<actorInputDim;++i)log<<",obs"<<i;for(const char* prefix:{"cmd_joint","cmd_vel","raw_joint","actual_qd","pid_force","obs_held"})for(int i=0;i<4;++i)log<<","<<prefix<<i;log<<"\n";
  }
  void PreUpdate(const UpdateInfo &info,EntityComponentManager &ecm) override {
    if(info.paused || finished)return;
    const double now=std::chrono::duration<double>(info.simTime).count();
    if(phase<0)setPhase(0,ecm,now);
    if(resetPending){
      ecm.RemoveComponent<components::LinearVelocityCmd>(base.Entity());
      ecm.RemoveComponent<components::AngularVelocityCmd>(base.Entity());
      ecm.RemoveComponent<components::WorldLinearVelocityCmd>(base.Entity());
      ecm.RemoveComponent<components::WorldAngularVelocityCmd>(base.Entity());
      ++clearedVelocityOverrides;resetPending=false;lastControl=now;return;
    }
    if(ecm.Component<components::LinearVelocityCmd>(base.Entity()) || ecm.Component<components::AngularVelocityCmd>(base.Entity())){finish("unexpected_velocity_override");return;}
    const auto &c=protocol["cases"][phase];double elapsed=now-phaseStart;
    if(elapsed>=duration){if(phase+1>=static_cast<int>(protocol["cases"].size())){finish("completed");return;}setPhase(phase+1,ecm,now);return;}
    if(c.isMember("force") && elapsed>=c["force"]["start_s"].asDouble() && elapsed<c["force"]["start_s"].asDouble()+c["force"]["duration_s"].asDouble())base.AddWorldForce(ecm,math::Vector3d(c["force"]["world_N"][0].asDouble(),c["force"]["world_N"][1].asDouble(),c["force"]["world_N"][2].asDouble()));
    if(c.isMember("torque") && elapsed>=c["torque"]["start_s"].asDouble() && elapsed<c["torque"]["start_s"].asDouble()+c["torque"]["duration_s"].asDouble())base.AddWorldWrench(ecm,math::Vector3d::Zero,math::Vector3d(c["torque"]["world_Nm"][0].asDouble(),c["torque"]["world_Nm"][1].asDouble(),c["torque"]["world_Nm"][2].asDouble()));
    auto servoTick=static_cast<long long>(std::floor((now+1e-9)/.02));
    if(servoTick!=holdTick){estimatedHeld=lastSent;holdTick=servoTick;}
    if(now-lastControl<.009999)return;lastControl=now;
    auto pose=base.WorldPose(ecm);auto angular=base.WorldAngularVelocity(ecm);
    math::Vector3d com(config["base_link_com_urdf_m"][0].asDouble(),config["base_link_com_urdf_m"][1].asDouble(),config["base_link_com_urdf_m"][2].asDouble());
    auto velocity=base.WorldLinearVelocity(ecm,com);
    if(!pose || !angular || !velocity)return;
    Json::Value target=c["target"];
    if(c.isMember("continuous_roll")){
      const auto &s=c["continuous_roll"];double ramp=s["ramp_s"].asDouble(),hold=s["hold_s"].asDouble(),fraction=0.;
      if(elapsed<ramp){double u=elapsed/ramp;fraction=10*std::pow(u,3)-15*std::pow(u,4)+6*std::pow(u,5);}
      else if(elapsed<ramp+hold)fraction=1.;
      else if(elapsed<2*ramp+hold){double u=(elapsed-ramp-hold)/ramp;fraction=1.-(10*std::pow(u,3)-15*std::pow(u,4)+6*std::pow(u,5));}
      double angle=s["angle_deg"].asDouble()*fraction;target=Json::Value(Json::arrayValue);
      for(double x:{0.,0.,1.8,std::cos(angle*M_PI/360.),std::sin(angle*M_PI/360.),0.,0.})target.append(x);
    }
    const double warmup=c.get("hover_before_s",0.).asDouble();
    if(elapsed<warmup){target=Json::Value(Json::arrayValue);for(double x:{0.,0.,1.8,1.,0.,0.,0.})target.append(x);}
    else if(c.get("trajectory",false).asBool()){int index=static_cast<int>((elapsed-warmup)/.01)%static_cast<int>(protocol["trajectory"].size());target=protocol["trajectory"][index];}
    reference=math::Vector3d(target[0].asDouble(),target[1].asDouble(),target[2].asDouble());referenceQ=math::Quaterniond(target[3].asDouble(),target[4].asDouble(),target[5].asDouble(),target[6].asDouble());
    const auto trueQ=pose->Rot();auto measurementQ=trueQ;auto measurementP=pose->Pos();auto measurementV=*velocity;
    bool noise=protocol.get("observation_noise",false).asBool();
    if(noise){for(int i=0;i<3;++i){measurementP[i]+=.005*uniform(rng)*protocol.get("position_noise",true).asBool();measurementV[i]+=.005*uniform(rng)*protocol.get("velocity_noise",true).asBool();}math::Vector3d axis(uniform(rng),uniform(rng),uniform(rng));axis.Normalize();measurementQ=math::Quaterniond(axis,.01745329252*uniform(rng)*protocol.get("attitude_noise",true).asBool())*trueQ;}
    math::Vector3d gp=measurementQ.Inverse().RotateVector(reference-measurementP);
    math::Matrix3d rootR(measurementQ),goalR(measurementQ.Inverse()*referenceQ);
    auto vb=measurementQ.Inverse().RotateVector(measurementV);auto wb=trueQ.Inverse().RotateVector(*angular);
    int k=0;for(int i=0;i<3;++i)observations[k++]=gp[i];
    std::array<double,4> joint{};
    for(int i=0;i<4;++i){auto state=ecm.Component<components::JointPosition>(servos[i]);if(!state || state->Data().empty())return;joint[i]=state->Data()[0];observations[k++]=joint[i]-config["hover_trim_servos_rad"][i].asDouble()+(noise?.01745329252*uniform(rng)*protocol.get("joint_noise",true).asBool():0.);}
    const double filterTau=protocol.get("joint_filter_tau_s",0.).asDouble();
    for(int i=0;i<4;++i){double value=observations[3+i];if(filterTau>0.){if(jointFilterReady)value=jointFiltered[i]+.01/(filterTau+.01)*(value-jointFiltered[i]);jointFiltered[i]=value;observations[3+i]=value;}}
    jointFilterReady=true;
    for(int row=0;row<2;++row)for(int col=0;col<3;++col)observations[k++]=rootR(row,col);
    for(int row=0;row<2;++row)for(int col=0;col<3;++col)observations[k++]=goalR(row,col);
    for(float a:actions)observations[k++]=a;
    for(int i=0;i<3;++i)observations[k++]=vb[i];
    for(int i=0;i<3;++i)observations[k++]=.2*(wb[i]+(noise?.005*uniform(rng)*protocol.get("gyro_noise",true).asBool():0.));
    for(float &o:observations){if(!std::isfinite(o)){finish("nonfinite_observation");return;}o=std::clamp(o,-100.f,100.f);}
    double pe=pose->Pos().Distance(reference),ae=2.*std::acos(std::clamp(std::abs(trueQ.Dot(referenceQ)),0.,1.))*180./M_PI;
    if(elapsed>=warmup+.2 && (pose->Pos().Z()<.12 || pose->Pos().Length()>20.) && !failed){failed=true;failures.append(c["name"]);}
    if(actorInputDim==62 || actorInputDim==84){
      std::array<float,7> current{};for(int i=0;i<4;++i)current[i]=observations[3+i];for(int i=0;i<3;++i)current[4+i]=observations[31+i];
      if(!policyHistoryReady){for(auto &row:policyHistory)row=current;policyHistoryReady=true;}
      for(int h=0;h<4;++h)for(int j=0;j<7;++j)observations[34+h*7+j]=policyHistory[h][j];
      for(int h=3;h>0;--h)policyHistory[h]=policyHistory[h-1];policyHistory[0]=current;
    }
    if(actorInputDim==84){
      std::array<double,4> trim{},limits{};for(int i=0;i<4;i++){trim[i]=config["hover_trim_servos_rad"][i].asDouble();limits[i]=config["signal_velocity_reference_rad_s"][i].asDouble();}
      extra.update(observations.data(),trim,estimatedHeld,limits,{reference.X(),reference.Y(),reference.Z()},{referenceQ.W(),referenceQ.X(),referenceQ.Y(),referenceQ.Z()});
    }
    auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);std::array<int64_t,2> shape{1,actorInputDim};auto tensor=Ort::Value::CreateTensor<float>(memory,observations.data(),observations.size(),shape.data(),2);
    const char *inputs[]={inputName.c_str()};const char *outputs[]={outputName.c_str()};auto result=session->Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
    const float *out=result[0].GetTensorData<float>();for(int i=0;i<9;++i){if(!std::isfinite(out[i])){finish("nonfinite_action");return;}actions[i]=std::clamp(out[i],-100.f,100.f);}
    std::array<double,4> lower{},upper{};
    for(int i=0;i<4;++i){rawJoint[i]=config["hover_trim_servos_rad"][i].asDouble()+.25*actions[i];lower[i]=config["servos"][i]["lower"].asDouble();upper[i]=config["servos"][i]["upper"].asDouble();}
    const auto &commandShape=protocol["command_shaping"];
    shaper.step(rawJoint,lower,upper,commandShape.get("mode","none").asString(),commandShape.get("vmax_rad_s",1.5).asDouble(),commandShape.get("amax_rad_s2",10.).asDouble());
    msgs::Actuators command;
    for(int i=0;i<5;++i){double desired=config["hover_trim_thrusts_N"][i].asDouble()+.5*actions[4+i];double maxT=config["rotors"][i]["max_thrust_N"].asDouble();desired=std::clamp(desired,config["rotors"][i]["bidirectional"].asBool()?-maxT:0.,maxT);if(failed)desired=0.;command.add_velocity(std::copysign(std::sqrt(std::abs(desired)/config["rotors"][i]["motorConstant"].asDouble()),desired));}
    auto component=ecm.Component<components::Actuators>(modelEntity);if(component)component->Data()=command;else ecm.CreateComponent(modelEntity,components::Actuators(command));
    for(int i=0;i<4;++i){double targetQ=shaper.position[i];targetQ=std::clamp(targetQ,config["servos"][i]["lower"].asDouble(),config["servos"][i]["upper"].asDouble());msgs::Double value;value.set_data(targetQ);pubs[i].Publish(value);lastSent[i]=targetQ;}
    log<<now<<","<<c["name"].asString()<<","<<elapsed<<","<<reference.X()<<","<<reference.Y()<<","<<reference.Z()<<","<<referenceQ.W()<<","<<referenceQ.X()<<","<<referenceQ.Y()<<","<<referenceQ.Z()<<","<<pose->Pos().X()<<","<<pose->Pos().Y()<<","<<pose->Pos().Z()<<","<<trueQ.W()<<","<<trueQ.X()<<","<<trueQ.Y()<<","<<trueQ.Z()<<","<<velocity->X()<<","<<velocity->Y()<<","<<velocity->Z()<<","<<wb.X()<<","<<wb.Y()<<","<<wb.Z()<<","<<pe<<","<<ae<<","<<failed;
    for(double q:joint)log<<","<<q;
    for(int i=0;i<5;++i){auto state=ecm.Component<components::JointVelocity>(rotors[i]);double v=state && !state->Data().empty()?state->Data()[0]:NAN;double real=v*config["rotors"][i]["rotorVelocitySlowdownSim"].asDouble();log<<","<<config["rotors"][i]["turning_direction"].asDouble()*real*std::abs(real)*config["rotors"][i]["motorConstant"].asDouble();}
    for(float a:actions)log<<","<<a;for(float o:observations)log<<","<<o;
    for(double q:shaper.position)log<<","<<q;for(double v:shaper.velocity)log<<","<<v;for(double q:rawJoint)log<<","<<q;
    for(int i=0;i<4;++i){auto v=ecm.Component<components::JointVelocity>(servos[i]);log<<","<<(v && !v->Data().empty()?v->Data()[0]:NAN);}
    for(int i=0;i<4;++i){auto v=ecm.Component<components::JointForceCmd>(servos[i]);log<<","<<(v && !v->Data().empty()?v->Data()[0]:NAN);}for(double v:estimatedHeld)log<<","<<v;log<<"\n";
    if(static_cast<int>(now*100)%100==0)log.flush();
  }
};
GZ_ADD_PLUGIN(HnuterR18Neural84,System,ISystemConfigure,ISystemPreUpdate)
