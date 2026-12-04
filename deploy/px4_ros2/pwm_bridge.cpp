#include "channel_map.hpp"
#include "legacy_actor.hpp"

#include <nav_msgs/msg/odometry.hpp>
#include <px4_msgs/msg/actuator_motors.hpp>
#include <px4_msgs/msg/actuator_servos.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <chrono>
#include <fstream>
#include <limits>

namespace {
using namespace retarget;
using px4_msgs::msg::ActuatorMotors;
using px4_msgs::msg::ActuatorServos;
using px4_msgs::msg::OffboardControlMode;
using px4_msgs::msg::VehicleOdometry;
using px4_msgs::msg::VehicleStatus;
using Reference=nav_msgs::msg::Odometry;
using Commands=std_msgs::msg::Float64MultiArray;

Json::Value readConfig(const std::string &path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open configuration "+path);
  Json::Value value;
  file>>value;
  return value;
}

bool fresh(int64_t now,uint64_t sample,int64_t maximumAge) {
  if (sample==0 || sample>uint64_t(std::numeric_limits<int64_t>::max())) return false;
  const int64_t age=now-static_cast<int64_t>(sample);
  return age>=-5000 && age<=maximumAge;
}

bool orientationValid(const Quaternion &q) {
  return q.coeffs().allFinite() && std::abs(q.squaredNorm()-1.)<.02;
}

template<class Vector> V3 xyz(const Vector &value) {
  return {value.x,value.y,value.z};
}

template<class Message> std::string px4Output(std::string name) {
  if (Message::MESSAGE_VERSION) name+="_v"+std::to_string(Message::MESSAGE_VERSION);
  return "/fmu/out/"+name;
}

std::optional<State> toPolicyState(const VehicleOdometry &odom,const V3 &comOffset) {
  const Quaternion nedFromFrd(odom.q[0],odom.q[1],odom.q[2],odom.q[3]);
  if (odom.pose_frame!=VehicleOdometry::POSE_FRAME_NED || !orientationValid(nedFromFrd)) return {};
  const Eigen::Matrix3d enuFromNed=(Eigen::Matrix3d()<<0,1,0,1,0,0,0,0,-1).finished();
  const Eigen::Matrix3d frdFromFlu=V3(1,-1,-1).asDiagonal();
  const Eigen::Matrix3d enuFromFrd=enuFromNed*nedFromFrd.normalized().toRotationMatrix();
  State out{};
  out.attitude=Quaternion(enuFromFrd*frdFromFlu);
  out.position=enuFromNed*Eigen::Map<const Eigen::Vector3f>(odom.position.data()).cast<double>();
  out.angularWorld=enuFromFrd*Eigen::Map<const Eigen::Vector3f>(odom.angular_velocity.data()).cast<double>();
  const V3 velocity=Eigen::Map<const Eigen::Vector3f>(odom.velocity.data()).cast<double>();
  if (odom.velocity_frame==VehicleOdometry::VELOCITY_FRAME_NED) out.velocity=enuFromNed*velocity;
  else if (odom.velocity_frame==VehicleOdometry::VELOCITY_FRAME_BODY_FRD) out.velocity=enuFromFrd*velocity;
  else return {};
  out.velocity+=out.angularWorld.cross(out.attitude*comOffset);
  if (!out.position.allFinite() || !out.velocity.allFinite() || !out.angularWorld.allFinite()) return {};
  out.rate.setZero(); out.thrust.setZero(); out.angle.setZero();
  return out;
}

class PwmBridge : public rclcpp::Node {
 public:
  PwmBridge() : Node("hnuter_pwm_bridge") {
    const auto manifest=readConfig(declare_parameter<std::string>("manifest",""));
    actor=std::make_unique<LegacyActor>(declare_parameter<std::string>("model",""),manifest);
    if (!actor->tracksIsaacPrecision() || actor->usesComponentProbe())
      throw std::runtime_error("Expected the deployable Hnuter 103-input actor");
    actor->setPrecisionAlignedActuatorClock(true);
    actor->setPrecisionGyroDelay(1);
    com=row<3>(manifest["base_link_com_urdf_m"]);
    const V5 thrust=row<5>(manifest["hover_trim_thrusts_N"]);
    initial << row<4>(manifest["hover_trim_servos_rad"]),thrust;
    for (int i=0;i<4;++i) {
      lower[i]=manifest["servos"][i]["lower"].asDouble();
      upper[i]=manifest["servos"][i]["upper"].asDouble();
    }
    for (int i=0;i<5;++i) {
      const auto &rotor=manifest["rotors"][i];
      const double maximum=rotor["max_thrust_N"].asDouble();
      lower[4+i]=std::max(thrust[i]-50.,rotor["bidirectional"].asBool() ? -maximum : 0.);
      upper[4+i]=std::min(thrust[i]+50.,maximum);
    }
    const auto mapPath=declare_parameter<std::string>("calibration","");
    const auto shadowInitial=declare_parameter("shadow_initial_command",std::vector<double>{});
    if (!shadowInitial.empty()) {
      if (shadowInitial.size()!=9 || !mapPath.empty())
        throw std::runtime_error("A shadow initial command requires nine channels and no calibration file");
      initial=Eigen::Map<const V9>(shadowInitial.data());
    }
    if (!mapPath.empty()) {
      calibration.emplace(readConfig(mapPath),manifest);
      initial=calibration->initial;
      for (int i=0;i<9;++i) {
        const auto &map=calibration->channels[i];
        lower[i]=std::max(lower[i],map.physical.front());
        upper[i]=std::min(upper[i],map.physical.back());
      }
      motors=create_publisher<ActuatorMotors>("~/px4/actuator_motors",1);
      servos=create_publisher<ActuatorServos>("~/px4/actuator_servos",1);
      mode=create_publisher<OffboardControlMode>("~/px4/offboard_control_mode",1);
      statusSub=create_subscription<VehicleStatus>(px4Output<VehicleStatus>("vehicle_status"),rclcpp::SensorDataQoS().keep_last(1),
        [this](VehicleStatus::ConstSharedPtr msg) {
          status=std::move(msg);
          if (active && !offboard(timeUs())) stopCycle();
        });
    }
    if (!initial.allFinite() || !com.allFinite() || (initial.array()<lower.array()).any() ||
        (initial.array()>upper.array()).any()) throw std::runtime_error("Initial command exceeds the actuator bounds");
    resetActor();
    commands=create_publisher<Commands>("~/commands",1);
    odomSub=create_subscription<VehicleOdometry>(px4Output<VehicleOdometry>("vehicle_odometry"),rclcpp::SensorDataQoS().keep_last(1),
      [this](VehicleOdometry::ConstSharedPtr msg) {
        if (odom && msg->reset_counter!=odom->reset_counter) stopCycle();
        odom=std::move(msg);
      });
    referenceSub=create_subscription<Reference>("~/reference",rclcpp::SensorDataQoS().keep_last(1),
      [this](Reference::ConstSharedPtr msg) { control(*msg); });
    watchdog=create_wall_timer(std::chrono::milliseconds(10),[this] {
      const int64_t now=timeUs();
      if (lastReference && (!fresh(now,lastReference,25000) || !stateFresh(now) || (active && !offboard(now))))
        stopCycle();
    });
  }

 private:
  int64_t timeUs() { return get_clock()->now().nanoseconds()/1000; }

  bool stateFresh(int64_t now) const { return odom && fresh(now,odom->timestamp_sample,30000); }
  bool statusFresh(int64_t now) const {
    return status && fresh(now,status->timestamp,600000) && !status->failsafe;
  }
  bool offboard(int64_t now) const {
    return statusFresh(now) && status->arming_state==VehicleStatus::ARMING_STATE_ARMED &&
           status->nav_state==VehicleStatus::NAVIGATION_STATE_OFFBOARD;
  }

  void resetActor() {
    actor->reset(); actor->remember(initial);
    held=initial.head<4>();
    tick=0;
  }

  void stopCycle() {
    if (active) {
      faulted=true;
      RCLCPP_ERROR(get_logger(),"PX4 command stream interrupted. The bridge must be restarted before reuse.");
    }
    active=false;
    lastReference=0;
    resetActor();
  }

  void control(const Reference &ref) {
    const int64_t now=timeUs(), stamp=rclcpp::Time(ref.header.stamp).nanoseconds()/1000;
    const auto &q=ref.pose.pose.orientation;
    const Quaternion attitude(q.w,q.x,q.y,q.z);
    if (!stateFresh(now) || stamp<=0 || !fresh(now,stamp,25000) || ref.header.frame_id!="enu" ||
        ref.child_frame_id!="base_link" || !orientationValid(attitude)) { stopCycle(); return; }
    if (lastReference && std::abs(stamp-lastReference-10000)>1000) { stopCycle(); return; }
    const auto velocity=attitude.normalized()*xyz(ref.twist.twist.linear);
    const auto omega=attitude.normalized()*xyz(ref.twist.twist.angular);
    V13 goal;
    goal << xyz(ref.pose.pose.position),q.w,q.x,q.y,q.z,velocity,omega;
    auto state=toPolicyState(*odom,com);
    if (!state || !goal.allFinite()) { stopCycle(); return; }
    lastReference=stamp;
    const bool outputEnabled=calibration && !faulted && offboard(now);
    if (active && !outputEnabled) { stopCycle(); return; }
    if (outputEnabled && !active) resetActor();
    active=outputEnabled;

    state->angle=held;
    const auto observation=actor->observeIsaacPrecision(goal,*state,held,true);
    V9 command=actor->infer(observation);
    if (!command.allFinite()) { stopCycle(); return; }
    command=command.cwiseMax(lower).cwiseMin(upper);
    const bool latch=(tick++%2)==0;
    if (latch) held=command.head<4>();
    command.head<4>()=held;
    Commands physical;
    physical.data.assign(command.data(),command.data()+command.size());
    commands->publish(physical);
    if (calibration && !faulted && statusFresh(now)) {
      OffboardControlMode heartbeat;
      heartbeat.timestamp=timeUs();
      heartbeat.direct_actuator=true;
      mode->publish(heartbeat);
    }
    if (active) publishActuators(command,latch);
  }

  void publishActuators(const V9 &command,bool latch) {
    constexpr float unused=std::numeric_limits<float>::quiet_NaN();
    ActuatorMotors mt;
    ActuatorServos sv;
    mt.timestamp=sv.timestamp=timeUs();
    mt.timestamp_sample=sv.timestamp_sample=odom->timestamp_sample;
    mt.reversible_flags=calibration->reversible;
    mt.control.fill(unused); sv.control.fill(unused);
    for (int i=0;i<9;++i) {
      const auto &map=calibration->channels[i];
      if (i<4) sv.control[map.slot]=map.encode(command[i]);
      else mt.control[map.slot]=map.encode(command[i]);
    }
    motors->publish(mt);
    if (latch) servos->publish(sv);
  }

  std::unique_ptr<LegacyActor> actor;
  std::optional<Calibration> calibration;
  V3 com;
  V4 held;
  V9 initial,lower,upper;
  int64_t lastReference{};
  uint64_t tick{};
  bool active{},faulted{};
  VehicleOdometry::ConstSharedPtr odom;
  VehicleStatus::ConstSharedPtr status;
  rclcpp::Subscription<VehicleOdometry>::SharedPtr odomSub;
  rclcpp::Subscription<VehicleStatus>::SharedPtr statusSub;
  rclcpp::Subscription<Reference>::SharedPtr referenceSub;
  rclcpp::Publisher<Commands>::SharedPtr commands;
  rclcpp::Publisher<ActuatorMotors>::SharedPtr motors;
  rclcpp::Publisher<ActuatorServos>::SharedPtr servos;
  rclcpp::Publisher<OffboardControlMode>::SharedPtr mode;
  rclcpp::TimerBase::SharedPtr watchdog;
};
}  // namespace

int main(int argc,char **argv) {
  rclcpp::init(argc,argv);
  int result=0;
  try {
    rclcpp::spin(std::make_shared<PwmBridge>());
  } catch (const std::exception &error) {
    RCLCPP_ERROR(rclcpp::get_logger("hnuter_pwm_bridge"),"%s",error.what());
    result=1;
  }
  rclcpp::shutdown();
  return result;
}
