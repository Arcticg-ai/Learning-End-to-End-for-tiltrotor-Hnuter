#pragma once

#include "tracker.hpp"
#include "horizontal_authority.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <iostream>
#include <linux/joystick.h>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

namespace retarget {

struct GamepadState {
  double yaw{}, lift{}, forward{}, right{};
  double leftTrigger{}, rightTrigger{};
  bool leftBumper{}, rightBumper{}, leftTriggerButton{}, rightTriggerButton{};
  bool level{}, gust{}, resetButton{}, restart{}, plot{}, connected{};
  bool resetPressed{}, startPressed{};
  unsigned plotPresses{};
};

class LinuxGamepad {
  using Clock = std::chrono::steady_clock;
  std::string device;
  int fd{-1};
  Clock::time_point retry{};
  std::array<__u8, ABS_CNT> axisMap{};
  std::array<__u16, KEY_MAX - BTN_MISC + 1> buttonMap{};
  GamepadState input;

  void disconnect() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    if (input.connected) std::cout << "Hnuter gamepad disconnected; holding position and levelling\n" << std::flush;
    input = {};
    retry = Clock::now() + std::chrono::seconds(1);
  }

  void button(unsigned code, bool down, bool initial) {
    if (code == BTN_TL) input.leftBumper = down;
    if (code == BTN_TR) input.rightBumper = down;
    if (code == BTN_TL2) input.leftTriggerButton = down;
    if (code == BTN_TR2) input.rightTriggerButton = down;
    if (code == BTN_SOUTH) {
      input.resetPressed |= down && !input.resetButton && !initial;
      input.resetButton = down;
    }
    if (code == BTN_EAST) {
      if (down && !input.plot && !initial) ++input.plotPresses;
      input.plot = down;
    }
    if (code == BTN_NORTH) input.level = down;
    if (code == BTN_WEST) input.gust = down;
    if (code == BTN_START) {
      input.startPressed |= down && !input.restart && !initial;
      input.restart = down;
    }
  }

 public:
  explicit LinuxGamepad(std::string path) : device(std::move(path)) {}
  ~LinuxGamepad() { if (fd >= 0) ::close(fd); }
  LinuxGamepad(const LinuxGamepad &) = delete;
  LinuxGamepad &operator=(const LinuxGamepad &) = delete;

  const GamepadState &read() {
    input.resetPressed=false;
    input.startPressed=false;
    input.plotPresses=0;
    if (fd < 0) {
      if (Clock::now() < retry) return input;
      fd = ::open(device.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
      if (fd < 0 || ioctl(fd, JSIOCGAXMAP, axisMap.data()) < 0 || ioctl(fd, JSIOCGBTNMAP, buttonMap.data()) < 0) {
        disconnect();
        return input;
      }
      input.connected = true;
      std::array<char, 128> name{};
      ioctl(fd, JSIOCGNAME(name.size()), name.data());
      std::cout << "Hnuter gamepad connected: " << name.data() << " (" << device << ")\n" << std::flush;
    }
    js_event event{};
    for (;;) {
      const auto n = ::read(fd, &event, sizeof(event));
      if (n < 0 && errno == EINTR) continue;
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
      if (n != sizeof(event)) {
        disconnect();
        break;
      }
      const auto type = event.type & ~JS_EVENT_INIT;
      if (type == JS_EVENT_BUTTON) button(buttonMap[event.number], event.value != 0, event.type & JS_EVENT_INIT);
      if (type != JS_EVENT_AXIS || event.number >= axisMap.size()) continue;
      const double value = std::clamp(event.value / 32767., -1., 1.);
      switch (axisMap[event.number]) {
        case ABS_X: input.yaw = value; break;
        case ABS_Y: input.lift = value; break;
        case ABS_Z: input.leftTrigger = (value + 1.) / 2.; break;
        case ABS_RX: input.right = value; break;
        case ABS_RY: input.forward = value; break;
        case ABS_RZ: input.rightTrigger = (value + 1.) / 2.; break;
      }
    }
    return input;
  }
};

class GamepadReference {
  static constexpr double dt = .01;
  static constexpr double rad = 3.14159265358979323846 / 180.;
  static double shape(double x) {
    const double u = std::copysign(std::max(0., (std::abs(x) - .10) / .90), x);
    return .65 * u + .35 * u * u * u;
  }
  static double advance(double rate, double target, double acceleration) {
    return rate + std::clamp(dt / (.12 + dt) * (target - rate), -acceleration * dt, acceleration * dt);
  }
  static double trigger(double analog, bool digital) {
    return digital ? 1. : std::max(0., (analog - .05) / .95);
  }
  static V3 limited(V3 value, double bound) {
    const double magnitude = value.norm();
    if (magnitude > bound) value *= bound / magnitude;
    return value;
  }
  static double blend(double value, double start, double stop) {
    const double x = std::clamp((value - start) / (stop - start), 0., 1.);
    return x * x * (3. - 2. * x);
  }
  static double trackingScale(const V3 &lead, const V3 &demand, double start, double stop) {
    return 1. - blend(lead.dot(demand.normalized()), start, stop);
  }

  V3 position{V3::Zero()};
  V3 translationSpeed{V3::Zero()}, bodyRate{V3::Zero()};
  Quaternion attitude{Quaternion::Identity()};
  double yaw{}, yawRate{};
  double minimumAltitude{.9}, maximumAltitude{5.};
  bool levelling{};

  void advanceHorizontal(V3 demand, const HorizontalAuthority *authority) {
    demand.z()=0.;
    const double cap=authority ? authority->speed(demand) : 1.6;
    demand=limited(demand,cap);
    const V3 current(translationSpeed.x(),translationSpeed.y(),0.);
    const V3 error=demand-current;
    double acceleration=authority ? authority->acceleration(error) : 2.4;
    // When authority collapses, let the reference withdraw its existing lead.
    if (error.dot(current)<0.) acceleration=std::max(acceleration,.18);
    translationSpeed+=limited(dt/(.12+dt)*error,acceleration*dt);
  }

 public:
  void reset(const V3 &initial, const Quaternion &initialAttitude, double floor=.9, double ceiling=5.) {
    *this = {};
    position = initial;
    attitude = initialAttitude.normalized();
    minimumAltitude = floor;
    maximumAltitude = ceiling;
    const auto rotation = attitude.toRotationMatrix();
    yaw = std::atan2(rotation(1, 0), rotation(0, 0));
  }

  double heading() const { return yaw; }

  void rebaseHeading(double delta) {
    const Quaternion shift(Eigen::AngleAxisd(delta,V3::UnitZ()));
    attitude=shift*attitude;
    yaw=std::remainder(yaw+delta,360.*rad);
  }

  V13 step(const GamepadState &input, const State *measured=nullptr,
           const HorizontalAuthority *authority=nullptr) {
    const GamepadState neutral;
    const auto &pad = input.connected ? input : neutral;
    const double roll = pad.leftBumper - trigger(pad.leftTrigger, pad.leftTriggerButton);
    const double pitch = pad.rightBumper - trigger(pad.rightTrigger, pad.rightTriggerButton);
    const Quaternion heading(Eigen::AngleAxisd(yaw, V3::UnitZ()));
    if (!pad.connected || pad.level) levelling = true;
    else if (roll != 0. || pitch != 0.) levelling = false;
    V3 demand(roll * 45. * rad, pitch * 45. * rad, 0.);
    if (levelling) demand = 4. * axisAngle(attitude.conjugate() * heading);
    demand = limited(demand, 45. * rad);
    double yawDemand = -60. * rad * shape(pad.yaw);
    V3 horizontal = limited(heading * V3(-1.6 * shape(pad.forward), -1.6 * shape(pad.right), 0.), 1.6);
    double vertical = -.8 * shape(pad.lift);

    // Share the motion budget when translating and turning at an appreciable tilt.
    const V3 up = attitude * V3::UnitZ();
    const double inclination = std::acos(std::clamp(up.z(), -1., 1.));
    const double tilted = blend(inclination, 25. * rad, 70. * rad);
    const double turn = std::max(demand.norm() / (45. * rad), std::abs(yawDemand) / (60. * rad));
    const double travel = std::max(horizontal.norm() / 1.6, std::abs(vertical) / .8);
    const double turnAndTilt = tilted * blend(turn, .08, .55);
    horizontal *= 1. - .85 * turnAndTilt;
    vertical *= 1. - .80 * turnAndTilt;
    demand *= 1. - .5 * tilted * travel;
    yawDemand *= 1. - .7 * tilted * travel;

    // Cap fast motion farther into a large tilt while preserving slow commands and returns.
    const double outward = -(attitude * demand.normalized()).cross(up).z() / std::max(.1, up.head<2>().norm());
    const double tiltLimit = 45. - 30. * blend(inclination, 80. * rad, 140. * rad) * blend(outward, 0., .7);
    demand = limited(demand, tiltLimit * rad);

    if (measured) {
      // Slow the requested component only when it would increase the tracking lead.
      const V3 positionLead = position - measured->position + .12 * (translationSpeed - measured->velocity);
      horizontal *= trackingScale(positionLead, horizontal, .06, .24);
      vertical *= trackingScale(positionLead, V3(0., 0., vertical), .07, .24);
      const V3 referenceRateWorld = attitude * bodyRate + yawRate * V3::UnitZ();
      const V3 angleLead = measured->attitude * axisAngle(measured->attitude.conjugate() * attitude)
          + .12 * (referenceRateWorld - measured->angularWorld);
      const double tiltScale = trackingScale(angleLead, attitude * demand, 4. * rad, 15. * rad);
      const double yawScale = trackingScale(angleLead, V3(0., 0., yawDemand), 4. * rad, 15. * rad);
      demand *= tiltScale;
      yawDemand *= yawScale;
      const double angularScale = 1. - tilted * (1. - std::min(tiltScale, yawScale));
      horizontal *= angularScale;
      vertical *= angularScale;
    }

    bodyRate += limited(dt / (.12 + dt) * (demand - bodyRate), 180. * rad * dt);
    yawRate = advance(yawRate, yawDemand, 180. * rad);
    yaw = std::remainder(yaw + yawRate * dt, 360. * rad);
    // Integrate body roll and pitch and a world-vertical yaw without an Euler singularity.
    const Quaternion previousAttitude = attitude;
    const double rate = bodyRate.norm();
    const Quaternion tiltStep = rate > 1e-12 ? Quaternion(Eigen::AngleAxisd(rate * dt, bodyRate / rate))
                                             : Quaternion::Identity();
    attitude = (Quaternion(Eigen::AngleAxisd(yawRate * dt, V3::UnitZ())) * attitude * tiltStep).normalized();
    // Limit acceleration in world coordinates, including direction changes during yaw.
    advanceHorizontal(horizontal,authority);
    translationSpeed.z() = advance(translationSpeed.z(), vertical, 1.6);
    const V3 last = position;
    position += translationSpeed * dt;
    position.z() = std::clamp(position.z(), minimumAltitude, maximumAltitude);
    if ((position.z() == minimumAltitude && translationSpeed.z() < 0.) ||
        (position.z() == maximumAltitude && translationSpeed.z() > 0.))
      translationSpeed.z() = 0.;
    const V3 angular = axisAngle(attitude * previousAttitude.conjugate()) / dt;
    V13 result;
    result << position, attitude.w(), attitude.x(), attitude.y(), attitude.z(), (position - last) / dt, angular;
    return result;
  }

  V13 follow(const V13 &demand,const State &measured,const HorizontalAuthority *authority) {
    V3 speed=demand.segment<3>(7)+1.4*(demand.head<3>()-position);
    speed.z()=0.;
    const V3 lead=position-measured.position+.12*(translationSpeed-measured.velocity);
    speed*=trackingScale(lead,speed,.06,.24);
    advanceHorizontal(speed,authority);
    position.head<2>()+=dt*translationSpeed.head<2>();
    V13 result=demand;
    result.head<3>()=position;
    result.segment<3>(7)=V3(translationSpeed.x(),translationSpeed.y(),0.);
    return result;
  }
};

}  // namespace retarget
