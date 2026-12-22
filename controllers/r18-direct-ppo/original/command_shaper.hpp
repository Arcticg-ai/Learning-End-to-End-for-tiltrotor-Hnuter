#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <string>

struct CommandShaper {
  std::array<double,4> position{},velocity{};
  void reset(const std::array<double,4>& q) {position=q;velocity.fill(0.);}
  void step(const std::array<double,4>& requested,const std::array<double,4>& lower,
            const std::array<double,4>& upper,const std::string& mode,double vmax,double amax,double dt=.01) {
    for(int i=0;i<4;++i){
      const double target=std::clamp(requested[i],lower[i],upper[i]),old=position[i];
      if(mode=="none")position[i]=target;
      else if(mode=="rate")position[i]+=std::clamp(target-old,-vmax*dt,vmax*dt);
      else {
        const double error=target-old;
        const double desired=std::copysign(std::min({std::abs(error)/dt,vmax,std::sqrt(2*amax*std::abs(error))}),error);
        double speed=velocity[i]+std::clamp(desired-velocity[i],-amax*dt,amax*dt);
        const double safeHi=std::max(0.,std::sqrt(2*amax*std::max(upper[i]-old,0.))-.5*amax*dt);
        const double safeLo=std::max(0.,std::sqrt(2*amax*std::max(old-lower[i],0.))-.5*amax*dt);
        speed=std::clamp(speed,-safeLo,safeHi);
        position[i]=std::clamp(old+speed*dt,lower[i],upper[i]);
      }
      velocity[i]=(position[i]-old)/dt;
    }
  }
};
