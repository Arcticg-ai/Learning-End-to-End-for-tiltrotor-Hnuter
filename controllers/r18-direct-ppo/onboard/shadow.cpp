#include "controller.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace r18;
using Clock=std::chrono::steady_clock;

int main(int argc, char** argv) {
  size_t count=0;
  try {
    check(argc==3,"Usage: r18-shadow MODEL.onnx --check|--stream < input.csv");
    bool test=std::string(argv[2])=="--check";
    check(test || std::string(argv[2])=="--stream","Unsupported mode");
    Controller controller(argv[1]);
    double obs_err=0,action_err=0,joint_err=0,thrust_err=0;
    std::string line;
    std::vector<double> micros;
    if (!test) std::cout<<"t_s,rj2_rad,lj2_rad,rj1_rad,lj1_rad,xyj1_N,xyj2_N,xyj3_N,xyj4_N,xyj5_N\n";
    std::cout<<std::setprecision(10);
    while (std::getline(std::cin,line)) {
      const int n=test ? 126 : 29;
      check(std::count(line.begin(),line.end(),',')==n-1,"Incorrect CSV field count");
      std::istringstream in(line);
      std::array<double,126> x{};
      for (int j=0;j<n;++j) {
        check(bool(in>>x[j]) && std::isfinite(x[j]),"Bad CSV number");
        if (j<n-1) check(in.get()==',',"Invalid delimiter");
      }
      in>>std::ws;
      check(in.eof(),"Trailing data");
      const Sample s{x[0],{x[1],x[2],x[3]},{x[4],x[5],x[6],x[7]},
                     {x[8],x[9],x[10]},{x[11],x[12],x[13]},
                     {x[14],x[15],x[16],x[17]},{x[18],x[19],x[20],x[21]},
                     {x[22],x[23],x[24]},{x[25],x[26],x[27],x[28]}};
      auto start=Clock::now();
      Packet p=controller.step(s);
      if (test) {
        micros.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
        for (int j=0;j<84;++j) obs_err=std::max(obs_err,std::abs(x[29+j]-p.obs[j]));
        for (int j=0;j<9;++j) action_err=std::max(action_err,std::abs(x[113+j]-p.action[j]));
        for (int j=0;j<4;++j) joint_err=std::max(joint_err,std::abs(x[122+j]-p.q[j]));
        for (int j=0;j<5;++j) {
          const double expected=std::clamp(thrust[j]+.5*x[117+j],min_n[j],max_n[j]);
          thrust_err=std::max(thrust_err,std::abs(expected-p.thrust_n[j]));
        }
        if (count==0) {
          controller.reset();
          auto first=controller.step(s);
          check(first.obs==p.obs && first.action==p.action,"Reset mismatch");
        }
      } else {
        std::cout<<s.t;
        for (auto a:p.q) std::cout<<','<<a;
        for (auto a:p.thrust_n) std::cout<<','<<a;
        std::cout<<std::endl;
      }
      ++count;
    }
    check(std::cin.eof() && count>0,"Incomplete input");
    if (test) {
      std::sort(micros.begin(),micros.end());
      std::cout<<"frames="<<count<<" observation_max="<<obs_err<<" action_max="<<action_err
               <<" joint_max_rad="<<joint_err<<" thrust_max_N="<<thrust_err
               <<" p50_us="<<micros[count/2]<<" p99_us="<<micros[count*99/100]<<std::endl;
      check(count==359 && obs_err<.0001 && action_err<.0001 && joint_err<.00003 && thrust_err<.00006,
            "Original controller comparison failed");
    }
  } catch (const std::exception& e) {
    std::cerr<<"Stopped before frame "<<count+1<<": "<<e.what()<<'\n';
    return 1;
  }
}
