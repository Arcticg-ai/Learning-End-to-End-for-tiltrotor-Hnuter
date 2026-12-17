#pragma once
#include <array>
#include <cmath>
#include <algorithm>
struct Extra84 {
 std::array<double,4> qprev{},qdest{},mean{},variance{},goalq{};
 std::array<double,3> goalp{};
 bool ready=false,windowReady=false,active=false; double age=0.;
 void reset(){ready=false;windowReady=false;active=false;age=0.;qprev.fill(0.);qdest.fill(0.);mean.fill(0.);variance.fill(0.);goalq.fill(0.);goalp.fill(0.);}
 void update(float *o,const std::array<double,4>& trim,const std::array<double,4>& held,const std::array<double,4>& limits,const std::array<double,3>& p,const std::array<double,4>& q,bool stationary=true){
  std::array<double,4> qobs{};for(int i=0;i<4;i++){qobs[i]=o[3+i]+trim[i];double raw=std::clamp((qobs[i]-qprev[i])/.01,-1.5*limits[i],1.5*limits[i]);double est=qdest[i]+(.01/.06)*(raw-qdest[i]);qdest[i]=ready?est:0.;qprev[i]=qobs[i];o[62+i]=qdest[i]/limits[i];o[66+i]=held[i]/M_PI;o[70+i]=(held[i]-qobs[i])/M_PI;}ready=true;
  double trace=o[13]+o[17]+(o[13]*o[17]-o[14]*o[16]);double ae=std::acos(std::clamp((trace-1.)*.5,-1.,1.));double pe=std::sqrt(o[0]*o[0]+o[1]*o[1]+o[2]*o[2]);
  bool changed=false;for(int i=0;i<3;i++)changed=changed||std::abs(p[i]-goalp[i])>1e-5;double dot=0.;for(int i=0;i<4;i++)dot+=q[i]*goalq[i];changed=changed||std::abs(dot)<1.-1e-6;
  bool first=!windowReady||changed;bool previous=first?false:active;bool exitPhase=previous&&(pe>.5||ae>40.*M_PI/180.||!stationary);bool enter=!previous&&(pe<.25&&ae<15.*M_PI/180.)&&stationary;bool nowActive=(previous&&!exitPhase)||enter;bool resetWindow=first||enter||exitPhase||!nowActive;
  if(resetWindow){mean=qobs;variance.fill(0.);age=0.;}else{double alpha=1.-std::exp(-.01/2.);for(int i=0;i<4;i++){double delta=qobs[i]-mean[i];mean[i]+=alpha*delta;variance[i]=std::max(0.,(1.-alpha)*(variance[i]+alpha*delta*delta));}age+=.01;}
  active=nowActive;windowReady=true;goalp=p;goalq=q;
  for(int i=0;i<4;i++){o[74+i]=std::clamp(mean[i]/M_PI,-100.,100.);o[78+i]=std::clamp(std::sqrt(variance[i])/(10.*M_PI/180.),-100.,100.);}o[82]=active?1.f:0.f;o[83]=std::min(age,10.)/10.;
 }
};
