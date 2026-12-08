#pragma once
#include "HashVoxelMath.hpp"
#include "PointCloud.hpp"
namespace cgmli::lidar::detail {
using hashvoxel::Vec;using hashvoxel::Mat;
struct MotionState {Mat rotation=hashvoxel::identity();Vec position,velocity;Mat biasRotation,positionBg,positionBa,velocityBg,velocityBa;};
struct DeskewSegment {
    int64_t left=0,right=0,start=0,stop=0;
    MotionState initial;
    Vec gyro0,gyro1,accel0,accel1,gyroBias,accelBias;
};
struct DeskewParameters {Mat R_SL,R_LW;Vec r_SL,r_LW,gravity;int64_t offset=0;bool bias=false,timeMotion=false;};
struct DeskewResult {Point point;double jacobian[18]{};Mat rotation;Vec timeVelocity;bool valid=false;};
CGMLI_LIDAR_HD inline MotionState advance(const DeskewSegment& s,int64_t time,Vec gravity,bool bias) {
    using namespace hashvoxel;
    const double dt=double(time-s.start)*1e-9;
    const double f=0.5*(double(s.start-s.left)+double(time-s.left))/double(s.right-s.left);
    const Vec omega=s.gyro0*(1-f)+s.gyro1*f-s.gyroBias,specific=s.accel0*(1-f)+s.accel1*f-s.accelBias;
    MotionState out;const auto& a=s.initial;out.rotation=a.rotation*expSO3(omega*dt);
    const Vec acceleration=(a.rotation*specific+out.rotation*specific)*0.5-gravity;
    out.position=a.position+a.velocity*dt+acceleration*(0.5*dt*dt);out.velocity=a.velocity+acceleration*dt;
    if(bias) {
        out.biasRotation=a.biasRotation-(a.rotation*leftJacobian(omega*dt))*dt;
        const Mat accelBg=(skew(a.rotation*specific)*a.biasRotation+skew(out.rotation*specific)*out.biasRotation)*(-0.5);
        const Mat accelBa=(a.rotation+out.rotation)*(-0.5);
        out.positionBg=a.positionBg+a.velocityBg*dt+accelBg*(0.5*dt*dt);
        out.positionBa=a.positionBa+a.velocityBa*dt+accelBa*(0.5*dt*dt);
        out.velocityBg=a.velocityBg+accelBg*dt;out.velocityBa=a.velocityBa+accelBa*dt;
    }
    return out;
}
CGMLI_LIDAR_HD inline DeskewResult deskewOne(Point point,const DeskewSegment* segments,int count,DeskewParameters p) {
    using namespace hashvoxel;
    DeskewResult result;result.point=point;
    const auto t=point.timestampNs+p.offset;
    int low=0,high=count;while(low<high) {const int m=(low+high)/2;if(segments[m].stop<=t) low=m+1;else high=m;}
    if(low>=count || t<segments[low].start) return result;
    const auto& s=segments[low];const auto motion=advance(s,t,p.gravity,p.bias);
    const Vec ray=motion.rotation*(p.R_SL*Vec{point.x,point.y,point.z}+p.r_SL);
    const Vec xyz=p.R_LW*(ray+motion.position)+p.r_LW;
    if(!(fabs(xyz.x)<3.4e38&&fabs(xyz.y)<3.4e38&&fabs(xyz.z)<3.4e38)) return result;
    result.point.x=float(xyz.x);result.point.y=float(xyz.y);result.point.z=float(xyz.z);
    if(p.bias) {
        const Mat bg=motion.positionBg-skew(ray)*motion.biasRotation;
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) {result.jacobian[6*r+c]=bg(r,c);result.jacobian[6*r+3+c]=motion.positionBa(r,c);}
    }
    if(p.timeMotion) {
        const double dt=double(t-s.start)*1e-9,rate=0.5/(double(s.right-s.left)*1e-9);
        const double f=0.5*(double(s.start-s.left)+double(t-s.left))/double(s.right-s.left);
        const Vec omega=s.gyro0*(1-f)+s.gyro1*f-s.gyroBias,specific=s.accel0*(1-f)+s.accel1*f-s.accelBias;
        const Vec angular=s.initial.rotation*(leftJacobian(omega*dt)*(omega+(s.gyro1-s.gyro0)*(dt*rate)));
        const Vec accelerationRate=((s.initial.rotation+motion.rotation)*((s.accel1-s.accel0)*rate)+cross(angular,motion.rotation*specific))*0.5;
        result.rotation=motion.rotation;result.timeVelocity=motion.velocity+accelerationRate*(0.5*dt*dt)+cross(angular,ray);
    }
    result.valid=true;return result;
}
#ifdef CGMLI_ENABLE_CUDA_ORB
void cudaDeskew(const DeskewParameters&,const std::vector<DeskewSegment>&,const std::vector<Point>&,std::vector<DeskewResult>&);
#endif
}
