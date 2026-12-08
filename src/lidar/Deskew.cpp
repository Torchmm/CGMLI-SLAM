#include "LidarFrontend.hpp"
#include "DeskewMath.hpp"
#include <factor/BodyImuFactor.hpp>
#include <backend/GravityDirection.hpp>
#include <algorithm>
#include <cmath>
namespace cgmli::lidar {
bool deskew(const VirtualFrame& frame,const ImuMeasurementDeque& samples,const ImuParameters& imu,
    const kinematics::Transformation& T_SL,std::vector<Point>& output,std::vector<PointBiasJacobian>* bias,
    std::vector<PointTimeMotion>* timeMotion) {
#ifndef CGMLI_ENABLE_CUDA_ORB
    return deskewReference(frame,samples,imu,T_SL,output,bias,timeMotion);
#else
    using namespace detail;
    std::string error;
    if(!factor::validImuInterval(samples,frame.anchor.time,frame.end,error,imu.max_sample_gap)
        ||!frame.anchor.T_WS.T().allFinite()||!frame.anchor.velocity.allFinite()||!frame.anchor.gyroBias.allFinite()
        ||!frame.anchor.accelBias.allFinite()||!backend::validGravityDirection(frame.anchor.gravityDirection)
        ||!T_SL.T().allFinite()||std::abs(double(frame.offsetNs))>1e9) return false;
    const int64_t begin=int64_t(frame.anchor.time.toNSec()),end=int64_t(frame.end.toNSec());
    int64_t previous=begin-frame.offsetNs;
    for(const auto& point:frame.raw) {
        if(point.timestampNs<previous||point.timestampNs<begin-frame.offsetNs||point.timestampNs>=end-frame.offsetNs) return false;
        previous=point.timestampNs;
    }
    const auto vec=[](const Eigen::Vector3d& x) {return Vec{x.x(),x.y(),x.z()};};
    const auto mat=[](const Eigen::Matrix3d& x) {Mat out;for(int r=0;r<3;++r) for(int c=0;c<3;++c) out(r,c)=x(r,c);return out;};
    DeskewParameters parameters;const auto inverse=(frame.anchor.T_WS*T_SL).inverse();
    parameters.R_SL=mat(T_SL.C());parameters.r_SL=vec(T_SL.r());parameters.R_LW=mat(inverse.C());parameters.r_LW=vec(inverse.r());
    parameters.gravity=vec(imu.g*frame.anchor.gravityDirection);parameters.offset=frame.offsetNs;parameters.bias=bool(bias);parameters.timeMotion=bool(timeMotion);
    MotionState motion;motion.rotation=mat(frame.anchor.T_WS.C());motion.position=vec(frame.anchor.T_WS.r());motion.velocity=vec(frame.anchor.velocity);
    std::vector<DeskewSegment> segments;segments.reserve(samples.size());
    for(size_t k=1;k<samples.size();++k) {
        DeskewSegment s;s.left=samples[k-1].timeStamp.toNSec();s.right=samples[k].timeStamp.toNSec();s.start=std::max(begin,s.left);s.stop=std::min(end,s.right);
        if(s.stop<=s.start) continue;
        s.initial=motion;s.gyro0=vec(samples[k-1].measurement.gyroscopes);s.gyro1=vec(samples[k].measurement.gyroscopes);
        s.accel0=vec(samples[k-1].measurement.accelerometers);s.accel1=vec(samples[k].measurement.accelerometers);
        s.gyroBias=vec(frame.anchor.gyroBias);s.accelBias=vec(frame.anchor.accelBias);segments.push_back(s);
        motion=detail::advance(s,s.stop,parameters.gravity,bool(bias));
    }
    std::vector<DeskewResult> results;cudaDeskew(parameters,segments,frame.raw,results);
    if(std::any_of(results.begin(),results.end(),[](const auto& r) {return !r.valid;})) return false;
    std::vector<Point> points;std::vector<PointBiasJacobian> jacobians;std::vector<PointTimeMotion> motions;
    points.reserve(results.size());if(bias) jacobians.reserve(results.size());if(timeMotion) motions.reserve(results.size());
    for(const auto& r:results) {
        points.push_back(r.point);
        if(bias) {PointBiasJacobian J;for(int a=0;a<3;++a) for(int b=0;b<6;++b) J(a,b)=r.jacobian[6*a+b];jacobians.push_back(J);}
        if(timeMotion) {Eigen::Matrix3d R;for(int a=0;a<3;++a) for(int b=0;b<3;++b) R(a,b)=r.rotation(a,b);
            motions.push_back({R,{r.timeVelocity.x,r.timeVelocity.y,r.timeVelocity.z}});}
    }
    output.swap(points);if(bias) bias->swap(jacobians);if(timeMotion) timeMotion->swap(motions);return true;
#endif
}
}
