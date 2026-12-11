// 阅读导引：去畸变 CPU/CUDA 共用的无 Eigen 数学；由 Deskew.cpp 构造段，CudaHashMap.cu 按点调用。
// 所有 MotionState 位置/速度与偏置平移导数都在 W；时间字段纳秒，积分内部乘 1e-9 转秒。
#pragma once
#include "HashVoxelMath.hpp"
#include "PointCloud.hpp"
namespace cgmli::lidar::detail {
using hashvoxel::Vec;using hashvoxel::Mat;
// rotation 为 R_WS；biasRotation 表示世界左扰动对 bg 的导数；Bg/Ba 后缀分别对应陀螺/加计偏置。
struct MotionState {Mat rotation=hashvoxel::identity();Vec position,velocity;Mat biasRotation,positionBg,positionBa,velocityBg,velocityBa;};
// left/right 是原 IMU 两端采样时刻，start/stop 是裁剪后有效半开区间；initial 属于 start，
// 不能把 start 当作 gyro0 的采样时刻，否则边界裁剪会改变插值。
struct DeskewSegment {
    int64_t left=0,right=0,start=0,stop=0;
    MotionState initial;
    Vec gyro0,gyro1,accel0,accel1,gyroBias,accelBias;
};
struct DeskewParameters {Mat R_SL,R_LW;Vec r_SL,r_LW,gravity;int64_t offset=0;bool bias=false,timeMotion=false;};
struct DeskewResult {Point point;double jacobian[18]{};Mat rotation;Vec timeVelocity;bool valid=false;};
// 以原样本区间比例的中点值扣除偏置，右乘 expSO3(omega·dt)；
// 两端姿态旋转同一比力后平均，减去世界重力，再传播位置、速度及可选偏置导数。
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
// 按 stop 二分查找首个 stop>t 的段，再检查 t>=start；失败保留 valid=false。
// 点变换为 R_LW·(R_WS·(R_SL·p_L+r_SL)+p_WS)+r_LW，输出在锚点雷达系。
CGMLI_LIDAR_HD inline DeskewResult deskewOne(Point point,const DeskewSegment* segments,int count,DeskewParameters p) {
    using namespace hashvoxel;
    DeskewResult result;result.point=point;
    const auto t=point.timestampNs+p.offset;
// 段列表必须按时间有序且有效段不倒置；二分只读段数组，点线程之间无共享运动状态。
// 边界t==stop跳到后段，与Frontend和CPU参考的半开区间约定一致。
    int low=0,high=count;while(low<high) {const int m=(low+high)/2;if(segments[m].stop<=t) low=m+1;else high=m;}
    if(low>=count || t<segments[low].start) return result;
    const auto& s=segments[low];const auto motion=advance(s,t,p.gravity,p.bias);
    const Vec ray=motion.rotation*(p.R_SL*Vec{point.x,point.y,point.z}+p.r_SL);
    const Vec xyz=p.R_LW*(ray+motion.position)+p.r_LW;
    if(!(fabs(xyz.x)<3.4e38&&fabs(xyz.y)<3.4e38&&fabs(xyz.z)<3.4e38)) return result;
    result.point.x=float(xyz.x);result.point.y=float(xyz.y);result.point.z=float(xyz.z);
// 雅可比依旧是世界点导数：旋转杆臂项 -skew(ray)·biasRotation 与位置项相加，
// 未乘 R_LW；调用方会按其因子参数化转为锚点机体系。
    if(p.bias) {
        const Mat bg=motion.positionBg-skew(ray)*motion.biasRotation;
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) {result.jacobian[6*r+c]=bg(r,c);result.jacobian[6*r+3+c]=motion.positionBa(r,c);}
    }
// 计算当前离散积分对段末时刻的解析导数，包含 IMU 插值变化、角运动扫动和平台速度。
// rotation 只在请求 timeMotion 时填写，供测量协方差旋转和在线外参线性化使用。
    if(p.timeMotion) {
        const double dt=double(t-s.start)*1e-9,rate=0.5/(double(s.right-s.left)*1e-9);
        const double f=0.5*(double(s.start-s.left)+double(t-s.left))/double(s.right-s.left);
        const Vec omega=s.gyro0*(1-f)+s.gyro1*f-s.gyroBias,specific=s.accel0*(1-f)+s.accel1*f-s.accelBias;
        const Vec angular=s.initial.rotation*(leftJacobian(omega*dt)*(omega+(s.gyro1-s.gyro0)*(dt*rate)));
        const Vec accelerationRate=((s.initial.rotation+motion.rotation)*((s.accel1-s.accel0)*rate)+cross(angular,motion.rotation*specific))*0.5;
        result.rotation=motion.rotation;result.timeVelocity=motion.velocity+accelerationRate*(0.5*dt*dt)+cross(angular,ray);
    }
// 仅当找到合法段且锚点坐标可表示为float后置valid；其余Point元数据先从原始点完整复制。
    result.valid=true;return result;
}
#ifdef CGMLI_ENABLE_CUDA_ORB
void cudaDeskew(const DeskewParameters&,const std::vector<DeskewSegment>&,const std::vector<Point>&,std::vector<DeskewResult>&);
#endif
}
