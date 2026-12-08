#include "LidarFrontend.hpp"
#include <factor/BodyImuFactor.hpp>
#include <backend/LeftSE3Manifold.hpp>
#include <backend/GravityDirection.hpp>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace cgmli::lidar {
namespace {
constexpr double nsToSeconds=1e-9;
constexpr int64_t maximumScanGapNs=20000000;
constexpr size_t maximumStoredGaps=64;

struct Motion {
    Eigen::Quaterniond orientation;
    Eigen::Vector3d position, velocity;
};

struct BiasDerivatives {
    Eigen::Matrix3d rotation=Eigen::Matrix3d::Zero(); // Left rotation perturbation in W.
    PointBiasJacobian position=PointBiasJacobian::Zero(),velocity=PointBiasJacobian::Zero();
};

BiasDerivatives advanceBias(const BiasDerivatives& start,const Motion& a,const Motion& b,
    const Eigen::Vector3d& omega,const Eigen::Vector3d& specific,double dt) {
    BiasDerivatives out;
    const Eigen::Matrix3d R0=a.orientation.toRotationMatrix(),R1=b.orientation.toRotationMatrix();
    out.rotation=start.rotation-dt*R0*backend::leftJacobianSO3(omega*dt);
    PointBiasJacobian acceleration;
    acceleration.leftCols<3>()=-0.5*(backend::skew(R0*specific)*start.rotation+backend::skew(R1*specific)*out.rotation);
    acceleration.rightCols<3>()=-0.5*(R0+R1);
    out.position=start.position+dt*start.velocity+0.5*dt*dt*acceleration;
    out.velocity=start.velocity+dt*acceleration;
    return out;
}

// Trapezoidal angular rate and specific force over one clipped IMU segment.
Motion advance(const Motion& start,const Eigen::Vector3d& omega,const Eigen::Vector3d& specific,
    double dt,const Eigen::Vector3d& gravity) {
    const Eigen::Vector3d angle=omega*dt;
    const double theta=angle.norm();
    Eigen::Quaterniond delta=Eigen::Quaterniond::Identity();
    if(theta>0) delta=Eigen::Quaterniond(Eigen::AngleAxisd(theta,angle/theta));
    const Eigen::Quaterniond q=(start.orientation*delta).normalized();
    const Eigen::Vector3d acceleration=0.5*(start.orientation*specific+q*specific)-gravity;
    return {q,start.position+dt*start.velocity+0.5*dt*dt*acceleration,start.velocity+dt*acceleration};
}

int64_t ns(const Time& time) { return int64_t(time.toNSec()); }

int64_t checkedOffset(double seconds) {
    if(!std::isfinite(seconds) || std::abs(seconds)>1)
        throw std::invalid_argument("LiDAR time offset must be finite and within one second");
    return std::llround(seconds*1e9);
}
}

bool deskewReference(const VirtualFrame& frame,const ImuMeasurementDeque& samples,const ImuParameters& imu,
    const kinematics::Transformation& T_SL,std::vector<Point>& output,std::vector<PointBiasJacobian>* biasJacobians,
    std::vector<PointTimeMotion>* timeMotion) {
    std::string error;
    if(!factor::validImuInterval(samples,frame.anchor.time,frame.end,error,imu.max_sample_gap)
        || !frame.anchor.T_WS.T().allFinite() || !frame.anchor.velocity.allFinite()
        || !frame.anchor.gyroBias.allFinite() || !frame.anchor.accelBias.allFinite()
        || !backend::validGravityDirection(frame.anchor.gravityDirection)) return false;
    const auto begin=ns(frame.anchor.time), end=ns(frame.end);
    // Guard a caller-supplied raw frame before adding a signed offset.
    if(std::abs(double(frame.offsetNs))>1e9) return false;
    const auto T_L0W=(frame.anchor.T_WS*T_SL).inverse();
    const auto q_L0W=T_L0W.q(), q_SL=T_SL.q();
    const Eigen::Vector3d r_L0W=T_L0W.r(),r_SL=T_SL.r(),gravity=imu.g*frame.anchor.gravityDirection;
    Motion motion{frame.anchor.T_WS.q(),frame.anchor.T_WS.r(),frame.anchor.velocity};
    BiasDerivatives derivatives;
    std::vector<PointBiasJacobian> jacobians;
    if(biasJacobians) jacobians.reserve(frame.raw.size());
    std::vector<PointTimeMotion> pointMotion;
    if(timeMotion) pointMotion.reserve(frame.raw.size());
    std::vector<Point> result;
    result.reserve(frame.raw.size());
    size_t i=0;
    for(size_t k=1;k<samples.size() && i<frame.raw.size();++k) {
        const int64_t left=ns(samples[k-1].timeStamp),right=ns(samples[k].timeStamp);
        const int64_t start=std::max(begin,left), stop=std::min(end,right);
        if(stop<=start) continue;
        const auto& a=samples[k-1].measurement; const auto& b=samples[k].measurement;
        const double startFraction=double(start-left)/double(right-left);
        const auto integrate=[&](int64_t time,BiasDerivatives& partial) {
            const double f=0.5*(startFraction+double(time-left)/double(right-left));
            const Eigen::Vector3d omega=(1-f)*a.gyroscopes+f*b.gyroscopes-frame.anchor.gyroBias;
            const Eigen::Vector3d specific=(1-f)*a.accelerometers+f*b.accelerometers-frame.anchor.accelBias;
            const double dt=double(time-start)*nsToSeconds;
            const auto next=advance(motion,omega,specific,dt,gravity);
            if(biasJacobians) partial=advanceBias(derivatives,motion,next,omega,specific,dt);
            return next;
        };
        while(i<frame.raw.size()) {
            auto point=frame.raw[i];
            if(point.timestampNs<begin-frame.offsetNs || point.timestampNs>=end-frame.offsetNs) return false;
            const int64_t t=point.timestampNs+frame.offsetNs;
            if(t>=stop) break;
            if(t<start) return false;
            BiasDerivatives partial;
            const auto at=integrate(t,partial);
            const Eigen::Vector3d ray=at.orientation*(q_SL*Eigen::Vector3d(point.x,point.y,point.z)+r_SL);
            const Eigen::Vector3d position=q_L0W*(ray+at.position)+r_L0W;
            if(!position.allFinite() || position.cwiseAbs().maxCoeff()>std::numeric_limits<float>::max()) return false;
            if(timeMotion) {
                // Differentiate the clipped midpoint step with respect to its
                // right endpoint. The left pose/sample state stays fixed.
                const double dt=double(t-start)*nsToSeconds;
                const double f=0.5*(startFraction+double(t-left)/double(right-left));
                const double rate=0.5/(double(right-left)*nsToSeconds);
                const Eigen::Vector3d omega=(1-f)*a.gyroscopes+f*b.gyroscopes-frame.anchor.gyroBias;
                const Eigen::Vector3d specific=(1-f)*a.accelerometers+f*b.accelerometers-frame.anchor.accelBias;
                const Eigen::Vector3d angular=motion.orientation*(backend::leftJacobianSO3(omega*dt)
                    *(omega+dt*rate*(b.gyroscopes-a.gyroscopes)));
                const Eigen::Matrix3d R=at.orientation.toRotationMatrix();
                const Eigen::Vector3d accelerationRate=0.5*((motion.orientation.toRotationMatrix()+R)
                    *(rate*(b.accelerometers-a.accelerometers))+angular.cross(R*specific));
                pointMotion.push_back({R,at.velocity+0.5*dt*dt*accelerationRate+angular.cross(ray)});
            }
            if(biasJacobians) {
                partial.position.leftCols<3>().noalias()-=backend::skew(ray)*partial.rotation;
                jacobians.push_back(partial.position);
            }
            point.x=float(position.x()); point.y=float(position.y()); point.z=float(position.z());
            result.push_back(point);
            ++i;
        }
        if(i<frame.raw.size()) {
            BiasDerivatives partial;
            motion=integrate(stop,partial);
            if(biasJacobians) derivatives=partial;
        }
    }
    if(i!=frame.raw.size()) return false;
    output.swap(result);
    if(biasJacobians) biasJacobians->swap(jacobians);
    if(timeMotion) timeMotion->swap(pointMotion);
    return true;
}

const char* statusName(FrameStatus status) {
    switch(status) {
    case FrameStatus::Deskewed: return "deskewed";
    case FrameStatus::NoPoints: return "no_points";
    case FrameStatus::IncompleteCloud: return "incomplete_cloud";
    case FrameStatus::MissingImu: return "deskew_failed";
    }
    return "unknown";
}

Frontend::Frontend(const LidarParameters& lidar)
    : offsetNs_(checkedOffset(lidar.td_lidar_s)),
      capacity_(lidar.point_ring_capacity) {
    if(!capacity_) throw std::invalid_argument("LiDAR point ring capacity must be positive");
}

bool Frontend::submitScan(int64_t scanEndNs,std::vector<Point> points) {
    const auto order=[](const Point& a,const Point& b){return a.timestampNs<b.timestampNs;};
    if(!std::is_sorted(points.begin(),points.end(),order)) std::stable_sort(points.begin(),points.end(),order);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.scans;
    if(lastHeader_ && scanEndNs<=*lastHeader_) { ++stats_.outOfOrderScans; return false; }
    const int64_t end=points.empty()?scanEndNs:std::max(scanEndNs,points.back().timestampNs);
    if(!watermark_) lostBefore_=points.empty()?end:points.front().timestampNs;
    else if(end>*watermark_ && (points.empty() || points.front().timestampNs-*watermark_>maximumScanGapNs)) {
        const auto gapEnd=points.empty()?end:points.front().timestampNs;
        if(!gaps_.empty() && gaps_.back().second>=*watermark_) gaps_.back().second=gapEnd;
        else gaps_.emplace_back(*watermark_,gapEnd);
        if(gaps_.size()>maximumStoredGaps) {
            const auto lost=gaps_.front().second;
            lostBefore_=std::max(lostBefore_.value_or(lost),lost);
            gaps_.pop_front();
        }
    }
    watermark_=std::max(watermark_.value_or(end),end);
    lastHeader_=scanEndNs;
    const auto first=std::lower_bound(points.begin(),points.end(),consumedBefore_,
        [](const Point& p,int64_t t){return p.timestampNs<t;});
    stats_.latePoints+=size_t(first-points.begin());
    const auto skip=size_t(points.end()-first)>capacity_?size_t(points.end()-first)-capacity_:0;
    if(skip) {
        stats_.overflowPoints+=skip;
        const auto lost=std::prev(first+skip)->timestampNs+1;
        lostBefore_=std::max(lostBefore_.value_or(lost),lost);
    }
    const auto oldSize=ring_.size();
    const auto insert=first+skip;
    const bool overlap=oldSize && insert!=points.end() && ring_.back().timestampNs>insert->timestampNs;
    ring_.insert(ring_.end(),insert,points.end());
    if(overlap) std::inplace_merge(ring_.begin(),ring_.begin()+oldSize,ring_.end(),order);
    while(ring_.size()>capacity_) {
        const auto lost=ring_.front().timestampNs+1;
        lostBefore_=std::max(lostBefore_.value_or(lost),lost);
        ring_.pop_front();
        ++stats_.overflowPoints;
    }
    if(lostBefore_) while(!gaps_.empty() && gaps_.front().second<=*lostBefore_) gaps_.pop_front();
    return true;
}

std::optional<std::vector<Point>> Frontend::take(const Time& start,const Time& stop,bool expire,FrameStatus& status) {
    const auto begin=ns(start)-offsetNs_,end=ns(stop)-offsetNs_;
    std::lock_guard<std::mutex> lock(mutex_);
    const bool ready=watermark_ && *watermark_>=end;
    if(!ready && !expire) return std::nullopt;
    while(!ring_.empty() && ring_.front().timestampNs<begin) ring_.pop_front();
    while(!gaps_.empty() && gaps_.front().second<=begin) gaps_.pop_front();
    const bool complete=ready && (!lostBefore_ || begin>=*lostBefore_) && (gaps_.empty() || gaps_.front().first>=end);
    const auto last=std::lower_bound(ring_.begin(),ring_.end(),end,
        [](const Point& point,int64_t time){return point.timestampNs<time;});
    std::vector<Point> points;
    if(complete) points.assign(ring_.begin(),last);
    ring_.erase(ring_.begin(),last);
    consumedBefore_=std::max(consumedBefore_,end);
    status=!complete?FrameStatus::IncompleteCloud:points.empty()?FrameStatus::NoPoints:FrameStatus::Deskewed;
    return points;
}

Statistics Frontend::statistics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

}
