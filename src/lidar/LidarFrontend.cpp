// 阅读导引：CPU 参考去畸变以及扫描点环形缓冲；生产 CUDA 路径在 Deskew.cpp，二者使用相同帧约定。
// 积分以锚点 T_WS、世界速度和 IMU 偏置为初值；世界加速度由旋转后的比力减 g·gravityDirection 得到。
#include "LidarFrontend.hpp"
#include <factor/BodyImuFactor.hpp>
#include <backend/LeftSE3Manifold.hpp>
#include <backend/GravityDirection.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>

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

// 传播偏置敏感度：rotation 为世界左扰动对陀螺偏置的导数，position/velocity 的六列为 bg、ba。
// 利用 SO(3) 左雅可比处理有限角增量，梯形加速度同时依赖段首与段尾姿态。
BiasDerivatives advanceBias(const BiasDerivatives& start,const Eigen::Matrix3d& R0,const Eigen::Matrix3d& R1,
    const Eigen::Vector3d& omega,const Eigen::Vector3d& specific,double dt) {
    BiasDerivatives out;
    out.rotation=start.rotation-dt*R0*backend::leftJacobianSO3(omega*dt);
    PointBiasJacobian acceleration;
    acceleration.leftCols<3>()=-0.5*(backend::skew(R0*specific)*start.rotation+backend::skew(R1*specific)*out.rotation);
    acceleration.rightCols<3>()=-0.5*(R0+R1);
    out.position=start.position+dt*start.velocity+0.5*dt*dt*acceleration;
    out.velocity=start.velocity+dt*acceleration;
    return out;
}

// Trapezoidal angular rate and specific force over one clipped IMU segment.
// omega 是扣偏后的 IMU 角速度(rad/s)，specific 为比力(m/s²)，dt 为秒。
// 角增量右乘锚点姿态表示在局部 S 轴积分；加速度平均两端旋转，再更新世界位置和速度。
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

// 逐段积分的 CPU 参考：段起点状态只推进一次，每个点从当前段起点独立算到自身时间。
// 每段为扫描区间与一对 IMU 样本区间的交；点归属半开段，边界点由下一段负责。
bool deskewReference(const VirtualFrame& frame,const ImuMeasurementDeque& samples,const ImuParameters& imu,
    const kinematics::Transformation& T_SL,std::vector<Point>& output,std::vector<PointBiasJacobian>* biasJacobians,
    std::vector<PointTimeMotion>* timeMotion) {
    std::string error;
// 先拒绝IMU覆盖不足/采样间隙超限和非法锚点；gravityDirection先验证再乘重力幅值。
// 输入按时间非降是调用契约，CPU循环若发现点早于当前段会立即失败。
    if(!factor::validImuInterval(samples,frame.anchor.time,frame.end,error,imu.max_sample_gap)
        || !frame.anchor.T_WS.T().allFinite() || !frame.anchor.velocity.allFinite()
        || !frame.anchor.gyroBias.allFinite() || !frame.anchor.accelBias.allFinite()
        || !backend::validGravityDirection(frame.anchor.gravityDirection)) return false;
    const auto begin=ns(frame.anchor.time), end=ns(frame.end);
    // Guard a caller-supplied raw frame before adding a signed offset.
    if(std::abs(double(frame.offsetNs))>1e9) return false;
// 固定参考变换 (T_WS(anchor)·T_SL)^-1 为 W 到 L0。瞬时点走 L(t)→S(t)→W→L0，
// 不是只补偿平台平移；外参杆臂随瞬时姿态转动，因此也参与扫动。
    const auto T_L0W=(frame.anchor.T_WS*T_SL).inverse();
    const auto q_L0W=T_L0W.q(), q_SL=T_SL.q();
    const Eigen::Vector3d r_L0W=T_L0W.r(),r_SL=T_SL.r(),gravity=imu.g*frame.anchor.gravityDirection;
    Motion motion{frame.anchor.T_WS.q(),frame.anchor.T_WS.r(),frame.anchor.velocity};
    BiasDerivatives derivatives;
    struct Segment {
        size_t firstPoint, lastPoint;
        int64_t left, right, start;
        double startFraction;
        Eigen::Vector3d aGyro, bGyro, aAcc, bAcc;
        Motion startMotion;
        Eigen::Matrix3d startR0;
        BiasDerivatives startDerivatives;
    };
    std::vector<Segment> segs;
    size_t i=0;
    for(size_t k=1;k<samples.size() && i<frame.raw.size();++k) {
        const int64_t left=ns(samples[k-1].timeStamp),right=ns(samples[k].timeStamp);
        const int64_t start=std::max(begin,left), stop=std::min(end,right);
        if(stop<=start) continue;
        const auto& a=samples[k-1].measurement; const auto& b=samples[k].measurement;
        const double startFraction=double(start-left)/double(right-left);
        const size_t firstPoint = i;
        while(i<frame.raw.size()) {
            const auto& point=frame.raw[i];
            if(point.timestampNs<begin-frame.offsetNs || point.timestampNs>=end-frame.offsetNs) return false;
            const int64_t t=point.timestampNs+frame.offsetNs;
            if(t>=stop) break;
            if(t<start) return false;
            ++i;
        }
        const Eigen::Matrix3d R0 = motion.orientation.toRotationMatrix();
        if (i > firstPoint) {
            segs.push_back({firstPoint, i, left, right, start, startFraction,
                a.gyroscopes, b.gyroscopes, a.accelerometers, b.accelerometers, motion, R0, derivatives});
        }
        if(i<frame.raw.size()) {
            const double f=0.5*(startFraction+double(stop-left)/double(right-left));
            const Eigen::Vector3d omega=(1-f)*a.gyroscopes+f*b.gyroscopes-frame.anchor.gyroBias;
            const Eigen::Vector3d specific=(1-f)*a.accelerometers+f*b.accelerometers-frame.anchor.accelBias;
            const double dt=double(stop-start)*nsToSeconds;
            const auto next=advance(motion,omega,specific,dt,gravity);
            if(biasJacobians) derivatives=advanceBias(derivatives,R0,next.orientation.toRotationMatrix(),omega,specific,dt);
            motion=next;
        }
    }
    if(i!=frame.raw.size()) return false;
    std::vector<Point> result(frame.raw.size());
    std::vector<PointBiasJacobian> jacobians(biasJacobians ? frame.raw.size() : 0);
    std::vector<PointTimeMotion> pointMotion(timeMotion ? frame.raw.size() : 0);
    std::atomic<bool> ok{true};
    const auto processSegment = [&](const Segment& seg) {
        for (size_t idx = seg.firstPoint; idx < seg.lastPoint; ++idx) {
            auto point = frame.raw[idx];
            const int64_t t = point.timestampNs + frame.offsetNs;
            const double f = 0.5 * (seg.startFraction + double(t - seg.left) / double(seg.right - seg.left));
            const Eigen::Vector3d omega = (1 - f) * seg.aGyro + f * seg.bGyro - frame.anchor.gyroBias;
            const Eigen::Vector3d specific = (1 - f) * seg.aAcc + f * seg.bAcc - frame.anchor.accelBias;
            const double dt = double(t - seg.start) * nsToSeconds;
            const auto at = advance(seg.startMotion, omega, specific, dt, gravity);
            const Eigen::Vector3d ray = at.orientation * (q_SL * Eigen::Vector3d(point.x, point.y, point.z) + r_SL);
            const Eigen::Vector3d position = q_L0W * (ray + at.position) + r_L0W;
            if (!position.allFinite() || position.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max()) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            const bool needR = (timeMotion != nullptr || biasJacobians != nullptr);
            const Eigen::Matrix3d R1 = needR ? at.orientation.toRotationMatrix() : Eigen::Matrix3d::Zero();
            if (timeMotion) {
                const double rate = 0.5 / (double(seg.right - seg.left) * nsToSeconds);
                const Eigen::Vector3d angular = seg.startMotion.orientation * (backend::leftJacobianSO3(omega * dt)
                    * (omega + dt * rate * (seg.bGyro - seg.aGyro)));
                const Eigen::Vector3d accelerationRate = 0.5 * ((seg.startR0 + R1)
                    * (rate * (seg.bAcc - seg.aAcc)) + angular.cross(R1 * specific));
                pointMotion[idx] = { R1, at.velocity + 0.5 * dt * dt * accelerationRate + angular.cross(ray) };
            }
            if (biasJacobians) {
                BiasDerivatives partial = advanceBias(seg.startDerivatives, seg.startR0, R1, omega, specific, dt);
                partial.position.leftCols<3>().noalias() -= backend::skew(ray) * partial.rotation;
                jacobians[idx] = partial.position;
            }
            point.x = float(position.x()); point.y = float(position.y()); point.z = float(position.z());
            result[idx] = point;
        }
    };
    const size_t nThreads = frame.raw.size() >= 1024 && segs.size() > 1
        ? std::min<size_t>({4, segs.size(), std::max<size_t>(1, std::thread::hardware_concurrency())}) : 1;
    if (nThreads <= 1) {
        for (const auto& seg : segs) { processSegment(seg); if (!ok.load(std::memory_order_relaxed)) return false; }
    } else {
        std::atomic<size_t> nextSeg{0};
        auto worker = [&]() {
            for (;;) {
                if (!ok.load(std::memory_order_relaxed)) break;
                const size_t s = nextSeg.fetch_add(1, std::memory_order_relaxed);
                if (s >= segs.size()) break;
                processSegment(segs[s]);
            }
        };
        std::vector<std::thread> workers;
        workers.reserve(nThreads - 1);
        for (size_t t = 1; t < nThreads; ++t) workers.emplace_back(worker);
        worker();
        for (auto& w : workers) w.join();
        if (!ok.load(std::memory_order_relaxed)) return false;
    }
// 只有所有原始点都找到有效 IMU 段且数值可表示为 float 时才提交输出，避免调用方拿到半帧结果。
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

// 提交按值拥有的扫描：排序在加锁前进行，锁内检查头时序、覆盖缺口并合并重叠点流。
// scanEndNs 是原始雷达时钟的扫描末点头；拒绝乱序扫描头，重叠时间点仍可稳定合并。
bool Frontend::submitScan(int64_t scanEndNs,std::vector<Point> points) {
    const auto order=[](const Point& a,const Point& b){return a.timestampNs<b.timestampNs;};
    if(!std::is_sorted(points.begin(),points.end(),order)) std::stable_sort(points.begin(),points.end(),order);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.scans;
// 扫描头严格递增才接受；watermark取头和末点时间较大者，不要求上一扫描的点时间完全不重叠。
// 首次扫描之前的时间无法证明完整，因此以首个可见点作为lostBefore起始覆盖界限。
    if(lastHeader_ && scanEndNs<=*lastHeader_) { ++stats_.outOfOrderScans; return false; }
    const int64_t end=points.empty()?scanEndNs:std::max(scanEndNs,points.back().timestampNs);
    if(!watermark_) lostBefore_=points.empty()?end:points.front().timestampNs;
    else if(end>*watermark_ && (points.empty() || points.front().timestampNs-*watermark_>maximumScanGapNs)) {
        const auto gapEnd=points.empty()?end:points.front().timestampNs;
        if(!gaps_.empty() && gaps_.back().second>=*watermark_) gaps_.back().second=gapEnd;
        else gaps_.emplace_back(*watermark_,gapEnd);
// 缺口表只保留有限项；淘汰最早缺口时将其终点并入不可恢复前缀，
// 这样不会因忘记旧缺口而把旧区间误认为完整。
        if(gaps_.size()>maximumStoredGaps) {
            const auto lost=gaps_.front().second;
            lostBefore_=std::max(lostBefore_.value_or(lost),lost);
            gaps_.pop_front();
        }
    }
    watermark_=std::max(watermark_.value_or(end),end);
    lastHeader_=scanEndNs;
// 先过滤已经消费时间之前的迟到点；单扫描超容量时保留时间较新的后缀，
// 随后全局 ring_ 超容量也从最老点淘汰，并更新 lostBefore_ 让后续完整性判断可见丢失。
    const auto first=std::lower_bound(points.begin(),points.end(),consumedBefore_,
        [](const Point& p,int64_t t){return p.timestampNs<t;});
    stats_.latePoints+=size_t(first-points.begin());
    const auto skip=size_t(points.end()-first)>capacity_?size_t(points.end()-first)-capacity_:0;
    if(skip) {
        stats_.overflowPoints+=skip;
        const auto lost=std::prev(first+skip)->timestampNs+1;
        lostBefore_=std::max(lostBefore_.value_or(lost),lost);
    }
    const auto insert=first+skip;
    const size_t activeCount = ring_.size() - ringHead_;
    const size_t addCount = size_t(points.end() - insert);
    if (ringHead_ > 0 && (ringHead_ >= activeCount || ring_.size() + addCount > ring_.capacity())) {
        if (activeCount) std::memmove(ring_.data(), ring_.data() + ringHead_, activeCount * sizeof(Point));
        ring_.resize(activeCount);
        ringHead_ = 0;
    }
    const auto oldSize=ring_.size();
// 新旧点流有时间交叠时用inplace_merge保持全局有序；相等发射时刻本实现不去重。
// 容量限制在合并后继续执行，所有容量丢失都记录到统计和完整性边界。
    const bool overlap=activeCount && addCount && ring_.back().timestampNs>insert->timestampNs;
    ring_.insert(ring_.end(),insert,points.end());
    if(overlap) {
        const auto mergeBegin = std::lower_bound(ring_.begin() + ringHead_, ring_.begin() + oldSize,
            insert->timestampNs, [](const Point& p, int64_t t) { return p.timestampNs < t; });
        std::inplace_merge(mergeBegin, ring_.begin() + oldSize, ring_.end(), order);
    }
    const size_t newActive = ring_.size() - ringHead_;
    if (newActive > capacity_) {
        const size_t overflow = newActive - capacity_;
        const auto lost = ring_[ringHead_ + overflow - 1].timestampNs + 1;
        lostBefore_ = std::max(lostBefore_.value_or(lost), lost);
        ringHead_ += overflow;
        stats_.overflowPoints += overflow;
        if (ringHead_ * 2 >= ring_.size() && ringHead_ > 4096) {
            const size_t remain = ring_.size() - ringHead_;
            if (remain) std::memmove(ring_.data(), ring_.data() + ringHead_, remain * sizeof(Point));
            ring_.resize(remain);
            ringHead_ = 0;
        }
    }
    if(lostBefore_) while(!gaps_.empty() && gaps_.front().second<=*lostBefore_) gaps_.pop_front();
    return true;
}

// 把融合时间窗口减 offsetNs_ 转到雷达时钟，消费 [begin,end)。
// 尾部未到且未过期返回 nullopt，不推进消费边界；过期或覆盖不全返回空点集并标 IncompleteCloud。
// 完整但没有点标 NoPoints；Deskewed 在此仅代表可送去畸变的完整点窗口。
std::optional<std::vector<Point>> Frontend::take(const Time& start,const Time& stop,bool expire,FrameStatus& status) {
    const auto begin=ns(start)-offsetNs_,end=ns(stop)-offsetNs_;
    std::lock_guard<std::mutex> lock(mutex_);
    const bool ready=watermark_ && *watermark_>=end;
    if(!ready && !expire) return std::nullopt;
    const auto firstIt = std::lower_bound(ring_.begin() + ringHead_, ring_.end(), begin,
        [](const Point& point,int64_t time){return point.timestampNs<time;});
    ringHead_ = size_t(firstIt - ring_.begin());
    while(!gaps_.empty() && gaps_.front().second<=begin) gaps_.pop_front();
// 完整性同时要求尾部已到、起点不落入丢失前缀、窗口不与已知扫描间隙相交。
// 即使窗口不完整也移除其点并推进 consumedBefore_，避免以后把迟到片段拼成另一个帧。
    const bool complete=ready && (!lostBefore_ || begin>=*lostBefore_) && (gaps_.empty() || gaps_.front().first>=end);
    const auto last=std::lower_bound(ring_.begin() + ringHead_,ring_.end(),end,
        [](const Point& point,int64_t time){return point.timestampNs<time;});
    std::vector<Point> points;
    if(complete && last > ring_.begin() + ringHead_) points.assign(ring_.begin() + ringHead_, last);
    ringHead_ = size_t(last - ring_.begin());
    if (ringHead_ == ring_.size()) {
        ring_.clear();
        ringHead_ = 0;
    } else if (ringHead_ * 2 >= ring_.size() && ringHead_ > 4096) {
        const size_t remain = ring_.size() - ringHead_;
        std::memmove(ring_.data(), ring_.data() + ringHead_, remain * sizeof(Point));
        ring_.resize(remain);
        ringHead_ = 0;
    }
    consumedBefore_=std::max(consumedBefore_,end);
// 返回值区分“还要等待”的nullopt和“已结束消费”的有值向量。
// status只在结束消费时写入；帧即使不完整也不把部分点当完整几何送入下游。
    status=!complete?FrameStatus::IncompleteCloud:points.empty()?FrameStatus::NoPoints:FrameStatus::Deskewed;
    return points;
}

Statistics Frontend::statistics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

}
