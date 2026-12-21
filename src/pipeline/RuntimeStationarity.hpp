/**
 * 【中文阅读导航】
 * 运行期静止检测与 ZUPT 门控，区别于启动期初始化。
 * IMU 检查使用实际时间窗口及左右包围样本；可选视觉确认只比较同相机同轨迹的原始像素。
 * 视觉静止判据不使用当前估计速度、深度、重力或投影，避免用待检验的状态自证静止。
 */
#pragma once
#include <factor/ImuError.hpp>
#include <visual/MultiFrame.hpp>
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <limits>
#include <optional>
#include <vector>

namespace cgmli { namespace pipeline {
/// Raw, unwarped pixel positions indexed by camera and persistent track ID.
/// No estimated pose, speed, point depth or gravity direction enters this gate.
struct RuntimeVisualFrame {
    Time timestamp;
    size_t cameraCount=0,activeCameraCount=0;
    std::map<std::pair<size_t,uint64_t>,Eigen::Vector2d> tracks;
};
struct RuntimeStationarityResult {
    bool stationary=false;
    cgmli::ceres::ImuStationarityStatistics imu;
    size_t commonTracks=0,supportingTracks=0,supportingCameras=0;
    double visualBaseline=0,visualMedianPixels=0;
    std::string reason;
};
struct StationaryGyroBias {
    Eigen::Vector3d mean=Eigen::Vector3d::Zero();
    double sigma=0;
};
// A speed ZUPT alone cannot distinguish slow rotation from a bias. Require
// the full stationary interval to agree with zero corrected angular rate.
// Only the disjoint (previous,current] samples contribute to the observation.
inline std::optional<StationaryGyroBias> stationaryGyroBias(const ImuMeasurementDeque& samples,
    const ImuParameters& imu,const RuntimeStationarityResult& test,const Time& previous,
    const Time& current,const Eigen::Vector3d& predictedBias) {
    const auto& s=test.imu;
    const double dt=(current-previous).toSec();
    if(!test.stationary || s.samples<2 || !(dt>0 && dt<=s.duration) ||
       !predictedBias.allFinite() || !(imu.sigma_g_c>0) || !s.gyroCovariance.allFinite()) return {};
    // Use the more conservative of white noise density and measured scatter.
    const double variance=std::max(imu.sigma_g_c*imu.sigma_g_c,
        s.gyroCovariance.diagonal().maxCoeff()*s.duration/double(s.samples));
    constexpr double chiSquare99=11.344866730144373; // 3 degrees of freedom
    if(!s.meanGyro.allFinite() || (s.meanGyro-predictedBias).squaredNorm()*s.duration>chiSquare99*variance) return {};
    StationaryGyroBias observed;
    size_t count=0;
    for(auto it=samples.rbegin();it!=samples.rend() && it->timeStamp>previous;++it) {
        if(it->timeStamp>current) continue;
        observed.mean+=it->measurement.gyroscopes; ++count;
    }
    if(count<2) return {};
    observed.mean/=double(count);
    observed.sigma=std::sqrt(std::max(variance/dt,s.gyroCovariance.diagonal().maxCoeff()/double(count)));
    if(!observed.mean.allFinite() || !std::isfinite(observed.sigma) ||
        (observed.mean-predictedBias).squaredNorm()>chiSquare99*observed.sigma*observed.sigma) return {};
    return observed;
}
inline bool validRuntimeZupt(const ZuptParameters& p) {
    const auto positive=[](double x){return std::isfinite(x)&&x>0;};
    return positive(p.duration_s)&&p.duration_s>=.5&&p.duration_s<=5
        &&positive(p.maximum_accel_std)&&positive(p.maximum_gyro_std)&&positive(p.maximum_mean_angular_speed)
        &&positive(p.maximum_gravity_error)&&positive(p.velocity_sigma_mps)
        &&(!p.require_visual_confirmation||(p.minimum_visual_tracks>=8&&p.minimum_tracks_per_camera>=3
            &&positive(p.maximum_pixel_motion)&&positive(p.minimum_static_fraction)&&p.minimum_static_fraction<=1));
}
inline bool runtimeZuptActive(const ViParameters& p) {
    return p.imu.use&&p.imu.zupt.enabled&&(usesVision(p.mode)||!p.imu.zupt.require_visual_confirmation);
}
// 保存同一相机中的持久轨迹 ID 与原始像素；不做重力对齐或相机模型 warp。
inline RuntimeVisualFrame captureRuntimeVisualFrame(const MultiFrame& frame) {
    RuntimeVisualFrame result;result.timestamp=frame.timestamp();result.cameraCount=frame.numFrames();
    result.activeCameraCount=frame.cameraSystem().numUsedCameras();
    for(size_t camera=0;camera<frame.numFrames();++camera) {
      if(!frame.cameraSystem().cameraType(camera).isUsed) continue;
      for(size_t k=0;k<frame.numKeypoints(camera);++k) {
        const uint64_t id=frame.landmarkId(camera,k);Eigen::Vector2d pixel;
        if(id&&frame.getKeypoint(camera,k,pixel)&&pixel.allFinite()) result.tracks.emplace(std::make_pair(camera,id),pixel);
    }
    }
    return result;
}
// 先要求连续 IMU 窗口通过方差/均值/重力范数检验，再按配置决定是否还需要视觉静止证据。
// 若缺参考图像或共同轨迹不足，不能把“没有看到运动”解释为静止。
inline RuntimeStationarityResult detectRuntimeStationarity(const ImuMeasurementDeque& samples,
    const ImuParameters& imu,const Time& time,const RuntimeVisualFrame* current,
    const std::deque<RuntimeVisualFrame>& acceptedHistory) {
    RuntimeStationarityResult result;const auto& p=imu.zupt;
    if(!imu.use||!p.enabled) {result.reason="disabled";return result;}
    if(!validRuntimeZupt(p)) {result.reason="invalid_configuration";return result;}
    const Time beginning=time.toSec()<p.duration_s?Time(0,0):time-Duration(p.duration_s);
    ImuMeasurementDeque interval;const ImuMeasurement* left=nullptr;
    for(const auto& sample:samples) {
        if(sample.timeStamp<beginning) {left=&sample;continue;}
        interval.push_back(sample);
        // Include the immediate right bracket: a nominal one-second window
        // must not repeatedly fail at 0.999 seconds between physical samples.
        if(sample.timeStamp>=time) break;
    }
    if(left&&!interval.empty()&&interval.front().timeStamp>beginning) interval.push_front(*left);
    if(interval.empty()||(time-interval.back().timeStamp).toSec()>imu.max_sample_gap
        ||(interval.back().timeStamp-time).toSec()>imu.max_sample_gap) {
        result.reason="imu_does_not_cover_current_time";return result;
    }
    cgmli::ceres::ImuStationarityOptions limits;limits.minimumDuration=p.duration_s;
    limits.maximumSampleGap=imu.max_sample_gap;limits.maximumAccelStd=p.maximum_accel_std;
    limits.maximumGyroStd=p.maximum_gyro_std;limits.maximumMeanAngularSpeed=p.maximum_mean_angular_speed;
    limits.maximumGravityError=p.maximum_gravity_error;limits.gravity=imu.g;
    limits.accelBias=imu.a0;limits.gyroBiasPrior=imu.g0;
    limits.subwindowDuration=std::min(.25,p.duration_s/2);limits.subwindowStep=limits.subwindowDuration/2;
    kinematics::Transformation unused;
    if(!cgmli::ceres::ImuError::initPose(interval,unused,limits,&result.imu)) {
        result.reason="imu_"+result.imu.reason;return result;
    }
    // 此配置为 false 时仅依赖 IMU 静止判据；后面的视觉共同轨迹检查不会执行。
    if(!p.require_visual_confirmation) {result.stationary=true;result.reason="imu_stationary";return result;}
    if(!current||!current->cameraCount) {result.reason="visual_unavailable";return result;}
    const RuntimeVisualFrame* reference=nullptr;double closest=std::numeric_limits<double>::infinity();
    for(const auto& frame:acceptedHistory) {
        const double age=(time-frame.timestamp).toSec();
        if(age<p.duration_s-std::max(.02,imu.max_sample_gap)||age>p.duration_s+.25) continue;
        const double distance=std::abs(age-p.duration_s);
        if(distance<closest) {reference=&frame;closest=distance;result.visualBaseline=age;}
    }
    if(!reference) {result.reason="insufficient_visual_history";return result;}
    const size_t cameras=std::min(reference->cameraCount,current->cameraCount);
    std::vector<std::vector<double>> distances(cameras);
    for(const auto& item:current->tracks) {
        if(item.first.first>=cameras||!item.second.allFinite()) continue;
        const auto old=reference->tracks.find(item.first);
        if(old!=reference->tracks.end()&&old->second.allFinite())
            distances[item.first.first].push_back((item.second-old->second).norm());
    }
    std::vector<double> supported;size_t observedTracks=0,staticTracks=0;bool movingCamera=false;
    for(auto& camera:distances) {
        result.commonTracks+=camera.size();
        const size_t stable=size_t(std::count_if(camera.begin(),camera.end(),[&](double d){return d<=p.maximum_pixel_motion;}));
        if(camera.size()<size_t(p.minimum_tracks_per_camera)) continue;
        observedTracks+=camera.size();staticTracks+=stable;
        if(double(stable)<p.minimum_static_fraction*camera.size()) {movingCamera=true;continue;}
        ++result.supportingCameras;result.supportingTracks+=camera.size();supported.insert(supported.end(),camera.begin(),camera.end());
    }
    if(!supported.empty()) {
        const auto middle=supported.begin()+supported.size()/2;std::nth_element(supported.begin(),middle,supported.end());
        result.visualMedianPixels=*middle;
    }
    const size_t activeCameras=std::min(reference->activeCameraCount?reference->activeCameraCount:reference->cameraCount,
        current->activeCameraCount?current->activeCameraCount:current->cameraCount);
    if(movingCamera||double(staticTracks)<p.minimum_static_fraction*observedTracks
        ||result.supportingCameras<std::min<size_t>(2,activeCameras)||result.supportingTracks<size_t(p.minimum_visual_tracks)) {
        result.reason="visual_motion_or_insufficient_tracks";return result;
    }
    result.stationary=true;result.reason="imu_and_visual_stationary";return result;
}
} }
