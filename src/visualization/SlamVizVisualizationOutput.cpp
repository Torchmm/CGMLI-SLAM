/**
 * 【中文阅读导航】
 * 桌面 SlamViz 流适配器。
 * 把已接受轨迹、当前图像和 LiDAR 调试数据编码为独立流；sensor 时间用于对齐展示。
 * publishTrajectory 使用替换语义更新历史，不能从 UI 点数推断后端有效因子数。
 */
#include "visualization/SlamVizVisualizationOutput.hpp"

#include <glog/logging.h>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <stdexcept>

namespace cgmli {
namespace {

struct CloudPoint {
    float x, y, z;
    uint8_t r, g, b;
};
static_assert(offsetof(CloudPoint,r)==12 && offsetof(CloudPoint,b)==14, "SlamViz XYZRGB layout");
using Cloud = std::vector<CloudPoint>;

// 按模式决定注册的流种类；VIO 不需要把未参与估计的原始 LiDAR 扫描伪装成地图。
slamviz::Options options(SlamMode mode,bool window) {
    slamviz::Options result;
    result.window=window;
    result.title=std::string("CGMLI-SLAM | ")+slamModeName(mode)+" | Estimator replay";
    return result;
}

slamviz::Header header(slamviz::StreamId id, slamviz::Timestamp time) {
    return {1,id,time,"algorithm","map",0};
}

slamviz::Vec3 vec(const Eigen::Vector3d& v) { return {v.x(),v.y(),v.z()}; }

// 显式转换 Eigen 四元数到显示接口字段，避免把构造/存储顺序误认为相同。
slamviz::Quaternion rotation(const Eigen::Quaterniond& q) {
    return {q.x(),q.y(),q.z(),q.w()};
}

void point(Cloud& cloud, const Eigen::Vector3f& p, slamviz::Color color) {
    if(p.allFinite()) cloud.push_back({p.x(),p.y(),p.z(),color.r,color.g,color.b});
}

slamviz::CloudView view(const Cloud& cloud) {
    return {cloud.data(),cloud.size()*sizeof(CloudPoint),cloud.size(),sizeof(CloudPoint),
        slamviz::CloudFormat::xyzrgb};
}

void segment(Cloud& cloud, const Eigen::Vector3d& a, const Eigen::Vector3d& b, slamviz::Color color) {
    constexpr int samples=12;
    for(int i=0;i<=samples;++i) point(cloud,(a+(b-a)*(double(i)/samples)).cast<float>(),color);
}

slamviz::Color planeColor(const Eigen::Vector3d& normal) {
    const double z=std::abs(normal.z());
    return z>=0.85?slamviz::Color{231,183,78}:
        z<=0.25?slamviz::Color{95,171,250}:slamviz::Color{205,133,243};
}

std::string cameraName(size_t index) {
    return "Camera "+std::to_string(index+1)+" Feature Tracks";
}

} // namespace

SlamVizVisualizationOutput::SlamVizVisualizationOutput(ViParameters& parameters, bool window)
    : viewer_(options(parameters.mode,window)), renderer_(parameters),
      showLidar_(usesLidar(parameters.mode) && parameters.output.display_lidar),
      showTrajectory_(parameters.output.display_overhead) {
    using Kind=slamviz::StreamKind;
    pose_=stream(Kind::pose,"IMU pose");
    trajectory_=stream(Kind::trajectory,"Accepted trajectory");
    state_=stream(Kind::state,"Estimator state",{
        {"tracking_state","","Tracking"},{"frame_id","","Tracking"},
        {"lidar_anchor","","LiDAR"},{"map_points","points","LiDAR"},{"scan_points","points","LiDAR"},
        {"pose_rank","","LiDAR"},
        {"retained","factors","LiDAR"},{"rejected_before_solve","factors","LiDAR"},
        {"rejected_during_solve","factors","LiDAR"},{"near_horizontal","factors","LiDAR"},
        {"near_vertical","factors","LiDAR"},{"residual_rms","m","LiDAR"},
        {"mean_z_correction","m","LiDAR"}});
    map_=stream(Kind::cloud,"SLAM LiDAR map");
    scan_=stream(Kind::cloud,"SLAM LiDAR current scan");
    planes_=stream(Kind::cloud,"Retained points projected onto planes");
    before_=stream(Kind::cloud,"Retained residuals before optimization");
    retained_=stream(Kind::cloud,"Retained residuals after optimization");
    duringRejected_=stream(Kind::cloud,"Removed during solve");
    preRejected_=stream(Kind::cloud,"Rejected before solve");
    const auto cameras=usesVision(parameters.mode) && parameters.output.display_matches?
        std::min<size_t>(4,parameters.nCameraSystem.numCameras()):0;
    for(size_t i=0;i<cameras;++i) {
        const auto name=cameraName(i);
        images_.emplace(name,ImageStream{stream(Kind::image,name)});
    }
    LOG(INFO)<<"[SlamViz] Estimator replay mode="<<slamModeName(parameters.mode)
        <<" camera_track_streams="<<cameras<<" lidar_clouds="<<showLidar_;
}

// 集中注册流及空间/图像布局；流 ID 属于 viewer 生命周期，不是状态或地标 ID。
slamviz::StreamId SlamVizVisualizationOutput::stream(slamviz::StreamKind kind, const std::string& name,
    const std::vector<slamviz::Channel>& channels) {
    slamviz::StreamId id{};
    if(viewer_.registerStream(kind,name,id,channels)!=slamviz::Result::ok)
        throw std::runtime_error("Cannot register SlamViz stream: "+name);
    return id;
}

// 统一处理显示提交结果；输出不可用不会构造任何新测量或替换后端验收结果。
bool SlamVizVisualizationOutput::submitted(slamviz::Result result) {
    if(result==slamviz::Result::invalid && !warned_) {
        warned_=true;
        LOG(WARNING)<<"[SlamViz] A visualization packet was invalid. Check the stream diagnostics.";
    }
    return result==slamviz::Result::ok;
}

// 将 OpenCV 图像包装成显示图像，通道/步长必须匹配，调用方保持本次提交期间数据有效。
void SlamVizVisualizationOutput::publishImage(slamviz::Timestamp stamp, const std::string& name,
    const cv::Mat& image) {
    if(image.empty() || (image.type()!=CV_8UC1 && image.type()!=CV_8UC3)) return;
    auto it=images_.find(name);
    if(it==images_.end())
        it=images_.emplace(name,ImageStream{stream(slamviz::StreamKind::image,name)}).first;
    if(stamp<it->second.lastStamp) return;
    const auto width=static_cast<uint32_t>(image.cols), height=static_cast<uint32_t>(image.rows);
    const auto format=image.type()==CV_8UC1?slamviz::PixelFormat::gray8:slamviz::PixelFormat::bgr8;
    if(submitted(viewer_.publishImage(header(it->second.id,stamp),{image.data,
        (height-1)*image.step[0]+width*image.elemSize(),width,height,image.step[0],format})))
        it->second.lastStamp=stamp;
}

// 将候选、内点/外点、地图和平面等各层数据分别编码，不混成一个“全部有效”的点云。
void SlamVizVisualizationOutput::publishLidar(const ViVisualizer::LidarDebugData& data,
    slamviz::Timestamp stamp, slamviz::State& state) {
    if(data.map && data.map!=lastMap_) {
        Cloud map;
        map.reserve(data.map->size());
        for(const auto& p:*data.map) point(map,p,{169,178,193});
        if(submitted(viewer_.publishCloud(header(map_,stamp),view(map)))) {
            if(!map.empty() && (!lastMap_ || lastMap_->empty()))
                LOG(INFO)<<"[SlamViz] First committed LiDAR map points="<<map.size()<<" t_ns="<<stamp;
            lastMap_=data.map;
        }
    }
    if(!data.anchorTime) return;
    Cloud scan, planes, before, retained, duringRejected, preRejected;
    scan.reserve(data.scan.size());
    for(const auto& p:data.scan) point(scan,p,{42,230,255});
    size_t kept=0,removed=0,early=0,horizontal=0,vertical=0,evaluated=0;
    double squared=0,zCorrection=0;
    using Use=ViVisualizer::LidarDebugData::SolveUse;
    for(const auto& match:data.matches) {
        if(!match.normal.allFinite() || !match.center.allFinite() || match.normal.squaredNorm()<1e-12) continue;
        const Eigen::Vector3d n=match.normal.normalized();
        const auto source=match.optimizedSource.value_or(match.source);
        const double distance=n.dot(source-match.center);
        const Eigen::Vector3d foot=source-distance*n;
        switch(match.solveUse) {
        case Use::Retained:
            ++kept;
            horizontal+=std::abs(n.z())>=0.85;
            vertical+=std::abs(n.z())<=0.25;
            segment(before,match.source,match.source-n*n.dot(match.source-match.center),{168,179,199});
            if(match.optimizedSource) {
                point(planes,foot.cast<float>(),planeColor(n));
                segment(retained,source,foot,{89,242,142});
                squared+=distance*distance;
                zCorrection-=distance*n.z();
                ++evaluated;
            }
            break;
        case Use::RejectedDuringSolve:
            ++removed;
            segment(duringRejected,source,foot,{248,152,62});
            break;
        case Use::RejectedBeforeSolve:
        case Use::NotSubmitted:
            ++early;
            segment(preRejected,match.source,match.source-n*n.dot(match.source-match.center),{236,91,104});
            break;
        }
    }
    if(submitted(viewer_.publishCloud(header(scan_,stamp),view(scan))) && !scan.empty() && !reportedScan_) {
        reportedScan_=true;
        LOG(INFO)<<"[SlamViz] First LiDAR scan points="<<scan.size()<<" anchor="<<data.anchor<<" t_ns="<<stamp;
    }
    submitted(viewer_.publishCloud(header(planes_,stamp),view(planes)));
    submitted(viewer_.publishCloud(header(before_,stamp),view(before)));
    submitted(viewer_.publishCloud(header(retained_,stamp),view(retained)));
    submitted(viewer_.publishCloud(header(duringRejected_,stamp),view(duringRejected)));
    submitted(viewer_.publishCloud(header(preRejected_,stamp),view(preRejected)));
    state.values.insert(state.values.end(),{double(data.anchor),double(data.map?data.map->size():0),
        double(data.scan.size()),double(data.rank),double(kept),
        double(early),double(removed),double(horizontal),double(vertical)});
    if(evaluated) {
        state.values.emplace_back(std::sqrt(squared/evaluated));
        state.values.emplace_back(zCorrection/evaluated);
    }
}

// 将同一接受时刻的数据发到对应流，轨迹替换与图像更新独立进行，UI 不参与状态验收。
void SlamVizVisualizationOutput::present(const ViVisualizer::VisualizationData& data) {
    if(!data.timestamp) return;
    const auto stamp=static_cast<slamviz::Timestamp>(data.timestamp->toNSec());
    const auto cameras=renderer_.drawFeatureTrackImages(data);
    for(size_t i=0;i<cameras.size();++i) publishImage(stamp,cameraName(i),cameras[i]);
    if(!reportedCameras_ && data.currentFrames && !cameras.empty()) {
        size_t received=0;
        for(size_t i=0;i<cameras.size();++i) received+=!data.currentFrames->image(i).empty();
        if(received) {
            reportedCameras_=true;
            LOG(INFO)<<"[SlamViz] First accepted camera tracks images="<<received
                <<" frame="<<data.acceptedFrame<<" t_ns="<<stamp;
        }
    }
    const slamviz::Pose pose{vec(data.T_WS.r()),rotation(data.T_WS.q())};
    submitted(viewer_.publishPose(header(pose_,stamp),pose));

    std::vector<slamviz::TimedPose> trajectory;
    trajectory.reserve(data.trajectory.size());
    for(const auto& p:data.trajectory) {
        const auto time=static_cast<slamviz::Timestamp>(p.timestampNs);
        if(time<=stamp && p.position.allFinite() && (trajectory.empty() || time>trajectory.back().time_ns))
            trajectory.push_back({time,{vec(p.position),{}}});
    }
    if(!trajectory.empty())
        submitted(viewer_.publishTrajectory(header(trajectory_,stamp),trajectory,slamviz::Update::replace));

    slamviz::State state;
    state.position=pose.position;
    state.orientation=pose.orientation;
    state.velocity=vec(data.velocityWorld);
    state.velocity_frame="map";
    state.gyro_bias=vec(data.gyroBias);
    state.accel_bias=vec(data.accelBias);
    using Quality=ViVisualizer::VisualizationData::TrackingQuality;
    const double tracking=data.trackingQuality==Quality::Good?1:data.trackingQuality==Quality::Marginal?2:3;
    state.values={tracking,double(data.acceptedFrame)};
    if(data.lidarDebug) publishLidar(*data.lidarDebug,stamp,state);
    submitted(viewer_.publishState(header(state_,stamp),state));

}

} // namespace cgmli
