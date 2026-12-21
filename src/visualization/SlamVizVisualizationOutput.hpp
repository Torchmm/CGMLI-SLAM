/**
 * 【中文阅读导航】
 * SlamViz 桌面输出实现的声明与流句柄。
 * 窗口主循环属于外层应用，present 只消费不可变绘图数据；输出失败不会产生优化信息。
 */
#pragma once

#include "visualization/ViVisualizer.hpp"
#include <slamviz/slamviz.hpp>

namespace cgmli {

class SlamVizVisualizationOutput final : public ViVisualizer::Output {
public:
    explicit SlamVizVisualizationOutput(ViParameters& parameters, bool window = true);
    bool wantsLidar() const override { return showLidar_; }
    bool wantsLidarPointClouds() const override { return showLidar_; }
    bool wantsFeatureDebug() const override { return false; }
    bool wantsTrajectory() const override { return showTrajectory_; }
    bool wantsVisualObservations() const override { return false; }
    void present(const ViVisualizer::VisualizationData& data) override;

    // The desktop SDK owns the main thread. The visualization worker calls present().
    slamviz::Result run() { return viewer_.run(); }
    void close() noexcept { viewer_.close(); }
    slamviz::Diagnostics diagnostics() const { return viewer_.diagnostics(); }

private:
    slamviz::StreamId stream(slamviz::StreamKind kind, const std::string& name,
                             const std::vector<slamviz::Channel>& channels = {});
    void publishImage(slamviz::Timestamp stamp, const std::string& name, const cv::Mat& image);
    void publishLidar(const ViVisualizer::LidarDebugData& data, slamviz::Timestamp stamp, slamviz::State& state);
    bool submitted(slamviz::Result result);

    slamviz::Viewer viewer_;
    ViVisualizer renderer_;
    const bool showLidar_, showTrajectory_;
    slamviz::StreamId pose_, trajectory_, state_, map_, scan_, planes_;
    slamviz::StreamId before_, retained_, duringRejected_, preRejected_;
    struct ImageStream { slamviz::StreamId id; slamviz::Timestamp lastStamp=-1; };
    std::map<std::string, ImageStream> images_;
    std::shared_ptr<const std::vector<Eigen::Vector3f>> lastMap_;
    bool warned_ = false;
    bool reportedScan_ = false;
    bool reportedCameras_ = false;
};

} // namespace cgmli
