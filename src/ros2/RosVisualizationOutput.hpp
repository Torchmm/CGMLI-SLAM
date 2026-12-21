/**
 * 【中文阅读导航】
 * ROS 可视化输出接口与发布器所有权。
 * 实现依赖 ROS 2 消息类型，核心估计器通过 ViVisualizer::Output 与其解耦。
 */
#pragma once

#include <visualization/ViVisualizer.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace cgmli::ros2 {

class RosVisualizationOutput final : public ViVisualizer::Output {
public:
    RosVisualizationOutput(rclcpp::Node& node, const std::string& odomTopic, const std::string& mapTopic,
        const std::string& lidarMapTopic, const std::string& lidarMatchesTopic,
        std::string worldFrame, std::string imuFrame);
    void present(const ViVisualizer::VisualizationData& data) override;
    bool wantsLidar() const override { return bool(lidarMap_) || bool(lidarMatches_); }
    bool wantsFeatureDebug() const override { return false; }
    bool wantsVisualObservations() const override { return false; }

private:
    void publishMap(const nav_msgs::msg::Odometry& odometry, const MapPointVector& points);
    void publishLidar(const nav_msgs::msg::Odometry& odometry, const ViVisualizer::LidarDebugData& data);

    std::string worldFrame_, imuFrame_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr lidarMap_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr lidarMatches_;
};

}
