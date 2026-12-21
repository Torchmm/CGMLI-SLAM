/**
 * 【中文阅读导航】
 * 可视化输出的 ROS 消息适配，消费已准备的数据而非优化图内部可变缓冲。
 * 发布轨迹、点云等只改变展示形式，不构成新的优化约束或回环测量。
 */
#include "RosVisualizationOutput.hpp"

#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <cmath>
#include <limits>
#include <utility>

namespace cgmli::ros2 {

RosVisualizationOutput::RosVisualizationOutput(rclcpp::Node& node, const std::string& odomTopic,
    const std::string& mapTopic, const std::string& lidarMapTopic, const std::string& lidarMatchesTopic,
    std::string worldFrame, std::string imuFrame)
    : worldFrame_(std::move(worldFrame)), imuFrame_(std::move(imuFrame)),
      odometry_(node.create_publisher<nav_msgs::msg::Odometry>(odomTopic, rclcpp::QoS(10))) {
    if (!mapTopic.empty())
        map_ = node.create_publisher<sensor_msgs::msg::PointCloud2>(mapTopic, rclcpp::QoS(1));
    if (!lidarMapTopic.empty())
        lidarMap_ = node.create_publisher<sensor_msgs::msg::PointCloud2>(lidarMapTopic, rclcpp::QoS(1));
    if (!lidarMatchesTopic.empty())
        lidarMatches_ = node.create_publisher<visualization_msgs::msg::MarkerArray>(lidarMatchesTopic, rclcpp::QoS(1));
    RCLCPP_INFO(node.get_logger(), "Visualization: odometry -> %s, visual landmarks -> %s",
        odometry_->get_topic_name(), map_ ? map_->get_topic_name() : "disabled");
    if (wantsLidar()) RCLCPP_INFO(node.get_logger(), "LiDAR visualization (%s): voxels -> %s, matches -> %s",
        worldFrame_.c_str(),lidarMap_?lidarMap_->get_topic_name():"disabled",
        lidarMatches_?lidarMatches_->get_topic_name():"disabled");
}

// 根据接受状态发布里程计/TF及配置的绘图结果，消息时间取数据时间，不以显示墙钟替代。
void RosVisualizationOutput::present(const ViVisualizer::VisualizationData& data) {
    if (!data.timestamp || !rclcpp::ok()) return;
    constexpr uint64_t nsPerSecond = 1000000000ULL;
    const uint64_t stamp = data.timestamp->toNSec();
    if (stamp / nsPerSecond > uint64_t(std::numeric_limits<int32_t>::max())) return;

    nav_msgs::msg::Odometry msg;
    msg.header.stamp.sec = int32_t(stamp / nsPerSecond);
    msg.header.stamp.nanosec = uint32_t(stamp % nsPerSecond);
    msg.header.frame_id = data.segment ? worldFrame_+"_segment_"+std::to_string(data.segment) : worldFrame_;
    msg.child_frame_id = imuFrame_;
    const auto& p = data.T_WS.r();
    const auto q = data.T_WS.q();
    msg.pose.pose.position.x = p.x();
    msg.pose.pose.position.y = p.y();
    msg.pose.pose.position.z = p.z();
    msg.pose.pose.orientation.x = q.x();
    msg.pose.pose.orientation.y = q.y();
    msg.pose.pose.orientation.z = q.z();
    msg.pose.pose.orientation.w = q.w();
    const Eigen::Vector3d velocity = q.conjugate() * data.velocityWorld;
    msg.twist.twist.linear.x = velocity.x();
    msg.twist.twist.linear.y = velocity.y();
    msg.twist.twist.linear.z = velocity.z();
    msg.twist.twist.angular.x = data.angularVelocitySensor.x();
    msg.twist.twist.angular.y = data.angularVelocitySensor.y();
    msg.twist.twist.angular.z = data.angularVelocitySensor.z();
    // The odometry topic carries no tracking status. Keep lost predictions
    // available to the debug views without presenting them as measured poses.
    if(data.trackingQuality!=ViVisualizer::VisualizationData::TrackingQuality::Lost)
        odometry_->publish(msg);

    if (map_ && data.activeMap &&
        (map_->get_subscription_count() || map_->get_intra_process_subscription_count()))
        publishMap(msg, *data.activeMap);
    if (data.lidarDebug) publishLidar(msg,*data.lidarDebug);
}

// 将已准备地图点转为 ROS 展示消息；不进行三角化、NIS 或地图融合。
void RosVisualizationOutput::publishMap(const nav_msgs::msg::Odometry& odometry, const MapPointVector& points) {
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header = odometry.header;
    cloud.height = 1;
    cloud.is_dense = true;
    const uint16_t endianProbe = 1;
    cloud.is_bigendian = *reinterpret_cast<const unsigned char*>(&endianProbe) == 0;
    sensor_msgs::PointCloud2Modifier layout(cloud);
    using Field = sensor_msgs::msg::PointField;
    layout.setPointCloud2Fields(3, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32);
    size_t count = 0;
    if (!points.empty()) {
        layout.resize(points.size());
        // The three fields above are consecutive float32 values.
        sensor_msgs::PointCloud2Iterator<float> xyz(cloud, "x");
        for (const auto& entry : points) {
            const auto& homogeneous = entry.point;
            if (!homogeneous.allFinite() || homogeneous.w() == 0) continue;
            const Eigen::Vector3d point = homogeneous.head<3>() / homogeneous.w();
            if (!point.allFinite() || point.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max()) continue;
            xyz[0] = float(point.x());
            xyz[1] = float(point.y());
            xyz[2] = float(point.z());
            ++xyz;
            ++count;
        }
    }
    layout.resize(count);
    map_->publish(cloud);
}

// 把地图和匹配诊断转为 ROS 点云/标记，颜色和 marker 身份只服务展示。
void RosVisualizationOutput::publishLidar(const nav_msgs::msg::Odometry& odometry,
    const ViVisualizer::LidarDebugData& data) {
    auto header=odometry.header;
    if(lidarMap_ && data.map &&
        (lidarMap_->get_subscription_count() || lidarMap_->get_intra_process_subscription_count())) {
        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header=header;
        cloud.height=1;
        cloud.is_dense=true;
        const uint16_t endianProbe=1;
        cloud.is_bigendian=*reinterpret_cast<const unsigned char*>(&endianProbe)==0;
        sensor_msgs::PointCloud2Modifier layout(cloud);
        using Field=sensor_msgs::msg::PointField;
        layout.setPointCloud2Fields(3,"x",1,Field::FLOAT32,"y",1,Field::FLOAT32,"z",1,Field::FLOAT32);
        layout.resize(data.map->size());
        size_t count=0;
        if(!data.map->empty()) {
            sensor_msgs::PointCloud2Iterator<float> xyz(cloud,"x");
            for(const auto& p:*data.map) if(p.allFinite()) {
                xyz[0]=p.x(); xyz[1]=p.y(); xyz[2]=p.z();
                ++xyz;
                ++count;
            }
        }
        layout.resize(count);
        lidarMap_->publish(cloud);
    }
    if(!lidarMatches_ ||
        !(lidarMatches_->get_subscription_count() || lidarMatches_->get_intra_process_subscription_count())) return;

    if(data.anchorTime) {
        constexpr uint64_t nsPerSecond=1000000000ULL;
        const auto stamp=data.anchorTime->toNSec();
        if(stamp/nsPerSecond<=uint64_t(std::numeric_limits<int32_t>::max())) {
            header.stamp.sec=int32_t(stamp/nsPerSecond);
            header.stamp.nanosec=uint32_t(stamp%nsPerSecond);
        }
    }
    using Marker=visualization_msgs::msg::Marker;
    visualization_msgs::msg::MarkerArray markers;
    markers.markers.resize(3);
    const char* names[]{"lidar_admission_residual","lidar_final_residual","lidar_target_centers"};
    for(size_t i=0;i<markers.markers.size();++i) {
        auto& marker=markers.markers[i];
        marker.header=header;
        marker.ns=names[i];
        marker.type=i==2?Marker::POINTS:Marker::LINE_LIST;
        marker.pose.orientation.w=1;
        marker.scale.x=i==2?0.06:0.025;
        marker.scale.y=marker.scale.x;
        marker.color.a=1;
    }
    const auto point=[](const Eigen::Vector3d& p) {
        geometry_msgs::msg::Point out; out.x=p.x(); out.y=p.y(); out.z=p.z(); return out;
    };
    using Status=ViVisualizer::LidarDebugData::MatchStatus;
    for(const auto& m:data.matches) {
        if(!m.source.allFinite() || !m.center.allFinite() || !m.normal.allFinite()) continue;
        const auto line=[&](Marker& marker,const Eigen::Vector3d& source) {
            const double residual=m.normal.dot(source-m.center);
            std_msgs::msg::ColorRGBA color;
            color.a=1;
            if(m.status==Status::AdmissionRejected || m.status==Status::FinalRejected) {
                color.r=1; color.g=0.22f; color.b=0.22f;
            } else if(m.status==Status::NotEvaluated || std::abs(m.normal.z())<=0.85) {
                color.r=0.7f; color.g=0.7f; color.b=0.7f;
            } else if(-residual/m.normal.z()>=0) {
                color.r=1; color.g=0.61f; color.b=0.18f;
            } else {
                color.r=0.27f; color.g=0.65f; color.b=0.96f;
            }
            marker.points.push_back(point(source));
            marker.points.push_back(point(source-residual*m.normal));
            marker.colors.push_back(color);
            marker.colors.push_back(color);
        };
        line(markers.markers[0],m.source);
        if(m.optimizedSource && m.optimizedSource->allFinite()) line(markers.markers[1],*m.optimizedSource);
        markers.markers[2].points.push_back(point(m.center));
    }
    auto& centerColor=markers.markers[2].color;
    centerColor.r=centerColor.g=centerColor.b=0.9f;
    for(auto& marker:markers.markers) marker.action=marker.points.empty()?Marker::DELETE:Marker::ADD;
    lidarMatches_->publish(markers);
}

}
