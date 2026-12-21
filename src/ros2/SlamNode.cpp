/**
 * 【中文阅读导航】
 * ROS 2 适配入口：订阅测量、同步图像、驱动公共 ThreadedSlam 并发布接受结果。
 * 坐标/时间解释应遵从本文件转换和配置；ROS 消息到达时间不应替代传感器头时间。
 * 传感器回调与估计处理之间通过公共输入队列隔离，而不是在消息回调里直接改优化图。
 */
#include "ImageSynchronizer.hpp"
#include "RosVisualizationOutput.hpp"
#include <common/ViParametersReader.hpp>
#include <pipeline/ThreadedSlam.hpp>

#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <builtin_interfaces/msg/time.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace cgmli::ros2 {
namespace {
using Image = sensor_msgs::msg::Image;
using Imu = sensor_msgs::msg::Imu;
using Synchronizer = ImageSynchronizer<Image::ConstSharedPtr>;
constexpr uint64_t nsPerSecond = 1000000000ULL;
constexpr size_t pendingImuLimit = 5000;
constexpr size_t maxImuHistory = 400;

std::optional<uint64_t> nanoseconds(const builtin_interfaces::msg::Time& stamp) {
    if (stamp.sec < 0 || stamp.nanosec >= nsPerSecond) return std::nullopt;
    return uint64_t(stamp.sec) * nsPerSecond + stamp.nanosec;
}

Time projectTime(uint64_t stamp) {
    Time result;
    result.fromNSec(stamp);
    return result;
}

class SlamNode final : public rclcpp::Node {
public:
    SlamNode() : rclcpp::Node("cgmli_slam") {
        pendingImu_.reserve(256);
        scratchImu_.reserve(256);
        const auto config = declare_parameter<std::string>("estimator_config", "");
        const auto topics = declare_parameter<std::vector<std::string>>("camera_topics", std::vector<std::string>{});
        const auto imuTopic = declare_parameter<std::string>("imu_topic", "/imu/data");
        const auto lidarTopic = declare_parameter<std::string>("lidar_topic", "/rslidar_points");
        const auto odomTopic = declare_parameter<std::string>("odom_topic", "odom");
        const auto odomImuTopic = declare_parameter<std::string>("odom_imu_topic", "odom_imu");
        const auto mapTopic = declare_parameter<std::string>("map_points_topic", "map_points");
        const auto lidarMapTopic = declare_parameter<std::string>("lidar_map_topic", "");
        const auto lidarMatchesTopic = declare_parameter<std::string>("lidar_matches_topic", "");
        const auto vocabulary = declare_parameter<std::string>("vocabulary_path", "");
        worldFrame_ = declare_parameter<std::string>("world_frame", "odom");
        imuFrame_ = declare_parameter<std::string>("imu_frame", "imu_link");
        const auto cameraDepth = declare_parameter<int64_t>("camera_queue_size", 8);
        const auto bundleLimit = declare_parameter<int64_t>("pending_bundle_queue_size", 1);
        pendingBundleLimit_ = static_cast<size_t>(std::clamp<int64_t>(bundleLimit, 1, 16));
        if (config.empty() || imuTopic.empty() || odomTopic.empty() || worldFrame_.empty() ||
            imuFrame_.empty() || cameraDepth < 1 || cameraDepth > 100)
            throw std::invalid_argument("Set estimator_config and valid topics, frames and camera_queue_size (1..100)");

        ViParametersReader reader(config);
        if (!reader.getParameters(parameters_) || !parameters_.imu.use)
            throw std::invalid_argument("Estimator YAML must enable IMU");
        const bool visual=usesVision(parameters_.mode);
        if(visual && topics.size()!=parameters_.nCameraSystem.numCameras())
            throw std::invalid_argument("camera_topics must follow the estimator camera order");
        std::set<std::string> uniqueTopics;
        for (size_t i = 0; visual && i < topics.size(); ++i) {
            if (!parameters_.nCameraSystem.cameraType(i).isUsed) continue;
            if (topics[i].empty() || !uniqueTopics.insert(topics[i]).second)
                throw std::invalid_argument("Enabled cameras require distinct nonempty topics");
            cameraIndices_.push_back(i);
        }
        const double tolerance = parameters_.camera.timestamp_tolerance;
        if (visual && (cameraIndices_.empty() || !std::isfinite(tolerance) || tolerance < 0 || tolerance > 0.05))
            throw std::invalid_argument("Enable at least one camera and set timestamp_tolerance in [0, 0.05] seconds");
        if(visual) synchronizer_.emplace(cameraIndices_.size(), uint64_t(std::llround(tolerance * nsPerSecond)), size_t(cameraDepth));

        parameters_.output.display_matches = false;
        parameters_.output.display_overhead = false;
        parameters_.output.display_lidar = false;
        const bool lidar=usesLidar(parameters_.mode);
        auto visualization = std::make_shared<RosVisualizationOutput>(*this,odomTopic,mapTopic,
            lidar?lidarMapTopic:"",lidar?lidarMatchesTopic:"",worldFrame_,imuFrame_);
        if (!odomImuTopic.empty()) {
            odomImu_ = create_publisher<nav_msgs::msg::Odometry>(odomImuTopic, rclcpp::QoS(10));
            RCLCPP_INFO(get_logger(), "IMU-rate odometry -> %s", odomImu_->get_topic_name());
        }
        estimator_ = std::make_unique<ThreadedSlam>(parameters_, vocabulary, std::move(visualization));
        estimator_->setOptimisedGraphCallback([this](const State& state, const TrackingState&,
            std::shared_ptr<const AlignedMap<StateId, State>>, std::shared_ptr<const MapPointVector>) {
            onAcceptedState(state);
        });
        auto imageQos = rclcpp::SensorDataQoS();
        imageQos.keep_last(size_t(cameraDepth));
        for (size_t i = 0; i < cameraIndices_.size(); ++i) {
            images_.push_back(create_subscription<Image>(topics[cameraIndices_[i]], imageQos,
                [this, i](Image::ConstSharedPtr image) { receiveImage(i, std::move(image)); }));
            RCLCPP_INFO(get_logger(), "Camera %zu <- %s", cameraIndices_[i], images_.back()->get_topic_name());
        }
        auto imuQos = rclcpp::SensorDataQoS();
        imuQos.keep_last(2000);
        imu_ = create_subscription<Imu>(imuTopic, imuQos, [this](Imu::ConstSharedPtr imu) { receiveImu(*imu); });
        if(usesLidar(parameters_.mode)) {
            if(lidarTopic.empty()) throw std::invalid_argument("Active lidar configuration requires lidar_topic");
            auto lidarQos=rclcpp::SensorDataQoS();
            lidarQos.keep_last(4);
            cloud_=create_subscription<sensor_msgs::msg::PointCloud2>(lidarTopic,lidarQos,
                [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud) { receiveCloud(*cloud); });
            RCLCPP_INFO(get_logger(), "LiDAR <- %s",cloud_->get_topic_name());
        }
        RCLCPP_INFO(get_logger(), "IMU <- %s, image synchronization tolerance %.3f ms",
            imu_->get_topic_name(), tolerance * 1000);
        worker_ = std::thread(&SlamNode::process, this);
    }

    ~SlamNode() override { stop(); }

    // 停止接收/处理并解除等待，再 join 工作线程，确保销毁估计器时无回调继续访问它。
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    bool failed() const { return failed_; }

private:
    // 将 PointCloud2 字段/布局转换为带真实点时间的 LiDAR 扫描，送队列而非直接修改地图。
    void receiveCloud(const sensor_msgs::msg::PointCloud2& cloud) {
        const auto stamp=nanoseconds(cloud.header.stamp);
        if(!stamp) {
            RCLCPP_WARN_THROTTLE(get_logger(),throttleClock_,5000,"Invalid LiDAR scan header stamp");
            return;
        }
        try {
            std::vector<lidar::CloudField> fields;
            fields.reserve(cloud.fields.size());
            for(const auto& field:cloud.fields) fields.push_back({field.name,field.offset,field.datatype,field.count});
            const lidar::CloudLayout layout{cloud.width,cloud.height,cloud.point_step,cloud.row_step,cloud.is_bigendian};
            size_t invalid=0;
            auto points=lidar::decodePoints(layout,fields,cloud.data,int64_t(*stamp),1000000,invalid);
            if(invalid)
                RCLCPP_WARN_THROTTLE(get_logger(),throttleClock_,5000,"Skipped %zu invalid LiDAR points",invalid);
            if(estimator_->addLidarScan(int64_t(*stamp),std::move(points)) && parameters_.mode==SlamMode::Lio) {
                { std::lock_guard<std::mutex> lock(mutex_); dirty_=true; }
                wake_.notify_one();
            }
        } catch(const std::exception& e) {
            RCLCPP_WARN_THROTTLE(get_logger(),throttleClock_,5000,"LiDAR scan rejected: %s",e.what());
        }
    }

    struct ImuSample {
        uint64_t stamp;
        Eigen::Vector3d acceleration, gyro;
    };

    // 先按消息编码解码/归一化，再按配置顺序进入同步器；只用完整组驱动视觉 epoch。
    void receiveImage(size_t camera, Image::ConstSharedPtr image) {
        const auto stamp = nanoseconds(image->header.stamp);
        const auto geometry = parameters_.nCameraSystem.cameraGeometry(cameraIndices_[camera]);
        if (!stamp || image->width != geometry->imageWidth() || image->height != geometry->imageHeight()) {
            RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000,
                "Invalid camera %zu header stamp or image size does not match calibration", cameraIndices_[camera]);
            return;
        }
        bool ready = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) return;
            const auto before = synchronizer_->discarded();
            synchronizer_->push(camera, *stamp, std::move(image));
            while (auto bundle = synchronizer_->pop()) {
                if (bundles_.size() == pendingBundleLimit_) {
                    bundles_.pop_front();
                    RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "VIO input backlog; dropped oldest complete image bundle");
                }
                bundles_.push_back(std::move(*bundle));
                ready = dirty_ = true;
            }
            if (synchronizer_->discarded() != before)
                RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "Unmatched or unordered images dropped; total=%zu",
                    synchronizer_->discarded());
        }
        if (ready) wake_.notify_one();
    }

    // 校验 ROS 时间与测量数值后送统一 IMU 输入；时间范围/单位问题不应伪装为优化失败。
    void receiveImu(const Imu& imu) {
        const auto stamp = nanoseconds(imu.header.stamp);
        const Eigen::Vector3d acceleration(imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z);
        const Eigen::Vector3d gyro(imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z);
        if (!stamp || !acceleration.allFinite() || !gyro.allFinite() ||
            imu.linear_acceleration_covariance[0] == -1 || imu.angular_velocity_covariance[0] == -1) {
            RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "Discarded invalid IMU sample");
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) return;
            if (latestImu_ && *stamp <= *latestImu_) {
                RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "Discarded non-increasing IMU timestamp");
                return;
            }
            latestImu_ = *stamp;
            if (pendingImu_.size() == pendingImuLimit) {
                pendingImu_.erase(pendingImu_.begin());
                RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "VIO IMU backlog; dropped oldest sample");
            }
            pendingImu_.push_back({*stamp, acceleration, gyro});
            dirty_ = true;
        }
        wake_.notify_one();
        nav_msgs::msg::Odometry odomMsg;
        bool shouldPublish = false;
        {
            std::lock_guard<std::mutex> lock(odomImuMutex_);
            const bool hadPrev = !imuHistory_.empty();
            ImuSample prevCopy{};
            if (hadPrev) prevCopy = imuHistory_.back();
            imuHistory_.push_back({*stamp, acceleration, gyro});
            while (imuHistory_.size() > maxImuHistory) imuHistory_.pop_front();
            if (hasAcceptedBase_ && hadPrev && *stamp > propagated_.timestamp.toNSec() && *stamp > prevCopy.stamp) {
                const uint64_t t0 = std::max(propagated_.timestamp.toNSec(), prevCopy.stamp);
                const double dt = double(*stamp - t0) * 1e-9;
                propagateStepLocked(prevCopy, imuHistory_.back(), dt);
                propagated_.timestamp = projectTime(*stamp);
                if (odomImu_ && (odomImu_->get_subscription_count() > 0 || odomImu_->get_intra_process_subscription_count() > 0)) {
                    fillOdometryMsg(propagated_, gyro - propagated_.b_g, odomMsg);
                    shouldPublish = true;
                }
            }
        }
        if (shouldPublish) odomImu_->publish(odomMsg);
    }

    void onAcceptedState(const State& state) {
        std::lock_guard<std::mutex> lock(odomImuMutex_);
        propagated_ = state;
        if (propagated_.gravityDirection.squaredNorm() < 0.5)
            propagated_.gravityDirection = Eigen::Vector3d::UnitZ();
        hasAcceptedBase_ = true;
        const uint64_t baseNs = state.timestamp.toNSec();
        while (imuHistory_.size() > 1 && imuHistory_[1].stamp < baseNs) imuHistory_.pop_front();
        for (size_t i = 0; i < imuHistory_.size(); ++i) {
            if (imuHistory_[i].stamp <= baseNs) continue;
            const auto& curr = imuHistory_[i];
            const auto& prev = i > 0 ? imuHistory_[i - 1] : curr;
            const uint64_t t0 = std::max(baseNs, prev.stamp);
            if (curr.stamp > t0) {
                propagateStepLocked(prev, curr, double(curr.stamp - t0) * 1e-9);
                propagated_.timestamp = projectTime(curr.stamp);
            }
        }
    }

    void propagateStepLocked(const ImuSample& a, const ImuSample& b, double dt) {
        if (!(dt > 0.0) || dt > 0.2) return;
        const Eigen::Vector3d omega = 0.5 * (a.gyro + b.gyro) - propagated_.b_g;
        const Eigen::Vector3d acc = 0.5 * (a.acceleration + b.acceleration) - propagated_.b_a;
        const Eigen::Quaterniond q0 = propagated_.T_WS.q();
        const Eigen::Vector3d p0 = propagated_.T_WS.r();
        const double angle = omega.norm() * dt;
        Eigen::Quaterniond dq;
        if (angle > 1e-12) dq = Eigen::Quaterniond(Eigen::AngleAxisd(angle, omega / omega.norm()));
        else dq = Eigen::Quaterniond(1.0, 0.5 * omega.x() * dt, 0.5 * omega.y() * dt, 0.5 * omega.z() * dt).normalized();
        const Eigen::Quaterniond q1 = (q0 * dq).normalized();
        const Eigen::Matrix3d R0 = q0.toRotationMatrix();
        const Eigen::Matrix3d R1 = q1.toRotationMatrix();
        const Eigen::Vector3d gVec = parameters_.imu.g * propagated_.gravityDirection;
        const Eigen::Vector3d aW = 0.5 * (R0 + R1) * acc - gVec;
        const Eigen::Vector3d p1 = p0 + propagated_.v_W * dt + 0.5 * aW * dt * dt;
        propagated_.v_W += aW * dt;
        propagated_.T_WS.set(p1, q1);
        propagated_.omega_S = omega;
    }

    void fillOdometryMsg(const State& state, const Eigen::Vector3d& omegaS, nav_msgs::msg::Odometry& msg) const {
        const uint64_t stamp = state.timestamp.toNSec();
        msg.header.stamp.sec = int32_t(stamp / nsPerSecond);
        msg.header.stamp.nanosec = uint32_t(stamp % nsPerSecond);
        msg.header.frame_id = worldFrame_;
        msg.child_frame_id = imuFrame_;
        const auto& p = state.T_WS.r();
        const auto q = state.T_WS.q();
        msg.pose.pose.position.x = p.x();
        msg.pose.pose.position.y = p.y();
        msg.pose.pose.position.z = p.z();
        msg.pose.pose.orientation.x = q.x();
        msg.pose.pose.orientation.y = q.y();
        msg.pose.pose.orientation.z = q.z();
        msg.pose.pose.orientation.w = q.w();
        const Eigen::Vector3d velocity = q.conjugate() * state.v_W;
        msg.twist.twist.linear.x = velocity.x();
        msg.twist.twist.linear.y = velocity.y();
        msg.twist.twist.linear.z = velocity.z();
        msg.twist.twist.angular.x = omegaS.x();
        msg.twist.twist.angular.y = omegaS.y();
        msg.twist.twist.angular.z = omegaS.z();
    }

    // 同步器返回均值参考时间及各相机原始时间，两者一起交给带时间戳的图像入口。
    void submit(const Synchronizer::Bundle& bundle) {
        // Keep ROS image storage alive until ThreadedSlam has copied the Mats.
        const size_t n = bundle.observations.size();
        std::vector<cv_bridge::CvImageConstPtr> decoded(n);
        std::vector<std::exception_ptr> errors(n);
        const bool allMono8 = std::all_of(bundle.observations.begin(), bundle.observations.end(),
            [](const auto& e) { return e.image->encoding == sensor_msgs::image_encodings::MONO8; });
        const auto convertOne = [&](size_t i) {
            try {
                decoded[i] = cv_bridge::toCvShare(bundle.observations[i].image, sensor_msgs::image_encodings::MONO8);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        };
        if (allMono8 || n <= 1) {
            for (size_t i = 0; i < n; ++i) convertOne(i);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n - 1);
            for (size_t i = 1; i < n; ++i) workers.emplace_back(convertOne, i);
            convertOne(0);
            for (auto& w : workers) w.join();
        }
        std::map<size_t, cv::Mat> images;
        std::map<size_t, Time> stamps;
        try {
            for (size_t i = 0; i < n; ++i) {
                if (errors[i]) std::rethrow_exception(errors[i]);
                images.emplace(cameraIndices_[i], decoded[i]->image);
                stamps.emplace(cameraIndices_[i], projectTime(bundle.observations[i].stamp));
            }
        } catch (const std::exception& error) {
            RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "Image conversion failed: %s", error.what());
            return;
        }
        if (!estimator_->addImagesWithTimestamps(projectTime(bundle.stamp), images, stamps))
            RCLCPP_WARN_THROTTLE(get_logger(), throttleClock_, 5000, "Estimator rejected image bundle: %s", estimator_->lastError().c_str());
    }

    // 估计推进线程从输入队列取工作，调用公共 processFrame；与订阅回调的职责分开。
    void process() {
        try {
            bool advanced = false;
            for (;;) {
                scratchImu_.clear();
                std::optional<Synchronizer::Bundle> bundle;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    if (!advanced) wake_.wait(lock, [this] { return dirty_ || stopping_; });
                    if (stopping_) break;
                    dirty_ = false;
                    scratchImu_.swap(pendingImu_);
                    if (!bundles_.empty() && !estimator_->hasPendingImages()) {
                        bundle = std::move(bundles_.front());
                        bundles_.pop_front();
                    }
                }
                for (const auto& sample : scratchImu_)
                    estimator_->addImuMeasurement(projectTime(sample.stamp), sample.acceleration, sample.gyro);
                if (bundle) submit(*bundle);
                advanced = estimator_->processFrame() || (bundle && !estimator_->hasPendingImages());
                if (estimator_->hasFatalError()) throw std::runtime_error(estimator_->lastError());
            }
        } catch (const std::exception& error) {
            failed_ = true;
            RCLCPP_ERROR(get_logger(), "VIO stopped: %s", error.what());
        }
        estimator_->stopThreading();
        if (failed_ && rclcpp::ok()) rclcpp::shutdown();
    }

    ViParameters parameters_;
    std::string worldFrame_, imuFrame_;
    size_t pendingBundleLimit_ = 1;
    std::vector<size_t> cameraIndices_;
    std::optional<Synchronizer> synchronizer_;
    rclcpp::Clock throttleClock_{RCL_STEADY_TIME};
    rclcpp::Subscription<Imu>::SharedPtr imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_;
    std::vector<rclcpp::Subscription<Image>::SharedPtr> images_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odomImu_;
    std::mutex odomImuMutex_;
    std::deque<ImuSample> imuHistory_;
    State propagated_{};
    bool hasAcceptedBase_ = false;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Synchronizer::Bundle> bundles_;
    std::vector<ImuSample> pendingImu_, scratchImu_;
    std::optional<uint64_t> latestImu_;
    bool dirty_ = false, stopping_ = false, failed_ = false;
    std::unique_ptr<ThreadedSlam> estimator_;
    std::thread worker_;
};
}
}

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    int status = 1;
    try {
        rclcpp::init(argc, argv);
        auto node = std::make_shared<cgmli::ros2::SlamNode>();
        rclcpp::spin(node);
        node->stop();
        status = node->failed() ? 1 : 0;
    } catch (const std::exception& error) {
        RCLCPP_ERROR(rclcpp::get_logger("cgmli_slam"), "%s", error.what());
    }
    if (rclcpp::ok()) rclcpp::shutdown();
    google::ShutdownGoogleLogging();
    return status;
}
