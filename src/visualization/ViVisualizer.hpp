/**
 * 【中文阅读导航】
 * 与具体显示后端无关的绘图数据和 Output 接口。
 * FeatureFrame、FeatureDebugData、LidarDebugData、VisualizationData 用副本跨线程传递。
 * 读这一层可区分原始检测点、候选匹配、保留轨迹、后端地图点和轨迹发布。
 */

#ifndef INCLUDE_CGMLI_VIOVISUALIZER_HPP_
#define INCLUDE_CGMLI_VIOVISUALIZER_HPP_

#include <utils/assert_macros.hpp>
#include <common/Parameters.hpp>
#include <visual/MultiFrame.hpp>
#include <common/FrameTypedefs.hpp>
#include <utils/Time.h>
#include <array>
#include <optional>
#include <map>
#include <string>
#include <vector>
#include <cstdint>
#include <deque>

/// \brief cgmli Main namespace of this package.
namespace cgmli {

/**
 * @brief Shared visualization data and OpenCV rendering for the VIO pipeline.
 */
class ViVisualizer {
 public:

  /// Owned thumbnails and feature coordinates, independent of mutable backend data.
  /// The control thread captures these after extraction; workers only read them.
  struct FeatureCamera {
    cv::Mat image;
    std::vector<cv::KeyPoint> keypoints;
    double scaleX=1, scaleY=1;
    std::optional<int64_t> timeOffsetNs;
  };
  struct FeatureFrame {
    uint64_t id=0,timestampNs=0;
    std::vector<FeatureCamera> cameras;
  };
  struct FeatureDebugData {
    std::shared_ptr<const FeatureFrame> current;
    std::map<uint64_t,std::shared_ptr<const FeatureFrame>> sources;
    std::vector<FeatureMatchDebug> matches;
    bool committed=false,visualConsensus=false;
    size_t inliers=0;
  };
  static std::shared_ptr<const FeatureFrame> captureFeatures(const MultiFrame& frame);
  static cv::Mat cameraMosaic(const std::vector<cv::Mat>& images,const std::string& title);
  static std::map<std::string,cv::Mat> drawFeatureDebug(const FeatureDebugData& data);

  struct LidarDebugData {
    enum class MatchStatus { AdmissionRejected, NotEvaluated, FinalRejected, FinalPassed };
    enum class SolveUse { NotSubmitted, RejectedBeforeSolve, RejectedDuringSolve, Retained };
    struct Match {
      Eigen::Vector3d source, center, normal;
      std::optional<Eigen::Vector3d> optimizedSource;
      std::array<int,3> voxel{};
      size_t support=0;
      double admissionNis=0;
      std::optional<double> finalNis;
      MatchStatus status=MatchStatus::NotEvaluated;
      SolveUse solveUse=SolveUse::NotSubmitted;
    };
    std::shared_ptr<const std::vector<Eigen::Vector3f>> map;
    size_t mapVoxelCount=0;
    uint64_t anchor=0;
    std::optional<Time> anchorTime;
    Eigen::Vector3d origin=Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3f> scan;
    std::vector<Match> matches;
    size_t rank=0;
    double nisThreshold=0;
  };

  /// @brief This struct contains the relevant data for visualizing
  struct VisualizationData {
    /// \brief Describe tracking quality (qualitatively).
    enum class TrackingQuality {
      Good,
      Marginal,
      Lost
    };

    /// \brief Pointer to VisualizationData.
    using ConstPtr = std::shared_ptr<const VisualizationData>;

    cgmli::ObservationVector observations;    ///< Vector containing all the keypoint observations.
    std::shared_ptr<const cgmli::MultiFrame> currentFrames; ///< Optional desktop debug snapshot.
    cgmli::kinematics::Transformation T_WS;  ///< Pose of the current frame
    std::optional<Time> timestamp; ///< Accepted state time. Empty for frontend-only diagnostics.
    Eigen::Vector3d velocityWorld = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyroBias = Eigen::Vector3d::Zero();
    Eigen::Vector3d accelBias = Eigen::Vector3d::Zero();
    Eigen::Vector3d angularVelocitySensor = Eigen::Vector3d::Zero();
    std::shared_ptr<const MapPointVector> activeMap; ///< Accepted metric landmarks in the pose's world frame.
    AlignedVector<kinematics::Transformation> T_SCi;  ///< Camera extrinsics (may change).
    bool isKeyframe = false; ///< Is it a keyframe?
    bool recognisedPlace = false; ///< is it a place recognition frame?
    TrackingQuality trackingQuality = TrackingQuality::Good; ///< The tracking quality.
    uint64_t segment=0; ///< World frame generation of this visualization.
    std::shared_ptr<const FeatureDebugData> featureDebug;
    std::shared_ptr<const LidarDebugData> lidarDebug; ///< Local world frame, before any global correction.
    struct TrajectoryPoint {
      uint64_t id=0; Eigen::Vector3d position=Eigen::Vector3d::Zero(); bool keyframe=false;
      uint64_t timestampNs=0;
    };
    uint64_t acceptedFrame=0;
    std::vector<size_t> activeLandmarksByCamera;
    size_t windowMature3d=0;
    std::vector<TrajectoryPoint> trajectory,window;
    struct TrackLifecycle { uint32_t initializations=0,resets=0,demotions=0; uint64_t lastReset=0; };
    std::map<uint64_t,TrackLifecycle> trackLifecycles;
  };
  /// The visualization worker calls each output with the same immutable snapshot.
  // 输出后端的抽象边界：绘图数据由流水线准备，具体窗口/ROS 发布在实现类完成。
  class Output {
   public:
    virtual ~Output() = default;
    virtual void present(const VisualizationData& data) = 0;
    virtual bool wantsLidar() const { return false; }
    virtual bool wantsLidarPointClouds() const { return false; }
    virtual bool wantsFeatureDebug() const { return true; }
    virtual bool wantsTrajectory() const { return false; }
  };
  /// Render immutable accepted values on the visualization worker, never in Ceres.
  static cv::Mat drawTrajectory(const VisualizationData& data);
  static cv::Mat drawLidarMap(const VisualizationData& data);
  static cv::Mat drawLidarMatches(const VisualizationData& data);
  cv::Mat drawTrackTrails(const VisualizationData& data);
  std::vector<cv::Mat> drawFeatureTrackImages(const VisualizationData& data);

  CGMLI_DEFINE_EXCEPTION(Exception, std::runtime_error)

  /**
   * @brief Constructor.
   * @param parameters Parameters and settings.
   */
  ViVisualizer(cgmli::ViParameters& parameters);

  /// \brief Destructor.
  virtual ~ViVisualizer();

  /**
   * @brief Initialise parameters. Called in constructor.
   * @param parameters Parameters and settings.
   */
  void init(cgmli::ViParameters& parameters);

  /**
   * @brief Circles all keypoints in the current frame, links the matching ones to
   *        the current keyframe and returns the result.
   * @param data Visualization data.
   * @param image_number Index of the frame to display.
   * @return OpenCV matrix with the resulting image.
   */
  cv::Mat drawMatches(const VisualizationData& data, size_t image_number);
  
 private:
  /**
   * @brief Circles all keypoints in the current frame and returns the result.
   * @param data Visualization data.
   * @param cameraIndex Index of the frame to display.
   * @return OpenCV matrix with the resulting image.
   */
  cv::Mat drawKeypoints(const VisualizationData& data, size_t cameraIndex);

  /// Parameters and settings.
  cgmli::ViParameters parameters_;
  struct TrackTrail { uint64_t lastFrame=0; std::deque<cv::Point2f> points; };
  std::map<std::pair<uint64_t,size_t>,TrackTrail> trackTrails_;
  uint64_t lastTrailFrame_=0;
};

} /* namespace cgmli */

#endif /* INCLUDE_CGMLI_VIOVISUALIZER_HPP_ */
