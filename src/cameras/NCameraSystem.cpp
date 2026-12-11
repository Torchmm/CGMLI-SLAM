
/*
 * 中文阅读导引：
 * 相机组参考系变换与方向 FOV 预计算。transformReferenceFrame 先构造全部替代外参再交换，避免修改其他副本共享的不可变对象。
 * computeOverlaps 每个源像素只反投影一次，然后只用各目标相对旋转投影；再反投影核对方向，排除不唯一畸变映射。
 * 结果是无深度的角视域掩膜，不是有限距离遮挡检测；索引顺序 masks[target][source]，像素尺寸属于 source。
 * selfOverlapMask 延迟创建全有效同相机掩膜，缓存有互斥保护。
 */

#include "cameras/NCameraSystem.hpp"
#include <glog/logging.h>
#include <chrono>
#include <cmath>
#include <utility>

/// \brief cgmli Main namespace of this package.
namespace cgmli {
/// \brief cameras Namespace for camera-related functionality.
namespace cameras {

// 统一左乘新旧参考系变换；相机之间的相对几何不变，只替换外参指针不修改共享对象。
void NCameraSystem::transformReferenceFrame(const kinematics::Transformation& T_new_old)
{
  CGMLI_ASSERT_TRUE(Exception, T_new_old.T().allFinite()
      && std::abs(T_new_old.q().squaredNorm()-1.0)<1e-6,
      "Camera reference-frame transform must be a finite rigid transform");
  // Build replacements before publishing. Copied rigs share immutable extrinsic
  // pointers and overlap images; neither may be modified through those pointers.
  auto cameras = T_SC_;
  auto virtualCameras = virtual_T_SC_;
  auto rectifiedCameras = rectify_T_SC_;
  const auto transform = [&](const std::shared_ptr<const kinematics::Transformation>& pose) {
    CGMLI_ASSERT_TRUE(Exception, bool(pose), "Camera extrinsic is missing");
    return std::make_shared<const kinematics::Transformation>(T_new_old * (*pose));
  };
  for (auto& pose : cameras) pose = transform(pose);
  for (auto& pose : virtualCameras) pose = transform(pose);
  for (auto& entry : rectifiedCameras) entry.second = transform(entry.second);
  T_SC_.swap(cameras);
  virtual_T_SC_.swap(virtualCameras);
  rectify_T_SC_.swap(rectifiedCameras);
  // (A*T_SCj)^-1*(A*T_SCi) == T_SCj^-1*T_SCi: no overlap recomputation.
}

const cv::Mat NCameraSystem::selfOverlapMask(size_t cameraIndex) const
{
  const auto& camera = cameraGeometries_.at(cameraIndex);
  std::lock_guard<std::mutex> lock(selfOverlapCache_->mutex);
  auto& mask = selfOverlapCache_->masks[cameraIndex];
  if (mask.empty()) {
    mask = cv::Mat::ones(int(camera->imageHeight()), int(camera->imageWidth()), CV_8UC1);
    VLOG(1) << "[Rig] Created self-overlap mask on demand; camera=" << cameraIndex;
  }
  return mask;
}

/// \brief compute all the overlaps of fields of view. Attention: can be expensive.
// 昂贵的标定预处理应在运行匹配前完成；构建新二维表后整体发布，避免复制 rig 共享缓冲被写坏。
void NCameraSystem::computeOverlaps()
{
  const auto started = std::chrono::steady_clock::now();
  LOG(INFO) << "[Rig] Computing angular FOV overlap masks; cameras=" << cameraGeometries_.size();
  CGMLI_ASSERT_TRUE_DBG(
      Exception, T_SC_.size() == cameraGeometries_.size(),
      "Number of extrinsics must match number of camera models!")

  // Build fresh tables before publishing them. Reusing cv::Mat buffers could write
  // into a copied rig's masks, and resizing alone would retain stale overlap flags.
  const size_t count = cameraGeometries_.size();
  std::vector<std::vector<cv::Mat>> masks(count, std::vector<cv::Mat>(count));
  std::vector<std::vector<bool>> visible(count, std::vector<bool>(count, false));
  struct OverlapTarget {
    size_t index;
    const CameraBase* camera;
    Eigen::Matrix3d rotation;
    cv::Mat* mask;
    uchar* row = nullptr;
    bool hasOverlap = false;
  };
  for (size_t source = 0; source < count; ++source) {
    const auto& camera = cameraGeometries_[source];
    const int height = int(camera->imageHeight()), width = int(camera->imageWidth());
    visible[source][source] = true;
    std::vector<OverlapTarget> targets;
    targets.reserve(count - 1);
    for (size_t target = 0; target < count; ++target) {
      if (target == source) continue;
      auto& mask = masks[target][source];
      mask = cv::Mat::zeros(height, width, CV_8UC1);
      const auto relative = T_SC_[target]->inverse() * (*T_SC_[source]);
      targets.push_back({target, cameraGeometries_[target].get(), relative.C(), &mask});
    }
    if (targets.empty()) continue;

    // One source back-projection feeds every destination. Keep the inverse
    // projection check on each destination to reject ambiguous distortion.
    for (int v = 0; v < height; ++v) {
      for (auto& target : targets) target.row = target.mask->ptr<uchar>(v);
      for (int u = 0; u < width; ++u) {
        Eigen::Vector3d ray;
        if (!camera->backProject(Eigen::Vector2d(u, v), &ray) || !ray.allFinite()) continue;
        for (auto& target : targets) {
          const Eigen::Vector3d rotated = target.rotation * ray;
          Eigen::Vector2d pixel;
          if (target.camera->project(rotated, &pixel) != ProjectionStatus::Successful) continue;
          Eigen::Vector3d verificationRay;
          if (!target.camera->backProject(pixel, &verificationRay) || !verificationRay.allFinite()) continue;
          if (std::abs(rotated.normalized().transpose() * verificationRay.normalized() - 1.0) < 1.0e-10) {
            target.row[u] = 1;
            target.hasOverlap = true;
          }
        }
      }
    }
    for (const auto& target : targets) visible[target.index][source] = target.hasOverlap;
  }
  overlapMats_ = std::move(masks);
  overlaps_ = std::move(visible);
  LOG(INFO) << "[Rig] FOV overlap masks ready; elapsed_ms="
      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-started).count();
  for (size_t a=0; a<cameraGeometries_.size(); ++a) for (size_t b=a+1; b<cameraGeometries_.size(); ++b) {
    const auto& maskB=overlapMats_[a][b];
    const auto& maskA=overlapMats_[b][a];
    LOG(INFO) << "[Rig] FOV pair=" << a << ',' << b
        << " fraction_cam" << a << '=' << double(cv::countNonZero(maskA))/double(maskA.total())
        << " fraction_cam" << b << '=' << double(cv::countNonZero(maskB))/double(maskB.total());
  }
}

}  // namespace cameras
}  // namespace cgmli

