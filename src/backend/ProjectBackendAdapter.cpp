/*
 * 中文阅读导引：ProjectBackendAdapter.cpp
 * 工程对象与通用后端的边界适配：从相机 rig/IMU/LiDAR 标定构造共享参数，从 MultiFrame 构造 epoch。
 * 坐标组合应按变量名 T_AB（B 到 A）阅读；像素反投影统一归一化为单位 bearing，支持非针孔相机。
 */
#include "ProjectBackendAdapter.hpp"
#include <cameras/NCameraSystem.hpp>
#include <cameras/CameraBase.hpp>
#include <visual/MultiFrame.hpp>
#include <cmath>
#include <stdexcept>

namespace cgmli { namespace backend {
std::vector<ParameterBlock> RigCalibration::parameterBlocks(double tdCamera, double tdLidar) const {
    // Only shared rig/LiDAR extrinsics and scalar clock offsets belong in the graph.
    // Sensor factor factories capture T_RC by value and combine it with the live T_BR.
    if (!std::isfinite(tdCamera) || !std::isfinite(tdLidar)) throw std::invalid_argument("invalid rig/time calibration");
    std::vector<ParameterBlock> blocks;
    blocks.push_back(ParameterBlock::pose({BlockKind::CameraExtrinsic,0},T_BR));
    blocks.push_back(ParameterBlock::euclidean({BlockKind::CameraTimeOffset,0},Eigen::VectorXd::Constant(1,tdCamera)));
    blocks.push_back(ParameterBlock::pose({BlockKind::LidarExtrinsic,0},T_BL));
    blocks.push_back(ParameterBlock::euclidean({BlockKind::LidarTimeOffset,0},Eigen::VectorXd::Constant(1,tdLidar)));
    for (auto& b:blocks) b.constant=true;
    return blocks;
}
RigCalibration makeRigCalibration(const cameras::NCameraSystem& cameras,
    const kinematics::Transformation& T_SL, const kinematics::Transformation& T_BS) {
    RigCalibration out;
    out.T_BL=T_BS*T_SL;
    if (!cameras.numCameras()) return out; // Scan-clock LIO has no camera rig.
    if (!cameras.T_SC(0)) throw std::invalid_argument("camera rig is missing reference extrinsic");
    const auto T_SC0=*cameras.T_SC(0);
    // Choose camera 0 as rig R. Factoring all T_BCi through this common transform
    // preserves calibrated inter-camera baselines during online extrinsic optimization.
    // 参考 rig 选为相机0：T_BCi=T_BR*T_RCi。在线只优化共享 T_BR，
    // 各相机固定 T_RCi 保留已有内基线，避免逐相机独立漂移；LiDAR 则单独使用 T_BL。
    out.T_BR=T_BS*T_SC0;
    for (size_t i=0;i<cameras.numCameras();++i) {
        if (!cameras.T_SC(i) || !cameras.cameraGeometry(i)) throw std::invalid_argument("missing camera calibration");
        out.T_RC.push_back(T_SC0.inverse()*(*cameras.T_SC(i)));
    }
    return out;
}
StateEstimate makeEpoch(const MultiFrame& frame, const kinematics::Transformation& T_WB,
    const SpeedAndBias& sb, SensorHealth visual, SensorHealth lidar, bool keyframe) {
    // Use physical frame sampling time, not packet arrival. Time offset corrections
    // belong inside sensor factors and must not retime an already-created graph node.
    StateEstimate out;
    out.id=StateId(frame.id()); out.timestamp=frame.timestamp(); out.T_WB=T_WB; out.speedBias=sb;
    out.visual=visual; out.lidar=lidar; out.keyframe=keyframe; return out;
}
bool pixelToBearing(const cameras::CameraBase& camera, const Eigen::Vector2d& p, Eigen::Vector3d& out) {
    // Keep camera-specific projection and masking at the boundary. Downstream S^2
    // factors receive one model-independent unit direction, including fisheye rear rays.
    if (!p.allFinite() || p.x()<0 || p.y()<0 || p.x()>=camera.imageWidth() || p.y()>=camera.imageHeight()) return false;
    Eigen::Vector3d b;
    if (camera.hasMask() && camera.mask().at<unsigned char>(static_cast<int>(p.y()),static_cast<int>(p.x()))==0) return false;
    if (!camera.backProject(p,&b) || !b.allFinite()) return false;
    const double n=b.stableNorm();
    if (!std::isfinite(n) || n<1e-12) return false;
    out=b/n; return true;
}
} }
