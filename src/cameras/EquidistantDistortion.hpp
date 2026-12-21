
/*
 * 中文阅读导引：
 * 四参数等距畸变：由归一化半径 r 求 theta=atan(r)，再用 theta 的奇次多项式映射径向尺度。
 * 输入输出均为归一化平面坐标；光轴 r→0 使用极限处理以避免除零，内参顺序为 k1/k2/k3/k4。
 * 逆映射用有限次 Gauss-Newton 迭代，带导数版本返回逆函数雅可比；不能把这种畸变层本身等同于全球面相机模型。
 */

#ifndef INCLUDE_CGMLI_CAMERAS_EQUIDISTANTDISTORTION_HPP_
#define INCLUDE_CGMLI_CAMERAS_EQUIDISTANTDISTORTION_HPP_

#include <memory>
#include <Eigen/Core>
#include "cameras/DistortionBase.hpp"

/// \brief cgmli Main namespace of this package.
namespace cgmli {
/// \brief cameras Namespace for camera-related functionality.
namespace cameras {

/// \class EquidistantDistortion
/// \brief Implements equidistant distortion.
class EquidistantDistortion : public DistortionBase
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /// \brief The default constructor with all zero ki
      inline EquidistantDistortion()
  {
      k1_ = (0.0);
      k2_ = (0.0);
      k3_ = (0.0);
      k4_ = (0.0);
      parameters_.setZero();
  }

  /// \brief Constructor initialising ki
  /// @param[in] k1 equidistant parameter 1
  /// @param[in] k2 equidistant parameter 2
  /// @param[in] k3 equidistant parameter 3
  /// @param[in] k4 equidistant parameter 4
  inline EquidistantDistortion(double k1, double k2, double k3, double k4)
  {
      parameters_[0] = k1;
      parameters_[1] = k2;
      parameters_[2] = k3;
      parameters_[3] = k4;
      k1_ = k1;
      k2_ = k2;
      k3_ = k3;
      k4_ = k4;
  }
  //////////////////////////////////////////////////////////////
  /// \name Methods related to generic parameters
  /// @{

  /// \brief set the generic parameters
  /// @param[in] parameters Parameter vector -- length must correspond numDistortionIntrinsics().
  /// @return    True if the requirements were followed.
  inline bool setParameters(const Eigen::VectorXd& parameters) override final
  {
      if (parameters.cols() != NumDistortionIntrinsics) {
          return false;
      }
      parameters_ = parameters;
      k1_ = parameters[0];
      k2_ = parameters[1];
      k3_ = parameters[2];
      k4_ = parameters[3];
      return true;
  }

  /// \brief Obtain the generic parameters.
  inline bool getParameters(Eigen::VectorXd & parameters) const override final
  {
    parameters = parameters_;
    return true;
  }
  /// \brief The class type.
  inline std::string type() const override final
  {
    return "EquidistantDistortion";
  }

  /// \brief Number of distortion parameters.
  inline int numDistortionIntrinsics() const override final
  {
    return NumDistortionIntrinsics;
  }

  static const int NumDistortionIntrinsics = 4;  ///< The Number of distortion parameters.
  /// @}

  /// \brief Unit test support -- create a test distortion object
  static std::shared_ptr<DistortionBase> createTestObject()
  {
    return std::shared_ptr<DistortionBase>(
        new EquidistantDistortion(-0.21, 0.14, 0.0006, 0.0003));
  }
  /// \brief Unit test support -- create a test distortion object
  static EquidistantDistortion testObject()
  {
    return EquidistantDistortion(-0.21, 0.14, 0.0006, 0.0003);
  }

  //////////////////////////////////////////////////////////////
  /// \name Distortion functions
  /// @{

  /// \brief Distortion only
  /// @param[in]  pointUndistorted The undistorted normalised (!) image point.
  /// @param[out] pointDistorted   The distorted normalised (!) image point.
  /// @return     True on success (no singularity)
  // 等距径向投影：r=hypot(u,v)，theta=atan(r)，用 theta 的多项式求 theta_d，再按 theta_d/r 缩放。
  // 光轴附近走极限分支，避免 r=0 的不定式。
  inline bool distort(const Eigen::Vector2d& pointUndistorted,
      Eigen::Vector2d* pointDistorted) const override final
  {
      // distortion only:
      const double u0 = pointUndistorted[0];
      const double u1 = pointUndistorted[1];
      const double r = sqrt(u0 * u0 + u1 * u1);
      const double theta = atan(r);
      const double theta2 = theta * theta;
      const double theta4 = theta2 * theta2;
      const double theta6 = theta4 * theta2;
      const double theta8 = theta4 * theta4;
      const double thetad = theta
          * (1.0 + k1_ * theta2 + k2_ * theta4 + k3_ * theta6 + k4_ * theta8);

      const double scaling = (r > 1e-8) ? thetad / r : 1.0;
      (*pointDistorted)[0] = scaling * u0;
      (*pointDistorted)[1] = scaling * u1;
      return true;
  }

  /// \brief Distortion and Jacobians.
  /// @param[in]  pointUndistorted  The undistorted normalised (!) image point.
  /// @param[out] pointDistorted    The distorted normalised (!) image point.
  /// @param[out] pointJacobian     The Jacobian w.r.t. changes on the image point.
  /// @param[out] parameterJacobian The Jacobian w.r.t. changes on the intrinsics vector.
  /// @return     True on success (no singularity)
  // 带导数入口沿同一正向公式计算二维坐标和 2x2 点雅可比；可选参数雅可比按本类 parameters_ 的列序展开。
  // 点雅可比供针孔投影链式求导，也供 undistort 的局部逆迭代使用。
  inline bool distort(const Eigen::Vector2d& pointUndistorted,
      Eigen::Vector2d* pointDistorted,
      Eigen::Matrix2d* pointJacobian,
      Eigen::Matrix2Xd* parameterJacobian = nullptr) const override final
  {
      const double u0 = pointUndistorted[0];
      const double u1 = pointUndistorted[1];
      const double r2 = u0 * u0 + u1 * u1;
      const double r = std::sqrt(r2);
      const double theta = std::atan(r);
      const double theta2 = theta * theta;
      const double theta4 = theta2 * theta2;
      const double theta6 = theta4 * theta2;
      const double theta8 = theta4 * theta4;
      const double poly = 1.0 + k1_ * theta2 + k2_ * theta4 + k3_ * theta6 + k4_ * theta8;
      const double thetad = theta * poly;

      const double scaling = (r > 1e-8) ? thetad / r : 1.0;
      (*pointDistorted)[0] = scaling * u0;
      (*pointDistorted)[1] = scaling * u1;

      Eigen::Matrix2d& J = *pointJacobian;
      if (r > 1e-8) {
          const double dthetad_dtheta = 1.0 + 3.0 * k1_ * theta2 + 5.0 * k2_ * theta4
              + 7.0 * k3_ * theta6 + 9.0 * k4_ * theta8;
          const double coeff = (dthetad_dtheta / (1.0 + r2) - scaling) / r2;
          const double j01 = coeff * u0 * u1;
          J(0, 0) = scaling + coeff * u0 * u0;
          J(0, 1) = j01;
          J(1, 0) = j01;
          J(1, 1) = scaling + coeff * u1 * u1;

          if (parameterJacobian) {
              Eigen::Matrix2Xd& Ji = *parameterJacobian;
              Ji.resize(2, NumDistortionIntrinsics);
              const double base = theta / r;
              const double s0 = base * theta2;
              const double s1 = base * theta4;
              const double s2 = base * theta6;
              const double s3 = base * theta8;
              Ji(0, 0) = s0 * u0; Ji(1, 0) = s0 * u1;
              Ji(0, 1) = s1 * u0; Ji(1, 1) = s1 * u1;
              Ji(0, 2) = s2 * u0; Ji(1, 2) = s2 * u1;
              Ji(0, 3) = s3 * u0; Ji(1, 3) = s3 * u1;
          }
      }
      else {
          if (parameterJacobian) {
              parameterJacobian->resize(2, NumDistortionIntrinsics);
              parameterJacobian->setZero();
          }
          J.setIdentity();
      }

      return true;
  }

  /// \brief Distortion and Jacobians using external distortion intrinsics parameters.
  /// @param[in]  pointUndistorted  The undistorted normalised (!) image point.
  /// @param[in]  parameters        The distortion intrinsics vector.
  /// @param[out] pointDistorted    The distorted normalised (!) image point.
  /// @param[out] pointJacobian     The Jacobian w.r.t. changes on the image point.
  /// @param[out] parameterJacobian The Jacobian w.r.t. changes on the intrinsics vector.
  /// @return     True on success (no singularity)
  // 用外部参数向量展开同一畸变公式与导数，不覆写对象参数；适合优化器对候选标定求值。
  // 上层像素导数还需乘 fu/fv，本层导数仅处于归一化成像平面。
  inline bool distortWithExternalParameters(
      const Eigen::Vector2d& pointUndistorted,
      const Eigen::VectorXd& parameters, Eigen::Vector2d* pointDistorted,
      Eigen::Matrix2d* pointJacobian = nullptr,
      Eigen::Matrix2Xd* parameterJacobian = nullptr) const override final
  {
      const double k1 = parameters[0];
      const double k2 = parameters[1];
      const double k3 = parameters[2];
      const double k4 = parameters[3];

      const double u0 = pointUndistorted[0];
      const double u1 = pointUndistorted[1];
      const double r2 = u0 * u0 + u1 * u1;
      const double r = std::sqrt(r2);
      const double theta = std::atan(r);
      const double theta2 = theta * theta;
      const double theta4 = theta2 * theta2;
      const double theta6 = theta4 * theta2;
      const double theta8 = theta4 * theta4;
      const double poly = 1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8;
      const double thetad = theta * poly;

      const double scaling = (r > 1e-8) ? thetad / r : 1.0;
      (*pointDistorted)[0] = scaling * u0;
      (*pointDistorted)[1] = scaling * u1;

      if (!pointJacobian) {
          return true;
      }

      Eigen::Matrix2d& J = *pointJacobian;
      if (r > 1e-8) {
          const double dthetad_dtheta = 1.0 + 3.0 * k1 * theta2 + 5.0 * k2 * theta4
              + 7.0 * k3 * theta6 + 9.0 * k4 * theta8;
          const double coeff = (dthetad_dtheta / (1.0 + r2) - scaling) / r2;
          const double j01 = coeff * u0 * u1;
          J(0, 0) = scaling + coeff * u0 * u0;
          J(0, 1) = j01;
          J(1, 0) = j01;
          J(1, 1) = scaling + coeff * u1 * u1;

          if (parameterJacobian) {
              Eigen::Matrix2Xd& Ji = *parameterJacobian;
              Ji.resize(2, NumDistortionIntrinsics);
              const double base = theta / r;
              const double s0 = base * theta2;
              const double s1 = base * theta4;
              const double s2 = base * theta6;
              const double s3 = base * theta8;
              Ji(0, 0) = s0 * u0; Ji(1, 0) = s0 * u1;
              Ji(0, 1) = s1 * u0; Ji(1, 1) = s1 * u1;
              Ji(0, 2) = s2 * u0; Ji(1, 2) = s2 * u1;
              Ji(0, 3) = s3 * u0; Ji(1, 3) = s3 * u1;
          }
      }
      else {
          if (parameterJacobian) {
              parameterJacobian->resize(2, NumDistortionIntrinsics);
              parameterJacobian->setZero();
          }
          J.setIdentity();
      }

      return true;
  }
  /// @}

  //////////////////////////////////////////////////////////////
  /// \name Undistortion functions
  /// @{

  /// \brief Undistortion only
  /// @param[in]  pointDistorted   The distorted normalised (!) image point.
  /// @param[out] pointUndistorted The undistorted normalised (!) image point.
  /// @return     True on success (no singularity)
  // 无导数逆映射从畸变坐标出发，实际最多迭代 20 次；邻近英文的 5 次描述不代表这里的常量 n。
  // 每轮以正向畸变误差构建 Gauss-Newton 增量，success 采用 1e-6 门限，1e-15 时提前结束；返回前仍写出估计值。
  inline bool undistort(const Eigen::Vector2d& pointDistorted,
      Eigen::Vector2d* pointUndistorted) const override final
  {
      const double xd = pointDistorted[0];
      const double yd = pointDistorted[1];
      const double rd2 = xd * xd + yd * yd;
      if (rd2 <= 1e-16) {
          *pointUndistorted = pointDistorted;
          return true;
      }
      const double rd = std::sqrt(rd2);
      double theta = rd;
      bool success = false;
      for (int i = 0; i < 16; ++i) {
          const double t2 = theta * theta;
          const double f = theta * (1.0 + t2 * (k1_ + t2 * (k2_ + t2 * (k3_ + t2 * k4_)))) - rd;
          if (f * f < 1e-6) {
              success = true;
          }
          if (f * f < 1e-15) {
              success = true;
              break;
          }
          const double df = 1.0 + t2 * (3.0 * k1_ + t2 * (5.0 * k2_ + t2 * (7.0 * k3_ + t2 * 9.0 * k4_)));
          if (std::abs(df) < 1e-15 || !std::isfinite(df)) break;
          theta -= f / df;
      }
      const double cosTheta = std::cos(theta);
      if (!std::isfinite(theta) || cosTheta <= 1e-12) {
          *pointUndistorted = pointDistorted;
          return false;
      }
      const double scale = std::tan(theta) / rd;
      (*pointUndistorted)[0] = scale * xd;
      (*pointUndistorted)[1] = scale * yd;
      return success && pointUndistorted->allFinite();
  }

  /// \brief Undistortion only
    /// @param[in]  pointDistorted   The distorted normalised (!) image point.
    /// @param[out] pointUndistorted The undistorted normalised (!) image point.
    /// @param[out] pointJacobian    The Jacobian w.r.t. changes on the image point.
    /// @return     True on success (no singularity)
  // 带导数逆映射同样执行最多五轮正向误差迭代，并以循环中保存的 E.inverse() 给出局部逆导数。
  // 成功标记与提前终止分别采用实现中的误差门限；它不是全域解析逆或全局唯一性证明。
  inline bool undistort(const Eigen::Vector2d& pointDistorted,
      Eigen::Vector2d* pointUndistorted,
      Eigen::Matrix2d* pointJacobian) const override final
  {
      const double xd = pointDistorted[0];
      const double yd = pointDistorted[1];
      const double rd2 = xd * xd + yd * yd;
      if (rd2 <= 1e-16) {
          *pointUndistorted = pointDistorted;
          pointJacobian->setIdentity();
          return true;
      }
      const double rd = std::sqrt(rd2);
      double theta = rd;
      bool success = false;
      double t2 = theta * theta;
      double df = 1.0;
      for (int i = 0; i < 8; ++i) {
          t2 = theta * theta;
          const double f = theta * (1.0 + t2 * (k1_ + t2 * (k2_ + t2 * (k3_ + t2 * k4_)))) - rd;
          df = 1.0 + t2 * (3.0 * k1_ + t2 * (5.0 * k2_ + t2 * (7.0 * k3_ + t2 * 9.0 * k4_)));
          const double err2 = f * f;
          if (err2 < 1e-2) {
              success = true;
          }
          if (err2 < 1e-15) {
              success = true;
              break;
          }
          if (std::abs(df) < 1e-15 || !std::isfinite(df)) break;
          theta -= f / df;
      }
      const double cosTheta = std::cos(theta);
      if (!std::isfinite(theta) || cosTheta <= 1e-12 || std::abs(df) <= 1e-12) {
          *pointUndistorted = pointDistorted;
          pointJacobian->setIdentity();
          return false;
      }
      const double r = std::tan(theta);
      const double scale = r / rd;
      (*pointUndistorted)[0] = scale * xd;
      (*pointUndistorted)[1] = scale * yd;

      const double radialInv = (1.0 + r * r) / df;
      const double coeff = (radialInv - scale) / rd2;
      const double j01 = coeff * xd * yd;
      (*pointJacobian)(0, 0) = scale + coeff * xd * xd;
      (*pointJacobian)(0, 1) = j01;
      (*pointJacobian)(1, 0) = j01;
      (*pointJacobian)(1, 1) = scale + coeff * yd * yd;
      return success && pointUndistorted->allFinite() && pointJacobian->allFinite();
  }
  /// @}

 protected:
  Eigen::Matrix<double, NumDistortionIntrinsics, 1> parameters_;  ///< all distortion parameters

  double k1_;  ///< radial parameter 1
  double k2_;  ///< radial parameter 2
  double k3_;  ///< tangential parameter 1
  double k4_;  ///< tangential parameter 2
};

}  // namespace cameras
}  // namespace cgmli


#endif /* INCLUDE_CGMLI_CAMERAS_EQUIDISTANTDISTORTION_HPP_ */
