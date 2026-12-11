
/*
 * 中文阅读导引：
 * 八参数有理径向切向模型，参数顺序 k1,k2,p1,p2,k3,k4,k5,k6；径向尺度由多项式分子/分母之比给出。
 * 坐标为归一化平面；代码对大半径设有限制并报告失败，不能把它当作任意视角都有效的鱼眼投影。
 * 正向同时提供坐标/内参雅可比，反向用有限次 Gauss-Newton，成功性与最终误差判断以实现中的返回条件为准。
 */

#ifndef INCLUDE_CGMLI_CAMERAS_RADIALTANGENTIALDISTORTION8_HPP_
#define INCLUDE_CGMLI_CAMERAS_RADIALTANGENTIALDISTORTION8_HPP_

#include <memory>
#include <Eigen/Core>
#include "cameras/DistortionBase.hpp"

/// \brief cgmli Main namespace of this package.
namespace cgmli {
/// \brief cameras Namespace for camera-related functionality.
namespace cameras {

/// \brief Radial-tangential distortion model with 8 parameters.
class RadialTangentialDistortion8 : public DistortionBase
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /// \brief The default constructor with all zero ki
  inline RadialTangentialDistortion8() : k1_(0.0),
      k2_(0.0),
      p1_(0.0),
      p2_(0.0),
      k3_(0.0),
      k4_(0.0),
      k5_(0.0),
      k6_(0.0)
  {
      parameters_.setZero();
  }

  /// \brief Constructor initialising ki
  /// @param[in] k1 radial parameter 1
  /// @param[in] k2 radial parameter 2
  /// @param[in] p1 tangential parameter 1
  /// @param[in] p2 tangential parameter 2
  /// @param[in] k3 radial parameter 3
  /// @param[in] k4 radial parameter 4
  /// @param[in] k5 radial parameter 5
  /// @param[in] k6 radial parameter 6
  inline RadialTangentialDistortion8(double k1, double k2, double p1, double p2,
                                     double k3, double k4, double k5,
                                     double k6) {
      parameters_[0] = k1;
      parameters_[1] = k2;
      parameters_[2] = p1;
      parameters_[3] = p2;
      parameters_[4] = k3;
      parameters_[5] = k4;
      parameters_[6] = k5;
      parameters_[7] = k6;
      k1_ = k1;
      k2_ = k2;
      p1_ = p1;
      p2_ = p2;
      k3_ = k3;
      k4_ = k4;
      k5_ = k5;
      k6_ = k6;
  }

  //////////////////////////////////////////////////////////////
  /// \name Methods related to generic parameters
  /// @{

  /// \brief set the generic parameters
  /// @param[in] parameters Parameter vector -- length must correspond numDistortionIntrinsics().
  /// @return    True if the requirements were followed.
  inline bool setParameters(const Eigen::VectorXd & parameters) override final {
      if (parameters.cols() != NumDistortionIntrinsics) {
          return false;
      }
      parameters_ = parameters;
      k1_ = parameters[0];
      k2_ = parameters[1];
      p1_ = parameters[2];
      p2_ = parameters[3];
      k3_ = parameters[4];
      k4_ = parameters[5];
      k5_ = parameters[6];
      k6_ = parameters[7];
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
    return "RadialTangentialDistortion8";
  }

  /// \brief Number of distortion parameters
  inline int numDistortionIntrinsics() const override final
  {
    return NumDistortionIntrinsics;
  }

  static const int NumDistortionIntrinsics = 8;  ///< The Number of distortion parameters.
  /// @}

  /// \brief Unit test support -- create a test distortion object
  static std::shared_ptr<DistortionBase> createTestObject()
  {
    return std::shared_ptr<DistortionBase>(
        new RadialTangentialDistortion8(0.6261, 0.001, -0.0002, 0.0001, 0.0001,
                                       0.9541, 0.1151, -0.0075));
  }
  /// \brief Unit test support -- create a test distortion object
  static RadialTangentialDistortion8 testObject()
  {
    return RadialTangentialDistortion8(0.6261, 0.001, -0.0002, 0.0001, 0.0001,
                                      0.9541, 0.1151, -0.0075);
  }

  //////////////////////////////////////////////////////////////
  /// \name Distortion functions
  /// @{

  /// \brief Distortion only
  /// @param[in]  pointUndistorted The undistorted normalised (!) image point.
  /// @param[out] pointDistorted   The distorted normalised (!) image point.
  /// @return     True on success (no singularity)
  // 正向畸变入口：先形成 r^2 与 xy，径向缩放叠加 p1/p2 的切向项；输入输出仍未乘相机焦距。
  // 本模型 r^2>9 直接返回 false，保护非唯一/不适用的大半径区域。
  inline bool distort(const Eigen::Vector2d & pointUndistorted,
                      Eigen::Vector2d * pointDistorted) const override final {
      // just compute the distorted point
      const double u0 = pointUndistorted[0];
      const double u1 = pointUndistorted[1];
      const double mx_u = u0 * u0;
      const double my_u = u1 * u1;
      const double rho_u = mx_u + my_u;
      if (rho_u > 9.0)
          return false; // to avoid confusion of this model
      const double mxy_u = u0 * u1;
      const double rad_dist_u = (1.0 + ((k3_ * rho_u + k2_) * rho_u + k1_) * rho_u)
          / (1.0 + ((k6_ * rho_u + k5_) * rho_u + k4_) * rho_u);
      (*pointDistorted)[0] = u0 * rad_dist_u + 2.0 * p1_ * mxy_u
          + p2_ * (rho_u + 2.0 * mx_u);
      (*pointDistorted)[1] = u1 * rad_dist_u + 2.0 * p2_ * mxy_u
          + p1_ * (rho_u + 2.0 * my_u);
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
  inline bool distort(const Eigen::Vector2d & pointUndistorted,
                      Eigen::Vector2d * pointDistorted,
                      Eigen::Matrix2d * pointJacobian,
                      Eigen::Matrix2Xd * parameterJacobian = nullptr) const override final {
      // first compute the distorted point
      const double u0 = pointUndistorted[0];
      const double u1 = pointUndistorted[1];
      const double mx_u = u0 * u0;
      const double my_u = u1 * u1;
      const double mxy_u = u0 * u1;
      const double rho_u = mx_u + my_u;

      if (rho_u > 9.0)
          return false; // to avoid confusion of this model

      const double c = rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0;
      const double c2 = c * c;

      const double rad_dist_u = (1.0 + ((k3_ * rho_u + k2_) * rho_u + k1_) * rho_u)
          / (1.0 + ((k6_ * rho_u + k5_) * rho_u + k4_) * rho_u);
      (*pointDistorted)[0] = u0 * rad_dist_u + 2.0 * p1_ * mxy_u
          + p2_ * (rho_u + 2.0 * mx_u);
      (*pointDistorted)[1] = u1 * rad_dist_u + 2.0 * p2_ * mxy_u
          + p1_ * (rho_u + 2.0 * my_u);

      // next the Jacobian w.r.t. changes on the undistorted point
      Eigen::Matrix2d& J = *pointJacobian;
      J(0, 0) = p1_ * u1 * 2.0 + p2_ * u0 * 6.0
          + (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0)
          / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0)
          + (u0
              * (rho_u * (u0 * (k2_ + k3_ * rho_u) * 2.0 + k3_ * u0 * rho_u * 2.0)
                  + u0 * (k1_ + rho_u * (k2_ + k3_ * rho_u)) * 2.0))
          / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0)
          - u0
          * (rho_u * (u0 * (k5_ + k6_ * rho_u) * 2.0 + k6_ * u0 * rho_u * 2.0)
              + u0 * (k4_ + rho_u * (k5_ + k6_ * rho_u)) * 2.0)
          * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
      J(0, 1) = p1_ * u0 * 2.0 + p2_ * u1 * 2.0
          + (u0
              * (rho_u * (u1 * (k2_ + k3_ * rho_u) * 2.0 + k3_ * u1 * rho_u * 2.0)
                  + u1 * (k1_ + rho_u * (k2_ + k3_ * rho_u)) * 2.0))
          / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0)
          - u0
          * (rho_u * (u1 * (k5_ + k6_ * rho_u) * 2.0 + k6_ * u1 * rho_u * 2.0)
              + u1 * (k4_ + rho_u * (k5_ + k6_ * rho_u)) * 2.0)
          * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
      J(1, 0) = p1_ * u0 * 2.0 + p2_ * u1 * 2.0
          + (u1
              * (rho_u * (u0 * (k2_ + k3_ * rho_u) * 2.0 + k3_ * u0 * rho_u * 2.0)
                  + u0 * (k1_ + rho_u * (k2_ + k3_ * rho_u)) * 2.0))
          / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0)
          - u1
          * (rho_u * (u0 * (k5_ + k6_ * rho_u) * 2.0 + k6_ * u0 * rho_u * 2.0)
              + u0 * (k4_ + rho_u * (k5_ + k6_ * rho_u)) * 2.0)
          * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
      J(1, 1) = p1_ * u1 * 6.0 + p2_ * u0 * 2.0
          + (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0)
          / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0)
          + (u1
              * (rho_u * (u1 * (k2_ + k3_ * rho_u) * 2.0 + k3_ * u1 * rho_u * 2.0)
                  + u1 * (k1_ + rho_u * (k2_ + k3_ * rho_u)) * 2.0))
          / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0)
          - u1
          * (rho_u * (u1 * (k5_ + k6_ * rho_u) * 2.0 + k6_ * u1 * rho_u * 2.0)
              + u1 * (k4_ + rho_u * (k5_ + k6_ * rho_u)) * 2.0)
          * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;

      if (parameterJacobian) {
          // the Jacobian w.r.t. intrinsics parameters
          const double rho_u2 = rho_u * rho_u;
          const double rho_u3 = rho_u * rho_u2;
          Eigen::Matrix2Xd& Jp = *parameterJacobian;
          Jp.resize(2, NumDistortionIntrinsics);
          Jp(0, 0) = (u0 * rho_u) / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0);
          Jp(0, 1) = (u0 * rho_u2) / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0);
          Jp(0, 2) = u0 * u1 * 2.0;
          Jp(0, 3) = (u0 * u0) * 3.0 + u1 * u1;
          Jp(0, 4) = (u0 * rho_u3) / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0);
          Jp(0, 5) = -u0 * rho_u * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
          Jp(0, 6) = -u0 * rho_u2 * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
          Jp(0, 7) = -u0 * rho_u3 * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
          Jp(1, 0) = (u1 * rho_u) / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0);
          Jp(1, 1) = (u1 * rho_u2) / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0);
          Jp(1, 2) = u0 * u0 + (u1 * u1) * 3.0;
          Jp(1, 3) = u0 * u1 * 2.0;
          Jp(1, 4) = (u1 * rho_u3) / (rho_u * (k4_ + rho_u * (k5_ + k6_ * rho_u)) + 1.0);
          Jp(1, 5) = -u1 * rho_u * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
          Jp(1, 6) = -u1 * rho_u2 * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
          Jp(1, 7) = -u1 * rho_u3 * (rho_u * (k1_ + rho_u * (k2_ + k3_ * rho_u)) + 1.0) * 1.0 / c2;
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
      const Eigen::Vector2d & pointUndistorted,
      const Eigen::VectorXd & parameters, Eigen::Vector2d * pointDistorted,
      Eigen::Matrix2d * pointJacobian = nullptr,
      Eigen::Matrix2Xd * parameterJacobian = nullptr) const override final {
      const double k1 = parameters[0];
      const double k2 = parameters[1];
      const double p1 = parameters[2];
      const double p2 = parameters[3];
      const double k3 = parameters[4];
      const double k4 = parameters[5];
      const double k5 = parameters[6];
      const double k6 = parameters[7];
      // first compute the distorted point
      const double u0 = pointUndistorted[0];
      const double u1 = pointUndistorted[1];
      const double mx_u = u0 * u0;
      const double my_u = u1 * u1;
      const double mxy_u = u0 * u1;
      const double rho_u = mx_u + my_u;

      if (rho_u > 9.0)
          return false; // to avoid confusion of this model

      const double c = rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0;
      const double c2 = c * c;

      const double rad_dist_u = (1.0 + ((k3 * rho_u + k2) * rho_u + k1) * rho_u)
          / (1.0 + ((k6 * rho_u + k5) * rho_u + k4) * rho_u);
      (*pointDistorted)[0] = u0 * rad_dist_u + 2.0 * p1 * mxy_u
          + p2 * (rho_u + 2.0 * mx_u);
      (*pointDistorted)[1] = u1 * rad_dist_u + 2.0 * p2 * mxy_u
          + p1 * (rho_u + 2.0 * my_u);

      // next the Jacobian w.r.t. changes on the undistorted point
      Eigen::Matrix2d& J = *pointJacobian;
      J(0, 0) = p1 * u1 * 2.0 + p2 * u0 * 6.0
          + (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0)
          / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0)
          + (u0
              * (rho_u * (u0 * (k2 + k3 * rho_u) * 2.0 + k3 * u0 * rho_u * 2.0)
                  + u0 * (k1 + rho_u * (k2 + k3 * rho_u)) * 2.0))
          / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0)
          - u0
          * (rho_u * (u0 * (k5 + k6 * rho_u) * 2.0 + k6 * u0 * rho_u * 2.0)
              + u0 * (k4 + rho_u * (k5 + k6 * rho_u)) * 2.0)
          * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
      J(0, 1) = p1 * u0 * 2.0 + p2 * u1 * 2.0
          + (u0
              * (rho_u * (u1 * (k2 + k3 * rho_u) * 2.0 + k3 * u1 * rho_u * 2.0)
                  + u1 * (k1 + rho_u * (k2 + k3 * rho_u)) * 2.0))
          / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0)
          - u0
          * (rho_u * (u1 * (k5 + k6 * rho_u) * 2.0 + k6 * u1 * rho_u * 2.0)
              + u1 * (k4 + rho_u * (k5 + k6 * rho_u)) * 2.0)
          * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
      J(1, 0) = p1 * u0 * 2.0 + p2 * u1 * 2.0
          + (u1
              * (rho_u * (u0 * (k2 + k3 * rho_u) * 2.0 + k3 * u0 * rho_u * 2.0)
                  + u0 * (k1 + rho_u * (k2 + k3 * rho_u)) * 2.0))
          / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0)
          - u1
          * (rho_u * (u0 * (k5 + k6 * rho_u) * 2.0 + k6 * u0 * rho_u * 2.0)
              + u0 * (k4 + rho_u * (k5 + k6 * rho_u)) * 2.0)
          * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
      J(1, 1) = p1 * u1 * 6.0 + p2 * u0 * 2.0
          + (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0)
          / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0)
          + (u1
              * (rho_u * (u1 * (k2 + k3 * rho_u) * 2.0 + k3 * u1 * rho_u * 2.0)
                  + u1 * (k1 + rho_u * (k2 + k3 * rho_u)) * 2.0))
          / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0)
          - u1
          * (rho_u * (u1 * (k5 + k6 * rho_u) * 2.0 + k6 * u1 * rho_u * 2.0)
              + u1 * (k4 + rho_u * (k5 + k6 * rho_u)) * 2.0)
          * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;

      if (parameterJacobian) {
          // the Jacobian w.r.t. intrinsics parameters
          const double rho_u2 = rho_u * rho_u;
          const double rho_u3 = rho_u * rho_u2;
          Eigen::Matrix2Xd& Jp = *parameterJacobian;
          Jp.resize(2, NumDistortionIntrinsics);
          Jp(0, 0) = (u0 * rho_u) / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0);
          Jp(0, 1) = (u0 * rho_u2) / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0);
          Jp(0, 2) = u0 * u1 * 2.0;
          Jp(0, 3) = (u0 * u0) * 3.0 + u1 * u1;
          Jp(0, 4) = (u0 * rho_u3) / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0);
          Jp(0, 5) = -u0 * rho_u * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
          Jp(0, 6) = -u0 * rho_u2 * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
          Jp(0, 7) = -u0 * rho_u3 * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
          Jp(1, 0) = (u1 * rho_u) / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0);
          Jp(1, 1) = (u1 * rho_u2) / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0);
          Jp(1, 2) = u0 * u0 + (u1 * u1) * 3.0;
          Jp(1, 3) = u0 * u1 * 2.0;
          Jp(1, 4) = (u1 * rho_u3) / (rho_u * (k4 + rho_u * (k5 + k6 * rho_u)) + 1.0);
          Jp(1, 5) = -u1 * rho_u * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
          Jp(1, 6) = -u1 * rho_u2 * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
          Jp(1, 7) = -u1 * rho_u3 * (rho_u * (k1 + rho_u * (k2 + k3 * rho_u)) + 1.0) * 1.0 / c2;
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
  // 无导数逆映射以畸变点为初值，最多五次 Gauss-Newton：求正向误差与雅可比，解正规方程并更新估计。
  // 输出会被写入最后估计，即使 success=false；调用者需同时使用布尔结果。
  inline bool undistort(const Eigen::Vector2d & pointDistorted,
                        Eigen::Vector2d * pointUndistorted) const override final {
      // this is expensive: we solve with Gauss-Newton...
      Eigen::Vector2d x_bar = pointDistorted;  // initialise at distorted point
      const int n = 5;  // just 5 iterations max.
      Eigen::Matrix2d E;  // error Jacobian

      bool success = false;
      for (int i = 0; i < n; i++) {

          Eigen::Vector2d x_tmp;

          distort(x_bar, &x_tmp, &E);

          Eigen::Vector2d e(pointDistorted - x_tmp);
          Eigen::Matrix2d E2 = (E.transpose() * E);
          Eigen::Vector2d du = E2.inverse() * E.transpose() * e;

          x_bar += du;

          const double chi2 = e.dot(e);
          if (chi2 < 1e-4) {
              success = true;
          }
          if (chi2 < 1e-15) {
              success = true;
              break;
          }

      }
      *pointUndistorted = x_bar;

      if (!success) {
          //std::cout << "undistortion failed" << std::endl;
      }

      return success;
  }

  /// \brief Undistortion only
  /// @param[in]  pointDistorted   The distorted normalised (!) image point.
  /// @param[out] pointUndistorted The undistorted normalised (!) image point.
  /// @param[out] pointJacobian    The Jacobian w.r.t. changes on the image point.
  /// @return     True on success (no singularity)
  // 带导数逆映射同样执行最多五轮正向误差迭代，并以循环中保存的 E.inverse() 给出局部逆导数。
  // 成功标记与提前终止分别采用实现中的误差门限；它不是全域解析逆或全局唯一性证明。
  inline bool undistort(const Eigen::Vector2d & pointDistorted,
                        Eigen::Vector2d * pointUndistorted,
                        Eigen::Matrix2d * pointJacobian) const override final {
      // this is expensive: we solve with Gauss-Newton...
      Eigen::Vector2d x_bar = pointDistorted;  // initialise at distorted point
      const int n = 5;  // just 5 iterations max.
      Eigen::Matrix2d E;  // error Jacobian

      bool success = false;
      for (int i = 0; i < n; i++) {

          Eigen::Vector2d x_tmp;

          distort(x_bar, &x_tmp, &E);

          Eigen::Vector2d e(pointDistorted - x_tmp);
          Eigen::Vector2d dx = (E.transpose() * E).inverse() * E.transpose() * e;

          x_bar += dx;

          const double chi2 = e.dot(e);
          if (chi2 < 1e-4) {
              success = true;
          }
          if (chi2 < 1e-15) {
              success = true;
              break;
          }

      }
      *pointUndistorted = x_bar;

      // the Jacobian of the inverse map is simply the inverse Jacobian.
      *pointJacobian = E.inverse();

      return success;
  }
  /// @}

 protected:
  Eigen::Matrix<double, NumDistortionIntrinsics, 1> parameters_;  ///< all distortion parameters

  double k1_;  ///< radial parameter 1
  double k2_;  ///< radial parameter 2
  double p1_;  ///< tangential parameter 1
  double p2_;  ///< tangential parameter 2
  double k3_;  ///< radial parameter 3
  double k4_;  ///< radial parameter 4
  double k5_;  ///< radial parameter 3
  double k6_;  ///< radial parameter 4
};

}  // namespace cameras
}  // namespace cgmli

#endif /* INCLUDE_CGMLI_CAMERAS_RADIALTANGENTIALDISTORTION8_HPP_ */
