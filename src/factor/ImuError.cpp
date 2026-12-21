/*
 * 中文阅读导引：ImuError.cpp
 * 传感器坐标系 S 上的 IMU 预积分、传播、初始化与 15 维误差评估。
 * 相邻样本积分累积旋转、加速度一次/二次积分、偏置敏感度和协方差，再由平方根信息同时白化残差与导数。
 * 输入 T_WS 为 S 到 W，速度在 W、bg/ba 在 S；重力向量在 W，并按本实现运动方程中的 -g 项使用。
 * 后端通过 BodyImuFactor 完成机体坐标/杠杆臂适配和冻结线性化，不应把这里的局部位姿约定直接当成后端左 SE(3)。
 */

#include <glog/logging.h>

#include <kinematics/operators.hpp>
#include <factor/ImuError.hpp>
#include <common/Parameters.hpp>
#include <factor/PoseLocalParameterization.hpp>
#include <utils/assert_macros.hpp>
#include <factor/ode.hpp>
#include <kinematics/Transformation.hpp>
#include <factor/PseudoInverse.hpp>
#include <cmath>
#include <algorithm>

/// \brief cgmli Main namespace of this package.
namespace cgmli {
/// \brief ceres Namespace for ceres-related functionality implemented in cgmli.
namespace ceres {

std::atomic_bool ImuError::redoPropagationAlways(false);
namespace {
Eigen::Matrix3d finiteGyroBiasJacobian(const Eigen::Vector3d& deltaBias,const Eigen::Matrix3d& A,
                                     const Eigen::Quaterniond& tail) {
  const Eigen::Vector3d phi=-A*deltaBias;
  const Eigen::Quaterniond q=cgmli::kinematics::deltaQ(phi);
  Eigen::Matrix<double,4,3> D;
  D.topRows<3>()=0.5*(q.w()*Eigen::Matrix3d::Identity()+cgmli::kinematics::crossMx(q.vec()));
  D.bottomRows<1>()=-0.5*q.vec().transpose();
  const Eigen::Matrix<double,4,3> derivative=D*cgmli::kinematics::rightJacobian(phi);
  return 2.0*(cgmli::kinematics::oplus(tail)*derivative).topRows<3>()*(-A);
}
}

// Construct with measurements and parameters.
ImuError::ImuError(const cgmli::ImuMeasurementDeque & imuMeasurements,
                   const cgmli::ImuParameters & imuParameters,
                   const cgmli::Time& t_0, const cgmli::Time& t_1) {
  setImuMeasurements(imuMeasurements);
  setImuParameters(imuParameters);
  setT0(t_0);
  setT1(t_1);

  CGMLI_ASSERT_TRUE_DBG(Exception,
                     t_0 >= imuMeasurements.front().timeStamp,
                     "First IMU measurement included in ImuError is not old enough! "
                        << t_0 << " !>= " << imuMeasurements.front().timeStamp)
  CGMLI_ASSERT_TRUE_DBG(Exception,
                     t_1 <= imuMeasurements.back().timeStamp,
                     "Last IMU measurement included in ImuError is not new enough!"
                         << t_1 << " !<= " << imuMeasurements.back().timeStamp)

  // derivatives of covariance matrix w.r.t. sigmas (populated lazily if needed)
  if (computeSigmaSensitivity_) {
    dPdsigma_.resize(4);
    for(size_t j=0; j<4; ++j) {
      dPdsigma_.at(j).setZero();
    }
  }
}

// 在已有预积分终点之后追加样本，维护与完整重积分一致的积分量、偏置导数和协方差。
// 时间边界插值及噪声离散化需要与 redoPreintegration 对齐，不能只累加原始角速度/加速度。
int ImuError::append(const cgmli::kinematics::Transformation& /*T_WS*/,
                     const cgmli::SpeedAndBias & speedAndBiases,
                     const cgmli::ImuMeasurementDeque & imuMeasurements, const cgmli::Time& t_1)
{
  // sanity check for time overlap and end time consistency
  CGMLI_ASSERT_TRUE_DBG(Exception, t1_ >= imuMeasurements.front().timeStamp,
                        "First IMU measurement included in ImuError is not old enough!")
  CGMLI_ASSERT_TRUE_DBG(Exception, t_1 <= imuMeasurements.back().timeStamp,
                        "Last IMU measurement included in ImuError is not new enough!")

  // merge IMU deque
  cgmli::ImuMeasurementDeque::const_iterator iter = imuMeasurements.begin();
  while (iter != imuMeasurements.end()){
    if (iter->timeStamp > imuMeasurements_.back().timeStamp) {
      break;
    }
    ++iter;
  }
  imuMeasurements_.insert(imuMeasurements_.end(),iter,imuMeasurements.end());

  // adapted redoPropagation
  cgmli::Time time = t1_;
  cgmli::Time end = t_1;
  setT1(t_1);

  // sanity check:
  assert(imuMeasurements.front().timeStamp<=time);
  if (!(imuMeasurements.back().timeStamp >= end))
    return -1;  // nothing to do...

  // increments, cross matrix accumulation, sub-Jacobians,
  // the Jacobian of the increment (w/o biases): all left, not reset!

  bool hasStarted = false;
  int i = 0;
  Eigen::Matrix3d C = Delta_q_.toRotationMatrix();
  for (cgmli::ImuMeasurementDeque::const_iterator it = imuMeasurements.begin();
      (it + 1) != imuMeasurements.end(); ++it) {

    Eigen::Vector3d omega_S_0 = it->measurement.gyroscopes;
    Eigen::Vector3d acc_S_0 = it->measurement.accelerometers;
    Eigen::Vector3d omega_S_1 = (it + 1)->measurement.gyroscopes;
    Eigen::Vector3d acc_S_1 = (it + 1)->measurement.accelerometers;

    // time delta
    cgmli::Time nexttime;
    if ((it + 1) == imuMeasurements.end()) {
      nexttime = t1_;
    } else
      nexttime = (it + 1)->timeStamp;
    double dt = (nexttime - time).toSec();

    if (end < nexttime) {
      double interval = (nexttime - it->timeStamp).toSec();
      nexttime = t1_;
      dt = (nexttime - time).toSec();
      const double r = dt / interval;
      omega_S_1 = ((1.0 - r) * omega_S_0 + r * omega_S_1).eval();
      acc_S_1 = ((1.0 - r) * acc_S_0 + r * acc_S_1).eval();
    }

    if (dt <= 0.0) {
      continue;
    }

    if (!hasStarted) {
      hasStarted = true;
      const double r = dt / (nexttime - it->timeStamp).toSec();
      omega_S_0 = (r * omega_S_0 + (1.0 - r) * omega_S_1).eval();
      acc_S_0 = (r * acc_S_0 + (1.0 - r) * acc_S_1).eval();
    }

    // ensure integrity
    double gyr_sat_mult = 1.0;
    double acc_sat_mult = 1.0;

    if (fabs(omega_S_0[0]) > imuParameters_.g_max
        || fabs(omega_S_0[1]) > imuParameters_.g_max
        || fabs(omega_S_0[2]) > imuParameters_.g_max
        || fabs(omega_S_1[0]) > imuParameters_.g_max
        || fabs(omega_S_1[1]) > imuParameters_.g_max
        || fabs(omega_S_1[2]) > imuParameters_.g_max) {
      gyr_sat_mult *= 100;
      LOG(WARNING)<< "gyr saturation";
    }

    if (fabs(acc_S_0[0]) > imuParameters_.a_max || fabs(acc_S_0[1]) > imuParameters_.a_max
        || fabs(acc_S_0[2]) > imuParameters_.a_max
        || fabs(acc_S_1[0]) > imuParameters_.a_max
        || fabs(acc_S_1[1]) > imuParameters_.a_max
        || fabs(acc_S_1[2]) > imuParameters_.a_max) {
      acc_sat_mult *= 100;
      LOG(WARNING)<< "acc saturation";
    }

    // actual propagation
    // orientation:
    Eigen::Quaterniond dq;
    const Eigen::Vector3d omega_S_true = (0.5 * (omega_S_0 + omega_S_1)
        - speedAndBiases.segment < 3 > (3));
    const double theta_half = omega_S_true.norm() * 0.5 * dt;
    const double sinc_theta_half = ode::sinc(theta_half);
    const double cos_theta_half = cos(theta_half);
    dq.vec() = sinc_theta_half * omega_S_true * 0.5 * dt;
    dq.w() = cos_theta_half;
    Eigen::Quaterniond Delta_q_1 = Delta_q_ * dq;
    // rotation matrix integral:
    const Eigen::Matrix3d C_1 = Delta_q_1.toRotationMatrix();
    const Eigen::Vector3d acc_S_true = (0.5 * (acc_S_0 + acc_S_1)
        - speedAndBiases.segment < 3 > (6));
    const Eigen::Matrix3d C_sum = C + C_1;
    const Eigen::Matrix3d C_integral_1 = C_integral_ + 0.5 * C_sum * dt;
    const Eigen::Vector3d acc_integral_1 = acc_integral_
        + 0.5 * C_sum * acc_S_true * dt;
    // rotation matrix double integral:
    C_doubleintegral_ += C_integral_ * dt + 0.25 * C_sum * dt * dt;
    acc_doubleintegral_ += acc_integral_ * dt
        + 0.25 * C_sum * acc_S_true * dt * dt;

    // Jacobian parts
    const Eigen::Matrix3d Jr_dt = cgmli::kinematics::rightJacobian(omega_S_true * dt) * dt;
    dalpha_db_g_ += C_1 * Jr_dt;
    const Eigen::Matrix3d cross_1 = dq.inverse().toRotationMatrix() * cross_ + Jr_dt;
    const Eigen::Matrix3d acc_S_x = cgmli::kinematics::crossMx(acc_S_true);
    const Eigen::Matrix3d acc_cross = C * acc_S_x * cross_ + C_1 * acc_S_x * cross_1;
    Eigen::Matrix3d dv_db_g_1 = dv_db_g_ + 0.5 * dt * acc_cross;
    dp_db_g_ += dt * dv_db_g_ + 0.25 * dt * dt * acc_cross;

    // covariance propagation
    Eigen::Matrix<double, 15, 15> F_delta =
        Eigen::Matrix<double, 15, 15>::Identity();
    // transform
    F_delta.block<3, 3>(0, 3) = -cgmli::kinematics::crossMx(
        acc_integral_ * dt + 0.25 * C_sum * acc_S_true * dt * dt);
    F_delta.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * dt;
    F_delta.block<3, 3>(0, 9) = dt * dv_db_g_ + 0.25 * dt * dt * acc_cross;
    F_delta.block<3, 3>(0, 12) = -C_integral_ * dt + 0.25 * C_sum * dt * dt;
    F_delta.block<3, 3>(3, 9) = -dt * C_1;
    F_delta.block<3, 3>(6, 3) = -cgmli::kinematics::crossMx(
        0.5 * C_sum * acc_S_true * dt);
    F_delta.block<3, 3>(6, 9) = 0.5 * dt * acc_cross;
    F_delta.block<3, 3>(6, 12) = -0.5 * C_sum * dt;

    if (computeSigmaSensitivity_ && dPdsigma_.size() == 4) {
      Eigen::Matrix<double,15,15> K0 = Eigen::Matrix<double,15,15>::Zero();
      Eigen::Matrix<double,15,15> K1 = Eigen::Matrix<double,15,15>::Zero();
      Eigen::Matrix<double,15,15> K2 = Eigen::Matrix<double,15,15>::Zero();
      Eigen::Matrix<double,15,15> K3 = Eigen::Matrix<double,15,15>::Zero();
      K0.block<3,3>(3,3) = gyr_sat_mult*dt * Eigen::Matrix3d::Identity();
      K1.block<3,3>(0,0) = 0.5 * dt*dt*dt * acc_sat_mult*acc_sat_mult*acc_sat_mult
          * Eigen::Matrix3d::Identity();
      K1.block<3,3>(6,6) = acc_sat_mult*dt* Eigen::Matrix3d::Identity();
      K2.block<3,3>(9,9) = dt * Eigen::Matrix3d::Identity();
      K3.block<3,3>(12,12) = dt * Eigen::Matrix3d::Identity();
      dPdsigma_.at(0) = F_delta*dPdsigma_.at(0)*F_delta.transpose() + K0;
      dPdsigma_.at(1) = F_delta*dPdsigma_.at(1)*F_delta.transpose() + K1;
      dPdsigma_.at(2) = F_delta*dPdsigma_.at(2)*F_delta.transpose() + K2;
      dPdsigma_.at(3) = F_delta*dPdsigma_.at(3)*F_delta.transpose() + K3;
    } else {
      P_delta_ = (F_delta * P_delta_ * F_delta.transpose()).eval();
      const double sg2 = imuParameters_.sigma_g_c * imuParameters_.sigma_g_c;
      const double sa2 = imuParameters_.sigma_a_c * imuParameters_.sigma_a_c;
      const double sgw2 = imuParameters_.sigma_gw_c * imuParameters_.sigma_gw_c;
      const double saw2 = imuParameters_.sigma_aw_c * imuParameters_.sigma_aw_c;
      const double q0 = 0.5 * dt * dt * dt * acc_sat_mult * acc_sat_mult * acc_sat_mult * sa2;
      const double q3 = gyr_sat_mult * dt * sg2;
      const double q6 = acc_sat_mult * dt * sa2;
      const double q9 = dt * sgw2;
      const double q12 = dt * saw2;
      for (int k = 0; k < 3; ++k) {
        P_delta_(k, k) += q0;
        P_delta_(3 + k, 3 + k) += q3;
        P_delta_(6 + k, 6 + k) += q6;
        P_delta_(9 + k, 9 + k) += q9;
        P_delta_(12 + k, 12 + k) += q12;
      }
    }

    // memory shift
    Delta_q_ = Delta_q_1;
    C = C_1;
    C_integral_ = C_integral_1;
    acc_integral_ = acc_integral_1;
    cross_ = cross_1;
    dv_db_g_ = dv_db_g_1;
    time = nexttime;

    ++i;

    if (nexttime == t1_)
      break;

  }

  // get the weighting:
  // enforce symmetric
  if (computeSigmaSensitivity_ && dPdsigma_.size() == 4) {
    for(size_t j=0; j<4; ++j) {
      dPdsigma_.at(j) = 0.5 * dPdsigma_.at(j) + 0.5 * dPdsigma_.at(j).transpose().eval();
    }
    P_delta_ = dPdsigma_.at(0)*imuParameters_.sigma_g_c*imuParameters_.sigma_g_c;
    P_delta_ += dPdsigma_.at(1)*imuParameters_.sigma_a_c*imuParameters_.sigma_a_c;
    P_delta_ += dPdsigma_.at(2)*imuParameters_.sigma_gw_c*imuParameters_.sigma_gw_c;
    P_delta_ += dPdsigma_.at(3)*imuParameters_.sigma_aw_c*imuParameters_.sigma_aw_c;
  } else {
    P_delta_ = 0.5 * P_delta_ + 0.5 * P_delta_.transpose().eval();
  }

  // calculate inverse and sqrt
  PseudoInverse::symmSqrtU(P_delta_, squareRootInformation_);
  information_ = squareRootInformation_.transpose()*squareRootInformation_;

  return i;
}

// Propagates pose, speeds and biases with given IMU measurements.
// 从参考偏置重新积分整段 IMU；同时传播姿态、速度/位置积分、偏置敏感度与误差协方差。
// 积分缓存受互斥锁保护；冻结后端因子在构造时完成此步骤，一次求解内不因 Evaluate 隐式改变参考。
int ImuError::redoPreintegration(const cgmli::kinematics::Transformation& /*T_WS*/,
                                 const cgmli::SpeedAndBias & speedAndBiases) const {

  // ensure unique access outside this function...

  // now the propagation
  cgmli::Time time = t0_;
  cgmli::Time end = t1_;

  // sanity check:
  CGMLI_ASSERT_TRUE_DBG(Exception, imuMeasurements_.front().timeStamp<=time,
                    imuMeasurements_.front().timeStamp << "<=" <<time)
  if (!(imuMeasurements_.back().timeStamp >= end)) {
    CGMLI_THROW_DBG(Exception, imuMeasurements_.back().timeStamp << " >= " << end)
    return -1;  // nothing to do...
  }

  // increments (initialise with identity)
  Delta_q_ = Eigen::Quaterniond(1, 0, 0, 0);
  C_integral_ = Eigen::Matrix3d::Zero();
  C_doubleintegral_ = Eigen::Matrix3d::Zero();
  acc_integral_ = Eigen::Vector3d::Zero();
  acc_doubleintegral_ = Eigen::Vector3d::Zero();

  // cross matrix accumulatrion
  cross_ = Eigen::Matrix3d::Zero();

  // sub-Jacobians
  dalpha_db_g_ = Eigen::Matrix3d::Zero();
  dv_db_g_ = Eigen::Matrix3d::Zero();
  dp_db_g_ = Eigen::Matrix3d::Zero();

  // the Jacobian of the increment (w/o biases)
  P_delta_ = Eigen::Matrix<double, 15, 15>::Zero();

  // derivatives of covariance matrix w.r.t. sigmas
  if (computeSigmaSensitivity_) {
    dPdsigma_.resize(4);
    for(size_t j=0; j<4; ++j) {
      dPdsigma_.at(j).setZero();
    }
  } else {
    dPdsigma_.clear();
  }

  bool hasStarted = false;
  int i = 0;
  Eigen::Matrix3d C = Delta_q_.toRotationMatrix();
  for (cgmli::ImuMeasurementDeque::const_iterator it = imuMeasurements_.begin();
      (it + 1) != imuMeasurements_.end(); ++it) {

    Eigen::Vector3d omega_S_0 = it->measurement.gyroscopes;
    Eigen::Vector3d acc_S_0 = it->measurement.accelerometers;
    Eigen::Vector3d omega_S_1 = (it + 1)->measurement.gyroscopes;
    Eigen::Vector3d acc_S_1 = (it + 1)->measurement.accelerometers;

    // time delta
    cgmli::Time nexttime;
    if ((it + 1) == imuMeasurements_.end()) {
      nexttime = t1_;
    } else
      nexttime = (it + 1)->timeStamp;
    double dt = (nexttime - time).toSec();

    if (end < nexttime) {
      double interval = (nexttime - it->timeStamp).toSec();
      nexttime = t1_;
      dt = (nexttime - time).toSec();
      const double r = dt / interval;
      omega_S_1 = ((1.0 - r) * omega_S_0 + r * omega_S_1).eval();
      acc_S_1 = ((1.0 - r) * acc_S_0 + r * acc_S_1).eval();
    }

    if (dt <= 0.0) {
      continue;
    }

    if (!hasStarted) {
      hasStarted = true;
      const double r = dt / (nexttime - it->timeStamp).toSec();
      omega_S_0 = (r * omega_S_0 + (1.0 - r) * omega_S_1).eval();
      acc_S_0 = (r * acc_S_0 + (1.0 - r) * acc_S_1).eval();
    }

    // ensure integrity
    double gyr_sat_mult = 1.0;
    double acc_sat_mult = 1.0;

    if (fabs(omega_S_0[0]) > imuParameters_.g_max
        || fabs(omega_S_0[1]) > imuParameters_.g_max
        || fabs(omega_S_0[2]) > imuParameters_.g_max
        || fabs(omega_S_1[0]) > imuParameters_.g_max
        || fabs(omega_S_1[1]) > imuParameters_.g_max
        || fabs(omega_S_1[2]) > imuParameters_.g_max) {
      gyr_sat_mult *= 100;
      LOG(WARNING)<< "gyr saturation";
    }

    if (fabs(acc_S_0[0]) > imuParameters_.a_max || fabs(acc_S_0[1]) > imuParameters_.a_max
        || fabs(acc_S_0[2]) > imuParameters_.a_max
        || fabs(acc_S_1[0]) > imuParameters_.a_max
        || fabs(acc_S_1[1]) > imuParameters_.a_max
        || fabs(acc_S_1[2]) > imuParameters_.a_max) {
      acc_sat_mult *= 100;
      LOG(WARNING)<< "acc saturation";
    }

    // actual propagation
    // orientation:
    Eigen::Quaterniond dq;
    const Eigen::Vector3d omega_S_true = (0.5 * (omega_S_0 + omega_S_1)
        - speedAndBiases.segment < 3 > (3));
    const double theta_half = omega_S_true.norm() * 0.5 * dt;
    const double sinc_theta_half = ode::sinc(theta_half);
    const double cos_theta_half = cos(theta_half);
    dq.vec() = sinc_theta_half * omega_S_true * 0.5 * dt;
    dq.w() = cos_theta_half;
    Eigen::Quaterniond Delta_q_1 = Delta_q_ * dq;
    // rotation matrix integral:
    const Eigen::Matrix3d C_1 = Delta_q_1.toRotationMatrix();
    const Eigen::Vector3d acc_S_true = (0.5 * (acc_S_0 + acc_S_1)
        - speedAndBiases.segment < 3 > (6));
    const Eigen::Matrix3d C_sum = C + C_1;
    const Eigen::Matrix3d C_integral_1 = C_integral_ + 0.5 * C_sum * dt;
    const Eigen::Vector3d acc_integral_1 = acc_integral_
        + 0.5 * C_sum * acc_S_true * dt;
    // rotation matrix double integral:
    C_doubleintegral_ += C_integral_ * dt + 0.25 * C_sum * dt * dt;
    acc_doubleintegral_ += acc_integral_ * dt
        + 0.25 * C_sum * acc_S_true * dt * dt;

    // Jacobian parts
    const Eigen::Matrix3d Jr_dt = cgmli::kinematics::rightJacobian(omega_S_true * dt) * dt;
    dalpha_db_g_ += C_1 * Jr_dt;
    const Eigen::Matrix3d cross_1 = dq.inverse().toRotationMatrix() * cross_ + Jr_dt;
    const Eigen::Matrix3d acc_S_x = cgmli::kinematics::crossMx(acc_S_true);
    const Eigen::Matrix3d acc_cross = C * acc_S_x * cross_ + C_1 * acc_S_x * cross_1;
    Eigen::Matrix3d dv_db_g_1 = dv_db_g_ + 0.5 * dt * acc_cross;
    dp_db_g_ += dt * dv_db_g_ + 0.25 * dt * dt * acc_cross;

    // covariance propagation
    Eigen::Matrix<double, 15, 15> F_delta =
        Eigen::Matrix<double, 15, 15>::Identity();
    // transform
    F_delta.block<3, 3>(0, 3) = -cgmli::kinematics::crossMx(
        acc_integral_ * dt + 0.25 * C_sum * acc_S_true * dt * dt);
    F_delta.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * dt;
    F_delta.block<3, 3>(0, 9) = dt * dv_db_g_ + 0.25 * dt * dt * acc_cross;
    F_delta.block<3, 3>(0, 12) = -C_integral_ * dt + 0.25 * C_sum * dt * dt;
    F_delta.block<3, 3>(3, 9) = -dt * C_1;
    F_delta.block<3, 3>(6, 3) = -cgmli::kinematics::crossMx(
        0.5 * C_sum * acc_S_true * dt);
    F_delta.block<3, 3>(6, 9) = 0.5 * dt * acc_cross;
    F_delta.block<3, 3>(6, 12) = -0.5 * C_sum * dt;

    if (computeSigmaSensitivity_ && dPdsigma_.size() == 4) {
      Eigen::Matrix<double,15,15> K0 = Eigen::Matrix<double,15,15>::Zero();
      Eigen::Matrix<double,15,15> K1 = Eigen::Matrix<double,15,15>::Zero();
      Eigen::Matrix<double,15,15> K2 = Eigen::Matrix<double,15,15>::Zero();
      Eigen::Matrix<double,15,15> K3 = Eigen::Matrix<double,15,15>::Zero();
      K0.block<3,3>(3,3) = gyr_sat_mult*dt * Eigen::Matrix3d::Identity();
      K1.block<3,3>(0,0) = 0.5 * dt*dt*dt * acc_sat_mult*acc_sat_mult*acc_sat_mult
          * Eigen::Matrix3d::Identity();
      K1.block<3,3>(6,6) = acc_sat_mult*dt* Eigen::Matrix3d::Identity();
      K2.block<3,3>(9,9) = dt * Eigen::Matrix3d::Identity();
      K3.block<3,3>(12,12) = dt * Eigen::Matrix3d::Identity();
      dPdsigma_.at(0) = F_delta*dPdsigma_.at(0)*F_delta.transpose() + K0;
      dPdsigma_.at(1) = F_delta*dPdsigma_.at(1)*F_delta.transpose() + K1;
      dPdsigma_.at(2) = F_delta*dPdsigma_.at(2)*F_delta.transpose() + K2;
      dPdsigma_.at(3) = F_delta*dPdsigma_.at(3)*F_delta.transpose() + K3;
    } else {
      P_delta_ = (F_delta * P_delta_ * F_delta.transpose()).eval();
      const double sg2 = imuParameters_.sigma_g_c * imuParameters_.sigma_g_c;
      const double sa2 = imuParameters_.sigma_a_c * imuParameters_.sigma_a_c;
      const double sgw2 = imuParameters_.sigma_gw_c * imuParameters_.sigma_gw_c;
      const double saw2 = imuParameters_.sigma_aw_c * imuParameters_.sigma_aw_c;
      const double q0 = 0.5 * dt * dt * dt * acc_sat_mult * acc_sat_mult * acc_sat_mult * sa2;
      const double q3 = gyr_sat_mult * dt * sg2;
      const double q6 = acc_sat_mult * dt * sa2;
      const double q9 = dt * sgw2;
      const double q12 = dt * saw2;
      for (int k = 0; k < 3; ++k) {
        P_delta_(k, k) += q0;
        P_delta_(3 + k, 3 + k) += q3;
        P_delta_(6 + k, 6 + k) += q6;
        P_delta_(9 + k, 9 + k) += q9;
        P_delta_(12 + k, 12 + k) += q12;
      }
    }

    // memory shift
    Delta_q_ = Delta_q_1;
    C = C_1;
    C_integral_ = C_integral_1;
    acc_integral_ = acc_integral_1;
    cross_ = cross_1;
    dv_db_g_ = dv_db_g_1;
    time = nexttime;

    ++i;

    if (nexttime == t1_)
      break;

  }

  // store the reference (linearisation) point
  speedAndBiases_ref_ = speedAndBiases;

  // get the weighting:
  // enforce symmetric
  if (computeSigmaSensitivity_ && dPdsigma_.size() == 4) {
    for(size_t j=0; j<4; ++j) {
      dPdsigma_.at(j) = 0.5 * dPdsigma_.at(j) + 0.5 * dPdsigma_.at(j).transpose().eval();
    }
    P_delta_ = dPdsigma_.at(0)*imuParameters_.sigma_g_c*imuParameters_.sigma_g_c;
    P_delta_ += dPdsigma_.at(1)*imuParameters_.sigma_a_c*imuParameters_.sigma_a_c;
    P_delta_ += dPdsigma_.at(2)*imuParameters_.sigma_gw_c*imuParameters_.sigma_gw_c;
    P_delta_ += dPdsigma_.at(3)*imuParameters_.sigma_aw_c*imuParameters_.sigma_aw_c;
  } else {
    P_delta_ = 0.5 * P_delta_ + 0.5 * P_delta_.transpose().eval();
  }

  // calculate inverse and sqrt
  PseudoInverse::symmSqrtU(P_delta_, squareRootInformation_);
  information_ = squareRootInformation_.transpose()*squareRootInformation_;

  return i;
}

void ImuError::syncFrom(const ImuError &other)
{
  imuParameters_ = other.imuParameters_; // The IMU parameters.
  imuMeasurements_ = other.imuMeasurements_; // The IMU measurements used. Must span t0_ - t1_.
  t0_ = other.t0_; // The start time (i.e. time of the first set of states).
  t1_ = other.t1_; // The end time (i.e. time of the sedond set of states).
  Delta_q_ = other.Delta_q_; // Intermediate result
  C_integral_ = other.C_integral_; // Intermediate result
  C_doubleintegral_ = other.C_doubleintegral_; // Intermediate result
  acc_integral_ = other.acc_integral_; // Intermediate result
  acc_doubleintegral_ = other.acc_doubleintegral_; // Intermediate result
  cross_ = other.cross_; // Intermediate result
  dalpha_db_g_ = other.dalpha_db_g_; // Intermediate result
  dv_db_g_ = other.dv_db_g_; // Intermediate result
  dp_db_g_ = other.dp_db_g_; // Intermediate result
  P_delta_ = other.P_delta_;
  speedAndBiases_ref_ = other.speedAndBiases_ref_;
  redo_ = other.redo_; // Keeps track of whether or not redoPreintegration() needs to be called.
  fixedLinearization_ = other.fixedLinearization_;
  redoCounter_ = other.redoCounter_; // Counts the number of preintegrations for statistics.
  information_ = other.information_; // The information matrix for this error term.
  squareRootInformation_ = other.squareRootInformation_; // The square root information matrix.
  computeSigmaSensitivity_ = other.computeSigmaSensitivity_;
  dPdsigma_ = other.dPdsigma_;
}

void ImuError::setImuParameters(const ImuParameters &imuParameters) {

  imuParameters_ = imuParameters;

  // adjust covariance/information etc.
  if(dPdsigma_.size() > 0) {
    P_delta_ = dPdsigma_.at(0)*imuParameters_.sigma_g_c*imuParameters_.sigma_g_c;
    P_delta_ += dPdsigma_.at(1)*imuParameters_.sigma_a_c*imuParameters_.sigma_a_c;
    P_delta_ += dPdsigma_.at(2)*imuParameters_.sigma_gw_c*imuParameters_.sigma_gw_c;
    P_delta_ += dPdsigma_.at(3)*imuParameters_.sigma_aw_c*imuParameters_.sigma_aw_c;

    // calculate inverse and sqrt
    PseudoInverse::symmSqrtU(P_delta_, squareRootInformation_);
    information_ = squareRootInformation_.transpose()*squareRootInformation_;
  }
}

std::shared_ptr<ImuErrorBase> ImuError::clone() const
{
  std::shared_ptr<ImuError> clone(new ImuError());
  //clone.
  clone->imuParameters_ = imuParameters_; // The IMU parameters.
  clone->imuMeasurements_ = imuMeasurements_; // The IMU measurements used. Must span t0_ - t1_.
  clone->t0_ = t0_; // The start time (i.e. time of the first set of states).
  clone->t1_ = t1_; // The end time (i.e. time of the sedond set of states).
  clone->Delta_q_ = Delta_q_; // Intermediate result
  clone->C_integral_ = C_integral_; // Intermediate result
  clone->C_doubleintegral_ = C_doubleintegral_; // Intermediate result
  clone->acc_integral_ = acc_integral_; // Intermediate result
  clone->acc_doubleintegral_ = acc_doubleintegral_; // Intermediate result
  clone->cross_ = cross_; // Intermediate result
  clone->dalpha_db_g_ = dalpha_db_g_; // Intermediate result
  clone->dv_db_g_ = dv_db_g_; // Intermediate result
  clone->dp_db_g_ = dp_db_g_; // Intermediate result
  clone->P_delta_ = P_delta_;
  clone->speedAndBiases_ref_ = speedAndBiases_ref_;
  clone->redo_ = redo_; // Keeps track of whether or not redoPreintegration() needs to be called.
  clone->fixedLinearization_ = fixedLinearization_;
  clone->redoCounter_ = redoCounter_; // Counts the number of preintegrations for statistics.
  clone->information_ = information_; // The information matrix for this error term.
  clone->squareRootInformation_ = squareRootInformation_; // The square root information matrix.
  clone->computeSigmaSensitivity_ = computeSigmaSensitivity_;
  clone->dPdsigma_ = dPdsigma_;
  return clone;
}

// Propagates pose, speeds and biases with given IMU measurements.
// 独立状态预测入口：用原始 IMU 将 T_WS 和世界速度/传感器偏置推进到目标时间，
// 可同时输出协方差和状态转移 Jacobian；它是传播，不是把 15 维因子残差反向用于更新。
int ImuError::propagation(const cgmli::ImuMeasurementDeque & imuMeasurements,
                          const cgmli::ImuParameters & imuParams,
                          cgmli::kinematics::Transformation& T_WS,
                          cgmli::SpeedAndBias & speedAndBiases,
                          const cgmli::Time & t_start,
                          const cgmli::Time & t_end, covariance_t* covariance,
                          jacobian_t* jacobian) {
  
  // now the propagation
  cgmli::Time time = t_start;
  cgmli::Time end = t_end;

  // sanity check:
  CGMLI_ASSERT_TRUE(Exception, imuMeasurements.front().timeStamp<=time,
                        imuMeasurements.front().timeStamp << " !<= " << time)
  if (!(imuMeasurements.back().timeStamp >= end))
    return -1;  // nothing to do...

  // initial condition
  Eigen::Vector3d r_0 = T_WS.r();
  Eigen::Quaterniond q_WS_0 = T_WS.q();
  Eigen::Matrix3d C_WS_0 = T_WS.C();

  // increments (initialise with identity)
  Eigen::Quaterniond Delta_q(1,0,0,0);
  Eigen::Matrix3d C_integral = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d C_doubleintegral = Eigen::Matrix3d::Zero();
  Eigen::Vector3d acc_integral = Eigen::Vector3d::Zero();
  Eigen::Vector3d acc_doubleintegral = Eigen::Vector3d::Zero();

  // cross matrix accumulatrion
  Eigen::Matrix3d cross = Eigen::Matrix3d::Zero();

  // sub-Jacobians
  Eigen::Matrix3d dalpha_db_g = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dv_db_g = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_db_g = Eigen::Matrix3d::Zero();

  // the Jacobian of the increment (w/o biases)
  Eigen::Matrix<double,15,15> P_delta = Eigen::Matrix<double,15,15>::Zero();

  double Delta_t = 0;
  bool hasStarted = false;
  int i = 0;
  const bool needCovOrJac = (covariance != nullptr || jacobian != nullptr);
  Eigen::Matrix3d C = Delta_q.toRotationMatrix();
  for (cgmli::ImuMeasurementDeque::const_iterator it = imuMeasurements.begin();
        (it + 1) != imuMeasurements.end(); ++it) {

    Eigen::Vector3d omega_S_0 = it->measurement.gyroscopes;
    Eigen::Vector3d acc_S_0 = it->measurement.accelerometers;
    Eigen::Vector3d omega_S_1 = (it + 1)->measurement.gyroscopes;
    Eigen::Vector3d acc_S_1 = (it + 1)->measurement.accelerometers;

    // time delta
    cgmli::Time nexttime;
    if ((it + 1) == imuMeasurements.end()) {
      nexttime = t_end;
    } else
      nexttime = (it + 1)->timeStamp;
    double dt = (nexttime - time).toSec();


    if (end < nexttime) {
      double interval = (nexttime - it->timeStamp).toSec();
      nexttime = t_end;
      dt = (nexttime - time).toSec();
      const double r = dt / interval;
      omega_S_1 = ((1.0 - r) * omega_S_0 + r * omega_S_1).eval();
      acc_S_1 = ((1.0 - r) * acc_S_0 + r * acc_S_1).eval();
    }

    if (dt <= 0.0) {
      continue;
    }
    Delta_t += dt;

    if (!hasStarted) {
      hasStarted = true;
      const double r = dt / (nexttime - it->timeStamp).toSec();
      omega_S_0 = (r * omega_S_0 + (1.0 - r) * omega_S_1).eval();
      acc_S_0 = (r * acc_S_0 + (1.0 - r) * acc_S_1).eval();
    }

    // ensure integrity
    double sigma_g_c = imuParams.sigma_g_c;
    double sigma_a_c = imuParams.sigma_a_c;

    if (fabs(omega_S_0[0]) > imuParams.g_max
        || fabs(omega_S_0[1]) > imuParams.g_max
        || fabs(omega_S_0[2]) > imuParams.g_max
        || fabs(omega_S_1[0]) > imuParams.g_max
        || fabs(omega_S_1[1]) > imuParams.g_max
        || fabs(omega_S_1[2]) > imuParams.g_max) {
      sigma_g_c *= 100;
      LOG(WARNING) << "gyr saturation";
    }

    if (fabs(acc_S_0[0]) > imuParams.a_max || fabs(acc_S_0[1]) > imuParams.a_max
        || fabs(acc_S_0[2]) > imuParams.a_max
        || fabs(acc_S_1[0]) > imuParams.a_max
        || fabs(acc_S_1[1]) > imuParams.a_max
        || fabs(acc_S_1[2]) > imuParams.a_max) {
      sigma_a_c *= 100;
      LOG(WARNING) << "acc saturation";
    }

    // actual propagation
    // orientation:
    Eigen::Quaterniond dq;
    const Eigen::Vector3d omega_S_true = (0.5*(omega_S_0+omega_S_1) - speedAndBiases.segment<3>(3));
    const double theta_half = omega_S_true.norm() * 0.5 * dt;
    const double sinc_theta_half = ode::sinc(theta_half);
    const double cos_theta_half = cos(theta_half);
    dq.vec() = sinc_theta_half * omega_S_true * 0.5 * dt;
    dq.w() = cos_theta_half;
    Eigen::Quaterniond Delta_q_1 = Delta_q * dq;
    // rotation matrix integral:
    const Eigen::Matrix3d C_1 = Delta_q_1.toRotationMatrix();
    const Eigen::Vector3d acc_S_true = (0.5*(acc_S_0+acc_S_1) - speedAndBiases.segment<3>(6));
    const Eigen::Matrix3d C_sum = C + C_1;
    const Eigen::Vector3d acc_integral_1 = acc_integral + 0.5*C_sum*acc_S_true*dt;
    acc_doubleintegral += acc_integral*dt + 0.25*C_sum*acc_S_true*dt*dt;

    if (needCovOrJac) {
      const Eigen::Matrix3d C_integral_1 = C_integral + 0.5*C_sum*dt;
      C_doubleintegral += C_integral*dt + 0.25*C_sum*dt*dt;

      // Jacobian parts
      dalpha_db_g += dt*C_1;
      const Eigen::Matrix3d cross_1 = dq.inverse().toRotationMatrix()*cross +
          cgmli::kinematics::rightJacobian(omega_S_true*dt)*dt;
      const Eigen::Matrix3d acc_S_x = cgmli::kinematics::crossMx(acc_S_true);
      const Eigen::Matrix3d acc_cross = C*acc_S_x*cross + C_1*acc_S_x*cross_1;
      Eigen::Matrix3d dv_db_g_1 = dv_db_g + 0.5*dt*acc_cross;
      dp_db_g += dt*dv_db_g + 0.25*dt*dt*acc_cross;

      // covariance propagation
      if (covariance) {
        Eigen::Matrix<double,15,15> F_delta = Eigen::Matrix<double,15,15>::Identity();
        // transform
        F_delta.block<3,3>(0,3) = -cgmli::kinematics::crossMx(
              acc_integral*dt + 0.25*C_sum*acc_S_true*dt*dt);
        F_delta.block<3,3>(0,6) = Eigen::Matrix3d::Identity()*dt;
        F_delta.block<3,3>(0,9) = dt*dv_db_g + 0.25*dt*dt*acc_cross;
        F_delta.block<3,3>(0,12) = -C_integral*dt + 0.25*C_sum*dt*dt;
        F_delta.block<3,3>(3,9) = -dt*C_1;
        F_delta.block<3,3>(6,3) = -cgmli::kinematics::crossMx(0.5*C_sum*acc_S_true*dt);
        F_delta.block<3,3>(6,9) = 0.5*dt*acc_cross;
        F_delta.block<3,3>(6,12) = -0.5*C_sum*dt;

        P_delta = (F_delta*P_delta*F_delta.transpose()).eval();
        // add noise. Note that transformations with rotation matrices can be ignored, since the noise
        // is isotropic.
        const double sigma2_dalpha = dt * sigma_g_c * sigma_g_c;
        P_delta(3,3) += sigma2_dalpha;
        P_delta(4,4) += sigma2_dalpha;
        P_delta(5,5) += sigma2_dalpha;
        const double sigma2_v = dt * sigma_a_c * imuParams.sigma_a_c;
        P_delta(6,6) += sigma2_v;
        P_delta(7,7) += sigma2_v;
        P_delta(8,8) += sigma2_v;
        const double sigma2_p = 0.5*dt*dt*sigma2_v;
        P_delta(0,0) += sigma2_p;
        P_delta(1,1) += sigma2_p;
        P_delta(2,2) += sigma2_p;
        const double sigma2_b_g = dt * imuParams.sigma_gw_c * imuParams.sigma_gw_c;
        P_delta(9,9)   += sigma2_b_g;
        P_delta(10,10) += sigma2_b_g;
        P_delta(11,11) += sigma2_b_g;
        const double sigma2_b_a = dt * imuParams.sigma_aw_c * imuParams.sigma_aw_c;
        P_delta(12,12) += sigma2_b_a;
        P_delta(13,13) += sigma2_b_a;
        P_delta(14,14) += sigma2_b_a;
      }
      C_integral = C_integral_1;
      cross = cross_1;
      dv_db_g = dv_db_g_1;
    }

    // memory shift
    Delta_q = Delta_q_1;
    C = C_1;
    acc_integral = acc_integral_1;
    time = nexttime;

    ++i;

    if (nexttime == t_end)
      break;

  }

  // actual propagation output:
  const Eigen::Vector3d g_W = imuParams.g * Eigen::Vector3d(0, 0, 6371009).normalized();
  T_WS.set(r_0+speedAndBiases.head<3>()*Delta_t
             + C_WS_0*(acc_doubleintegral/*-C_doubleintegral*speedAndBiases.segment<3>(6)*/)
             - 0.5*g_W*Delta_t*Delta_t,
             q_WS_0*Delta_q);
  speedAndBiases.head<3>() += C_WS_0*(acc_integral/*-C_integral*speedAndBiases.segment<3>(6)*/)
      -g_W*Delta_t;

  // assign Jacobian, if requested
  if (jacobian) {
    Eigen::Matrix<double,15,15> & F = *jacobian;
    F.setIdentity(); // holds for all states, including d/dalpha, d/db_g, d/db_a
    F.block<3,3>(0,3) = -cgmli::kinematics::crossMx(C_WS_0*acc_doubleintegral);
    F.block<3,3>(0,6) = Eigen::Matrix3d::Identity()*Delta_t;
    F.block<3,3>(0,9) = C_WS_0*dp_db_g;
    F.block<3,3>(0,12) = -C_WS_0*C_doubleintegral;
    F.block<3,3>(3,9) = -C_WS_0*dalpha_db_g;
    F.block<3,3>(6,3) = -cgmli::kinematics::crossMx(C_WS_0*acc_integral);
    F.block<3,3>(6,9) = C_WS_0*dv_db_g;
    F.block<3,3>(6,12) = -C_WS_0*C_integral;
  }

  // overall covariance, if requested
  if (covariance) {
    Eigen::Matrix<double,15,15> & P = *covariance;
    // transform from local increments to actual states
    Eigen::Matrix<double,15,15> T = Eigen::Matrix<double,15,15>::Identity();
    T.topLeftCorner<3,3>() = C_WS_0;
    T.block<3,3>(3,3) = C_WS_0;
    T.block<3,3>(6,6) = C_WS_0;
    P = T * P_delta * T.transpose();
  }
  return i;
}

bool ImuError::initPose(const ImuMeasurementDeque &imuMeasurements,
                        kinematics::Transformation &T_WS,
                        const ImuStationarityOptions& options,
                        ImuStationarityStatistics* statistics) {
  ImuStationarityStatistics s;
  const auto fail=[&](const char* reason) {
    s.reason=reason; if(statistics) *statistics=s; return false;
  };
  const auto positive=[](double value) { return std::isfinite(value) && value>0; };
  if(options.minimumSamples<2 || !positive(options.minimumDuration) || !positive(options.maximumSampleGap)
      || !positive(options.maximumAccelStd) || !positive(options.maximumGyroStd)
      || !positive(options.maximumMeanAngularSpeed) || !positive(options.gravity)
      || !positive(options.subwindowDuration) || !positive(options.subwindowStep)
      || options.subwindowDuration>options.minimumDuration || options.subwindowStep>options.subwindowDuration
      || !positive(options.maximumSubwindowAccelMeanDifference) || !positive(options.maximumSubwindowGyroMeanDifference)
      || !positive(options.maximumGravityError) || !options.accelBias.allFinite() || !options.gyroBiasPrior.allFinite())
    return fail("invalid stationarity thresholds");
  if(imuMeasurements.size()<options.minimumSamples) return fail("insufficient stationary IMU samples");
  Eigen::Matrix3d accelScatter=Eigen::Matrix3d::Zero(),gyroScatter=Eigen::Matrix3d::Zero();
  for(size_t i=0;i<imuMeasurements.size();++i) {
    const auto& m=imuMeasurements[i];
    if(!m.measurement.accelerometers.allFinite() || !m.measurement.gyroscopes.allFinite())
      return fail("non-finite startup IMU measurement");
    if(i) {
      if(m.timeStamp<=imuMeasurements[i-1].timeStamp) return fail("non-increasing startup IMU timestamps");
      if((m.timeStamp-imuMeasurements[i-1].timeStamp).toSec()>options.maximumSampleGap+1e-9)
        return fail("startup IMU sample gap");
    }
    // Vector Welford accumulation avoids subtracting two large second moments.
    ++s.samples;
    const Eigen::Vector3d da=m.measurement.accelerometers-s.meanAccel,dg=m.measurement.gyroscopes-s.meanGyro;
    s.meanAccel+=da/double(s.samples); s.meanGyro+=dg/double(s.samples);
    accelScatter.noalias()+=da*(m.measurement.accelerometers-s.meanAccel).transpose();
    gyroScatter.noalias()+=dg*(m.measurement.gyroscopes-s.meanGyro).transpose();
  }
  s.duration=(imuMeasurements.back().timeStamp-imuMeasurements.front().timeStamp).toSec();
  if(s.duration+1e-9<options.minimumDuration) return fail("insufficient stationary IMU duration");
  s.accelCovariance=(0.5/double(s.samples-1))*(accelScatter+accelScatter.transpose());
  s.gyroCovariance=(0.5/double(s.samples-1))*(gyroScatter+gyroScatter.transpose());
  if(!s.accelCovariance.allFinite() || !s.gyroCovariance.allFinite()) return fail("non-finite startup covariance");
  s.accelStd=std::sqrt(std::max(0.0,s.accelCovariance.trace()));
  s.gyroStd=std::sqrt(std::max(0.0,s.gyroCovariance.trace()));
  const Eigen::Vector3d acc_S=s.meanAccel-options.accelBias;
  s.meanAngularSpeed=(s.meanGyro-options.gyroBiasPrior).norm();
  s.gravityError=std::abs(acc_S.norm()-options.gravity);
  if(!std::isfinite(s.gravityError) || acc_S.norm()<1e-6) return fail("invalid startup gravity vector");
  if(s.accelStd>options.maximumAccelStd) return fail("accelerometer covariance exceeds stationary limit");
  if(s.gyroStd>options.maximumGyroStd) return fail("gyroscope covariance exceeds stationary limit");
  // Covariance alone cannot reject a constant turn or constant specific force.
  if(s.meanAngularSpeed>options.maximumMeanAngularSpeed) return fail("mean angular speed exceeds stationary limit");
  if(s.gravityError>options.maximumGravityError) return fail("mean acceleration inconsistent with gravity");
  // A whole-window mean/covariance can hide a short burst or two slowly moving
  // segments whose means cancel. Cover both ends with overlapping local windows
  // and compare every pair of means, including nonadjacent windows (slow drift).
  std::vector<Eigen::Vector3d> accelMeans,gyroMeans;
  const double finalStart=s.duration-options.subwindowDuration;
  for(double start=0;;start=std::min(start+options.subwindowStep,finalStart)) {
    Eigen::Vector3d accelMean=Eigen::Vector3d::Zero(),gyroMean=Eigen::Vector3d::Zero();
    Eigen::Matrix3d accelM2=Eigen::Matrix3d::Zero(),gyroM2=Eigen::Matrix3d::Zero();
    size_t count=0;double first=0,last=0;
    for(const auto& m:imuMeasurements) {
      const double t=(m.timeStamp-imuMeasurements.front().timeStamp).toSec();
      if(t+1e-9<start || t>start+options.subwindowDuration+1e-9) continue;
      if(!count)first=t;last=t;++count;
      const Eigen::Vector3d da=m.measurement.accelerometers-accelMean,dg=m.measurement.gyroscopes-gyroMean;
      accelMean+=da/double(count);gyroMean+=dg/double(count);
      accelM2.noalias()+=da*(m.measurement.accelerometers-accelMean).transpose();
      gyroM2.noalias()+=dg*(m.measurement.gyroscopes-gyroMean).transpose();
    }
    if(count<2 || first-start>options.maximumSampleGap+1e-9
        || start+options.subwindowDuration-last>options.maximumSampleGap+1e-9)
      return fail("insufficient IMU coverage in stationary subwindow");
    ++s.subwindows;
    const double accelStd=std::sqrt(std::max(0.0,accelM2.trace()/double(count-1)));
    const double gyroStd=std::sqrt(std::max(0.0,gyroM2.trace()/double(count-1)));
    s.maxSubwindowAccelStd=std::max(s.maxSubwindowAccelStd,accelStd);
    s.maxSubwindowGyroStd=std::max(s.maxSubwindowGyroStd,gyroStd);
    if(accelStd>options.maximumAccelStd) return fail("accelerometer covariance exceeds stationary subwindow limit");
    if(gyroStd>options.maximumGyroStd) return fail("gyroscope covariance exceeds stationary subwindow limit");
    if((gyroMean-options.gyroBiasPrior).norm()>options.maximumMeanAngularSpeed)
      return fail("mean angular speed exceeds stationary subwindow limit");
    if(std::abs((accelMean-options.accelBias).norm()-options.gravity)>options.maximumGravityError)
      return fail("mean acceleration inconsistent with gravity in subwindow");
    for(size_t i=0;i<accelMeans.size();++i) {
      s.maxSubwindowAccelMeanDifference=std::max(s.maxSubwindowAccelMeanDifference,(accelMean-accelMeans[i]).norm());
      s.maxSubwindowGyroMeanDifference=std::max(s.maxSubwindowGyroMeanDifference,(gyroMean-gyroMeans[i]).norm());
    }
    if(s.maxSubwindowAccelMeanDifference>options.maximumSubwindowAccelMeanDifference)
      return fail("accelerometer means inconsistent between stationary subwindows");
    if(s.maxSubwindowGyroMeanDifference>options.maximumSubwindowGyroMeanDifference)
      return fail("gyroscope means inconsistent between stationary subwindows");
    accelMeans.push_back(accelMean);gyroMeans.push_back(gyroMean);
    if(start>=finalStart-1e-9)break;
  }
  // FromTwoVectors handles both parallel and antiparallel gravity directions.
  const Eigen::Quaterniond rotation=Eigen::Quaterniond::FromTwoVectors(acc_S, Eigen::Vector3d::UnitZ());
  if(!rotation.coeffs().allFinite()) return fail("gravity alignment failed");
  T_WS.set(Eigen::Vector3d::Zero(), rotation.normalized());
  s.reason="stationary"; if(statistics) *statistics=s;
  return true;
}

// This evaluates the error term and additionally computes the Jacobians.
bool ImuError::Evaluate(double const* const * parameters, double* residuals,
                        double** jacobians) const {
  return EvaluateWithMinimalJacobians(parameters, residuals, jacobians, nullptr);
}

// This evaluates the error term and additionally computes
// the Jacobians in the minimal internal representation.
bool ImuError::EvaluateWithMinimalJacobians(double const* const * parameters,
                                            double* residuals,
                                            double** jacobians,
                                            double** jacobiansMinimal) const {
  return EvaluateWithGravityVector(parameters,residuals,jacobians,jacobiansMinimal,
                                  Eigen::Vector3d(0,0,imuParameters_.g),nullptr);
}

// 残差评估先读取两端传感器姿态/速度偏置，再相对参考偏置修正缓存积分量。
// 重力向量是 W 中的约定向量，位置与速度项分别含 -0.5*g*dt²、-g*dt；勿额外按直觉翻转符号。
bool ImuError::EvaluateWithGravityVector(double const* const* parameters,double* residuals,
                                        double** jacobians,double** jacobiansMinimal,
                                        const Eigen::Vector3d& gravityVector,double* gravityJacobian) const {
  if(!gravityVector.allFinite()) return false;
  bool success = true;

  Eigen::Map<Eigen::Matrix<double, 15, 1> > weighted_error(residuals);

  // get poses
  const cgmli::kinematics::Transformation T_WS_0(
      Eigen::Vector3d(parameters[0][0], parameters[0][1], parameters[0][2]),
      Eigen::Quaterniond(
        parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]).normalized());

  const cgmli::kinematics::Transformation T_WS_1(
      Eigen::Vector3d(parameters[2][0], parameters[2][1], parameters[2][2]),
      Eigen::Quaterniond(
        parameters[2][6], parameters[2][3], parameters[2][4], parameters[2][5]).normalized());

  // get speed and bias
  cgmli::SpeedAndBias speedAndBiases_0;
  cgmli::SpeedAndBias speedAndBiases_1;
  for (int i = 0; i < 9; ++i) {
    speedAndBiases_0[i] = parameters[1][i];
    speedAndBiases_1[i] = parameters[3][i];
  }

  // this will NOT be changed:
  const Eigen::Matrix3d C_WS_0 = T_WS_0.C();
  const Eigen::Matrix3d C_S0_W = C_WS_0.transpose();

  const double Delta_t = (t1_ - t0_).toSec();
  Eigen::Matrix<double, 6, 1> Delta_b;
  std::unique_lock<std::mutex> lock(preintegrationMutex_, std::defer_lock);
  if (!fixedLinearization_) {
    lock.lock();
    Delta_b = speedAndBiases_0.tail<6>() - speedAndBiases_ref_.tail<6>();
    redo_ = redo_ || (Delta_b.head<3>().norm() > 0.0003);
    if (!fixedLinearization_ && ((redo_ && ((imuMeasurements_.size() < 50) || redoPropagationAlways)) || redoCounter_==0)) {
      const int steps = redoPreintegration(T_WS_0, speedAndBiases_0);
      if(steps<=0) {
        for(const auto & m : imuMeasurements_)
          std::cout << m.timeStamp << std::endl;
      }
      CGMLI_ASSERT_TRUE_DBG(Exception,
                            steps > 0,
                            "IMU error term computation failed: 0 steps integrated: "
                              << imuMeasurements_.front().timeStamp << " - "
                              << imuMeasurements_.back().timeStamp << " , "
                              << imuMeasurements_.size())
      if (steps <= 0) {
        // hack it away
        LOG(WARNING) << "IMU error term computation failed: 0 steps integrated -- disable.";
        return false;
      }

      redoCounter_++;
      Delta_b.setZero();
      redo_ = false;
    }
  } else {
    Delta_b = speedAndBiases_0.tail<6>() - speedAndBiases_ref_.tail<6>();
  }

  // actual propagation output:
  {
    const Eigen::Vector3d g_W = gravityVector;
    const Eigen::Vector3d delta_p_est_W =
        T_WS_0.r() - T_WS_1.r() + speedAndBiases_0.head<3>()*Delta_t - 0.5*g_W*Delta_t*Delta_t;
    const Eigen::Vector3d delta_v_est_W =
        speedAndBiases_0.head<3>() - speedAndBiases_1.head<3>() - g_W*Delta_t;
    const Eigen::Quaterniond Dq =
        cgmli::kinematics::deltaQ(-dalpha_db_g_*Delta_b.head<3>())*Delta_q_;

    // the overall error vector
    // 未白化物理误差按 [位置,旋转,速度,bg,ba] 排列；位置/速度转回起始 S0 系与预积分比较。
    // 旋转采用 2*四元数向量部的局部误差，偏置项为起点减终点；后续统一左乘平方根信息。
    Eigen::Matrix<double, 15, 1> error;
    error.segment<3>(0) =  C_S0_W * delta_p_est_W + acc_doubleintegral_
        + dp_db_g_*Delta_b.head<3>() - C_doubleintegral_*Delta_b.tail<3>();
    error.segment<3>(3) = 2*(Dq*(T_WS_1.q().inverse()*T_WS_0.q())).vec();
    error.segment<3>(6) = C_S0_W * delta_v_est_W + acc_integral_
        + dv_db_g_*Delta_b.head<3>() - C_integral_*Delta_b.tail<3>();
    error.tail<6>() = speedAndBiases_0.tail<6>() - speedAndBiases_1.tail<6>();
    if (!success) {
      error.setZero(); // disable
    }

    // error weighting
    // 统一白化整个 15 维误差，保留位置、姿态、速度和偏置之间的相关性；
    // 后续每个 Jacobian 同乘相同矩阵，因此 NIS 与正规方程使用一致统计尺度。
    weighted_error = squareRootInformation_ * error;

    // 重力导数先在物理位置/速度误差中按 dt²/2 与 dt 建立，再由同一平方根信息白化。
    // BodyImuFactor 若输入单位方向，还会补乘固定重力模长的链式导数。
    if(gravityJacobian) {
      Eigen::Map<Eigen::Matrix<double,15,3,Eigen::RowMajor>> J(gravityJacobian);
      J.noalias() = (-0.5*Delta_t*Delta_t) * (squareRootInformation_.leftCols<3>() * C_S0_W)
          - Delta_t * (squareRootInformation_.middleCols<3>(6) * C_S0_W);
      if(!success) J.setZero();
    }

    if (!jacobians) return true;

    // get the Jacobians
    if (jacobians[0] != nullptr || jacobians[1] != nullptr) {
      Eigen::Matrix<double,15,15> F0 = Eigen::Matrix<double,15,15>::Identity();
      F0.block<3,3>(0,0) = C_S0_W;
      F0.block<3,3>(0,3) = C_S0_W * cgmli::kinematics::crossMx(delta_p_est_W);
      F0.block<3,3>(0,6) = C_S0_W * Delta_t;
      F0.block<3,3>(0,9) = dp_db_g_;
      F0.block<3,3>(0,12) = -C_doubleintegral_;
      F0.block<3,3>(3,3) = (cgmli::kinematics::plus(Dq*T_WS_1.q().inverse()) *
          cgmli::kinematics::oplus(T_WS_0.q())).topLeftCorner<3,3>();
      F0.block<3,3>(3,9)=finiteGyroBiasJacobian(Delta_b.head<3>(),dalpha_db_g_,
          Delta_q_*T_WS_1.q().inverse()*T_WS_0.q());
      F0.block<3,3>(6,3) = C_S0_W * cgmli::kinematics::crossMx(delta_v_est_W);
      F0.block<3,3>(6,6) = C_S0_W;
      F0.block<3,3>(6,9) = dv_db_g_;
      F0.block<3,3>(6,12) = -C_integral_;

      if (jacobians[0] != nullptr) {
        Eigen::Matrix<double, 15, 6> J0_minimal;
        J0_minimal.noalias() = squareRootInformation_.leftCols<9>() * F0.topLeftCorner<9, 6>();
        Eigen::Matrix<double, 6, 7, Eigen::RowMajor> J_lift;
        PoseManifold::minusJacobian(parameters[0], J_lift.data());
        Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor> > J0(jacobians[0]);
        J0.noalias() = J0_minimal * J_lift;
        if (jacobiansMinimal != nullptr && jacobiansMinimal[0] != nullptr) {
          Eigen::Map<Eigen::Matrix<double, 15, 6, Eigen::RowMajor> > J0_minimal_mapped(jacobiansMinimal[0]);
          J0_minimal_mapped = J0_minimal;
          if (!success) J0_minimal_mapped.setZero();
        }
      }
      if (jacobians[1] != nullptr) {
        Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor> > J1(jacobians[1]);
        J1.noalias() = squareRootInformation_ * F0.block<15, 9>(0, 6);
        if (jacobiansMinimal != nullptr && jacobiansMinimal[1] != nullptr) {
          Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor> > J1_minimal_mapped(jacobiansMinimal[1]);
          J1_minimal_mapped = J1;
          if (!success) J1_minimal_mapped.setZero();
        }
      }
    }
    if (jacobians[2] != nullptr) {
      Eigen::Matrix<double, 6, 6> F1_top = Eigen::Matrix<double, 6, 6>::Zero();
      F1_top.topLeftCorner<3, 3>() = -C_S0_W;
      F1_top.bottomRightCorner<3, 3>() = -(cgmli::kinematics::plus(Dq) *
          cgmli::kinematics::oplus(T_WS_0.q()) *
          cgmli::kinematics::plus(T_WS_1.q().inverse())).topLeftCorner<3,3>();
      Eigen::Matrix<double, 15, 6> J2_minimal;
      J2_minimal.noalias() = squareRootInformation_.leftCols<6>() * F1_top;
      Eigen::Matrix<double, 6, 7, Eigen::RowMajor> J_lift;
      PoseManifold::minusJacobian(parameters[2], J_lift.data());
      Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor> > J2(jacobians[2]);
      J2.noalias() = J2_minimal * J_lift;
      if (jacobiansMinimal != nullptr && jacobiansMinimal[2] != nullptr) {
        Eigen::Map<Eigen::Matrix<double, 15, 6, Eigen::RowMajor> > J2_minimal_mapped(jacobiansMinimal[2]);
        J2_minimal_mapped = J2_minimal;
        if (!success) J2_minimal_mapped.setZero();
      }
    }
    if (jacobians[3] != nullptr) {
      Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor> > J3(jacobians[3]);
      J3.leftCols<3>().noalias() = -squareRootInformation_.middleCols<3>(6) * C_S0_W;
      J3.rightCols<6>() = -squareRootInformation_.rightCols<6>();
      if (jacobiansMinimal != nullptr && jacobiansMinimal[3] != nullptr) {
        Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor> > J3_minimal_mapped(jacobiansMinimal[3]);
        J3_minimal_mapped = J3;
        if (!success) J3_minimal_mapped.setZero();
      }
    }
  }
  return true;
}

bool ImuError::EvaluateWithSigmaGradientAndHessian(const double * const *parameters, double *cost,
                                                   double *gradient, double *hessian) const
{
  if (dPdsigma_.size() != 4) {
    std::lock_guard<std::mutex> lock(preintegrationMutex_);
    if (dPdsigma_.size() != 4) {
      computeSigmaSensitivity_ = true;
      redoPreintegration(cgmli::kinematics::Transformation(), speedAndBiases_ref_);
    }
  }
  // obtain residuals
  // get poses
  const cgmli::kinematics::Transformation T_WS_0(
        Eigen::Vector3d(parameters[0][0], parameters[0][1], parameters[0][2]),
      Eigen::Quaterniond(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]));

  const cgmli::kinematics::Transformation T_WS_1(
      Eigen::Vector3d(parameters[2][0], parameters[2][1], parameters[2][2]),
      Eigen::Quaterniond(parameters[2][6], parameters[2][3], parameters[2][4], parameters[2][5]));

  // get speed and bias
  cgmli::SpeedAndBias speedAndBiases_0;
  cgmli::SpeedAndBias speedAndBiases_1;
  for (int i = 0; i < 9; ++i) {
    speedAndBiases_0[i] = parameters[1][i];
    speedAndBiases_1[i] = parameters[3][i];
  }

  // this will NOT be changed:
  const Eigen::Matrix3d C_WS_0 = T_WS_0.C();
  const Eigen::Matrix3d C_S0_W = C_WS_0.transpose();

  // call the propagation
  const double Delta_t = (t1_ - t0_).toSec();
  Eigen::Matrix<double, 6, 1> Delta_b;
  // ensure unique access
  {
    std::lock_guard<std::mutex> lock(preintegrationMutex_);
    Delta_b = speedAndBiases_0.tail<6>()
          - speedAndBiases_ref_.tail<6>();
  }

  // actual propagation output:
  Eigen::Matrix<double, 15, 1> error;
  {
    std::lock_guard<std::mutex> lock(preintegrationMutex_);
    // the above is a bit stupid, but shared read-locks only come in C++14
    const Eigen::Vector3d g_W = imuParameters_.g * Eigen::Vector3d(0, 0, 6371009).normalized();

    // assign Jacobian w.r.t. x0
    Eigen::Matrix<double,15,15> F0 =
        Eigen::Matrix<double,15,15>::Identity(); // holds for d/db_g, d/db_a
    const Eigen::Vector3d delta_p_est_W =
        T_WS_0.r() - T_WS_1.r() + speedAndBiases_0.head<3>()*Delta_t - 0.5*g_W*Delta_t*Delta_t;
    const Eigen::Vector3d delta_v_est_W =
        speedAndBiases_0.head<3>() - speedAndBiases_1.head<3>() - g_W*Delta_t;
    const Eigen::Quaterniond Dq =
        cgmli::kinematics::deltaQ(-dalpha_db_g_*Delta_b.head<3>())*Delta_q_;
    F0.block<3,3>(0,0) = C_S0_W;
    F0.block<3,3>(0,3) = C_S0_W * cgmli::kinematics::crossMx(delta_p_est_W);
    F0.block<3,3>(0,6) = C_S0_W * Eigen::Matrix3d::Identity()*Delta_t;
    F0.block<3,3>(0,9) = dp_db_g_;
    F0.block<3,3>(0,12) = -C_doubleintegral_;
    F0.block<3,3>(3,3) = (cgmli::kinematics::plus(Dq*T_WS_1.q().inverse()) *
        cgmli::kinematics::oplus(T_WS_0.q())).topLeftCorner<3,3>();
    F0.block<3,3>(3,9)=finiteGyroBiasJacobian(Delta_b.head<3>(),dalpha_db_g_,
        Delta_q_*T_WS_1.q().inverse()*T_WS_0.q());
    F0.block<3,3>(6,3) = C_S0_W * cgmli::kinematics::crossMx(delta_v_est_W);
    F0.block<3,3>(6,6) = C_S0_W;
    F0.block<3,3>(6,9) = dv_db_g_;
    F0.block<3,3>(6,12) = -C_integral_;

    // assign Jacobian w.r.t. x1
    Eigen::Matrix<double,15,15> F1 =
        -Eigen::Matrix<double,15,15>::Identity(); // holds for the biases
    F1.block<3,3>(0,0) = -C_S0_W;
    F1.block<3,3>(3,3) = -(cgmli::kinematics::plus(Dq) *
        cgmli::kinematics::oplus(T_WS_0.q()) *
        cgmli::kinematics::plus(T_WS_1.q().inverse())).topLeftCorner<3,3>();
    F1.block<3,3>(6,6) = -C_S0_W;

    // the overall error vector
    error.segment<3>(0) =  C_S0_W * delta_p_est_W + acc_doubleintegral_
        + F0.block<3,6>(0,9)*Delta_b;
    error.segment<3>(3) = 2*(Dq*(T_WS_1.q().inverse()*T_WS_0.q())).vec();
    error.segment<3>(6) = C_S0_W * delta_v_est_W + acc_integral_ + F0.block<3,6>(6,9)*Delta_b;
    error.tail<6>() = speedAndBiases_0.tail<6>() - speedAndBiases_1.tail<6>();
  }

  // evaluate cost
  *cost = 0.5*(error.transpose()*information_*error + log(P_delta_.determinant()));

  // evaluate gradient and Hessian
  // sigma = [sigma_g_c, sigma_a_c, sigma_gw_c, sigma_aw_c]
  // sigma_g_c: gyro noise density [rad/s/sqrt(Hz)]
  // sigma_a_c: accelerometer noise density [m/s^2/sqrt(Hz)]
  // sigma_gw_c: gyro drift noise density [rad/s^s/sqrt(Hz)]
  // sigma_aw_c: accelerometer drift noise density [m/s^2/sqrt(Hz)]
  Eigen::Map<Eigen::Matrix<double, 4, 1>> gradientVec(gradient);
  Eigen::Map<Eigen::Matrix<double, 4, 4>> hessianMat(hessian);
  for(size_t j = 0; j<4; ++j) {

    Eigen::Matrix<double, 15, 1> inf_e = information_*error;
    //Eigen::Matrix<double, 15, 15> Z = information_*dPdsigma_.at(j)*information_;
    Eigen::Matrix<double, 15, 15> Y = information_*dPdsigma_.at(j);
    gradientVec[int(j)] = 0.5*(-inf_e.transpose()*dPdsigma_.at(j)*inf_e + Y.trace());
    // evaluate Hessian
    // diagonal first: dcost/dsigma_j^2
    //Eigen::Matrix<double, 15, 15> Zdash
    // = -Z*dPdsigma_.at(j)*information_ - information_*dPdsigma_.at(j)*Z;
    Eigen::Matrix<double, 15, 15> Ydash = -Y*information_*dPdsigma_.at(j);
    hessianMat(int(j),int(j)) = 0.5*(2*(inf_e.transpose()*dPdsigma_.at(j))*information_
                                     *(dPdsigma_.at(j)*inf_e) + Ydash.trace());
    for(size_t k = 0; k<j; ++k) {
      // off-diagonal entries
      //Zdash = -Z*dPdsigma_.at(j)*information_ - information_*dPdsigma_.at(k)*Z;
      Ydash = -Y*information_*dPdsigma_.at(k);
      const double t0 = ((inf_e.transpose()*dPdsigma_.at(j))*information_*(dPdsigma_.at(k)*inf_e));
      const double t1 = ((inf_e.transpose()*dPdsigma_.at(k))*information_*(dPdsigma_.at(j)*inf_e));
      hessianMat(int(j),int(k)) = 0.5*(t0 + t1 + Ydash.trace());
      hessianMat(int(k),int(j)) = hessianMat(int(j),int(k));
    }
  }

  return true;
}

PseudoImuError::PseudoImuError(const Time &t_0, const Time &t_1)
{
  t0_ = t_0; // The start time (i.e. time of the first set of states).
  t1_ = t_1; // The end time (i.e. time of the sedond set of states).
}

void PseudoImuError::syncFrom(const PseudoImuError &other)
{
  t0_ = other.t0_; // The start time (i.e. time of the first set of states).
  t1_ = other.t1_; // The end time (i.e. time of the sedond set of states).
}

std::shared_ptr<ImuErrorBase> PseudoImuError::clone() const
{
  std::shared_ptr<PseudoImuError> clone(new PseudoImuError());
  //clone.
  clone->t0_ = t0_; // The start time (i.e. time of the first set of states).
  clone->t1_ = t1_; // The end time (i.e. time of the sedond set of states).
  return clone;
}

// This evaluates the error term and additionally computes the Jacobians.
bool PseudoImuError::Evaluate(double const *const *parameters,
                              double *residuals,
                              double **jacobians) const
{
  return EvaluateWithMinimalJacobians(parameters, residuals, jacobians, nullptr);
}

// This evaluates the error term and additionally computes
// the Jacobians in the minimal internal representation.
bool PseudoImuError::EvaluateWithMinimalJacobians(double const *const *parameters,
                                                  double *residuals,
                                                  double **jacobians,
                                                  double **jacobiansMinimal) const
{
  // get poses
  const cgmli::kinematics::Transformation
    T_WS_0(Eigen::Vector3d(parameters[0][0], parameters[0][1], parameters[0][2]),
           Eigen::Quaterniond(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5])
             .normalized());

  const cgmli::kinematics::Transformation
    T_WS_1(Eigen::Vector3d(parameters[2][0], parameters[2][1], parameters[2][2]),
           Eigen::Quaterniond(parameters[2][6], parameters[2][3], parameters[2][4], parameters[2][5])
             .normalized());

  // get speed and bias
  cgmli::SpeedAndBias speedAndBiases_0;
  cgmli::SpeedAndBias speedAndBiases_1;
  for (int i = 0; i < 9; ++i) {
    speedAndBiases_0[i] = parameters[1][i];
    speedAndBiases_1[i] = parameters[3][i];
  }

  // this will NOT be changed:
  const Eigen::Matrix3d C_WS_0 = T_WS_0.C();
  const Eigen::Matrix3d C_S0_W = C_WS_0.transpose();

  // do the propagation
  const double Delta_t = (t1_ - t0_).toSec();
  Eigen::Vector3d dr = speedAndBiases_0.head<3>() * Delta_t;
  kinematics::Transformation T_WS_1_predicted(T_WS_0.r() + dr, T_WS_0.q());

  // compute the residual
  Eigen::Matrix<double, 15, 1> error;
  error.head<3>() = C_S0_W * (T_WS_1_predicted.r() - T_WS_1.r());
  error.segment<3>(3) = 2.0 * ((T_WS_1.q().inverse() * T_WS_0.q()).coeffs().head<3>());
  error.segment<3>(6) = C_S0_W * (speedAndBiases_0.head<3>() - speedAndBiases_1.head<3>());
  error.segment<6>(9) = speedAndBiases_0.tail<6>() - speedAndBiases_1.tail<6>();
  Eigen::Map<Eigen::Matrix<double, 15, 1>> weighted_error(residuals);
  information_t squareRootInformation = information_t::Identity(); /// \todo
  squareRootInformation.block<3, 3>(0, 0) *= 1.0 / sqrt(Delta_t);
  squareRootInformation.block<3, 3>(3, 3) *= 1.0 / sqrt(Delta_t);
  squareRootInformation.block<3, 3>(6, 6) *= 0.10 / sqrt(Delta_t);
  squareRootInformation.block<3, 3>(9, 9) *= 1.0 / sqrt(Delta_t);
  squareRootInformation.block<3, 3>(12, 12) *= 1.0 / sqrt(Delta_t);
  weighted_error = squareRootInformation * error;

  // get the Jacobians
  if (jacobians != nullptr) {
    if (jacobians[0] != nullptr) {
      // Jacobian w.r.t. minimal perturbance
      Eigen::Matrix<double, 15, 6> Jp0 = Eigen::Matrix<double, 15, 6>::Zero();
      Jp0.block<3, 3>(0, 0) = C_S0_W;
      Jp0.block<3, 3>(0, 3) = C_S0_W * kinematics::crossMx(T_WS_1_predicted.r() - T_WS_1.r());
      Jp0.block<3, 3>(3, 3)
        = kinematics::plus(T_WS_1.q().inverse() * T_WS_0.q()).topLeftCorner<3, 3>() * C_S0_W;
      Jp0.block<3, 3>(6, 3) = C_S0_W
                              * kinematics::crossMx(speedAndBiases_0.head<3>()
                                                    - speedAndBiases_1.head<3>());
      Eigen::Matrix<double, 15, 6> J0_minimal = squareRootInformation * Jp0;

      // pseudo inverse of the local parametrization Jacobian:
      Eigen::Matrix<double, 6, 7, Eigen::RowMajor> J_lift;
      PoseManifold::minusJacobian(parameters[0], J_lift.data());

      // hallucinate Jacobian w.r.t. state
      Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor>> J0(jacobians[0]);
      J0 = J0_minimal * J_lift;

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr) {
        if (jacobiansMinimal[0] != nullptr) {
          Eigen::Map<Eigen::Matrix<double, 15, 6, Eigen::RowMajor>> J0_minimal_mapped(
            jacobiansMinimal[0]);
          J0_minimal_mapped = J0_minimal;
        }
      }
    }
    if (jacobians[1] != nullptr) {
      Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor>> J1(jacobians[1]);
      Eigen::Matrix<double, 15, 9> Jsb0 = Eigen::Matrix<double, 15, 9>::Zero();
      Jsb0.block<3, 3>(0, 0) = Delta_t * C_S0_W;
      Jsb0.block<3, 3>(6, 0) = C_S0_W;
      Jsb0.bottomRightCorner<6, 6>() = Eigen::Matrix<double, 6, 6>::Identity();
      J1 = squareRootInformation * Jsb0;

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr) {
        if (jacobiansMinimal[1] != nullptr) {
          Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor>> J1_minimal_mapped(
            jacobiansMinimal[1]);
          J1_minimal_mapped = J1;
        }
      }
    }
    if (jacobians[2] != nullptr) {
      // Jacobian w.r.t. minimal perturbance
      Eigen::Matrix<double, 15, 6> Jp1 = Eigen::Matrix<double, 15, 6>::Zero();
      Jp1.block<3, 3>(0, 0) = -C_S0_W;
      Jp1.block<3, 3>(3, 3)
        = -kinematics::plus(T_WS_1.q().inverse() * T_WS_0.q()).topLeftCorner<3, 3>() * C_S0_W;
      Eigen::Matrix<double, 15, 6> J2_minimal = squareRootInformation * Jp1;

      // pseudo inverse of the local parametrization Jacobian:
      Eigen::Matrix<double, 6, 7, Eigen::RowMajor> J_lift;
      PoseManifold::minusJacobian(parameters[2], J_lift.data());

      // hallucinate Jacobian w.r.t. state
      Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor> > J2(
        jacobians[2]);
      J2 = J2_minimal * J_lift;

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr) {
        if (jacobiansMinimal[2] != nullptr) {
          Eigen::Map<Eigen::Matrix<double, 15, 6, Eigen::RowMajor> > J2_minimal_mapped(
            jacobiansMinimal[2]);
          J2_minimal_mapped = J2_minimal;
        }
      }
    }
    if (jacobians[3] != nullptr) {
      Eigen::Matrix<double, 15, 9> Jsb1 = Eigen::Matrix<double, 15, 9>::Zero();
      Jsb1.block<3, 3>(6, 0) = -C_S0_W;
      Jsb1.bottomRightCorner<6, 6>() = -Eigen::Matrix<double, 6, 6>::Identity();
      Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor> > J3(jacobians[3]);
      J3 = squareRootInformation * Jsb1;

      // if requested, provide minimal Jacobians
      if (jacobiansMinimal != nullptr) {
        if (jacobiansMinimal[3] != nullptr) {
          Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor> > J3_minimal_mapped(
            jacobiansMinimal[3]);
          J3_minimal_mapped = J3;
        }
      }
    }
  }

  return true;
}

}  // namespace ceres
}  // namespace cgmli
