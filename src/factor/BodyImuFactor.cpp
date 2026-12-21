/*
 * 中文阅读导引：BodyImuFactor.cpp
 * 机体状态到既有传感器 IMU 预积分的适配层，输入为两端 T_WB 与 [v_W,bg_S,ba_S]。
 * 固定 T_BS 将机体原点变到 IMU 原点，并用世界角速度叉乘杠杆臂修正速度；偏置保持传感器系。
 * 冻结预积分与白化矩阵在一次求解内不变，完整采样间隔可增量复用，图像时间的最后部分间隔须重建。
 * 15 维物理误差按位置、旋转、速度、陀螺偏置、加计偏置排列，诊断 NIS 为白化残差平方范数。
 */
#include "BodyImuFactor.hpp"
#include "ImuError.hpp"
#include <backend/GravityDirection.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <iterator>

namespace cgmli { namespace factor {
bool validImuInterval(const ImuMeasurementDeque& samples,const Time& start,const Time& end,std::string& error,double maximumGapSeconds) {
    if (!std::isfinite(maximumGapSeconds) || maximumGapSeconds <= 0) {
        error="Invalid maximum IMU sample gap"; return false;
    }
    if(samples.size()<2 || end<=start || samples.front().timeStamp>start || samples.back().timeStamp<end) {
        error="IMU samples do not bracket a positive integration interval"; return false;
    }
    for(size_t i=0;i<samples.size();++i) {
        if(!samples[i].measurement.accelerometers.allFinite() || !samples[i].measurement.gyroscopes.allFinite()
            || (i && samples[i].timeStamp<=samples[i-1].timeStamp)) {
            error="Non-finite or non-increasing IMU samples"; return false;
        }
        if (i && samples[i-1].timeStamp < end && samples[i].timeStamp > start
            && (samples[i].timeStamp-samples[i-1].timeStamp).toSec() > maximumGapSeconds + 1e-9) {
            error="IMU sample gap exceeds configured limit inside integration interval"; return false;
        }
    }
    return true;
}
Eigen::Vector3d gyroAt(const ImuMeasurementDeque& samples,const Time& t) {
    if(samples.empty()) return Eigen::Vector3d::Zero();
    const auto next=std::lower_bound(samples.begin(),samples.end(),t,[](const auto& m,const Time& epoch){return m.timeStamp<epoch;});
    if(next==samples.begin()) return next->measurement.gyroscopes;
    if(next==samples.end()) return samples.back().measurement.gyroscopes;
    const auto before=std::prev(next); const double span=(next->timeStamp-before->timeStamp).toSec();
    if(span<=0) throw std::invalid_argument("Invalid IMU timestamp order");
    const double alpha=(t-before->timeStamp).toSec()/span;
    return (1-alpha)*before->measurement.gyroscopes+alpha*next->measurement.gyroscopes;
}
double startupImuHistorySeconds(const ImuParameters& p) {
    return ceres::ImuStationarityOptions().minimumDuration+p.max_sample_gap;
}
bool initializeImu(const ImuMeasurementDeque& samples,const ImuParameters& p,const Time& time,
    kinematics::Transformation& pose,SpeedAndBias& sb,std::string& error,ceres::ImuStationarityStatistics* startupStatistics) {
    if(startupStatistics) *startupStatistics={};
    cgmli::ceres::ImuStationarityOptions stationary;
    stationary.gravity=p.g; stationary.maximumSampleGap=p.max_sample_gap;
    stationary.accelBias=p.a0; stationary.gyroBiasPrior=p.g0;
    ImuMeasurementDeque interval;
    const Time beginning=time.toSec()<stationary.minimumDuration?Time(0,0):time-Duration(stationary.minimumDuration);
    const ImuMeasurement* bracket=nullptr;
    for(const auto& m:samples) {
        if(m.timeStamp<beginning)bracket=&m;
        else if(m.timeStamp<=time)interval.push_back(m);
    }
    // Frame epochs rarely coincide exactly with an IMU sample. Include the
    // preceding bracket so a nominal two-second interval cannot stay at 1.995 s.
    if(bracket && !interval.empty() && interval.front().timeStamp>beginning)interval.push_front(*bracket);
    cgmli::ceres::ImuStationarityStatistics statistics;
    kinematics::Transformation initialized;
    bool accepted=cgmli::ceres::ImuError::initPose(interval,initialized,stationary,&statistics);
    if(accepted && (time-interval.back().timeStamp).toSec()>stationary.maximumSampleGap) {
        accepted=false;statistics.reason="startup IMU does not reach candidate time";
    }
    if(startupStatistics) *startupStatistics=statistics;
    if(!accepted || !initialized.T().allFinite()) {
        error="Stationary IMU initialization withheld: "+statistics.reason; return false;
    }
    SpeedAndBias value=SpeedAndBias::Zero(); value.segment<3>(3)=statistics.meanGyro; value.tail<3>()=p.a0;
    pose=initialized; sb=value; return true;
}
bool propagateImu(const ImuMeasurementDeque& samples,const ImuParameters& p,
    kinematics::Transformation& pose,SpeedAndBias& sb,const Time& start,const Time& end,
    Eigen::Matrix<double,15,15>* covariance,Eigen::Matrix<double,15,15>* jacobian,
    const Eigen::Vector3d& gravityDirection) {
    if(!backend::validGravityDirection(gravityDirection)) return false;
    std::string error; if(!validImuInterval(samples,start,end,error,p.max_sample_gap)) return false;
    auto nextPose=pose; auto nextSb=sb;
    Eigen::Matrix<double,15,15> cov=Eigen::Matrix<double,15,15>::Zero(),jac=cov;
    if(cgmli::ceres::ImuError::propagation(samples,p,nextPose,nextSb,start,end,covariance?&cov:nullptr,jacobian?&jac:nullptr)<=0
        || !nextPose.T().allFinite() || !nextSb.allFinite() || !cov.allFinite() || !jac.allFinite()) return false;
    const double dt=(end-start).toSec();
    const Eigen::Vector3d correction=p.g*(gravityDirection-Eigen::Vector3d::UnitZ());
    if(correction.squaredNorm()>0) {
        nextPose.set(nextPose.r()-0.5*dt*dt*correction,nextPose.q());
        nextSb.head<3>()-=dt*correction;
    }
    pose=nextPose; sb=nextSb; if(covariance) *covariance=cov; if(jacobian) *jacobian=jac; return true;
}
namespace {
using Vector16=Eigen::Matrix<double,16,1>;
using Matrix16=Eigen::Matrix<double,16,16>;
using J7=Eigen::Matrix<double,15,7,Eigen::RowMajor>;
using J9=Eigen::Matrix<double,15,9,Eigen::RowMajor>;
// 位姿组合 T_WS=T_WB*T_BS；速度从 B 原点移到 S 原点：v_WS=v_WB+omega_W×r_BS_W。
// rawGyro-bg 在 S 中，先经传感器世界姿态旋到 W 再计算叉乘；bg/ba 的坐标不随此映射改变。
Vector16 sensorCoordinates(const Vector16& x,const kinematics::Transformation& T_BS,const Eigen::Vector3d& rawGyro) {
    const kinematics::Transformation body(x.head<3>(),Eigen::Quaterniond(x[6],x[3],x[4],x[5]).normalized());
    const auto sensor=body*T_BS;
    const Eigen::Vector3d omegaS=rawGyro-x.segment<3>(10);
    Vector16 y; y.head<3>()=sensor.r(); y.segment<4>(3)=sensor.q().coeffs(); y.tail<9>()=x.tail<9>();
    y.segment<3>(7)+=(sensor.C()*omegaS).cross(body.C()*T_BS.r());
    return y;
}
// 冻结预积分把测量积分与一次优化内的数值评估分离：代价函数只做参考偏置的一阶修正。
// 完整采样区间前缀可共享/追加，图像时刻截断的最后区间不能直接作为下一次追加的起点。
class FrozenImu final : public cgmli::ceres::ImuError {
public:
    void exportData(backend::detail::FrozenImuData& out) const {
        const auto copy=[](const auto& value,double* target) { std::copy_n(value.data(),value.size(),target); };
        out.duration=(t1_-t0_).toSec(); out.gravity=imuParameters_.g;
        copy(Delta_q_.coeffs(),out.deltaQuaternion);
        copy(acc_integral_,out.deltaVelocity); copy(acc_doubleintegral_,out.deltaPosition);
        copy(speedAndBiases_ref_.tail<6>(),out.referenceBias);
        copy(dalpha_db_g_,out.rotationGyro); copy(dv_db_g_,out.velocityGyro); copy(dp_db_g_,out.positionGyro);
        copy(C_integral_,out.velocityAccel); copy(C_doubleintegral_,out.positionAccel);
        copy(squareRootInformation_,out.whitening);
    }
    const SpeedAndBias& reference() const { return speedAndBiases_ref_; }
    const Eigen::Matrix<double,15,15>& covariance() const { return P_delta_; }
    Eigen::Matrix<double,15,1> unwhiten(const Eigen::Matrix<double,15,1>& r) const {
        return squareRootInformation_.fullPivLu().solve(r);
    }
    FrozenImu(const ImuMeasurementDeque& m,const ImuParameters& p,const Time& start,const Time& end,const Vector16& x)
        : ImuError(m,p,start,end) {
        const kinematics::Transformation pose(x.head<3>(),Eigen::Quaterniond(x[6],x[3],x[4],x[5]));
        if(redoPreintegration(pose,x.tail<9>())<=0 || !squareRootInformation_.allFinite())
            throw std::invalid_argument("IMU preintegration failed");
        fixedLinearization_=true; redo_=false; redoCounter_=1;
    }
    FrozenImu(const FrozenImu& previous,const ImuMeasurementDeque& samples,const Time& end) : ImuError() {
        syncFrom(previous);
        if(end<t1_) throw std::invalid_argument("incremental IMU endpoint moved backwards");
        if(end>t1_) {
            auto begin=std::lower_bound(samples.begin(),samples.end(),t1_,[](const auto& m,const Time& t){return m.timeStamp<t;});
            if(begin!=samples.begin()) --begin;
            const ImuMeasurementDeque tail(begin,samples.end());
            if(append(kinematics::Transformation(),speedAndBiases_ref_,tail,end)<=0 || !squareRootInformation_.allFinite())
                throw std::invalid_argument("incremental IMU append failed");
        }
        fixedLinearization_=true; redo_=false;
    }
};
// 对外暴露机体状态参数，对内调用传感器 IMU 误差；链式 Jacobian 包括位姿和速度杠杆臂对状态的依赖。
// 可选第五块为单位重力方向，内部先乘固定模长，回传方向导数时也需乘该模长。
class BodyImuCost final : public ::ceres::CostFunction {
public:
    bool estimatesGravity() const {return estimateGravity_;}
    void exportData(backend::detail::FrozenImuData& out) const {
        cost_->exportData(out);
        const auto q=T_BS_.q().coeffs(); const auto p=T_BS_.r();
        std::copy_n(q.data(),4,out.sensorQuaternion); std::copy_n(p.data(),3,out.sensorPosition);
        for(int i=0;i<2;++i) std::copy_n(gyro_[i].data(),3,out.gyros+3*i);
    }
    bool needsRefresh(const SpeedAndBias& sb,double gyro,double accel) const {
        const auto delta=sb-cost_->reference();
        return delta.segment<3>(3).norm()>gyro || delta.tail<3>().norm()>accel;
    }
    bool diagnose(double const* const* x,BodyImuDiagnostics& out) const {
        Eigen::Matrix<double,15,1> r;
        if(!Evaluate(x,r.data(),nullptr)) return false;
        out.physical=cost_->unwhiten(r); out.nis=r.squaredNorm();
        out.covariance=cost_->covariance();
        out.referenceBias=cost_->reference().tail<6>();
        const SpeedAndBias delta=Eigen::Map<const SpeedAndBias>(x[1])-cost_->reference();
        out.deltaGyroBias=delta.segment<3>(3).norm(); out.deltaAccelBias=delta.tail<3>().norm();
        out.duration=(cost_->t1()-cost_->t0()).toSec();
        return out.physical.allFinite() && std::isfinite(out.nis);
    }
    BodyImuCost(const ImuMeasurementDeque& m,const ImuParameters& p,
        const backend::StateEstimate& first,const backend::StateEstimate& second,
        const BodyImuCost* previous=nullptr,bool* appended=nullptr)
        : T_BS_(p.T_BS),gyro_{gyroAt(m,first.timestamp),gyroAt(m,second.timestamp)},
          estimateGravity_(p.estimate_gravity_direction),gravityMagnitude_(p.g) {
        set_num_residuals(15);
        *mutable_parameter_block_sizes()=estimateGravity_?std::vector<int32_t>{7,9,7,9,3}:std::vector<int32_t>{7,9,7,9};
        if(appended) *appended=false;
        Vector16 x; x.head<3>()=first.T_WB.r(); x.segment<4>(3)=first.T_WB.q().coeffs(); x.tail<9>()=first.speedBias;
        const auto sensor=sensorCoordinates(x,T_BS_,gyro_[0]);
        auto boundary=std::upper_bound(m.begin(),m.end(),second.timestamp,[](const Time& t,const auto& sample){return t<sample.timeStamp;});
        if(boundary==m.begin()) throw std::invalid_argument("missing IMU prefix boundary");
        --boundary;
        // Cache ONLY complete IMU sample intervals. Appending after a partial
        // image-time tail would change midpoint integration and its covariance.
        // Rebuild that final fractional interval from this immutable prefix.
        const Time prefixEnd=boundary->timeStamp;
        if(prefixEnd>first.timestamp) {
            const bool reuse=previous && previous->prefix_ && previous->prefix_->t0()==first.timestamp
                && previous->prefix_->t1()<=prefixEnd && !previous->needsRefresh(first.speedBias,0.0003,0.02);
            if(reuse) {
                prefix_=std::make_shared<FrozenImu>(*previous->prefix_,m,prefixEnd);
                if(appended) *appended=true;
            } else prefix_=std::make_shared<FrozenImu>(m,p,first.timestamp,prefixEnd,sensor);
            cost_=prefixEnd==second.timestamp?prefix_:std::make_shared<FrozenImu>(*prefix_,m,second.timestamp);
        } else cost_=std::make_shared<FrozenImu>(m,p,first.timestamp,second.timestamp,sensor);
    }
    bool Evaluate(double const* const* parameters,double* residuals,double** jacobians) const override {
        std::array<Vector16,2> body,sensor;
        for(int i=0;i<2;++i) {
            body[i].head<7>()=Eigen::Map<const Eigen::Matrix<double,7,1>>(parameters[2*i]);
            body[i].tail<9>()=Eigen::Map<const SpeedAndBias>(parameters[2*i+1]);
            if(!body[i].allFinite() || body[i].segment<4>(3).norm()<1e-8) return false;
            sensor[i]=sensorCoordinates(body[i],T_BS_,gyro_[i]);
        }
        const double* inputs[]{sensor[0].data(),sensor[0].data()+7,sensor[1].data(),sensor[1].data()+7};
        const bool needJac0 = jacobians && jacobians[0];
        const bool needSb0 = jacobians && jacobians[1];
        const bool needJac1 = jacobians && jacobians[2];
        const bool needSb1 = jacobians && jacobians[3];
        const bool hasLever = T_BS_.r().squaredNorm() > 0.0;
        J7 poseJac[2]; J9 sbJac[2];
        double* sensorJac[]{
            needJac0 ? poseJac[0].data() : nullptr,
            (needSb0 || (needJac0 && hasLever)) ? sbJac[0].data() : nullptr,
            needJac1 ? poseJac[1].data() : nullptr,
            (needSb1 || (needJac1 && hasLever)) ? sbJac[1].data() : nullptr
        };
        if(estimateGravity_) {
            const Eigen::Vector3d gravity=gravityMagnitude_*Eigen::Map<const Eigen::Vector3d>(parameters[4]);
            if(!cost_->EvaluateWithGravityVector(inputs,residuals,jacobians?sensorJac:nullptr,nullptr,gravity,
                jacobians?jacobians[4]:nullptr)) return false;
            if(jacobians && jacobians[4]) {
                Eigen::Map<Eigen::Matrix<double,15,3,Eigen::RowMajor>> J(jacobians[4]);J*=gravityMagnitude_;
            }
        } else if(!cost_->Evaluate(inputs,residuals,jacobians?sensorJac:nullptr)) return false;
        if(!Eigen::Map<const Eigen::Matrix<double,15,1>>(residuals).allFinite()) return false;
        if(jacobians) {
            const Eigen::Quaterniond q_BS = T_BS_.q();
            const Eigen::Matrix3d R_BS = T_BS_.C();
            const Eigen::Vector3d p_BS = T_BS_.r();
            Eigen::Matrix4d rightQBS;
            rightQBS <<
                 q_BS.w(),  q_BS.z(), -q_BS.y(), q_BS.x(),
                -q_BS.z(),  q_BS.w(),  q_BS.x(), q_BS.y(),
                 q_BS.y(), -q_BS.x(),  q_BS.w(), q_BS.z(),
                -q_BS.x(), -q_BS.y(), -q_BS.z(), q_BS.w();
            for(int i=0;i<2;++i) {
                if(!jacobians[2*i] && !jacobians[2*i+1]) continue;
                Matrix16 chain = Matrix16::Zero();
                chain.block<3,3>(0,0).setIdentity();
                chain.block<9,9>(7,7).setIdentity();
                const Eigen::Vector4d qRaw = body[i].segment<4>(3);
                const double qNorm = qRaw.norm();
                const double invNorm = 1.0 / qNorm;
                const Eigen::Vector4d qUnit = qRaw * invNorm;
                const Eigen::Quaterniond qB(qUnit[3], qUnit[0], qUnit[1], qUnit[2]);
                const Eigen::Matrix3d R_B = qB.toRotationMatrix();
                Eigen::Matrix<double,3,4> qLeftT;
                qLeftT.leftCols<3>() = qB.w() * Eigen::Matrix3d::Identity() + backend::skew(qB.vec());
                qLeftT.rightCols<1>() = -qB.vec();
                qLeftT *= (2.0 * invNorm); // 4 * 0.5 * invNorm
                if (hasLever) {
                    const Eigen::Vector3d p_BS_W = R_B * p_BS;
                    const Eigen::Matrix3d skewPBS = backend::skew(p_BS_W);
                    chain.block<3,4>(0,3) = -skewPBS * qLeftT;
                    const Eigen::Vector3d omegaS = gyro_[i] - body[i].segment<3>(10);
                    const Eigen::Vector3d vLeverW = R_B * ((R_BS * omegaS).cross(p_BS));
                    chain.block<3,4>(7,3) = -backend::skew(vLeverW) * qLeftT;
                    chain.block<3,3>(7,10) = skewPBS * (R_B * R_BS);
                }
                chain.block<4,4>(3,3) = rightQBS * (invNorm * (Eigen::Matrix4d::Identity() - qUnit * qUnit.transpose()));
                Eigen::Matrix<double,15,16> sensorDerivative;
                if (jacobians[2*i]) sensorDerivative.leftCols<7>() = poseJac[i]; else sensorDerivative.leftCols<7>().setZero();
                if (jacobians[2*i+1] || (jacobians[2*i] && hasLever)) sensorDerivative.rightCols<9>() = sbJac[i];
                else sensorDerivative.rightCols<9>().setZero();
                const Eigen::Matrix<double,15,16> result=sensorDerivative*chain;
                if(!result.allFinite()) return false;
                if(jacobians[2*i]) { Eigen::Map<J7> out(jacobians[2*i]); out=result.leftCols<7>(); }
                if(jacobians[2*i+1]) { Eigen::Map<J9> out(jacobians[2*i+1]); out=result.rightCols<9>(); }
            }
        }
        return true;
    }
private:
    kinematics::Transformation T_BS_;
    std::array<Eigen::Vector3d,2> gyro_;
    std::shared_ptr<const FrozenImu> cost_,prefix_;
    bool estimateGravity_;
    double gravityMagnitude_;
};
class SuppressedImuCost final : public ::ceres::CostFunction {
public:
    explicit SuppressedImuCost(bool gravity=false) {set_num_residuals(15);*mutable_parameter_block_sizes()=gravity?std::vector<int32_t>{7,9,7,9,3}:std::vector<int32_t>{7,9,7,9};}
    bool Evaluate(double const* const*,double*,double**) const override { return false; }
};
}
bool diagnoseBodyImu(const ::ceres::CostFunction& cost,double const* const* x,BodyImuDiagnostics& out) {
    const auto native=dynamic_cast<const BodyImuCost*>(&cost); return native && native->diagnose(x,out);
}
bool exportFrozenImu(const ::ceres::CostFunction& cost,backend::detail::FrozenImuData& out) {
    const auto* native=dynamic_cast<const BodyImuCost*>(&cost);
    if(!native || native->estimatesGravity()) return false; // The four-block GPU format cannot represent S2; use the complete host factor.
    native->exportData(out);
    return true;
}
bool checkBodyImuJacobians(const ::ceres::CostFunction& cost,double const* const* x,BodyImuJacobianCheck& out) {
    out=BodyImuJacobianCheck();
    const auto* native=dynamic_cast<const BodyImuCost*>(&cost);if(!native) return false;
    const bool gravity=native->estimatesGravity();
    J7 poseJac[2]; J9 sbJac[2];
    Eigen::Matrix<double,15,3,Eigen::RowMajor> gravityJac;
    double* jac[]{poseJac[0].data(),sbJac[0].data(),poseJac[1].data(),sbJac[1].data(),gravityJac.data()};
    Eigen::Matrix<double,15,1> residual;
    if(!cost.Evaluate(x,residual.data(),jac)) return false;
    const backend::LeftSE3Manifold manifold;
    const backend::GravityDirectionManifold gravityManifold;
    for(int block=0;block<(gravity?5:4);++block) {
        const bool isGravity=block==4,isPose=block<4 && block%2==0;
        const int tangent=isGravity?2:isPose?6:9,ambient=isGravity?3:isPose?7:9;
        Eigen::MatrixXd analytic(15,tangent);
        if(isPose) {
            Eigen::Matrix<double,7,6,Eigen::RowMajor> lift;
            if(!manifold.PlusJacobian(x[block],lift.data())) return false;
            analytic=poseJac[block/2]*lift;
        } else if(isGravity) {
            Eigen::Matrix<double,3,2,Eigen::RowMajor> lift;
            if(!gravityManifold.PlusJacobian(x[block],lift.data())) return false;
            analytic=gravityJac*lift;
        } else analytic=sbJac[block/2];
        if(!analytic.allFinite()) return false;
        for(int column=0;column<tangent;++column) {
            const double h=1e-6;
            Eigen::VectorXd plus=Eigen::Map<const Eigen::VectorXd>(x[block],ambient),minus=plus;
            if(isPose) {
                Eigen::Matrix<double,6,1> delta=Eigen::Matrix<double,6,1>::Zero(); delta[column]=h;
                if(!manifold.Plus(x[block],delta.data(),plus.data())) return false;
                delta[column]=-h; if(!manifold.Plus(x[block],delta.data(),minus.data())) return false;
            } else if(isGravity) {
                Eigen::Vector2d delta=Eigen::Vector2d::Zero();delta[column]=h;
                if(!gravityManifold.Plus(x[block],delta.data(),plus.data())) return false;
                delta[column]=-h;if(!gravityManifold.Plus(x[block],delta.data(),minus.data())) return false;
            } else { plus[column]+=h; minus[column]-=h; }
            const double* parameters[]{x[0],x[1],x[2],x[3],gravity?x[4]:nullptr};
            Eigen::Matrix<double,15,1> rp,rm;
            parameters[block]=plus.data(); if(!cost.Evaluate(parameters,rp.data(),nullptr)) return false;
            parameters[block]=minus.data(); if(!cost.Evaluate(parameters,rm.data(),nullptr)) return false;
            const Eigen::Matrix<double,15,1> numeric=(rp-rm)/(2*h);
            if(!numeric.allFinite()) return false;
            const double absolute=(analytic.col(column)-numeric).norm();
            const double scaled=absolute/(1e-6+1e-6*numeric.norm());
            ++out.columns; if(scaled>1) ++out.failedColumns;
            out.maxAbsoluteError=std::max(out.maxAbsoluteError,absolute);
            if(scaled>out.maxScaledError) { out.maxScaledError=scaled; out.worstBlock=block; out.worstColumn=column; }
        }
    }
    return true;
}
bool bodyImuNeedsRefresh(const ::ceres::CostFunction& cost,const SpeedAndBias& sb,double gyro,double accel) {
    const auto native=dynamic_cast<const BodyImuCost*>(&cost); return native && native->needsRefresh(sb,gyro,accel);
}
std::shared_ptr<::ceres::CostFunction> makeBodyImuFactor(const ImuMeasurementDeque& samples,const ImuParameters& p,
    const backend::StateEstimate& first,const backend::StateEstimate& second) {
    std::string error;
    if(!validImuInterval(samples,first.timestamp,second.timestamp,error,p.max_sample_gap)) throw std::invalid_argument(error);
    return std::make_shared<BodyImuCost>(samples,p,first,second);
}
backend::FactorRecord makeBodyImuRecord(const ImuMeasurementDeque& samples,const ImuParameters& p,
    const backend::StateEstimate& first,const backend::StateEstimate& second,double maximumDuration) {
    if(!std::isfinite(maximumDuration) || maximumDuration<=0) throw std::invalid_argument("invalid IMU duration policy");
    std::string error;
    if(!validImuInterval(samples,first.timestamp,second.timestamp,error,p.max_sample_gap)) throw std::invalid_argument(error);
    auto replay=std::make_shared<backend::ImuFactorReplay>();
    replay->parameters=std::make_shared<const ImuParameters>(p);
    replay->start=first.timestamp; replay->end=second.timestamp;
    // Retain only the samples bracketing this edge, not the startup/history buffer.
    auto begin=std::lower_bound(samples.begin(),samples.end(),first.timestamp,
        [](const auto& m,const Time& t) { return m.timeStamp<t; });
    if(begin!=samples.begin()) --begin;
    auto end=std::lower_bound(begin,samples.end(),second.timestamp,
        [](const auto& m,const Time& t) { return m.timeStamp<t; });
    if(end!=samples.end()) ++end;
    replay->samples.assign(begin,end);
    backend::FactorRecord record; record.kind=backend::FactorKind::Imu;
    record.epochs={first.id,second.id};
    record.keys={backend::BlockKey::pose(first.id),backend::BlockKey::speedBias(first.id),
        backend::BlockKey::pose(second.id),backend::BlockKey::speedBias(second.id)};
    if(p.estimate_gravity_direction) record.keys.push_back(backend::BlockKey::gravityDirection());
    record.solveEnabled=(second.timestamp-first.timestamp).toSec()<=maximumDuration;
    record.cost=record.solveEnabled?makeBodyImuFactor(replay->samples,p,first,second):std::make_shared<SuppressedImuCost>(p.estimate_gravity_direction);
    if(!record.solveEnabled) { replay->integrationMode="suppressed_duration"; record.reason="IMU interval exceeds maximum duration"; }
    record.imuReplay=std::move(replay); return record;
}
void configureBodyImuDuration(backend::FactorRecord& record,double maximumDuration,
    const backend::StateEstimate& first,const backend::StateEstimate& last) {
    if(!record.imuReplay) return;
    if(!std::isfinite(maximumDuration) || maximumDuration<=0) throw std::invalid_argument("invalid IMU duration policy");
    if(record.imuReplay->start!=first.timestamp || record.imuReplay->end!=last.timestamp)
        throw std::invalid_argument("IMU interval metadata does not match its endpoint epochs");
    const bool enabled=(record.imuReplay->end-record.imuReplay->start).toSec()<=maximumDuration;
    if(!enabled) {
        record.solveEnabled=false; record.cost=std::make_shared<SuppressedImuCost>(record.imuReplay->parameters->estimate_gravity_direction);
        record.reason="IMU interval exceeds maximum duration";
    } else if(!record.solveEnabled) {
        if(!record.imuReplay->completeSamples) throw std::invalid_argument("cannot reactivate a pruned IMU interval");
        record.cost=makeBodyImuFactor(record.imuReplay->samples,*record.imuReplay->parameters,first,last);
        record.solveEnabled=true; record.reason.clear();
    }
}
// SECOND_NEW 合并原生相邻 IMU 边：严格匹配端点、共享中间状态、标定/噪声和无门控/无鲁棒核条件，
// 再按时间合并原始样本并检查重复时间戳一致性；不能简单将两个白化残差拼成一条新边。
bool mergeBodyImuRecords(const backend::FactorRecord& left,const backend::FactorRecord& right,
    const backend::StateEstimate& first,const backend::StateEstimate& last,size_t limit,
    backend::FactorRecord& out,std::string& error,double maximumDuration,bool incremental) {
    if(limit<4 || !std::isfinite(maximumDuration) || maximumDuration<=0) {
        error="invalid IMU merge storage/duration policy"; return false;
    }
    if(!left.imuReplay || !right.imuReplay || !left.imuReplay->parameters || !right.imuReplay->parameters
        || left.loss || right.loss || left.keys.size()<4 || right.keys.size()<4
        || left.keys[2]!=right.keys[0] || left.keys[3]!=right.keys[1]
        || left.keys[0]!=backend::BlockKey::pose(first.id) || right.keys[2]!=backend::BlockKey::pose(last.id)
        || std::isfinite(left.nisThreshold) || std::isfinite(right.nisThreshold)) {
        error="IMU merge requires adjacent native ungated/unrobustified edges"; return false;
    }
    const StateId middle(left.keys[2].id);
    std::vector<backend::BlockKey> expectedLeft{backend::BlockKey::pose(first.id),backend::BlockKey::speedBias(first.id),
        backend::BlockKey::pose(middle),backend::BlockKey::speedBias(middle)};
    std::vector<backend::BlockKey> expectedRight{backend::BlockKey::pose(middle),backend::BlockKey::speedBias(middle),
        backend::BlockKey::pose(last.id),backend::BlockKey::speedBias(last.id)};
    if(left.imuReplay->parameters->estimate_gravity_direction) expectedLeft.push_back(backend::BlockKey::gravityDirection());
    if(right.imuReplay->parameters->estimate_gravity_direction) expectedRight.push_back(backend::BlockKey::gravityDirection());
    if(left.kind!=backend::FactorKind::Imu || right.kind!=backend::FactorKind::Imu
        || left.keys!=expectedLeft || right.keys!=expectedRight || !(first.id<middle && middle<last.id)
        || left.imuReplay->start!=first.timestamp || right.imuReplay->end!=last.timestamp
        || left.imuReplay->end!=right.imuReplay->start) {
        error="IMU merge endpoint/layout mismatch"; return false;
    }
    const auto& a=*left.imuReplay->parameters; const auto& b=*right.imuReplay->parameters;
    // These are the parameters used by BodyImuCost/FrozenImu. A calibration or
    // noise change must never silently reinterpret one half of the interval.
    if((a.T_BS.T()-b.T_BS.T()).norm()>1e-12 || a.g!=b.g || a.estimate_gravity_direction!=b.estimate_gravity_direction || a.a_max!=b.a_max || a.g_max!=b.g_max
        || a.sigma_g_c!=b.sigma_g_c || a.sigma_a_c!=b.sigma_a_c
        || a.sigma_gw_c!=b.sigma_gw_c || a.sigma_aw_c!=b.sigma_aw_c || a.max_sample_gap!=b.max_sample_gap) {
        error="IMU merge calibration/noise mismatch"; return false;
    }
    // 合并间隔超出时长策略时保留拓扑/回放元信息但禁止参与数值求解。
    // 样本预算过大可仅留边界括号并标 incomplete，不能把这种裁剪区间重新激活为完整 IMU 约束。
    const bool suppressed=(last.timestamp-first.timestamp).toSec()>maximumDuration;
    if(!suppressed && (!left.imuReplay->completeSamples || !right.imuReplay->completeSamples)) {
        error="cannot reintegrate an incomplete IMU interval"; return false;
    }
    ImuMeasurementDeque merged;
    auto i=left.imuReplay->samples.begin(),j=right.imuReplay->samples.begin();
    const auto ie=left.imuReplay->samples.end(),je=right.imuReplay->samples.end();
    while(i!=ie || j!=je) {
        if(i!=ie && j!=je && i->timeStamp==j->timeStamp) {
            if((i->measurement.accelerometers-j->measurement.accelerometers).norm()>1e-12
                || (i->measurement.gyroscopes-j->measurement.gyroscopes).norm()>1e-12) {
                error="conflicting IMU samples at shared timestamp"; return false;
            }
            merged.push_back(*i++); ++j;
        } else if(j==je || (i!=ie && i->timeStamp<j->timeStamp)) merged.push_back(*i++);
        else merged.push_back(*j++);
        if(!suppressed && merged.size()>limit) { error="merged IMU interval exceeds sample budget"; return false; }
    }
    try {
        if(suppressed) {
            auto replay=std::make_shared<backend::ImuFactorReplay>(); replay->parameters=left.imuReplay->parameters;
            replay->start=first.timestamp; replay->end=last.timestamp; replay->integrationMode="suppressed_duration";
            replay->completeSamples=left.imuReplay->completeSamples && right.imuReplay->completeSamples && merged.size()<=limit;
            // Once a suppressed interval exceeds the raw storage budget, retain
            // endpoint brackets only. It cannot become short again or enter a
            // numerical factor; log completeness explicitly rather than bridge it.
            if(!replay->completeSamples && merged.size()>4) {
                ImuMeasurementDeque brackets{merged[0],merged[1],merged[merged.size()-2],merged.back()};
                merged=std::move(brackets);
            }
            replay->samples=std::move(merged); out=backend::FactorRecord(); out.kind=backend::FactorKind::Imu;
            out.epochs={first.id,last.id}; out.keys={backend::BlockKey::pose(first.id),backend::BlockKey::speedBias(first.id),
                backend::BlockKey::pose(last.id),backend::BlockKey::speedBias(last.id)};
            if(a.estimate_gravity_direction) out.keys.push_back(backend::BlockKey::gravityDirection());
            out.imuReplay=replay; out.solveEnabled=false; out.cost=std::make_shared<SuppressedImuCost>(a.estimate_gravity_direction);
            out.reason="IMU interval exceeds maximum duration";
        } else {
            if(!validImuInterval(merged,first.timestamp,last.timestamp,error,a.max_sample_gap)) return false;
            auto replay=std::make_shared<backend::ImuFactorReplay>(); replay->parameters=left.imuReplay->parameters;
            replay->start=first.timestamp; replay->end=last.timestamp; replay->samples=std::move(merged);
            const auto old=incremental?dynamic_cast<const BodyImuCost*>(left.cost.get()):nullptr;
            bool appended=false;
            out=backend::FactorRecord(); out.kind=backend::FactorKind::Imu; out.epochs={first.id,last.id};
            out.keys={backend::BlockKey::pose(first.id),backend::BlockKey::speedBias(first.id),
                backend::BlockKey::pose(last.id),backend::BlockKey::speedBias(last.id)};
            out.cost=std::make_shared<BodyImuCost>(replay->samples,a,first,last,old,&appended);
            if(a.estimate_gravity_direction) out.keys.push_back(backend::BlockKey::gravityDirection());
            replay->integrationMode=appended?"incremental":"full"; out.imuReplay=std::move(replay);
        }
    }
    catch(const std::exception& e) { error=e.what(); return false; }
    return true;
}
} }
