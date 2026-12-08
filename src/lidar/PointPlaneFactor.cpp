#include "LocalMap.hpp"
#include <backend/LeftSE3Manifold.hpp>
#include <ceres/cost_function.h>
#include <cmath>
namespace cgmli::lidar {
namespace {
Eigen::Vector3d xyz(const Point& p) {return {p.x,p.y,p.z};}
class PointPlaneCost final : public ::ceres::CostFunction {
public:
    explicit PointPlaneCost(const PlaneMatch& match) : match_(match) {
        set_num_residuals(1);
        *mutable_parameter_block_sizes()=match.calibrationMotion?std::vector<int32_t>{7,9,7,1}:std::vector<int32_t>{7,9};
        if(match.estimateGravity) mutable_parameter_block_sizes()->push_back(3);
    }
    bool Evaluate(const double* const* x,double* residual,double** jacobians) const override {
        const Eigen::Quaterniond q(x[0][6],x[0][3],x[0][4],x[0][5]);
        const Eigen::Map<const Eigen::Matrix<double,6,1>> bias(x[1]+3);
        Eigen::Vector3d body=match_.pointInBody+match_.biasJacobian*(bias-match_.referenceBias);
        double dt=match_.dt;
        Eigen::Vector3d extrinsicPoint;
        const auto& motion=match_.calibrationMotion;
        const int gravityIndex=motion?4:2;
        const Eigen::Vector3d direction=match_.estimateGravity?Eigen::Vector3d(Eigen::Map<const Eigen::Vector3d>(x[gravityIndex])):match_.gravityDirection;
        if(motion) {
            const Eigen::Quaterniond q_BL(x[2][6],x[2][3],x[2][4],x[2][5]);
            extrinsicPoint=q_BL*xyz(match_.raw)+Eigen::Map<const Eigen::Vector3d>(x[2]);
            const double shift=x[3][0]-motion->referenceOffset;
            dt+=shift;
            body+=motion->bodyRotation*(extrinsicPoint-motion->referencePointBody)+shift*motion->timeDerivativeBody;
        }
        const Eigen::Vector3d point=q*body+Eigen::Map<const Eigen::Vector3d>(x[0]);
        const Eigen::Map<const Eigen::Vector3d> velocity(x[1]);
        Eigen::Vector3d world=point+dt*velocity;
        world-=0.5*match_.gravity*dt*dt*direction;
        residual[0]=match_.invSigma*match_.normal.dot(world-match_.center);
        if(jacobians && jacobians[0]) {
            Eigen::Matrix<double,1,6> local;
            local<<match_.normal.transpose(),point.cross(match_.normal).transpose();
            Eigen::Matrix<double,6,7,Eigen::RowMajor> lift;
            if(!backend::LeftSE3Manifold().MinusJacobian(x[0],lift.data())) return false;
            Eigen::Map<Eigen::Matrix<double,1,7>> J(jacobians[0]);
            J=match_.invSigma*local*lift;
        }
        if(jacobians && jacobians[1]) {
            Eigen::Map<Eigen::Matrix<double,1,9>> J(jacobians[1]);
            J.head<3>()=match_.invSigma*dt*match_.normal.transpose();
            J.tail<6>()=match_.invSigma*(q.conjugate()*match_.normal).transpose()*match_.biasJacobian;
        }
        if(motion && jacobians && jacobians[2]) {
            const Eigen::Vector3d normal=motion->bodyRotation.transpose()*(q.conjugate()*match_.normal);
            Eigen::Matrix<double,1,6> local;
            local<<normal.transpose(),extrinsicPoint.cross(normal).transpose();
            Eigen::Matrix<double,6,7,Eigen::RowMajor> lift;
            if(!backend::LeftSE3Manifold().MinusJacobian(x[2],lift.data())) return false;
            Eigen::Map<Eigen::Matrix<double,1,7>> J(jacobians[2]);
            J=match_.invSigma*local*lift;
        }
        if(motion && jacobians && jacobians[3]) {
            const Eigen::Vector3d g=match_.gravity*direction;
            jacobians[3][0]=match_.invSigma*match_.normal.dot(q*motion->timeDerivativeBody+velocity-dt*g);
        }
        if(match_.estimateGravity && jacobians && jacobians[gravityIndex]) {
            Eigen::Map<Eigen::Matrix<double,1,3>> J(jacobians[gravityIndex]);
            J=-0.5*match_.gravity*dt*dt*match_.invSigma*match_.normal.transpose();
        }
        return std::isfinite(residual[0]);
    }
private:
    PlaneMatch match_;
};
}

Eigen::Vector3d PlaneMatch::worldPoint(const kinematics::Transformation& pose,const SpeedAndBias& speedBias,
    const Calibration* calibration,const Eigen::Vector3d* direction) const {
    Eigen::Vector3d body=pointInBody+biasJacobian*(speedBias.tail<6>()-referenceBias);
    double elapsed=dt;
    if(calibrationMotion && calibration) {
        const auto& m=*calibrationMotion;
        const Eigen::Vector3d p=calibration->T_BL.q()*xyz(raw)+calibration->T_BL.r();
        const double shift=calibration->offsetSeconds-m.referenceOffset;
        elapsed+=shift;
        body+=m.bodyRotation*(p-m.referencePointBody)+shift*m.timeDerivativeBody;
    }
    Eigen::Vector3d p=pose.q()*body+pose.r()+speedBias.head<3>()*elapsed;
    p-=0.5*gravity*elapsed*elapsed*(direction?*direction:gravityDirection);
    return p;
}

double PlaneMatch::residual(const kinematics::Transformation& pose,const SpeedAndBias& speedBias,
    const Calibration* calibration,const Eigen::Vector3d* direction) const {
    return invSigma*normal.dot(worldPoint(pose,speedBias,calibration,direction)-center);
}

std::shared_ptr<::ceres::CostFunction> pointPlaneCost(const PlaneMatch& match) {
    return std::make_shared<PointPlaneCost>(match);
}


}
