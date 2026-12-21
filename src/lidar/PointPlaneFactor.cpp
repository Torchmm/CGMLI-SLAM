// 阅读导引：将 LocalMap 冻结点面对应封装为 Ceres 一维白化残差；世界点重建公式与 PlaneMatch 辅助接口一致。
// 参数块位姿按 [tx,ty,tz,qx,qy,qz,qw]；速度偏置为 [v_W(3),bg(3),ba(3)]。
#include "LocalMap.hpp"
#include <backend/LeftSE3Manifold.hpp>
#include <ceres/cost_function.h>
#include <cmath>
namespace cgmli::lidar {
namespace {
Eigen::Vector3d xyz(const Point& p) {return {p.x,p.y,p.z};}
// 按值拥有匹配快照，Evaluate 不查询地图也不重新积分；参数块始终有 7维姿态和9维速度偏置。
// 存在 calibrationMotion 时追加7维 T_BL 和1维秒偏移；估计重力时最后追加3维方向，单位约束由外部流形负责。
class PointPlaneCost final : public ::ceres::CostFunction {
public:
    explicit PointPlaneCost(const PlaneMatch& match) : match_(match) {
        set_num_residuals(1);
        *mutable_parameter_block_sizes()=match.calibrationMotion?std::vector<int32_t>{7,9,7,1}:std::vector<int32_t>{7,9};
        if(match.estimateGravity) mutable_parameter_block_sizes()->push_back(3);
    }
// 先用偏置差一阶修正锚点机体系点；可选外参/时间差修正保留在同一线性化邻域。
// 世界点=R_WB·body+t_WB+dt·v_W-0.5·g·dt²·direction；残差为 invSigma·nᵀ(world-center)。
    bool Evaluate(const double* const* x,double* residual,double** jacobians) const override {
        const Eigen::Quaterniond q(x[0][6],x[0][3],x[0][4],x[0][5]);
        const Eigen::Map<const Eigen::Matrix<double,6,1>> bias(x[1]+3);
        Eigen::Vector3d body=match_.pointInBody+match_.biasJacobian*(bias-match_.referenceBias);
        double dt=match_.dt;
        Eigen::Vector3d extrinsicPoint;
        const auto& motion=match_.calibrationMotion;
        const int gravityIndex=motion?4:2;
        const Eigen::Vector3d direction=match_.estimateGravity?Eigen::Vector3d(Eigen::Map<const Eigen::Vector3d>(x[gravityIndex])):match_.gravityDirection;
// 外参点为T_BL·raw，再将相对参考外参的点差乘bodyRotation；时间偏移以秒差线性修正body。
// dt同时变化，因此世界点中的速度和重力项仍按新dt显式求值。
        if(motion) {
            const Eigen::Quaterniond q_BL(x[2][6],x[2][3],x[2][4],x[2][5]);
            extrinsicPoint=q_BL*xyz(match_.raw)+Eigen::Map<const Eigen::Vector3d>(x[2]);
            const double shift=x[3][0]-motion->referenceOffset;
            dt+=shift;
            body+=motion->bodyRotation*(extrinsicPoint-motion->referencePointBody)+shift*motion->timeDerivativeBody;
        }
        const Eigen::Vector3d bodyRotated = q * body;
        const Eigen::Vector3d point=bodyRotated+Eigen::Map<const Eigen::Vector3d>(x[0]);
        const Eigen::Map<const Eigen::Vector3d> velocity(x[1]);
        Eigen::Vector3d world=point+dt*velocity;
        world-=0.5*match_.gravity*dt*dt*direction;
        residual[0]=match_.invSigma*match_.normal.dot(world-match_.center);
        const bool needNormalBody = jacobians && (jacobians[1] || (motion && (jacobians[2] || jacobians[3])));
        const Eigen::Vector3d normalBody = needNormalBody ? Eigen::Vector3d(q.conjugate() * match_.normal) : Eigen::Vector3d::Zero();
        const auto validQuat = [](const double* p) {
            const Eigen::Map<const Eigen::Vector4d> qv(p);
            return qv.allFinite() && std::abs(qv.squaredNorm() - 1.0) < 1e-6;
        };
// 姿态导数先在世界左 SE(3) 扰动 [平移,旋转] 中形成 [nᵀ,(point×n)ᵀ]，
// 再乘 MinusJacobian 转为 Ceres 7维环境参数雅可比；平移项在此代数抵消。
        if(jacobians && jacobians[0]) {
            if(!validQuat(x[0]+3)) return false;
            const Eigen::Vector3d w = bodyRotated.cross(match_.normal);
            const double twoInvSigma = 2.0 * match_.invSigma;
            Eigen::Map<Eigen::Matrix<double,1,7>> J(jacobians[0]);
            J.head<3>() = match_.invSigma * match_.normal.transpose();
            J.segment<3>(3) = twoInvSigma * (q.w() * w + w.cross(q.vec())).transpose();
            J[6] = -twoInvSigma * w.dot(q.vec());
        }
// 9维块前三列为dt·n的世界速度导数，后六列为旋到B的法向投影偏置点雅可比。
// 因子没有重积分，biasJacobian始终冻结在参考偏置，故较大偏置变化需由上游近似有效性门限制。
        if(jacobians && jacobians[1]) {
            Eigen::Map<Eigen::Matrix<double,1,9>> J(jacobians[1]);
            J.head<3>()=match_.invSigma*dt*match_.normal.transpose();
            J.tail<6>()=match_.invSigma*normalBody.transpose()*match_.biasJacobian;
        }
// 将世界法向经当前姿态与bodyRotation转到发射时B，再对T_BL的世界左扰动写局部行。
        if(motion && jacobians && jacobians[2]) {
            if(!validQuat(x[2]+3)) return false;
            const Eigen::Vector3d normal=motion->bodyRotation.transpose()*normalBody;
            const Eigen::Quaterniond q_BL(x[2][6],x[2][3],x[2][4],x[2][5]);
            const Eigen::Vector3d w=(q_BL*xyz(match_.raw)).cross(normal);
            const double twoInvSigma = 2.0 * match_.invSigma;
            Eigen::Map<Eigen::Matrix<double,1,7>> J(jacobians[2]);
            J.head<3>() = match_.invSigma * normal.transpose();
            J.segment<3>(3) = twoInvSigma * (q_BL.w() * w + w.cross(q_BL.vec())).transpose();
            J[6] = -twoInvSigma * w.dot(q_BL.vec());
        }
// 时间偏移导数除缓存点扫动外，还含显式 v_W-dt·g，避免只使用点云角速度近似。
// 估计重力方向时的 1×3 环境导数由相应方向流形继续映至其切空间。
        if(motion && jacobians && jacobians[3]) {
            const Eigen::Vector3d g=match_.gravity*direction;
            jacobians[3][0]=match_.invSigma*(normalBody.dot(motion->timeDerivativeBody)+match_.normal.dot(velocity-dt*g));
        }
        if(match_.estimateGravity && jacobians && jacobians[gravityIndex]) {
            Eigen::Map<Eigen::Matrix<double,1,3>> J(jacobians[gravityIndex]);
            J=-0.5*match_.gravity*dt*dt*match_.invSigma*match_.normal.transpose();
        }
        return std::isfinite(residual[0]);
    }
private:
// 代价函数拥有PlaneMatch副本；不借用LocalMap节点、输入update或调用者参数指针，
// 因此地图之后扩容/裁剪不会改变已构建因子的目标平面。
    PlaneMatch match_;
};
}

// 供质量复评/调试的同公式世界点重建；只有同时有 motion 和 calibration 才应用标定修正，
// direction 空指针则使用冻结方向。该接口与 Ceres Evaluate 共用物理约定，但不返回导数。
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
