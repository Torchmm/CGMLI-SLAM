// 阅读导引：将 LocalMap 冻结点面对应封装为 Ceres 一维白化残差；世界点重建公式与 PlaneMatch 辅助接口一致。
// 参数块位姿按 [tx,ty,tz,qx,qy,qz,qw]；速度偏置为 [v_W(3),bg(3),ba(3)]。
#include "LocalMap.hpp"
#include "PointPlaneNormals.hpp"
#include <backend/LeftSE3Manifold.hpp>
#include <ceres/cost_function.h>
#include <cmath>
namespace cgmli::lidar {
namespace {
Eigen::Vector3d xyz(const Point& p) {return {p.x,p.y,p.z};}

// Both paths use the same whitened residual and the same frozen bias chart.
inline double distanceResidual(const PlaneMatch& m,const Eigen::Vector3d& point,
    const Eigen::Vector3d& velocity,double dt,const Eigen::Vector3d& direction) {
    Eigen::Vector3d world=point+dt*velocity;
    world-=0.5*m.gravity*dt*dt*direction;
    return m.invSigma*m.normal.dot(world-m.center);
}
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
        const Eigen::Vector3d rotated=q*body;
        const Eigen::Vector3d point=rotated+Eigen::Map<const Eigen::Vector3d>(x[0]);
        const Eigen::Map<const Eigen::Vector3d> velocity(x[1]);
        residual[0]=distanceResidual(match_,point,velocity,dt,direction);
// [nᵀ,(point×n)ᵀ] 乘左 SE(3) 的 MinusJacobian 后，平移项相消。
// 四元数部分只需 (rotated×n)ᵀ · 2 [ wI+[qv]×, -qv ]，避免每个点构造 6×7 矩阵。
        if(jacobians && jacobians[0]) {
            if(!q.coeffs().allFinite() || std::abs(q.squaredNorm()-1.0)>=1e-6) return false;
            Eigen::Map<Eigen::Matrix<double,7,1>> J(jacobians[0]);
            J.head<3>()=match_.invSigma*match_.normal;
            const Eigen::Vector3d k=2*match_.invSigma*rotated.cross(match_.normal);
            J.segment<3>(3)=q.w()*k+k.cross(q.vec());
            J[6]=-k.dot(q.vec());
        }
// 9维块前三列为dt·n的世界速度导数，后六列为旋到B的法向投影偏置点雅可比。
// 因子没有重积分，biasJacobian始终冻结在参考偏置，故较大偏置变化需由上游近似有效性门限制。
        if(jacobians && jacobians[1]) {
            Eigen::Map<Eigen::Matrix<double,1,9>> J(jacobians[1]);
            J.head<3>()=match_.invSigma*dt*match_.normal.transpose();
            J.tail<6>()=match_.invSigma*(q.conjugate()*match_.normal).transpose()*match_.biasJacobian;
        }
// 将世界法向经当前姿态与bodyRotation转到发射时B，再对T_BL的世界左扰动写局部行。
// 用外参点extrinsicPoint×normal构造旋转项，再由同一LeftSE3流形lift为7维雅可比。
        if(motion && jacobians && jacobians[2]) {
            const Eigen::Vector3d normal=motion->bodyRotation.transpose()*(q.conjugate()*match_.normal);
            Eigen::Matrix<double,1,6> local;
            local<<normal.transpose(),extrinsicPoint.cross(normal).transpose();
            Eigen::Matrix<double,6,7,Eigen::RowMajor> lift;
            if(!backend::LeftSE3Manifold().MinusJacobian(x[2],lift.data())) return false;
            Eigen::Map<Eigen::Matrix<double,1,7>> J(jacobians[2]);
            J=match_.invSigma*local*lift;
        }
// 时间偏移导数除缓存点扫动外，还含显式 v_W-dt·g，避免只使用点云角速度近似。
// 估计重力方向时的 1×3 环境导数由相应方向流形继续映至其切空间。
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
    const PlaneMatch& match() const { return match_; }
private:
// 代价函数拥有PlaneMatch副本；不借用LocalMap节点、输入update或调用者参数指针，
// 因此地图之后扩容/裁剪不会改变已构建因子的目标平面。
    PlaneMatch match_;
};
}

// One immutable snapshot per anchor, keyed by state ID (columns move on
// retirement). Ownership of cost/loss prevents address reuse after eviction.
struct detail::PlaneLinearization {
    using Vector=Eigen::Matrix<double,15,1>;
    struct Sample {
        backend::FactorId id;
        std::shared_ptr<::ceres::CostFunction> cost;
        std::shared_ptr<::ceres::LossFunction> loss;
        Vector jacobian;
        double weight;
    };
    struct Anchor {
        Eigen::Quaterniond rotation;
        Eigen::Vector3d translation;
        Eigen::Matrix<double,6,1> bias;
        Eigen::Matrix<double,15,15> normal;
        std::vector<Sample> samples;
    };
    std::map<uint64_t,std::shared_ptr<const Anchor>> anchors;
};

bool detail::PointPlaneNormals::add(const backend::FactorRecord& f,Block pose,Block speed) {
    if(f.kind!=backend::FactorKind::Lidar || !f.participates() || f.keys.size()!=2 ||
        f.keys[0].kind!=backend::BlockKind::Pose || f.keys[1].kind!=backend::BlockKind::SpeedBias ||
        f.keys[0].id!=f.keys[1].id || !pose.values || !speed.values ||
        pose.column<0 || speed.column<0 || pose.width!=6 || speed.width!=9 || speed.manifold ||
        !dynamic_cast<const backend::LeftSE3Manifold*>(pose.manifold) ||
        (f.loss && typeid(*f.loss)!=typeid(::ceres::HuberLoss))) return false;
    const auto* plane=dynamic_cast<const PointPlaneCost*>(f.cost.get());
    if(!plane || plane->match().calibrationMotion || plane->match().estimateGravity) return false;
    auto& group=groups_.try_emplace(pose.column,Group{pose,speed,{}}).first->second;
    if(group.pose.values!=pose.values || group.speed.values!=speed.values || group.speed.column!=speed.column) return false;
    group.rows.push_back({&plane->match(),f.loss.get(),&f});
    ++count_;
    return true;
}

bool detail::PointPlaneNormals::accumulate(double& cost,Matrix* H,Eigen::VectorXd* g) const {
    return reduce(cost,H,g,nullptr);
}

bool detail::PointPlaneNormals::addToPrior(double& cost,Eigen::MatrixXd& H,Eigen::VectorXd& g,double& squaredNorm) const {
    return reduce(cost,&H,&g,&squaredNorm) && std::isfinite(squaredNorm);
}

template<class Dense>
bool detail::PointPlaneNormals::reduce(double& cost,Dense* H,Eigen::VectorXd* g,double* squaredNorm) const {
    const bool gradientOnly=!H && g;
    if(gradientOnly && (!incremental_ || !history_)) return false;
    if(H && (!g || H->rows()!=H->cols() || H->rows()!=g->size())) return false;
    const auto next=incremental_ && H && !squaredNorm ? std::make_shared<PlaneLinearization>() : nullptr;
    for(const auto& item:groups_) {
        const auto& group=item.second;
        const int p=group.pose.column,s=group.speed.column;
        if(g && (p+6>g->size() || s+9>g->size())) return false;
        const Eigen::Map<const Eigen::Quaterniond> q(group.pose.values+3);
        if(!q.coeffs().allFinite() || std::abs(q.squaredNorm()-1.0)>=1e-6) return false;
        const Eigen::Map<const Eigen::Vector3d> translation(group.pose.values),velocity(group.speed.values);
        const Eigen::Map<const Eigen::Matrix<double,6,1>> bias(group.speed.values+3);
        using Vector=Eigen::Matrix<double,15,1>;
        using Normal=Eigen::Matrix<double,15,15>;
        Normal normal;
        Vector gradient;
        if(H) normal.setZero();
        if(g) gradient.setZero();
        std::shared_ptr<const PlaneLinearization::Anchor> cached;
        std::shared_ptr<PlaneLinearization::Anchor> fresh;
        if(gradientOnly) {
            // Exactly one chord step within the current solve. Keep the
            // original model, including the normal's robust weights.
            const auto anchor=history_->anchors.find(group.rows.front().factor->keys.front().id);
            if(anchor==history_->anchors.end() || anchor->second->samples.size()!=group.rows.size()) return false;
            cached=anchor->second;
            reused_+=group.rows.size();
        } else if(next) {
            const auto id=group.rows.front().factor->keys.front().id;
            if(history_) {
                const auto it=history_->anchors.find(id);
                if(it!=history_->anchors.end()) cached=it->second;
            }
            // Compare with the original linearization, never the last reuse.
            // Velocity is affine and absent from J. Recompute r and rho at the
            // current state even when J is reused (including Huber transitions).
            if(cached && (cached->samples.size()!=group.rows.size() ||
                (translation-cached->translation).squaredNorm()>4e-6 ||
                std::abs(q.dot(cached->rotation))<1.-1.25e-7 ||
                (bias-cached->bias).squaredNorm()>1e-6)) cached.reset();
            for(size_t k=0;cached && k<group.rows.size();++k) {
                const auto& saved=cached->samples[k];
                const auto& current=*group.rows[k].factor;
                if(saved.id!=current.id || saved.cost!=current.cost || saved.loss!=current.loss) cached.reset();
            }
            if(cached) {
                normal=cached->normal;
                next->anchors.emplace(id,cached);
                reused_+=group.rows.size();
            } else {
                fresh=std::make_shared<PlaneLinearization::Anchor>();
                fresh->rotation=q; fresh->translation=translation; fresh->bias=bias;
                fresh->samples.reserve(group.rows.size());
                next->anchors.emplace(id,fresh);
                rebuilt_+=group.rows.size();
            }
        }
        size_t index=0;
        for(const auto& row:group.rows) {
            const auto& m=*row.match;
            const Eigen::Vector3d body=m.pointInBody+m.biasJacobian*(bias-m.referenceBias);
            const Eigen::Vector3d point=q*body+translation;
            const double r=distanceResidual(m,point,velocity,m.dt,m.gravityDirection);
            if(!std::isfinite(r)) return false;
            double rho[3]={r*r,1,0};
            if(row.loss) row.loss->Evaluate(r*r,rho);
            cost+=0.5*rho[0];
            if(squaredNorm) *squaredNorm+=rho[1]*(r*r);
            if(!g) continue;
            if(cached) {
                const auto& sample=cached->samples[index++];
                if(gradientOnly && (sample.id!=row.factor->id || sample.cost!=row.factor->cost ||
                    sample.loss!=row.factor->loss)) return false;
                gradient.noalias()+=(rho[1]*r)*sample.jacobian;
                if(H && rho[1]!=sample.weight)
                    normal.selfadjointView<Eigen::Lower>().rankUpdate(sample.jacobian,rho[1]-sample.weight);
                continue;
            }
            // The tangent is left SE(3), so rotation acts on translation too.
            // Huber has rho'' <= 0. Ceres scales both r and J by sqrt(rho').
            Vector j;
            j.head<3>()=m.invSigma*m.normal;
            j.segment<3>(3)=m.invSigma*point.cross(m.normal);
            j.segment<3>(6)=m.dt*j.head<3>();
            j.tail<6>().noalias()=m.biasJacobian.transpose()*(q.conjugate()*j.head<3>());
            gradient.noalias()+=(rho[1]*r)*j;
            normal.selfadjointView<Eigen::Lower>().rankUpdate(j,rho[1]);
            if(fresh) fresh->samples.push_back({row.factor->id,row.factor->cost,row.factor->loss,j,rho[1]});
        }
        if(g) {
            if(!gradient.allFinite()) return false;
            (*g).segment<6>(p)+=gradient.head<6>();
            (*g).segment<9>(s)+=gradient.tail<9>();
        }
        if(H) {
            if(!normal.allFinite()) return false;
            if(fresh) fresh->normal=normal;
            const Normal full=normal.selfadjointView<Eigen::Lower>();
            H->template block<6,6>(p,p)+=full.topLeftCorner<6,6>();
            H->template block<9,9>(s,s)+=full.bottomRightCorner<9,9>();
            H->template block<9,6>(s,p)+=full.bottomLeftCorner<9,6>();
            H->template block<6,9>(p,s)+=full.topRightCorner<6,9>();
        }
    }
    if(!std::isfinite(cost)) return false;
    if(next) history_=next;
    return true;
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
