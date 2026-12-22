/*
 * 中文阅读导引：
 * 两束广义射线的相对位姿：单相机中心对走中心五点法，否则走广义六点法，输出 T_S1S2。
 * 中心情形基线被归一为单位长度，仅方向可观测；非中心模型依赖已知相机中心基线提供尺度，并跳过退化的单中心最小样本。
 * 每条匹配由两半射线最近点中点计算双视角误差，要求正距离与最小视差；纯旋转应交给 RotationPoseSolver。
 * 中心解需五维秩，广义解需六维秩；上层不能把中心单位基线直接作为一米机体运动。
 */
#include <visual/pose_solver/RelativePoseSolver.hpp>
#include "PoseEstimatorAdapter.hpp"
#include "BudgetedRansac.hpp"
#include <common/TaskPool.hpp>
#include <array>
#include <mutex>
#include <glog/logging.h>
#include <PoseLib/solvers/gen_relpose_6pt.h>
#include <PoseLib/solvers/relpose_5pt.h>
#include <PoseLib/robust/ransac_impl.h>
namespace cgmli {
    namespace pose_solver {
        namespace {
// 是否中心由整批两侧原点各自重合决定，与相机数量本身无直接等价关系。
            bool singleCentrePair(const RelativePoseCorrespondences& data, double tolerance) {
                if (data.empty()) return false;
                for (const auto& m : data)
                    if ((m.ray_S1.origin - data.front().ray_S1.origin).norm() > tolerance ||
                        (m.ray_S2.origin - data.front().ray_S2.origin).norm() > tolerance) return false;
                return true;
            }
            struct RayIntersection {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW
                    Eigen::Vector3d predicted1, predicted2;
                double u,v;
            };
            class RelativePoseEstimator final : public detail::PoseEstimatorAdapter {
            public:
                RelativePoseEstimator(const RelativePoseCorrespondences& data, const PoseSolverOptions& options,
                    bool central, const RelativeSolveBudget* budget,const detail::Pose* prediction,bool rotationOnly=false)
                    : PoseEstimatorAdapter(data.size(), rotationOnly ? 3 : prediction ? 2 : central ? 5 : 6, 6, options),
                    data_(data), central_(central), prediction_(prediction),
                    centre1_(data.front().ray_S1.origin), centre2_(data.front().ray_S2.origin), budget_(budget) {
                }
                void refine_model(poselib::CameraPose* model) const {
                    PoseEstimatorAdapter::refine_model(model,budget_ ? &budget_->deadline : nullptr);
                }
// 每次最小样本取两侧射线中心和方向，中心情况五点、非中心六点。
// 非中心整批中抽到单中心相机对样本时直接跳过，该次尝试仍计入 PoseLib 停止预算。
                void generate_models(std::vector<poselib::CameraPose>* models) {
                    detail::ScopedPoseTimer timer(timing_.generationMs);
                    if(!central_ && !prediction_ && budget_) {
                        // Draw in the original PROSAC order. Independent six-point
                        // polynomial solves share workers; score in draw order.
                        if(batchCursor_==batch_.size()) {
                            for(auto& job:batch_) {
                                job.sample=drawMinimalSample();
                                job.models.clear();
                            }
                            parallelSlots(batch_.size(),4,[&](size_t i) {
                                if(!budget_->expired()) solveSample(batch_[i].sample,&batch_[i].models);
                            });
                            batchCursor_=0;
                        }
                        models->swap(batch_[batchCursor_++].models);
                        generatedModels+=models->size();
                        ++budget_->sixPointDraws;
                        return;
                    }
                    const auto& sample = drawMinimalSample();
                    if(prediction_ && sample_sz==3) {
                        // With rotation known, each correspondence supplies one
                        // plane for t. Three independent planes recover scale
                        // directly from the calibrated, non-central rig.
                        ++budget_->translationDraws;
                        const auto& R=prediction_->C();
                        Eigen::Vector3d n[3];
                        double d[3];
                        for(int k=0;k<3;++k) {
                            const auto& m=data_[sample[k]];
                            n[k]=m.ray_S1.direction.cross(R*m.ray_S2.direction);
                            const double length=n[k].norm();
                            if(length<=std::sin(options_.minParallax)) return;
                            n[k]/=length;
                            d[k]=n[k].dot(m.ray_S1.origin-R*m.ray_S2.origin);
                        }
                        const Eigen::Vector3d a=n[1].cross(n[2]);
                        const double det=n[0].dot(a);
                        if(std::abs(det)<1e-6) return;
                        const Eigen::Vector3d t=(d[0]*a+d[1]*n[2].cross(n[0])+d[2]*n[0].cross(n[1]))/det;
                        if(!t.allFinite()) return;
                        const detail::Pose pose(t,prediction_->q());
                        RayIntersection hit;
                        for(auto i:sample) if(!intersect(pose,i,hit)) return;
                        models->push_back(detail::toPoseLib(pose));
                        ++generatedModels;
                        return;
                    }
                    if(prediction_) {
                        // Each generalized epipolar plane constrains the translation:
                        // (d1 x R d2) . t = (d1 x R d2) . (o1 - R o2).
                        // Intersect two planes with the sphere of predicted travel.
                        // The two roots are proposals only. LO is free in all six
                        // dimensions and finish() still tests full metric rank.
                        const auto& R=prediction_->C();
                        Eigen::Vector3d n[2];
                        double d[2];
                        for(int k=0;k<2;++k) {
                            const auto& m=data_[sample[k]];
                            n[k]=m.ray_S1.direction.cross(R*m.ray_S2.direction);
                            const double norm=n[k].norm();
                            if(norm<=std::sin(options_.minParallax)) return;
                            n[k]/=norm;
                            d[k]=n[k].dot(m.ray_S1.origin-R*m.ray_S2.origin);
                        }
                        const Eigen::Vector3d axis=n[0].cross(n[1]);
                        const double det=axis.squaredNorm();
                        if(det<1e-12) return;
                        const Eigen::Vector3d center=(d[0]*n[1]-d[1]*n[0]).cross(axis)/det;
                        const double radius2=prediction_->r().squaredNorm()-center.squaredNorm();
                        if(!(radius2>=0)) return;
                        const Eigen::Vector3d displacement=axis*std::sqrt(radius2/det);
                        for(double sign:{1.,-1.}) {
                            const detail::Pose pose(center+sign*displacement,prediction_->q());
                            RayIntersection check;
                            if(!intersect(pose,sample[0],check) || !intersect(pose,sample[1],check)) continue;
                            models->push_back(detail::toPoseLib(pose)); ++generatedModels;
                        }
                        return;
                    }
                    solveSample(sample,models);
                    generatedModels+=models->size();
                }
                void solveSample(const detail::Indices& sample,std::vector<poselib::CameraPose>* models) const {
                    std::vector<Eigen::Vector3d> origins1(sample_sz), origins2(sample_sz),
                        bearings1(sample_sz), bearings2(sample_sz);
                    bool sampleCentral = true;
                    for (std::size_t k = 0; k < sample_sz; ++k) {
                        const auto& m = data_[sample[k]];
                        origins1[k] = m.ray_S1.origin; origins2[k] = m.ray_S2.origin;
                        bearings1[k] = m.ray_S1.direction; bearings2[k] = m.ray_S2.direction;
                        sampleCentral = sampleCentral && (origins1[k] - origins1[0]).norm() <= options_.originTolerance &&
                            (origins2[k] - origins2[0]).norm() <= options_.originTolerance;
                    }
                    std::vector<poselib::CameraPose> candidates;
                    if (central_) {
// 中心五点求解的输入顺序反转，使结果方向符合项目 T_S1S2，而不是默认的第一视图到第二视图。
                        poselib::relpose_5pt(bearings2, bearings1, &candidates);
                    }
                    else {
// A single camera pair cannot determine metric scale. Skip this minimal
// sample; PoseLib still counts the attempt in its own stopping schedule.
                        if (sampleCentral) return;
// PoseLib solves input 1 -> input 2. Swap the arrays to obtain T_S1S2.
                        poselib::gen_relpose_6pt(origins2, bearings2, origins1, bearings1, &candidates);
                    }
                    for (auto candidate : candidates) {
                        if (!detail::validModel(candidate)) continue;
                        if (central_) {
                            const double norm = candidate.t.stableNorm();
                            if (!std::isfinite(norm) || norm < 1e-12) continue;
// 五点的平移长度不可观测，先单位化相机中心基线，再加回两参考系的相机中心偏移。
// 因此返回机体平移范数不一定为 1，但相机中心之间的基线仍只是一种尺度规范。
                            const Eigen::Vector3d baseline = candidate.t / norm;
                            candidate.t = centre1_ - candidate.rotate(centre2_) + baseline;
                            if (!detail::validModel(candidate)) continue;
                        }
                        const auto pose = detail::fromPoseLib(candidate);
// 每个最小样本都必须通过双半射线正距离和视差检查后，模型才加入 RANSAC 候选池。
                        bool cheiral = true;
                        for (auto i : sample) {
                            RayIntersection intersection;
                            if (!intersect(pose, i, intersection)) { cheiral = false; break; }
                        }
                        if (!cheiral) continue;
                        models->push_back(candidate);
                    }
                }
                bool normalizeCentralPose(detail::Pose& pose) const { return constrain(pose); }
            protected:
// 两射线转换到 S1 后解最近点的正距离，再以中点评估两侧角残差；视差不足或负距离都不能提供有限点约束。
                bool intersect(const detail::Pose& pose, std::size_t index, RayIntersection& output) const {
                    const auto& m = data_[index];
                    const Eigen::Vector3d a = m.ray_S1.direction, b = pose.C() * m.ray_S2.direction;
                    const Eigen::Vector3d baseline = pose.C() * m.ray_S2.origin + pose.r() - m.ray_S1.origin;
                    if (!baseline.allFinite()) return false;
                    const double cosine = std::clamp(a.dot(b), -1.0, 1.0);
                    const double denominator = a.cross(b).squaredNorm();
                    if (!std::isfinite(denominator) || denominator < std::pow(std::sin(options_.minParallax), 2)) return false;
                    const double depth1 = (a.dot(baseline) - cosine * b.dot(baseline)) / denominator;
                    const double depth2 = (cosine * a.dot(baseline) - b.dot(baseline)) / denominator;
                    if (!std::isfinite(depth1) || !std::isfinite(depth2) ||
                        depth1 <= options_.minRayDepth || depth2 <= options_.minRayDepth) return false;
                    const Eigen::Vector3d midpoint = 0.5 * (depth1 * a + baseline + depth2 * b);
                    output.u=depth1; output.v=depth2;
                    output.predicted1 = midpoint;
                    output.predicted2 = pose.C().transpose() * (midpoint - baseline);
                    return output.predicted1.allFinite() && output.predicted2.allFinite() &&
                        output.predicted1.stableNorm() > 1e-12 && output.predicted2.stableNorm() > 1e-12;
                }
// 把两侧中点预测方向分别与实测 bearing 比角，取较大值评分，确保两侧均在阈值内。
                double angularError(const detail::Pose& pose, std::size_t index) const override {
                    RayIntersection intersection;
                    if (!intersect(pose, index, intersection)) return std::numeric_limits<double>::infinity();
                    const auto& m = data_[index];
// Both observations must satisfy the threshold, including wide-angle rays.
                    return std::max(detail::angle(intersection.predicted1.normalized(), m.ray_S1.direction),
                        detail::angle(intersection.predicted2.normalized(), m.ray_S2.direction));
                }
// 局部优化对一条对应拼接两个三维球面切向 log；各块实际各有两维自由度，无需转成针孔像平面。
                bool residualForMatch(const detail::Pose& pose, std::size_t index, Eigen::VectorXd& residual) const override {
                    RayIntersection intersection;
                    if (!intersect(pose, index, intersection)) return false;
                    Eigen::Vector3d r1, r2;
                    if (!detail::sphericalResidual(intersection.predicted1, data_[index].ray_S1.direction, r1) ||
                        !detail::sphericalResidual(intersection.predicted2, data_[index].ray_S2.direction, r2)) return false;
                    residual.resize(6); residual.head<3>() = r1; residual.tail<3>() = r2;
                    return true;
                }
                bool hasAnalyticLinearization() const override { return budget_ && !central_; }
                // Differentiate the two closest positive depths and the midpoint.
                // Pose::oplus adds translation and left-multiplies rotation only.
                bool linearizeMatch(const detail::Pose& pose,std::size_t i,Eigen::VectorXd& residual,
                                    Eigen::MatrixXd& J) const override {
                    RayIntersection hit;
                    if(!intersect(pose,i,hit)) return false;
                    const auto& m=data_[i];
                    const auto& R=pose.C();
                    const auto& a=m.ray_S1.direction;
                    const Eigen::Vector3d b=R*m.ray_S2.direction,origin=R*m.ray_S2.origin;
                    const Eigen::Vector3d l=origin+pose.r()-m.ray_S1.origin;
                    const double c=a.dot(b),det=a.cross(b).squaredNorm();
                    using Derivative=Eigen::Matrix<double,3,6>;
                    Derivative B,L;
                    B.leftCols<3>().setZero(); B.rightCols<3>()=-detail::crossMatrix(b);
                    L.leftCols<3>().setIdentity(); L.rightCols<3>()=-detail::crossMatrix(origin);
                    using Row=Eigen::Matrix<double,1,6>;
                    const Row dc=a.transpose()*B, da=a.transpose()*L, db=b.transpose()*L+l.transpose()*B;
                    const Row du=(da-c*db+(2*c*hit.u-b.dot(l))*dc)/det;
                    const Row dv=(c*da-db+(2*c*hit.v+a.dot(l))*dc)/det;
                    const Derivative first=.5*(a*du+L+b*dv+hit.v*B);
                    Derivative second=first-L;
                    second.rightCols<3>()+=detail::crossMatrix(hit.predicted1-l);
                    Eigen::Vector3d r1,r2;
                    Eigen::Matrix3d D1,D2;
                    if(!detail::sphericalLinearization(hit.predicted1,a,r1,D1) ||
                       !detail::sphericalLinearization(hit.predicted2,m.ray_S2.direction,r2,D2)) return false;
                    residual.resize(6); residual.head<3>()=r1; residual.tail<3>()=r2;
                    J.resize(6,6);
                    J.topRows<3>().noalias()=D1*first;
                    J.bottomRows<3>().noalias()=(D2*R.transpose())*second;
                    return J.allFinite();
                }
// 中心解每次优化步后重新把相机中心基线归一化，固定不可观测尺度；广义非中心解不施加这个约束。
                bool constrain(detail::Pose& pose) const override {
                    if (!central_) return true;
                    const Eigen::Vector3d baseline = pose.r() + pose.C() * centre2_ - centre1_;
                    const double norm = baseline.stableNorm();
                    if (!baseline.allFinite() || !std::isfinite(norm) || norm < 1e-12) return false;
                    const Eigen::Vector3d translation = centre1_ - pose.C() * centre2_ + baseline / norm;
                    const Eigen::Quaterniond rotation(pose.q());
                    pose.set(translation, rotation); return true;
                }
            private:
                struct Job { detail::Indices sample; std::vector<poselib::CameraPose> models; };
                std::array<Job,4> batch_;
                size_t batchCursor_=batch_.size();
                const RelativePoseCorrespondences& data_;
                bool central_;
                const detail::Pose* prediction_;
                Eigen::Vector3d centre1_, centre2_;
                const RelativeSolveBudget* budget_;
            };
        }
        void RelativePoseSolver::prepareGeneralized() {
            static std::once_flag once;
            std::call_once(once,[] {
                const auto start=std::chrono::steady_clock::now();
                // Local non-central rays. Do not draw samples from the live
                // estimator or touch camera calibration, frame IDs or tracks.
                const Eigen::Vector3d points[]={{.3,-.4,2.1},{-.6,.2,3.2},{.1,.7,4.5},
                    {.9,.5,2.8},{-.5,-.9,3.7},{.8,-.1,5.1}};
                const Eigen::Matrix3d R=Eigen::AngleAxisd(.08,Eigen::Vector3d::UnitY()).toRotationMatrix();
                const Eigen::Vector3d t(.13,-.02,.05);
                std::vector<Eigen::Vector3d> p1(6),p2(6),x1(6),x2(6);
                for(int i=0;i<6;++i) {
                    p1[i]=Eigen::Vector3d(.2*(i%2),0.,0.);
                    p2[i]=Eigen::Vector3d(.2*((i/2)%2),0.,0.);
                    x1[i]=(points[i]-p1[i]).normalized();
                    x2[i]=(R*points[i]+t-p2[i]).normalized();
                }
                parallelSlots(4,4,[&](size_t) {
                    std::vector<poselib::CameraPose> unused;
                    poselib::gen_relpose_6pt(p1,x1,p2,x2,&unused);
                });
                LOG(INFO)<<"[Timing][SixPointWarmup] total_ms="<<
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            });
        }
        PoseSolverResult RelativePoseSolver::solve(const RelativePoseCorrespondences& correspondences,
            const kinematics::Transformation* initialT_S1S2) const {
            return solve(correspondences,initialT_S1S2,nullptr);
        }
        PoseSolverResult RelativePoseSolver::solve(const RelativePoseCorrespondences& correspondences,
            const kinematics::Transformation* initialT_S1S2, const RelativeSolveBudget* budget) const {
            PoseSolverResult result;
            if (!detail::validOptions(options_) || (initialT_S1S2 && !detail::validPose(*initialT_S1S2))) return result;
            auto data = correspondences;
            for (auto& m : data)
                if (!detail::normalizeRay(m.ray_S1) || !detail::normalizeRay(m.ray_S2)) return result;
// 整批相机中心对决定样本大小和最终需要的秩：中心要求五维，广义要求六维。
            const bool central = singleCentrePair(data, options_.originTolerance);
            const std::size_t sampleSize = central ? 5 : 6;
            if (data.size() < std::max(sampleSize, options_.minInliers)) {
                result.status = SolverStatus::InsufficientCorrespondences; return result;
            }
            const bool guided=budget && budget->inertialProposals && !budget->recovery && !central &&
                initialT_S1S2 && initialT_S1S2->r().norm()>options_.originTolerance;
            // Minimal draw size changes only the RANSAC proposal and confidence
            // schedule. Require at least six final inliers for a generalized pose.
            auto checked=options_;
            checked.minInliers=std::max(sampleSize,options_.minInliers);
            RelativePoseEstimator estimator(data,checked,central,budget,guided?initialT_S1S2:nullptr);
            poselib::CameraPose best;
            auto ransacOptions = options_.ransac;
            ransacOptions.score_initial_model = initialT_S1S2 != nullptr;
            if (initialT_S1S2) {
                detail::Pose prior(*initialT_S1S2);
// 初始预测基线为零时无法单位化中心平移，只取消初始模型评分，仍继续五点随机求解。
                if (!estimator.normalizeCentralPose(prior)) {
// A zero-baseline IMU prior cannot seed central translation, but RANSAC
// can still find a valid five-point hypothesis without that prior.
                    ransacOptions.score_initial_model = false;
                }
                else best = detail::toPoseLib(prior);
            }
            if(guided && !budget->expired()) {
                auto verified=estimator.verifyPrediction(best,6,true,&budget->deadline);
                if(verified.success()) return verified;
            }
            if(guided) {
                const auto stats=detail::runMotionRansac(estimator,ransacOptions,&best,*budget);
                return estimator.finish(best,stats,6,true);
            }
            if(budget && budget->inertialRotation && !central && initialT_S1S2 && !budget->expired()) {
                RelativePoseEstimator gyro(data,checked,false,budget,initialT_S1S2,true);
                auto gyroOptions=ransacOptions;
                gyroOptions.score_initial_model=false;
                poselib::CameraPose seed;
                const auto stats=detail::runMotionRansac(gyro,gyroOptions,&seed,*budget);
                if(stats.num_inliers>=checked.minInliers) {
                    auto candidate=gyro.finish(seed,stats,6,true);
                    if(candidate.success() && candidate.inlierRatio>=budget->requiredInlierRatio)
                        return candidate;
                }
            }
            const auto stats = budget
                ? detail::runBudgetedRansac(estimator,ransacOptions,&best,*budget,
                    std::max(sampleSize,options_.minInliers),!central)
                : poselib::ransac<RelativePoseEstimator>(estimator,ransacOptions,&best);
// 中心输出 translationScaleObservable=false；广义输出 true 的前提还包含最终可观测秩验收成功。
            return estimator.finish(best, stats, central ? 5 : 6, !central);
        }
    }
}
