// 阅读导引：准备点面约束、静止建图启动与退休几何提交；地图查询在 W，缓存点云在锚点 L。
// 本文件不修改后端状态：prepare 只产生值对象，pending 检查接受状态，commit 由流水线决定退休时机。
#include "LocalMap.hpp"
#include "HashMapCapacity.hpp"
#include <backend/LeftSE3Manifold.hpp>
#include <factor/ImuError.hpp>
#include <ceres/cost_function.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace cgmli::lidar {
TranslationSupport translationSupport(const Eigen::Matrix3d& information) {
    TranslationSupport result;
    if(!information.allFinite()) return result;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(information);
    if(eigen.info()!=Eigen::Success || eigen.eigenvalues()[2]<=0) return result;
    const auto& values=eigen.eigenvalues();
    result.ratio=std::max(0.,values[0]/values[2]);
    // A single wall has a 2-D nullspace. Do not invent a unique pipe axis.
    if(values[1]>.05*values[2]) result.axis=eigen.eigenvectors().col(0);
    return result;
}

double TranslationSupport::huberScale(const Eigen::Vector3d& normal,double visualConfidence) const {
    if(!weak() || !(visualConfidence>0)) return 1.5;
    // Only attenuate the tails of high-leverage axial returns. Preserve
    // sub-sigma evidence, lateral wall geometry and the unscaled NIS gate.
    const double axial=normal.dot(axis);
    const double leverage=std::min(1.,axial*axial/std::max(.01,ratio));
    return 1.5-.5*leverage*(1.-ratio/.05)*std::min(1.,visualConfidence);
}

namespace {
constexpr size_t minimumMatches=16;
constexpr size_t maximumCloudPoints=5500;
constexpr size_t maximumDisplayScanPoints=60000;
constexpr size_t normalBucketCount=13;

Eigen::Vector3d xyz(const Point& p) { return {p.x,p.y,p.z}; }

// 按法向绝对夹角分入 13 个无向方向桶，n 与 -n 等价；用于平衡观测方向，降低单一墙面占满因子预算。
size_t normalBucket(const Eigen::Vector3d& normal) {
    // Axes, face diagonals, and body diagonals of a cube, with opposite signs identified.
    static const std::array<Eigen::Vector3d,normalBucketCount> directions=[] {
        std::array<Eigen::Vector3d,normalBucketCount> axes{{
            {1,0,0},{0,1,0},{0,0,1},
            {1,1,0},{1,-1,0},{1,0,1},{1,0,-1},{0,1,1},{0,1,-1},
            {1,1,1},{1,1,-1},{1,-1,1},{1,-1,-1}}};
        for(auto& axis:axes) axis.normalize();
        return axes;
    }();
    size_t best=0;
    double alignment=0;
    for(size_t i=0;i<directions.size();++i) {
        const double dot=std::abs(normal.dot(directions[i]));
        if(dot>alignment) { best=i; alignment=dot; }
    }
    return best;
}

}

namespace {
// 从配置复制米制体素/搜索/噪声参数，角噪声为弧度、平面特征值为 m²；
// 检查容量、层级、平面厚度/比例和启动时长的可用范围，配置不满足即抛异常。
hashvoxel::Options mapOptions(const LidarParameters& p) {
    hashvoxel::Options o;
    o.rootSize=p.voxel_size_m;o.maxLevel=p.voxel_max_level;o.capacity=p.voxel_initial_capacity;
    o.slots=detail::hashSlotsFor(o.capacity);
    if(p.map_pool_budget_mib<1) throw std::invalid_argument("LiDAR map_pool_budget_mib must be positive");
    o.poolBudgetBytes=uint64_t(p.map_pool_budget_mib)*1024*1024;
    o.allowedError=p.voxel_allowed_error_m;o.radius=p.map_radius_m;
    o.rangeSigma=p.lidar_range_sigma_m;o.angleSigma=p.lidar_angle_sigma_rad;
    o.mapSigma=p.map_uncertainty_floor_m;o.residualSigma=p.point_plane_sigma_m;
    o.searchMin=p.plane_search_radius_min_m;o.searchRatio=p.plane_search_range_ratio;o.searchMax=p.plane_search_radius_max_m;o.nis=p.nis_threshold;
    o.minimumPlanePoints=p.plane_min_points;o.maximumPlaneEigenvalue=p.plane_max_eigenvalue_m2;
    o.maximumPlaneEigenvalueRatio=p.plane_max_eigenvalue_ratio;
    if(p.voxel_initial_capacity<16||p.voxel_max_level<0||p.voxel_max_level>3
       ||!(o.rootSize>=0.05)||!(o.allowedError>0)||!std::isfinite(o.radius)||!(o.radius>0)||!(o.rangeSigma>0)||!(o.angleSigma>0)
       ||!(o.residualSigma>0)||!(o.mapSigma>0)||!(o.searchMin>0)||o.searchMax<o.searchMin||o.searchMax>1.5
       ||o.searchRatio<0||!(o.nis>0)||p.max_plane_points<16||!(p.map_motion_error_limit_m>0)
       ||o.minimumPlanePoints<6||!std::isfinite(o.maximumPlaneEigenvalue)||!(o.maximumPlaneEigenvalue>0)
       ||!std::isfinite(o.maximumPlaneEigenvalueRatio)||!(o.maximumPlaneEigenvalueRatio>0)||o.maximumPlaneEigenvalueRatio>=1
       ||!std::isfinite(p.bootstrap_static_duration_s)||p.bootstrap_static_duration_s<0.5)
        throw std::invalid_argument("Invalid LiDAR hierarchical map options");
    return o;
}
hashvoxel::Vec pod(const Eigen::Vector3d& p) {return {p.x(),p.y(),p.z()};}
Eigen::Vector3d eigen(hashvoxel::Vec p) {return {p.x,p.y,p.z};}
hashvoxel::Mat matrixPod(const Eigen::Matrix3d& p) {hashvoxel::Mat m;for(int i=0;i<3;++i) for(int j=0;j<3;++j) m(i,j)=p(i,j);return m;}
Eigen::Matrix3d eigen(hashvoxel::Mat p) {Eigen::Matrix3d m;for(int i=0;i<3;++i) for(int j=0;j<3;++j) m(i,j)=p(i,j);return m;}
constexpr bool cudaBackend=
#ifdef CGMLI_ENABLE_CUDA_ORB
    true;
#else
    false;
#endif

// 为启动窗口选取两侧夹持 IMU 样本，调用 ImuError 静止检验并保存均值。
// 只检查连续时间区间的静止证据，不以单帧地图形状替代运动检测。
BootstrapSupport stationarySupport(const VirtualFrame& frame,const ImuMeasurementDeque& samples,const ImuParameters& imu) {
    BootstrapSupport support;support.beginNs=int64_t(frame.anchor.time.toNSec());support.endNs=int64_t(frame.end.toNSec());
    support.reason="missing IMU coverage";
    if(support.endNs<=support.beginNs)return support;
    ImuMeasurementDeque interval;const ImuMeasurement* bracket=nullptr;
    for(const auto& m:samples) {
        if(m.timeStamp<frame.anchor.time) {bracket=&m;continue;}
        if(interval.empty()&&bracket)interval.push_back(*bracket);
        interval.push_back(m);if(m.timeStamp>=frame.end)break;
    }
    if(interval.empty()||interval.front().timeStamp>frame.anchor.time||interval.back().timeStamp<frame.end)return support;
    cgmli::ceres::ImuStationarityOptions options;
    options.minimumSamples=3;options.minimumDuration=(frame.end-frame.anchor.time).toSec();
    options.subwindowDuration=std::min(options.subwindowDuration,options.minimumDuration);
    options.subwindowStep=std::min(options.subwindowStep,options.subwindowDuration);
    options.maximumSampleGap=imu.max_sample_gap;options.gravity=imu.g;
    options.accelBias=frame.anchor.accelBias;options.gyroBiasPrior=frame.anchor.gyroBias;
    options.maximumAccelStd=.2;options.maximumGyroStd=.01;options.maximumMeanAngularSpeed=.01;
    cgmli::ceres::ImuStationarityStatistics statistics;kinematics::Transformation unused;
    support.stationary=cgmli::ceres::ImuError::initPose(interval,unused,options,&statistics);
    support.meanAccel=statistics.meanAccel;support.meanGyro=statistics.meanGyro;support.reason=statistics.reason;
    return support;
}
}
LocalMap::LocalMap(const LidarParameters& p,const ImuParameters& imu,bool display)
    :parameters_(p),imu_(imu),T_BL_(imu.T_BS*p.T_SL),retainDisplayClouds_(display),options_(mapOptions(p)),map_(options_,cudaBackend) {}

// 准备流程：固定时钟成员关系→去畸变→同索引抽样/协方差→地图查询→去重分桶→因子与信息矩阵。
// bootstrap 先返回几何和静止证据，不要求已有平面；常规路径只读取退休地图。
std::optional<MapUpdate> LocalMap::prepare(VirtualFrame frame,const ImuMeasurementDeque& samples,
    const backend::StateEstimate& state,const Calibration* calibration,bool captureDebug,bool directional) const {
    const bool online=parameters_.online_calibration.enabled();
    const auto reference=calibration?*calibration:Calibration{T_BL_,parameters_.td_lidar_s};
// 时间偏移估计时，先按初始区间成员关系去掉两端最大允许偏移的边缘点，
// 再用参考偏移去畸变；这样优化时间偏移时不必改变点属于哪个虚拟帧。
    if(parameters_.online_calibration.estimate_td_lidar) {
        // Epoch membership stays fixed to the initial clock correction. Points
        // close to either edge cannot safely support every admissible time offset.
        const auto margin=std::llround(parameters_.online_calibration.max_td_deviation_s*1e9);
        const auto begin=int64_t(frame.anchor.time.toNSec())-frame.offsetNs+margin;
        const auto end=int64_t(frame.end.toNSec())-frame.offsetNs-margin;
        frame.raw.erase(std::remove_if(frame.raw.begin(),frame.raw.end(),[&](const Point& p) {
            return p.timestampNs<begin || p.timestampNs>=end;
        }),frame.raw.end());
    }
    frame.offsetNs=std::llround(reference.offsetSeconds*1e9);
    MapUpdate update;
    update.calibration=reference;
    update.seed=state;
    update.bootstrap=!ready();
    if(update.bootstrap)update.bootstrapSupport=stationarySupport(frame,samples,imu_);
    if(captureDebug) {update.debug.emplace();update.debug->origin=state.T_WB.r();}
    // Visualization shares the very same explicit deskew. Downsample AFTER it,
    // keeping the selected raw point, timestamp, derivatives and covariance aligned.
    // Startup geometry must not inherit the tracking budget: decimating scan
    // order can make mixed surfaces look planar. Fit the full static interval.
// 静止启动使用完整点集防止扫描序列抽样把混合表面伪装成平面；追踪限制求解点数，
// 显示可用更高预算，但抽样必须同步 raw、去畸变点、协方差及每点导数。
    const size_t cloudBudget=update.bootstrap?frame.raw.size():maximumCloudPoints;
    const size_t deskewBudget=update.bootstrap?frame.raw.size():(captureDebug&&retainDisplayClouds_?maximumDisplayScanPoints:maximumCloudPoints);
    if(frame.raw.size()>deskewBudget) {
        const auto n=frame.raw.size();
        for(size_t i=0;i<deskewBudget;++i) frame.raw[i]=frame.raw[i*n/deskewBudget];
        frame.raw.resize(deskewBudget);
    }
    std::vector<PointBiasJacobian> biasJacobians;
    std::vector<PointTimeMotion> timeMotion;
// T_BS把IMU S送到机体B，所以在线T_BL换成T_SL=T_BS^-1·T_BL。
// 去畸变积分用S系位姿，地图/后端用B系位姿；不要把这两套外参方向混用。
    const auto T_SL=calibration?imu_.T_BS.inverse()*reference.T_BL:parameters_.T_SL;
    if(!deskew(frame,samples,imu_,T_SL,update.cloud,update.bootstrap?nullptr:&biasJacobians,
        &timeMotion)) return std::nullopt;
    if(update.debug) {
        auto& debug=*update.debug;
        const size_t samplesToDraw=std::min<size_t>(maximumDisplayScanPoints,update.cloud.size());
        debug.points.reserve(samplesToDraw);
        const auto T_WL=state.T_WB*reference.T_BL;
        for(size_t i=0;i<samplesToDraw;++i) {
            const Eigen::Vector3d p=xyz(update.cloud[i*update.cloud.size()/samplesToDraw]);
            if(p.squaredNorm()<=parameters_.map_radius_m*parameters_.map_radius_m) debug.points.push_back((T_WL.q()*p+T_WL.r()).cast<float>());
        }
    }
    if(update.cloud.size()>cloudBudget) {
        const auto n=update.cloud.size();
        for(size_t i=0;i<cloudBudget;++i) {
            const auto from=i*n/cloudBudget;
            update.cloud[i]=update.cloud[from];frame.raw[i]=frame.raw[from];timeMotion[i]=timeMotion[from];
            if(!update.bootstrap) biasJacobians[i]=biasJacobians[from];
        }
        update.cloud.resize(cloudBudget);frame.raw.resize(cloudBudget);timeMotion.resize(cloudBudget);
        if(!update.bootstrap) biasJacobians.resize(cloudBudget);
    }
// 测量噪声先在原始射线方向建模，再经发射时姿态与外参转至锚点 L。
// maximumRange/maximumDt 是后续入图时估算一次去畸变近似误差的保守尺度。
    const Eigen::Matrix3d R_BW=state.T_WB.q().conjugate().toRotationMatrix();
    const Eigen::Matrix3d R_LW=(state.T_WB*reference.T_BL).C().transpose();
    update.cloudCovariance.reserve(update.cloud.size());
    const Eigen::Matrix3d R_SL=T_SL.C();
    for(size_t i=0;i<update.cloud.size();++i) {
        const auto raw=xyz(frame.raw[i]);
        const auto covariance=hashvoxel::measurementCovariance(pod(raw),matrixPod(R_LW*timeMotion[i].R_WS*R_SL),options_);
        update.cloudCovariance.push_back(eigen(covariance).cast<float>());
        update.maximumRange=std::max(update.maximumRange,raw.norm());
        update.maximumDt=std::max(update.maximumDt,double(frame.raw[i].timestampNs+frame.offsetNs-int64_t(frame.anchor.time.toNSec()))*1e-9);
    }

// 标定缓存把发射时IMU姿态先换成发射时B轴，再相对锚点B存储；速度导数也转到锚点B。
// 这些都是每点一阶运动，后续标定变化不触发新的IMU积分。
    if(online) {
        update.cloudMotion.reserve(frame.raw.size());
        const Eigen::Matrix3d R_SB=imu_.T_BS.C().transpose();
        for(size_t i=0;i<frame.raw.size();++i) update.cloudMotion.push_back({xyz(frame.raw[i]).cast<float>(),
            (R_BW*timeMotion[i].pointVelocityWorld).cast<float>(),(R_BW*timeMotion[i].R_WS*R_SB).cast<float>()});
    }
    if(update.bootstrap) return update;

// 候选先按地图面 key（含层级）去重，每面只保留 score 更小的点，避免将同一个不确定平面
// 重复当作独立观测；随后按无向法线方向分桶，每轮为非空桶公平分配因子名额。
    struct Candidate {
        size_t index;
        hashvoxel::Association plane;
        Eigen::Vector3d world;
        hashvoxel::Key planeKey;
        double nis,invSigma;
    };
    std::array<std::vector<Candidate>,normalBucketCount> buckets;
    const size_t budget=size_t(parameters_.max_plane_points);
    // Sample across the whole scan to build a pool larger than the solver budget.
    const size_t stride=std::max<size_t>(1,update.cloud.size()/(4*budget));
    struct KeyHash {size_t operator()(hashvoxel::Key key) const {return size_t(hashvoxel::hash(key));}};
    std::unordered_map<hashvoxel::Key,size_t,KeyHash> byPlane;
    std::vector<Candidate> unique;
    const auto recordAssociation=[&](const Candidate& candidate,std::optional<size_t> index) {
        if(!update.debug) return;
        const auto& plane=candidate.plane;
        const auto& key=candidate.planeKey;
        update.debug->associations.push_back({candidate.world,eigen(plane.mean),eigen(plane.normal),
            {key.x,key.y,key.z},plane.support,candidate.nis,index});
    };
    std::vector<hashvoxel::Query> queries;
    std::vector<size_t> queryIndices;
    const auto queryCount=(update.cloud.size()+stride-1)/stride;
    queries.reserve(queryCount); queryIndices.reserve(queryCount);
    unique.reserve(queryCount); byPlane.reserve(queryCount);
    const Eigen::Matrix3d R_WL=(state.T_WB*reference.T_BL).C();
// 在当前种子位姿将锚点L点变到W，再把同索引协方差旋到W。
// 排除半米内、地图半径外以及超大/非有限坐标；原始射线量程单独提供给距离相关搜索半径。
    for(size_t i=0;i<update.cloud.size();i+=stride) {
        const Eigen::Vector3d local=xyz(update.cloud[i]);
        if(local.squaredNorm()>parameters_.map_radius_m*parameters_.map_radius_m || local.squaredNorm()<0.25) continue;
        const Eigen::Vector3d world=state.T_WB.q()*(reference.T_BL.q()*local+reference.T_BL.r())+state.T_WB.r();
        if(!world.allFinite()||world.cwiseAbs().maxCoeff()>1e6) continue;
        queries.push_back({pod(world),matrixPod(R_WL*update.cloudCovariance[i].cast<double>()*R_WL.transpose()),xyz(frame.raw[i]).norm()});queryIndices.push_back(i);
    }
// HashVoxel 查询已经执行空间范围、切向支撑与 NIS 门控；found=false 可能仍带最近拒绝面用于调试。
// 这里不再重新搜索/改变对应，而是保存冻结平面与白化尺度。
    const auto associations=map_.query(queries);
    for(size_t q=0;q<associations.size();++q) {
        const auto& plane=associations[q];
        if(!plane.found) {
            if(plane.support) recordAssociation({queryIndices[q],plane,eigen(queries[q].point),
                plane.key,plane.nis,1/std::sqrt(plane.variance)},std::nullopt);
            continue;
        }
        const auto i=queryIndices[q];const auto world=eigen(queries[q].point);
        Candidate candidate{i,plane,world,plane.key,plane.nis,1/std::sqrt(plane.variance)};
        const auto entry=byPlane.emplace(plane.key,unique.size());
        if(entry.second) unique.push_back(candidate);
        else if(plane.score<unique[entry.first->second].plane.score) unique[entry.first->second]=candidate;
    }
    // One retained factor per map surface, including its hierarchy level. Avoid
    // multiplying the same uncertain target plane into independent observations;
    // fine surfaces in a mixed root cell can still contribute different normals.
    for(const auto& candidate:unique) buckets[normalBucket(eigen(candidate.plane.normal))].push_back(candidate);
    for(auto& bucket:buckets) std::sort(bucket.begin(),bucket.end(),[](const auto& a,const auto& b) {return a.index<b.index;});

    // Give each populated direction one slot per pass and reuse slots from exhausted buckets.
    std::array<size_t,normalBucketCount> quota{};
    size_t allocated=0;
// 配额循环逐轮给每个仍有候选的法向桶一个名额；空桶/耗尽桶释放预算供其他方向继续用。
// 少于16个分配名额即返回不含因子的update，不勉强用极少约束给出地图支持。
    while(allocated<budget) {
        const size_t previous=allocated;
        for(size_t i=0;i<buckets.size() && allocated<budget;++i) {
            if(quota[i]>=buckets[i].size()) continue;
            ++quota[i];
            ++allocated;
        }
        if(allocated==previous) break;
    }
    if(allocated<minimumMatches) return update;
    // 72 bytes per tracked point, at most 396000 bytes. Keep no raw IMU or
    // additional cloud copy. Bootstrap uses a single stationary pose instead.
    update.rawBeginNs=int64_t(frame.anchor.time.toNSec())-frame.offsetNs;
    update.cloudBias.reserve(biasJacobians.size());
    for(const auto& J:biasJacobians)update.cloudBias.push_back(J.cast<float>());

    // Examine all distinct, NIS-gated surfaces before subsampling. In a
    // tube, keep measurable seams/cross sections inside each time stratum.
    TranslationSupport support;
    if(directional && unique.size()>allocated) {
        Eigen::Matrix3d scatter=Eigen::Matrix3d::Zero();
        for(const auto& candidate:unique) {
            const Eigen::Vector3d n=candidate.invSigma*eigen(candidate.plane.normal);
            scatter.noalias()+=n*n.transpose();
        }
        support=translationSupport(scatter);
    }
    const bool selectAxial=directional && support.weak() && !support.axis.isZero();
    std::vector<const Candidate*> selected;
    selected.reserve(allocated);
    for(size_t i=0;i<buckets.size();++i) {
        const auto& bucket=buckets[i];
        for(size_t j=0;j<quota[i];++j) {
// 每个桶在扫描索引上取等分区间中点，避免只选扫描开头；最终再按原点索引排序。
// 方向均衡与时间均匀抽样作用于已过门控且逐面去重的候选，不能替代前面的概率准入。
            const auto* chosen=&bucket[(2*j+1)*bucket.size()/(2*quota[i])];
            if(selectAxial) {
                const auto axialInformation=[&](const Candidate& c) {
                    const double axial=support.axis.dot(eigen(c.plane.normal));
                    if(axial*axial<=.05 || c.plane.nis>1.) return 0.;
                    return axial*axial*c.invSigma*c.invSigma/(1.+c.plane.nis);
                };
                double best=axialInformation(*chosen);
                // Round boundaries to nearest: the original midpoint always
                // belongs to its own interval, even for non-integer strides.
                const auto edge=[&](size_t x) { return (2*x*bucket.size()+quota[i])/(2*quota[i]); };
                for(size_t k=edge(j);k<edge(j+1);++k) {
                    const double score=axialInformation(bucket[k]);
                    if(score>best) { chosen=&bucket[k]; best=score; }
                }
            }
            selected.push_back(chosen);
        }
    }
    std::sort(selected.begin(),selected.end(),[](const Candidate* a,const Candidate* b) {
        return a->index<b->index;
    });

// 由种子世界点减去初始位置/速度贡献，并加回积分中扣掉的重力位移，得到优化用 body。
// 因子可在固定对应下优化姿态、速度和偏置；IMU 到 B 的杆臂让初始机体速度也有 bg 敏感度。
    const Eigen::Vector3d velocity=state.speedBias.head<3>();
    const Eigen::Matrix3d leverBias=backend::skew(imu_.T_BS.r())*imu_.T_BS.C();
    Eigen::Matrix<double,6,6> information=Eigen::Matrix<double,6,6>::Zero();
    update.matches.reserve(allocated);
    for(const auto* candidate:selected) {
        const size_t i=candidate->index;
        const auto& p=candidate->world;
        const auto& plane=candidate->plane;
        const double dt=double(frame.raw[i].timestampNs+frame.offsetNs-int64_t(frame.anchor.time.toNSec()))*1e-9;
        const Eigen::Vector3d gravityCorrection=0.5*imu_.g*dt*dt*state.gravityDirection;
        // Strip the seed velocity and gravity. Cache the partial IMU motion
        // and its bias derivatives so Ceres can update pose, velocity and biases
        // without rebuilding the cloud or changing plane correspondences.
        const Eigen::Vector3d body=R_BW*(p-state.T_WB.r()-velocity*dt+gravityCorrection);
        PointBiasJacobian jacobian=R_BW*biasJacobians[i];
// bg还改变由IMU传感器速度换算到机体原点的杆臂速度；此dt项补偿B/S参考点不同，
// 其余逐点积分偏置导数先从W转为锚点B。
        jacobian.leftCols<3>()+=dt*leverBias;
        PlaneMatch m{frame.raw[i],body,eigen(plane.normal),eigen(plane.mean),jacobian,state.speedBias.tail<6>(),dt,candidate->invSigma,imu_.g};
        m.estimateGravity=imu_.estimate_gravity_direction;m.gravityDirection=state.gravityDirection;
        if(online) {
            const Eigen::Vector3d gravityRate=imu_.g*dt*state.gravityDirection;
            m.calibrationMotion=PlaneMatch::CalibrationMotion{R_BW*timeMotion[i].R_WS*imu_.T_BS.C().transpose(),
                reference.T_BL.q()*xyz(m.raw)+reference.T_BL.r(),
                R_BW*(timeMotion[i].pointVelocityWorld-velocity+gravityRate),reference.offsetSeconds};
        }
        recordAssociation(*candidate,update.matches.size());
        Eigen::Matrix<double,6,1> J;
        J<<m.normal,(state.T_WB.q()*body).cross(m.normal);
        information.noalias()+=m.invSigma*m.invSigma*J*J.transpose();
        update.matches.push_back(m);
    }
// 用白化平移/旋转观测行累计 6×6 信息矩阵，按 max(1,最大特征值·1e-5) 判秩。
// 秩描述该批几何约束方向覆盖，minimumInformation 供入图时进一步拒绝弱约束。
    update.translation=translationSupport(information.topLeftCorner<3,3>());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eigen(information,Eigen::EigenvaluesOnly);
    if(eigen.info()==Eigen::Success) {update.minimumInformation=eigen.eigenvalues().minCoeff();update.rank=size_t((eigen.eigenvalues().array()>
        std::max(1.0,eigen.eigenvalues().maxCoeff()*1e-5)).count());}
    return update;
}

// 基本支持只看至少16匹配及可配置的满秩要求；pending的qualityPassed另强制完整六维信息与幸存比例，
// 因此hasMappingSupport为true并不保证最终退休提交可入图。
bool LocalMap::hasMappingSupport(const MapUpdate& update) const {
    return update.matches.size()>=minimumMatches && (!parameters_.enforce_full_rank_for_mapping || update.rank==6);
}

// 先在 accepted 状态复评每条白化残差，r²<=NIS 阈值才作为幸存信息行。
// 质量要求原匹配支持、原最小信息>1、前后均满秩、至少16条幸存且保留率>=75%，
// 然后移动几何；待退休包不携带可重新求残差的 PlaneMatch。
PendingMapCommit LocalMap::pending(MapUpdate&& u,const backend::StateEstimate& accepted,const Calibration* calibration) const {
    PendingMapCommit p;
    p.seed=u.seed;p.calibration=u.calibration;p.bootstrap=u.bootstrap;p.rank=u.rank;p.bootstrapSupport=u.bootstrapSupport;
    p.maximumRange=u.maximumRange;p.maximumDt=u.maximumDt;p.admitted=u.matches.size();
    Eigen::Matrix<double,6,6> information=Eigen::Matrix<double,6,6>::Zero();
// 按接受解重算残差，未通过后验NIS者保留零informationRow占位，维持与原匹配/因子顺序对齐。
// 幸存者的杠杆项先剥离显式速度、重力，再生成白化位姿信息行，供退休时元数据检查。
    for(const auto& m:u.matches) {
        const auto r=m.residual(accepted.T_WB,accepted.speedBias,calibration,&accepted.gravityDirection);
        Eigen::Matrix<double,6,1> row=Eigen::Matrix<double,6,1>::Zero();
        if(std::isfinite(r)&&r*r<=parameters_.nis_threshold) {
            ++p.survivors;const auto point=m.worldPoint(accepted.T_WB,accepted.speedBias,calibration,&accepted.gravityDirection);
            const double dt=m.dt+(m.calibrationMotion&&calibration?calibration->offsetSeconds-m.calibrationMotion->referenceOffset:0);
            Eigen::Vector3d lever=point-accepted.T_WB.r()-accepted.speedBias.head<3>()*dt;lever+=0.5*m.gravity*dt*dt*accepted.gravityDirection;
            row<<m.normal,lever.cross(m.normal);row*=m.invSigma;
            information.noalias()+=row*row.transpose();
        }
        p.informationRows.push_back(row);
    }
    p.translation=translationSupport(information.topLeftCorner<3,3>());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> spectrum(information,Eigen::EigenvaluesOnly);
    p.rank=spectrum.info()==Eigen::Success?size_t((spectrum.eigenvalues().array()>std::max(1.0,spectrum.eigenvalues().maxCoeff()*1e-5)).count()):0;
    p.qualityPassed=hasMappingSupport(u)&&u.minimumInformation>1&&u.rank==6&&p.rank==6&&p.survivors>=minimumMatches&&p.survivors*4>=p.admitted*3;
    p.cloudBias=std::move(u.cloudBias);p.rawBeginNs=u.rawBeginNs;
    p.cloud=std::move(u.cloud);p.covariance=std::move(u.cloudCovariance);p.cloudMotion=std::move(u.cloudMotion);
    return p;
}
size_t LocalMap::commit(const MapUpdate& update,const backend::StateEstimate& state,const Calibration* calibration) {
    auto copy=update;
    // Reference/test convenience; production prepare() always supplies point covariances.
    if(copy.cloudCovariance.empty()) for(const auto& point:copy.cloud)
        copy.cloudCovariance.push_back(eigen(hashvoxel::measurementCovariance(pod(xyz(point)),hashvoxel::identity(),options_)).cast<float>());
    return commit(pending(std::move(copy),state,calibration),state,calibration);
}
// 最终入图门：检查数组对齐/数值；启动走连续静止证据，追踪走质量快照、满秩与传感器健康；
// 再检查速度/偏置/姿态/重力变化造成的去畸变误差及外参变化幅度，最后才放置世界几何。
size_t LocalMap::commit(const PendingMapCommit& update,const backend::StateEstimate& state,const Calibration* calibration) {
    if((!update.bootstrap && update.cloudBias.size()!=update.cloud.size())
        ||update.covariance.size()!=update.cloud.size()||(!update.cloudMotion.empty()&&update.cloudMotion.size()!=update.cloud.size())
        ||!state.T_WB.T().allFinite()||!state.speedBias.allFinite()
        ||!state.gravityDirection.allFinite()||!update.seed.gravityDirection.allFinite()
        ||(calibration&&(!calibration->T_BL.T().allFinite()||!std::isfinite(calibration->offsetSeconds)))) return 0;
    if(update.bootstrap) {
// 已完成启动则拒绝迟到的启动包；更老/重放的时间区间也不能增加静止时长或重置更新的启动状态。
        if(ready())return 0;
        const auto& support=update.bootstrapSupport;
        // A replayed/older pending update cannot add time, support or reset a newer interval.
        if(bootstrapReference_&&support.beginNs<bootstrapEndNs_)return 0;
        if(!support.stationary||support.endNs<=support.beginNs||update.cloud.size()<128
            ||!support.meanAccel.allFinite()||!support.meanGyro.allFinite()||state.speedBias.head<3>().norm()>.02) {
            resetBootstrap(support.stationary?"invalid cloud or nonzero bootstrap velocity":support.reason);return 0;
        }
// 已有启动参考时要求窗口无缝衔接、位移<=2cm、旋转<=0.2°、标定不变，
// 且与此前所有区间的 IMU 均值一致；不一致则重置并从当前可用静止区间重新累计。
        if(bootstrapReference_) {
            const auto& ref=*bootstrapReference_;
            bool consistent=support.beginNs==bootstrapEndNs_
                &&(state.T_WB.r()-ref.T_WB.r()).norm()<=.02
                &&state.T_WB.q().angularDistance(ref.T_WB.q())<=.2*3.141592653589793/180
                &&update.calibration.T_BL.q().angularDistance(bootstrapCalibration_.T_BL.q())<1e-9
                &&(update.calibration.T_BL.r()-bootstrapCalibration_.T_BL.r()).norm()<1e-9
                &&std::abs(update.calibration.offsetSeconds-bootstrapCalibration_.offsetSeconds)<1e-9;
            for(const auto& previous:bootstrapImuMeans_)consistent=consistent
                &&(support.meanAccel-previous.meanAccel).norm()<=.10&&(support.meanGyro-previous.meanGyro).norm()<=.01;
            if(!consistent)resetBootstrap("cloud gap, motion, inconsistent IMU means or changed calibration");
        }
    } else if(!update.qualityPassed||update.rank!=6||state.lidar==backend::SensorHealth::Invalid) return 0;
    // One-deskew approximation is valid only while within a bounded motion
    // correction. Never silently re-deskew or insert inconsistent cached geometry.
// 按最大点时间与量程把速度、加计偏置、陀螺偏置、姿态/重力方向变化换算为米制误差上界。
// 超过 map_motion_error_limit_m 即拒绝复用缓存几何，不在退休阶段悄悄重做去畸变。
    const auto change=state.speedBias-update.seed.speedBias;
    const double T=update.maximumDt;
    const double motionError=change.head<3>().norm()*T+0.5*change.tail<3>().norm()*T*T
        +(update.maximumRange+imu_.T_BS.r().norm())*change.segment<3>(3).norm()*T
        +0.5*imu_.g*T*T*(state.T_WB.q().angularDistance(update.seed.T_WB.q())
            +(state.gravityDirection-update.seed.gravityDirection).norm());
    if(motionError>parameters_.map_motion_error_limit_m) {
        if(update.bootstrap)resetBootstrap("bootstrap deskew correction exceeded motion limit");return 0;
    }
    const auto& reference=update.calibration;
// 启动不接受去畸变后标定变化；追踪允许有限一阶修正，但超过0.1rad、0.1m或5ms即拒绝。
// 这些界限仅约束缓存几何近似有效性，外部在线标定参数边界仍由配置/后端负责。
    if(calibration) {
        const double angle=calibration->T_BL.q().angularDistance(reference.T_BL.q());
        if(update.bootstrap&&(angle>1e-9||(calibration->T_BL.r()-reference.T_BL.r()).norm()>1e-9
            ||std::abs(calibration->offsetSeconds-reference.offsetSeconds)>1e-9)) {
            resetBootstrap("bootstrap calibration changed after deskew");return 0;
        }
        if(angle>0.1 || (calibration->T_BL.r()-reference.T_BL.r()).norm()>0.1
            ||std::abs(calibration->offsetSeconds-reference.offsetSeconds)>0.005) {
            if(update.bootstrap)resetBootstrap("bootstrap calibration changed after deskew");return 0;
        }
    }
    if(update.bootstrap&&!bootstrapReference_) {
        bootstrapReference_=state;bootstrapCalibration_=reference;bootstrapBeginNs_=update.bootstrapSupport.beginNs;
    }
// 只收有限且位于 [0.5m,map_radius] 的点；启动统一用首个静止参考姿态，常规用退休姿态。
// 在线标定只应用缓存的一阶点变化，协方差按参考 W←L 旋转；不重新匹配地图。
    std::vector<hashvoxel::Sample> samples;samples.reserve(update.cloud.size());
    // Static scans share one reference pose, rather than baking independent
    // dead-reckoning pose fluctuations into the first map.
    const auto& placement=update.bootstrap?bootstrapReference_->T_WB:state.T_WB;
    const auto R_WL=(placement*reference.T_BL).C();
    // A rigid re-placement rotates velocity and gravity already baked into
    // the deskewed cloud. Restore the explicit world terms of PlaneMatch.
    const Eigen::Matrix3d rotationDelta=placement.C()*update.seed.T_WB.C().transpose();
    const Eigen::Vector3d velocityDelta=state.speedBias.head<3>()-rotationDelta*update.seed.speedBias.head<3>();
    const Eigen::Vector3d seedGravity=rotationDelta*update.seed.gravityDirection;
    const Eigen::Vector3d leverDelta=placement.q()*(backend::skew(imu_.T_BS.r())*imu_.T_BS.C()*change.segment<3>(3));
    const double shift=calibration&&!update.cloudMotion.empty()?calibration->offsetSeconds-reference.offsetSeconds:0;
    for(size_t i=0;i<update.cloud.size();++i) {
        const auto p=xyz(update.cloud[i]);
        if(!p.allFinite()||!update.covariance[i].allFinite()
            ||p.squaredNorm()>parameters_.map_radius_m*parameters_.map_radius_m||p.squaredNorm()<0.25) continue;
        Eigen::Vector3d body=reference.T_BL.q()*p+reference.T_BL.r();
// 将原始点在新旧T_BL下的差映回锚点B，并加时间偏移差乘缓存速度；
// 只修正最终点位置，不改变已冻结点的成员关系或平面对应。
        if(calibration&&!update.cloudMotion.empty()) {
            const auto& m=update.cloudMotion[i];const Eigen::Vector3d raw=m.raw.cast<double>();
            const Eigen::Vector3d change=calibration->T_BL.q()*raw+calibration->T_BL.r()-(reference.T_BL.q()*raw+reference.T_BL.r());
            body+=m.rotationInAnchor.cast<double>()*change+(calibration->offsetSeconds-reference.offsetSeconds)*m.velocityInAnchor.cast<double>();
        }
        Eigen::Vector3d world=placement.q()*body+placement.r();
        if(!update.bootstrap) {
            const double dt=double(update.cloud[i].timestampNs-update.rawBeginNs)*1e-9;
            const double liveDt=dt+shift;
            world+=rotationDelta*(update.cloudBias[i].cast<double>()*change.tail<6>())+dt*leverDelta;
            // The cached online time derivative includes the seed velocity
            // and -g*dt. Remove only those first-order seed terms.
            world+=liveDt*velocityDelta+0.5*imu_.g*(dt*(dt+2*shift)*seedGravity-liveDt*liveDt*state.gravityDirection);
        }
        const Eigen::Matrix3d covariance=R_WL*update.covariance[i].cast<double>()*R_WL.transpose();
        samples.push_back({pod(world),matrixPod(covariance)});
    }
    const size_t inserted=samples.size();
    if(update.bootstrap) {
        if(!inserted) {resetBootstrap("no in-range bootstrap points");return 0;}
        bootstrapEndNs_=update.bootstrapSupport.endNs;
        bootstrapStatistics_.duration=double(bootstrapEndNs_-bootstrapBeginNs_)*1e-9;
        ++bootstrapStatistics_.frames;bootstrapStatistics_.points+=inserted;
        bootstrapImuMeans_.push_back(update.bootstrapSupport);
        // Their geometry remains in this static interval, so all corresponding
        // means must remain available for nonadjacent consistency checks.
// 静止时长未达阈值只积累样本；达标后整段一次插图，后续仍需足够受支持平面才 ready。
// 因此 commit 返回 0 也可能表示合法启动累计，并非必然发生错误。
        if(!bootstrapDurationSatisfied_) {
            bootstrapPoints_.insert(bootstrapPoints_.end(),samples.begin(),samples.end());
            bootstrapStatistics_.reason="accumulating continuous stationary clouds";
            if(bootstrapStatistics_.duration+1e-9<parameters_.bootstrap_static_duration_s)return 0;
            const size_t total=map_.insert(std::move(bootstrapPoints_),pod(placement.r()),uint64_t(bootstrapEndNs_));bootstrapPoints_.clear();
            statistics_=map_.statistics();bootstrapDurationSatisfied_=true;
            bootstrapStatistics_.reason=ready()?"ready":"stationary duration passed; waiting for supported planes";
            return total;
        }
    }
// 普通追踪与已满足时长的启动增量都按当前世界机体位置裁剪地图，刷新节点/平面统计。
// 返回值是地图预算准入后的点数，不等于新建体素数，亦不承诺每点生成独立平面。
    const size_t committed=map_.insert(std::move(samples),pod(state.T_WB.r()),state.timestamp.toNSec());statistics_=map_.statistics();
    if(update.bootstrap)bootstrapStatistics_.reason=ready()?"ready":"waiting for supported planes";
    return committed;
}
// 清空启动参考、累计点/IMU 均值和地图，保留并递增重置计数及原因，防止不连续静止段拼接。
void LocalMap::resetBootstrap(const std::string& reason) {
    bootstrapReference_.reset();bootstrapDurationSatisfied_=false;bootstrapBeginNs_=bootstrapEndNs_=0;
    bootstrapPoints_.clear();bootstrapImuMeans_.clear();map_.clear();statistics_=map_.statistics();
    const auto resets=bootstrapStatistics_.resets+1;bootstrapStatistics_={};bootstrapStatistics_.resets=resets;bootstrapStatistics_.reason=reason;
}
// 显示只把缓存世界点整体变换到优化后的锚点/标定，不再使用此处 IMU 参数逐点积分。
// 返回时移动 debug.points，此显示产物不参与因子残差或地图质量判定。
std::vector<Eigen::Vector3f> LocalMap::displayScan(MapUpdate& update,const ImuMeasurementDeque&,
    const Anchor* optimized,const Calibration* calibration) const {
    if(!update.debug) return {};
    auto& debug=*update.debug;
    if(optimized) {
        const auto finalBody=optimized->T_WS*imu_.T_BS.inverse();
        const auto live=calibration?calibration->T_BL:update.calibration.T_BL;
        const auto correction=(finalBody*live)*(update.seed.T_WB*update.calibration.T_BL).inverse();
        for(auto& point:debug.points) point=(correction.q()*point.cast<double>()+correction.r()).cast<float>();
        debug.origin=finalBody.r();
    }
    return std::move(debug.points);
}
// 仅retainDisplayClouds启用时导出限量样本；planeCenters/voxelCenters均通过planes-only导出，
// 因此此处名为voxelCenters的显示接口返回已拟合平面中心，而非所有体素的几何格心。
std::vector<Eigen::Vector3f> LocalMap::mapPoints(size_t maximum) const {
    std::vector<Eigen::Vector3f> result;
    if(!retainDisplayClouds_) return result;
    for(const auto p:map_.points(maximum)) result.push_back(eigen(p).cast<float>());return result;
}
std::vector<Eigen::Vector3d> LocalMap::planeCenters() const {
    std::vector<Eigen::Vector3d> result;for(const auto p:map_.points(size(),true)) result.push_back(eigen(p));return result;
}
std::vector<Eigen::Vector3f> LocalMap::voxelCenters(size_t maximum) const {
    std::vector<Eigen::Vector3f> result;for(const auto p:map_.points(maximum,true)) result.push_back(eigen(p).cast<float>());return result;
}
}
