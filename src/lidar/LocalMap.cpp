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
namespace {
constexpr size_t minimumMatches=16;
constexpr size_t maximumCloudPoints=5500;
constexpr size_t maximumDisplayScanPoints=60000;
constexpr size_t normalBucketCount=13;

Eigen::Vector3d xyz(const Point& p) { return {p.x,p.y,p.z}; }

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
hashvoxel::Options mapOptions(const LidarParameters& p) {
    hashvoxel::Options o;
    o.rootSize=p.voxel_size_m;o.maxLevel=p.voxel_max_level;o.capacity=p.voxel_initial_capacity;
    o.slots=detail::hashSlotsFor(o.capacity);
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

std::optional<MapUpdate> LocalMap::prepare(VirtualFrame frame,const ImuMeasurementDeque& samples,
    const backend::StateEstimate& state,const Calibration* calibration,bool captureDebug) const {
    const bool online=parameters_.online_calibration.enabled();
    const auto reference=calibration?*calibration:Calibration{T_BL_,parameters_.td_lidar_s};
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
    const size_t cloudBudget=update.bootstrap?frame.raw.size():maximumCloudPoints;
    const size_t deskewBudget=update.bootstrap?frame.raw.size():(captureDebug&&retainDisplayClouds_?maximumDisplayScanPoints:maximumCloudPoints);
    if(frame.raw.size()>deskewBudget) {
        const auto n=frame.raw.size();
        for(size_t i=0;i<deskewBudget;++i) frame.raw[i]=frame.raw[i*n/deskewBudget];
        frame.raw.resize(deskewBudget);
    }
    std::vector<PointBiasJacobian> biasJacobians;
    std::vector<PointTimeMotion> timeMotion;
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
    const Eigen::Matrix3d R_BW=state.T_WB.q().conjugate().toRotationMatrix();
    const Eigen::Matrix3d R_LW=(state.T_WB*reference.T_BL).C().transpose();
    update.cloudCovariance.reserve(update.cloud.size());
    for(size_t i=0;i<update.cloud.size();++i) {
        const auto raw=xyz(frame.raw[i]);
        const auto covariance=hashvoxel::measurementCovariance(pod(raw),matrixPod(R_LW*timeMotion[i].R_WS*T_SL.C()),options_);
        update.cloudCovariance.push_back(eigen(covariance).cast<float>());
        update.maximumRange=std::max(update.maximumRange,raw.norm());
        update.maximumDt=std::max(update.maximumDt,double(frame.raw[i].timestampNs+frame.offsetNs-int64_t(frame.anchor.time.toNSec()))*1e-9);
    }

    if(online) {
        update.cloudMotion.reserve(frame.raw.size());
        const Eigen::Matrix3d R_SB=imu_.T_BS.C().transpose();
        for(size_t i=0;i<frame.raw.size();++i) update.cloudMotion.push_back({xyz(frame.raw[i]).cast<float>(),
            (R_BW*timeMotion[i].pointVelocityWorld).cast<float>(),(R_BW*timeMotion[i].R_WS*R_SB).cast<float>()});
    }
    if(update.bootstrap) return update;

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
    const Eigen::Matrix3d R_WL=(state.T_WB*reference.T_BL).C();
    for(size_t i=0;i<update.cloud.size();i+=stride) {
        const Eigen::Vector3d local=xyz(update.cloud[i]);
        if(local.squaredNorm()>parameters_.map_radius_m*parameters_.map_radius_m || local.squaredNorm()<0.25) continue;
        const Eigen::Vector3d world=state.T_WB.q()*(reference.T_BL.q()*local+reference.T_BL.r())+state.T_WB.r();
        if(!world.allFinite()||world.cwiseAbs().maxCoeff()>1e6) continue;
        queries.push_back({pod(world),matrixPod(R_WL*update.cloudCovariance[i].cast<double>()*R_WL.transpose()),xyz(frame.raw[i]).norm()});queryIndices.push_back(i);
    }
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

    std::vector<const Candidate*> selected;
    selected.reserve(allocated);
    for(size_t i=0;i<buckets.size();++i) {
        const auto& bucket=buckets[i];
        for(size_t j=0;j<quota[i];++j)
            selected.push_back(&bucket[(2*j+1)*bucket.size()/(2*quota[i])]);
    }
    std::sort(selected.begin(),selected.end(),[](const Candidate* a,const Candidate* b) {
        return a->index<b->index;
    });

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
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eigen(information,Eigen::EigenvaluesOnly);
    if(eigen.info()==Eigen::Success) {update.minimumInformation=eigen.eigenvalues().minCoeff();update.rank=size_t((eigen.eigenvalues().array()>
        std::max(1.0,eigen.eigenvalues().maxCoeff()*1e-5)).count());}
    return update;
}

bool LocalMap::hasMappingSupport(const MapUpdate& update) const {
    return update.matches.size()>=minimumMatches && (!parameters_.enforce_full_rank_for_mapping || update.rank==6);
}

PendingMapCommit LocalMap::pending(MapUpdate&& u,const backend::StateEstimate& accepted,const Calibration* calibration) const {
    PendingMapCommit p;
    p.seed=u.seed;p.calibration=u.calibration;p.bootstrap=u.bootstrap;p.rank=u.rank;p.bootstrapSupport=u.bootstrapSupport;
    p.maximumRange=u.maximumRange;p.maximumDt=u.maximumDt;p.admitted=u.matches.size();
    Eigen::Matrix<double,6,6> information=Eigen::Matrix<double,6,6>::Zero();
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
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> spectrum(information,Eigen::EigenvaluesOnly);
    p.rank=spectrum.info()==Eigen::Success?size_t((spectrum.eigenvalues().array()>std::max(1.0,spectrum.eigenvalues().maxCoeff()*1e-5)).count()):0;
    p.qualityPassed=hasMappingSupport(u)&&u.minimumInformation>1&&u.rank==6&&p.rank==6&&p.survivors>=minimumMatches&&p.survivors*4>=p.admitted*3;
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
size_t LocalMap::commit(const PendingMapCommit& update,const backend::StateEstimate& state,const Calibration* calibration) {
    if(update.covariance.size()!=update.cloud.size()||(!update.cloudMotion.empty()&&update.cloudMotion.size()!=update.cloud.size())
        ||!state.T_WB.T().allFinite()||!state.speedBias.allFinite()
        ||(calibration&&(!calibration->T_BL.T().allFinite()||!std::isfinite(calibration->offsetSeconds)))) return 0;
    if(update.bootstrap) {
        if(ready())return 0;
        const auto& support=update.bootstrapSupport;
        // A replayed/older pending update cannot add time, support or reset a newer interval.
        if(bootstrapReference_&&support.beginNs<bootstrapEndNs_)return 0;
        if(!support.stationary||support.endNs<=support.beginNs||update.cloud.size()<128
            ||!support.meanAccel.allFinite()||!support.meanGyro.allFinite()||state.speedBias.head<3>().norm()>.02) {
            resetBootstrap(support.stationary?"invalid cloud or nonzero bootstrap velocity":support.reason);return 0;
        }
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
    std::vector<hashvoxel::Sample> samples;samples.reserve(update.cloud.size());
    // Static scans share one reference pose, rather than baking independent
    // dead-reckoning pose fluctuations into the first map.
    const auto& placement=update.bootstrap?bootstrapReference_->T_WB:state.T_WB;
    const auto R_WL=(placement*reference.T_BL).C();
    for(size_t i=0;i<update.cloud.size();++i) {
        const auto p=xyz(update.cloud[i]);
        if(!p.allFinite()||!update.covariance[i].allFinite()
            ||p.squaredNorm()>parameters_.map_radius_m*parameters_.map_radius_m||p.squaredNorm()<0.25) continue;
        Eigen::Vector3d body=reference.T_BL.q()*p+reference.T_BL.r();
        if(calibration&&!update.cloudMotion.empty()) {
            const auto& m=update.cloudMotion[i];const Eigen::Vector3d raw=m.raw.cast<double>();
            const Eigen::Vector3d change=calibration->T_BL.q()*raw+calibration->T_BL.r()-(reference.T_BL.q()*raw+reference.T_BL.r());
            body+=m.rotationInAnchor.cast<double>()*change+(calibration->offsetSeconds-reference.offsetSeconds)*m.velocityInAnchor.cast<double>();
        }
        const Eigen::Vector3d world=placement.q()*body+placement.r();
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
        if(!bootstrapDurationSatisfied_) {
            bootstrapPoints_.insert(bootstrapPoints_.end(),samples.begin(),samples.end());
            bootstrapStatistics_.reason="accumulating continuous stationary clouds";
            if(bootstrapStatistics_.duration+1e-9<parameters_.bootstrap_static_duration_s)return 0;
            const size_t total=bootstrapPoints_.size();
            map_.insert(std::move(bootstrapPoints_),pod(placement.r()),uint64_t(bootstrapEndNs_));bootstrapPoints_.clear();
            statistics_=map_.statistics();bootstrapDurationSatisfied_=true;
            bootstrapStatistics_.reason=ready()?"ready":"stationary duration passed; waiting for supported planes";
            return total;
        }
    }
    map_.insert(std::move(samples),pod(state.T_WB.r()),state.timestamp.toNSec());statistics_=map_.statistics();
    if(update.bootstrap)bootstrapStatistics_.reason=ready()?"ready":"waiting for supported planes";
    return inserted;
}
void LocalMap::resetBootstrap(const std::string& reason) {
    bootstrapReference_.reset();bootstrapDurationSatisfied_=false;bootstrapBeginNs_=bootstrapEndNs_=0;
    bootstrapPoints_.clear();bootstrapImuMeans_.clear();map_.clear();statistics_=map_.statistics();
    const auto resets=bootstrapStatistics_.resets+1;bootstrapStatistics_={};bootstrapStatistics_.resets=resets;bootstrapStatistics_.reason=reason;
}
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
