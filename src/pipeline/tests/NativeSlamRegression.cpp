#include <pipeline/RuntimeStationarity.hpp>
#include <pipeline/VisualRecovery.hpp>
#define CGMLI_HAS_RUNTIME_ZUPT 1
// Standalone numerical/integration regressions. Not compiled or executed by the
// static-only workflow; register a dedicated test target before running these.
#include <debug/ModuleDebug.hpp>
#include <debug/ModuleDebugArtifacts.hpp>
#include <pipeline/ThreadedSlam.hpp>
#include <factor/BodyImuFactor.hpp>
#include <factor/ImuError.hpp>
#include <backend/BackendFactors.hpp>
#include <backend/FrameStore.hpp>
#include <backend/ProjectBackendAdapter.hpp>
#include <backend/GpuRetainedFactorMath.hpp>
#ifdef CGMLI_ENABLE_CUDA_ORB
#include <cuda_runtime_api.h>
#endif
#include <limits>
#include <cameras/PinholeCamera.hpp>
#include <cameras/EucmCamera.hpp>
#include <common/ViParametersReader.hpp>
#include <atomic>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <mutex>

namespace cgmli {
struct ThreadedSlamRegressionAccess {
    static bool visualizeAcceptedSnapshot(const MultiFrame& input) {
        auto raw=backend::FrameStore::copyMeasurements(input,true);
        raw->setLandmarkId(0,1,999); // A stale prediction was rejected.
        auto snapshot=std::make_shared<backend::BackendSnapshot>();
        auto& point=snapshot->landmarks.emplace_back();
        point.metadata.id=LandmarkId(42);
        point.metadata.initialized=true;
        point.pointWorld=Eigen::Vector3d(1.,2.,3.);
        point.observations.emplace_back().key={raw->id(),0,0};
        point.observations.emplace_back().key={raw->id()-1,0,1};
        auto& seed=snapshot->landmarks.emplace_back();
        seed.metadata.id=LandmarkId(43);
        seed.observations.emplace_back().key={raw->id(),1,0};
        auto data=std::make_shared<ViVisualizer::VisualizationData>();
        data->activeMap=std::make_shared<MapPointVector>();
        ThreadedSlam::VisualizationJob queued{data,raw,snapshot};
        snapshot.reset();
        ThreadedSlam::finishVisualization(queued);
        Eigen::Vector4d world; bool initialized=false;
        const auto& result=*data->currentFrames;
        return result.getLandmark(0,0,world,initialized) && initialized && world==Eigen::Vector4d(1,2,3,1) &&
            result.landmarkId(0,0)==42 && result.landmarkId(1,0)==43 && !result.landmarkId(0,1) &&
            raw->landmarkId(0,1)==999 && raw->image(0).data!=result.image(0).data &&
            data->trackLifecycles.size()==2 && data->windowMature3d==1;
    }
    static void checkCylinderFactors(ThreadedSlam& slam) {
        // Three aligned scans with a small real lateral velocity. The geometry
        // alone cannot justify adding a zero-lateral-velocity measurement.
        auto& estimator=slam.estimator_;
        for(uint64_t i=1;i<=4;++i) {
            backend::StateEstimate state;
            state.id=StateId(i);
            state.timestamp.fromNSec(100000000ULL*i);
            state.speedBias.head<3>()=Eigen::Vector3d(.6,.02,0);
            std::string error;
            if(!estimator.addState(state,error)) throw std::runtime_error(error);
            if(i==1) continue;
            auto& interval=slam.lidarIntervals_.emplace_back();
            interval.id=StateId(i-1);
            auto& scan=interval.prepared.emplace();
            scan.seed=estimator.window().estimate(interval.id).value();
            interval.begin=scan.seed.timestamp;
            interval.end=state.timestamp;
            scan.rank=4;
            scan.translation.axis=Eigen::Vector3d::UnitX();
            for(int j=0;j<32;++j) {
                const double angle=j*std::acos(-1.)/16;
                auto& m=scan.matches.emplace_back();
                m.normal=Eigen::Vector3d(0,std::cos(angle),std::sin(angle));
                m.pointInBody=m.center=2.*m.normal+.12*j*scan.translation.axis;
                m.invSigma=50.;
            }
            const auto before=estimator.window().graph().factors.size();
            if(!slam.stageLidar(estimator) || interval.factorIds.size()!=32)
                throw std::runtime_error("expected all cylinder point-plane factors");
            if(estimator.window().graph().factors.size()!=before+32)
                throw std::runtime_error("unexpected extra factor on cylinder scan "+std::to_string(i-1));
            backend::StepReport step;
            step.accepted=true;
            slam.commitLidar(step);
            if(slam.pendingLidarMap_.size()!=i-1 || slam.lidarSupportedThisStep_)
                throw std::runtime_error("keep weak scans pending without claiming full motion support");
        }
    }
    static bool isolateBadVisualSeed(ThreadedSlam& slam,const ImuMeasurementDeque& imu) {
        using backend::SensorHealth;
        std::string error;
        backend::StateEstimate previous;
        for(uint64_t i=1;i<=3;++i) {
            backend::StateEstimate state;
            state.id=StateId(i);
            state.timestamp.fromNSec(100000000ULL*i);
            state.visual=SensorHealth::Valid;
            auto frame=std::make_shared<MultiFrame>(slam.parameters_.nCameraSystem,state.timestamp,i);
            std::vector<cv::KeyPoint> pixels;
            for(int k=0;k<10;++k) pixels.emplace_back(50.f+6*k,80.f,31.f);
            frame->resetKeypoints(0,pixels);
            if(i==3) slam.stagedCheckpoint_=slam.estimator_;
            if(!slam.estimator_.addStates(*frame,state,imu,error)) throw std::runtime_error(error);
            if(i>1 && !slam.estimator_.addFactor(factor::makeBodyImuRecord(imu,slam.parameters_.imu,previous,state)).accepted())
                throw std::runtime_error("test IMU staging");
            if(i==3) {
                slam.pendingFrame_=frame;
                slam.pendingPrediction_=state;
                slam.pendingPredictionSeconds_=.1;
                slam.pendingImu_=imu;
                slam.lidarIntervals_.emplace_back();
                auto& scan=slam.lidarIntervals_.back();
                scan.id=previous.id; scan.begin=previous.timestamp; scan.end=state.timestamp;
                auto& update=scan.prepared.emplace();
                update.bootstrap=false; update.rank=6; update.translation.ratio=1;
                for(int j=0;j<18;++j) {
                    auto& m=update.matches.emplace_back();
                    m.normal=Eigen::Vector3d::Unit(j%3);
                    m.pointInBody=m.center=Eigen::Vector3d(j%5,j/5,2.);
                    m.invSigma=10;
                }
            }
            previous=state;
        }
        // These new anchors must not be published if the current frame
        // cannot supply ten independent, usable observations.
        for(uint64_t k=0;k<10;++k)
            if(!slam.estimator_.addLandmark(LandmarkId(k+1),{3,0,k},.2,error)) throw std::runtime_error(error);
        slam.pendingVisualLandmarks_=10;
        slam.pendingAssociation_.okvisTracking=false;
        slam.pendingAssociation_.trackingAccepted=true;
        slam.lidarSupportedThisStep_=true;
        slam.optimizationAttempts_=1;
        slam.optimizationRetryable_=true;
        if(!slam.stageLidar(slam.estimator_)) return false;
        auto& scan=slam.lidarIntervals_.front();
        scan.prepared->translation.ratio=0;
        if(slam.prepareVisualRetry(true) || !slam.estimator_.window().landmarks().find(LandmarkId(1))) return false;
        scan.prepared->translation.ratio=1;
        if(!slam.prepareVisualRetry(true) || !slam.pendingBudget_.conditionOnHistory ||
            slam.stagedCheckpoint_->numFrames()!=2 || slam.pendingAssociation_.trackingAccepted ||
            slam.pendingVisualLandmarks_ || slam.estimator_.window().landmarks().find(LandmarkId(1)) ||
            scan.factorIds.size()!=18 || slam.stagedLidar_.size()!=1) return false;
        for(auto id:scan.factorIds) if(!slam.estimator_.window().graph().factors.at(id).participates()) return false;
        const auto solve=slam.estimator_.optimize(std::nullopt,{},{},{},slam.pendingBudget_);
        if(!solve.accepted) throw std::runtime_error(solve.message);
        return solve.snapshot && solve.snapshot->imuOnly && solve.snapshot->states.size()==3;
    }
    static bool okvisUsesFrontendSupportPolicy(ThreadedSlam& slam) {
        const StateId id(1);slam.pendingFrame_=std::make_shared<MultiFrame>(slam.parameters_.nCameraSystem,Time(1,0),1);
        backend::BackendGraph graph;
        graph.blocks.emplace(backend::BlockKey::pose(id),backend::ParameterBlock::pose(backend::BlockKey::pose(id),kinematics::Transformation(),id));
        graph.blocks.emplace(backend::BlockKey::speedBias(id),backend::ParameterBlock::euclidean(backend::BlockKey::speedBias(id),Eigen::Matrix<double,9,1>::Zero(),id));
        slam.pendingAssociation_.trackingAccepted=true;slam.pendingVisualLandmarks_=20;
        // Eight independent surviving landmarks satisfy the selected tracking
        // policy, but must still fail the legacy ten-map-landmark policy.
        for(uint64_t n=1;n<=8;++n) {
            backend::FactorRecord factor;factor.id=n;factor.kind=backend::FactorKind::Visual;
            factor.sensorEpoch=id;factor.lifecycle=backend::FactorLifecycle::Active;
            factor.keys.push_back({backend::BlockKind::Landmark,n});graph.factors.emplace(n,std::move(factor));
        }
        std::string error;slam.pendingAssociation_.okvisTracking=false;
        bool lostVisualSupport=false;
        const bool legacyRejected=!slam.validateSolution(graph,error,lostVisualSupport) && lostVisualSupport;
        slam.pendingAssociation_.okvisTracking=true;error.clear();
        return legacyRejected && slam.validateSolution(graph,error,lostVisualSupport) && !lostVisualSupport;
    }
    static double imuHistorySeconds(const ThreadedSlam& slam) {
        return slam.imuBuffer_.size()<2?0:(slam.imuBuffer_.back().timeStamp-slam.imuBuffer_.front().timeStamp).toSec();
    }
    static bool finish(ThreadedSlam& slam) { return slam.waitForOptimization(); }
    static bool ingestedFirstFrame(const ThreadedSlam& slam) {
        return slam.pendingAssociation_.trackingPath!="ingestion_failed";
    }
    static bool simulateCommitFailure(ThreadedSlam& slam) {
        slam.optimizationTask_.get();
        if (!slam.accepted_) throw std::runtime_error("expected a solved frame");
        // A failed map commit leaves the backend advanced without a history entry.
        slam.localHistory_.erase(StateId(slam.pendingFrame_->id()));
        slam.optimizationError_=std::make_exception_ptr(std::runtime_error("map commit failed"));
        return slam.finishOptimization();
    }
    static bool takeImages(ThreadedSlam& slam,std::vector<CameraMeasurement>& packet) {
        ThreadedSlam::EpochInput epoch;
        if(!slam.epochQueue_.PopNonBlocking(&epoch)) return false;
        packet=std::move(epoch.cameras);
        return true;
    }
    static bool calibrationRetryKeepsEligibleBlocks() {
        using backend::BlockKind;
        ThreadedSlam::CameraCalibrationDecision joint;
        joint.rotation=true; joint.translation=true; joint.timeOffset=true; joint.phase="CALIB_FULL";
        const auto rigFixed=ThreadedSlam::calibrationRetryDecision(joint,{{BlockKind::CameraExtrinsic,0}});
        const auto clockFixed=ThreadedSlam::calibrationRetryDecision(joint,{{BlockKind::CameraTimeOffset,0}});
        const auto bothFixed=ThreadedSlam::calibrationRetryDecision(joint,
            {{BlockKind::CameraTimeOffset,0},{BlockKind::CameraExtrinsic,0}});
        return !rigFixed.rotation && !rigFixed.translation && rigFixed.timeOffset
            && clockFixed.rotation && clockFixed.translation && !clockFixed.timeOffset
            && !bothFixed.rotation && !bothFixed.translation && !bothFixed.timeOffset;
    }
    static bool motionCalibrationGate(ThreadedSlam& slam) {
        using backend::SensorHealth;
        std::vector<cv::KeyPoint> points;
        for (int i=0; i<20; ++i) points.emplace_back(50.0f+3*i,80.0f,31.0f);
        std::string error;
        const Eigen::Vector3d gyro[]{{0.2,0,0},{0,0.2,0},{-0.2,0,0},{0,-0.2,0},{0,0,0}};
        for (int i=0; i<5; ++i) {
            const uint64_t id=i+1;
            Time stamp; stamp.fromNSec(1000000000ULL+100000000ULL*i);
            MultiFrame frame(slam.parameters_.nCameraSystem,stamp,id);
            if (i==0 || i==4) frame.resetKeypoints(0,points);
            backend::StateEstimate state; state.id=StateId(id); state.timestamp=stamp;
            state.T_WB=kinematics::Transformation(Eigen::Vector3d(0.04*i,0.005*i*i,0),Eigen::Quaterniond::Identity());
            state.speedBias.head<3>()=Eigen::Vector3d(0.2+0.08*i,0.015*i*i,0);
            state.visual=SensorHealth::Valid; state.keyframe=i==0;
            if (!slam.estimator_.addStates(frame,state,{},error)) throw std::runtime_error(error);
            slam.gyroByFrame_.emplace(state.id,gyro[i]);
        }
        const auto appendTracks=[&](size_t begin,size_t end,bool timed) {
            backend::ObservationOptions options;
            // All image measurements have y=cy, so the camera's Y axis is tangent.
            if (timed) options.bearingVelocity.y()=0.1;
            for (size_t i=begin; i<end; ++i) {
                const LandmarkId id(i+1);
                if (!slam.estimator_.addLandmark(id,{1,0,i},0.2,error)
                    || !slam.estimator_.addObservation(id,StateId(5),0,i,error,options)) throw std::runtime_error(error);
            }
            slam.pendingVisualLandmarks_=end;
        };
        appendTracks(0,10,false);
        const auto rotation=slam.cameraCalibrationDecision();
        appendTracks(10,20,true);
        const auto joint=slam.cameraCalibrationDecision();
        slam.rotationCalibrationUpdates_=3; slam.timeCalibrationUpdates_=3;
        const auto full=slam.cameraCalibrationDecision();
        for (auto& sample : slam.gyroByFrame_) sample.second.setZero();
        const auto clock=slam.cameraCalibrationDecision();
        if (!slam.estimator_.setHealth(StateId(5),SensorHealth::Degraded,SensorHealth::Invalid))
            throw std::runtime_error("cannot mark the test epoch degraded");
        const auto frozen=slam.cameraCalibrationDecision();
        return rotation.rotation && !rotation.timeOffset && !rotation.translation
            && joint.rotation && joint.timeOffset && !joint.translation
            && full.rotation && full.timeOffset && full.translation
            && !clock.rotation && clock.timeOffset && !clock.translation
            && !frozen.rotation && !frozen.timeOffset && !frozen.translation;
    }
    static void injectFailingFrameAndPrepareNext(ThreadedSlam& slam,const Time& failedTime,const Time& nextTime,const cv::Mat& image) {
        const auto prepare=[&](const Time& time) {
            auto frame=std::make_shared<MultiFrame>(slam.parameters_.nCameraSystem,time,slam.nextId_++);
            for(size_t c=0;c<frame->numFrames();++c) frame->setImage(c,image);
            State state{};
            if(!slam.collectImu(time) || !slam.predict(*frame,state)) throw std::runtime_error("regression prediction failed");
            slam.extract(frame,state); return std::make_pair(frame,state);
        };
        const auto failed=prepare(failedTime);
        if(!slam.stage(failed.first,failed.second)) throw std::runtime_error("regression staging failed");
        // A negative time budget is deterministically rejected before Ceres runs.
        // Only the control thread writes task inputs, before launch.
        slam.pendingBudget_.timeSeconds=-1.0;
        slam.launchOptimization();
        const auto next=prepare(nextTime);
        slam.preparedFrame_=next.first; slam.preparedPrediction_=next.second;
        slam.preparedFromState_=slam.latestLocal_.id;
    }
};
}

using namespace cgmli;
namespace {

void require(bool value,const char* reason) { if(!value) throw std::runtime_error(reason); }
Time timeAt(double seconds) { Time t; t.fromSec(seconds); return t; }
ViParameters parameters() {
    ViParameters p{};
    p.nCameraSystem.addCamera(std::make_shared<kinematics::Transformation>(),
        std::make_shared<cameras::PinholeCamera<cameras::NoDistortion>>(160,160,100,100,80,80,cameras::NoDistortion()),cameras::NCameraSystem::NoDistortion,false);
    p.nCameraSystem.addCamera(std::make_shared<kinematics::Transformation>(Eigen::Vector3d(0.2,0,0),Eigen::Quaterniond::Identity()),
        std::make_shared<cameras::EucmCamera>(160,160,80,80,80,80,0.6,1.0),cameras::NCameraSystem::NoDistortion,false);
    p.imu.use=true; p.imu.g=9.81; p.imu.g_max=100; p.imu.a_max=100;
    p.imu.sigma_g_c=0.002; p.imu.sigma_a_c=0.02; p.imu.sigma_gw_c=0.0002; p.imu.sigma_aw_c=0.002;
    p.imu.sigma_bg=0.01; p.imu.sigma_ba=0.1; p.imu.s_a.setOnes(); p.imu.g0.setZero(); p.imu.a0.setZero();
    p.frontend.max_num_keypoints=200; p.frontend.orb_pyramid_levels=1;
    p.estimator.window_size=3; p.estimator.realtime_max_iterations=6;
    p.estimator.realtime_num_threads=1; p.estimator.full_graph_num_threads=1; p.estimator.full_graph_iterations=10;
    p.imu.zupt.enabled=false; return p;
}
ImuMeasurementDeque samples(double end) {
    ImuMeasurementDeque data;
    for(int i=0;i<=int(end*200);++i) data.emplace_back(timeAt(i/200.0),ImuSensorReadings(Eigen::Vector3d::Zero(),Eigen::Vector3d(0,0,9.81)));
    return data;
}
void averagedImageInputPreservesTimes() {
    auto p=parameters(); p.camera.image_delay=0.002; ThreadedSlam slam(p,"");
    const cv::Mat image(160,160,CV_8UC1,cv::Scalar(80));
    Time mean,early,late; mean.fromNSec(1000000000); early.fromNSec(994999000); late.fromNSec(1005001000);
    require(slam.addImagesWithTimestamps(mean,{{0,image},{1,image}},{{0,early},{1,late}}),"submit averaged image packet");
    std::vector<CameraMeasurement> packet;
    require(ThreadedSlamRegressionAccess::takeImages(slam,packet) && packet.size()==2,"image packet must retain configured camera slots");
    for(const auto& camera:packet) require(!camera.measurement.image.empty() && camera.timeStamp.toNSec()==1002000000,
        "a positive image_delay moves the common node 2 ms later");
    require(packet[0].measurement.originalImageTimestamp->toNSec()==early.toNSec()
        && packet[0].measurement.imageTimeOffsetNs==-5001000
        && packet[1].measurement.imageTimeOffsetNs==5001000,"raw midpoint times and signed offsets must survive enqueue");
    require(!slam.addImagesWithTimestamps(mean,{{0,image},{1,image}},{{0,early}}),"partial timestamp metadata rejected");
    require(slam.addImages(mean,{{0,image},{1,image}}),"legacy common-time API remains valid");
    require(ThreadedSlamRegressionAccess::takeImages(slam,packet) && packet[0].measurement.imageTimeOffsetNs==0,
        "legacy API uses zero group offset");
    p.camera.image_delay=-0.002;
    require(p.camera.correctedImageTime(mean).toNSec()==998000000,
        "a negative image_delay moves the common node 2 ms earlier");
}
void calibrationRetryFreezesOnlyRejectedBlocks() {
    require(ThreadedSlamRegressionAccess::calibrationRetryKeepsEligibleBlocks(),
        "retry keeps calibration blocks that are inside their own ranges variable");
}
void motionCalibrationRespectsTrackSupport() {
    auto p=parameters(); p.estimator.window_size=5;
    auto& calibration=p.camera.online_calibration;
    calibration.do_extrinsics=true; calibration.estimate_td_camera=true;
    calibration.sigma_r=0.01; calibration.sigma_alpha=0.01;
    ThreadedSlam slam(p,"");
    require(ThreadedSlamRegressionAccess::motionCalibrationGate(slam),
        "motion gate releases rotation, time and translation only with their respective support");
}
void featureDebugSnapshotsAndRendering() {
    const auto p=parameters(); MultiFrame previous(p.nCameraSystem,timeAt(1),1),current(p.nCameraSystem,timeAt(2),2);
    cv::Mat source(160,160,CV_8UC1,cv::Scalar(80));
    for(size_t c=0;c<2;++c) {
        previous.setImage(c,source); current.setImage(c,source);
        previous.resetKeypoints(c,{cv::KeyPoint(20,20,31),cv::KeyPoint(60,60,31)});
        current.resetKeypoints(c,{cv::KeyPoint(20,20,31),cv::KeyPoint(60,60,31)});
    }
    current.setImageTiming(0,timeAt(2.005),5000000);
    require(ThreadedSlamRegressionAccess::visualizeAcceptedSnapshot(current),
        "output consumer uses the captured revision without mutating the input");
    ViVisualizer::FeatureDebugData data; data.current=ViVisualizer::captureFeatures(current);
    data.sources.emplace(1,ViVisualizer::captureFeatures(previous));
    data.matches={{{2,0,0},{2,1,0},10,true},{{2,0,1},{2,1,1},50,false},{{1,0,0},{2,0,0},8,true}};
    source.setTo(0);
    require(cv::countNonZero(data.current->cameras[0].image)==160*160,"debug snapshot must own pixels independently of the producer");
    require(data.current->cameras[0].timeOffsetNs==5000000,"debug snapshot retains mean-time offset metadata");
    const auto views=ViVisualizer::drawFeatureDebug(data);
    require(views.size()==3 && !views.at("01 ORB Features").empty() && !views.at("03 Temporal Matches").empty(),"feature/stereo/temporal dashboards must render");
    cv::Mat green,red;
    cv::inRange(views.at("02 Stereo Matches"),cv::Scalar(0,150,0),cv::Scalar(100,255,100),green);
    cv::inRange(views.at("02 Stereo Matches"),cv::Scalar(0,0,150),cv::Scalar(120,120,255),red);
    require(cv::countNonZero(green)>0 && cv::countNonZero(red)>0,"kept and discarded candidate classes must both be visible");
    data.sources.clear(); data.matches.push_back({{2,0,9999},{2,1,9999},60,false});
    require(!ViVisualizer::drawFeatureDebug(data).at("03 Temporal Matches").empty(),"missing reference images and invalid diagnostic indices must not crash rendering");
    require(cv::countNonZero(data.current->cameras[0].image)==160*160,"rendering must not paint into cached input thumbnails");
    ViVisualizer::VisualizationData accepted;
    auto acceptedFrame=backend::FrameStore::copyMeasurements(current,true);
    acceptedFrame->setLandmarkId(0,0,42);
    acceptedFrame->setLandmark(0,0,Eigen::Vector4d(0,0,4,1),true);
    accepted.acceptedFrame=2; accepted.currentFrames=acceptedFrame;
    for(size_t c=0;c<acceptedFrame->numFrames();++c) accepted.T_SCi.push_back(*p.nCameraSystem.T_SC(c));
    accepted.featureDebug=std::make_shared<const ViVisualizer::FeatureDebugData>(data);
    accepted.trajectory={{1,Eigen::Vector3d::Zero(),true},{2,Eigen::Vector3d(1,0.2,0.1),false}};
    accepted.window=accepted.trajectory;
    accepted.trackLifecycles.emplace(42,ViVisualizer::VisualizationData::TrackLifecycle{2,3,1,2});
    const auto untouched=accepted.currentFrames->image(0).clone();
    auto visualParameters=p; ViVisualizer visualizer(visualParameters);
    const auto trajectory=ViVisualizer::drawTrajectory(accepted),tracks=visualizer.drawTrackTrails(accepted);
    require(!trajectory.empty() && !tracks.empty(),"accepted trajectory and identity trails render");
    require(cv::norm(untouched,accepted.currentFrames->image(0),cv::NORM_INF)==0,"trail rendering cannot modify input image");
    const auto desktopViews=visualizer.drawFeatureTrackImages(accepted);
    require(desktopViews.size()==accepted.currentFrames->numFrames() && !desktopViews.front().empty(),
        "desktop output renders each camera's accepted feature tracks");
    debug::saveImage("accepted_trajectory.png",trajectory); debug::saveImage("accepted_feature_tracks.png",tracks);
}
class CalibrationReaderProbe : public ViParametersReader {
public:
    bool accepts(const std::string& yaml) {
        cv::FileStorage file(yaml,cv::FileStorage::READ|cv::FileStorage::MEMORY);
        std::vector<CameraCalibration,Eigen::aligned_allocator<CameraCalibration>> values;
        return getCalibrationViaConfig(values,file["cameras"]);
    }
};
void modelSpecificCameraCalibration() {
    CalibrationReaderProbe reader;
    const std::string common="%YAML:1.0\ncameras:\n  - T_SC: [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]\n"
        "    image_dimension: [160,160]\n    focal_length: [100.,100.]\n    principal_point: [80.,80.]\n";
    require(reader.accepts(common+"    cam_model: eucm\n    eucm_parameters: [0.6,1.]\n"),"EUCM must not require a pinhole distortion vector");
    require(reader.accepts(common+"    cam_model: pinhole\n    distortion_type: None\n"),"NoDistortion accepts an empty distortion vector");
    require(!reader.accepts(common+"    cam_model: unknown\n"),"unknown camera model must fail before stream renumbering");
    require(!reader.accepts(common+"    cam_model: eucm\n    eucm_parameters: [1.2,1.]\n"),"invalid EUCM domain rejected");
    require(!reader.accepts(common+"    cam_model: pinhole\n    distortion_type: radialtangential8\n    distortion_coefficients: [0.,0.,0.,0.]\n"),"eight-parameter distortion cannot index a four-element vector");
}
void imuGapAndAtomicPropagation() {
    auto p=parameters(); auto data=samples(1.0);
    data.erase(std::remove_if(data.begin(),data.end(),[](const auto& m){return m.timeStamp>timeAt(0.55) && m.timeStamp<timeAt(0.65);}),data.end());
    std::string error;
    require(!factor::validImuInterval(data,timeAt(0.5),timeAt(0.7),error,p.imu.max_sample_gap),"interior IMU gap rejected");
    require(factor::validImuInterval(data,timeAt(0.8),timeAt(0.9),error,p.imu.max_sample_gap),"old cached gap outside the requested interval is irrelevant");
    kinematics::Transformation pose; SpeedAndBias sb=SpeedAndBias::Zero(); const auto before=pose.T();
    require(!factor::propagateImu(data,p.imu,pose,sb,timeAt(0.5),timeAt(0.7)),"gap cannot become a valid propagation");
    require((pose.T()-before).norm()==0 && sb.norm()==0,"gap failure does not mutate output state");
}
void inertialPoseAcceptanceBounds() {
    const auto p=parameters(); kinematics::Transformation prediction;
    const kinematics::Transformation reasonable(Eigen::Vector3d(0.1,0,0),Eigen::Quaterniond(Eigen::AngleAxisd(0.01,Eigen::Vector3d::UnitX())));
    require(frontend_pose::inertialPoseConsistent(prediction,reasonable,0.1,p.estimator),"small inertial correction accepted");
    const kinematics::Transformation wrongRotation(Eigen::Vector3d::Zero(),Eigen::Quaterniond(Eigen::AngleAxisd(0.5,Eigen::Vector3d::UnitY())));
    require(!frontend_pose::inertialPoseConsistent(prediction,wrongRotation,0.1,p.estimator),"large rotation disagreement rejected");
    const kinematics::Transformation wrongTranslation(Eigen::Vector3d(3,0,0),Eigen::Quaterniond::Identity());
    require(!frontend_pose::inertialPoseConsistent(prediction,wrongTranslation,0.1,p.estimator),"large metric position disagreement rejected");
}
void failedSolveRollbackPreservesNextFrame() {
    for(const int retries:{0,1,3}) {
        auto p=parameters(); p.estimator.backend_max_retries=retries;
        std::atomic<int> count{0}; std::atomic<bool> publishedRejected{false}; std::atomic<uint64_t> latest{0};
        ThreadedSlam slam(p,""); slam.setBlocking(true);
        slam.setOptimisedGraphCallback([&](const State& state,const TrackingState&,std::shared_ptr<const AlignedMap<StateId,State>>,std::shared_ptr<const MapPointVector>) {
            if(state.id.value()==2) publishedRejected=true;
            latest=state.id.value(); ++count;
        });
        for(const auto& m:samples(3.0)) require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"enqueue rollback IMU");
        cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128));
        require(slam.addImages(timeAt(2.5),{{0,blank},{1,blank}}) && slam.processFrame(),"stage accepted reference");
        require(ThreadedSlamRegressionAccess::finish(slam),"commit reference before injected failure");
        ThreadedSlamRegressionAccess::injectFailingFrameAndPrepareNext(slam,timeAt(2.55),timeAt(2.6),blank);
        for(int attempt=0;attempt<retries;++attempt) {
            require(!slam.processFrame() && slam.hasPendingImages(),"retryable rejection preserves extracted next frame");
            require(slam.processFrame(),"launch a bounded retry");
        }
        require(slam.processFrame(),"exhausted retry rolls back and stages the next frame");
        require(ThreadedSlamRegressionAccess::finish(slam),"next frame commits across the dropped insertion");
        slam.stopThreading();
        require(count.load()==2 && latest.load()==3 && !publishedRejected.load(),"only accepted frames 1 and 3 are published");
        require(!slam.hasPendingWork(),"failed input does not occupy the writer slot forever");
    }
}
void unaidedTimeoutStopsPropagation() {
    auto p=parameters();
    ThreadedSlam slam(p,""); slam.setBlocking(true);
    cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128));
    auto imu=samples(8.0);
    for (int i=0;i<=21;++i) {
        const double t=2.5+0.25*i;
        while (!imu.empty() && imu.front().timeStamp<=timeAt(t+0.05)) {
            const auto& m=imu.front();
            require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"enqueue unaided IMU");
            imu.pop_front();
        }
        require(slam.addImages(timeAt(t),{{0,blank},{1,blank}}),"enqueue unaided frame");
        if (i<=20) require(slam.processFrame() && ThreadedSlamRegressionAccess::finish(slam),"bounded IMU propagation allowed");
        else require(!slam.processFrame() && slam.hasFatalError(),"stop before publishing more than five unaided seconds");
    }
    slam.stopThreading();
}
void stationaryReinitializationAfterLoss() {
    for(bool textured:{true,false}) {
        auto p=parameters();
        p.estimator.max_unaided_seconds=0.5;
        p.estimator.reinitialization_timeout_s=5;
        p.imu.zupt.enabled=true; // Zero velocity alone cannot restore visual support.
        p.imu.zupt.require_visual_confirmation=false;
        std::vector<std::pair<uint64_t,uint64_t>> published;
        ThreadedSlam slam(p,""); slam.setBlocking(true);
        slam.setOptimisedGraphCallback([&](const State& state,const TrackingState& tracking,
            std::shared_ptr<const AlignedMap<StateId,State>> updates,std::shared_ptr<const MapPointVector>) {
            if(tracking.segment && updates->begin()->first.value()<=3)
                throw std::runtime_error("reinitialized window retained an old state");
            published.emplace_back(state.id.value(),tracking.segment);
        });
        for(const auto& m:samples(9.0)) require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"recovery IMU");
        cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128)),pattern(160,160,CV_8UC1);
        cv::RNG rng(1234); rng.fill(pattern,cv::RNG::UNIFORM,0,256);
        cv::Mat shifted=blank.clone();
        pattern.colRange(0,150).copyTo(shifted.colRange(10,160));
        for(int i=0;i<=24;++i) {
            const auto& im=textured && i>=14?(i<18?pattern:shifted):blank;
            require(slam.addImages(timeAt(2.5+i*0.25),{{0,im},{1,im}}),"recovery images");
            for(int n=0;n<8 && slam.hasPendingWork() && !slam.hasFatalError();++n) slam.processFrame();
            if(slam.hasFatalError()) break;
            require(!slam.hasPendingWork(),"visual recovery must not stall");
            if(textured && i==22) break;
        }
        slam.stopThreading();
        require(published.size()>=3 && published[2].first==3 && published[2].second==0,"last allowed prediction");
        if(textured) require(!slam.hasFatalError() && slam.awaitingReinitialization()
            && ThreadedSlamRegressionAccess::ingestedFirstFrame(slam) && published.size()>3 && published[3].first==23
            && published[3].second==1,"resume in a new segment only after fresh stationary image support");
        else require(slam.hasFatalError() && published.size()==3 && slam.lastError().find("reinitialization")!=std::string::npos,
            "a static IMU and blank images never produce repeated false restarts");
    }
}
void stationaryLidarReinitializationAfterLoss() {
    auto p=parameters();
    p.mode=SlamMode::Lio;
    p.lidar.emplace();
    p.imu.zupt.enabled=true;
    p.estimator.max_unaided_seconds=1.5;
    p.estimator.reinitialization_timeout_s=6;
    std::vector<TrackingState> published;
    ThreadedSlam slam(p,""); slam.setBlocking(true);
    slam.setOptimisedGraphCallback([&](const State&,const TrackingState& tracking,
        std::shared_ptr<const AlignedMap<StateId,State>>,std::shared_ptr<const MapPointVector>) {
        published.push_back(tracking);
    });
    for(const auto& m:samples(10.0))
        require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"LIO recovery IMU");
    bool waiting=false;
    for(int i=25;i<=95;++i) {
        const int64_t end=int64_t(i)*100000000;
        std::vector<lidar::Point> scan;
        if(i>=45) {
            for(int a=-20;a<=20;++a) for(int b=-20;b<=20;++b) {
                const float x=.1f*a,y=.1f*b;
                scan.push_back({3,x,y}); scan.push_back({x,3,y}); scan.push_back({x,y,3});
            }
            for(size_t j=0;j<scan.size();++j)
                scan[j].timestampNs=end-100000000+int64_t(j)*100000000/int64_t(scan.size());
        }
        require(slam.addLidarScan(end,std::move(scan)),"LIO recovery scan");
        for(int n=0;n<8 && slam.hasPendingWork() && !slam.hasFatalError();++n) slam.processFrame();
        require(!slam.hasPendingWork() && !slam.hasFatalError(),"LIO recovery must not stall");
        waiting=waiting||slam.awaitingReinitialization();
        if(waiting && !slam.awaitingReinitialization()) break;
    }
    slam.stopThreading();
    require(waiting && !slam.awaitingReinitialization() && !published.empty() &&
        published.back().segment==1 && published.back().trackingQuality==TrackingQuality::Good,
        "LIO requires a fresh static scene and a fully constrained map after loss");
}
void failedCommitIsTerminal() {
    auto p=parameters(); ThreadedSlam slam(p,""); slam.setBlocking(true);
    for (const auto& m:samples(3.0)) require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"enqueue commit IMU");
    cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128));
    require(slam.addImages(timeAt(2.5),{{0,blank},{1,blank}}) && slam.processFrame(),"stage commit test");
    require(!ThreadedSlamRegressionAccess::simulateCommitFailure(slam) && slam.hasFatalError(),"post-solve exception stops segment");
    require(!slam.hasPendingWork() && !slam.processFrame(),"never solve the advanced frame twice");
    slam.stopThreading();
}
void imuGapStopsCurrentSegment() {
    auto p=parameters(); auto data=samples(3.0);
    data.erase(std::remove_if(data.begin(),data.end(),[](const auto& m){return m.timeStamp>timeAt(2.6) && m.timeStamp<timeAt(2.7);}),data.end());
    ThreadedSlam slam(p,""); slam.setBlocking(true);
    for(const auto& m:data) require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"enqueue gap test IMU");
    cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128));
    require(slam.addImages(timeAt(2.5),{{0,blank},{1,blank}}) && slam.processFrame(),"initialize before physical gap");
    require(ThreadedSlamRegressionAccess::finish(slam),"accept pre-gap estimate");
    require(slam.addImages(timeAt(2.75),{{0,blank},{1,blank}}),"enqueue image after gap");
    require(!slam.processFrame() && slam.hasFatalError(),"physical gap terminates the current segment explicitly");
    require(!slam.addImages(timeAt(2.8),{{0,blank}}),"faulted segment rejects further input");
    slam.stopThreading();
}
void eucmBackProjectionJacobian() {
    cameras::EucmCamera camera(640,480,220,210,320,240,0.6,1.0);
    for(const Eigen::Vector2d pixel:std::vector<Eigen::Vector2d>{{320,240},{100,100},{550,390}}) {
        Eigen::Vector3d ray; Eigen::Matrix<double,3,2> analytic,numeric;
        require(camera.backProject(pixel,&ray,&analytic),"EUCM valid pixel");
        for(int c=0;c<2;++c) {
            Eigen::Vector2d plus=pixel,minus=pixel; plus[c]+=1e-4; minus[c]-=1e-4; Eigen::Vector3d a,b;
            require(camera.backProject(plus,&a) && camera.backProject(minus,&b),"EUCM derivative samples"); numeric.col(c)=(a-b)/2e-4;
        }
        require(analytic.norm()>0,"EUCM bearing derivative must not vanish");
        debug::recordDerivative("eucm_pixel_"+std::to_string(int(pixel.x()))+"_"+std::to_string(int(pixel.y())),
            (analytic-numeric).norm(),numeric.norm(),1e-6,1e-10);
    }
}
void stationaryPoseEntryRejectsMotion() {
    const auto data=samples(2.0);
    cgmli::ceres::ImuStationarityOptions options;
    cgmli::ceres::ImuStationarityStatistics statistics;
    const kinematics::Transformation original(Eigen::Vector3d(1,2,3),
        Eigen::Quaterniond(Eigen::AngleAxisd(0.3,Eigen::Vector3d::UnitX())));
    const auto reject=[&](const ImuMeasurementDeque& input,const char* label) {
        auto pose=original;
        require(!cgmli::ceres::ImuError::initPose(input,pose,options,&statistics),label);
        require((pose.T()-original.T()).norm()==0 && !statistics.reason.empty(),"failed direct init preserves pose and provides reason");
    };
    reject({},"empty direct initialization");
    reject(ImuMeasurementDeque(data.begin(),data.begin()+10),"short duration cannot prove stationarity");
    auto invalid=data; invalid[1].timeStamp=invalid[0].timeStamp; reject(invalid,"duplicate timestamp");
    invalid=data; invalid.erase(invalid.begin()+20,invalid.begin()+40); reject(invalid,"IMU sampling gap");
    invalid=data; invalid[3].measurement.gyroscopes.x()=std::numeric_limits<double>::quiet_NaN(); reject(invalid,"non-finite gyroscope");
    auto turning=data; for(auto& m:turning) m.measurement.gyroscopes.z()=0.3;
    reject(turning,"constant rotation must fail even with zero covariance");
    auto vibrating=data;
    for(size_t i=0;i<vibrating.size();++i) vibrating[i].measurement.accelerometers.x()=i%2?2:-2;
    reject(vibrating,"accelerometer covariance rejects vibration");
    vibrating=data;
    for(size_t i=0;i<vibrating.size();++i) vibrating[i].measurement.gyroscopes.x()=i%2?0.1:-0.1;
    reject(vibrating,"gyroscope covariance rejects angular oscillation");
    invalid=data; for(auto& m:invalid) m.measurement.accelerometers.setZero(); reject(invalid,"free fall is not stationary gravity");
    invalid=data; for(auto& m:invalid) m.measurement.accelerometers.z()=12; reject(invalid,"constant force with zero covariance must fail gravity gate");
    auto pose=original;
    require(cgmli::ceres::ImuError::initPose(data,pose),"legacy two-argument entry enforces valid stationary startup");
    auto noisy=data; Eigen::Vector3d mean=Eigen::Vector3d::Zero();
    for(size_t i=0;i<noisy.size();++i) {
        noisy[i].measurement.accelerometers.x()=i%2?0.02:-0.02;
        noisy[i].measurement.accelerometers.y()=i%3?0.01:-0.01;
        mean+=noisy[i].measurement.accelerometers;
    }
    mean/=double(noisy.size()); Eigen::Matrix3d reference=Eigen::Matrix3d::Zero();
    for(const auto& m:noisy) { const Eigen::Vector3d d=m.measurement.accelerometers-mean; reference+=d*d.transpose(); }
    reference/=double(noisy.size()-1);
    require(cgmli::ceres::ImuError::initPose(noisy,pose,options,&statistics),"low stationary sensor noise accepted");
    debug::recordError("startup_sample_covariance_error",(statistics.accelCovariance-reference).norm(),1e-12);
    auto csv=debug::artifactFile("startup_stationarity_covariance.csv");
    if(csv) {
        csv<<"row,column,welford,independent_two_pass\n";
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) csv<<r<<','<<c<<','<<statistics.accelCovariance(r,c)<<','<<reference(r,c)<<'\n';
    }
    auto inverted=data; for(auto& m:inverted) m.measurement.accelerometers.z()=-9.81;
    require(cgmli::ceres::ImuError::initPose(inverted,pose),"antiparallel stationary gravity remains supported");
    debug::recordError("antiparallel_gravity_error",(pose.C()*(-Eigen::Vector3d::UnitZ())-Eigen::Vector3d::UnitZ()).norm(),1e-12);
    auto calibrated=data;
    options.gravity=9.80665; options.accelBias=Eigen::Vector3d(0.2,-0.1,0.3); options.gyroBiasPrior=Eigen::Vector3d(0.1,0,0);
    for(auto& m:calibrated) {
        m.measurement.accelerometers=options.accelBias+options.gravity*Eigen::Vector3d::UnitZ();
        m.measurement.gyroscopes=options.gyroBiasPrior;
    }
    require(cgmli::ceres::ImuError::initPose(calibrated,pose,options,&statistics),"known sensor biases and local gravity are respected");
    debug::recordError("calibrated_stationary_gravity_error",(pose.C()-Eigen::Matrix3d::Identity()).norm(),1e-12);
}
void stationaryInitializationAndAtomicFailure() {
    const auto p=parameters(); const auto data=samples(3.0);
    kinematics::Transformation pose; SpeedAndBias sb=SpeedAndBias::Zero(); std::string error;
    require(factor::initializeImu(data,p.imu,timeAt(2.5),pose,sb,error),"stationary initialization");
    require((pose.C()-Eigen::Matrix3d::Identity()).norm()<1e-12,"parallel gravity must remain finite and aligned");
    debug::recordError("stationary_gravity_rotation_error",(pose.C()-Eigen::Matrix3d::Identity()).norm(),1e-12);
    auto init=debug::artifactFile("initial_state.csv");
    if(init) {
        init<<"variable,index,value\n";
        for(int i=0;i<3;++i) init<<"position,"<<i<<','<<pose.r()[i]<<'\n';
        for(int i=0;i<9;++i) init<<"speed_bias,"<<i<<','<<sb[i]<<'\n';
    }
    const auto originalPose=pose; const auto originalSb=sb;
    require(!factor::propagateImu({},p.imu,pose,sb,timeAt(0.5),timeAt(0.6)),"missing IMU rejected");
    require((pose.T()-originalPose.T()).norm()==0 && (sb-originalSb).norm()==0,"propagation failure is atomic");
    auto moving=data; for(size_t i=0;i<moving.size();++i) moving[i].measurement.gyroscopes.x()=i%2?1.0:-1.0;
    require(!factor::initializeImu(moving,p.imu,timeAt(2.5),pose,sb,error),"moving startup cannot claim zero velocity");
    require((pose.T()-originalPose.T()).norm()==0 && (sb-originalSb).norm()==0,"moving initialization preserves both pose and speed/bias");
}
void nativeSecondNewestImuReplay() {
    const auto p=parameters(); const auto data=samples(1.2);
    backend::BackendOptions options; options.windowSize=2;
    backend::SlidingWindowManager window(options); std::string error;
    const auto state=[](uint64_t id) {
        backend::StateEstimate s; s.id=StateId(id); s.timestamp=timeAt(0.2*double(id)); return s;
    };
    for(uint64_t id=1;id<=2;++id) require(window.append(state(id),error),"IMU replay state");
    require(window.addFactor(factor::makeBodyImuRecord(data,p.imu,state(1),state(2))).accepted(),"initial replayable IMU");
    {
        auto graph=window.graph();
        const auto ready=[&] { return pipeline::completeImuEdge(graph,StateId(1),StateId(2),timeAt(.2),timeAt(.4)); };
        require(ready() && !pipeline::completeImuEdge(graph,StateId(2),StateId(1),timeAt(.2),timeAt(.4)) &&
            !pipeline::completeImuEdge(graph,StateId(1),StateId(2),timeAt(.2),timeAt(.5)),"retry requires exact IMU endpoints");
        auto& edge=graph.factors.begin()->second;
        edge.solveEnabled=false;
        require(!ready(),"disabled IMU cannot certify recovery");
        edge.solveEnabled=true;
        auto partial=std::make_shared<backend::ImuFactorReplay>(*edge.imuReplay);
        partial->completeSamples=false;
        edge.imuReplay=partial;
        require(!ready(),"partial IMU cannot certify recovery");
    }
    auto trace=debug::artifactFile("second_newest_imu_replay.csv");
    if(trace) trace<<"frame,raw_samples,active_imu,prior_reused,residual_error,jacobian_error\n";
    for(uint64_t id=3;id<=4;++id) {
        require(window.append(state(id),error),"replay append");
        require(window.addFactor(factor::makeBodyImuRecord(data,p.imu,state(id-1),state(id))).accepted(),"next replayable IMU");
        const auto report=window.marginalize(backend::MarginalizationPolicy::MARGIN_SECOND_NEW);
        require(report.success && (report.imuMode=="incremental" || report.imuMode=="reintegrated") && report.replacedImuFactors==2
            && report.activeImuFactors==1 && report.priorReused && !window.graph().prior,
            "replace two edges with one nonlinear interval, without an IMU prior duplicate");
        require(window.graph().factors.size()==1,"replay leaves exactly one edge");
        const auto& merged=window.graph().factors.begin()->second;
        const auto direct=factor::makeBodyImuRecord(data,p.imu,state(1),state(id));
        require(merged.keys==direct.keys && merged.imuReplay && merged.imuReplay->samples.size()==direct.imuReplay->samples.size(),
            "concatenated support equals direct integration support");
        for(size_t i=1;i<merged.imuReplay->samples.size();++i)
            require(merged.imuReplay->samples[i-1].timeStamp<merged.imuReplay->samples[i].timeStamp,"shared brackets are deduplicated");
        std::vector<Eigen::VectorXd> storage;
        for(auto key:merged.keys) storage.push_back(window.graph().blocks.at(key).value);
        storage[2][0]+=0.01; storage[3][1]-=0.02; storage[1][3]+=1e-4;
        std::vector<const double*> x; std::vector<Eigen::VectorXd> ja,jb; std::vector<double*> pa,pb;
        for(const auto& value:storage) { x.push_back(value.data()); ja.emplace_back(15*value.size()); jb.emplace_back(15*value.size()); }
        for(size_t i=0;i<ja.size();++i) { pa.push_back(ja[i].data()); pb.push_back(jb[i].data()); }
        Eigen::Matrix<double,15,1> ra,rb;
        require(merged.cost->Evaluate(x.data(),ra.data(),pa.data()) && direct.cost->Evaluate(x.data(),rb.data(),pb.data()),"merged/direct factor evaluation");
        debug::recordError("merged_imu_residual_"+std::to_string(id),(ra-rb).norm(),1e-9);
        double maximumError=0;
        for(size_t i=0;i<ja.size();++i) {
            const double e=(ja[i]-jb[i]).norm(); maximumError=std::max(maximumError,e);
            debug::recordDerivative("merged_imu_J_"+std::to_string(id)+"_"+std::to_string(i),e,jb[i].norm(),1e-8,1e-8);
        }
        require(window.valid(error),"merged frame payload and graph remain consistent");
        if(trace) trace<<id<<','<<merged.imuReplay->samples.size()<<','<<report.activeImuFactors<<','<<report.priorReused<<','<<(ra-rb).norm()<<','<<maximumError<<'\n';
    }
    require(window.append(state(5),error),"merge rollback append");
    auto conflicting=factor::makeBodyImuRecord(data,p.imu,state(4),state(5));
    auto payload=std::make_shared<backend::ImuFactorReplay>(*conflicting.imuReplay);
    payload->samples.front().measurement.accelerometers.x()+=1;
    conflicting.imuReplay=payload;
    require(window.addFactor(std::move(conflicting)).accepted(),"stage conflicting replay material");
    const auto before=window.graph(); const auto historySize=window.history().size();
    const auto failed=window.marginalize(backend::MarginalizationPolicy::MARGIN_SECOND_NEW);
    require(!failed.success && window.size()==3 && window.frames().find(StateId(4))
        && window.history().size()==historySize && window.graph().factors.size()==before.factors.size(),
        "failed merge must not evict a state, consume evidence or partially insert a replacement");
    for(const auto& item:before.factors) require(window.graph().factors.at(item.first).cost==item.second.cost
        && window.graph().factors.at(item.first).imuReplay==item.second.imuReplay,"failed merge keeps original immutable factors");
}
void scopedPoseVelocityKeepsWindowAndCalibration() {
    using namespace backend;
    const auto p=parameters();
    const auto data=samples(0.8);
    BackendOptions options; options.windowSize=2;
    std::vector<cv::KeyPoint> points;
    for(int i=0;i<8;++i) points.emplace_back(36.f+22.f*(i%4),36.f+24.f*(i/4),31.f);
    const auto populate=[&](FixedLagBackend& target,uint64_t gyroBiasStepFrame) {
        std::string error;
        require(target.initializeCalibration(makeRigCalibration(p.nCameraSystem,kinematics::Transformation()).parameterBlocks(),error),
            "scoped calibration setup");
        StateEstimate previous;
        for(uint64_t i=1;i<=3;++i) {
            StateEstimate state; state.id=StateId(i); state.timestamp=timeAt(0.2*double(i));
            state.visual=SensorHealth::Valid; state.keyframe=i==1;
            if(i>=2) {
                const double direction=i==2?-1.0:1.0;
                state.T_WB.set(Eigen::Vector3d(direction*0.001,0,0),Eigen::Quaterniond::Identity());
                state.speedBias[0]=direction*0.005;
            }
            // A bias step leaves a large residual on just one edge because the local solve holds biases fixed.
            if(gyroBiasStepFrame && i>=gyroBiasStepFrame) state.speedBias[3]=0.002;
            MultiFrame frame(p.nCameraSystem,state.timestamp,i);
            frame.resetKeypoints(0,points);
            require(target.append(state,frame,data,error),"append scoped fixture");
            if(i>1) require(target.addFactor(factor::makeBodyImuRecord(data,p.imu,previous,state)).accepted(),"scoped IMU edge");
            previous=state;
        }
        for(size_t i=0;i<points.size();++i) {
            const LandmarkId id(i+1);
            require(target.addLandmark(id,{1,0,i},0.25,error),"scoped anchor");
            require(target.addObservation(id,{2,0,i},error) && target.addObservation(id,{3,0,i},error),"scoped live observations");
        }
        require(target.window().canOptimizeLatestTwo(),"eligible two-frame fixture");
    };
    FixedLagBackend backend(options);
    populate(backend,0);
    const auto before=backend.window().graph();
    const auto pose=BlockKey::pose(StateId(3)),speed=BlockKey::speedBias(StateId(3));
    SolveBudget budget; budget.latestTwoPoseVelocityOnly=true;
    budget.minIterations=1;
    const auto rejected=backend.step({}, {}, [](const BackendGraph&,std::string& reason) {
        reason="forced scoped rejection"; return false;
    }, {}, {}, budget);
    require(!rejected.accepted && !backend.snapshot() && backend.window().size()==3,
        "failed scoped solve leaves the same epoch ready for a full retry");
    for(const auto& item:before.blocks)
        require((backend.window().graph().blocks.at(item.first).value-item.second.value).norm()==0,"scoped rollback restores all values");
    for(const auto& item:before.factors)
        require(backend.window().graph().factors.at(item.first).lifecycle==item.second.lifecycle,"scoped rollback restores factor lifecycle");

    int calibrationRequests=0;
    const auto accepted=backend.step({},[&](BlockKey,const BackendGraph&) {++calibrationRequests; return true;}, {}, {}, {}, budget);
    require(accepted.accepted && accepted.solve.effectiveParameters==18 && accepted.solve.linearSolverUsed=="DENSE_QR"
        && accepted.solve.residualBlocks==2*points.size()+2 && accepted.solve.activeLandmarks==0
        && accepted.solve.postSolveResiduals[1].factors==2,
        "scoped problem includes both frames' measurements and 18 free coordinates");
    require(calibrationRequests==0 && accepted.marginalization &&
        accepted.marginalization->removed==StateId(2) && accepted.marginalization->replacedImuFactors==2,
        "scoped solve freezes calibration and still merges IMU on normal eviction");
    const auto& after=backend.window().graph();
    for(const auto& item:after.blocks) {
        const auto& old=before.blocks.at(item.first);
        if(item.first==pose) continue;
        const Eigen::VectorXd delta=item.second.value-old.value;
        require((item.first==speed?delta.tail<6>().norm():delta.norm())==0,"scoped solve changes only pose and velocity");
    }
    require((after.blocks.at(pose).value.head<3>()).norm()<0.001 &&
        std::abs(after.blocks.at(speed).value[0])<0.005,"scoped solve corrects latest pose and velocity");
    require(accepted.retiredState && accepted.retiredState->id==StateId(2)
        && accepted.retiredState->T_WB.r().norm()<0.001 && std::abs(accepted.retiredState->speedBias[0])<0.005
        && (accepted.retiredState->speedBias.tail<6>()-before.blocks.at(BlockKey::speedBias(StateId(2))).value.tail<6>()).norm()==0,
        "scoped solve corrects penultimate pose and velocity with fixed biases before eviction");

    budget.skipPreNis=true;
    auto gatedBudget=budget;
    gatedBudget.gateLightweightNewImuNis=true;
    FixedLagBackend oldConflict(options);
    populate(oldConflict,2);
    const auto oldOnly=oldConflict.step({}, {}, {}, {}, {}, gatedBudget);
    require(oldOnly.accepted && oldOnly.solve.lightweightOldImu.after>60 && oldOnly.solve.lightweightNewImu.after<=60,
        "large old-edge NIS is diagnostic when the new edge passes");
    require(oldOnly.solve.lightweightOldImu.factor!=oldOnly.solve.lightweightNewImu.factor
        && std::isfinite(oldOnly.solve.lightweightOldImu.before) && std::isfinite(oldOnly.solve.lightweightNewImu.before),
        "both directed edges report pre-solve NIS even when the general pre-gate is skipped");
    FixedLagBackend newConflict(options);
    populate(newConflict,3);
    const auto gated=newConflict.step({}, {}, {}, {}, {}, gatedBudget);
    require(!gated.accepted && !newConflict.snapshot() && newConflict.window().size()==3
        && gated.solve.lightweightNewImu.after>60 && gated.solve.lightweightOldImu.after<=60,
        "the enabled newest-edge gate rejects the same staged epoch before eviction or publication");
    const auto newOnly=newConflict.step({}, {}, {}, {}, {}, budget);
    require(newOnly.accepted && newConflict.snapshot() && newConflict.window().size()==2
        && newOnly.solve.lightweightNewImu.after>60 && newOnly.solve.lightweightOldImu.after<=60,
        "large finite new-edge NIS is diagnostic and the scoped solve still commits");
    require(newOnly.marginalization && newOnly.marginalization->removed==StateId(2)
        && newOnly.marginalization->replacedImuFactors==2,
        "scoped solve with large new-edge NIS still evicts and merges the IMU bridge");
#ifdef CGMLI_ENABLE_CUDA_ORB
    int devices=0;
    if(cudaGetDeviceCount(&devices)==cudaSuccess && devices) {
        options.visualBatchMode=VisualBatchMode::Schur;
        FixedLagBackend device(options);
        populate(device,0);
        const auto step=device.step({}, {}, {}, {}, {}, budget);
        require(step.accepted && step.solve.linearSolverUsed=="GPU_DENSE_CHOLESKY" && step.solve.effectiveParameters==18,
            "two-frame problem takes the native GPU solve with no free landmarks");
        require(std::abs(step.solve.initialCost-accepted.solve.initialCost)<1e-7 &&
            step.solve.finalCost<=step.solve.initialCost && step.solve.postSolveResiduals[1].maxNis<1,
            "GPU lightweight solve agrees with the host objective and respects IMU geometry");
    }
#endif
}
void automaticEvictionKeepsImuChain() {
    using namespace backend;
    const auto p=parameters(); const auto data=samples(3.0);
    BackendOptions options; options.windowSize=2; options.maxImuIntervalSeconds=0.5;
    const auto state=[](uint64_t id) {
        StateEstimate s; s.id=StateId(id); s.timestamp=timeAt(0.25*double(id)); return s;
    };
    FixedLagBackend backend(options); std::string error;
    for(uint64_t id=1;id<=10;++id) {
        require(backend.append(state(id),error),"automatic IMU chain append");
        if(id==1) {
            const auto& blocks=backend.window().graph().blocks;
            require(backend.addFactor(makeParameterPrior(blocks.at(BlockKey::pose(StateId(1))),
                Eigen::Matrix<double,6,6>::Identity())).accepted(),"anchor pose");
            require(backend.addFactor(makeParameterPrior(blocks.at(BlockKey::speedBias(StateId(1))),
                Eigen::Matrix<double,9,9>::Identity())).accepted(),"anchor velocity and bias");
        } else {
            require(backend.addFactor(factor::makeBodyImuRecord(data,p.imu,state(id-1),state(id))).accepted(),
                "valid short IMU edge");
        }
        if(id<3) continue;
        const auto expected=id%2 ? MarginalizationPolicy::MARGIN_SECOND_NEW : MarginalizationPolicy::MARGIN_OLD;
        require(backend.window().choosePolicy()==expected,
            "allow the exact duration boundary but retain the middle epoch before its IMU edge would be suppressed");
        // In the first SECOND_NEW step the prior on pose 1 survives untouched.
        // The outer rollback checkpoint is sufficient to protect it.
        const auto retainedId=backend.window().graph().factors.begin()->first;
        const auto retainedAddress=reinterpret_cast<uintptr_t>(&backend.window().graph().factors.begin()->second);
        const auto result=backend.step();
        require(result.accepted && result.marginalization && result.marginalization->policy==expected,
            "automatic IMU-only window remains solvable during sustained visual outage");
        const auto& window=backend.window();
        require(result.marginalization->suppressedImuFactors==0 && result.marginalization->activeImuFactors==1
            && window.size()==2 && window.valid(error),"automatic eviction never severs or duplicates the IMU chain");
        const auto& factors=window.graph().factors;
        if(id==3) require(reinterpret_cast<uintptr_t>(&factors.at(retainedId))==retainedAddress,
            "checkpoint-backed eviction transfers retained factor nodes without cloning them");
        const auto edge=std::find_if(factors.begin(),factors.end(),[](const auto& f){return f.second.imuReplay!=nullptr;});
        require(edge!=factors.end() && edge->second.participates()
            && edge->second.keys[0]==BlockKey::pose(window.order().front())
            && edge->second.keys[2]==BlockKey::pose(StateId(id)),"live bridge joins both retained epochs");
    }
}
void windowImuMedianRejectsBeforeCommit() {
    using namespace backend;
    const auto p=parameters(); const auto data=samples(1.5);
    BackendOptions options; options.windowSize=3;
    FixedLagBackend estimator(options); std::string error;
    StateEstimate previous;
    for(uint64_t id=1;id<=4;++id) {
        StateEstimate s; s.id=StateId(id); s.timestamp=timeAt(id*0.25);
        // Fixed, inconsistent displacements with zero velocity force a bad IMU residual.
        s.T_WB.set(Eigen::Vector3d(0.02*id,0,0),Eigen::Quaterniond::Identity());
        require(estimator.append(s,error),"IMU median state");
        require(estimator.configureParameter(BlockKey::pose(s.id),true,{},{},error),"fixed pose");
        if(id>1) require(estimator.addFactor(factor::makeBodyImuRecord(data,p.imu,previous,s)).accepted(),
            "IMU median edge");
        const auto& sb=estimator.window().graph().blocks.at(BlockKey::speedBias(s.id));
        require(estimator.addFactor(makeParameterPrior(sb,1e5*Eigen::Matrix<double,9,9>::Identity())).accepted(),
            "strong stationary velocity reference");
        previous=s;
    }
    SolveBudget budget; budget.maxWindowImuMedianNis=1;
    const auto rejected=estimator.step(std::nullopt,{},{},{},{},budget);
    require(!rejected.accepted && rejected.solve.retryable && !rejected.marginalization
        && rejected.solve.postSolveResiduals[1].medianNis>budget.maxWindowImuMedianNis
        && rejected.message.find("median")!=std::string::npos && estimator.window().size()==4
        && !estimator.snapshot(),"high IMU median rolls back before marginalization, leaving inputs for retry");
    for(uint64_t id=2;id<=4;++id)
        require(estimator.configureParameter(BlockKey::pose(StateId(id)),false,{},{},error),"release inconsistent pose");
    const auto recovered=estimator.step(std::nullopt,{},{},{},{},budget);
    require(recovered.accepted && recovered.marginalization && estimator.window().size()==3
        && recovered.solve.postSolveResiduals[1].medianNis<=budget.maxWindowImuMedianNis,
        "consistent retry publishes and evicts exactly once");
}
void disconnectedImuTailRequiresAnchor() {
    using namespace backend;
    const auto p=parameters(); const auto data=samples(2.0);
    BackendOptions options; options.windowSize=3; options.maxImuIntervalSeconds=0.5;
    FixedLagBackend estimator(options); std::string error;
    StateEstimate previous;
    for(uint64_t id=1;id<=4;++id) {
        StateEstimate s; s.id=StateId(id); s.timestamp=timeAt(id==1?0.25:0.5+id*0.25);
        require(estimator.append(s,error),"disconnected IMU tail append");
        if(id>1) require(estimator.addFactor(factor::makeBodyImuRecord(data,p.imu,previous,s)).accepted(),
            "short tail after a storage-only interval");
        const auto& blocks=estimator.window().graph().blocks;
        if(id==1) require(estimator.addFactor(makeParameterPrior(blocks.at(BlockKey::pose(s.id)),
            Eigen::Matrix<double,6,6>::Identity())).accepted(),"anchor old trajectory");
        if(id<=2) require(estimator.addFactor(makeParameterPrior(blocks.at(BlockKey::speedBias(s.id)),
            Eigen::Matrix<double,9,9>::Identity())).accepted(),"a velocity prior cannot anchor a pose");
        previous=s;
    }
    const auto before=estimator.window().graph().factors;
    const auto failed=estimator.step();
    require(!failed.accepted && failed.message.find("disconnected")!=std::string::npos
        && !estimator.snapshot() && estimator.window().size()==4,"reject floating IMU tail even with an active newest edge");
    const auto& restored=estimator.window().graph().factors;
    require(restored.size()==before.size() && estimator.window().valid(error),"failed eviction restores a valid window");
    for(const auto& item:before) {
        const auto& current=restored.at(item.first);
        require(item.second.keys==current.keys && item.second.cost==current.cost
            && item.second.lifecycle==current.lifecycle,"failed eviction restores original measurement identity");
    }
    const auto& pose=estimator.window().graph().blocks.at(BlockKey::pose(StateId(2)));
    require(estimator.addFactor(makeParameterPrior(pose,Eigen::Matrix<double,6,6>::Identity())).accepted(),
        "an independent pose observation anchors the tail");
    require(estimator.step().accepted,"a separately anchored IMU segment can start past a stored gap");
}
void longImuIntervalsAreStorageOnly() {
    const auto p=parameters(); const auto data=samples(25.0); backend::BackendOptions options;
    options.windowSize=2; options.maxImuSamplesPerEpoch=1600;
    backend::SlidingWindowManager window(options); std::string error;
    const auto state=[](uint64_t id) {
        backend::StateEstimate s; s.id=StateId(id); s.timestamp=timeAt(id==1?0.1:6.0*double(id-1)); return s;
    };
    for(uint64_t id=1;id<=3;++id) {
        require(window.append(state(id),error),"long interval append");
        if(id>1) require(window.addFactor(factor::makeBodyImuRecord(data,p.imu,state(id-1),state(id))).accepted(),"long interval input edge");
    }
    const auto first=window.marginalize(backend::MarginalizationPolicy::MARGIN_SECOND_NEW);
    require(first.success && first.activeImuFactors==0 && first.suppressedImuFactors==1
        && first.consumedFactors==0 && !window.graph().prior,"overlong replacement cannot enter a new prior");
    const auto& stored=window.graph().factors.begin()->second;
    require(!stored.solveEnabled && !stored.imuReplay->completeSamples && stored.imuReplay->samples.size()<=options.maxImuSamplesPerEpoch,
        "suppressed raw storage remains bounded with explicit incomplete flag");
    require(window.append(state(4),error) && window.addFactor(factor::makeBodyImuRecord(data,p.imu,state(3),state(4))).accepted(),
        "new short IMU edge remains eligible beside stored long interval");
    auto graph=window.graph(); backend::FactorRecord pose=backend::makeParameterPrior(graph.blocks.at(backend::BlockKey::pose(StateId(3))),
        Eigen::Matrix<double,6,6>::Identity()); pose.id=1000; pose.lifecycle=backend::FactorLifecycle::Active; graph.factors.emplace(pose.id,pose);
    auto sb=backend::makeParameterPrior(graph.blocks.at(backend::BlockKey::speedBias(StateId(3))),Eigen::Matrix<double,9,9>::Identity());
    sb.id=1001; sb.lifecycle=backend::FactorLifecycle::Active; graph.factors.emplace(sb.id,sb);
    const auto solved=backend::BackendOptimizer(options).optimize(graph);
    require(solved.accepted && solved.residualBlocks==3,"Ceres uses the short edge and priors, never the deliberately unevaluable long cost");
    auto referenceGraph=window.graph();
    const auto prior=backend::Marginalizer(options).compute(referenceGraph,{backend::BlockKey::pose(StateId(1)),backend::BlockKey::speedBias(StateId(1))});
    require(prior.success && prior.consumed.empty() && !prior.prior,"long edge excluded from OLD/general Schur selection too");
    const auto second=window.marginalize(backend::MarginalizationPolicy::MARGIN_SECOND_NEW);
    require(second.success && second.suppressedImuFactors==1 && !window.graph().prior && window.valid(error),
        "suppressed interval continues concatenating without a prior-bridge fallback");
}
void fractionalIncrementalImuMatchesFullReplay() {
    auto p=parameters(); ImuMeasurementDeque data;
    for(int i=0;i<=200;++i) {
        const double t=i/200.0;
        data.emplace_back(timeAt(t),ImuSensorReadings(Eigen::Vector3d(0.15+0.1*t,-0.07,0.08*t),
            Eigen::Vector3d(0.2*t,0.1*std::sin(t),p.imu.g+0.03)));
    }
    backend::StateEstimate a,b,c; a.id=StateId(1); b.id=StateId(2); c.id=StateId(3);
    a.timestamp=timeAt(0.1013); b.timestamp=timeAt(0.4077); c.timestamp=timeAt(0.7352);
    a.speedBias.segment<3>(3)=Eigen::Vector3d(0.002,-0.001,0.003); a.speedBias.tail<3>()=Eigen::Vector3d(0.01,-0.02,0.03);
    b.speedBias=a.speedBias; c.speedBias=a.speedBias;
    const auto left=factor::makeBodyImuRecord(data,p.imu,a,b),right=factor::makeBodyImuRecord(data,p.imu,b,c);
    backend::FactorRecord merged; std::string error;
    require(factor::mergeBodyImuRecords(left,right,a,c,1000,merged,error)
        && merged.imuReplay->integrationMode=="incremental","fractional image boundaries use complete-sample prefix cache");
    const auto direct=factor::makeBodyImuRecord(data,p.imu,a,c);
    Eigen::Matrix<double,7,1> poses[2];
    poses[0]<<a.T_WB.r(),a.T_WB.q().coeffs();
    poses[1]<<c.T_WB.r(),c.T_WB.q().coeffs();
    const double* x[]{poses[0].data(),a.speedBias.data(),poses[1].data(),c.speedBias.data()};
    factor::BodyImuDiagnostics m,d;
    require(factor::diagnoseBodyImu(*merged.cost,x,m) && factor::diagnoseBodyImu(*direct.cost,x,d),"fractional replay diagnostics");
    debug::recordDerivative("fractional_incremental_covariance",(m.covariance-d.covariance).norm(),d.covariance.norm(),1e-10,1e-18);
    debug::recordDerivative("fractional_incremental_physical_residual",(m.physical-d.physical).norm(),d.physical.norm(),1e-9,1e-10);
    Eigen::Matrix<double,15,1> rm,rd; std::vector<Eigen::VectorXd> jm,jd; std::vector<double*> pm,pd;
    for(int n:{7,9,7,9}) { jm.emplace_back(15*n); jd.emplace_back(15*n); }
    for(size_t i=0;i<jm.size();++i) { pm.push_back(jm[i].data()); pd.push_back(jd[i].data()); }
    require(merged.cost->Evaluate(x,rm.data(),pm.data()) && direct.cost->Evaluate(x,rd.data(),pd.data()),"fractional cached/full derivatives");
    for(size_t i=0;i<jm.size();++i) debug::recordDerivative("fractional_incremental_J_"+std::to_string(i),
        (jm[i]-jd[i]).norm(),jd[i].norm(),1e-8,1e-8);
    a.speedBias[3]+=0.01;
    require(factor::mergeBodyImuRecords(left,right,a,c,1000,merged,error)
        && merged.imuReplay->integrationMode=="full","changed reference bias triggers full reintegration");
}
void bodyImuJacobianAndFrozenCost() {
    auto p=parameters(); p.imu.T_BS=kinematics::Transformation(Eigen::Vector3d(0.12,-0.04,0.03),
        Eigen::Quaterniond(Eigen::AngleAxisd(0.2,Eigen::Vector3d::UnitY())));
    State sensor{}; sensor.id=StateId(1); sensor.timestamp=timeAt(0.5); sensor.v_W.setZero(); sensor.b_g.setZero(); sensor.b_a.setZero(); sensor.omega_S.setZero();
    auto a=pipeline::bodyPrediction(sensor,p.imu.T_BS); sensor.id=StateId(2); sensor.timestamp=timeAt(0.55);
    auto b=pipeline::bodyPrediction(sensor,p.imu.T_BS); const auto cost=factor::makeBodyImuFactor(samples(1),p.imu,a,b);
    Eigen::Matrix<double,7,1> poses[2]; poses[0]<<a.T_WB.r(),a.T_WB.q().coeffs(); poses[1]<<b.T_WB.r(),b.T_WB.q().coeffs();
    SpeedAndBias biases[2]{a.speedBias,b.speedBias};
    const double* x[]{poses[0].data(),biases[0].data(),poses[1].data(),biases[1].data()};
    Eigen::Matrix<double,15,7,Eigen::RowMajor> jp[2]; Eigen::Matrix<double,15,9,Eigen::RowMajor> jb[2];
    double* j[]{jp[0].data(),jb[0].data(),jp[1].data(),jb[1].data()}; Eigen::Matrix<double,15,1> base;
    require(cost->Evaluate(x,base.data(),j) && base.norm()<1e-5,"stationary body/sensor residual");
    const backend::LeftSE3Manifold manifold;
    for(int block=0;block<4;++block) {
        const int tangent=block%2?9:6; Eigen::Matrix<double,15,Eigen::Dynamic> numeric(15,tangent),analytic(15,tangent);
        if(block%2) analytic=jb[block/2];
        else { Eigen::Matrix<double,7,6,Eigen::RowMajor> lift; manifold.PlusJacobian(x[block],lift.data()); analytic=jp[block/2]*lift; }
        for(int c=0;c<tangent;++c) {
            const double h=1e-6; Eigen::VectorXd plus(block%2?9:7),minus(block%2?9:7);
            if(block%2) { plus=biases[block/2]; minus=plus; plus[c]+=h; minus[c]-=h; }
            else { Eigen::Matrix<double,6,1> delta=Eigen::Matrix<double,6,1>::Zero(); delta[c]=h; manifold.Plus(x[block],delta.data(),plus.data()); delta[c]=-h; manifold.Plus(x[block],delta.data(),minus.data()); }
            const double* input[]{x[0],x[1],x[2],x[3]}; Eigen::Matrix<double,15,1> rp,rm;
            input[block]=plus.data(); require(cost->Evaluate(input,rp.data(),nullptr),"positive Jacobian sample");
            input[block]=minus.data(); require(cost->Evaluate(input,rm.data(),nullptr),"negative Jacobian sample"); numeric.col(c)=(rp-rm)/(2*h);
        }
        debug::recordDerivative("imu_block_"+std::to_string(block),(numeric-analytic).norm(),numeric.norm());
        auto csv=debug::artifactFile("imu_block_"+std::to_string(block)+".csv");
        if(csv) {
            csv<<"row,column,analytic,numeric,absolute_error\n";
            for(int row=0;row<15;++row) for(int column=0;column<tangent;++column)
                csv<<row<<','<<column<<','<<analytic(row,column)<<','<<numeric(row,column)<<','<<std::abs(analytic(row,column)-numeric(row,column))<<'\n';
        }
    }
    biases[0][3]=0.01; Eigen::Matrix<double,15,1> other,repeated;
    require(cost->Evaluate(x,other.data(),nullptr),"biased sample"); biases[0][3]=0;
    require(cost->Evaluate(x,repeated.data(),nullptr) && (repeated-base).norm()<1e-10,"factor cache cannot alter a rollback reference");
    require(!factor::bodyImuNeedsRefresh(*cost,a.speedBias,0.0003,0.02),"fresh cost retains its reference");
    auto shifted=a; shifted.speedBias[3]+=0.001; shifted.speedBias[6]+=0.03;
    require(factor::bodyImuNeedsRefresh(*cost,shifted.speedBias,0.0003,0.02),"bias drift requests immutable refresh");
    const auto refreshed=factor::makeBodyImuFactor(samples(1),p.imu,shifted,b);
    require(!factor::bodyImuNeedsRefresh(*refreshed,shifted.speedBias,0.0003,0.02),"replacement uses the new bias");
    require(cost->Evaluate(x,repeated.data(),nullptr) && (repeated-base).norm()<1e-10,"replacement preserves old checkpoint cost");
    poses[1][0]+=0.01; biases[1][0]+=0.02; biases[1][3]+=0.001; biases[1][6]+=0.03;
    factor::BodyImuDiagnostics d;
    require(factor::diagnoseBodyImu(*cost,x,d) && d.physical.segment<3>(0).norm()>0
        && d.physical.segment<3>(6).norm()>0 && d.physical.segment<3>(9).norm()>0
        && d.physical.segment<3>(12).norm()>0,"physical position/velocity/bias diagnostics");
    require(cost->Evaluate(x,repeated.data(),nullptr),"diagnostic NIS reference");
    debug::recordError("imu_diagnostic_nis_error",std::abs(d.nis-repeated.squaredNorm()),1e-9);
}
void dynamicBodyImuJacobiansAndIntervals() {
    auto p=parameters();
    p.imu.T_BS=kinematics::Transformation(Eigen::Vector3d(0.25,-0.12,0.07),
        backend::expSO3(Eigen::Vector3d(0.2,-0.15,0.1)));
    const Eigen::Quaterniond R0=backend::expSO3(Eigen::Vector3d(0.3,-0.2,0.4));
    const Eigen::Vector3d acceleration(0.2,-0.1,0.05),velocity(1.1,-0.4,0.2),origin(3,-2,1);
    const Eigen::Vector3d bg(0.01,-0.02,0.005),ba(0.03,-0.015,0.02);
    const double angularRate=0.7;
    const Eigen::Vector3d omega=R0.conjugate()*Eigen::Vector3d(0,0,angularRate);
    const auto sensor=[&](double t,uint64_t id) {
        State s{}; s.id=StateId(id); s.timestamp=timeAt(t);
        s.T_WS=kinematics::Transformation(Eigen::Vector3d(origin+velocity*t+0.5*acceleration*t*t),
            backend::expSO3(Eigen::Vector3d(0,0,angularRate*t))*R0);
        s.v_W=velocity+acceleration*t; s.b_g=bg; s.b_a=ba; s.omega_S=omega; return s;
    };
    ImuMeasurementDeque data;
    for(int i=0;i<=160;++i) {
        const double t=i/200.0; const auto s=sensor(t,1);
        data.emplace_back(timeAt(t),ImuSensorReadings(Eigen::Vector3d(omega+bg),
            Eigen::Vector3d(s.T_WS.C().transpose()*(acceleration+Eigen::Vector3d(0,0,p.imu.g))+ba)));
    }
    const auto s0=sensor(0.1,1),s1=sensor(0.7,3);
    const auto a=pipeline::bodyPrediction(s0,p.imu.T_BS),b=pipeline::bodyPrediction(s1,p.imu.T_BS);
    const auto mid=pipeline::bodyPrediction(sensor(0.4,2),p.imu.T_BS);
    const auto direct=factor::makeBodyImuRecord(data,p.imu,a,b);
    auto propagated=s0.T_WS; SpeedAndBias sb; sb<<s0.v_W,bg,ba;
    require(factor::propagateImu(data,p.imu,propagated,sb,s0.timestamp,s1.timestamp),"dynamic sensor propagation");
    debug::recordError("dynamic_propagation_position",(propagated.r()-s1.T_WS.r()).norm(),1e-5);
    debug::recordError("dynamic_propagation_velocity",(sb.head<3>()-s1.v_W).norm(),2e-5);
    debug::recordError("dynamic_propagation_rotation",backend::logSO3(propagated.q()*s1.T_WS.q().conjugate()).norm(),1e-6);
    Eigen::Matrix<double,7,1> pose[2]; pose[0]<<a.T_WB.r(),a.T_WB.q().coeffs(); pose[1]<<b.T_WB.r(),b.T_WB.q().coeffs();
    SpeedAndBias biases[2]{a.speedBias,b.speedBias};
    const double* x[]{pose[0].data(),biases[0].data(),pose[1].data(),biases[1].data()};
    factor::BodyImuDiagnostics nominal;
    require(factor::diagnoseBodyImu(*direct.cost,x,nominal),"dynamic physical diagnostics");
    debug::recordError("dynamic_nominal_position",nominal.physical.head<3>().norm(),1e-5);
    debug::recordError("dynamic_nominal_rotation",nominal.physical.segment<3>(3).norm(),1e-6);
    debug::recordError("dynamic_nominal_velocity",nominal.physical.segment<3>(6).norm(),2e-5);
    // Deliberately evaluate away from the frozen bias reference and away from
    // zero residual. A stationary zero-bias case cannot expose Exp(phi)'s Jr.
    biases[0].segment<3>(3)+=Eigen::Vector3d(0.012,-0.009,0.007);
    biases[0].tail<3>()+=Eigen::Vector3d(0.03,0.01,-0.02);
    biases[1].head<3>()+=Eigen::Vector3d(0.02,-0.01,0.015); pose[1][0]+=0.01;
    Eigen::Matrix<double,15,7,Eigen::RowMajor> jp[2];
    Eigen::Matrix<double,15,9,Eigen::RowMajor> jb[2];
    double* J[]{jp[0].data(),jb[0].data(),jp[1].data(),jb[1].data()};
    Eigen::Matrix<double,15,1> r;
    require(direct.cost->Evaluate(x,r.data(),J),"dynamic nonzero residual Evaluate");
    {
        using namespace backend::detail;
        GpuImuFactor gpu;
        require(factor::exportFrozenImu(*direct.cost,gpu.imu),"export native IMU for CUDA evaluation");
        std::array<double,32> packed;
        int offset=0,column=0;
        for(int i=0;i<4;++i) {
            const bool isPose=i%2==0;
            auto& block=gpu.blocks[i];
            block.offset=offset; block.column=column; block.size=isPose?7:9; block.width=isPose?6:9;
            std::copy_n(x[i],block.size,packed.data()+offset);
            offset+=block.size; column+=block.width;
        }
        Eigen::Matrix<double,15,1> deviceResidual;
        Eigen::Matrix<double,15,30,Eigen::RowMajor> deviceJacobian;
        require(retained_math::evaluateImu(gpu,packed.data(),30,deviceResidual.data(),deviceJacobian.data()),"CUDA IMU equations");
        require((deviceResidual-r).norm()<1e-8,"CUDA IMU residual agrees with frozen Ceres factor");
        const backend::LeftSE3Manifold chart;
        for(int i=0;i<2;++i) {
            Eigen::Matrix<double,7,6,Eigen::RowMajor> plus;
            require(chart.PlusJacobian(x[2*i],plus.data()),"CPU pose tangent lift");
            const Eigen::Matrix<double,15,6> poseReference=jp[i]*plus;
            require((deviceJacobian.middleCols<6>(15*i)-poseReference).norm()<1e-6*(1+poseReference.norm()) &&
                (deviceJacobian.middleCols<9>(15*i+6)-jb[i]).norm()<1e-6*(1+jb[i].norm()),
                "CUDA analytic IMU Jacobians agree with CPU tangents at nonzero motion and bias");
        }
    }
    factor::BodyImuJacobianCheck runtimeAudit;
    require(factor::checkBodyImuJacobians(*direct.cost,x,runtimeAudit) && runtimeAudit.columns==30,
        "runtime derivative audit covers both pose and SB tangents");
    debug::recordError("dynamic_runtime_audit_scaled_error",runtimeAudit.maxScaledError,1.0);
    const backend::LeftSE3Manifold manifold;
    auto csv=debug::artifactFile("dynamic_imu_jacobians.csv");
    if(csv) csv<<"block,row,column,analytic,numeric\n";
    for(int block=0;block<4;++block) {
        const int tangent=block%2?9:6; Eigen::MatrixXd analytic(15,tangent),numeric(15,tangent);
        if(block%2) analytic=jb[block/2];
        else {
            Eigen::Matrix<double,7,6,Eigen::RowMajor> lift;
            require(manifold.PlusJacobian(x[block],lift.data()),"dynamic left-SE3 lift"); analytic=jp[block/2]*lift;
        }
        for(int c=0;c<tangent;++c) {
            Eigen::VectorXd plus=Eigen::Map<const Eigen::VectorXd>(x[block],block%2?9:7),minus=plus;
            constexpr double h=1e-6;
            if(block%2) { plus[c]+=h; minus[c]-=h; }
            else {
                Eigen::Matrix<double,6,1> delta=Eigen::Matrix<double,6,1>::Zero(); delta[c]=h;
                require(manifold.Plus(x[block],delta.data(),plus.data()),"dynamic plus");
                delta[c]=-h; require(manifold.Plus(x[block],delta.data(),minus.data()),"dynamic minus");
            }
            const double* input[]{x[0],x[1],x[2],x[3]}; Eigen::Matrix<double,15,1> rp,rm;
            input[block]=plus.data(); require(direct.cost->Evaluate(input,rp.data(),nullptr),"dynamic FD plus");
            input[block]=minus.data(); require(direct.cost->Evaluate(input,rm.data(),nullptr),"dynamic FD minus");
            numeric.col(c)=(rp-rm)/(2*h);
        }
        debug::recordDerivative("dynamic_imu_block_"+std::to_string(block),(analytic-numeric).norm(),numeric.norm(),1e-6,1e-6);
        for(int c=0;c<tangent;++c) debug::recordDerivative("dynamic_imu_column_"+std::to_string(block)+"_"+std::to_string(c),
            (analytic.col(c)-numeric.col(c)).norm(),numeric.col(c).norm(),1e-6,1e-6);
        if(csv) for(int row=0;row<15;++row) for(int c=0;c<tangent;++c)
            csv<<block<<','<<row<<','<<c<<','<<analytic(row,c)<<','<<numeric(row,c)<<'\n';
    }
    backend::FactorRecord merged; std::string error;
    require(factor::mergeBodyImuRecords(factor::makeBodyImuRecord(data,p.imu,a,mid),
        factor::makeBodyImuRecord(data,p.imu,mid,b),a,b,10000,merged,error),"dynamic adjacent interval merge");
    Eigen::Matrix<double,15,1> mergedResidual;
    require(merged.cost->Evaluate(x,mergedResidual.data(),nullptr),"dynamic merged Evaluate");
    debug::recordDerivative("dynamic_old_interval_merge",(mergedResidual-r).norm(),r.norm(),1e-10,1e-9);
    const auto saved=r; const auto savedCovariance=nominal.covariance;
    for(int i=0;i<3;++i) require(direct.cost->Evaluate(x,r.data(),nullptr),"old interval repeated evaluation");
    factor::BodyImuDiagnostics repeated;
    require(factor::diagnoseBodyImu(*direct.cost,x,repeated),"old interval covariance diagnostic");
    debug::recordError("old_interval_residual_immutability",(r-saved).norm(),1e-12);
    debug::recordError("old_interval_covariance_immutability",(repeated.covariance-savedCovariance).norm(),1e-18);
}
void imuNoiseDensityUnits() {
    auto p=parameters(); backend::StateEstimate a,b; a.id=StateId(1); b.id=StateId(2);
    a.timestamp=timeAt(0.1); b.timestamp=timeAt(0.5);
    const auto measure=[&](const ImuParameters& imu,int rate) {
        ImuMeasurementDeque data;
        for(int i=0;i<=int(0.6*rate);++i)
            data.emplace_back(timeAt(double(i)/rate),ImuSensorReadings(Eigen::Vector3d::Zero(),Eigen::Vector3d(0,0,imu.g)));
        const auto cost=factor::makeBodyImuFactor(data,imu,a,b);
        Eigen::Matrix<double,7,1> pose; pose<<0,0,0,0,0,0,1;
        const double* x[]{pose.data(),a.speedBias.data(),pose.data(),b.speedBias.data()};
        factor::BodyImuDiagnostics d; require(factor::diagnoseBodyImu(*cost,x,d),"noise covariance diagnostic"); return d.covariance;
    };
    const auto base=measure(p.imu,200); auto doubled=p.imu;
    doubled.sigma_g_c*=2; doubled.sigma_a_c*=2; doubled.sigma_gw_c*=2; doubled.sigma_aw_c*=2;
    const auto scaled=measure(doubled,200);
    debug::recordDerivative("noise_density_squared_scaling",(scaled-4*base).norm(),(4*base).norm(),1e-10,1e-16);
    const double dt=0.4;
    debug::recordError("gyro_bias_diffusion_units",std::abs(base(9,9)-p.imu.sigma_gw_c*p.imu.sigma_gw_c*dt),1e-16);
    debug::recordError("accel_bias_diffusion_units",std::abs(base(12,12)-p.imu.sigma_aw_c*p.imu.sigma_aw_c*dt),1e-16);
    auto isolated=p.imu; isolated.sigma_g_c=0; isolated.sigma_gw_c=0; isolated.sigma_aw_c=0;
    const auto at200=measure(isolated,200),at400=measure(isolated,400);
    const double expected=isolated.sigma_a_c*isolated.sigma_a_c*dt;
    debug::recordError("continuous_accel_density_200Hz",std::abs(at200(8,8)-expected),1e-14);
    debug::recordError("continuous_accel_density_400Hz",std::abs(at400(8,8)-expected),1e-14);
    auto csv=debug::artifactFile("imu_noise_units.csv");
    if(csv) csv<<"quantity,expected,actual\nvelocity_variance_200,"<<expected<<','<<at200(8,8)
        <<"\nvelocity_variance_400,"<<expected<<','<<at400(8,8)<<'\n';
}
void nativePipelineImuWindowAndHistory() {
    // Cover both explicit per-frame draining and continuous submission. In the
    // latter schedule the next image is available while the preceding backend
    // worker is still joinable; every input must survive window eviction/EOF.
    struct SnapshotOutput final : ViVisualizer::Output {
        uint64_t frame=0;
        std::optional<Time> stamp;
        std::shared_ptr<const MapPointVector> points;
        bool desktopData=false;
        void present(const ViVisualizer::VisualizationData& data) override {
            frame=data.acceptedFrame; stamp=data.timestamp; points=data.activeMap;
            desktopData=bool(data.currentFrames) || bool(data.featureDebug);
        }
    };
    for (const bool drainEachFrame : {false, true}) {
        auto p=parameters(); std::atomic<int> count{0}; std::atomic<uint64_t> latest{0};
        auto trace=debug::artifactFile(drainEachFrame?"stationary_tracking_drained.csv":"stationary_tracking_async.csv");
        if(trace) trace<<"frame,timestamp_ns,x,y,z,speed_mps,quality\n";
        std::mutex traceMutex; double maximumSpeed=0;
        const auto visualization=std::make_shared<SnapshotOutput>();
        std::shared_ptr<const MapPointVector> latestPoints;
        ThreadedSlam slam(p,"",visualization); slam.setBlocking(true);
        slam.setOptimisedGraphCallback([&](const State& state,const TrackingState& tracking,std::shared_ptr<const AlignedMap<StateId,State>> updates,std::shared_ptr<const MapPointVector> points) {
            require(state.T_WS.T().allFinite() && state.v_W.norm()<0.05,"stationary IMU-only state remains finite");
            {
                std::lock_guard<std::mutex> lock(traceMutex); maximumSpeed=std::max(maximumSpeed,state.v_W.norm());
                if(trace) trace<<state.id.value()<<','<<state.timestamp.toNSec()<<','<<state.T_WS.r().x()<<','<<state.T_WS.r().y()<<','<<state.T_WS.r().z()
                    <<','<<state.v_W.norm()<<','<<int(tracking.trackingQuality)<<'\n';
            }
            require(updates->count(state.id),"state and revision agree"); latest=state.id.value(); latestPoints=std::move(points); ++count;
        });
        for(const auto& m:samples(3.4)) require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"enqueue IMU");
        cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128));
        for(int i=0;i<10;++i) {
            require(slam.addImages(timeAt(2.5+i*0.05),{{0,blank},{1,blank}}),"enqueue image");
            require(slam.processFrame(),"stage native state");
            require(!slam.hasPendingImages(),"consumed input does not wait for backend completion");
            if (drainEachFrame) slam.processFrame();
        }
        slam.stopThreading(); require(count.load()==10 && latest.load()==10,"window eviction does not suppress trajectory output");
        require(visualization->frame==10 && visualization->stamp==timeAt(2.95)
            && visualization->points && visualization->points==latestPoints && !visualization->desktopData,
            "a headless visualization sink receives the accepted timestamp and map without desktop image data");
        debug::recordError(drainEachFrame?"stationary_speed_drained":"stationary_speed_async",maximumSpeed,0.05);
        require(!slam.hasPendingWork(),"successful stop drains worker and prepared frame");
    }
}
void historicalSphericalImuBundleAdjustment() {
    auto p=parameters(); p.estimator.do_final_ba=true; backend::GlobalSlamGraph graph(p);
    // A translated, yawed stationary rig exposes accidental direction-only
    // transforms in historical point storage and the global bearing residual.
    const kinematics::Transformation T_WB(Eigen::Vector3d(1.0,-0.5,0.2),
        Eigen::Quaterniond(Eigen::AngleAxisd(0.25,Eigen::Vector3d::UnitZ())));
    const auto imu=samples(1.0); std::vector<kinematics::Transformation> extrinsics;
    for(size_t c=0;c<2;++c) extrinsics.push_back(*p.nCameraSystem.T_SC(c));
    std::vector<backend::LandmarkEstimate> landmarks(20);
    for(int frameId=1;frameId<=3;++frameId) {
        auto frame=std::make_shared<MultiFrame>(p.nCameraSystem,timeAt(0.45+frameId*0.05),frameId);
        for(size_t c=0;c<2;++c) {
            std::vector<cv::KeyPoint> keypoints;
            for(int i=0;i<20;++i) {
                const Eigen::Vector3d local((i%5-2)*0.12,(i/5-2)*0.12,3.0+0.02*i);
                const Eigen::Vector3d world=T_WB.C()*local+T_WB.r();
                const auto T_WC=T_WB*extrinsics[c];
                const Eigen::Vector3d cameraPoint=T_WC.C().transpose()*(world-T_WC.r());
                Eigen::Vector2d pixel; p.nCameraSystem.cameraGeometry(c)->project(cameraPoint,&pixel);
                keypoints.emplace_back(float(pixel.x()),float(pixel.y()),31.0f);
                auto& point=landmarks[i]; point.metadata.id=LandmarkId(i+1); point.metadata.anchor={1,0,size_t(i)}; point.pointWorld=world;
                backend::WindowObservation o; o.key={uint64_t(frameId),c,size_t(i)}; o.landmark=point.metadata.id;
                o.bearing=cameraPoint.normalized(); o.sqrtInformation=Eigen::Matrix2d::Identity()*100; point.observations.push_back(o);
            }
            frame->resetKeypoints(c,keypoints); frame->resetDescriptors(c,cv::Mat(20,32,CV_8UC1,cv::Scalar(1))); frame->setDescriptorProfile(c,"regression-orb");
            for(int i=0;i<20;++i) frame->setLandmarkId(c,i,i+1);
        }
        backend::StateEstimate state; state.id=StateId(frameId); state.timestamp=frame->timestamp(); state.keyframe=true;
        state.T_WB=T_WB;
        auto snapshot=std::make_shared<backend::BackendSnapshot>(); snapshot->states.push_back(state);
        snapshot->calibration[{backend::BlockKind::CameraExtrinsic,0}]=backend::ParameterBlock::pose({backend::BlockKind::CameraExtrinsic,0},extrinsics[0]).value;
        backend::StepReport step; step.accepted=true; step.snapshot=snapshot; step.optimizedVisualHistory=landmarks;
        std::string error; require(graph.ingest(step,frame,imu,extrinsics,true,error),"archive raw measurements");
    }
    std::string error; require(graph.bundleAdjust(10,1,0,0,error),"historical BA uses real spherical and IMU costs");
    require(graph.estimates().size()==3 && graph.mapPoints().size()==20,"historical BA retains states and metric geometry");
    for(const auto& point:graph.mapPoints()) {
        const int i=int(point.id)-1;
        const Eigen::Vector3d local((i%5-2)*0.12,(i/5-2)*0.12,3.0+0.02*i);
        const Eigen::Vector3d expected=T_WB.C()*local+T_WB.r();
        require((point.point.head<3>()-expected).norm()<1e-5,"historical BA preserves translated metric point coordinates");
    }
}
void historicalLoopClosesMetricDrift() {
    auto p=parameters(); p.imu.use=false; p.estimator.do_loop_closures=true;
    backend::GlobalSlamGraph graph(p); std::vector<kinematics::Transformation> extrinsics;
    for(size_t c=0;c<2;++c) extrinsics.push_back(*p.nCameraSystem.T_SC(c));
    cv::Mat descriptors[2]; cv::RNG random(991);
    for(auto& d:descriptors) { d.create(40,32,CV_8UC1); random.fill(d,cv::RNG::UNIFORM,0,256); }
    bool closed=false;
    for(int frameId=1;frameId<=22;++frameId) {
        auto frame=std::make_shared<MultiFrame>(p.nCameraSystem,timeAt(0.5+frameId*0.5),frameId);
        std::vector<backend::LandmarkEstimate> landmarks(40);
        for(size_t c=0;c<2;++c) {
            std::vector<cv::KeyPoint> keypoints;
            for(int i=0;i<40;++i) {
                const Eigen::Vector3d world((i%8-3.5)*0.4,(i/8-2)*0.45,3.0+0.15*(i%3));
                const Eigen::Vector3d cameraPoint=extrinsics[c].C().transpose()*(world-extrinsics[c].r());
                Eigen::Vector2d pixel; p.nCameraSystem.cameraGeometry(c)->project(cameraPoint,&pixel);
                keypoints.emplace_back(float(pixel.x()),float(pixel.y()),31.0f);
                auto& point=landmarks[i]; point.metadata.id=LandmarkId(i+1); point.metadata.anchor={1,0,size_t(i)}; point.pointWorld=world;
                backend::WindowObservation o; o.key={uint64_t(frameId),c,size_t(i)}; o.landmark=point.metadata.id;
                o.bearing=cameraPoint.normalized(); o.sqrtInformation=Eigen::Matrix2d::Identity()*100; point.observations.push_back(o);
            }
            if(frameId>20) random.fill(descriptors[c],cv::RNG::UNIFORM,0,256);
            frame->resetKeypoints(c,keypoints); frame->resetDescriptors(c,descriptors[c]); frame->setDescriptorProfile(c,"regression-orb");
            for(int i=0;i<40;++i) frame->setLandmarkId(c,i,i+1);
        }
        backend::StateEstimate state; state.id=StateId(frameId); state.timestamp=frame->timestamp(); state.keyframe=true;
        state.T_WB=kinematics::Transformation(Eigen::Vector3d(0.02*(frameId-1),0,0),Eigen::Quaterniond::Identity());
        auto snapshot=std::make_shared<backend::BackendSnapshot>(); snapshot->states.push_back(state);
        snapshot->calibration[{backend::BlockKind::CameraExtrinsic,0}]=backend::ParameterBlock::pose({backend::BlockKind::CameraExtrinsic,0},extrinsics[0]).value;
        backend::StepReport step; step.accepted=true; step.snapshot=snapshot; step.optimizedVisualHistory=std::move(landmarks);
        std::string error; require(graph.ingest(step,frame,{},extrinsics,true,error),"archive and verify historical loops");
        closed=closed || graph.lastLoopClosed();
        if(frameId>20) require(!graph.lastLoopClosed(),"unrelated descriptors must not create a geometric loop");
    }
    require(closed,"historical ORB/GP3P candidate must pass temporal consistency and close a loop");
    require(graph.estimates().back().T_WB.r().norm()<0.1,"independent pose graph corrects the injected metric drift");
}
void cylinderScansUseOnlyPointPlanes() {
    auto p=parameters(); p.mode=SlamMode::Lvio; p.lidar.emplace();
    p.lidar->enforce_full_rank_for_mapping=false; // Retain rank-four scans for the next interval.
    ThreadedSlam slam(p,"");
    ThreadedSlamRegressionAccess::checkCylinderFactors(slam);
}
void visualFailureRestagesOnlyLidarImu() {
    auto p=parameters(); p.mode=SlamMode::Lvio; p.lidar.emplace();
    p.estimator.enforce_realtime=true; p.estimator.realtime_time_limit=1.; p.estimator.backend_max_retries=1;
    ThreadedSlam slam(p,"");
    require(ThreadedSlamRegressionAccess::isolateBadVisualSeed(slam,samples(.5)),
        "only independent LiDAR and IMU support can replace the failed visual transaction");
}
void okvisBackendKeepsChosenSupportPolicy() {
    auto p=parameters();ThreadedSlam slam(p,"");
    require(ThreadedSlamRegressionAccess::okvisUsesFrontendSupportPolicy(slam),
        "OKVIS tracking must use its own certified frontend support policy, retaining the legacy gate for legacy tracking");
}
void optimizedDepthKeepsFrontendDomain() {
    auto p=parameters();ViSlamBackend estimator;std::string error;
    require(estimator.initializeRig(p.nCameraSystem,kinematics::Transformation(),error),"depth domain rig");
    backend::StateEstimate s;s.id=StateId(1);s.timestamp=timeAt(1);s.keyframe=true;s.visual=backend::SensorHealth::Valid;
    MultiFrame frame(p.nCameraSystem,s.timestamp,1);
    frame.resetKeypoints(0,{cv::KeyPoint(80,80,8)});frame.resetDescriptors(0,cv::Mat::zeros(1,32,CV_8UC1));
    require(estimator.addStates(frame,s,samples(2),error),"depth domain frame");
    require(!estimator.addLandmark(LandmarkId(1),KeypointIdentifier(1,0,0),10000,error),"sub-millimeter initialization must be rejected");
    require(estimator.addLandmark(LandmarkId(1),KeypointIdentifier(1,0,0),5,error),"valid depth initialization");
    const auto& block=estimator.window().graph().blocks.at({backend::BlockKind::Landmark,1});
    require(block.upper.size()==1&&block.upper[0]<=20,"ongoing optimization must enforce the frontend 5cm minimum range");
    auto graph=estimator.window().graph();auto target=block;target.lower.resize(0);target.upper.resize(0);target.value[0]=1000;
    auto prior=backend::makeParameterPrior(target,Eigen::Matrix<double,1,1>::Identity());prior.id=999;prior.lifecycle=backend::FactorLifecycle::Active;
    graph.factors.emplace(prior.id,prior);backend::BackendOptions options;options.maxIterations=20;options.maxSolverTimeSeconds=1;
    const auto solved=backend::BackendOptimizer(options).optimize(graph);
    if(!solved.accepted)throw std::runtime_error("bounded depth optimization: "+solved.message);
    const double optimized=graph.blocks.at(block.key).value[0];
    require(optimized<=20&&optimized>=19.9,"a cost pulling toward a millimeter point must stop at the minimum valid range");
}
void runtimeImuOnlyStationarity() {
#ifdef CGMLI_HAS_RUNTIME_ZUPT
    auto p=parameters();p.imu.zupt.enabled=true;auto imu=samples(3.0);const auto now=timeAt(2.5);
    require(pipeline::detectRuntimeStationarity(imu,p.imu,now,nullptr,{}).stationary,
        "quiet IMU must confirm zero velocity without visual history or mature map points");
    pipeline::RuntimeVisualFrame old,current;old.timestamp=timeAt(1.5);old.cameraCount=2;
    for(size_t camera=0;camera<2;++camera)for(uint64_t id=1;id<=25;++id)
        old.tracks[{camera,id}]=Eigen::Vector2d(id*3,30);
    current=old;current.timestamp=now;
    for(auto& item:current.tracks)item.second.x()+=20;
    require(pipeline::detectRuntimeStationarity(imu,p.imu,now,&current,{old}).stationary,
        "visual ID displacement must not veto the default IMU-only decision");
    p.imu.zupt.maximum_pixel_motion=0;p.imu.zupt.minimum_visual_tracks=0;
    require(pipeline::detectRuntimeStationarity(imu,p.imu,now,nullptr,{}).stationary,
        "unused visual thresholds must not invalidate IMU-only stationarity");
    auto turning=imu;for(auto& m:turning)m.measurement.gyroscopes.x()=.2;
    require(!pipeline::detectRuntimeStationarity(turning,p.imu,now,nullptr,{}).stationary,
        "IMU-only detection must continue rejecting sustained rotation");
    auto gapped=imu;gapped.erase(std::remove_if(gapped.begin(),gapped.end(),[](const auto& m){return m.timeStamp>timeAt(2.1)&&m.timeStamp<timeAt(2.2);}),gapped.end());
    require(!pipeline::detectRuntimeStationarity(gapped,p.imu,now,nullptr,{}).stationary,
        "IMU-only detection must continue rejecting uncovered intervals");
#else
    require(false,"runtime IMU-only stationary detector is not implemented");
#endif
}
void runtimeStationarityAndMotionGuards() {
#ifdef CGMLI_HAS_RUNTIME_ZUPT
    auto p=parameters();p.imu.zupt.enabled=true;p.imu.zupt.require_visual_confirmation=true;auto imu=samples(3.0);
    pipeline::RuntimeVisualFrame old,current;old.timestamp=timeAt(1.5);old.cameraCount=2;
    for(size_t camera=0;camera<2;++camera) for(uint64_t id=1;id<=25;++id)
        old.tracks[{camera,id}]=Eigen::Vector2d(20+id*3,30+id*2);
    current=old;current.timestamp=timeAt(2.5);
    for(auto& item:current.tracks) item.second+=Eigen::Vector2d(.2,-.1);
    std::deque<pipeline::RuntimeVisualFrame> history{old};
    auto result=pipeline::detectRuntimeStationarity(imu,p.imu,current.timestamp,&current,history);
    require(result.stationary,"quiet IMU and stable raw multi-camera tracks confirm zero velocity");
    auto calibrated=imu;
    const Eigen::Vector3d bg(.0003,-.0004,.0005);
    for(auto& m:calibrated) m.measurement.gyroscopes=m.timeStamp<=timeAt(2.4)?Eigen::Vector3d::Ones().eval():bg;
    auto quiet=result;
    quiet.imu.meanGyro=bg;
    quiet.imu.gyroCovariance.setZero();
    const auto observation=pipeline::stationaryGyroBias(calibrated,p.imu,quiet,timeAt(2.4),current.timestamp,bg);
    require(observation && (observation->mean-bg).norm()<1e-10 && observation->sigma>0,
        "only the new interval may contribute to the gyro bias observation");
    quiet.imu.meanGyro.x()+=.02;
    require(!pipeline::stationaryGyroBias(calibrated,p.imu,quiet,timeAt(2.4),current.timestamp,bg),
        "steady rotation cannot be learned as gyro bias");
    quiet.stationary=false;quiet.imu.meanGyro=bg;
    require(!pipeline::stationaryGyroBias(calibrated,p.imu,quiet,timeAt(2.4),current.timestamp,bg),
        "rejected stationarity evidence must not update the gyro");

    auto moving=current;for(auto& item:moving.tracks)item.second.x()+=8;
    require(!pipeline::detectRuntimeStationarity(imu,p.imu,moving.timestamp,&moving,history).stationary,
        "steady IMU cannot certify zero velocity when raw images translate");
    auto mixedOld=old;mixedOld.cameraCount=4;auto mixed=current;mixed.cameraCount=4;
    for(size_t camera=2;camera<4;++camera)for(uint64_t id=1;id<=100;++id) {
        mixedOld.tracks[{camera,id}]=Eigen::Vector2d(id*2,30);
        mixed.tracks[{camera,id}]=Eigen::Vector2d(id*2+8,30);
    }
    require(!pipeline::detectRuntimeStationarity(imu,p.imu,mixed.timestamp,&mixed,{mixedOld}).stationary,
        "two quiet views must not discard moving evidence in better-supported cameras");
    auto monoOld=old;monoOld.cameraCount=4;monoOld.activeCameraCount=1;monoOld.tracks.clear();
    for(uint64_t id=1;id<=40;++id)monoOld.tracks[{2,id}]=Eigen::Vector2d(id*2,30);
    auto mono=monoOld;mono.timestamp=current.timestamp;
    require(pipeline::detectRuntimeStationarity(imu,p.imu,mono.timestamp,&mono,{monoOld}).stationary,
        "inactive camera slots must not prevent supported monocular stationary detection");
    auto turning=imu;for(auto& m:turning)m.measurement.gyroscopes.x()=.2;
    require(!pipeline::detectRuntimeStationarity(turning,p.imu,current.timestamp,&current,history).stationary,
        "constant angular motion fails even with zero gyro variance");
    auto gapped=imu;gapped.erase(std::remove_if(gapped.begin(),gapped.end(),[](const auto& m){return m.timeStamp>timeAt(2.1)&&m.timeStamp<timeAt(2.2);}),gapped.end());
    require(!pipeline::detectRuntimeStationarity(gapped,p.imu,current.timestamp,&current,history).stationary,
        "IMU gaps invalidate runtime stationary evidence");
    auto unsupported=current;unsupported.tracks.clear();
    require(!pipeline::detectRuntimeStationarity(imu,p.imu,current.timestamp,&unsupported,history).stationary,
        "missing visual evidence fails closed with default confirmation enabled");
    auto recent=old;recent.timestamp=timeAt(2.4);
    require(!pipeline::detectRuntimeStationarity(imu,p.imu,current.timestamp,&current,{recent}).stationary,
        "a short visual baseline cannot replace continuous stationary support");
#else
    require(false,"runtime stationary detector with visual confirmation is not implemented");
#endif
}
void runtimeZuptCorrectsDriftAndSurvivesEviction() {
    auto p=parameters();backend::BackendOptions options;options.windowSize=2;
    options.maxIterations=12;options.maxSolverTimeSeconds=std::numeric_limits<double>::max();
    ViSlamBackend estimator(options);std::string error;
    require(estimator.initializeRig(p.nCameraSystem,kinematics::Transformation(),error),"ZUPT graph rig");
    auto imu=samples(2.0);
    for(uint64_t i=1;i<=5;++i) {
        backend::StateEstimate s;s.id=StateId(i);s.timestamp=timeAt(1+.1*(i-1));s.keyframe=true;
        s.T_WB.set(Eigen::Vector3d(.03*(i-1),0,0),Eigen::Quaterniond::Identity());s.speedBias[0]=.3;
        const auto previous=i>1?estimator.window().estimate(estimator.currentStateId()):std::optional<backend::StateEstimate>();
        require(estimator.addState(s,error),"ZUPT graph state");
        if(i==1) {
            const auto& graph=estimator.window().graph();
            require(estimator.addFactor(backend::makeParameterPrior(graph.blocks.at(backend::BlockKey::pose(s.id)),Eigen::Matrix<double,6,6>::Identity()*1e4)).accepted(),"ZUPT pose anchor");
            Eigen::Matrix<double,9,9> S=Eigen::Matrix<double,9,9>::Identity()*10;S.topLeftCorner<3,3>()=Eigen::Matrix3d::Identity()*2;
            require(estimator.addFactor(backend::makeParameterPrior(graph.blocks.at(backend::BlockKey::speedBias(s.id)),S)).accepted(),"initial uncertain false speed");
        } else require(estimator.addFactor(factor::makeBodyImuRecord(imu,p.imu,*previous,s)).accepted(),"ZUPT graph real IMU edge");
        if(i==2||i==3) require(estimator.addFactor(backend::makeVelocityZupt(s.id,Eigen::Matrix3d::Identity()/.03)).accepted(),"whitened static zero-speed observation");
        const auto result=estimator.optimize(backend::MarginalizationPolicy::MARGIN_OLD);
        require(result.accepted,"ZUPT graph solve and marginalization");
        if(i>1) require(estimator.window().estimate(s.id)->speedBias.head<3>().norm()<.02,
            "zero-speed information corrects false velocity and survives after constrained states leave the window");
    }
}

void runtimeZuptRetainsImuHistory() {
#ifdef CGMLI_HAS_RUNTIME_ZUPT
    auto p=parameters();p.imu.zupt.enabled=true;ThreadedSlam slam(p,"");slam.setBlocking(true);
    for(const auto& m:samples(3.0))require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"runtime history input");
    const cv::Mat blank(160,160,CV_8UC1,cv::Scalar(128));
    for(double t:{2.5,2.6}) {
        require(slam.addImages(timeAt(t),{{0,blank},{1,blank}})&&slam.processFrame(),"runtime history stage");
        require(ThreadedSlamRegressionAccess::finish(slam),"runtime history acceptance");
        require(ThreadedSlamRegressionAccess::imuHistorySeconds(slam)>=p.imu.zupt.duration_s,
            "runtime pruning must retain the complete stationary detector interval");
    }
    slam.stopThreading();
#else
    require(false,"runtime stationary IMU history retention is not implemented");
#endif
}

}
#ifdef CGMLI_EMBED_MODULE_TESTS
void cgmli::debug::registerPipelineCases(std::vector<cgmli::debug::ModuleCase>& cases) {
    cases.push_back({"backend","cylinderScansUseOnlyPointPlanes",[]() { cylinderScansUseOnlyPointPlanes(); }});
    cases.push_back({"backend","visualFailureRestagesOnlyLidarImu",[]() { visualFailureRestagesOnlyLidarImu(); }});
    cases.push_back({"backend","okvisBackendKeepsChosenSupportPolicy",[]() { okvisBackendKeepsChosenSupportPolicy(); }});
    cases.push_back({"backend","runtimeZuptRetainsImuHistory",[]() { runtimeZuptRetainsImuHistory(); }});
    cases.push_back({"backend","optimizedDepthKeepsFrontendDomain",[]() { optimizedDepthKeepsFrontendDomain(); }});
    cases.push_back({"backend","runtimeImuOnlyStationarity",[]() { runtimeImuOnlyStationarity(); }});
    cases.push_back({"backend","runtimeStationarityAndMotionGuards",[]() { runtimeStationarityAndMotionGuards(); }});
    cases.push_back({"backend","runtimeZuptCorrectsDriftAndSurvivesEviction",[]() { runtimeZuptCorrectsDriftAndSurvivesEviction(); }});
    cases.push_back({"initialization","averagedImageInputPreservesTimes",[]() { averagedImageInputPreservesTimes(); }});
    cases.push_back({"backend","calibrationRetryFreezesOnlyRejectedBlocks",[]() { calibrationRetryFreezesOnlyRejectedBlocks(); }});
    cases.push_back({"backend","motionCalibrationRespectsTrackSupport",[]() { motionCalibrationRespectsTrackSupport(); }});
    cases.push_back({"backend","scopedPoseVelocityKeepsWindowAndCalibration",[]() { scopedPoseVelocityKeepsWindowAndCalibration(); }});
    cases.push_back({"initialization","modelSpecificCameraCalibration",[]() { modelSpecificCameraCalibration(); }});
    cases.push_back({"initialization","stationaryInitializationAndAtomicFailure",[]() { stationaryInitializationAndAtomicFailure(); }});
    cases.push_back({"initialization","stationaryPoseEntryRejectsMotion",[]() { stationaryPoseEntryRejectsMotion(); }});
    cases.push_back({"jacobian","eucmBackProjectionJacobian",[]() { eucmBackProjectionJacobian(); }});
    cases.push_back({"jacobian","bodyImuJacobianAndFrozenCost",[]() { bodyImuJacobianAndFrozenCost(); }});
    cases.push_back({"jacobian","dynamicBodyImuJacobiansAndIntervals",[]() { dynamicBodyImuJacobiansAndIntervals(); }});
    cases.push_back({"backend","imuNoiseDensityUnits",[]() { imuNoiseDensityUnits(); }});
    cases.push_back({"marginalization","nativeSecondNewestImuReplay",[]() { nativeSecondNewestImuReplay(); }});
    cases.push_back({"marginalization","automaticEvictionKeepsImuChain",[]() { automaticEvictionKeepsImuChain(); }});
    cases.push_back({"marginalization","windowImuMedianRejectsBeforeCommit",[]() { windowImuMedianRejectsBeforeCommit(); }});
    cases.push_back({"marginalization","disconnectedImuTailRequiresAnchor",[]() { disconnectedImuTailRequiresAnchor(); }});
    cases.push_back({"marginalization","longImuIntervalsAreStorageOnly",[]() { longImuIntervalsAreStorageOnly(); }});
    cases.push_back({"jacobian","fractionalIncrementalImuMatchesFullReplay",[]() { fractionalIncrementalImuMatchesFullReplay(); }});
    cases.push_back({"tracking","featureDebugSnapshotsAndRendering",[]() { featureDebugSnapshotsAndRendering(); }});
    cases.push_back({"tracking","imuGapAndAtomicPropagation",[]() { imuGapAndAtomicPropagation(); }});
    cases.push_back({"tracking","inertialPoseAcceptanceBounds",[]() { inertialPoseAcceptanceBounds(); }});
    cases.push_back({"tracking","failedSolveRollbackPreservesNextFrame",[]() { failedSolveRollbackPreservesNextFrame(); }});
    cases.push_back({"tracking","failedCommitIsTerminal",[]() { failedCommitIsTerminal(); }});
    cases.push_back({"tracking","unaidedTimeoutStopsPropagation",[]() { unaidedTimeoutStopsPropagation(); }});
    cases.push_back({"tracking","stationaryLidarReinitializationAfterLoss",[]() { stationaryLidarReinitializationAfterLoss(); }});
    cases.push_back({"tracking","stationaryReinitializationAfterLoss",[]() { stationaryReinitializationAfterLoss(); }});
    cases.push_back({"tracking","imuGapStopsCurrentSegment",[]() { imuGapStopsCurrentSegment(); }});
    cases.push_back({"tracking","nativePipelineImuWindowAndHistory",[]() { nativePipelineImuWindowAndHistory(); }});
}
#else
int main() {
    try { featureDebugSnapshotsAndRendering(); averagedImageInputPreservesTimes(); modelSpecificCameraCalibration(); imuGapAndAtomicPropagation(); inertialPoseAcceptanceBounds();
        calibrationRetryFreezesOnlyRejectedBlocks();
        motionCalibrationRespectsTrackSupport();
        scopedPoseVelocityKeepsWindowAndCalibration();
        failedSolveRollbackPreservesNextFrame(); imuGapStopsCurrentSegment();
        failedCommitIsTerminal(); unaidedTimeoutStopsPropagation();
        stationaryReinitializationAfterLoss(); stationaryLidarReinitializationAfterLoss();
        cylinderScansUseOnlyPointPlanes(); visualFailureRestagesOnlyLidarImu();
        nativeSecondNewestImuReplay();
        automaticEvictionKeepsImuChain();
        windowImuMedianRejectsBeforeCommit();
        disconnectedImuTailRequiresAnchor();
        longImuIntervalsAreStorageOnly(); fractionalIncrementalImuMatchesFullReplay();
        dynamicBodyImuJacobiansAndIntervals(); imuNoiseDensityUnits();
        eucmBackProjectionJacobian(); stationaryInitializationAndAtomicFailure(); stationaryPoseEntryRejectsMotion(); bodyImuJacobianAndFrozenCost(); nativePipelineImuWindowAndHistory(); historicalSphericalImuBundleAdjustment(); historicalLoopClosesMetricDrift();
        optimizedDepthKeepsFrontendDomain(); runtimeImuOnlyStationarity(); runtimeStationarityAndMotionGuards(); runtimeZuptCorrectsDriftAndSurvivesEviction();
        runtimeZuptRetainsImuHistory();
        std::cout<<"native SLAM regressions passed\n"; return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

#endif // CGMLI_EMBED_MODULE_TESTS
