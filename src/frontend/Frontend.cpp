
#include "utils/assert_macros.hpp"
#include <opencv2/imgcodecs.hpp>
#include <limits>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <opencv2/imgproc/imgproc.hpp>
#include <glog/logging.h>

// DBoW2
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#include <DBoW2/DBoW2.h>
#pragma GCC diagnostic pop

#include <frontend/Frontend.hpp>
#include <visual/pose_solver/AbsolutePoseSolver.hpp>
#include <visual/pose_solver/RelativePoseSolver.hpp>
#include <visual/pose_solver/RotationPoseSolver.hpp>
#include <factor/BodyImuFactor.hpp>

/// \brief cgmli Main namespace of this package.
namespace cgmli {



    using OrbFeatures = features::OrbFrontendFeatures;
    static constexpr int kOrbDescriptorBytes = OrbFeatures::kDescriptorBytes;
    static constexpr int kOrbDescriptorBits = OrbFeatures::kDescriptorBits;

    // FORB uses cv::Mat rows, not the old FBrisk vector<uchar> representation.
    // An unloaded vocabulary is represented by a null dBow_; feature tracking does not
    // require a place-recognition vocabulary and must never query an unconfigured DB.
    class Frontend::DBoW {
    public:
        OrbDatabase database;
        std::vector<uint64_t> poseIds;
        std::string descriptorProfile;
    };

    namespace {
        const char* solverStatusName(pose_solver::SolverStatus status) {
            switch(status) {
            case pose_solver::SolverStatus::Success: return "success";
            case pose_solver::SolverStatus::InvalidInput: return "invalid_input";
            case pose_solver::SolverStatus::InsufficientCorrespondences: return "insufficient_correspondences";
            case pose_solver::SolverStatus::NoConsensus: return "no_consensus";
            case pose_solver::SolverStatus::DegenerateGeometry: return "degenerate_geometry";
            default: return "unknown";
            }
        }
        frontend_pose::Extrinsics poseExtrinsics(const Estimator& estimator, const MultiFrame& frame) {
            frontend_pose::Extrinsics result; result.reserve(frame.numFrames());
            for (size_t camera = 0; camera < frame.numFrames(); ++camera)
                result.push_back(estimator.extrinsics(StateId(frame.id()), camera));
            return result; // Live T_BC, not the original factory T_SC or an assumed body=IMU convention.
        }
        bool inlierMask(const pose_solver::PoseSolverResult& result, size_t count, std::vector<bool>& mask) {
            mask.assign(count, false);
            for (auto index : result.inliers) { if (index >= count || mask[index]) return false; mask[index] = true; }
            return true;
        }
    }
    void Frontend::setPoseSolverOptions(const frontend_pose::Options& options) {
        if (!options.valid()) throw std::invalid_argument("Invalid frontend pose-solver acceptance/noise options");
        poseOptions_ = options;
    }
    Frontend::Frontend(size_t numCameras, const features::OrbExtractorOptions& options)
        : orbFeatures_(numCameras, options), isInitialized_(false), numCameras_(numCameras) {
        trackingLost_ = false;
    }

    void Frontend::setOrbOptions(const features::OrbExtractorOptions& options) {
        orbFeatures_.setOptions(options);
        // Configuration is only legal before extraction or after clear(). A vocabulary
        // belongs to a sampling profile, so discard any previous optional DB as well.
        dBow_.reset();
    }
    void Frontend::prepareOrb(const cameras::NCameraSystem& rig,bool parallel) {
        const MultiFrame calibration(rig,Time(0,0));
        orbFeatures_.prepare(calibration,parallel);
    }
    void Frontend::setOrbMatchingThreshold(int threshold) {
        if (threshold<0 || threshold>kOrbDescriptorBits)
            throw std::invalid_argument("ORB Hamming threshold must be in [0,256]");
        orbMatchingThreshold_ = threshold;
    }
    bool Frontend::loadOrbVocabulary(const std::string& filename, const std::string& expectedProfile,
        std::string& error) {
        try {
            cv::FileStorage file(filename, cv::FileStorage::READ);
            if (!file.isOpened() || expectedProfile.empty()
                || static_cast<std::string>(file["descriptor_profile"]) != expectedProfile) {
                error = "ORB vocabulary requires matching descriptor_profile metadata"; return false;
            }
            const auto vocabularyNode = file["vocabulary"];
            if (vocabularyNode.empty() || vocabularyNode["nodes"].empty() || vocabularyNode["words"].empty()) {
                error = "ORB vocabulary has no nodes/words"; return false;
            }
            // FORB::fromString assumes 32 values. Validate before loading; accepting a BRISK
            // vocabulary merely because its filename says ORB would leave incompatible data.
            for (const auto& node : vocabularyNode["nodes"]) {
                std::istringstream row(static_cast<std::string>(node["descriptor"]));
                int value = 0, count = 0;
                while (row >> value) { if (value < 0 || value>255) { error = "Invalid ORB vocabulary byte"; return false; } ++count; }
                if (count != kOrbDescriptorBytes || !row.eof()) { error = "Vocabulary nodes must contain exactly 32 bytes"; return false; }
            }
            OrbVocabulary vocabulary; vocabulary.load(file);
            if (vocabulary.empty()) { error = "Empty ORB vocabulary"; return false; }
            auto candidate = std::make_unique<DBoW>();
            candidate->database.setVocabulary(vocabulary, false, 0);
            candidate->descriptorProfile = expectedProfile;
            dBow_ = std::move(candidate); return true;
        }
        catch (const std::exception& exception) { error = exception.what(); return false; }
    }
    Frontend::~Frontend() = default;

    bool Frontend::loadComponent(std::string filename,
        const ImuParameters& imuParameters,
        const cameras::NCameraSystem& nCameraSystem,
        bool componentFixed)
    {
        // Legacy full-graph import has not been migrated to the managed window backend.
        // In particular, imported BRISK map descriptors cannot enter this ORB frontend.
        return false;
    }

    // Per-camera locking, LUT binding and gravity updates live in the feature-only
    // component. No call touches another camera's mutable extractor during extraction.
    bool Frontend::detectAndDescribe(size_t cameraIndex, std::shared_ptr<MultiFrame> frameOut,
        const kinematics::Transformation& T_WC, const std::vector<cv::KeyPoint>* keypoints) {
        if (!frameOut) throw std::invalid_argument("Null frontend frame");
        return orbFeatures_.detectAndDescribe(cameraIndex, *frameOut, T_WC, keypoints);
    }


    bool Frontend::verifyRecognisedPlace(const Estimator& estimator, const ViParameters& params,
        const std::shared_ptr<const MultiFrame> framesInOut, const std::shared_ptr<const MultiFrame> oldFrame,
        kinematics::Transformation& T_Sold_Snew, Eigen::Matrix<double, 6, 6>& H, int minInliers) {
        if (!framesInOut || !oldFrame || minInliers < 3 || !poseOptions_.valid()) return false;
        try {
            orbFeatures_.validateFrame(*framesInOut); orbFeatures_.validateFrame(*oldFrame);
            // The old frame exports points in W. Transform them explicitly to old BODY
            // coordinates so AbsolutePoseSolver returns T_Bold_Bnew directly. The historic
            // argument name T_Sold_Snew is kept for source compatibility; B=S by default.
            const auto T_old_W = estimator.pose(StateId(oldFrame->id())).inverse();
            const auto extrinsics = poseExtrinsics(estimator, *framesInOut);
            std::map<LandmarkId, Eigen::Vector3d> points;
            std::map<LandmarkId, std::vector<const uchar*>> descriptors;
            for (size_t camera = 0; camera < oldFrame->numFrames(); ++camera)
                for (size_t keypoint = 0; keypoint < oldFrame->numKeypoints(camera); ++keypoint) {
                    const LandmarkId id(oldFrame->landmarkId(camera, keypoint)); if (!id.isInitialised()) continue;
                    Eigen::Vector4d homogeneous; bool initialized = false;
                    if (!oldFrame->getLandmark(camera, keypoint, homogeneous, initialized) || !initialized
                        || !homogeneous.allFinite() || std::abs(homogeneous[3]) < 1e-12) continue;
                    (void)params;
                    const Eigen::Vector3d world = homogeneous.head<3>() / homogeneous[3];
                    const Eigen::Vector3d point = T_old_W * world; if (!point.allFinite()) continue;
                    points.emplace(id, point);
                    descriptors[id].push_back(oldFrame->descriptors(camera).ptr<uchar>(static_cast<int>(keypoint)));
                }
            if (points.size() < poseOptions_.minimumLoopLandmarks) return false;
            struct Candidate { KeypointIdentifier key; LandmarkId landmark; int distance; };
            std::vector<Candidate> candidates;
            for (const auto& point : points) for (size_t camera = 0; camera < framesInOut->numFrames(); ++camera) {
                int best = orbMatchingThreshold_; size_t chosen = 0;
                for (const auto* descriptor : descriptors.at(point.first))
                    for (size_t keypoint = 0; keypoint < framesInOut->numKeypoints(camera); ++keypoint) {
                        const int distance = OrbFeatures::hammingDistance(
                            framesInOut->descriptors(camera).ptr<uchar>(static_cast<int>(keypoint)), descriptor);
                        if (distance < best) { best = distance; chosen = keypoint; }
                    }
                if (best < orbMatchingThreshold_) candidates.push_back({ {framesInOut->id(),camera,chosen},point.first,best });
            }
            // One current keypoint cannot vote for several different 3D points. Preserve
            // deterministic descriptor-distance ordering when resolving those conflicts.
            std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
                return std::tie(a.distance, a.key, a.landmark) < std::tie(b.distance, b.key, b.landmark);
                });
            frontend_pose::AbsoluteInput input; std::set<KeypointIdentifier> used;
            for (const auto& candidate : candidates) {
                if (used.count(candidate.key)) continue;
                pose_solver::AbsolutePoseCorrespondence match; match.point_W = points.at(candidate.landmark);
                if (!frontend_pose::makeRay(*framesInOut, candidate.key, extrinsics, match.ray_S)) continue;
                input.data.push_back(match); input.observations.push_back({ candidate.key,candidate.landmark }); used.insert(candidate.key);
            }
            auto options = poseOptions_.solver;
            options.minInliers = std::max(options.minInliers, static_cast<size_t>(minInliers));
            // This initial hypothesis is scored by PoseLib, not imposed as an IMU constraint.
            const auto initial = T_old_W * estimator.pose(StateId(framesInOut->id()));
            const auto result = pose_solver::AbsolutePoseSolver(options).solve(input.data, &initial);
            if (!result.success() || result.inliers.size() < static_cast<size_t>(minInliers)
                || result.inlierRatio < poseOptions_.absoluteInlierRatio) return false;
            std::set<LandmarkId> uniquePoints;
            Eigen::Matrix<float, Eigen::Dynamic, kOrbDescriptorBits> bits(result.inliers.size(), kOrbDescriptorBits);
            size_t row = 0;
            for (auto index : result.inliers) {
                if (index >= input.observations.size()) return false;
                const auto& observation = input.observations[index]; uniquePoints.insert(observation.landmark);
                const auto* descriptor = framesInOut->descriptors(observation.key.cameraIndex).ptr<uchar>(static_cast<int>(observation.key.keypointIndex));
                for (int bit = 0; bit < kOrbDescriptorBits; ++bit) bits(static_cast<Eigen::Index>(row), bit) = (descriptor[bit / 8] >> (bit % 8)) & 1;
                ++row;
            }
            if (uniquePoints.size() < poseOptions_.minimumLoopLandmarks || row < 2) return false;
            const auto variance = ((bits.rowwise() - bits.colwise().mean()).colwise().squaredNorm() / static_cast<float>(row - 1)).eval();
            const float diversity = variance.cwiseSqrt().mean();
            if (diversity < (182.0f / 384.0f) && row < 20) return false;
            Eigen::Matrix<double, 6, 6> information;
            if (!frontend_pose::absoluteInformation(*framesInOut, extrinsics, input, result, poseOptions_.loopPixelSigma,
                orbOptions().scaleFactor, information)) return false;
            // PoseLib's adapter already performed all-inlier spherical LM. No second solver
            // with old pixel-only camera templates or incompatible manifolds is constructed.
            T_Sold_Snew = result.pose; H = information;
            return true;
        }
        catch (const std::exception& error) {
            LOG(WARNING) << "Loop pose verification failed: " << error.what(); return false;
        }
    }
    int Frontend::getFilteredDBoWResult(const std::unique_ptr<DBoW>& dBow,
        const std::vector<cv::Mat>& features, std::vector<std::pair<StateId, double>>& stateIds) const {
        stateIds.clear();
        if (!dBow || features.empty()) return 0;
        DBoW2::QueryResults result; dBow->database.query(features, result, -1);
        // Query results need not contain every database entry. Entry IDs are identities,
        // never vector positions in the (sparse, score-sorted) result array.
        std::set<unsigned int> suppressed;
        for (const auto& candidate : result) {
            if (candidate.Id >= dBow->poseIds.size() || suppressed.count(candidate.Id)) continue;
            stateIds.emplace_back(StateId(dBow->poseIds[candidate.Id]), candidate.Score);
            for (const auto& other : result)
                if (std::abs(static_cast<long long>(other.Id) - candidate.Id) <= 1) suppressed.insert(other.Id);
        }
        return static_cast<int>(stateIds.size());
    }
    void Frontend::setAssociationOptions(const frontend_association::Options& options) {
        options.validate(); associationOptions_ = options;
        orbMatchingThreshold_ = options.matcher.maxHammingDistance;
    }

    bool Frontend::dataAssociationAndInitialization(Estimator& output, const ViParameters& params,
        std::shared_ptr<MultiFrame> framesInOut, bool kfPrior, bool* asKeyframe) {
        lastReport_=FrontendAssociationReport();lastReport_.okvisTracking=true;
        if(!framesInOut || !asKeyframe) {lastReport_.message="Null association input";return false;}
        const auto started=std::chrono::steady_clock::now();
        const auto ms=[](const auto& t) {return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();};
        try {
            orbFeatures_.validateFrame(*framesInOut);
            const StateId id(framesInOut->id());
            if(framesInOut->numFrames()!=numCameras_ || params.nCameraSystem.numCameras()!=numCameras_
                || output.currentStateId()!=id || lastAssociatedState_==id)
                throw std::invalid_argument("Association requires one new, current rig frame");
            const auto frozen=output.window().frames().measurements(id);
            if(!frozen || !frontend_association::sameMeasurements(*framesInOut,*frozen)
                || !output.window().landmarks().inFrame(id).empty())
                throw std::invalid_argument("Extract before addStates; current measurements/associations must be frozen");
            if(const auto published=output.snapshot()) for(const auto& state:published->states) if(state.id==id)
                throw std::invalid_argument("Frontend association must precede publication");
            if(!framesInOut->numKeypoints()) throw std::invalid_argument("No usable ORB keypoints");

            // All intermediate matching and local solves are private. Only the
            // final checkpoint is adopted, without publishing or marginalizing.
            auto estimator=output;
            const bool initialized=isInitialized_;
            const auto prediction=estimator.pose(id);
            attemptedRansacIterations_=0;
            auto options=associationOptions_;
            options.okvisTracking=true;options.imuPrediction=params.imu.use;
            options.searchMode=frontend_association::Options::SearchMode::Guided;
            options.stagedMatching=false;options.deferHealthyStereo=false;
            options.replenishSeedGaps=false;
            options.minimumDepth=.2;
            options.maxPromotionsPerFrame=0;options.maxActiveInitialized=0;
            options.maxTrackingSeeds=size_t(std::max(0,params.frontend.max_tracking_seeds));
            options.seedMaxUntrackedSeconds=params.frontend.seed_max_untracked_seconds;
            options.requireKeyframeAnchor=true;
            options.estimateCameraTimeOffset=params.camera.online_calibration.estimate_td_camera;
            options.matcher.maxHammingDistance=orbMatchingThreshold_;
            options.collectDebugMatches=params.output.display_matches;
            options.matchingThreads=size_t(std::max(1,params.frontend.num_matching_threads));
            options.useCudaMatcher=params.frontend.orb_cuda_matcher;options.pyramidScale=orbOptions().scaleFactor;
            options.maxSourceFrames=std::max(options.maxSourceFrames,estimator.numFrames());
            using Phase=frontend_association::Options::Phase;
            options.phase=Phase::MatureMap;
            auto plan=frontend_association::propose(estimator,options,framesInOut.get());
            for(const auto& source:plan.sources) orbFeatures_.validateFrame(*source.second);
            frontend_association::reject(plan,{});
            const size_t matureMatches=plan.batch.observations.size();
            double reprError=0;size_t measured=0;
            for(const auto& observation:plan.batch.observations) {
                const auto& key=observation.key;Eigen::Vector2d projected,pixel;
                const auto T_CW=(prediction*estimator.extrinsics(id,key.cameraIndex)).inverse();
                const auto world=plan.finitePoints.at(observation.landmark);
                const auto status=plan.current->geometry(key.cameraIndex)->project(T_CW.C()*world+T_CW.r(),&projected);
                if(plan.current->getKeypoint(key.cameraIndex,key.keypointIndex,pixel)
                    && status!=cameras::ProjectionStatus::Invalid && status!=cameras::ProjectionStatus::Behind && projected.allFinite()) {
                    reprError+=(projected-pixel).norm();++measured;
                }
            }
            reprError=measured?reprError/double(measured):0;
            Eigen::VectorXd intrinsics;plan.current->geometry(0)->getIntrinsics(intrinsics);
            const double strictThreshold=3+.006*.5*(intrinsics[0]+intrinsics[1]);
            const bool largeError=reprError>strictThreshold;
            const bool firstRansac=estimator.numFrames()>1 && (!params.imu.use || largeError);
            bool secondRansac=false,absoluteSucceeded=false,localSolved=false;
            bool initializationRelative=false,motionRotationOnly=true;
            int iterations=2+(largeError?2:0);
            std::string error;PoseDecision decision;decision.T_WB=prediction;
            if(firstRansac) {
                ++lastReport_.absoluteAttempts;
                if(runRansac3d2d(estimator,plan,decision,true)) {
                    absoluteSucceeded=true;frontend_association::reject(plan,decision.rejected);
                } else {iterations+=4;secondRansac=true;}
            }
            if(options.estimateCameraTimeOffset) frontend_association::prepareBearingVelocities(estimator,plan);
            if(!estimator.applyFrontendBatch(id,plan.batch,absoluteSucceeded
                ?std::optional<kinematics::Transformation>(decision.T_WB):std::nullopt,
                backend::SensorHealth::Valid,false,error)) throw std::runtime_error(error);
            const auto refine=[&](int count) {
                const auto solved=estimator.refineFrontendState(id,count,std::max(1,params.estimator.realtime_num_threads),initialized);
                if(!solved.accepted) throw std::runtime_error("Frontend newest-state solve failed: "+solved.message);
                localSolved=true;++lastReport_.localRefinements;
            };
            const auto removePixelOutliers=[&]() {
                std::vector<KeypointIdentifier> rejected;
                const auto current=estimator.associationFrame(id);
                for(const auto& key:estimator.window().landmarks().inFrame(id)) {
                    const auto* observation=estimator.window().landmarks().find(key);
                    Eigen::Vector3d world;
                    if(!observation || !estimator.window().landmarkPoint(observation->landmark,world)) continue;
                    Eigen::Vector2d pixel,projection;
                    const auto T_CW=(estimator.pose(id)*estimator.extrinsics(id,key.cameraIndex)).inverse();
                    if(!current->getKeypoint(key.cameraIndex,key.keypointIndex,pixel)
                        || current->geometry(key.cameraIndex)->project(T_CW.C()*world+T_CW.r(),&projection)!=cameras::ProjectionStatus::Successful
                        || (pixel-projection).norm()>4) rejected.push_back(key);
                }
                if(!rejected.empty() && !estimator.applyFrontendUpdate(id,std::nullopt,rejected,error)) throw std::runtime_error(error);
                lastReport_.pixelOutliers+=rejected.size();
            };
            if(matureMatches>3) {refine(iterations);removePixelOutliers();refine(2);}
            if(matureMatches<=3 && initialized) secondRansac=true;

            const auto combine=[&](frontend_association::Plan&& extra) {
                plan.preparationMs+=extra.preparationMs;plan.matchingMs+=extra.matchingMs;plan.assignmentMs+=extra.assignmentMs;
                plan.matchingJobs+=extra.matchingJobs;plan.mapJobs+=extra.mapJobs;plan.seedJobs+=extra.seedJobs;
                plan.cudaMatchingJobs+=extra.cudaMatchingJobs;plan.candidatePairs+=extra.candidatePairs;
                plan.descriptorComparisons+=extra.descriptorComparisons;
                plan.batch.landmarks.insert(plan.batch.landmarks.end(),extra.batch.landmarks.begin(),extra.batch.landmarks.end());
                plan.batch.observations.insert(plan.batch.observations.end(),extra.batch.observations.begin(),extra.batch.observations.end());
                plan.batch.initializations.insert(plan.batch.initializations.end(),extra.batch.initializations.begin(),extra.batch.initializations.end());
                plan.debugMatches.insert(plan.debugMatches.end(),extra.debugMatches.begin(),extra.debugMatches.end());
                plan.sources.insert(extra.sources.begin(),extra.sources.end());
            };
            // A second absolute solve may use freshly triangulated OLD seed IDs,
            // but never points created from current-only stereo observations.
            options.phase=Phase::SeedMap;
            auto seeds=frontend_association::propose(estimator,options,framesInOut.get());
            if(options.estimateCameraTimeOffset) frontend_association::prepareBearingVelocities(estimator,seeds);
            frontend_association::triangulate(estimator,seeds,options,estimator.pose(id),true,false);
            if(!estimator.applyFrontendBatch(id,seeds.batch,std::nullopt,backend::SensorHealth::Valid,false,error)) throw std::runtime_error(error);
            combine(std::move(seeds));
            const auto currentPosePlan=[&]() {
                frontend_association::Plan verify;verify.current=estimator.associationFrame(id);verify.associationPose=estimator.pose(id);
                for(const auto& point:estimator.window().landmarks().landmarks()) if(point.second.initialized) {
                    Eigen::Vector3d world;if(estimator.window().landmarkPoint(point.first,world)) verify.finitePoints.emplace(point.first,world);
                }
                return verify;
            };
            if(secondRansac) {
                auto verify=currentPosePlan();PoseDecision recovery;++lastReport_.absoluteAttempts;
                if(runRansac3d2d(estimator,verify,recovery,true)) {
                    std::vector<KeypointIdentifier> rejected(recovery.rejected.begin(),recovery.rejected.end());
                    if(!estimator.applyFrontendUpdate(id,recovery.T_WB,rejected,error)) throw std::runtime_error(error);
                    absoluteSucceeded=true;
                } else iterations+=4;
                refine(iterations);
            }
            const auto beforeMotion=estimator.associationFrame(id);
            auto keyframeDecision=frontend_association::decideKeyframe(estimator,*beforeMotion,estimator.pose(id),params.frontend,matureMatches>3);
            if(kfPrior) {keyframeDecision.keyframe=true;keyframeDecision.reason="explicit_prior";}
            options.phase=Phase::MotionStereo;
            auto motion=frontend_association::propose(estimator,options,framesInOut.get());
            auto motionPose=estimator.pose(id);
            std::optional<kinematics::Transformation> relativeSeed;
            if(!initialized && !motion.sources.empty()) {
                PoseDecision relative;
                if(runRansac2d2d(estimator,motion,relative)) {
                    initializationRelative=true;motionRotationOnly=!relative.metric;
                    frontend_association::reject(motion,relative.rejected);
                    // Without IMU, bootstrap motion comes from the visual solution.
                    // Rotation-only solutions preserve the predicted translation;
                    // a metric generalized solution can also initialize depth.
                    if(!params.imu.use) {
                        motionPose=relative.T_WB;relativeSeed=motionPose;
                        motion.associationPose=motionPose;
                    }
                }
            }
            if(options.estimateCameraTimeOffset) frontend_association::prepareBearingVelocities(estimator,motion);
            frontend_association::triangulate(estimator,motion,options,motionPose,
                params.imu.use || absoluteSucceeded || (relativeSeed && !motionRotationOnly),keyframeDecision.keyframe);
            if(!estimator.applyFrontendBatch(id,motion.batch,relativeSeed,backend::SensorHealth::Valid,keyframeDecision.keyframe,error)) throw std::runtime_error(error);
            combine(std::move(motion));
            plan.current=estimator.associationFrame(id);
            // OKVIS tracking quality: at least eight matched observations with
            // retained history, and image-area coverage of at least one percent.
            int matched=0,area=0,total=0;size_t finite=0;
            for(size_t camera=0;camera<plan.current->numFrames();++camera) {
                const auto geometry=plan.current->geometry(camera);
                const int rows=std::max(1,int(geometry->imageHeight()/10)),cols=std::max(1,int(geometry->imageWidth()/10));
                const double radius=.09*std::min(rows,cols);const int pointArea=int(radius*radius*std::acos(-1.0));
                cv::Mat mask=cv::Mat::zeros(rows,cols,CV_8UC1);
                for(size_t k=0;k<plan.current->numKeypoints(camera);++k) {
                    const LandmarkId landmark(plan.current->landmarkId(camera,k));
                    if(!landmark.isInitialised()) continue;
                    bool history=false;for(const auto& key:estimator.window().landmarks().ofLandmark(landmark)) history=history || key.frameId!=id.value();
                    if(!history) continue;
                    ++matched;finite+=estimator.isLandmarkInitialised(landmark);
                    cv::circle(mask,plan.current->keypoints(camera)[k].pt*.1,int(radius),cv::Scalar(255),cv::FILLED);
                }
                area+=std::max(0,cv::countNonZero(mask)-pointArea);total+=std::max(1,rows*cols-pointArea);
            }
            const double quality=matched<8?0:double(area)/double(std::max(1,total));
            const bool accepted=quality>=.01;
            if(!estimator.setHealth(id,accepted?backend::SensorHealth::Valid:backend::SensorHealth::Degraded,
                estimator.window().epochs().at(id).lidar)) throw std::runtime_error("Cannot commit frontend health");
            output=std::move(estimator);
            lastAssociatedState_=id;*asKeyframe=keyframeDecision.keyframe;
            isInitialized_=initialized || absoluteSucceeded || !motionRotationOnly || matureMatches>5;
            trackingLost_=!plan.sources.empty() && !accepted;
            lastReport_.committed=true;lastReport_.trackingAccepted=accepted;lastReport_.metricPose=accepted && finite>3;
            lastReport_.predictionRefined=accepted && localSolved && !attemptedRansacIterations_;
            lastReport_.inliers=size_t(matched);lastReport_.ransacIterations=attemptedRansacIterations_;
            lastReport_.keyframe=keyframeDecision;
            lastReport_.trackingPath=!accepted?"degraded":absoluteSucceeded?"absolute_ransac":initializationRelative?"initialization_relative":lastReport_.predictionRefined?"prediction_refined":"map_refined";
            lastReport_.newTracks=plan.batch.landmarks.size();lastReport_.newObservations=plan.batch.observations.size();
            lastReport_.initializedTracks=plan.batch.initializations.size();
            for(const auto& point:plan.batch.landmarks) lastReport_.initializedTracks+=bool(point.inverseDepth);
            std::map<StateId,std::shared_ptr<MultiFrame>> debugFrames;
            const auto debugFrame=[&](StateId state) {
                auto found=debugFrames.find(state);
                if(found==debugFrames.end()) found=debugFrames.emplace(state,output.associationFrame(state)).first;
                return found->second;
            };
            for(auto& match:plan.debugMatches) {
                const auto first=debugFrame(StateId(match.first.frameId));
                const auto second=debugFrame(StateId(match.second.frameId));
                const auto a=first->landmarkId(match.first.cameraIndex,match.first.keypointIndex);
                match.retained=a && a==second->landmarkId(match.second.cameraIndex,match.second.keypointIndex);
            }
            lastReport_.debugMatches=std::move(plan.debugMatches);
            lastReport_.message=accepted?"OKVIS map tracking committed; awaiting joint backend solve":"OKVIS bootstrap/degraded measurements committed";
            output.synchronizeFrame(id,*framesInOut);
            LOG(INFO)<<"[Keyframe] frame="<<id.value()<<" selected="<<keyframeDecision.keyframe
                <<" reason="<<keyframeDecision.reason<<" reference="<<keyframeDecision.reference.value()
                <<" shared_tracks="<<keyframeDecision.sharedTracks<<" parallax_rad="<<keyframeDecision.parallax;
            LOG(INFO)<<"[TrackingPath] frame="<<id.value()<<" path="<<lastReport_.trackingPath
                <<" policy=okvis prediction_refined="<<lastReport_.predictionRefined<<" recovery_stage=0 large_prediction_error=0"
                <<" ransac_iterations="<<attemptedRansacIterations_<<" inliers="<<matched;
            LOG(INFO)<<"[OkvisTracking] frame="<<id.value()<<" mature_matches="<<matureMatches<<" reprojection_px="<<reprError
                <<" ransac_trigger_px="<<strictThreshold<<" first_ransac="<<firstRansac<<" second_ransac="<<secondRansac
                <<" absolute_attempts="<<lastReport_.absoluteAttempts<<" local_refinements="<<lastReport_.localRefinements
                <<" pixel_outliers="<<lastReport_.pixelOutliers<<" quality="<<quality;
            if(id.value()%30==0 || ms(started)>200 || VLOG_IS_ON(1)) LOG(INFO)<<"[Timing][Frontend] frame="<<id.value()
                <<" match_ms="<<plan.matchingMs<<" jobs="<<plan.matchingJobs<<" candidate_tests="<<plan.candidatePairs
                <<" hamming_tests="<<plan.descriptorComparisons<<" total_ms="<<ms(started);
            try {queryLocalPlaces(output,params);}
            catch(const std::exception& error) {LOG(WARNING)<<"Local place query skipped: "<<error.what();}
            return true;
        } catch(const std::exception& error) {
            lastReport_.message=error.what();LOG(WARNING)<<"Frontend association failed: "<<error.what();return lastReport_.committed;
        }
    }

    bool Frontend::runRansac3d2d(const Estimator& estimator,const frontend_association::Plan& plan,
        PoseDecision& decision,bool,bool) const {
        const auto input=frontend_pose::absoluteInput(*plan.current,plan.finitePoints,poseExtrinsics(estimator,*plan.current));
        // The reference returned an integer through bool here; insufficient data
        // is explicitly failure, never a successful pose certificate.
        if(input.data.size()<10) return false;
        auto options=poseOptions_.solver;options.minInliers=10;
        options.ransac.max_iterations=50;options.ransac.min_iterations=50;
        const auto started=std::chrono::steady_clock::now();
        const auto result=pose_solver::AbsolutePoseSolver(options).solve(input.data);
        attemptedRansacIterations_+=result.iterations;
        LOG(INFO)<<"[Timing][Pose] frame="<<plan.current->id()<<" kind=absolute correspondences="<<input.data.size()
            <<" inliers="<<result.inliers.size()<<" iterations="<<result.iterations<<" generated_models="<<result.generatedModels
            <<" solve_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        if(!result.success() || result.inliers.size()<10 || result.inlierRatio<=.7) return false;
        std::vector<bool> mask;if(!inlierMask(result,input.data.size(),mask)) return false;
        PoseDecision candidate;candidate.T_WB=result.pose;candidate.metric=true;candidate.inliers=result.inliers.size();
        for(size_t i=0;i<mask.size();++i) if(!mask[i]) candidate.rejected.insert(input.observations[i].key);
        decision=std::move(candidate);return true;
    }

    bool Frontend::runRansac2d2d(const Estimator& estimator, const frontend_association::Plan& plan,
        PoseDecision& decision) const {
        if (plan.sources.empty()) { VLOG(2) << "[Pose] Relative skipped; no reference frames"; return false; }
        // Select the retained view with most independent common tracks, newest on ties.
        // Numeric ID adjacency is invalid after SECOND_NEW; no frameId-1 lookup is used.
        std::shared_ptr<MultiFrame> oldFrame;
        const auto currentFrame = plan.current;
        frontend_pose::RelativeInput input;
        for (auto it = plan.sources.rbegin(); it != plan.sources.rend(); ++it) {
            auto candidate = frontend_pose::relativeInput(*it->second, *currentFrame,
                poseExtrinsics(estimator, *it->second), poseExtrinsics(estimator, *currentFrame));
            if (!oldFrame || candidate.data.size() > input.data.size()) { oldFrame = it->second; input = std::move(candidate); }
        }
        auto options = poseOptions_.solver;
        options.ransac.max_iterations=50;options.ransac.min_iterations=50;
        options.minInliers = std::max(options.minInliers, poseOptions_.minimumRelativeInliers);
        if (input.data.size() < options.minInliers) {
            VLOG(2) << "[Pose] Relative skipped; frame=" << currentFrame->id()
                << " correspondences=" << input.data.size() << " required=" << options.minInliers;
            return false;
        }
        const auto oldPose = estimator.pose(StateId(oldFrame->id()));
        const auto predicted = plan.associationPose;
        const auto initial = oldPose.inverse() * predicted;
        const auto accepted = [&](const pose_solver::PoseSolverResult& result) {
            return result.success() && result.inliers.size() >= options.minInliers
                && result.inlierRatio >= poseOptions_.relativeInlierRatio;
        };
        const auto rotationStarted=std::chrono::steady_clock::now();
        const auto rotation = pose_solver::RotationPoseSolver(options).solve(input.data, &initial);
        const double rotationMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-rotationStarted).count();
        // This is an exact short circuit of the selection rule below: once this
        // accepted rotation exceeds rotationDominanceRatio, a relative solution
        // could NEVER be selected. Preserve IMU translation and do not invent scale.
        const bool rotationDominant=accepted(rotation) && rotation.inlierRatio>poseOptions_.rotationDominanceRatio;
        const auto relativeStarted=std::chrono::steady_clock::now();
        pose_solver::PoseSolverResult relative;
        if(!rotationDominant) relative=pose_solver::RelativePoseSolver(options).solve(input.data, &initial);
        attemptedRansacIterations_+=rotation.iterations+relative.iterations;
        const double relativeMs=rotationDominant?0:std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-relativeStarted).count();
        if(VLOG_IS_ON(1) || rotationDominant || rotationMs+relativeMs>30 || currentFrame->id()%30==0)
            LOG(INFO)<<"[Timing][Pose] frame="<<currentFrame->id()
            <<" kind=fallback rotation_ms="<<rotationMs<<" relative_ms="<<relativeMs<<" correspondences="<<input.data.size()
            <<" rotation_inliers="<<rotation.inliers.size()<<" rotation_ratio="<<rotation.inlierRatio
            <<" rotation_iterations="<<rotation.iterations<<" relative_attempted="<<!rotationDominant
            <<" relative_skip="<<(rotationDominant?"rotation_dominance":"none")
            <<" relative_iterations="<<relative.iterations<<" relative_models="<<relative.generatedModels
            <<" relative_generation_ms="<<relative.timing.generationMs<<" relative_scoring_ms="<<relative.timing.scoringMs
            <<" relative_lo_ms="<<relative.timing.refinementMs<<" relative_observability_ms="<<relative.timing.observabilityMs;
        VLOG(2) << "[Pose] Relative frame=" << currentFrame->id() << " reference=" << oldFrame->id()
            << " correspondences=" << input.data.size() << " status=" << solverStatusName(relative.status)
            << " inliers=" << relative.inliers.size() << " ratio=" << relative.inlierRatio
            << " rms_angle_rad=" << relative.rmsAngularError << " RANSAC_iterations=" << relative.iterations
            << " generated_models=" << relative.generatedModels << " metric=" << relative.translationScaleObservable
            << " rotation_status=" << solverStatusName(rotation.status) << " rotation_inliers=" << rotation.inliers.size();
        const bool rotationAccepted = accepted(rotation), relativeAccepted = accepted(relative);
        const bool useRotation = rotationAccepted && (!relativeAccepted || rotation.inliers.size() >= relative.inliers.size()
            || rotation.inlierRatio > poseOptions_.rotationDominanceRatio);
        if (!useRotation && !relativeAccepted) return false;
        const auto& result = useRotation ? rotation : relative;
        const bool metric = !useRotation && result.translationScaleObservable;
        VLOG(2) << "[Pose] Selected " << (useRotation?"rotation":"relative") << " frame=" << currentFrame->id()
            << " metric=" << metric << " inliers=" << result.inliers.size();
        std::vector<bool> mask; if (!inlierMask(result, input.data.size(), mask)) return false;
        PoseDecision candidate; candidate.metric = metric; candidate.inliers = result.inliers.size();
        if (!frontend_pose::relativeWorldSeed(oldPose, predicted, result, useRotation, candidate.T_WB)) return false;
        for (size_t i = 0; i < mask.size(); ++i) if (!mask[i]) {
            candidate.rejected.insert(input.observations[i].second);
            // A rejected track pair is not rescued by another current camera view of the
            // same tentative track. Its proposed current anchor must be rejected as well.
            const auto landmark = input.observations[i].landmark;
            for (const auto& observation : plan.batch.observations)
                if (observation.landmark == landmark) candidate.rejected.insert(observation.key);
            for (const auto& point : plan.batch.landmarks)
                if (point.id == landmark && point.anchor.frameId == currentFrame->id()) candidate.rejected.insert(point.anchor);
        }
        decision = std::move(candidate); return true;
    }

    void Frontend::queryLocalPlaces(const Estimator& estimator, const ViParameters& params) {
        if (!dBow_ || !params.estimator.do_loop_closures) return;
        const auto framesInOut = estimator.multiFrame(estimator.currentStateId());
        if (!framesInOut || dBow_->descriptorProfile != framesInOut->descriptorProfile(0)) return;
        // The window owns no global frame archive. Rebuild only retained keyframes so
        // entries never refer to evicted states and memory does not grow with trajectory.
        dBow_->database.clear(); dBow_->poseIds.clear();
        for (auto id : estimator.window().order()) {
            if (id == estimator.currentStateId() || !estimator.isKeyframe(id)) continue;
            const auto frame = estimator.multiFrame(id); if (!frame) continue;
            orbFeatures_.validateFrame(*frame);
            std::vector<cv::Mat> features;
            for (size_t c = 0; c < frame->numFrames(); ++c) for (int i = 0; i < frame->descriptors(c).rows; ++i)
                features.push_back(frame->descriptors(c).row(i));
            if (features.empty()) continue;
            const auto entry = dBow_->database.add(features);
            if (entry != dBow_->poseIds.size()) throw std::logic_error("Unexpected DBoW entry identity");
            dBow_->poseIds.push_back(id.value());
        }
        std::vector<cv::Mat> features;
        for (size_t c = 0; c < framesInOut->numFrames(); ++c) for (int i = 0; i < framesInOut->descriptors(c).rows; ++i)
            features.push_back(framesInOut->descriptors(c).row(i));
        std::vector<std::pair<StateId, double>> results; getFilteredDBoWResult(dBow_, features, results);
        for (const auto& result : results) {
            if (!std::isfinite(params.estimator.p_dbow) || result.second < params.estimator.p_dbow) continue;
            FrontendLoopCandidate candidate; candidate.oldState = result.first; candidate.currentState = estimator.currentStateId();
            if (verifyRecognisedPlace(estimator, params, framesInOut, estimator.multiFrame(result.first),
                candidate.T_Bold_Bnew, candidate.information, static_cast<int>(poseOptions_.minimumAbsoluteInliers)))
                lastReport_.localLoopCandidates.push_back(std::move(candidate));
        }
        // These candidates are correlated with local visual evidence. Do not add them
        // as independent loop costs to the same window or claim global loop closure.
    }

    bool Frontend::propagation(const ImuMeasurementDeque& measurements, const ImuParameters& parameters,
        kinematics::Transformation& pose, SpeedAndBias& speedBias, const Time& start, const Time& end,
        Eigen::Matrix<double, 15, 15>* covariance, Eigen::Matrix<double, 15, 15>* jacobian) const {
        if (measurements.size() < 2 || end.toNSec() <= start.toNSec()) return false;
        auto propagated = pose; auto sb = speedBias;
        Eigen::Matrix<double, 15, 15> cov = Eigen::Matrix<double, 15, 15>::Constant(std::numeric_limits<double>::quiet_NaN());
        Eigen::Matrix<double, 15, 15> jac = cov;
        try {
            const bool integrated=imuPropagator_
                ?imuPropagator_(measurements,parameters,propagated,sb,start,end,covariance?&cov:nullptr,jacobian?&jac:nullptr)
                :factor::propagateImu(measurements,parameters,propagated,sb,start,end,covariance?&cov:nullptr,jacobian?&jac:nullptr);
            if (!integrated
                || !backend::ParameterBlock::pose({ backend::BlockKind::CameraExtrinsic,0 }, propagated).valid()
                || !sb.allFinite() || (covariance && !cov.allFinite()) || (jacobian && !jac.allFinite())) return false;
        }
        catch (const std::exception& error) { LOG(WARNING) << "IMU prediction failed: " << error.what(); return false; }
        pose = propagated; speedBias = sb;
        if (covariance) *covariance = cov;
        if (jacobian) *jacobian = jac;
        return true;
    }
    void Frontend::resetTrackingState(bool acceptedInitialization) {
        absoluteBudgetEpochs_=0;
        isInitialized_=acceptedInitialization; trackingLost_=true;
        lastAssociatedState_=StateId(); lastReport_=FrontendAssociationReport();
    }
    void Frontend::clear() {
        absoluteBudgetEpochs_=0;
        orbFeatures_.clear(); dBow_.reset(); isInitialized_ = false; trackingLost_ = false;
        lastAssociatedState_ = StateId(); lastReport_ = FrontendAssociationReport();
    }
} // namespace cgmli
