/**
 * 【中文阅读导航】
 * 运行时编排主干，建议先读 initialize → processFrame → stage → optimizeAndPublish → publishStep。
 * 控制线程只在上一轮写事务结束后做关联/插入；当前帧特征提取可与上一帧优化重叠。
 * 成功快照、输出回调、绘图数据分层发布；未验收预测不得当作已接受轨迹输出。
 * T_AB 表示 B 到 A；后端使用 Body B，外部 State 主要使用 IMU S，转换见 StateOutput。
 * 本文件的异常、重试、回滚与队列关闭是算法时序的一部分，阅读时不要只跟踪数值求解。
 */
#include <future>
#include <pipeline/ThreadedSlam.hpp>
#include <pipeline/VisualRecovery.hpp>
#include <lidar/StationaryScan.hpp>
#include <lidar/PipeMotion.hpp>
#include <backend/BackendFactors.hpp>
#include <backend/FrameStore.hpp>
#include <backend/GravityDirection.hpp>
#include <backend/MarginalizationPrior.hpp>
#include <ceres/loss_function.h>
#include <fstream>
#include <utility>
#include <factor/BodyImuFactor.hpp>
#include <factor/ImuError.hpp>
#include <Eigen/Eigenvalues>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <iterator>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace cgmli {
    namespace {
        backend::BackendOptions backendOptions(const ViParameters& p) {
            backend::BackendOptions options;
            if(p.estimator.window_size<2) throw std::invalid_argument("window_size must be at least 2");
            options.windowSize = static_cast<size_t>(p.estimator.window_size);
            options.maxIterations = p.estimator.realtime_max_iterations; options.numThreads = p.estimator.realtime_num_threads;
            options.maxSolverTimeSeconds = p.estimator.enforce_realtime ? p.estimator.realtime_time_limit : std::numeric_limits<double>::max();
            options.exportVisualHistory = p.mode==SlamMode::Vio && (p.estimator.do_loop_closures || p.estimator.do_final_ba);
            options.visualNisThreshold = p.estimator.visual_nis_threshold;
            options.parallelNormalEquations = p.estimator.parallel_marginalization_accumulation;
            options.maxImuIntervalSeconds=p.estimator.max_imu_interval_seconds;
            options.incrementalImu=p.estimator.incremental_imu;
            options.preserveOldestVisualInformation=p.estimator.preserve_oldest_visual_information;
            // LVIO's fixed LiDAR-map commits need a separate reference-lifetime treatment.
            options.vinsLandmarkMigration=p.mode==SlamMode::Vio&&p.estimator.vins_landmark_migration;
            options.preserveLidarInformation=p.estimator.preserve_lidar_information;
            options.cacheVisualPairs=p.estimator.cache_visual_pairs;
            const auto& visualBatch=p.estimator.backend_visual_batch;
            if(visualBatch=="cuda") options.visualBatchMode=backend::VisualBatchMode::Cuda;
            else if(visualBatch=="hybrid") options.visualBatchMode=backend::VisualBatchMode::Hybrid;
            else if(visualBatch=="schur") options.visualBatchMode=backend::VisualBatchMode::Schur;
            else if(visualBatch=="audit") options.visualBatchMode=backend::VisualBatchMode::Audit;
            else if(visualBatch!="cpu") throw std::invalid_argument("backend_visual_batch must be cpu, cuda, hybrid, schur, or audit");
            if(p.estimator.backend_dense_schur) options.linearSolver=backend::BackendLinearSolver::DenseSchur;
            options.validate(); return options;
        }
        constexpr double overlap = 0.02;
        const char* descriptorModeName(features::OrbExtractorOptions::DescriptorMode mode) {
            switch(mode) {
            case features::OrbExtractorOptions::DescriptorMode::Standard: return "Standard";
            case features::OrbExtractorOptions::DescriptorMode::GravityAligned: return "GravityAligned";
            case features::OrbExtractorOptions::DescriptorMode::GravityCameraAware: return "GravityCameraAware";
            default: return "unknown";
            }
        }
        const char* trackingName(TrackingQuality quality) {
            switch (quality) {
            case TrackingQuality::Good: return "good";
            case TrackingQuality::Marginal: return "marginal";
            case TrackingQuality::Lost: return "lost";
            default: return "unknown";
            }
        }
        Time before(const Time& time, double seconds) { return time.toSec() < seconds ? Time(0, 0) : time - Duration(seconds); }
    }
    ThreadedSlam::ThreadedSlam(ViParameters& p, std::string vocabulary,
        std::shared_ptr<ViVisualizer::Output> visualizationOutput)
        : parameters_(p), options_(backendOptions(parameters_)), estimator_(options_),
        visualizationOutput_(std::move(visualizationOutput)),
        vocabularyPath_(std::move(vocabulary)) {
        initialize();
    }
    ThreadedSlam::~ThreadedSlam() { try { stopThreading(); } catch (const std::exception& e) { LOG(ERROR) << e.what(); } }
    void ThreadedSlam::setError(std::string text) {
        std::lock_guard<std::mutex> lock(errorMutex_);
        if (faulted_) return; // Preserve the first terminal cause while old workers drain.
        const bool changed = text != error_;
        error_ = std::move(text); if (changed && !error_.empty()) LOG(WARNING) << "[VIO] " << error_;
    }
    void ThreadedSlam::setFatalError(std::string text) {
        std::lock_guard<std::mutex> lock(errorMutex_);
        if (faulted_) return;
        error_=std::move(text); faulted_=true; LOG(ERROR)<<"[VIO] Terminal segment fault: "<<error_;
    }
    std::string ThreadedSlam::lastError() const 
    { 
        std::lock_guard<std::mutex> lock(errorMutex_);
        return error_;
    }


    static bool positiveFinite(double value) { return std::isfinite(value) && value>0; }
    // Rebuild only configuration-derived blocks. No estimated calibration,
    // gravity, visual anchors or frozen prior crosses an unobservable gap.
    void ThreadedSlam::configureRig() {
        const auto& imu=parameters_.imu;
        const auto& calibration=parameters_.camera.online_calibration;
        std::string error;
        // 把 IMU 相机标定转换为后端 Body 参数与固定 rig 基线；只有参考 rig 是共享优化块。
        if (!estimator_.initializeRig(parameters_.nCameraSystem, parameters_.lidar ? parameters_.lidar->T_SL : kinematics::Transformation(),
            error, calibration.td_camera_initial_s, parameters_.lidar ? parameters_.lidar->td_lidar_s : 0, imu.T_BS)) throw Exception(error);
        // 重力是固定模长的方向变量，从 +Z 参考开始并带方向先验；不是额外三个任意加速度偏置。
        if(imu.estimate_gravity_direction && !estimator_.initializeGravityDirection(
            Eigen::Vector3d::UnitZ(),imu.sigma_gravity_direction_rad,error)) throw Exception(error);
        if (calibration.estimate_td_camera && !estimator_.setCameraTimeOffsetBounds(
            calibration.td_camera_initial_s - calibration.max_td_change_s,
            calibration.td_camera_initial_s + calibration.max_td_change_s, error)) throw Exception(error);
        if(usesLidar(parameters_.mode)) {
            const auto& cfg=parameters_.lidar->online_calibration;
            const auto initial=parameters_.lidar->td_lidar_s;
            if(cfg.enabled() && (!positiveFinite(cfg.sigma_rotation_rad) || !positiveFinite(cfg.sigma_translation_m)
                || !positiveFinite(cfg.sigma_td_lidar_s))) throw Exception("Invalid LiDAR online calibration prior");
            if(cfg.estimate_td_lidar && (!positiveFinite(cfg.max_td_deviation_s) || cfg.max_td_deviation_s>overlap
                || std::abs(initial)+cfg.max_td_deviation_s>1
                || !estimator_.setLidarTimeOffsetBounds(initial-cfg.max_td_deviation_s,initial+cfg.max_td_deviation_s,error)))
                throw Exception("Invalid LiDAR clock calibration bounds: "+error);
        }
    }
    // 把参数转成后端选项、相机/IMU/LiDAR 模型和线程资源。先校验单位/范围与模式组合，
    // 再初始化标定/重力、预热 ORB，最后启动发布和可视化消费者；此时尚无接受轨迹。
    void ThreadedSlam::initialize() {
        const bool visual=usesVision(parameters_.mode);
        if (visual && !parameters_.nCameraSystem.numCameras()) throw Exception("A calibrated camera rig is required");
        if(visual) frontend_.emplace(parameters_.nCameraSystem.numCameras());
        if (usesLidar(parameters_.mode) && (!parameters_.lidar || !parameters_.imu.use))
            throw Exception("lio/lvio require calibrated LiDAR and enabled IMU");
        if (!visual) {
            parameters_.camera.online_calibration={};
            parameters_.output.display_matches=false;
        }
        if(usesLidar(parameters_.mode) && (parameters_.estimator.do_loop_closures || parameters_.estimator.do_final_ba)) {
            LOG(WARNING)<<"[SLAM] Visual-only global graph disabled in LiDAR fusion mode";
            parameters_.estimator.do_loop_closures=false;
            parameters_.estimator.do_final_ba=false;
        }
        if (!std::isfinite(parameters_.camera.image_delay)) throw Exception("Image delay must be finite");
        if(parameters_.frontend.max_tracking_seeds<0 || !std::isfinite(parameters_.frontend.seed_max_untracked_seconds)
            || parameters_.frontend.seed_max_untracked_seconds<0) throw Exception("Invalid tracking seed budget/lifetime");
        if (visual && !parameters_.nCameraSystem.overlapComputationValid()) parameters_.nCameraSystem.computeOverlaps();
        const auto& imu = parameters_.imu;
        if(imu.use&&!pipeline::validRuntimeZupt(imu.zupt)) throw Exception("Invalid runtime ZUPT configuration");
        LOG(INFO)<<"[ZUPTConfig] enabled="<<pipeline::runtimeZuptActive(parameters_)
            <<" duration_s="<<imu.zupt.duration_s<<" require_visual="<<imu.zupt.require_visual_confirmation
            <<" accel_std_limit_mps2="<<imu.zupt.maximum_accel_std<<" gyro_std_limit_radps="<<imu.zupt.maximum_gyro_std
            <<" visual_motion_limit_px="<<imu.zupt.maximum_pixel_motion<<" velocity_sigma_mps="<<imu.zupt.velocity_sigma_mps;
        const auto& health = parameters_.estimator;
        if (health.backend_max_retries<0 || health.backend_max_retries>10
            || !std::isfinite(health.reinitialization_timeout_s) || health.reinitialization_timeout_s<0
            || !std::isfinite(health.max_unaided_seconds) || health.max_unaided_seconds<0
            || !std::isfinite(health.max_window_imu_median_nis) || health.max_window_imu_median_nis<0
            || !std::isfinite(health.visual_nis_threshold) || health.visual_nis_threshold<=0
            || !std::isfinite(health.max_visual_imu_rotation_error) || health.max_visual_imu_rotation_error<=0 || health.max_visual_imu_rotation_error>=3.141592653589793
            || !std::isfinite(health.max_visual_imu_position_error) || health.max_visual_imu_position_error<=0
            || !std::isfinite(health.max_visual_imu_position_error_rate) || health.max_visual_imu_position_error_rate<0)
            throw Exception("Invalid VIO health/retry parameters");
        if (health.max_consecutive_lightweight_frames<0)
            throw Exception("max_consecutive_lightweight_frames must be nonnegative");
        if (imu.use && (!(imu.g > 0) || !(imu.sigma_g_c > 0) || !(imu.sigma_a_c > 0)
            || !(imu.sigma_gw_c > 0) || !(imu.sigma_aw_c > 0) || !(imu.sigma_bg > 0) || !(imu.sigma_ba > 0)
            || !(imu.g_max > 0) || !(imu.a_max > 0) || !imu.g0.allFinite() || !imu.a0.allFinite()
            || !imu.s_a.allFinite() || (imu.s_a.array() <= 0).any()
            || !std::isfinite(imu.max_sample_gap) || imu.max_sample_gap<=0)) throw Exception("Invalid IMU calibration/noise parameters");
        if (parameters_.estimator.realtime_min_iterations<0 || parameters_.estimator.realtime_min_iterations>options_.maxIterations)
            throw Exception("Invalid minimum solver iteration budget");
        if ((parameters_.estimator.do_loop_closures || parameters_.estimator.do_final_ba)
            && (parameters_.estimator.full_graph_iterations < 1 || parameters_.estimator.full_graph_num_threads < 1))
            throw Exception("Invalid global optimization budget");
        const auto& calibration = parameters_.camera.online_calibration;
        if(imu.estimate_gravity_direction && (!imu.use || !positiveFinite(imu.sigma_gravity_direction_rad)))
            throw Exception("Gravity direction estimation requires IMU and a positive angular prior sigma");
        if ((calibration.do_extrinsics || calibration.estimate_td_camera) && !imu.use)
            throw Exception("Online camera calibration requires the IMU");
        if (calibration.do_extrinsics && (!positiveFinite(calibration.sigma_r) || !positiveFinite(calibration.sigma_alpha)
            || !positiveFinite(calibration.max_rig_translation_change_m) || !positiveFinite(calibration.max_rig_rotation_change_rad)))
            throw Exception("Invalid online rig calibration prior or limits");
        if (!std::isfinite(calibration.td_camera_initial_s) || (calibration.estimate_td_camera
            && (!positiveFinite(calibration.sigma_td_camera_s) || !positiveFinite(calibration.max_td_change_s))))
            throw Exception("Invalid online camera time offset prior or limits");
        if (parameters_.estimator.do_final_ba && parameters_.camera.online_calibration.do_extrinsics_final_ba
            && (!(parameters_.camera.online_calibration.sigma_r_final_ba > 0) || !(parameters_.camera.online_calibration.sigma_alpha_final_ba > 0)))
            throw Exception("Final rig calibration requires positive calibration prior sigmas");
        if (!imu.use) {
            bool metricBaseline = false;
            for (size_t a = 0; a < parameters_.nCameraSystem.numCameras(); ++a) for (size_t b = a + 1; b < parameters_.nCameraSystem.numCameras(); ++b)
                if (parameters_.nCameraSystem.cameraType(a).isUsed && parameters_.nCameraSystem.cameraType(b).isUsed)
                    metricBaseline = metricBaseline || (parameters_.nCameraSystem.T_SC(a)->r() - parameters_.nCameraSystem.T_SC(b)->r()).norm() > 1e-6;
            if (!metricBaseline) throw Exception("Metric visual SLAM requires a nonzero calibrated rig baseline or enabled IMU");
        }
        if(health.reinitialization_timeout_s>0 && visual) {
            auto confirmation=imu.zupt;
            confirmation.require_visual_confirmation=true;
            if(!pipeline::validRuntimeZupt(confirmation)) throw Exception("Invalid stationary recovery thresholds");
        }
        // 将配置转换成实际提取器选项；CPU/CUDA 描述子 profile 仍须在各历史帧间保持兼容。
        features::OrbExtractorOptions orbOptions;
        orbOptions.maxFeatures = parameters_.frontend.max_num_keypoints; orbOptions.pyramidLevels = parameters_.frontend.orb_pyramid_levels;
        orbOptions.cellSize = parameters_.frontend.orb_cell_size;
        orbOptions.cellSizes = parameters_.frontend.orb_cell_sizes;
        orbOptions.detailedTiming = parameters_.frontend.orb_detailed_timing;
        orbOptions.singlePassFast = parameters_.frontend.orb_single_pass_fast;
        orbOptions.scaleFactor = float(parameters_.frontend.orb_scale_factor); orbOptions.initialFastThreshold = parameters_.frontend.orb_fast_threshold;
        orbOptions.layerFast=parameters_.frontend.orb_layer_fast;
        orbOptions.boundaryFast=parameters_.frontend.orb_boundary_fast;
        orbOptions.adaptiveGeometryCandidates=parameters_.frontend.orb_adaptive_geometry;
        orbOptions.batchDescriptorCoordinates=parameters_.frontend.orb_batch_descriptor_coordinates;
        orbOptions.groupedBalancing=parameters_.frontend.orb_grouped_balancing;
        orbOptions.cudaEarlyIntegral=parameters_.frontend.orb_cuda_early_integral;
        orbOptions.keepCudaDescriptorRows=parameters_.frontend.orb_cuda_matcher;
        orbOptions.minimumFastThreshold = parameters_.frontend.orb_min_fast_threshold; orbOptions.virtualFocalLength = parameters_.frontend.orb_virtual_focal_length;
        if(visual) frontend_->setOrbOptions(orbOptions);
        frontend_pose::Options poseOptions;
        poseOptions.solver.analyticAbsoluteJacobians=parameters_.frontend.pose_analytic_absolute_jacobians;
        poseOptions.adaptiveAbsoluteBudget=false;
        poseOptions.solver.ransac.max_iterations=50;poseOptions.solver.ransac.min_iterations=50;
        if(visual) frontend_->setPoseSolverOptions(poseOptions);
        LOG(INFO)<<"[LandmarkBudget] policy=metric_tracking promotions_per_frame="<<parameters_.frontend.max_promotions_per_frame
            <<" active_initialized_soft_limit="<<parameters_.frontend.max_active_initialized
            <<" landmark_capacity="<<options_.maxLandmarks<<" observation_capacity="<<options_.maxObservations
            <<" max_tracking_seeds="<<parameters_.frontend.max_tracking_seeds;
        LOG(INFO)<<"[Pose] analytic_absolute_jacobians="<<poseOptions.solver.analyticAbsoluteJacobians
            <<" policy=okvis absolute_ransac_max_iterations=50 normal_relative_ransac=0 wide_appearance_recovery=0"
            <<" matching_prediction="<<matchingPredictionName(parameters_.frontend.matching_prediction);
        if(visual) frontend_->setOrbMatchingThreshold(parameters_.frontend.orb_matching_threshold);
        configureRig();
        if (calibration.do_extrinsics || calibration.estimate_td_camera)
            LOG(INFO) << "[Calibration] online_rig=" << calibration.do_extrinsics
                << " online_translation=" << (calibration.do_extrinsics && calibration.estimate_camera_rig_translation)
                << " online_td=" << calibration.estimate_td_camera << " td_initial_s=" << calibration.td_camera_initial_s
                << " gate=motion_and_tracks";
        // Move calibration-only ORB work out of the first image. No measurement,
        // gravity estimate, feature extraction or backend state is created here.
        if(visual) frontend_->prepareOrb(parameters_.nCameraSystem,parameters_.frontend.parallelise_detection);
        if (parameters_.estimator.do_loop_closures || parameters_.estimator.do_final_ba) global_ = std::make_unique<backend::GlobalSlamGraph>(parameters_);
        if (usesLidar(parameters_.mode)) {
            const auto& cfg=parameters_.lidar->online_calibration;
            lidarFrontend_=std::make_unique<lidar::Frontend>(*parameters_.lidar);
            lidarMap_=std::make_unique<lidar::LocalMap>(*parameters_.lidar,imu,
                visualizationOutput_ && visualizationOutput_->wantsLidarPointClouds());
            LOG(INFO)<<"[LiDAR] Deskew and stable voxel matching; td_lidar_s="<<parameters_.lidar->td_lidar_s
                <<" ring_capacity="<<parameters_.lidar->point_ring_capacity
                <<" map_radius_m="<<parameters_.lidar->map_radius_m
                <<" map_initial_capacity="<<parameters_.lidar->voxel_initial_capacity
                <<" map_age_expiry=disabled map_pool_budget_mib="<<parameters_.lidar->map_pool_budget_mib
                <<" plane_search_radius_min_m="<<parameters_.lidar->plane_search_radius_min_m
                <<" plane_search_range_ratio="<<parameters_.lidar->plane_search_range_ratio
                <<" plane_search_radius_max_m="<<parameters_.lidar->plane_search_radius_max_m
                <<" enforce_full_rank_for_mapping="<<parameters_.lidar->enforce_full_rank_for_mapping
                <<" online_extrinsics="<<cfg.do_extrinsics
                <<" online_translation="<<(cfg.do_extrinsics && cfg.estimate_translation)<<" online_td="<<cfg.estimate_td_lidar;
        }
        if (!vocabularyPath_.empty() && !std::filesystem::is_regular_file(vocabularyPath_)) {
            LOG(WARNING) << "ORB vocabulary path is not a file; global retrieval uses geometric-verified appearance proposals";
            vocabularyPath_.clear();
        }

        captureLidarDebug_=lidarMap_ && visualizationOutput_ && visualizationOutput_->wantsLidar();
        if (visualizationOutput_)
            visualizationThread_ = std::thread(&ThreadedSlam::visualizationLoop, this);
        try { publishingThread_ = std::thread(&ThreadedSlam::publishingLoop, this); }
        catch (...) { visualizationQueue_.Shutdown(); if (visualizationThread_.joinable()) visualizationThread_.join(); throw; }
        LOG(INFO) << "[SLAM] Ready; mode="<<slamModeName(parameters_.mode)<<" cameras=" << parameters_.nCameraSystem.numCameras()
            << " imu=" << imu.use << " window_capacity=" << options_.windowSize
            << " cpu_capacity=" << ComputeBudget::capacity() << " opencv_threads=" << cv::getNumThreads()
            << " solver_iterations=" << options_.maxIterations << " solver_threads=" << options_.numThreads
            << " visual_jacobian="<<(options_.analyticVisualJacobians?"analytic":"numerical")
            << " backend_retries=" << health.backend_max_retries << " image_delay_s=" << parameters_.camera.image_delay
            << " loop_closures=" << parameters_.estimator.do_loop_closures << " final_ba=" << parameters_.estimator.do_final_ba;
        LOG(INFO)<<"[BackendPolicy] max_imu_interval_s="<<options_.maxImuIntervalSeconds
            <<" reinitialization_timeout_s="<<health.reinitialization_timeout_s
            <<" max_unaided_s="<<health.max_unaided_seconds<<" max_window_imu_median_nis="<<health.max_window_imu_median_nis
            <<" incremental_imu="<<options_.incrementalImu<<" preserve_oldest_visual_information="<<options_.preserveOldestVisualInformation
            <<" preserve_lidar_information="<<options_.preserveLidarInformation
            <<" dense_schur="<<parameters_.estimator.backend_dense_schur
            <<" cache_visual_pairs="<<options_.cacheVisualPairs
            <<" backend_visual_batch="<<parameters_.estimator.backend_visual_batch
            <<" lightweight_non_keyframes="<<health.lightweight_non_keyframes
            <<" lvio_force_margin_old="<<(parameters_.mode==SlamMode::Lvio && health.lvio_force_margin_old)
            <<" lightweight_new_imu_nis_gate="<<health.lightweight_new_imu_nis_gate
            <<" max_consecutive_lightweight_frames="<<health.max_consecutive_lightweight_frames
            <<" keyframe_anchor_promotion="<<parameters_.frontend.require_keyframe_anchor_for_promotion
            <<" max_tracking_seeds="<<parameters_.frontend.max_tracking_seeds
            <<" seed_max_untracked_s="<<parameters_.frontend.seed_max_untracked_seconds
            <<" enforce_solver_budget="<<parameters_.estimator.enforce_realtime;
        if(imu.use) LOG(INFO)<<"[ImuCalibration] noise_convention=continuous_density gravity="<<imu.g
            <<" estimate_gravity_direction="<<imu.estimate_gravity_direction<<" gravity_direction_sigma_rad="<<imu.sigma_gravity_direction_rad
            <<" gyro_density="<<imu.sigma_g_c<<" accel_density="<<imu.sigma_a_c
            <<" gyro_random_walk="<<imu.sigma_gw_c<<" accel_random_walk="<<imu.sigma_aw_c
            <<" max_gap_s="<<imu.max_sample_gap<<" T_BS_translation="<<imu.T_BS.r().transpose()
            <<" T_BS_quaternion_xyzw="<<imu.T_BS.q().coeffs().transpose();
        for (size_t c=0; c<parameters_.nCameraSystem.numCameras(); ++c) {
            const auto camera=parameters_.nCameraSystem.cameraGeometry(c);
            LOG(INFO) << "[Rig] camera=" << c << " model=" << camera->type()
                << " resolution=" << camera->imageWidth() << 'x' << camera->imageHeight()
                << " enabled=" << parameters_.nCameraSystem.cameraType(c).isUsed;
        }
        LOG(INFO)<<"[KeyframePolicy] parallax_rad="<<parameters_.frontend.keyframe_parallax
            <<" translation_m="<<parameters_.frontend.keyframe_translation<<" rotation_rad="<<parameters_.frontend.keyframe_rotation
            <<" minimum_shared="<<parameters_.frontend.keyframe_min_shared_tracks
            <<" low_motion_translation_m="<<parameters_.frontend.keyframe_low_motion_translation
            <<" low_motion_rotation_rad="<<parameters_.frontend.keyframe_low_motion_rotation;
        LOG(INFO) << "[ORB] max_features_per_camera=" << orbOptions.maxFeatures
            << " pyramid_levels=" << orbOptions.pyramidLevels << " scale=" << orbOptions.scaleFactor
            << " FAST=" << orbOptions.initialFastThreshold << '/' << orbOptions.minimumFastThreshold
            << " layer_fast=" << orbOptions.layerFast
            << " cuda_matcher=" << parameters_.frontend.orb_cuda_matcher
            << " cuda_early_integral=" << orbOptions.cudaEarlyIntegral
            << " hamming_threshold=" << parameters_.frontend.orb_matching_threshold
            << " descriptor_mode=" << descriptorModeName(orbOptions.descriptorMode)
            << " virtual_focal_config=" << orbOptions.virtualFocalLength;
        if (imu.use) LOG(INFO) << "[Init] Waiting for stationary IMU initialization; source=IMU-only; max_sample_gap_s=" << imu.max_sample_gap;
    }
    bool ThreadedSlam::addImages(const Time& stamp, const std::map<size_t, cv::Mat>& images, const std::map<size_t, cv::Mat>& depths) {
        return addImagesWithTimestamps(stamp,images,{},depths);
    }
    // 完整相机组入队：保留各相机原始时间，image_delay 只在这里校正一次。
    // 图像组参考时刻用于建状态，各相机偏移仍保留给诊断和 bearing 时间补偿。
    bool ThreadedSlam::addImagesWithTimestamps(const Time& stamp,const std::map<size_t,cv::Mat>& images,
        const std::map<size_t,Time>& originalTimes,const std::map<size_t,cv::Mat>& depths) {
        if (shutdown_ || stopping_ || faulted_ || !usesVision(parameters_.mode)) return false;
        if (!originalTimes.empty() && originalTimes.size()!=images.size()) { setError("Image timestamp count differs from image count"); return false; }
        const Time corrected = parameters_.camera.correctedImageTime(stamp);
        EpochInput epoch{corrected,std::vector<CameraMeasurement>(parameters_.nCameraSystem.numCameras())};
        auto& packet=epoch.cameras; bool used = false;
        try {
            for (const auto& item : images) {
                if (!parameters_.nCameraSystem.isCameraConfigured(item.first) || !parameters_.nCameraSystem.cameraType(item.first).isUsed || item.second.empty()) continue;
                auto& m = packet.at(item.first); m.timeStamp = corrected; m.sensorId = item.first; m.measurement.deliversKeypoints = false;
                const auto source=originalTimes.find(item.first);
                if (!originalTimes.empty() && source==originalTimes.end()) { setError("Missing original timestamp for camera "+std::to_string(item.first)); return false; }
                m.measurement.originalImageTimestamp=source==originalTimes.end()?stamp:source->second;
                m.measurement.imageTimeOffsetNs=static_cast<int64_t>(m.measurement.originalImageTimestamp->toNSec())-static_cast<int64_t>(stamp.toNSec());
                if (item.second.type() == CV_8UC1) m.measurement.image = item.second.clone();
                else if (item.second.type() == CV_8UC3) cv::cvtColor(item.second, m.measurement.image, cv::COLOR_BGR2GRAY);
                else if (item.second.type() == CV_8UC4) cv::cvtColor(item.second, m.measurement.image, cv::COLOR_BGRA2GRAY);
                else { setError("Unsupported image format; expected 8-bit gray/BGR/BGRA"); return false; }
                used = true;
            }
            for (const auto& item : depths) if (parameters_.nCameraSystem.isCameraConfigured(item.first)) packet.at(item.first).measurement.depthImage = item.second.clone();
        }
        catch (const std::exception& e) { setError(e.what()); return false; }
        catch (...) { setError("Unknown input exception"); return false; }
        if (!used) return true;
        if (blocking_) return epochQueue_.PushBlockingIfFull(epoch, 1);
        const bool dropped=epochQueue_.PushNonBlockingDroppingIfFull(epoch, 2);
        if (dropped) {
            const auto count=droppedCameraPackets_.fetch_add(1,std::memory_order_relaxed)+1;
            LOG_IF(WARNING, count==1 || count%30==0) << "[Input] Camera queue full; oldest image packet dropped; total_dropped="
                << count << " incoming_t_ns=" << corrected.toNSec();
        }
        return !dropped;
    }
    // 输入线程只验证并排队原始 IMU；真正积分和图更新在控制线程/优化事务中进行。
    bool ThreadedSlam::addImuMeasurement(const Time& stamp, const Eigen::Vector3d& acceleration, const Eigen::Vector3d& gyro) {
        if (shutdown_ || stopping_ || faulted_ || !parameters_.imu.use || !acceleration.allFinite() || !gyro.allFinite()) return false;
        ImuMeasurement m; m.timeStamp = stamp; m.measurement.accelerometers = parameters_.imu.s_a.cwiseProduct(acceleration); m.measurement.gyroscopes = gyro;
        if (blocking_) return imuQueue_.PushBlockingIfFull(m, 5000);
        const bool dropped=imuQueue_.PushNonBlockingDroppingIfFull(m, 5000);
        if (dropped) {
            const auto count=droppedImuSamples_.fetch_add(1,std::memory_order_relaxed)+1;
            LOG_IF(WARNING, count==1 || count%100==0) << "[Input] IMU queue full; oldest sample dropped; total_dropped="
                << count << " incoming_t_ns=" << stamp.toNSec();
        }
        return !dropped;
    }
    bool ThreadedSlam::addLidarMeasurement(const Time&, const Eigen::Vector3d&) { return false; }
    // 扫描批量入队，scanEndNs 与点时间约定要匹配；此接口不把整扫描当成同时刻点云。
    bool ThreadedSlam::addLidarScan(int64_t scanEndNs,std::vector<lidar::Point> points) {
        if(!lidarFrontend_ || shutdown_ || stopping_ || faulted_ || scanEndNs<0 || scanEndNs>4294967295999999999LL) return false;
        const int64_t corrected=scanEndNs+std::llround(parameters_.lidar->td_lidar_s*1e9);
        if(corrected<0 || uint64_t(corrected)/1000000000ULL>std::numeric_limits<uint32_t>::max()) return false;
        std::lock_guard<std::mutex> lock(lidarInputMutex_);
        if(!lidarFrontend_->submitScan(scanEndNs,std::move(points))) return true;
        if(parameters_.mode==SlamMode::Lio) {
            // Scan-clock epochs have a timestamp and no image measurements.
            EpochInput epoch;
            epoch.timestamp.fromNSec(uint64_t(corrected));
            if(blocking_) return epochQueue_.PushBlockingIfFull(epoch,2);
            if(epochQueue_.PushNonBlockingDroppingIfFull(epoch,4))
                LOG_EVERY_N(WARNING,30)<<"[LiDAR] Dropped a scan epoch due to input backlog";
        }
        return true;
    }
    bool ThreadedSlam::addDepthMeasurement(const Time&, const cv::Mat&, const std::optional<cv::Mat>&) { return false; }
    void ThreadedSlam::writeDebugStatisticsCsv(const std::string&) { setError("LiDAR debug statistics are unavailable while submapping is deferred"); }
    // 将 IMU 输入队列并入控制线程缓冲，保证当前图像时刻之后还有积分包围样本。
    // 返回 false 表示暂时缺少覆盖，不代表已经得到一个可发布的 IMU-only 状态。
    bool ThreadedSlam::collectImu(const Time& time) {
        if (!parameters_.imu.use) return true;
        ImuMeasurement m;
        if (imuBuffer_.empty() && (!imuQueue_.getCopyOfFront(&m) || m.timeStamp > before(time, overlap))) return false;
        while (imuBuffer_.empty() || imuBuffer_.back().timeStamp < time + Duration(overlap)) {
            if (!imuQueue_.PopNonBlocking(&m)) return false;
            if (!imuBuffer_.empty() && m.timeStamp <= imuBuffer_.back().timeStamp) { setError("Discarded non-increasing IMU timestamp"); continue; }
            imuBuffer_.push_back(m);
        }
        return true;
    }
    // 已有接受状态时由 IMU（或无 IMU 的运动模型）预测当前帧；首次则检查静止 IMU 初始化。
    // 预测只用于提取/匹配初值，不能跳过后续联合求解与质量验收。
    bool ThreadedSlam::predict(const MultiFrame& frame, State& state) {
        state = State{}; state.id = StateId(frame.id()); state.timestamp = frame.timestamp(); state.omega_S.setZero();
        if (!latestLocal_.id.isInitialised()) {
            SpeedAndBias sb = SpeedAndBias::Zero();
            if (parameters_.imu.use) {
                std::string error;
                ::cgmli::ceres::ImuStationarityStatistics statistics;
                const bool imuAccepted=factor::initializeImu(imuBuffer_, parameters_.imu, frame.timestamp(), state.T_WS, sb, error,&statistics);
                const bool logAttempt=++startupImuAttempts_==1 || startupImuAttempts_%10==0;
                if(logAttempt || imuAccepted)
                    LOG(INFO)<<"[Init][IMU] t_ns="<<frame.timestamp().toNSec()<<" accepted="<<imuAccepted
                        <<" samples="<<statistics.samples<<" duration_s="<<statistics.duration
                        <<" accel_std_mps2="<<statistics.accelStd<<" gyro_std_radps="<<statistics.gyroStd
                        <<" mean_omega_radps="<<statistics.meanAngularSpeed<<" gravity_norm_error_mps2="<<statistics.gravityError
                        <<" required_duration_s="<<::cgmli::ceres::ImuStationarityOptions().minimumDuration
                        <<" subwindows="<<statistics.subwindows
                        <<" subwindow_accel_mean_difference_mps2="<<statistics.maxSubwindowAccelMeanDifference
                        <<" subwindow_gyro_mean_difference_radps="<<statistics.maxSubwindowGyroMeanDifference
                        <<" reason="<<(imuAccepted?"IMU statistics passed":error);
                if (!imuAccepted)
                {
                    setError(error);
                    return false;
                }
                LOG(INFO) << "IMU initialize with bg: " << sb[3] << " " << sb[4] << " " << sb[5] << " ba: "
                    << sb[6] << " " << sb[7] << " " << sb[8];
            }
            else {
                const kinematics::Transformation T_WC(Eigen::Vector3d::Zero(), Eigen::Quaterniond(-std::sqrt(0.5), std::sqrt(0.5), 0, 0));
                state.T_WS = T_WC * parameters_.nCameraSystem.T_SC(0)->inverse();
            }
            state.v_W = sb.head<3>(); state.b_g = sb.segment<3>(3); state.b_a = sb.tail<3>();
        }
        else {
            state.T_WS = latestLocal_.T_WS; SpeedAndBias sb; sb << latestLocal_.v_W, latestLocal_.b_g, latestLocal_.b_a;
            state.gravityDirection=latestLocal_.gravityDirection;
            if (parameters_.imu.use) {
                std::string reason;
                if (!factor::validImuInterval(imuBuffer_,latestLocal_.timestamp,frame.timestamp(),reason,parameters_.imu.max_sample_gap)) {
                    setFatalError(reason+"; stop and initialize a new VIO segment"); return false;
                }
                const bool propagated=frontend_ && !parameters_.imu.estimate_gravity_direction
                    ?frontend_->propagation(imuBuffer_,parameters_.imu,state.T_WS,sb,latestLocal_.timestamp,frame.timestamp(),nullptr,nullptr)
                    :factor::propagateImu(imuBuffer_,parameters_.imu,state.T_WS,sb,latestLocal_.timestamp,frame.timestamp(),nullptr,nullptr,state.gravityDirection);
                if (!propagated) {
                    setError("IMU propagation failed"); return false;
                }
            }
            else if (previousLocal_.id.isInitialised()) {
                const double dt = (frame.timestamp() - latestLocal_.timestamp).toSec(), oldDt = (latestLocal_.timestamp - previousLocal_.timestamp).toSec();
                const Eigen::Vector3d angular = backend::logSO3(latestLocal_.T_WS.q() * previousLocal_.T_WS.q().conjugate()) / oldDt;
                const Eigen::Vector3d velocity = (latestLocal_.T_WS.r() - previousLocal_.T_WS.r()) / oldDt;
                state.T_WS.set(latestLocal_.T_WS.r() + dt * velocity, backend::expSO3(angular * dt) * latestLocal_.T_WS.q());
                state.omega_S = state.T_WS.C().transpose() * angular; sb.head<3>() = velocity;
            }
            state.v_W = sb.head<3>(); state.b_g = sb.segment<3>(3); state.b_a = sb.tail<3>();
        }
        if (parameters_.imu.use) state.omega_S = factor::gyroAt(imuBuffer_, frame.timestamp()) - state.b_g;
        return state.T_WS.T().allFinite() && state.v_W.allFinite() && state.b_g.allFinite() && state.b_a.allFinite();
    }
    // 在每个相机独立提取器上生成关键点、描述子与反投影缓存。
    // 描述子使用重力对齐后的相机姿态；不修改真实估计世界系，也不把该旋转写回位姿。
    void ThreadedSlam::extract(const MultiFramePtr& frame, const State& state) {
        const auto started=std::chrono::steady_clock::now();
        // This cache belongs to the control thread. In particular, do not fetch
        // a newer calibration from the running writer with an older pose seed.
        const auto snapshot = extractionSnapshot_;
        const auto live = snapshot ? pipeline::cameraExtrinsics(*snapshot, parameters_.nCameraSystem, parameters_.imu.T_BS) : AlignedVector<kinematics::Transformation>();
        std::vector<std::exception_ptr> errors(frame->numFrames());
        const auto run = [&](size_t c) { try {
            const auto extrinsic = snapshot ? live.at(c) : *parameters_.nCameraSystem.T_SC(c);
            auto cameraPose=state.T_WS*extrinsic;
            if(parameters_.imu.estimate_gravity_direction){
                // ORB's gravity convention is world +Z. Its feature-only pose
                // must use the same accepted gravity direction as the dynamics.
                const auto rotation=backend::gravityAlignedRotation(state.gravityDirection);
                cameraPose.set(rotation*cameraPose.r(),Eigen::Quaterniond(rotation)*cameraPose.q());
            }
            frontend_->detectAndDescribe(c, frame, cameraPose, nullptr);
        }
        catch (...) { errors[c] = std::current_exception(); } };
        std::vector<JoinedTask<void>> workers;
        for(size_t c=1;c<frame->numFrames();++c) {
            if(parameters_.frontend.parallelise_detection) {
                try { workers.push_back(features_.submit([&,c]{run(c);})); continue; }
                catch(const std::system_error&) {} // fall back if thread creation failed
            }
            run(c);
        }
        run(0);
        for(auto& task:workers) task.get();
        for(const auto& e:errors) if(e) std::rethrow_exception(e);
        if (parameters_.output.display_matches && visualizationOutput_ && visualizationOutput_->wantsFeatureDebug())
            try { cacheFeatureDebug(frame); }
        catch (const std::exception& e) { LOG(WARNING) << "[Debug] Feature snapshot skipped: " << e.what(); }
        const double extractionMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        if(VLOG_IS_ON(1) || extractionMs>200 || frame->id()%30==0)
            LOG(INFO)<<"[Timing][ExtractWall] frame="<<frame->id()<<" cameras="<<frame->numFrames()
                <<" keypoints="<<frame->numKeypoints()<<" wall_ms="<<extractionMs;
        if (VLOG_IS_ON(1)) {
            std::ostringstream counts;
            for (size_t c=0; c<frame->numFrames(); ++c) counts << (c?",":"") << c << ':' << frame->numKeypoints(c);
            VLOG(1) << "[ORB] frame=" << frame->id() << " t_ns=" << frame->timestamp().toNSec()
                << " keypoints=" << frame->numKeypoints() << " per_camera={" << counts.str() << "} elapsed_ms="
                << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        }
    }
    void ThreadedSlam::cacheFeatureDebug(const MultiFramePtr& frame) {
        auto captured=ViVisualizer::captureFeatures(*frame);
        featureDebugFrames_[frame->id()]=std::move(captured);
        std::set<uint64_t> retained{frame->id()};
        if (extractionSnapshot_) for (const auto& state:extractionSnapshot_->states) retained.insert(state.id.value());
        if (pendingFrame_) retained.insert(pendingFrame_->id());
        for (auto it=featureDebugFrames_.begin();it!=featureDebugFrames_.end();)
            if (!retained.count(it->first)) it=featureDebugFrames_.erase(it); else ++it;
    }
    void ThreadedSlam::prepareFeatureDebug(const MultiFramePtr& frame,const FrontendAssociationReport& report) {
        pendingFeatureDebug_.reset();
        const auto current=featureDebugFrames_.find(frame->id()); if (current==featureDebugFrames_.end()) return;
        auto debug=std::make_shared<ViVisualizer::FeatureDebugData>(); debug->current=current->second;
        debug->committed=report.committed; debug->visualConsensus=report.trackingAccepted; debug->inliers=report.inliers;
        debug->matches=report.debugMatches;
        for (const auto& match:debug->matches) if (match.first.frameId!=frame->id()) {
            const auto source=featureDebugFrames_.find(match.first.frameId);
            if (source!=featureDebugFrames_.end()) debug->sources.emplace(source->first,source->second);
        }
        pendingFeatureDebug_=debug;
        // Frontend diagnostics are visible even if the following solve is rejected.
        // They are explicitly labelled as staged associations, before backend acceptance.
        auto data=std::make_shared<ViVisualizer::VisualizationData>(); data->featureDebug=std::move(debug);
        visualizationQueue_.PushNonBlockingDroppingIfFull(VisualizationJob{data,{},{}},2);
    }
    // 构造当前帧的私有候选估计器，插入图像/IMU并调用视觉前端，必要时加入 ZUPT/LiDAR。
    // 候选成功后交给联合后端；stagedCheckpoint_ 保留插入前恢复点，最终失败时使用，未接受前不能发布。
    bool ThreadedSlam::stage(const MultiFramePtr& frame, const State& sensor) {
        const auto state = pipeline::bodyPrediction(sensor, parameters_.imu.T_BS);
        const auto candidateStarted=std::chrono::steady_clock::now();
        pendingPrefetched_=false;
        auto candidate=[&]() -> ViSlamBackend {
            if(nextCandidate_.valid()) {
                try {
                    auto next=nextCandidate_.get();
                    if(next.snapshot()==estimator_.snapshot()) {
                        pendingPrefetched_=true;
                        return next;
                    }
                } catch(const std::exception&) {} // staging can still copy inline
            }
            return estimator_;
        }();
        pendingCandidateMs_=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-candidateStarted).count();
        std::string error;
        const bool visualMode=usesVision(parameters_.mode);
        const bool first = candidate.numFrames() == 0;
        const auto previous = first ? std::optional<backend::StateEstimate>() : candidate.window().estimate(candidate.currentStateId());
        backend::FactorId currentImu=0;
        const auto insertPrediction=[&]() {
            if (!(visualMode?candidate.addStates(*frame,state,imuBuffer_,error):candidate.addState(state,error))) {
                setError(error); return false;
            }
            if(previous && parameters_.imu.use) {
                const auto added=candidate.addFactor(factor::makeBodyImuRecord(imuBuffer_,parameters_.imu,*previous,state));
                if(!added.accepted()) { setError(added.message); return false; }
                currentImu=added.id;
            }
            return true;
        };
        if(!insertPrediction()) return false;
        const bool sampleImu=VLOG_IS_ON(1) || frame->id()%30==0;
        const auto imuNis=[&]() {
            if(!currentImu || !sampleImu) return -1.0;
            const auto& graph=candidate.window().graph(); const auto& f=graph.factors.at(currentImu);
            std::vector<const double*> x; for(auto key:f.keys) x.push_back(graph.blocks.at(key).value.data());
            Eigen::Matrix<double,15,1> r;
            return f.cost->Evaluate(x.data(),r.data(),nullptr) && r.allFinite()?r.squaredNorm():-1.0;
        };
        const double predictedImuNis=imuNis();
        // 第一状态没有上一条 IMU 边可固定参考，因此添加初始 pose/speed/bias 先验和启用的标定先验。
        // 这里矩阵按因子接口解释为平方根信息，不能把数值直接当作协方差或信息矩阵。
        if (first) {
            const auto& graph = candidate.window().graph();
            const auto submit = [&](backend::FactorRecord prior) { const auto result = candidate.addFactor(std::move(prior)); if (!result.accepted()) throw Exception(result.message); };
            Eigen::Matrix<double, 6, 6> poseInformation = Eigen::Matrix<double, 6, 6>::Identity() * 1e4;
            if (parameters_.imu.use) { poseInformation(3, 3) = 20; poseInformation(4, 4) = 20; }
            submit(backend::makeParameterPrior(graph.blocks.at(backend::BlockKey::pose(state.id)), poseInformation));
            if (parameters_.imu.use) {
                Eigen::Matrix<double, 9, 9> S = Eigen::Matrix<double, 9, 9>::Zero(); S.diagonal().head<3>().setConstant(20);
                S.diagonal().segment<3>(3).setConstant(1 / parameters_.imu.sigma_bg); S.diagonal().tail<3>().setConstant(1 / parameters_.imu.sigma_ba);
                submit(backend::makeParameterPrior(graph.blocks.at(backend::BlockKey::speedBias(state.id)), S));
            }
            if (parameters_.camera.online_calibration.do_extrinsics) {
                Eigen::Matrix<double, 6, 6> S = Eigen::Matrix<double, 6, 6>::Identity();
                const auto& calibration = parameters_.camera.online_calibration;
                const auto& rig = graph.blocks.at({backend::BlockKind::CameraExtrinsic, 0});
                S.topLeftCorner<3, 3>() /= calibration.sigma_r;
                S.topRightCorner<3, 3>() = -backend::skew(backend::blockPose(rig).r()) / calibration.sigma_r;
                S.bottomRightCorner<3, 3>() /= calibration.sigma_alpha;
                submit(backend::makeParameterPrior(rig, S, backend::FactorKind::Calibration));
            }
            if (parameters_.camera.online_calibration.estimate_td_camera) {
                Eigen::Matrix<double, 1, 1> S;
                S(0, 0) = 1 / parameters_.camera.online_calibration.sigma_td_camera_s;
                submit(backend::makeParameterPrior(graph.blocks.at({backend::BlockKind::CameraTimeOffset, 0}),
                    S, backend::FactorKind::Calibration));
            }
            if(lidarMap_)
            {
                const auto& cfg=parameters_.lidar->online_calibration;
                if(cfg.do_extrinsics) {
                    const auto& rig=graph.blocks.at({backend::BlockKind::LidarExtrinsic,0});
                    Eigen::Matrix<double,6,6> S=Eigen::Matrix<double,6,6>::Identity();
                    S.topLeftCorner<3,3>()/=cfg.sigma_translation_m;
                    S.topRightCorner<3,3>()=-backend::skew(backend::blockPose(rig).r())/cfg.sigma_translation_m;
                    S.bottomRightCorner<3,3>()/=cfg.sigma_rotation_rad;
                    submit(backend::makeParameterPrior(rig,S,backend::FactorKind::Calibration));
                }
                if(cfg.estimate_td_lidar) {
                    Eigen::Matrix<double,1,1> S;
                    S(0,0)=1/cfg.sigma_td_lidar_s;
                    submit(backend::makeParameterPrior(graph.blocks.at({backend::BlockKind::LidarTimeOffset,0}),
                        S,backend::FactorKind::Calibration));
                }
            }
        }
        const bool frontendWasInitialized=frontend_&&frontend_->isInitialized();
        bool keyframe = false;
        // 前端在候选图中处理成熟地图、种子和双目，不直接发布；返回值首先表示关联事务能否完成。
        // 是否 trackingAccepted 还需读取 lastAssociationReport，不能仅凭 associated 判断几何强度。
        // Virtual scans end at this image and are anchored strictly in the
        // preceding accepted window. Visual ingestion can only reseed the new
        // epoch, so the two read/write sets are disjoint until factor insertion.
        // estimator_ stays untouched until the whole stage succeeds. The first
        // frame also creates priors, so retain its standalone transaction.
        const bool disposable=visualMode && previous.has_value();
        candidate.disposableFrontend_=disposable;
        const auto associate=[&]() {
            return visualMode && frontend_->dataAssociationAndInitialization(candidate,parameters_,frame,false,&keyframe);
        };
        JoinedTask<bool> associationTask;
        if(lidarMap_ && visualMode && previous) {
            try { associationTask=features_.submit(associate); }
            catch(const std::system_error&) {} // Serial fallback on thread exhaustion.
        }
        const bool prepared=!lidarMap_ || prepareLidar(previous,sensor);
        const bool associated=associationTask.valid()?associationTask.get():associate();
        candidate.disposableFrontend_=false;
        if(!prepared) {
            if(frontend_)frontend_->resetTrackingState(frontendWasInitialized);
            return false;
        }
        // A rejected batch may already have changed tracks and factors. Never
        // inspect or reuse that candidate, even for diagnostics or IMU recovery.
        if(disposable && !associated) {
            candidate=estimator_;
            if(!insertPrediction()) return false;
        }
        pendingAssociation_ = visualMode?frontend_->lastAssociationReport():FrontendAssociationReport{};
        if(currentImu && sampleImu) {
            const auto seeded=candidate.window().estimate(state.id);
            LOG(INFO)<<"[ImuSeed] frame="<<frame->id()<<" factor="<<currentImu
                <<" prediction_nis="<<predictedImuNis<<" after_visual_nis="<<imuNis()
                <<" pose_shift_m="<<(seeded->T_WB.r()-state.T_WB.r()).norm()
                <<" rotation_shift_rad="<<backend::logSO3(seeded->T_WB.q()*state.T_WB.q().conjugate()).norm()
                <<" velocity_shift_mps="<<(seeded->speedBias.head<3>()-state.speedBias.head<3>()).norm();
        }
        if (parameters_.output.display_matches && visualizationOutput_ && visualizationOutput_->wantsFeatureDebug())
            try { prepareFeatureDebug(frame,pendingAssociation_); }
        catch (const std::exception& e) { LOG(WARNING) << "[Debug] Match snapshot skipped: " << e.what(); }
        // 关联事务失败时，有 IMU 才允许把当前帧作为视觉 Invalid 的惯性候选继续送后端。
        // 视觉-only 情况缺少独立约束，必须拒绝，不能发布运动预测伪装定位。
        if (!associated) {
            LOG_IF(WARNING,visualMode)<<"[VIO] Visual ingestion failed; frame="<<frame->id()
                <<" imu_only="<<parameters_.imu.use<<" reason="<<pendingAssociation_.message;
            if (!parameters_.imu.use) { setError(pendingAssociation_.message); return false; }
            if (!candidate.setHealth(state.id, backend::SensorHealth::Invalid, backend::SensorHealth::Invalid)
                || !candidate.setKeyframe(state.id, false)) {
                setError("Failed to stage an IMU-only state"); return false;
            }
        }
        if (!first && !parameters_.imu.use && !pendingAssociation_.trackingAccepted) {
            frontend_->resetTrackingState(frontendWasInitialized);
            setError("Visual-only pose rejected; frame dropped without publishing prediction"); return false;
        }
        if(lidarMap_ && !stageLidar(candidate)) {
            if(frontend_)frontend_->resetTrackingState(frontendWasInitialized);
            return false;
        }
        // 运行时零速因子也属于本轮候选图；静止检测失败只是不加 ZUPT，不代表整个估计事务失败。
        if(pipeline::runtimeZuptActive(parameters_)) {
            std::optional<pipeline::RuntimeVisualFrame> visual;
            if(visualMode&&parameters_.imu.zupt.require_visual_confirmation) {
                const auto raw=candidate.associationFrame(state.id);
                if(raw)visual=pipeline::captureRuntimeVisualFrame(*raw);
            }
            const auto stationary=pipeline::detectRuntimeStationarity(imuBuffer_,parameters_.imu,state.timestamp,
                visual?&*visual:nullptr,stationaryVisualHistory_);
            backend::FactorId zupt=0,gyroObservation=0;
            if(stationary.stationary) {
                const auto added=candidate.addFactor(backend::makeVelocityZupt(state.id,
                    Eigen::Matrix3d::Identity()/parameters_.imu.zupt.velocity_sigma_mps));
                if(!added.accepted()) {
                    if(frontend_)frontend_->resetTrackingState(frontendWasInitialized);
                    setError("Cannot stage runtime ZUPT: "+added.message);return false;
                }
                zupt=added.id;
                // Keep bias supervision separate from velocity. Neither a bad
                // gyro innovation nor rejection of this factor removes ZUPT.
                if(parameters_.mode==SlamMode::Lvio && previous &&
                    sensor.v_W.norm()<=3*parameters_.imu.zupt.velocity_sigma_mps) {
                    const auto observation=pipeline::stationaryGyroBias(imuBuffer_,parameters_.imu,stationary,
                        previous->timestamp,state.timestamp,sensor.b_g);
                    if(observation) {
                        auto ref=candidate.window().graph().blocks.at(backend::BlockKey::speedBias(state.id));
                        ref.value.segment<3>(3)=observation->mean;
                        Eigen::Matrix<double,3,9> S=Eigen::Matrix<double,3,9>::Zero();
                        S.middleCols<3>(3).diagonal().setConstant(1./observation->sigma);
                        auto factor=backend::makeParameterPrior(ref,S);
                        factor.epochs={state.id};
                        factor.nisThreshold=11.344866730144373;
                        factor.loss=std::make_shared<::ceres::HuberLoss>(1.5);
                        const auto bias=candidate.addFactor(std::move(factor));
                        if(!bias.accepted()) {
                            if(frontend_)frontend_->resetTrackingState(frontendWasInitialized);
                            setError("Cannot stage stationary gyro factor: "+bias.message);return false;
                        }
                        gyroObservation=bias.id;
                    }
                }
            }
            if(stationary.stationary||state.id.value()%10==0||VLOG_IS_ON(1))
                LOG(INFO)<<"[ZUPT] frame="<<state.id.value()<<" t_ns="<<state.timestamp.toNSec()
                    <<" stationary="<<stationary.stationary<<" factor="<<zupt<<" gyro_factor="<<gyroObservation<<" reason="<<stationary.reason
                    <<" imu_duration_s="<<stationary.imu.duration<<" accel_std_mps2="<<stationary.imu.accelStd
                    <<" gyro_std_radps="<<stationary.imu.gyroStd<<" mean_omega_radps="<<stationary.imu.meanAngularSpeed
                    <<" visual_baseline_s="<<stationary.visualBaseline<<" common_tracks="<<stationary.commonTracks
                    <<" supporting_tracks="<<stationary.supportingTracks<<" supporting_cameras="<<stationary.supportingCameras
                    <<" visual_median_px="<<stationary.visualMedianPixels
                    <<" speed_before_mps="<<candidate.window().estimate(state.id)->speedBias.head<3>().norm();
        }
        frontendWasInitialized_=frontendWasInitialized;
        // 写权限交接前保存插入前完整旧估计器，供最终失败回滚。求解/标定重试则依赖后端
        // 的求解前检查点，保留已经 stage 的当前帧，不能直接替换成这个插入前窗口。
        stagedCheckpoint_.emplace(std::move(estimator_));
        estimator_ = std::move(candidate); pendingFrame_ = frame; pendingImu_ = imuBuffer_; staged_ = true;
        optimizationAttempts_=0; pendingPrediction_=state;
        pendingBudget_.conditionOnHistory=false;
        pendingCalibrationRetry_.reset();
        pendingPredictionSeconds_=previous?(state.timestamp-previous->timestamp).toSec():0;
        std::set<LandmarkId> visual;
        for (const auto& item:estimator_.window().graph().factors) {
            const auto& factor=item.second;
            if (factor.kind==backend::FactorKind::Visual && factor.sensorEpoch==state.id && factor.lifecycle==backend::FactorLifecycle::Active)
                for (auto key:factor.keys) if(key.kind==backend::BlockKind::Landmark) visual.insert(LandmarkId(key.id));
        }
        pendingVisualLandmarks_=visual.size();
        imuByFrame_[state.id] = pendingImu_; gyroByFrame_[state.id] = parameters_.imu.use ? factor::gyroAt(pendingImu_, frame->timestamp()) : sensor.omega_S + sensor.b_g;
        return true;
    }

    // 在当前候选窗口上构建虚拟扫描与点面因子。
    // 观测使用所绑定锚状态和真实点时间；地图是关联参考，只有后验验收后才允许更新地图。
    bool ThreadedSlam::prepareLidar(const std::optional<backend::StateEstimate>& previous,const State& next) {
        // The next visual association is already running. Never query a stale
        // map, even if this packet contains no LiDAR observations.
        if(!finishLidarCommit()) return false;
        stagedLidar_.clear();
        const auto calibration=parameters_.lidar->online_calibration.enabled()?std::optional<lidar::Calibration>(lidarCalibration()):std::nullopt;
        if(previous && scheduledLidarAnchor_!=previous->id) {
            lidarIntervals_.push_back({previous->id,previous->timestamp,next.timestamp,imuBuffer_,std::nullopt});
            scheduledLidarAnchor_=previous->id;
        }
        for(auto it=lidarIntervals_.begin();it!=lidarIntervals_.end();) {
            const auto estimate=estimator_.window().estimate(it->id);
            if(!estimate) {
                ++lidarExpired_;
                LOG(INFO)<<"[LiDAR][Admission] anchor="<<it->id.value()<<" status=anchor_retired";
                it=lidarIntervals_.erase(it);
                continue;
            }
            if(!it->prepared) {
                lidar::FrameStatus status;
                const bool expire=lidarIntervals_.size()>4 || stopping_;
                auto points=lidarFrontend_->take(it->begin,it->end,expire,status);
                if(!points) break;
                const auto rawCount=points->size();
                const auto started=std::chrono::steady_clock::now();
                if(status==lidar::FrameStatus::Deskewed) {
                    const auto sensor=pipeline::sensorState(*estimate,parameters_.imu.T_BS,it->imu,Eigen::Vector3d::Zero());
                    const lidar::Anchor anchor{it->id.value(),it->begin,sensor.T_WS,sensor.v_W,sensor.b_g,sensor.b_a,sensor.gravityDirection};
                    const auto offset=std::llround(parameters_.lidar->td_lidar_s*1e9);
                    try {
                        it->prepared=lidarMap_->prepare({anchor,it->end,offset,std::move(*points)},it->imu,*estimate,
                            calibration?&*calibration:nullptr,captureLidarDebug_,parameters_.mode==SlamMode::Lvio);
                    } catch(const std::exception& e) {
                        setFatalError(std::string("LiDAR map preparation failed: ")+e.what());
                        return false;
                    }
                    if(!it->prepared) status=lidar::FrameStatus::MissingImu;
                }
                LOG(INFO)<<"[LiDAR][Admission] frame="<<next.id.value()<<" anchor="<<it->id.value()
                    <<" status="<<lidar::statusName(status)<<" raw="<<rawCount
                    <<" matches="<<(it->prepared?it->prepared->matches.size():0)
                    <<" rank="<<(it->prepared?it->prepared->rank:0)
                    <<" bootstrap="<<(it->prepared && it->prepared->bootstrap)
                    <<" prepare_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                if(!it->prepared) { ++lidarExpired_; it=lidarIntervals_.erase(it); continue; }
            }
            ++it;
        }
        return true;
    }

    bool ThreadedSlam::stageLidar(ViSlamBackend& candidate) {
        using backend::SensorHealth;
        // pendingFrame_ is installed only after this transaction succeeds.
        const auto current=candidate.window().estimate(candidate.currentStateId());
        for(auto it=lidarIntervals_.begin();it!=lidarIntervals_.end() && it->prepared;++it) {
            const auto estimate=candidate.window().estimate(it->id);
            if(!estimate) return false;
            const auto& prepared=*it->prepared;
            it->factorIds.clear();
            it->factorIds.reserve(prepared.matches.size());
            if(!prepared.matches.empty()) {
                const bool weak=parameters_.mode==SlamMode::Lvio && prepared.translation.weak();
                const auto health=prepared.rank==6 && !weak?SensorHealth::Valid:SensorHealth::Degraded;
                const auto& vision=pendingAssociation_;
                const bool sameInterval=current && it->end==current->timestamp;
                const double confidence=weak && sameInterval ?
                    vision.translationConfidence(prepared.translation.axis):0.;
                if(weak && (it->id.value()%30==0 || VLOG_IS_ON(1)))
                    LOG(INFO)<<"[LiDAR][Directional] anchor="<<it->id.value()<<" lambda_ratio="<<prepared.translation.ratio
                        <<" weak_axis_W="<<prepared.translation.axis.transpose()<<" vision_confidence="<<confidence;
                if(!candidate.setHealth(it->id,estimate->visual,health)) return false;
                // LiDAR can retain a mapping anchor when vision is absent or invalid.
                if(estimate->visual==SensorHealth::Invalid && lidarMap_->hasMappingSupport(prepared)
                    && !candidate.setKeyframe(it->id,true)) return false;
                auto loss=std::make_shared<::ceres::HuberLoss>(1.5);
                if(weak && parameters_.imu.use) {
                    it->wall=lidar::fitPipeWall(prepared);
                    auto last=pendingLidarMap_.lower_bound(it->id);
                    if(it->wall.radius>0 && last!=pendingLidarMap_.begin() && --last!=pendingLidarMap_.begin()) {
                        const auto older=std::prev(last);
                        const auto b=candidate.window().estimate(last->first);
                        const auto a=candidate.window().estimate(older->first);
                        if(a && b) {
                            const auto rows=lidar::pipeVelocityRows(prepared,it->wall,*estimate,
                                last->second,*b,older->second,*a,parameters_.imu.zupt.velocity_sigma_mps);
                            if(rows) {
                                auto target=candidate.window().graph().blocks.at(backend::BlockKey::speedBias(it->id));
                                target.value.head<3>().setZero();
                                Eigen::Matrix<double,2,9> S=Eigen::Matrix<double,2,9>::Zero();
                                S.leftCols<3>()=*rows;
                                auto motion=backend::makeParameterPrior(target,S);
                                motion.epochs={it->id};
                                motion.loss=loss;
                                motion.nisThreshold=9.210340371976184; // chi-square(2), 99%
                                // Do not count motion assumptions towards map rank or sensor health.
                                const auto added=candidate.addFactor(std::move(motion));
                                if(!added.accepted()) { setError(added.message); return false; }
                                VLOG(1)<<"[LiDAR][Pipe] anchor="<<it->id.value()<<" radius="<<it->wall.radius;
                            }
                        }
                    }
                }
                for(const auto& match:prepared.matches) {
                    backend::FactorRecord factor;
                    factor.kind=backend::FactorKind::Lidar; factor.sensorEpoch=it->id;
                    factor.keys={backend::BlockKey::pose(it->id),backend::BlockKey::speedBias(it->id)};
                    if(match.calibrationMotion) {
                        factor.keys.push_back({backend::BlockKind::LidarExtrinsic,0});
                        factor.keys.push_back({backend::BlockKind::LidarTimeOffset,0});
                    }
                    if(match.estimateGravity) factor.keys.push_back(backend::BlockKey::gravityDirection());
                    factor.cost=lidar::pointPlaneCost(match); factor.loss=loss;
                    const double scale=prepared.translation.huberScale(match.normal,confidence);
                    if(scale<1.5) factor.loss=std::make_shared<::ceres::HuberLoss>(scale);
                    factor.nisThreshold=parameters_.lidar->nis_threshold;
                    const auto added=candidate.addFactor(std::move(factor));
                    if(!added.accepted()) { setError(added.message); return false; }
                    it->factorIds.push_back(added.id);
                }
            }
            stagedLidar_.push_back(it->id);
        }
        return true;
    }

    // 根据成功联合优化结果重新检查 LiDAR 匹配并更新地图/锚状态。
    // 这一步跟在数值验收之后，避免失败预测污染后续扫描使用的局部地图。
    void ThreadedSlam::commitLidar(const backend::StepReport& step) {
        if(!lidarMap_) return;
        const auto calibration=parameters_.lidar->online_calibration.enabled()?std::optional<lidar::Calibration>(lidarCalibration()):std::nullopt;
        const auto* live=calibration?&*calibration:nullptr;
        if(!step.accepted) return;
        const std::set<backend::FactorId> preRejected(step.solve.lidarPreRejected.begin(),step.solve.lidarPreRejected.end());
        const std::set<backend::FactorId> postRejected(step.solve.lidarPostRejected.begin(),step.solve.lidarPostRejected.end());
        const auto removeRejected=[&](lidar::PendingMapCommit& p) {
            if(preRejected.empty() && postRejected.empty()) return;
            size_t kept=0;
            for(size_t i=0;i<p.factorIds.size();++i) {
                const auto id=p.factorIds[i];
                if(preRejected.count(id) || postRejected.count(id)) continue;
                if(kept!=i) {
                    p.factorIds[kept]=id;
                    p.informationRows[kept]=p.informationRows[i];
                }
                ++kept;
            }
            if(kept==p.factorIds.size()) return;
            p.factorIds.resize(kept);
            p.informationRows.resize(kept);
            p.survivors=size_t(std::count_if(p.informationRows.begin(),p.informationRows.end(),[](const auto& row) {return row.squaredNorm()>0;}));
            Eigen::Matrix<double,6,6> information=Eigen::Matrix<double,6,6>::Zero();
            for(const auto& row:p.informationRows) information.noalias()+=row*row.transpose();
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eigen(information,Eigen::EigenvaluesOnly);
            p.translation=lidar::translationSupport(information.topLeftCorner<3,3>());
            p.rank=eigen.info()==Eigen::Success?size_t((eigen.eigenvalues().array()>std::max(1.0,eigen.eigenvalues().maxCoeff()*1e-5)).count()):0;
            if(!p.bootstrap&&p.rank!=6) p.qualityPassed=false;
            if(!p.bootstrap && (p.survivors<16||p.survivors*4<p.admitted*3)) p.qualityPassed=false;
        };
        for(auto& pending:pendingLidarMap_) removeRejected(pending.second);
        lidarMatchesThisStep_=0; lidarRankThisStep_=0; lidarSupportedThisStep_=false;
        if(captureLidarDebug_) lidarViewThisStep_=std::make_shared<ViVisualizer::LidarDebugData>();
        for(auto it=lidarIntervals_.begin();it!=lidarIntervals_.end();) {
            if(std::find(stagedLidar_.begin(),stagedLidar_.end(),it->id)==stagedLidar_.end()) { ++it; continue; }
            auto& update=*it->prepared;
            const auto active=estimator_.window().estimate(it->id);
            const auto* final=active?&*active:step.retiredState && step.retiredState->id==it->id?&*step.retiredState:nullptr;
            if(lidarViewThisStep_ && update.debug) {
                auto& view=*lidarViewThisStep_;
                using Status=ViVisualizer::LidarDebugData::MatchStatus;
                using SolveUse=ViVisualizer::LidarDebugData::SolveUse;
                view.anchor=it->id.value();
                view.anchorTime=it->begin;
                std::optional<lidar::Anchor> optimized;
                if(final) {
                    const auto sensor=pipeline::sensorState(*final,parameters_.imu.T_BS,it->imu,Eigen::Vector3d::Zero());
                    optimized.emplace(lidar::Anchor{it->id.value(),it->begin,sensor.T_WS,sensor.v_W,sensor.b_g,sensor.b_a,sensor.gravityDirection});
                }
                view.scan=lidarMap_->displayScan(update,it->imu,optimized?&*optimized:nullptr,live);
                view.origin=update.debug->origin;
                view.rank=update.rank;
                view.nisThreshold=parameters_.lidar->nis_threshold;
                view.matches.clear();
                view.matches.reserve(update.debug->associations.size());
                for(const auto& source:update.debug->associations) {
                    ViVisualizer::LidarDebugData::Match match;
                    match.source=source.point;
                    match.center=source.center;
                    match.normal=source.normal;
                    match.voxel=source.voxel;
                    match.support=source.support;
                    match.admissionNis=source.admissionNis;
                    if(!source.matchIndex) match.status=Status::AdmissionRejected;
                    if(source.matchIndex && *source.matchIndex<it->factorIds.size()) {
                        const auto id=it->factorIds[*source.matchIndex];
                        if(preRejected.count(id)) match.solveUse=SolveUse::RejectedBeforeSolve;
                        else if(postRejected.count(id)) match.solveUse=SolveUse::RejectedDuringSolve;
                        else match.solveUse=SolveUse::Retained;
                    }
                    if(final && source.matchIndex && *source.matchIndex<update.matches.size()) {
                        const auto& factor=update.matches[*source.matchIndex];
                        match.optimizedSource=factor.worldPoint(final->T_WB,final->speedBias,live,&final->gravityDirection);
                        const double r=factor.invSigma*factor.normal.dot(*match.optimizedSource-factor.center);
                        match.finalNis=r*r;
                        match.status=*match.finalNis<=view.nisThreshold?Status::FinalPassed:Status::FinalRejected;
                    }
                    view.matches.push_back(std::move(match));
                }
                update.debug.reset();
            }
            if(final && (update.bootstrap || !update.matches.empty())) {
                // Share post-fit information rows with map admission. A rejected
                // factor cannot contribute to the rank or reset the watchdog.
                const bool mapping=update.bootstrap || lidarMap_->hasMappingSupport(update);
                auto pending=lidarMap_->pending(std::move(update),*final,live);
                pending.wall=it->wall;
                pending.factorIds=std::move(it->factorIds);
                removeRejected(pending);
                if(lidarViewThisStep_ && lidarViewThisStep_->anchor==it->id.value())
                    lidarViewThisStep_->rank=pending.rank;
                if(pending.survivors>=16) {
                    ++lidarFactorUpdates_;
                    lidarMatchesThisStep_+=pending.survivors;
                    lidarRankThisStep_=std::max(lidarRankThisStep_,pending.rank);
                    const bool directionalSupport=parameters_.mode!=SlamMode::Lvio || !pending.translation.weak();
                    if(pending.rank==6 && directionalSupport) {
                        lidarSupportedThisStep_=true;
                        if(!lastLidarSupport_ || it->end>*lastLidarSupport_) lastLidarSupport_=it->end;
                    }
                    // Weak full-rank scans can still extend the map with independent
                    // metric support. Keep the original post-NIS rank and mapping gates.
                    if(parameters_.mode==SlamMode::Lvio && pending.qualityPassed && step.snapshot &&
                       it->end==pendingFrame_->timestamp() && pendingAssociation_.metricPose &&
                       pendingAssociation_.trackingAccepted && pendingVisualLandmarks_>=10 &&
                       (!directionalSupport || final->lidar==backend::SensorHealth::Degraded))
                        pending.visualSupport=pendingAssociation_.translationConfidence(pending.translation.axis)>.05 &&
                            pipeline::trackingCoverage(*pendingFrame_,*step.snapshot)>=.01;
                }
                if(mapping) pendingLidarMap_.emplace(it->id,std::move(pending));
            }
            it=lidarIntervals_.erase(it);
        }
        if(!step.retiredState) return;
        const auto& retired=*step.retiredState;
        const auto found=pendingLidarMap_.find(retired.id);
        if(found==pendingLidarMap_.end()) return;
        const auto& update=found->second;
        const bool oldest=step.marginalization->policy==backend::MarginalizationPolicy::MARGIN_OLD;
        const bool independent=retired.lidar==backend::SensorHealth::Valid &&
            (parameters_.mode!=SlamMode::Lvio || !update.translation.weak());
        const bool supported=retired.keyframe && retired.lidar!=backend::SensorHealth::Invalid &&
            (independent || update.visualSupport) && update.qualityPassed;
        if(oldest && (supported || (update.bootstrap && !lidarMap_->ready()))) {
            if(parameters_.mode==SlamMode::Lvio && !update.bootstrap) {
                // Publish the last completed map with this scan. Only the worker
                // touches the live pool and its display cache until the next join.
                const bool display=bool(lidarViewThisStep_);
                const bool points=display && visualizationOutput_->wantsLidarPointClouds();
                const auto stamp=pendingFrame_->timestamp();
                if(display) {
                    lidarViewThisStep_->map=lidarMapView_;
                    lidarViewThisStep_->mapVoxelCount=lidarMap_->size();
                }
                // Only the accepted retired scan escapes this transaction. The
                // worker never borrows the estimator, the packet or its graph.
                auto owned=std::make_shared<lidar::PendingMapCommit>(std::move(found->second));
                const auto insert=[this,owned,retired,calibration,display,points,stamp] {
                    insertLidar(*owned,retired,calibration?&*calibration:nullptr);
                    if(display) {
                        try { refreshLidarMapView(stamp,points); }
                        catch(const std::exception& e) { LOG(WARNING)<<"[Debug] Map snapshot skipped: "<<e.what(); }
                    }
                };
                try { lidarCommit_=background_.submit(insert); }
                catch(const std::system_error&) { insert(); }
            } else insertLidar(update,retired,live);
        }
        pendingLidarMap_.erase(found);
    }

    bool ThreadedSlam::finishLidarCommit() {
        if(!lidarCommit_.valid()) return true;
        const auto started=std::chrono::steady_clock::now();
        try {
            lidarCommit_.get();
            const double waitMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            if(waitMs>20 || VLOG_IS_ON(1)) LOG(INFO)<<"[Timing][MapJoin] wait_ms="<<waitMs;
            return true;
        }
        catch(const std::exception& e) { setFatalError(std::string("LiDAR map insertion failed: ")+e.what()); }
        catch(...) { setFatalError("Unknown LiDAR map insertion failure"); }
        return false;
    }

    void ThreadedSlam::insertLidar(const lidar::PendingMapCommit& update,const backend::StateEstimate& retired,
                                   const lidar::Calibration* live) {
        const auto started=std::chrono::steady_clock::now();
        const auto changed=lidarMap_->commit(update,retired,live);
        if(update.bootstrap) {
            const auto& startup=lidarMap_->bootstrapStatistics();
            LOG(INFO)<<"[LiDAR][Bootstrap] anchor="<<retired.id.value()<<" duration_s="<<startup.duration
                <<" required_s="<<parameters_.lidar->bootstrap_static_duration_s<<" frames="<<startup.frames
                <<" full_points="<<startup.points<<" ready="<<lidarMap_->ready()<<" resets="<<startup.resets<<" reason="<<startup.reason;
        }
        lidarMapViewDirty_=true;
        if(changed) ++lidarMapCommits_;
        LOG(INFO)<<"[LiDAR][MapCommit] anchor="<<retired.id.value()<<" bootstrap="<<update.bootstrap<<" rank="<<update.rank
            <<" insert_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()
            <<" inserted_points="<<changed<<" map_voxels="<<lidarMap_->size()
            <<" pool_bytes="<<lidarMap_->statistics().poolBytes<<" peak_pool_bytes="<<lidarMap_->statistics().peakPoolBytes
            <<" pool_capacity="<<lidarMap_->statistics().capacity<<" pressure_events="<<lidarMap_->statistics().pressureEvents
            <<" skipped_groups="<<lidarMap_->statistics().skippedGroups<<" evicted_nodes="<<lidarMap_->statistics().evictedNodes
            <<" planes="<<lidarMap_->statistics().planes<<" split="<<lidarMap_->statistics().split
            <<" dropped="<<lidarMap_->statistics().dropped<<" backend="<<(lidarMap_->usesCuda()?"cuda_hash":"cpu_reference");
    }


    // initializeImu has already checked a fresh stationary interval. A low
    // IMU variance alone cannot distinguish rest from constant translation.
    bool ThreadedSlam::recoveryEvidence(const MultiFramePtr& frame) {
        if(!usesVision(parameters_.mode)) {
            // An accelerometer cannot distinguish rest from constant velocity.
            // Compare two raw scans before discarding the previous segment.
            auto previous=std::exchange(recoveryReference_,frame);
            if(!previous) return false;
            lidar::FrameStatus status{};
            auto scan=lidarFrontend_->take(previous->timestamp(),frame->timestamp(),true,status);
            if(!scan || status!=lidar::FrameStatus::Deskewed || scan->empty()) {
                recoveryScanTime_.reset(); recoveryScan_.clear();
                return false;
            }
            if(recoveryScanTime_ && (frame->timestamp()-*recoveryScanTime_).toSec()<parameters_.imu.zupt.duration_s)
                return false;
            const bool stationary=recoveryScanTime_ && lidar::stationaryScans(recoveryScan_,*scan);
            recoveryScanTime_=frame->timestamp();
            recoveryScan_=std::move(*scan);
            return stationary;
        }
        const auto& cfg=parameters_.imu.zupt;
        if(frame->numKeypoints()<size_t(cfg.minimum_visual_tracks)) {
            recoveryReference_.reset();
            return false;
        }
        if(!recoveryReference_) { recoveryReference_=frame; return false; }
        if((frame->timestamp()-recoveryReference_->timestamp()).toSec()<cfg.duration_s) return false;
        const auto reference=std::exchange(recoveryReference_,frame);
        size_t supported=0,active=0,common=0;
        cv::BFMatcher matcher(cv::NORM_HAMMING,true);
        for(size_t c=0;c<frame->numFrames();++c) {
            if(!parameters_.nCameraSystem.cameraType(c).isUsed) continue;
            ++active;
            if(frame->descriptors(c).empty() || reference->descriptors(c).empty()) continue;
            std::vector<cv::DMatch> pairs;
            matcher.match(reference->descriptors(c),frame->descriptors(c),pairs);
            size_t good=0,still=0;
            for(const auto& pair:pairs) {
                if(pair.distance>parameters_.frontend.orb_matching_threshold) continue;
                ++good;
                const auto shift=reference->keypoints(c).at(pair.queryIdx).pt-frame->keypoints(c).at(pair.trainIdx).pt;
                if(cv::norm(shift)<=cfg.maximum_pixel_motion) ++still;
            }
            if(good<size_t(cfg.minimum_tracks_per_camera)) continue;
            if(double(still)<cfg.minimum_static_fraction*good) return false;
            common+=good; ++supported;
        }
        return supported>=std::min<size_t>(2,active) && common>=size_t(cfg.minimum_visual_tracks);
    }

    void ThreadedSlam::resetSegment() {
        if(!finishLidarCommit()) throw Exception("LiDAR commit failed before segment reset");
        if(staged_ || optimizationTask_.valid()) throw Exception("Cannot restart an active solve");
        nextCandidate_={}; // join before replacing the source on recovery
        estimator_=ViSlamBackend(options_);
        configureRig();
        if(frontend_) {
            frontend_->clear();
            // The first recovered packet has already been extracted. Recreate
            // the rig's descriptor profile before validating that packet.
            frontend_->prepareOrb(parameters_.nCameraSystem,parameters_.frontend.parallelise_detection);
        }
        if(global_) global_=std::make_unique<backend::GlobalSlamGraph>(parameters_);
        vocabularyLoaded_=false;
        if(lidarMap_) {
            // Free the old CUDA pool before allocating its replacement. The
            // concurrent scan ring remains in place and is consumed by timestamp.
            lidarMap_.reset();
            lidarMap_=std::make_unique<lidar::LocalMap>(*parameters_.lidar,parameters_.imu,
                visualizationOutput_ && visualizationOutput_->wantsLidarPointClouds());
        }
        lastWindowTime_.reset();
        lidarMapView_.reset(); lidarMapViewTime_.reset(); lidarMapViewDirty_=false; lidarViewThisStep_.reset();
        lidarIntervals_.clear(); stagedLidar_.clear(); pendingLidarMap_.clear(); scheduledLidarAnchor_=StateId();
        lidarMatchesThisStep_=lidarRankThisStep_=0; lidarSupportedThisStep_=false;
        stationaryVisualHistory_.clear(); gyroByFrame_.clear(); imuByFrame_.clear();
        featureDebugFrames_.clear(); pendingFeatureDebug_.reset();
        rotationCalibrationUpdates_=timeCalibrationUpdates_=trackingCalibrationUpdates_=0;
        lidarRotationUpdates_=lidarTranslationUpdates_=lidarTimeUpdates_=0;
        pendingCalibrationRetry_.reset(); cameraCalibrationPhase_.clear(); lidarCalibrationPhase_.clear();
        latestTracking_=TrackingState{}; consecutiveLightweightFrames_=0;
        pendingAssociation_=FrontendAssociationReport();
        completedSegments_.emplace_back();
        completedSegments_.back().swap(outputHistory_);
        localHistory_.clear(); pointHistory_.clear();
        recoveryBootstrap_=true; recoveryReference_.reset(); lastMotionSupport_.reset();
        recoveryScanTime_.reset(); recoveryScan_.clear(); lastLidarSupport_.reset();
        ++segment_; setError({});
        LOG(INFO)<<"[Recovery] stationary restart segment="<<segment_<<" next_frame="<<preparedFrame_->id();
    }

    // 控制线程的推进状态机，不等同于一次完整同步优化。
    // 顺序为准备输入/IMU预测→提取可重叠→等待上一写事务→重预测→关联插入→启动异步求解。
    // 调用者应结合 hasPendingImages/hasPendingWork 排空工作，不能把一次 true 当成已发布一帧。
    bool ThreadedSlam::processFrame() {
        ComputeBudget::Lane control;
        if (shutdown_) return false;
        const auto processStarted=std::chrono::steady_clock::now();
        const auto milliseconds=[](const auto& start) { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(); };
        try {
            if (faulted_) {
                // A terminal input fault quarantines future images, but an older
                // valid worker must still be collected and its threads released.
                waitForOptimization();
                if (staged_) rollbackPendingFrame();
                return false;
            }
            // A failed solve owns the sole insertion slot until it succeeds or
            // the retry limit explicitly restores its pre-insertion checkpoint.
            // Keep any already extracted next frame separate while retrying it.
            if (staged_ && !optimizationTask_.valid()) {
                launchOptimization();
                return true;
            }

            // Bootstrap has no accepted pose/calibration cache yet. Only this
            // transition must finish the first solve before another prediction.
            if (!latestLocal_.id.isInitialised() && !waitForOptimization()) return false;

            if (!preparedFrame_)
            {
                EpochInput epoch;
                if (!epochQueue_.getCopyOfFront(&epoch))
                {
                    // EOF/drain must still collect the last completed estimate.
                    waitForOptimization();
                    return false;
                }
                const auto time = epoch.timestamp;
                if (latestLocal_.id.isInitialised() && time <= latestLocal_.timestamp) {
                    epochQueue_.PopFrontIf(&epoch, [&](const auto& p) {return p.timestamp == time; });
                    setError("Dropped non-increasing epoch timestamp");
                    return true;
                }
                if (parameters_.imu.use && imuBuffer_.empty())
                {
                    ImuMeasurement earliest;
                    if (imuQueue_.getCopyOfFront(&earliest) && earliest.timeStamp > before(time, overlap)) {
                        epochQueue_.PopFrontIf(&epoch, [&](const auto& p) {return p.timestamp == time; });
                        ++startupImageDrops_;
                        LOG_IF(WARNING, startupImageDrops_==1 || startupImageDrops_%30==0) << "[Init] Dropping image without IMU prehistory; image_t_ns="
                            << time.toNSec() << " first_imu_t_ns=" << earliest.timeStamp.toNSec() << " total_dropped=" << startupImageDrops_;
                        return true;
                    }
                }
                if (!collectImu(time)) {
                    ++imuCoverageWaits_;
                    VLOG_IF(1, imuCoverageWaits_==1 || imuCoverageWaits_%1000==0) << "[Input] Waiting for IMU coverage; image_t_ns=" << time.toNSec()
                        << " required_tail_ns=" << (time+Duration(overlap)).toNSec() << " buffered_samples=" << imuBuffer_.size();
                    // Let the producer supply the missing IMU tail while the
                    // preceding solve continues. Stop still collects its result
                    // when the final image cannot be covered at end of input.
                    if (stopping_) waitForOptimization();
                    return false;
                }
                if (!epochQueue_.PopFrontIf(&epoch, [&](const auto& p) {return p.timestamp == time; })) return true;

                if (nextId_ == std::numeric_limits<uint64_t>::max()) throw Exception("State IDs exhausted");
                auto frame = std::make_shared<MultiFrame>(parameters_.nCameraSystem, time, nextId_++);
                const auto& packet=epoch.cameras;
                for (size_t c = 0; c < packet.size(); ++c)
                {
                    frame->setImage(c, packet[c].measurement.image);
                    frame->setDepthImage(c, packet[c].measurement.depthImage);
                    if (packet[c].measurement.originalImageTimestamp)
                        frame->setImageTiming(c,*packet[c].measurement.originalImageTimestamp,packet[c].measurement.imageTimeOffsetNs);
                }
                if(recoveryStarted_ && !recoveryBootstrap_ && (time-*recoveryStarted_).toSec()>parameters_.estimator.reinitialization_timeout_s) {
                    setFatalError("Stationary reinitialization timed out without fresh motion support");
                    return false;
                }
                State prediction{};
                if (!predict(*frame, prediction))
                {
                    if (faulted_) return false;
                    recoveryReference_.reset(); recoveryScanTime_.reset(); recoveryScan_.clear();
                    // Startup can discard old stationary-test samples. Once a
                    // state exists, keep the IMU interval needed from that state.
                    if (!latestLocal_.id.isInitialised())
                        while (imuBuffer_.size() > 2 && imuBuffer_[1].timeStamp < before(time, factor::startupImuHistorySeconds(parameters_.imu))) imuBuffer_.pop_front();
                    return true;
                }
                // The backend may still be solving frame N-1. Extraction of N
                // touches only its own images, per-camera extractors and cached
                // accepted state/calibration, never mutable estimator contents.
                // 这里允许当前帧提取与上一帧联合优化重叠：提取只读已接受缓存，尚不访问关联图。
                if(usesVision(parameters_.mode)) extract(frame,prediction);
                preparedFrame_ = frame;
                preparedStarted_=processStarted;
                preparedPrediction_ = prediction;
                preparedFromState_ = latestLocal_.id;
            }

            // Writer ownership transfers here, after the expensive extraction.
            // On rejection keep preparedFrame_ and retry the preceding staged
            // packet next time, without re-extracting or duplicating association.
            const auto waitStarted=std::chrono::steady_clock::now();
            if (!waitForOptimization()) return false;
            const double waitMs=milliseconds(waitStarted);
            const auto frame = preparedFrame_;
            if (latestLocal_.id.isInitialised() && frame->timestamp() <= latestLocal_.timestamp) {
                preparedFrame_.reset();
                setError("Dropped non-increasing image timestamp after optimization");
                return true;
            }
            // Matching and IMU insertion use the newest accepted seed. The ORB
            // gravity direction remains the predicted direction used at extraction;
            // descriptor rows are not regenerated when a newer solve completes.
            // 等待后可能出现更新的接受状态，因此重新计算匹配初值；描述子不重新提取，
            // 其重力参考仍是提取时采用的预测，这是异步流水线的明确时序约定。
            if (preparedFromState_ != latestLocal_.id) {
                if (!predict(*frame, preparedPrediction_)) return false;
                preparedFromState_ = latestLocal_.id;
            }
            if(recoveryBootstrap_ && (frame->timestamp()-*recoveryStarted_).toSec()>parameters_.estimator.reinitialization_timeout_s) {
                preparedFrame_.reset();
                setFatalError("Stationary reinitialization timed out during geometric bootstrap");
                return false;
            }
            if(recoveryStarted_ && !recoveryBootstrap_) {
                try {
                    if(!recoveryEvidence(frame)) {
                        preparedFrame_.reset();
                        while(imuBuffer_.size()>2 && imuBuffer_[1].timeStamp<
                            before(frame->timestamp(),factor::startupImuHistorySeconds(parameters_.imu))) imuBuffer_.pop_front();
                        return true;
                    }
                    resetSegment();
                } catch(const std::exception& e) {
                    preparedFrame_.reset();
                    setFatalError(std::string("Stationary reinitialization failed: ")+e.what());
                    return false;
                }
            }
            if (!vocabularyLoaded_ && !vocabularyPath_.empty())
            {
                std::string error;
                if (global_ && !global_->loadVocabulary(vocabularyPath_, frame->descriptorProfile(0), error)) throw Exception(error);
                vocabularyLoaded_ = true;
            }
            // Bound both inertial coasting and consecutive rollbacks in sensor time.
            // Never bridge an unobserved gap by accepting an arbitrarily distant frame.
            const double limit=parameters_.estimator.max_unaided_seconds;
            if(parameters_.imu.use && limit>0) {
                if(!lastMotionSupport_) lastMotionSupport_=frame->timestamp();
                const auto unaided=(frame->timestamp()-*lastMotionSupport_).toSec();
                if(unaided>limit) {
                    preparedFrame_.reset();
                    if(recoveryBootstrap_) {
                        setFatalError("Stationary reinitialization could not establish geometric tracking");
                        return false;
                    }
                    if(parameters_.estimator.reinitialization_timeout_s>0) {
                        // The previous writer is joined. Discard the coasted seed
                        // and require a new stationary interval entirely after loss.
                        recoveryStarted_=frame->timestamp();
                        latestLocal_=State{}; previousLocal_=State{}; extractionSnapshot_.reset();
                        while(!imuBuffer_.empty() && imuBuffer_.front().timeStamp<*recoveryStarted_) imuBuffer_.pop_front();
                        LOG(WARNING)<<"[Recovery] waiting for stationary reinitialization segment="<<segment_
                            <<" frame="<<frame->id()<<" unaided_s="<<unaided;
                        return true;
                    }
                    setFatalError("Motion support timeout at frame "+std::to_string(frame->id())+
                        " after "+std::to_string(unaided)+" s without a supported pose or zero velocity update");
                    return false;
                }
            }
            const auto stageStarted=std::chrono::steady_clock::now();
            if (!stage(frame, preparedPrediction_)) {
                preparedFrame_.reset();
                return !faulted_;
            }
            preparedFrame_.reset();
            const double stageMs=milliseconds(stageStarted);
            pendingStarted_=preparedStarted_;
            pendingStageMs_=stageMs;
            pendingWaitMs_=waitMs;

            pendingBudget_.maxIterations = options_.maxIterations;
            pendingBudget_.minIterations = parameters_.estimator.realtime_min_iterations;
            pendingBudget_.numThreads = options_.numThreads;
            pendingBudget_.collectCameraLandmarkCounts = parameters_.output.display_matches;
            // The configured allowance belongs to Ceres, shared across its refits.
            // Frontend staging and backend bookkeeping have separate wall timers.
            // timeSeconds 是联合后端的 Ceres 累积额度，不是 processFrame 或整个 stage 的截止时间。
            pendingBudget_.timeSeconds = options_.maxSolverTimeSeconds;
            pendingBudget_.maxWindowImuMedianNis=parameters_.estimator.max_window_imu_median_nis;
            launchOptimization(); 
            const double totalMs=milliseconds(processStarted);
            if(VLOG_IS_ON(1) || frame->id()%30==0 || totalMs>200)
                LOG(INFO)<<"[Timing][Pipeline] frame="<<frame->id()<<" wait_backend_ms="<<waitMs
                    <<" stage_ms="<<stageMs<<" process_call_ms="<<totalMs<<" backend=async";
            return true;
        }
        catch (const std::exception& e) { setError(e.what()); return false; }
        catch (...) { setError("Unknown frame-processing exception"); return false; }
    }


    // 转移本轮估计器写权限给优化工作线程；控制线程此后仅能做不触碰图的准备工作。
    // 异常在工作线程内捕获，由 finishOptimization 在控制线程统一处理。
    void ThreadedSlam::launchOptimization() {
        if (!staged_ || !pendingFrame_ || !stagedCheckpoint_ || optimizationTask_.valid()) throw Exception("Invalid native optimization launch order");
        accepted_ = false; optimizationRetryable_=true;
        optimizationError_ = nullptr; 
        ++optimizationAttempts_;
        try { optimizationTask_=writer_.submit([this]{optimizeAndPublish();}); }
        catch (...) {
            // Thread-creation failures must obey the same retry limit as solves.
            optimizationError_=std::current_exception();
            finishOptimization();
            throw;
        }
    }
    // 等待上一优化工作线程结束，再由控制线程执行接受/重试/回滚处理。
    // 等待耗时是仍未被当前帧特征提取掩盖的部分，不能等同于后端总耗时。
    bool ThreadedSlam::waitForOptimization() {
        // This is the only normal processing barrier. No worker-written fields
        // (including accepted_, histories or estimator state) are read before join.
        if (!optimizationTask_.valid()) return true;
        optimizationTask_.get();
        return finishOptimization();
    }
    // 收回写权限，区分已接受、可重试和不可重试失败。
    // 只有成功才推进 latestLocal_；重试保留本次已 stage 输入，最终失败则恢复插入前窗口。
    bool ThreadedSlam::finishOptimization() {
        if (optimizationError_) {
            std::string reason;
            try { std::rethrow_exception(optimizationError_); }
            catch (const std::exception& e) { reason=e.what(); }
            catch (...) { reason="Unknown optimization exception"; }
            optimizationError_ = nullptr;
            if(accepted_) {
                // The solver already advanced. Map updates may be partial and
                // publishStep may not have installed this state in localHistory_.
                setFatalError("Post-solve failure at frame "+std::to_string(pendingFrame_->id())+": "+reason);
                stagedCheckpoint_.reset(); staged_=false; accepted_=false;
                pendingFrame_.reset(); pendingImu_.clear(); preparedFrame_.reset();
                return false;
            }
            setError(reason);
        }
        if (!accepted_) {
            if (optimizationRetryable_ && optimizationAttempts_<=parameters_.estimator.backend_max_retries) {
                LOG_IF(WARNING,!pendingBudget_.conditionOnHistory) << "[Backend] Retrying staged frame=" << pendingFrame_->id()
                    << " completed_attempt=" << optimizationAttempts_ << " retry_limit=" << parameters_.estimator.backend_max_retries;
                return false;
            }
            rollbackPendingFrame();
            return true; // The writer slot is free; an extracted next frame survives.
        }
        const auto snapshot = estimator_.snapshot(); const auto id = snapshot->states.back().id;
        if (!latestLocal_.id.isInitialised()) {
            const auto& state=localHistory_.at(id);
            LOG(INFO) << "[Init] First backend state accepted; frame=" << id.value() << " t_ns=" << state.timestamp.toNSec()
                << " position_W=" << state.T_WS.r().transpose() << " velocity_W=" << state.v_W.transpose()
                << " gyro_bias=" << state.b_g.transpose() << " accel_bias=" << state.b_a.transpose()
                << " visual_consensus=" << pendingAssociation_.trackingAccepted;
        }
        latestLocal_ = localHistory_.at(id); previousLocal_ = State{};
        const auto it = localHistory_.lower_bound(id); if (it != localHistory_.begin()) previousLocal_ = std::prev(it)->second;
        // 从接受回执推进运动历史，即使当前帧无视觉/后续次新帧被删除也不能遗漏它。
        if(frontend_ && snapshot && !snapshot->states.empty()) {
            const auto& accepted=snapshot->states.back();
            if(pendingBudget_.conditionOnHistory && snapshot->imuOnly)
                frontend_->resetTrackingState(frontendWasInitialized_);
            frontend_->observeAcceptedPose(accepted.timestamp,accepted.T_WB,lastLidarSupport_);
        }
        extractionSnapshot_ = snapshot;
        if(recoveryBootstrap_ && (lidarSupportedThisStep_ ||
            (pendingAssociation_.metricPose && pendingAssociation_.trackingAccepted &&
             latestTracking_.trackingQuality!=TrackingQuality::Lost))) {
            recoveryBootstrap_=false; recoveryStarted_.reset();
            LOG(INFO)<<"[Recovery] tracking confirmed segment="<<segment_<<" frame="<<id.value();
        }
        if(pipeline::runtimeZuptActive(parameters_)) {
            if(parameters_.imu.zupt.require_visual_confirmation&&usesVision(parameters_.mode)) {
                const auto raw=estimator_.associationFrame(id);
                if(raw)stationaryVisualHistory_.push_back(pipeline::captureRuntimeVisualFrame(*raw));
                const auto cutoff=before(latestLocal_.timestamp,parameters_.imu.zupt.duration_s+parameters_.imu.max_sample_gap+.5);
                while(stationaryVisualHistory_.size()>1&&stationaryVisualHistory_[1].timestamp<cutoff)stationaryVisualHistory_.pop_front();
            }
            for(const auto& item:estimator_.window().graph().factors)
                if(item.second.kind==backend::FactorKind::Zupt&&item.second.participates()
                    &&std::find(item.second.epochs.begin(),item.second.epochs.end(),id)!=item.second.epochs.end())
                {
                    // IMU-only ZUPT can coexist with an indefinitely blank image.
                    // Once lost, it cannot substitute for geometric support in recovery mode.
                    if((parameters_.estimator.reinitialization_timeout_s==0 ||
                        (usesVision(parameters_.mode) && parameters_.imu.zupt.require_visual_confirmation)) &&
                        latestLocal_.v_W.norm()<=3*parameters_.imu.zupt.velocity_sigma_mps)
                        lastMotionSupport_=latestLocal_.timestamp;
                    LOG(INFO)<<"[ZUPTUpdate] frame="<<id.value()<<" factor="<<item.first
                        <<" speed_after_mps="<<latestLocal_.v_W.norm()<<" velocity_W="<<latestLocal_.v_W.transpose();
                }
        }
        std::set<StateId> retained; for (const auto& s : snapshot->states) retained.insert(s.id);
        for (auto it = imuByFrame_.begin(); it != imuByFrame_.end();) if (!retained.count(it->first)) it = imuByFrame_.erase(it); else ++it;
        const double retainedImuSeconds=pipeline::runtimeZuptActive(parameters_)
            ?std::max(overlap,parameters_.imu.zupt.duration_s+parameters_.imu.max_sample_gap):overlap;
        while (imuBuffer_.size() > 2 && imuBuffer_[1].timeStamp < before(latestLocal_.timestamp, retainedImuSeconds)) imuBuffer_.pop_front();
        pendingFrame_.reset(); pendingImu_.clear(); staged_ = false;
        stagedCheckpoint_.reset(); optimizationAttempts_=0; return true;
    }
    // 恢复 staging 前的估计器副本，移除失败帧的临时状态并重置前端跟踪缓存。
    // 保留 IMU 缓冲以便下一图像从最后接受状态重新跨接；失败预测不进入输出历史。
    void ThreadedSlam::rollbackPendingFrame() {
        if (optimizationTask_.valid() || !stagedCheckpoint_ || !pendingFrame_)
            throw Exception("Invalid failed-frame rollback order");
        const StateId failed(pendingFrame_->id());
        const auto cause=lastError();
        estimator_=std::move(*stagedCheckpoint_); stagedCheckpoint_.reset();
        imuByFrame_.erase(failed); gyroByFrame_.erase(failed);
        pendingFrame_.reset(); pendingImu_.clear(); pendingAssociation_=FrontendAssociationReport();
        staged_=false; optimizationAttempts_=0; pendingVisualLandmarks_=0;
        if(frontend_) frontend_->resetTrackingState(frontendWasInitialized_);
        // IMU samples remain available to bridge from the last accepted state to
        // the next image. A rollback never publishes the rejected prediction.
        setError(std::string(optimizationRetryable_?"Backend retries exhausted; rolled back and dropped frame ":
            "Backend failure is not retryable; rolled back and dropped frame ")+std::to_string(failed.value())+": "+cause);
    }
    // 检查在线相机 rig 相对初始标定的绝对位移/旋转范围。
    // 这是标定工程边界，不是新的残差因子或传感器可观性证明。
    std::string ThreadedSlam::cameraCalibrationViolation(const backend::ParameterBlock& block) const {
        if (block.key.kind != backend::BlockKind::CameraExtrinsic) return {};
        const auto& calibration = parameters_.camera.online_calibration;
        const auto initial = parameters_.imu.T_BS * (*parameters_.nCameraSystem.T_SC(0));
        const auto rig = backend::blockPose(block);
        const double translation = (rig.r() - initial.r()).norm();
        const double rotation = backend::logSO3(rig.q() * initial.q().conjugate()).norm();
        if (translation <= calibration.max_rig_translation_change_m && rotation <= calibration.max_rig_rotation_change_rad)
            return {};
        return "Camera rig outside absolute range translation_m=" + std::to_string(translation)
            + " rotation_rad=" + std::to_string(rotation);
    }
    // 应用层后验验收回调。注意两个视觉/惯性检查分支显式要求 !okvisTracking；
    // 读当前路径时必须结合这一条件，不能假定函数里所有检查都对每种前端生效。
    bool ThreadedSlam::validateSolution(const backend::BackendGraph& graph,std::string& reason,bool& lostVisualSupport) const {
        lostVisualSupport=false;
        const StateId id(pendingFrame_->id());
        const auto& speed=graph.blocks.at(backend::BlockKey::speedBias(id)).value;
        if (!pendingAssociation_.okvisTracking && parameters_.imu.use && pendingPredictionSeconds_>0) {
            const auto pose=backend::blockPose(graph.blocks.at(backend::BlockKey::pose(id)));
            if (!frontend_pose::inertialPoseConsistent(pendingPrediction_.T_WB*parameters_.imu.T_BS,
                pose*parameters_.imu.T_BS,pendingPredictionSeconds_,parameters_.estimator,&reason)) return false;
            // These conservative per-update envelopes are physical sanity limits,
            // not a substitute for bias covariance or an observability certificate.
            if ((speed.head<3>()-pendingPrediction_.speedBias.head<3>()).norm()>5.0
                || (speed.segment<3>(3)-pendingPrediction_.speedBias.segment<3>(3)).norm()>std::max(0.1,5*parameters_.imu.sigma_bg)
                || (speed.tail<3>()-pendingPrediction_.speedBias.tail<3>()).norm()>std::max(1.0,5*parameters_.imu.sigma_ba)) {
                reason="Optimized velocity/bias change exceeded VIO sanity limits"; return false;
            }
        }
        // Do not apply map-support requirements to legitimate IMU-only or
        // low-parallax bootstrap frames that had no finite visual map at ingestion.
        if (!pendingAssociation_.okvisTracking && pendingAssociation_.trackingAccepted && pendingVisualLandmarks_>=10) {
            if(!pipeline::visualSupport(graph,id,false)) {
                lostVisualSupport=true;
                reason="Too few independent visual landmarks survived post-solve NIS gating";
                return false;
            }
        }
        return true;
    }
    // 从同一当前窗口计算激励程度与运动范围，用于决定标定参数是否可放开。
    // 旋转、加速度、速度及平移跨度为不同物理量；足够运动只是门控条件，并非完整可观性证明。
    ThreadedSlam::CalibrationMotion ThreadedSlam::calibrationMotion(bool checkLeverArm) const {
        CalibrationMotion decision;
        const auto& window=estimator_.window();
        const auto& order=window.order();
        if(order.size()<5) return decision;
        // Shared camera/LiDAR motion gate using the current fixed-lag states.
        // Gyro axes are compared in the IMU frame and accelerations in the world frame.
        struct MotionSamples {
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            Eigen::Matrix3d products = Eigen::Matrix3d::Zero();
            int count = 0;
            void add(const Eigen::Vector3d& v) { sum += v; products.noalias() += v * v.transpose(); ++count; }
            Eigen::Matrix3d covariance() const {
                const Eigen::Vector3d mean = sum / count;
                return products / count - mean * mean.transpose();
            }
        } gyro, velocity, acceleration;
        std::optional<backend::StateEstimate> first, previous;
        Eigen::Matrix3d leverInformation=Eigen::Matrix3d::Zero();
        double maxTurn = 0;
        for (const auto id : order) {
            const auto state = window.estimate(id);
            if (!state) return decision;
            if (!first) first = state;
            if(checkLeverArm) {
                const Eigen::Quaterniond change=first->T_WB.q().conjugate()*state->T_WB.q();
                const Eigen::Matrix3d baseline=change.toRotationMatrix()-Eigen::Matrix3d::Identity();
                leverInformation.noalias()+=baseline.transpose()*baseline;
                decision.attitudeSpan=std::max(decision.attitudeSpan,change.angularDistance(Eigen::Quaterniond::Identity()));
            }
            const Eigen::Vector3d v = state->speedBias.head<3>();
            velocity.add(v);
            decision.translationSpan = std::max(decision.translationSpan, (state->T_WB.r() - first->T_WB.r()).norm());
            const auto measured = gyroByFrame_.find(id);
            if (measured != gyroByFrame_.end()) gyro.add(measured->second - state->speedBias.segment<3>(3));
            if (previous) {
                const double dt = (state->timestamp - previous->timestamp).toSec();
                if (dt <= 0) return decision;
                const Eigen::Vector3d v0 = previous->speedBias.head<3>();
                acceleration.add((v - v0) / dt);
            }
            const Eigen::Vector3d vFirst = first->speedBias.head<3>();
            if (vFirst.norm() > 0.05 && v.norm() > 0.05)
                maxTurn = std::max(maxTurn, vFirst.normalized().cross(v.normalized()).norm());
            previous = state;
        }
        if (gyro.count < 4 || (previous->timestamp - first->timestamp).toSec() < 0.25) return decision;
        const Eigen::Matrix3d gyroCov = gyro.covariance();
        const Eigen::Matrix3d accelCov = acceleration.covariance();
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> gyroEig(gyroCov, Eigen::EigenvaluesOnly);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> accelEig(accelCov, Eigen::EigenvaluesOnly);
        if (gyroEig.info() != Eigen::Success || accelEig.info() != Eigen::Success) return decision;
        decision.angularVariation = std::sqrt(std::max(0.0, gyroCov.trace()));
        decision.angularSecondAxis = std::sqrt(std::max(0.0, gyroEig.eigenvalues()[1]));
        decision.velocityVariation = std::sqrt(std::max(0.0, velocity.covariance().trace()));
        decision.accelerationVariation = std::sqrt(std::max(0.0, accelCov.trace()));
        decision.speed = previous->speedBias.head<3>().norm();
        decision.rotation = decision.angularVariation >= 0.03 && decision.angularSecondAxis >= 0.02;
        decision.timeOffset = decision.rotation || (decision.speed >= 0.2 && decision.velocityVariation >= 0.05
            && decision.accelerationVariation >= 0.15);
        decision.translation = decision.translationSpan >= 0.05 && decision.velocityVariation >= 0.05
            && decision.accelerationVariation >= 0.15 && (maxTurn >= 0.10 || accelEig.eigenvalues()[1] >= 0.01);
        if(checkLeverArm) {
            // A single rotation axis leaves the lever-arm component parallel to
            // that axis unobservable. Use a normalized three-dimensional motion
            // test before allowing translation to move against the fixed map.
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> lever(leverInformation/double(order.size()),Eigen::EigenvaluesOnly);
            if(lever.info()==Eigen::Success) decision.leverArmExcitation=std::sqrt(std::max(0.0,lever.eigenvalues()[0]));
        }
        decision.ready=true;
        return decision;
    }

    // 组合窗口健康度、运动激励与有效时域轨迹，决定 rig/平移/时间差参数的变量状态。
    // 未通过门控时冻结参数，不会把所有在线标定字段永久移出图。
    ThreadedSlam::CameraCalibrationDecision ThreadedSlam::cameraCalibrationDecision() {
        CameraCalibrationDecision decision;
        const auto& config = parameters_.camera.online_calibration;
        if (!config.do_extrinsics && !config.estimate_td_camera) return decision;
        if (optimizationAttempts_ > 1) { decision.reason = "retry_with_fixed_calibration"; return decision; }
        const auto& window = estimator_.window();
        const auto& order = window.order();
        decision.reason = "insufficient_healthy_window";
        if (order.size() < 5 || window.epochs().at(order.back()).visual != backend::SensorHealth::Valid) return decision;
        constexpr size_t minimumCalibrationTracks=10;
        if (pendingVisualLandmarks_ < minimumCalibrationTracks) {
            decision.reason = "insufficient_temporal_tracks";
            return decision;
        }

        const auto motion=calibrationMotion();
        if(!motion.ready) return decision;
        decision.angularVariation=motion.angularVariation; decision.angularSecondAxis=motion.angularSecondAxis;
        decision.accelerationVariation=motion.accelerationVariation; decision.velocityVariation=motion.velocityVariation;
        decision.translationSpan=motion.translationSpan; decision.speed=motion.speed;
        const bool rotationExcited=motion.rotation,clockMotion=motion.timeOffset,translationExcited=motion.translation;
        const bool wantTranslation = config.do_extrinsics && config.estimate_camera_rig_translation;
        const bool warmedUp = (!config.do_extrinsics || rotationCalibrationUpdates_ >= 3)
            && (!config.estimate_td_camera || timeCalibrationUpdates_ >= 3);
        const bool allowRotation = config.do_extrinsics && rotationExcited;
        const bool considerClock = config.estimate_td_camera && clockMotion;
        decision.reason = "weak_motion_excitation";
        if (!allowRotation && !considerClock) return decision;

        const auto current = order.back();
        const auto& landmarks = window.landmarks();
        const auto& factors = window.graph().factors;
        std::set<LandmarkId> temporal, timed;
        constexpr double minimumBearingSpeed=0.02; // radians per second
        for (const auto& key : landmarks.inFrame(current)) {
            const auto* observation = landmarks.find(key);
            if (!observation || observation->use != backend::ObservationUse::LiveFactor) continue;
            const auto* landmark = landmarks.find(observation->landmark);
            if (!landmark || landmark->anchor.frameId == current.value()) continue;
            const auto factor = factors.find(observation->factorId);
            if (factor == factors.end() || !factor->second.participates()) continue;
            if (temporal.size() < minimumCalibrationTracks) temporal.insert(observation->landmark);
            if (considerClock && observation->bearingVelocity.squaredNorm() >= minimumBearingSpeed*minimumBearingSpeed)
                timed.insert(observation->landmark);
            if (temporal.size() >= minimumCalibrationTracks && (!considerClock || timed.size() >= minimumCalibrationTracks)) break;
        }
        decision.temporalTracks = temporal.size();
        decision.timedTracks = timed.size();
        decision.reason = "insufficient_temporal_tracks";
        if (decision.temporalTracks < minimumCalibrationTracks) return decision;
        decision.rotation = allowRotation;
        decision.timeOffset = considerClock && decision.timedTracks >= minimumCalibrationTracks;
        decision.reason = considerClock && !decision.timeOffset ? "insufficient_timed_tracks" : "motion_and_tracks";
        if (!decision.rotation && !decision.timeOffset) return decision;

        decision.phase = "CALIB_ROT_TD";
        if (wantTranslation && warmedUp && translationExcited && decision.rotation
            && (!config.estimate_td_camera || decision.timeOffset)) {
            decision.translation = true;
            decision.phase = "CALIB_FULL";
        }
        if (trackingCalibrationUpdates_ >= 10 && (!wantTranslation || decision.translation))
            decision.phase = "CALIB_TRACKING";
        return decision;
    }

    // 标定范围违例时生成更保守的下一次决策；恢复原始事务后再求解。
    // 不能直接在已接受状态上裁剪一个标定量而保留其余解不变。
    ThreadedSlam::CameraCalibrationDecision ThreadedSlam::calibrationRetryDecision(CameraCalibrationDecision decision,
        const std::vector<backend::BlockKey>& rejected) {
        for (const auto key : rejected) {
            if (key.kind == backend::BlockKind::CameraExtrinsic) {
                decision.rotation = false;
                decision.translation = false;
            } else if (key.kind == backend::BlockKind::CameraTimeOffset) {
                decision.timeOffset = false;
            }
        }
        if (!decision.rotation && !decision.timeOffset) decision.phase = "CALIB_FIXED";
        else if (!decision.translation) decision.phase = "CALIB_ROT_TD";
        decision.reason = "retry_with_violating_blocks_fixed";
        return decision;
    }

    // 把本轮门控与接受后的相机标定写入日志，供核对 td 符号、变量状态和冻结原因。
    void ThreadedSlam::recordCameraCalibration(const CameraCalibrationDecision& decision, const backend::StepReport& step) {
        const auto& config = parameters_.camera.online_calibration;
        if (!config.do_extrinsics && !config.estimate_td_camera) return;
        if (step.accepted) {
            if (decision.rotation && rotationCalibrationUpdates_ < 3) ++rotationCalibrationUpdates_;
            if (decision.timeOffset && timeCalibrationUpdates_ < 3) ++timeCalibrationUpdates_;
            const bool wantTranslation = config.do_extrinsics && config.estimate_camera_rig_translation;
            if ((wantTranslation ? decision.translation : decision.rotation || decision.timeOffset)
                && trackingCalibrationUpdates_ < 10) ++trackingCalibrationUpdates_;
        }
        const bool active = decision.rotation || decision.timeOffset;
        if (optimizationAttempts_ == 1 && cameraCalibrationPhase_ == decision.phase
            && pendingFrame_->id() % 30 != 0 && (step.accepted || !active)) return;
        cameraCalibrationPhase_ = decision.phase;
        const auto& blocks = estimator_.window().graph().blocks;
        const double td = blocks.at({backend::BlockKind::CameraTimeOffset, 0}).value[0];
        const auto rig = backend::blockPose(blocks.at({backend::BlockKind::CameraExtrinsic, 0}));
        LOG(INFO) << "[Calibration] frame=" << pendingFrame_->id() << " phase=" << decision.phase
            << " reason=" << decision.reason << " accepted=" << step.accepted
            << " rotation=" << decision.rotation << " translation=" << decision.translation << " td_variable=" << decision.timeOffset
            << " gyro_rms_rad_s=" << decision.angularVariation << " gyro_second_axis_rad_s=" << decision.angularSecondAxis
            << " accel_rms_m_s2=" << decision.accelerationVariation << " velocity_rms_m_s=" << decision.velocityVariation
            << " translation_span_m=" << decision.translationSpan << " speed_mps=" << decision.speed
            << " temporal_tracks=" << decision.temporalTracks << " timed_tracks=" << decision.timedTracks
            << " gate_ms=" << decision.gateMs << " td_camera_s=" << td
            << " td_camera_total_s=" << (parameters_.camera.image_delay + td)
            << " p_BR_m=" << rig.r().transpose() << " q_BR_xyzw=" << rig.q().coeffs().transpose()
            << " solve_status=" << step.message;
    }

    lidar::Calibration ThreadedSlam::lidarCalibration() const {
        const auto& blocks=estimator_.window().graph().blocks;
        return {backend::blockPose(blocks.at({backend::BlockKind::LidarExtrinsic,0})),
            blocks.at({backend::BlockKind::LidarTimeOffset,0}).value[0]};
    }

    // 独立决定 LiDAR 外参与残余时间差是否可估计，结合当前运动及点面观测支持。
    ThreadedSlam::LidarCalibrationDecision ThreadedSlam::lidarCalibrationDecision() const {
        LidarCalibrationDecision decision;
        if(!lidarMap_ || !parameters_.lidar->online_calibration.enabled()) return decision;
        if(optimizationAttempts_>1 && !pendingCalibrationRetry_) { decision.reason="retry_frozen"; return decision; }
        const auto& cfg=parameters_.lidar->online_calibration;
        const auto& window=estimator_.window();
        const auto& order=window.order();
        const auto recent=order.end()-std::min<size_t>(4,order.size());
        decision.reason="insufficient_plane_support";
        for(const auto& interval:lidarIntervals_) {
            if(!interval.prepared || interval.prepared->rank!=6 || interval.prepared->matches.size()<30
                || std::find(recent,order.end(),interval.id)==order.end()) continue;
            const auto estimate=window.estimate(interval.id);
            if(!estimate || estimate->lidar!=backend::SensorHealth::Valid) continue;
            for(const auto& m:interval.prepared->matches) {
                if(!m.calibrationMotion) continue;
                ++decision.matches;
                Eigen::Vector3d rate=estimate->T_WB.q()*m.calibrationMotion->timeDerivativeBody+estimate->speedBias.head<3>();
                rate-=m.gravity*m.dt*estimate->gravityDirection;
                if(std::abs(m.normal.dot(rate))>=0.05) ++decision.timedMatches;
            }
        }
        if(decision.matches<30) return decision;
        const auto motion=calibrationMotion(cfg.do_extrinsics && cfg.estimate_translation);
        decision.reason="weak_motion_excitation";
        if(!motion.ready) return decision;
        decision.attitudeSpan=motion.attitudeSpan; decision.leverArmExcitation=motion.leverArmExcitation;
        decision.rotation=cfg.do_extrinsics && motion.rotation;
        decision.timeOffset=cfg.estimate_td_lidar && motion.timeOffset && decision.timedMatches>=20;
        if(!decision.rotation && !decision.timeOffset) {
            if(cfg.estimate_td_lidar && motion.timeOffset) decision.reason="insufficient_timed_planes";
            return decision;
        }
        const bool leverExcited=motion.attitudeSpan>=0.12 && motion.leverArmExcitation>=0.035;
        decision.translation=decision.rotation && cfg.estimate_translation && motion.translation && leverExcited && lidarRotationUpdates_>=3
            && (!cfg.estimate_td_lidar || (decision.timeOffset && lidarTimeUpdates_>=3));
        decision.reason=decision.translation?"full_motion_and_planes":"rotation_clock_motion_and_planes";
        return decision;
    }

    // 记录 LiDAR 在线标定门控和最终结果；诊断不等于增加标定观测。
    void ThreadedSlam::recordLidarCalibration(const LidarCalibrationDecision& decision,const backend::StepReport& step) {
        if(!lidarMap_ || !parameters_.lidar->online_calibration.enabled()) return;
        const auto& blocks=estimator_.window().graph().blocks;
        const bool extrinsicFree=step.accepted && !blocks.at({backend::BlockKind::LidarExtrinsic,0}).constant;
        const bool timeFree=step.accepted && !blocks.at({backend::BlockKind::LidarTimeOffset,0}).constant;
        lidarRotationUpdates_+=extrinsicFree && decision.rotation;
        lidarTranslationUpdates_+=extrinsicFree && decision.translation;
        lidarTimeUpdates_+=timeFree && decision.timeOffset;
        if(lidarCalibrationPhase_==decision.reason && pendingFrame_->id()%30!=0 && step.accepted) return;
        lidarCalibrationPhase_=decision.reason;
        const auto estimate=lidarCalibration();
        LOG(INFO)<<"[LiDAR][Calibration] frame="<<pendingFrame_->id()<<" reason="<<decision.reason
            <<" accepted="<<step.accepted<<" rotation="<<extrinsicFree<<" translation="<<(extrinsicFree && decision.translation)
            <<" td_variable="<<timeFree<<" matches="<<decision.matches<<" timed_matches="<<decision.timedMatches
            <<" attitude_span_rad="<<decision.attitudeSpan<<" lever_excitation="<<decision.leverArmExcitation
            <<" td_lidar_s="<<estimate.offsetSeconds<<" p_BL_m="<<estimate.T_BL.r().transpose()
            <<" q_BL_xyzw="<<estimate.T_BL.q().coeffs().transpose();
    }

    // When pre-NIS alone leaves too few landmarks, the joint solve cannot
    // pass validation. An unexpected loss after optimization uses the same
    // path once, after the transaction has rolled back to the staged graph.
    bool ThreadedSlam::prepareVisualRetry(bool preflight) {
        const auto& window=estimator_.window();
        const auto id=pendingPrediction_.id;
        if(optimizationAttempts_!=1 || !optimizationRetryable_ || !stagedCheckpoint_ ||
           parameters_.estimator.backend_max_retries<=0 || parameters_.mode!=SlamMode::Lvio ||
           !parameters_.imu.use || pendingPredictionSeconds_<=0 || pendingCalibrationRetry_ ||
           id.value()!=pendingFrame_->id() || lidarIntervals_.size()!=1 || window.size()<2) return false;
        const auto& scan=lidarIntervals_.front();
        if(!scan.prepared || scan.prepared->bootstrap || scan.prepared->rank!=6 ||
           !(scan.end==pendingFrame_->timestamp()) || scan.id!=window.order()[window.size()-2]) return false;
        const bool fast=parameters_.estimator.enforce_realtime && window.size()>=3 &&
            lidarSupportedThisStep_ && !scan.prepared->translation.weak() && scan.factorIds.size()>=16;
        if(preflight && (!fast || pendingAssociation_.okvisTracking || !pendingAssociation_.trackingAccepted ||
            pendingVisualLandmarks_<10 || pipeline::visualSupport(window.graph(),id,true))) return false;
        if(fast && !pipeline::completeImuEdge(window.graph(),scan.id,id,scan.begin,scan.end)) return false;

        std::string error;
        const bool reseeded=estimator_.applyFrontendUpdate(id,pendingPrediction_.T_WB,{},error);
        if(!fast || !reseeded) return false;
        const bool useVision=pipeline::visualSupport(window.graph(),id,true);
        if(!useVision) {
            // Reconstruct from BEFORE visual ingestion. Dropping only the current
            // residuals would leak depth promotions, pruning, anchors and ZUPT.
            optimizationRetryable_=false;
            auto clean=*stagedCheckpoint_;
            const auto previous=clean.window().estimate(scan.id);
            if(!previous || !clean.addStates(*pendingFrame_,pendingPrediction_,pendingImu_,error) ||
                !clean.addFactor(factor::makeBodyImuRecord(pendingImu_,parameters_.imu,*previous,pendingPrediction_)).accepted() ||
                !clean.setHealth(id,backend::SensorHealth::Invalid,backend::SensorHealth::Invalid) ||
                !clean.setKeyframe(id,false)) throw Exception("Cannot restage inertial frame: "+error);
            pendingAssociation_=FrontendAssociationReport{};
            pendingVisualLandmarks_=0;
            pendingFeatureDebug_.reset();
            stagedLidar_.clear();
            if(!stageLidar(clean)) throw Exception("Cannot restage LiDAR for visual recovery");
            estimator_=std::move(clean);
            optimizationRetryable_=true;
        }
        pendingBudget_.conditionOnHistory=true;
        LOG(INFO)<<"[VisualRetry] frame="<<id.value()<<" preflight="<<preflight<<" without_vision="<<!useVision;
        return true;
    }

    // 优化工作线程主体：选轻量/完整预算，门控标定，运行联合优化与边缘化。
    // 只有成功 StepReport 才提交 LiDAR 并生成 Publication；失败返回控制线程重试/回滚。
    // Ceres 时间预算不包含本函数的门控、建图、边缘化和输出准备等开销。
    void ThreadedSlam::optimizeAndPublish() {
        try {
            const auto started=std::chrono::steady_clock::now();
            const bool visualRetry=pendingBudget_.conditionOnHistory || prepareVisualRetry(true);
            const bool healthy = !visualRetry && optimizationAttempts_ == 1 && latestTracking_.id.isInitialised()
                && latestTracking_.trackingQuality == TrackingQuality::Good
                && pendingAssociation_.trackingAccepted && pendingAssociation_.metricPose
                && pendingAssociation_.inliers >= 20 && pendingVisualLandmarks_ >= 20;
            auto fullBudget=pendingBudget_;
            fullBudget.skipPreNis=!lidarMap_ && parameters_.estimator.skip_pre_nis_when_tracking_healthy && healthy;
            fullBudget.allowOnlineSchur=!visualRetry && optimizationAttempts_==1;
            bool lostVisualSupport=false;
            const backend::SolutionValidator quality = [this,&lostVisualSupport](const backend::BackendGraph& graph,std::string& reason) {
                return validateSolution(graph,reason,lostVisualSupport);
            };
            CameraCalibrationDecision decision;
            LidarCalibrationDecision lidarDecision;
            backend::StepReport step;
            bool lightweight=false,lightweightFallback=false;
            double lightweightMs=0;
            const auto& window=estimator_.window();
            const bool canRefineLocally=optimizationAttempts_==1 && latestTracking_.id.isInitialised()
                && latestTracking_.trackingQuality!=TrackingQuality::Lost
                && pendingAssociation_.trackingAccepted && pendingAssociation_.metricPose;
            // A new full-rank scan constrains the previous pose. Between
            // joint updates solve only for it and the newly propagated state.
            // Force a joint relinearization well before a new state can retire.
            bool conditional=false;
            if(parameters_.mode==SlamMode::Lvio && parameters_.imu.use && parameters_.estimator.enforce_realtime &&
                healthy && lidarSupportedThisStep_ && window.size()>=6 && window.needsMarginalization() &&
                consecutiveLightweightFrames_<int(window.size()/3) && lidarIntervals_.size()==1) {
                const auto& scan=lidarIntervals_.front();
                if(scan.prepared && scan.prepared->rank==6 && !scan.prepared->translation.weak() && scan.id==window.order()[window.size()-2] &&
                   !scan.prepared->bootstrap && scan.end==pendingFrame_->timestamp()) {
                    const auto start=std::chrono::steady_clock::now();
                    auto local=fullBudget;
                    local.conditionOnHistory=true;
                    const auto validate=[&](const backend::BackendGraph& graph,std::string& reason) {
                        if(!quality(graph,reason)) return false;
                        if(!pipeline::visualSupport(graph,StateId(pendingFrame_->id()),false)) {
                            reason="conditional update lost visual support"; return false;
                        }
                        // Refitting a changed plane set requires joint optimization.
                        for(auto id:scan.factorIds) if(!graph.factors.at(id).participates()) {
                            reason="conditional update lost plane support";return false;
                        }
                        return true;
                    };
                    const auto policy=parameters_.estimator.lvio_force_margin_old?
                        std::optional<backend::MarginalizationPolicy>(backend::MarginalizationPolicy::MARGIN_OLD):std::nullopt;
                    step=estimator_.optimize(policy,{},validate,{},local);
                    lightweightMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    conditional=step.accepted;
                    lightweight=conditional;
                    accepted_=conditional;
                    lightweightFallback=!conditional;
                    LOG(INFO)<<"[MotionUpdate] frame="<<pendingFrame_->id()<<" accepted="<<conditional
                        <<" elapsed_ms="<<lightweightMs<<" solve_ms="<<step.solve.ceresMs<<" reason="<<step.message;
                }
            }
            if(!lidarMap_ && parameters_.estimator.lightweight_non_keyframes && parameters_.imu.use && canRefineLocally
                && consecutiveLightweightFrames_<parameters_.estimator.max_consecutive_lightweight_frames
                && window.canOptimizeLatestTwo()) {
                const auto lightStarted=std::chrono::steady_clock::now();
                auto lightBudget=fullBudget;
                lightBudget.latestTwoPoseVelocityOnly=true;
                lightBudget.gateLightweightNewImuNis=parameters_.estimator.lightweight_new_imu_nis_gate;
                const auto penultimate=window.order()[window.size()-2];
                step=estimator_.optimize(std::nullopt, {}, {}, {}, lightBudget);
                accepted_=step.accepted;
                lightweightMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-lightStarted).count();
                lightweight=step.accepted;
                lightweightFallback=!lightweight;
                const auto& oldImu=step.solve.lightweightOldImu;
                const auto& newImu=step.solve.lightweightNewImu;
                LOG(INFO)<<"[Lightweight] frame="<<pendingFrame_->id()<<" penultimate="<<penultimate.value()<<" accepted="<<lightweight
                    <<" step_ms="<<lightweightMs<<" ceres_ms="<<step.solve.ceresMs
                    <<" free_dof="<<step.solve.effectiveParameters<<" residual_blocks="<<step.solve.residualBlocks
                    <<" old_imu_factor="<<oldImu.factor<<" old_imu_nis_pre="<<oldImu.before<<" old_imu_nis_post="<<oldImu.after
                    <<" new_imu_factor="<<newImu.factor<<" new_imu_nis_pre="<<newImu.before<<" new_imu_nis_post="<<newImu.after
                    <<" imu_nis="<<step.solve.postSolveResiduals[1].maxNis<<" reason="<<step.message;
            }
            if(visualRetry) {
                // Freeze structure, calibration and all older states. Use ordinary Ceres for
                // this one retry, with both endpoint poses and biases free.
                const auto& scan=lidarIntervals_.front();
                const auto validateRetry=[&](const backend::BackendGraph& graph,std::string& reason) {
                    if(!quality(graph,reason)) return false;
                    if(!pipeline::completeImuEdge(graph,scan.id,pendingPrediction_.id,scan.begin,scan.end)) {
                        reason="visual retry lost IMU support"; return false;
                    }
                    for(auto id:scan.factorIds) if(!graph.factors.at(id).participates()) {
                        reason="visual retry lost plane support"; return false;
                    }
                    return true;
                };
                const auto policy=parameters_.estimator.lvio_force_margin_old?
                    std::optional<backend::MarginalizationPolicy>(backend::MarginalizationPolicy::MARGIN_OLD):std::nullopt;
                step=estimator_.optimize(policy,{},validateRetry,{},fullBudget);
                accepted_=lightweight=conditional=step.accepted;
                lightweightMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                LOG(INFO)<<"[VisualRetry] frame="<<pendingFrame_->id()<<" conditional=1 accepted="<<step.accepted
                    <<" elapsed_ms="<<lightweightMs<<" solve_ms="<<step.solve.ceresMs<<" reason="<<step.message;
            }
            if(visualRetry || lightweight) {
                if(lightweight) ++consecutiveLightweightFrames_;
                decision.reason="lightweight_frozen";
            } else {
                const auto calibrationStarted=std::chrono::steady_clock::now();
                decision=pendingCalibrationRetry_?*pendingCalibrationRetry_:cameraCalibrationDecision();
                lidarDecision=lidarCalibrationDecision();
                decision.gateMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-calibrationStarted).count();
                const backend::CalibrationUpdatePolicy calibration=[decision,lidarDecision](backend::BlockKey key,const backend::BackendGraph&) {
                    return (decision.rotation && key.kind==backend::BlockKind::CameraExtrinsic)
                        || (decision.timeOffset && key.kind==backend::BlockKind::CameraTimeOffset)
                        || (lidarDecision.rotation && key.kind==backend::BlockKind::LidarExtrinsic)
                        || (lidarDecision.timeOffset && key.kind==backend::BlockKind::LidarTimeOffset);
                };
                fullBudget.cameraRotationOnly=decision.rotation && !decision.translation;
                fullBudget.lidarRotationOnly=lidarDecision.rotation && !lidarDecision.translation;
                if(parameters_.camera.online_calibration.do_extrinsics)
                    fullBudget.calibrationBlockViolation=[this](const backend::ParameterBlock& block) {
                        return cameraCalibrationViolation(block);
                    };
                const bool pendingPenultimate=window.size()>=3 && std::any_of(lidarIntervals_.begin(),lidarIntervals_.end(),[&](const auto& item) {
                    return !item.prepared && item.id==window.order()[window.size()-2];
                });
                const bool forceOldest=parameters_.mode==SlamMode::Lvio && parameters_.estimator.lvio_force_margin_old;
                const auto policy=lidarMap_ && (parameters_.mode==SlamMode::Lio || forceOldest || !lidarMap_->ready() || pendingPenultimate)
                    ? std::optional<backend::MarginalizationPolicy>(backend::MarginalizationPolicy::MARGIN_OLD) : std::nullopt;
                lostVisualSupport=false; // A rejected conditional step is not the joint verdict.
                step=estimator_.optimize(policy,calibration,quality,{},fullBudget);
                accepted_=step.accepted;
                if(step.accepted) consecutiveLightweightFrames_=0;
            }
            pendingCalibrationRetry_.reset();
            if (!step.solve.rejectedCalibration.empty())
                pendingCalibrationRetry_ = calibrationRetryDecision(decision, step.solve.rejectedCalibration);
            if(!lightweight || pendingFrame_->id()%30==0) recordCameraCalibration(decision,step);
            recordLidarCalibration(lidarDecision,step);
            optimizationRetryable_=step.solve.retryable && !visualRetry;
            if(step.solve.residualStatisticsValid && (VLOG_IS_ON(1) || !step.accepted || pendingFrame_->id()%30==0)) {
                const char* kinds[]{"visual","imu","lidar","prior","other"};
                const char* phases[]{"pre_gate","pre_solve","post_solve"};
                const backend::ResidualStatisticsArray* values[]{&step.solve.preGateResiduals,&step.solve.preSolveResiduals,&step.solve.postSolveResiduals};
                for(size_t phase=0;phase<3;++phase) for(size_t kind=0;kind<5;++kind) {
                    const auto& s=(*values[phase])[kind]; if(!s.factors) continue;
                    LOG(INFO)<<"[Residual] frame="<<pendingFrame_->id()<<" accepted="<<step.accepted<<" phase="<<phases[phase]
                         <<" solve_mode="<<(conditional?"motion":lightweight?"lightweight":"full")
                        <<" kind="<<kinds[kind]<<" factors="<<s.factors<<" components="<<s.components
                        <<" white_component_rms="<<s.componentRms()<<" nis_p50="<<s.medianNis<<" nis_p95="<<s.p95Nis
                        <<" nis_max="<<s.maxNis<<" over_gate="<<s.overGate<<" robust_cost="<<s.robustCost<<" worst_factor="<<s.worstFactor;
                }
            }
            if(step.solve.factorProfiled) {
                const char* names[]={"visual","imu","lidar","prior","other"};
                for(size_t i=0;i<5;++i)
                    LOG(INFO)<<"[Timing][Factors] frame="<<pendingFrame_->id()<<" kind="<<names[i]
                        <<" jacobian_sum_ms="<<step.solve.factorJacobianSumMs[i]<<" residual_sum_ms="<<step.solve.factorResidualSumMs[i]
                        <<" jacobian_calls="<<step.solve.factorJacobianCalls[i]<<" residual_calls="<<step.solve.factorResidualCalls[i];
            }
            const double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            VLOG(1) << "[Backend] frame=" << pendingFrame_->id() << " attempt=" << optimizationAttempts_
                << " accepted=" << step.accepted << " iterations=" << step.solve.iterations
                << " cost=" << step.solve.initialCost << "->" << step.solve.finalCost
                << " NIS_rejected_pre=" << step.solve.preRejected << " NIS_rejected_post=" << step.solve.postRejected
                << " extrinsics_unlocked=" << decision.rotation << " elapsed_ms=" << elapsed << " reason=" << step.message;
            if(VLOG_IS_ON(1) || !step.accepted || elapsed>200 || pendingFrame_->id()%30==0)
                LOG(INFO)<<"[Timing][Solve] frame="<<pendingFrame_->id()<<" accepted="<<step.accepted
                    <<" solve_mode="<<(conditional?"motion":lightweight?"lightweight":"full")<<" lightweight_fallback="<<lightweightFallback
                    <<" lightweight_ms="<<lightweightMs
                    <<" visual_jacobian="<<(step.solve.analyticVisualJacobians?"analytic":"numerical")
                    <<" refreshed_imu="<<step.solve.refreshedImuFactors
                    <<" imu_refresh_ms="<<step.solve.imuRefreshMs
                    <<" problem_builds="<<step.solve.problemBuilds<<" problem_reuses="<<step.solve.problemReuses
                    <<" factor_profiled="<<step.solve.factorProfiled
                    <<" retryable="<<step.solve.retryable<<" passes="<<step.solve.passes
                    <<" solver="<<step.solve.linearSolverUsed<<" sparse_backend="<<step.solve.sparseBackend
                    <<" line_search_interpolation="<<step.solve.lineSearchInterpolation
                    <<" schur_independent="<<step.solve.schurIndependent<<" parameter_blocks="<<step.solve.parameterBlocks
                    <<" effective_parameters="<<step.solve.effectiveParameters<<" residual_blocks="<<step.solve.residualBlocks
                    <<" residual_dimension="<<step.solve.residualDimension<<" active_landmarks="<<step.solve.activeLandmarks
                    <<" prior_rows="<<step.solve.priorRows<<" prior_columns="<<step.solve.priorColumns
                    <<" linear_solver_ms="<<step.solve.linearSolverMs<<" jacobian_ms="<<step.solve.jacobianMs
                    <<" jacobian_evaluations="<<step.solve.jacobianEvaluations<<" residual_evaluations="<<step.solve.residualEvaluations
                    <<" visual_pose_prepare_ms="<<step.solve.visualPosePrepareMs<<" visual_camera_prepare_ms="<<step.solve.visualCameraPrepareMs
                    <<" visual_pair_prepare_ms="<<step.solve.visualPairPrepareMs<<" gate_visual_prepare_ms="<<step.solve.gateVisualPrepareMs
                    <<" visual_timed_anchor_prepare_ms="<<step.solve.visualTimedAnchorPrepareMs
                    <<" visual_shared_timed_anchors="<<step.solve.visualSharedTimedAnchors
                    <<" visual_cached_cameras="<<step.solve.visualCachedCameras
                    <<" visual_cached_pairs="<<step.solve.visualCachedPairs<<" visual_cache_refreshes="<<step.solve.visualCacheRefreshes
                    <<" line_search_cost_ms="<<step.solve.lineSearchCostMs<<" line_search_gradient_ms="<<step.solve.lineSearchGradientMs
                    <<" line_search_ms="<<step.solve.lineSearchMs
                    <<" residual_ms="<<step.solve.residualMs<<" ceres_ms="<<step.solve.ceresMs
                    <<" ceres_budget_ms="<<step.solve.ceresTimeLimitMs
                    <<" ceres_budget_reached="<<step.solve.ceresTimeBudgetReached
                    <<" calibration_gate_ms="<<decision.gateMs
                    <<" pre_nis_skipped="<<step.solve.preNisSkipped<<" pre_nis_ms="<<step.solve.preNisMs
                    <<" post_nis_ms="<<step.solve.postNisMs
                    <<" termination="<<backend::solveTerminationName(step.solve.termination)
                    <<" unrefitted_outliers="<<step.solve.unrefittedOutliers
                    <<" post_rejected="<<step.solve.postRejected<<" elapsed_ms="<<elapsed;
            if (!step.accepted) {
                if(lostVisualSupport && prepareVisualRetry(false)) return;
                setError("Backend rejected solve; same staged packet retained: " + step.message);
                return;
            }
            // Clone the accepted state once for the next insertion. The old
            // checkpoint only serves rollback and can retire independently.
            if(step.marginalization && options_.numThreads>1 && usesVision(parameters_.mode)) {
                try { nextCandidate_=background_.submit([this]{return estimator_;}); }
                catch(const std::exception&) {} // stage() can copy synchronously
            }
            if(stagedCheckpoint_ && options_.numThreads>1 && step.marginalization &&
               (!stagingRetirement_.valid() || stagingRetirement_.ready())) {
                try {
                    stagingRetirement_=background_.submit(
                        [old=std::move(stagedCheckpoint_)]() mutable { old.reset(); });
                } catch(const std::exception&) {} // finishOptimization retires inline
            }
            if(step.solve.termination!=backend::SolveTermination::SolverFinished && (step.solve.unrefittedOutliers || VLOG_IS_ON(1)))
                LOG(INFO)<<"[Backend][Limited] frame="<<pendingFrame_->id()<<" accepted=1 termination="
                    <<backend::solveTerminationName(step.solve.termination)<<" unrefitted_outliers="<<step.solve.unrefittedOutliers
                    <<" ceres_ms="<<step.solve.ceresMs<<" quality_gate=passed";
            if (step.snapshot && (step.snapshot->revision==1 || step.snapshot->revision%30==0 || elapsed>200))
                LOG(INFO) << "[Backend] frame=" << pendingFrame_->id() << " revision=" << step.snapshot->revision
                    << " window=" << step.snapshot->states.size() << " landmarks=" << step.snapshot->landmarks.size()
                    << " iterations=" << step.solve.iterations << " cost=" << step.solve.initialCost << "->" << step.solve.finalCost
                    << " NIS_rejected=" << step.solve.preRejected+step.solve.postRejected << " elapsed_ms=" << elapsed;
            if (step.marginalization) {
                const auto& marginal=*step.marginalization;
                const auto now=std::chrono::steady_clock::now();
                const double intervalMs=lastWindowTime_?
                    std::chrono::duration<double,std::milli>(now-*lastWindowTime_).count():0;
                lastWindowTime_=now;
                LOG(INFO) << "[Window] frame=" << pendingFrame_->id() << " policy="
                    << (marginal.policy==backend::MarginalizationPolicy::MARGIN_OLD?"MARGIN_OLD":"MARGIN_SECOND_NEW")
                    << " interval_ms=" << intervalMs << " step_ms=" << elapsed
                    << " solve_mode=" << (conditional?"motion":lightweight?"lightweight":"full")
                    << " processing_ms=" << std::chrono::duration<double,std::milli>(now-pendingStarted_).count()
                    << " active_landmarks=" << step.solve.activeLandmarks << " residual_blocks=" << step.solve.residualBlocks
                    << " peak_landmarks=" << step.solve.peakLandmarks << " cpu_limited_total=" << ComputeBudget::limited()
                    << " stage_ms=" << pendingStageMs_ << " backend_wait_ms=" << pendingWaitMs_
                    << " candidate_ms=" << pendingCandidateMs_ << " prefetched=" << pendingPrefetched_
                    << " marginalize_ms=" << step.marginalizationMs
                    << " marginalize_validate_ms=" << marginal.topologyValidationMs
                    << " marginalize_schur_ms=" << marginal.schurMs
                    << " incremental_validation=" << step.incrementalValidation
                    << " eviction_audit=" << marginal.audited
                    << " journal=" << step.journaled << " journal_factors=" << step.journalFactors
                    << " journal_views=" << step.journalViews << " eviction_delta=" << marginal.incrementalValidation
                    << " checked_tracks=" << marginal.checkedTracks
                    << " window_checkpoint_ms=" << step.checkpointMs << " input_validation_ms=" << step.inputValidationMs
                    << " solve_ms=" << step.solve.ceresMs << " removed=" << marginal.removed.value() << " consumed_factors=" << marginal.consumedFactors
                    << " discarded_lidar_factors=" << marginal.discardedLidarFactors
                    << " eliminated_dim=" << marginal.eliminatedDimension << " retained_dim=" << marginal.retainedDimension
                    << " prior_rank=" << marginal.priorRank << " reanchored=" << marginal.reanchoredLandmarks.size()
                    << " imu_mode="<<marginal.imuMode<<" replaced_imu="<<marginal.replacedImuFactors
                    << " active_imu="<<marginal.activeImuFactors<<" dropped_visual="<<marginal.droppedVisualFactors
                    << " suppressed_imu="<<marginal.suppressedImuFactors
                    << " incremental_imu_merges="<<marginal.incrementalImuMerges<<" full_imu_merges="<<marginal.fullImuMerges
                    << " ignored_absorbed_incident="<<marginal.ignoredAbsorbedIncidentObservations
                    << " live_incident_ranges="<<marginal.liveIncidentRanges
                    << " same_frame_range_eliminations="<<marginal.sameFrameRangeEliminations
                    << " schur_preserved_tracks="<<marginal.schurPreservedTracks.size()<<" scalar_schur_landmarks="<<marginal.scalarSchurLandmarks
                    << " reset_tracks="<<marginal.resetLandmarks.size()<<" moved_seeds="<<marginal.movedSeeds
                    << " demoted_tracks="<<marginal.demotedLandmarks.size()
                    << " repeated_resets="<<marginal.repeatedResets<<" repeated_demotions="<<marginal.repeatedDemotions
                    << " reset_prior_unchanged="<<marginal.resetPriorUnchanged
                    << " reset_prior_blocks="<<marginal.resetPriorProtectedBlocks
                    << " prior_reused="<<marginal.priorReused<<" prior_landmarks="<<marginal.priorLandmarks
                    << " removed_keyframe="<<marginal.removedKeyframe<<" landmarks_before="<<marginal.landmarksBefore
                    << " landmarks_after="<<marginal.landmarksAfter<<" retired_mature="<<marginal.retiredMature
                    << " retired_seeds="<<marginal.retiredSeeds<<" retired_mature_with_live_views="<<marginal.retiredMatureWithLiveViews;
                if(marginal.formation.evaluated) {
                    const auto& d=marginal.formation;
                    LOG(INFO)<<"[PriorFormation] frame="<<pendingFrame_->id()<<" policy="
                        <<(marginal.policy==backend::MarginalizationPolicy::MARGIN_OLD?"MARGIN_OLD":"MARGIN_SECOND_NEW")
                        <<" removed="<<marginal.removed.value()<<" visual_factors="<<d.visualFactors<<" imu_factors="<<d.imuFactors
                        <<" other_factors="<<d.otherFactors<<" incoming_reference_norm="<<d.incomingReferenceNorm
                        <<" incoming_current_norm="<<d.incomingCurrentNorm<<" robust_linearization_cost="<<d.robustCost
                        <<" linearized_squared_norm="<<d.linearizedSquaredNorm<<" eliminated_reduction="<<d.eliminatedReduction
                        <<" new_reference_norm="<<d.newReferenceNorm<<" quadratic_constant_offset="<<d.quadraticConstantOffset
                        <<" retained_gradient_norm="<<d.retainedGradientNorm<<" dropped_gradient_norm="<<d.droppedGradientNorm
                        <<" eigen_cutoff="<<d.eigenCutoff<<" prior_rank="<<marginal.priorRank<<" retained_dim="<<marginal.retainedDimension;
                }
                size_t samples=0;
                for(const auto& event:marginal.trackTransitions) {
                    // Full traces are opt-in. Sample two recurring identities
                    // every 30 frames at normal verbosity to bound log overhead.
                    const bool sampled=pendingFrame_->id()%30==0 && samples<2 && (event.resets>1 || event.demotions>1);
                    if(!VLOG_IS_ON(1) && !sampled) continue;
                    if(sampled) ++samples;
                    LOG(INFO)<<"[LandmarkLifecycle] frame="<<pendingFrame_->id()<<" landmark="<<event.id.value()
                        <<" action="<<event.action<<" reason="<<event.reason
                        <<" old_anchor="<<event.oldAnchor.frameId<<" old_camera="<<event.oldAnchor.cameraIndex
                        <<" new_anchor="<<event.newAnchor.frameId<<" new_camera="<<event.newAnchor.cameraIndex
                        <<" initializations="<<event.initializations<<" resets="<<event.resets<<" demotions="<<event.demotions
                        <<" previous_transition="<<event.previousTransitionFrame<<" surviving_views="<<event.survivingViews
                        <<" point_shift_m="<<event.pointShift<<" max_retained_nis="<<event.maxRetainedNis
                        <<" transaction=accepted";
                }
                std::map<std::string,size_t> reasons;
                size_t retiredSeedCount=0,seedWithoutViews=0,shortSeeds=0,seedEpochSum=0;
                for(const auto& retired:marginal.retirements) {
                    ++reasons[retired.reason];
                    if(!retired.initialized) {
                        ++retiredSeedCount; seedEpochSum+=retired.observedEpochs;
                        if(retired.observedEpochs<=2) ++shortSeeds;
                        if(!retired.survivingLive && !retired.survivingAbsorbed && !retired.survivingTracking) ++seedWithoutViews;
                    }
                    VLOG(1)<<"[LandmarkRetire] frame="<<pendingFrame_->id()<<" landmark="<<retired.id.value()
                        <<" anchor_frame="<<retired.anchor.frameId<<" anchor_camera="<<retired.anchor.cameraIndex
                        <<" initialized="<<retired.initialized<<" surviving_live="<<retired.survivingLive
                        <<" surviving_absorbed="<<retired.survivingAbsorbed<<" surviving_tracking="<<retired.survivingTracking
                        <<" observed_epochs="<<retired.observedEpochs<<" reason="<<retired.reason;
                }
                for(const auto& reason:reasons) LOG(INFO)<<"[LandmarkRetireSummary] frame="<<pendingFrame_->id()<<" reason="<<reason.first<<" count="<<reason.second;
                if(retiredSeedCount && (VLOG_IS_ON(1) || pendingFrame_->id()%30==0))
                    LOG(INFO)<<"[SeedRetire] frame="<<pendingFrame_->id()<<" policy="
                        <<(marginal.policy==backend::MarginalizationPolicy::MARGIN_OLD?"MARGIN_OLD":"MARGIN_SECOND_NEW")
                        <<" retired="<<retiredSeedCount<<" no_surviving_views="<<seedWithoutViews
                        <<" invalid_remaining_views="<<retiredSeedCount-seedWithoutViews
                        <<" at_most_two_epochs="<<shortSeeds<<" mean_observed_epochs="<<double(seedEpochSum)/retiredSeedCount;
            }
            const auto publicationStarted=std::chrono::steady_clock::now();
            commitLidar(step);
            const auto commitMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-publicationStarted).count();
            publishStep(step);
            const double publicationMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-publicationStarted).count();
            if(VLOG_IS_ON(1) || elapsed>200 || publicationMs>200 || step.snapshot->revision==1 || step.snapshot->revision%30==0)
                LOG(INFO)<<"[Timing][Backend] frame="<<pendingFrame_->id()<<" gate_ms="<<step.solve.gatingMs
                    <<" solve_mode="<<(conditional?"motion":lightweight?"lightweight":"full")<<" lightweight_fallback="<<lightweightFallback
                    <<" pre_nis_skipped="<<step.solve.preNisSkipped<<" pre_nis_ms="<<step.solve.preNisMs
                    <<" post_nis_ms="<<step.solve.postNisMs
                    <<" residual_stats_ms="<<step.solve.residualStatisticsMs
                    <<" gate_setup_ms="<<step.solve.gateSetupMs<<" solve_validation_ms="<<step.solve.validationMs
                    <<" solve_checkpoint_ms="<<step.solve.checkpointMs<<" input_validation_ms="<<step.inputValidationMs
                    <<" window_checkpoint_ms="<<step.checkpointMs<<" maintenance_ms="<<step.maintenanceMs
                    <<" outgoing_ms="<<step.outgoingMs<<" receipt_ms="<<step.receiptMs
                    <<" build_ms="<<step.solve.problemBuildMs<<" ceres_ms="<<step.solve.ceresMs
                    <<" marginalize_linearize_ms="<<(step.marginalization?step.marginalization->linearizeMs:0)
                    <<" marginalize_problem_ms="<<(step.marginalization?step.marginalization->linearization.setupMs:0)
                    <<" marginalize_evaluate_ms="<<(step.marginalization?step.marginalization->linearization.evaluateMs:0)
                    <<" marginalize_normal_ms="<<(step.marginalization?step.marginalization->linearization.normalMs:0)
                    <<" marginalize_gpu_factors="<<(step.marginalization && step.marginalization->linearization.gpuFactors)
                    <<" marginalize_gpu_normal="<<(step.marginalization && step.marginalization->linearization.gpuNormal)
                    <<" marginalize_gpu_schur="<<(step.marginalization && step.marginalization->linearization.gpuSchur)
                    <<" marginalize_gpu_eigen="<<(step.marginalization && step.marginalization->linearization.gpuEigen)
                    <<" marginalize_normal_threads="<<(step.marginalization?step.marginalization->linearization.normalThreads:0)
                    <<" marginalize_reused_cols="<<(step.marginalization?step.marginalization->linearization.reusedPriorColumns:0)
                    <<" marginalize_sqrt_schur="<<(step.marginalization && step.marginalization->linearization.squareRootSchur)
                    <<" marginalize_schur_ms="<<(step.marginalization?step.marginalization->schurMs:0)
                    <<" marginalize_prior_ms="<<(step.marginalization?step.marginalization->priorMs:0)
                    <<" marginalize_copy_ms="<<(step.marginalization?step.marginalization->topologyCopyMs:0)
                    <<" marginalize_validate_ms="<<(step.marginalization?step.marginalization->topologyValidationMs:0)
                    <<" marginalize_ms="<<step.marginalizationMs<<" snapshot_ms="<<step.snapshotMs
                    <<" step_ms="<<elapsed<<" publish_ms="<<publicationMs
                    <<" map_commit_ms="<<commitMs<<" publish_output_ms="<<(publicationMs-commitMs);
        }
        catch (...) { optimizationError_ = std::current_exception(); }
    }
    // 把接受快照转换到外部 State、维护历史并计算跟踪质量，随后生成不可变输出副本。
    // 联合估计的重力方向仍是物理状态，输出使用固定估计世界；不逐帧旋转旧轨迹掩盖高度变化。
    void ThreadedSlam::publishStep(const backend::StepReport& step) {
        const auto& snapshot = *step.snapshot; const StateId current(pendingFrame_->id());
        const ImuMeasurementDeque noSamples;
        const auto convert = [&](const backend::StateEstimate& value) {
            const auto samples = imuByFrame_.find(value.id); const auto gyro = gyroByFrame_.find(value.id);
            return pipeline::sensorState(value, parameters_.imu.T_BS, samples == imuByFrame_.end() ? noSamples : samples->second,
                gyro == gyroByFrame_.end() ? Eigen::Vector3d::Zero() : Eigen::Vector3d(gyro->second - value.speedBias.segment<3>(3)));
            };
        const auto remember = [&](const backend::StateEstimate& value) {
            auto state = convert(value); state.previousImuMeasurements.clear(); localHistory_[state.id] = state;
            };
        if (step.retiredState) remember(*step.retiredState);
        for (const auto& state : snapshot.states) remember(state);
        for (auto id : step.retiredLandmarks) pointHistory_.erase(id.value());
        for (const auto& point : step.retiredVisualPoints) pointHistory_[point.id] = point;
        const auto activeMap = pipeline::mapPoints(snapshot); for (const auto& point : *activeMap) pointHistory_[point.id] = point;
        const auto sensorExtrinsics = pipeline::cameraExtrinsics(snapshot, parameters_.nCameraSystem, parameters_.imu.T_BS);
        if (global_) {
            std::vector<kinematics::Transformation> bodyExtrinsics;
            for (const auto& extrinsic : sensorExtrinsics) bodyExtrinsics.push_back(parameters_.imu.T_BS * extrinsic);
            std::string error;
            try {
                const auto frame = estimator_.multiFrame(current);
                if (!global_->ingest(step, frame, pendingImu_, bodyExtrinsics, pendingAssociation_.trackingAccepted, error)) setError(error);
            }
            catch (const std::exception& e) { setError(std::string("Accepted local state; global update failed: ") + e.what()); }
        }
        auto updates = std::make_shared<pipeline::StateHistory>();
        const auto output = [&](const backend::StateEstimate& value) {
            const auto estimate = global_ ? global_->estimate(value.id) : value; auto state = convert(estimate);
            state.isOnlineExtrinsics = parameters_.camera.online_calibration.do_extrinsics;
            if (state.isOnlineExtrinsics) for (size_t c = 0; c < sensorExtrinsics.size(); ++c) state.extrinsics[c] = sensorExtrinsics[c];
            for (const auto& landmark : snapshot.landmarks) {
                bool sees = false; for (const auto& o : landmark.observations) sees = sees || o.key.frameId == value.id.value();
                if (sees) for (const auto& o : landmark.observations) if (o.key.frameId != value.id.value()) state.covisibleFrameIds.insert(StateId(o.key.frameId));
            }
            (*updates)[state.id] = state; auto history = state; history.previousImuMeasurements.clear(); outputHistory_[state.id] = std::move(history);
            };
        if (global_ && global_->lastLoopClosed()) for (const auto& value : global_->estimates()) output(value);
        else { if (step.retiredState) output(*step.retiredState); for (const auto& value : snapshot.states) output(value); }
        // 重力方向随联合状态一起发布，只赋给接受快照对应输出，不重新定义历史坐标系。
        if(snapshot.estimatesGravityDirection) {
            // Gravity remains a joint physical state. Output uses the fixed estimator world.
            for(auto& item:*updates) item.second.gravityDirection=snapshot.gravityDirection;
            LOG(INFO)<<std::setprecision(17)<<"[GravityDirection] frame="<<current.value()
                <<" direction_M="<<snapshot.gravityDirection.transpose()<<" magnitude="<<parameters_.imu.g
                <<" tilt_deg="<<std::acos(std::clamp(snapshot.gravityDirection.z(),-1.0,1.0))*180.0/3.141592653589793;
            if(current.value()%30==0) {
                const auto& prior=estimator_.window().graph().prior;
                double columns=0,poseCross=0,velocityCross=0,gyroCross=0,accelCross=0;
                int gravityColumn=-1,offset=0;
                if(prior) {
                    for(size_t i=0;i<prior->keys().size();++i) {
                        if(prior->keys()[i]==backend::BlockKey::gravityDirection()) gravityColumn=offset;
                        offset+=prior->tangentSizes()[i];
                    }
                    if(gravityColumn>=0) {
                        const auto& A=prior->squareRootInformation();columns=A.middleCols(gravityColumn,2).norm();offset=0;
                        for(size_t i=0;i<prior->keys().size();++i) {
                            const int width=prior->tangentSizes()[i];
                            const Eigen::MatrixXd cross=A.middleCols(gravityColumn,2).transpose()*A.middleCols(offset,width);
                            if(prior->keys()[i].kind==backend::BlockKind::Pose) poseCross=std::max(poseCross,cross.norm());
                            if(prior->keys()[i].kind==backend::BlockKind::SpeedBias) {
                                velocityCross=std::max(velocityCross,cross.leftCols(3).norm());
                                gyroCross=std::max(gyroCross,cross.middleCols(3,3).norm());accelCross=std::max(accelCross,cross.rightCols(3).norm());
                            }
                            offset+=width;
                        }
                    }
                }
                LOG(INFO)<<"[GravityPrior] frame="<<current.value()<<" retained="<<(gravityColumn>=0)
                    <<" direction_columns_norm="<<columns<<" cross_pose="<<poseCross<<" cross_velocity="<<velocityCross
                    <<" cross_gyro_bias="<<gyroCross<<" cross_accel_bias="<<accelCross;
            }
        }
        Publication publication; publication.states = updates; publication.state = updates->at(current); publication.points = activeMap;
        if (global_) for (auto& point : *publication.points) {
            const auto landmark = std::find_if(snapshot.landmarks.begin(), snapshot.landmarks.end(), [&](const auto& p) {return p.metadata.id.value() == point.id; });
            if (landmark != snapshot.landmarks.end()) point.point.head<3>() = global_->correctPoint(StateId(landmark->metadata.anchor.frameId), point.point.head<3>());
        }
        auto& tracking = publication.tracking; tracking.segment=segment_; tracking.id = current; tracking.isKeyframe = publication.state.isKeyframe;
        tracking.isLidarKeyframe = lidarSupportedThisStep_; tracking.recognisedPlace = global_ && global_->lastLoopClosed(); tracking.isFullGraphOptimising = false;
        // 发布质量使用后验成熟 live 观测的网格覆盖；与前端把种子也计入的 quality 是两种口径。
        const double coverage = pipeline::trackingCoverage(*pendingFrame_, snapshot);
        tracking.trackingQuality = !pendingAssociation_.trackingAccepted || coverage < 0.01 ? TrackingQuality::Lost :
            (coverage < 0.3 ? TrackingQuality::Marginal : TrackingQuality::Good);
        if(lidarMatchesThisStep_ && tracking.trackingQuality!=TrackingQuality::Good)
            tracking.trackingQuality=lidarSupportedThisStep_?TrackingQuality::Good:TrackingQuality::Marginal;
        for (auto it = snapshot.states.rbegin(); it != snapshot.states.rend(); ++it) if (it->keyframe) { tracking.currentKeyframeId = it->id; break; }
        if (snapshot.revision==1 || tracking.trackingQuality!=latestTracking_.trackingQuality) {
            if (tracking.trackingQuality==TrackingQuality::Lost && snapshot.revision>1)
                LOG(WARNING) << "[Tracking] frame=" << current.value() << " quality=lost; visual_consensus="
                    << pendingAssociation_.trackingAccepted << " coverage=" << coverage << " inliers=" << pendingAssociation_.inliers
                    << " lidar_rank=" << lidarRankThisStep_ << " lidar_inliers=" << lidarMatchesThisStep_;
            else LOG(INFO) << "[Tracking] frame=" << current.value() << " quality=" << trackingName(tracking.trackingQuality)
                << " coverage=" << coverage << " inliers=" << pendingAssociation_.inliers
                << " lidar_rank=" << lidarRankThisStep_ << " lidar_inliers=" << lidarMatchesThisStep_;
        }
        if (snapshot.revision==1 || snapshot.revision%30==0)
            LOG(INFO) << std::setprecision(12) << "[VIO] frame=" << current.value() << " t_ns=" << publication.state.timestamp.toNSec()
                << " quality=" << trackingName(tracking.trackingQuality) << " keyframe=" << tracking.isKeyframe
                << " keypoints=" << pendingFrame_->numKeypoints() << " inliers=" << pendingAssociation_.inliers
                << " map_points=" << activeMap->size() << " position_W=" << publication.state.T_WS.r().transpose()
                << " speed_mps=" << publication.state.v_W.norm();
        if (tracking.recognisedPlace) LOG(INFO) << "[Loop] Verified loop closure applied; frame=" << current.value();
        const bool visualSupport=pendingAssociation_.metricPose && pendingAssociation_.trackingAccepted && coverage>=0.01;
        if(visualSupport) lastMotionSupport_=publication.state.timestamp;
        // Delayed scans support only their actual interval, not the later processing time.
        else if(lastLidarSupport_ && (!lastMotionSupport_ || *lastMotionSupport_<*lastLidarSupport_))
            lastMotionSupport_=lastLidarSupport_;
        latestTracking_ = tracking;
        queuePublication(publication);
        try { prepareVisualization(publication, step); }
        catch (const std::exception& e) { setError(std::string("Visualization failed: ") + e.what()); }
    }
    // 把完整接受结果交给发布消费者；消费者不能再访问正在被下一轮修改的图。
    void ThreadedSlam::queuePublication(Publication publication) {
        if (blocking_) publicationQueue_.PushBlockingIfFull(publication, 1);
        else if (publicationQueue_.PushNonBlockingDroppingIfFull(publication, 3)) setError("Output queue overrun: oldest publication dropped");
    }
    // 从接受快照与已有特征副本打包绘图数据，避免绘图线程持有优化器内部指针。
    // 调试轨迹/匹配是显示材料，不能反过来成为本轮几何验收依据。
    void ThreadedSlam::refreshLidarMapView(const Time& stamp,bool points) {
        if(lidarMapView_ && (!lidarMapViewDirty_ ||
           (!lidarMapView_->empty() && (stamp-*lidarMapViewTime_).toSec()<0.5))) return;
        const auto started=std::chrono::steady_clock::now();
        lidarMapView_=std::make_shared<const std::vector<Eigen::Vector3f>>(
            points?lidarMap_->mapPoints(150000):lidarMap_->voxelCenters(30000));
        lidarMapViewTime_=stamp;
        lidarMapViewDirty_=false;
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        if(ms>20 || VLOG_IS_ON(1)) LOG(INFO)<<"[Timing][MapView] snapshot_ms="<<ms<<" points="<<lidarMapView_->size();
    }

    void ThreadedSlam::prepareVisualization(const Publication& publication, const backend::StepReport& step) {
        if (!visualizationOutput_) return;
        const auto& snapshot=*step.snapshot;
        auto data = std::make_shared<ViVisualizer::VisualizationData>();
        data->acceptedFrame=publication.state.id.value(); data->T_WS=publication.state.T_WS;
        data->timestamp = publication.state.timestamp;
        data->segment=publication.tracking.segment;
        data->velocityWorld = publication.state.v_W;
        data->gyroBias = publication.state.b_g;
        data->accelBias = publication.state.b_a;
        data->angularVelocitySensor = publication.state.omega_S;
        data->activeMap = publication.points;
        if(lidarViewThisStep_) {
            if(!lidarCommit_.valid()) {
                refreshLidarMapView(publication.state.timestamp,visualizationOutput_->wantsLidarPointClouds());
                lidarViewThisStep_->map=lidarMapView_;
                lidarViewThisStep_->mapVoxelCount=lidarMap_->size();
            }
            if(!lidarViewThisStep_->anchorTime && !snapshot.states.empty())
                lidarViewThisStep_->origin=snapshot.states.back().T_WB.r();
            data->lidarDebug=std::move(lidarViewThisStep_);
        }
        data->isKeyframe = publication.state.isKeyframe; data->recognisedPlace = publication.tracking.recognisedPlace;
        data->trackingQuality = publication.tracking.trackingQuality == TrackingQuality::Good ? ViVisualizer::VisualizationData::TrackingQuality::Good :
            (publication.tracking.trackingQuality == TrackingQuality::Marginal ? ViVisualizer::VisualizationData::TrackingQuality::Marginal : ViVisualizer::VisualizationData::TrackingQuality::Lost);
        if (parameters_.output.display_overhead || (visualizationOutput_ && visualizationOutput_->wantsTrajectory())) {
            const size_t stride=std::max<size_t>(1,(localHistory_.size()+7999)/8000); size_t i=0;
            for(const auto& state:localHistory_) {
                if(i++%stride && state.first!=publication.state.id) continue;
                data->trajectory.push_back({state.first.value(),state.second.T_WS.r(),state.second.isKeyframe,state.second.timestamp.toNSec()});
            }
            for(const auto& state:snapshot.states)
                data->window.push_back({state.id.value(),(state.T_WB*parameters_.imu.T_BS).r(),state.keyframe});
        }
        VisualizationJob job{data,{},{}};
        if(parameters_.output.display_matches) {
            data->activeLandmarksByCamera=step.solve.activeLandmarksByCamera;
            data->featureDebug=pendingFeatureDebug_;
            data->T_SCi=pipeline::cameraExtrinsics(snapshot,parameters_.nCameraSystem,parameters_.imu.T_BS);
            job.frame=pendingFrame_;
            job.snapshot=step.snapshot;
        }
        visualizationQueue_.PushNonBlockingDroppingIfFull(job,2);
    }
    // The bounded consumer owns its image/feature copy. Use the same accepted
    // revision for local landmark coordinates, even after the writer advances.
    void ThreadedSlam::finishVisualization(const VisualizationJob& job) {
        if(!job.frame) return;
        auto& data=job.data;
        const auto& snapshot=*job.snapshot;
        auto frame=backend::FrameStore::copyMeasurements(*job.frame,true);
        for(size_t c=0;c<frame->numFrames();++c) for(size_t k=0;k<frame->numKeypoints(c);++k) {
            frame->setLandmarkId(c,k,0);
            frame->setLandmark(c,k,Eigen::Vector4d::Zero(),false);
        }
        std::map<uint64_t,const MapPoint*> points;
        for(const auto& point:*data->activeMap) points.emplace(point.id,&point);
        for(const auto& landmark:snapshot.landmarks) {
            const auto& m=landmark.metadata;
            Eigen::Vector4d local=Eigen::Vector4d::Zero();
            if(landmark.pointWorld) { local.head<3>()=*landmark.pointWorld; local[3]=1; }
            for(const auto& view:landmark.observations) if(view.key.frameId==frame->id()) {
                const auto& key=view.key;
                frame->setLandmarkId(key.cameraIndex,key.keypointIndex,m.id.value());
                frame->setLandmark(key.cameraIndex,key.keypointIndex,local,m.initialized);
            }
            if (m.initialized && landmark.pointWorld && landmark.pointWorld->allFinite()) ++data->windowMature3d;
            data->trackLifecycles.emplace(m.id.value(),ViVisualizer::VisualizationData::TrackLifecycle{
                m.initializationCount,m.resetCount,m.demotionCount,m.lastResetFrame});
        }
        data->currentFrames=frame;
        for (size_t c = 0; c < frame->numFrames(); ++c) for (size_t k = 0; k < frame->numKeypoints(c); ++k) {
            Observation observation{}; observation.classification = -1; observation.frameId = frame->id(); observation.cameraIdx = c; observation.keypointIdx = k;
            frame->getKeypoint(c, k, observation.keypointMeasurement); frame->getKeypointSize(c, k, observation.keypointSize);
            observation.landmarkId = data->currentFrames->landmarkId(c, k); observation.landmark_W.setZero(); observation.isInitialized = false;
            const auto point = points.find(observation.landmarkId);
            if (point != points.end()) { observation.landmark_W = point->second->point; observation.isInitialized = true; }
            data->observations.push_back(std::move(observation));
        }
    }
    // 独立消费接受结果并调用用户回调；回调配置应在运行前完成，异常由流水线保存处理。
    void ThreadedSlam::publishingLoop() {
        const auto publish = [&](const Publication& p) {
            if (optimisedGraphCallback_) try { optimisedGraphCallback_(p.state, p.tracking, p.states, p.points); }
            catch (const std::exception& e) { setError(std::string("Output callback failed: ") + e.what()); }
            catch (...) { setError("Unknown output callback exception"); }
        };
        Publication p; while (publicationQueue_.PopBlocking(&p)) publish(p);
        while (publicationQueue_.PopNonBlocking(&p)) publish(p);
    }
    // 独立消费绘图副本并调用输出后端；慢绘图通过有界队列与估计计算隔离。
    void ThreadedSlam::visualizationLoop() {
        const auto present = [this](ViVisualizer::Output* output, const ViVisualizer::VisualizationData& data) {
            if (!output) return;
            try { output->present(data); }
            catch (const std::exception& e) { setError(std::string("Visualization output failed: ") + e.what()); }
            catch (...) { setError("Unknown visualization output exception"); }
        };
        VisualizationJob job;
        // The accepted snapshot may be queued just before shutdown.
        while (visualizationQueue_.PopBlocking(&job) || visualizationQueue_.PopNonBlocking(&job)) {
            try {
                finishVisualization(job);
                present(visualizationOutput_.get(), *job.data);
            } catch(const std::exception& e) { setError(std::string("Visualization failed: ")+e.what()); }
            catch(...) { setError("Unknown visualization preparation exception"); }
            job={};
        }
    }
    // 关闭顺序必须同时考虑阻塞的生产者、优化工作线程和两个输出消费者。
    // 先设 stopping_ 拒绝新增输入，排空并等待优化，再 Shutdown 各队列唤醒阻塞者，最后 join 输出消费者。
    void ThreadedSlam::stopThreading() {
        const auto self = std::this_thread::get_id();
        if ((publishingThread_.joinable() && publishingThread_.get_id() == self) || writer_.onWorker()
            || (visualizationThread_.joinable() && visualizationThread_.get_id() == self)) throw Exception("Stop/export must run on the control thread");
        if (stopping_.exchange(true)) return;
        LOG(INFO) << "[VIO] Stopping input and draining processing workers";
        try {
            while (processFrame()) {}
            if (optimizationTask_.valid()) { optimizationTask_.get(); finishOptimization(); }
        }
        catch (const std::exception& e) { setError(e.what()); }
        catch (...) { setError("Unknown exception while stopping the pipeline"); }
        if (optimizationTask_.valid()) optimizationTask_.get();
        if(stagingRetirement_.valid()) stagingRetirement_.wait();
        nextCandidate_={};
        finishLidarCommit();
        writer_.shutdown();
        features_.shutdown();
        background_.shutdown();
        shutdown_ = true; epochQueue_.Shutdown(); imuQueue_.Shutdown();
        publicationQueue_.Shutdown(); visualizationQueue_.Shutdown();
        if (publishingThread_.joinable()) publishingThread_.join();
        if (visualizationThread_.joinable()) visualizationThread_.join();
        if(lidarFrontend_ && lidarMap_) {
            const auto stats=lidarFrontend_->statistics();
            LOG(INFO)<<"[LiDAR][Summary] scans="<<stats.scans<<" factor_updates="<<lidarFactorUpdates_
                <<" map_commits="<<lidarMapCommits_<<" map_voxels="<<lidarMap_->size()
                <<" pool_bytes="<<lidarMap_->statistics().poolBytes<<" peak_pool_bytes="<<lidarMap_->statistics().peakPoolBytes
                <<" pool_capacity="<<lidarMap_->statistics().capacity<<" pressure_events="<<lidarMap_->statistics().pressureEvents
                <<" skipped_groups="<<lidarMap_->statistics().skippedGroups<<" evicted_nodes="<<lidarMap_->statistics().evictedNodes
                <<" expired_intervals="<<lidarExpired_<<" pending_intervals="<<lidarIntervals_.size()
                <<" out_of_order_scans="<<stats.outOfOrderScans<<" late_points="<<stats.latePoints
                <<" overflow_points="<<stats.overflowPoints;
            if(!faulted_ && parameters_.lidar->online_calibration.enabled()) {
                const auto estimate=lidarCalibration();
                LOG(INFO)<<"[LiDAR][CalibrationSummary] rotation_updates="<<lidarRotationUpdates_
                    <<" translation_updates="<<lidarTranslationUpdates_<<" td_updates="<<lidarTimeUpdates_
                    <<" td_lidar_s="<<estimate.offsetSeconds<<" p_BL_m="<<estimate.T_BL.r().transpose()
                    <<" q_BL_xyzw="<<estimate.T_BL.q().coeffs().transpose();
            }
        }
        featureDebugFrames_.clear(); pendingFeatureDebug_.reset();
        LOG(INFO) << "[VIO] Stopped; trajectory_states=" << outputHistory_.size() << " terminal_fault=" << faulted_.load()
            << " queue_dropped_images=" << droppedCameraPackets_.load(std::memory_order_relaxed)
            << " queue_dropped_IMU=" << droppedImuSamples_.load(std::memory_order_relaxed) << " startup_dropped_images=" << startupImageDrops_;
    }
    // 在停线程后的稳定历史上导出轨迹；这是接受结果的文件表示，不是逐帧预测日志。
    void ThreadedSlam::writeFinalTrajectoryCsv() {
        stopThreading();
        if(trajectoryFile_.empty()) return;
        const auto path=std::filesystem::u8path(trajectoryFile_);
        for(size_t i=0;i<completedSegments_.size();++i) {
            const auto part=path.parent_path()/std::filesystem::u8path(path.stem().u8string()+".segment-"
                +std::to_string(i)+path.extension().u8string());
            if(!pipeline::writeTrajectory(part.u8string(),completedSegments_[i],rpg_))
                throw Exception("Trajectory segment export failed");
            LOG(INFO)<<"[Output] Previous segment="<<i<<" path="<<part.u8string();
        }
        if(!pipeline::writeTrajectory(trajectoryFile_,outputHistory_,rpg_)) throw Exception("Trajectory CSV write failed");
        if (!trajectoryFile_.empty()) LOG(INFO) << "[Output] Trajectory saved; states=" << outputHistory_.size() << " path=" << trajectoryFile_;
    }
    // 导出接受的视觉地图，包含当前窗口及保留历史；文件写出失败通过返回值交给应用处理。
    bool ThreadedSlam::saveMap() {
        stopThreading(); if (mapFile_.empty()) return false;
        MapPointVector points;
        if (global_) points = global_->mapPoints(); else for (const auto& point : pointHistory_) points.push_back(point.second);
        const bool saved=pipeline::writeMap(mapFile_, points);
        if (saved) LOG(INFO) << "[Output] Map saved; points=" << points.size() << " path=" << mapFile_;
        else LOG(ERROR) << "[Output] Map write failed; path=" << mapFile_;
        return saved;
    }
    // 将 LiDAR 局部地图导出为文件；VIO 模式下没有相应地图支持。
    bool ThreadedSlam::saveLidarMap(const std::string& path) {
        stopThreading();
        if(!lidarMap_) return false;
        std::ofstream file(std::filesystem::u8path(path));
        if(!file) return false;
        file<<std::setprecision(12)<<"x,y,z\n";
        for(const auto& local:lidarMap_->planeCenters()) {
            const Eigen::Vector3d point=local;
            file<<point.x()<<','<<point.y()<<','<<point.z()<<'\n';
        }
        return bool(file);
    }
    // 把独立全局图的校正结果合并进输出历史；不反向改写局部边缘化先验。
    void ThreadedSlam::updateGlobalHistory() {
        if (!global_) return;
        const auto extrinsics = global_->cameraExtrinsics();
        for (const auto& body : global_->estimates()) {
            const auto gyro = gyroByFrame_.find(body.id);
            auto state = pipeline::sensorState(body, parameters_.imu.T_BS, {}, gyro == gyroByFrame_.end() ? Eigen::Vector3d::Zero() : Eigen::Vector3d(gyro->second - body.speedBias.segment<3>(3)));
            state.isOnlineExtrinsics = parameters_.camera.online_calibration.do_extrinsics || parameters_.camera.online_calibration.do_extrinsics_final_ba;
            if (state.isOnlineExtrinsics) for (size_t c = 0; c < extrinsics.size(); ++c) state.extrinsics[c] = parameters_.imu.T_BS.inverse() * extrinsics[c];
            outputHistory_[body.id] = std::move(state);
        }
    }
    // 显式结束后的全局优化入口，不属于每图像帧的实时滑窗求解。
    void ThreadedSlam::doFinalBa() {
        stopThreading();
        if (!global_) throw Exception("Enable do_final_ba before collection to retain original historical measurements");
        LOG(INFO) << "[Backend] Starting final bundle adjustment";
        const auto& calibration = parameters_.camera.online_calibration; std::string error;
        if (!global_->bundleAdjust(100, parameters_.estimator.realtime_num_threads + parameters_.estimator.full_graph_num_threads,
            calibration.do_extrinsics_final_ba ? calibration.sigma_r_final_ba : 0,
            calibration.do_extrinsics_final_ba ? calibration.sigma_alpha_final_ba : 0, error)) throw Exception(error);
        updateGlobalHistory();
        LOG(INFO) << "[Backend] Final bundle adjustment completed; trajectory_states=" << outputHistory_.size();
        if (optimisedGraphCallback_ && !outputHistory_.empty()) {
            auto states = std::make_shared<pipeline::StateHistory>(outputHistory_);
            auto points = std::make_shared<MapPointVector>(global_->mapPoints());
            latestTracking_.id = states->rbegin()->first; latestTracking_.isKeyframe = states->rbegin()->second.isKeyframe;
            optimisedGraphCallback_(states->rbegin()->second, latestTracking_, states, points);
        }
    }
} // namespace cgmli
