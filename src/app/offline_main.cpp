/**
 * 【中文阅读导航】
 * 离线程序入口与生命周期管理。
 * 读取配置后选择 BIN 或 CSV 数据源，连接输入回调、估计器及可视化。
 * 生产者只负责送数据；控制线程调用 processFrame，退出时先解除阻塞再 join。
 * 本文件的进度/墙钟时间不是传感器时间，accepted_updates 也不是几何内点数量。
 */
#include "CsvOffline.hpp"
#include <offline/HiltiDatasetReader.hpp>
#include <common/ViParametersReader.hpp>
#include <pipeline/ThreadedSlam.hpp>
#ifdef CGMLI_ENABLE_SLAMVIZ
#include <visualization/SlamVizVisualizationOutput.hpp>
#endif
#include <glog/logging.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <thread>
#include <mutex>
#include <memory>
#include <ctime>
#include <string>
#include <vector>

namespace {
namespace fs=std::filesystem;
using namespace cgmli::offline;

fs::path localLogRoot(int argc,char** argv) {
    if(const char* directory=std::getenv("CGMLI_LOG_DIR"))
        if(*directory) return fs::absolute(fs::u8path(directory));
    // Locate the checkout from the supplied estimator file, executable or CWD.
    // This keeps VS launches and command-line launches in the same log folder.
    std::vector<fs::path> starts;
    if(argc>=3 && std::string(argv[1]).rfind("--",0)!=0) starts.push_back(fs::absolute(fs::u8path(argv[1])).parent_path());
    starts.push_back(fs::absolute(fs::u8path(argv[0])).parent_path());
    starts.push_back(fs::current_path());
    for(auto directory:starts) for(;;) {
        if(fs::is_directory(directory/"src"/"frontend") && fs::is_directory(directory/"config")) return directory/"logs";
        const auto parent=directory.parent_path(); if(parent==directory || parent.empty()) break;
        directory=parent;
    }
    return fs::absolute(fs::u8path(argv[0])).parent_path()/"logs"; // Standalone deployment.
}

/// A glog sink rather than stderr redirection: preserve console output and write
/// every severity to one native-path file, including paths containing Chinese.
/// glog calls send() from arbitrary workers while holding its own locks; never
/// call LOG/CHECK or estimator code here. A mutex protects the file and flush clock.
class LocalFileLog final : public google::LogSink {
public:
    LocalFileLog(const fs::path& root,int argc,char** argv) {
        fs::create_directories(root);
        const auto now=std::chrono::system_clock::now();
        const auto stamp=std::chrono::system_clock::to_time_t(now); std::tm calendar{};
#ifdef _WIN32
        localtime_s(&calendar,&stamp);
#else
        localtime_r(&stamp,&calendar);
#endif
        std::ostringstream name; name<<"run_"<<std::put_time(&calendar,"%Y%m%d_%H%M%S")<<'_'
            <<std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count()%1000;
        fs::path run;
        for(size_t serial=0;;++serial) {
            run=root/(name.str()+"_"+std::to_string(serial));
            if(fs::create_directory(run)) break; // Exclusive directory allocation across processes.
        }
        const auto file=fs::absolute(run/"slam.log");
        stream_.open(file,std::ios::binary);
        if(!stream_) throw std::runtime_error("Cannot create local log: "+file.u8string());
        // Publish before replay starts so a still-running process can be inspected.
        // UTF-8 manifest; previous run directories are retained unchanged.
        std::ofstream latest(root/"latest.txt",std::ios::binary|std::ios::trunc);
        latest<<file.u8string()<<'\n'; latest.close();
        if(!latest) throw std::runtime_error("Cannot write latest log pointer");
        std::ofstream metadata(run/"arguments.txt",std::ios::binary);
        for(int i=0;i<argc;++i) metadata<<i<<": "<<argv[i]<<'\n';
        metadata.close(); if(!metadata) throw std::runtime_error("Cannot save log arguments");
        lastFlush_=std::chrono::steady_clock::now();
        google::AddLogSink(this);
        LOG(INFO)<<"[Logging] file="<<file.u8string()<<" latest="<<(root/"latest.txt").u8string();
    }
    ~LocalFileLog() override {
        google::RemoveLogSink(this); // Wait for in-flight sink callbacks before closing storage.
        std::lock_guard<std::mutex> lock(mutex_); stream_.flush();
    }
    void send(google::LogSeverity severity,const char*,const char* filename,int line,
#ifdef CGMLI_GLOG_MESSAGE_TIME
        const google::LogMessageTime& timestamp,const char* message,size_t length) override {
#else
        const std::tm* timestamp,const char* message,size_t length) override {
#endif
        std::lock_guard<std::mutex> lock(mutex_);
        stream_<<google::LogSink::ToString(severity,filename,line,timestamp,message,length)<<'\n';
        const auto now=std::chrono::steady_clock::now();
        // Batch normal INFO writes to avoid disk flushes on every timing line.
        // Warnings/errors/fatal messages are made visible immediately.
        if(severity>=google::GLOG_WARNING || now-lastFlush_>=std::chrono::seconds(1)) {
            stream_.flush(); lastFlush_=now;
        }
        if(!stream_ && !writeFailureReported_) {
            writeFailureReported_=true;
            std::cerr<<"[Logging] Local file write failed; check disk space and permissions\n";
        }
    }
private:
    std::ofstream stream_;
    std::mutex mutex_;
    std::chrono::steady_clock::time_point lastFlush_;
    bool writeFailureReported_=false;
};

int inspect(const fs::path& path) {
    LOG(INFO) << "[Inspect] Reading and validating sensor records; dataset=" << path.u8string();
    HiltiBinReader reader(path); size_t images=0,imus=0,scans=0,points=0;
    for(size_t i=0;i<reader.records().size();++i) {
        const auto& record=reader.records()[i];
        if(record.camera>=0) { reader.readImage(i); ++images; }
        else if(record.kind==RecordKind::Imu) { reader.readImu(i); ++imus; }
        else { const auto scan=reader.readLidar(i); ++scans; points+=scan.points.size(); }
        if((i+1)%10000==0) LOG(INFO) << "[Inspect] Validated records=" << i+1;
    }
    LOG(INFO) << "[Inspect] Complete; images=" << images << " IMU=" << imus << " lidar_scans=" << scans << " valid_points=" << points;
    return 0;
}

// 创建转换数据读取器和估计器，注册回调，控制主循环推进并安全收尾。
// 生产者的 completion 仅反映输入进度，publications 反映接受状态数量。
int runHilti(const fs::path& config,const fs::path& dataset,const fs::path& output,
    cgmli::ViParameters& parameters, std::shared_ptr<cgmli::ViVisualizer::Output> visualization,
    const std::atomic<bool>* stop) {
    const auto started=std::chrono::steady_clock::now();
    LOG(INFO) << "[App] Hilti; config=" << config.u8string() << " dataset=" << dataset.u8string()
        << " output=" << output.u8string() << " verbosity=" << FLAGS_v;
    // 1. Construct the dataset producer.
    std::atomic<size_t> publications{0},trackingUpdates{0},lidarUpdates{0},lidarScans{0};
    if(!std::isfinite(parameters.camera.timestamp_tolerance) || parameters.camera.timestamp_tolerance<0
        || parameters.camera.timestamp_tolerance>0.05) throw std::runtime_error("Hilti timestamp_tolerance must be between 0 and 0.05 seconds");
    HiltiReaderOptions readerOptions;
    readerOptions.decodeLidarPoints=cgmli::usesLidar(parameters.mode);
    readerOptions.bundleToleranceNs=static_cast<int64_t>(std::llround(parameters.camera.timestamp_tolerance*1e9));
    if(cgmli::usesVision(parameters.mode)) {
        // Camera IDs follow calibration order; legacy Hilti topics remain the
        // fallback for configurations without source-topic metadata.
        cv::FileStorage file(config.u8string(),cv::FileStorage::READ);
        if(!file.isOpened()) throw std::runtime_error("Cannot reopen camera topic configuration");
        const auto cameras=file["cameras"];
        const size_t count=parameters.nCameraSystem.numCameras();
        if(count<1 || count>readerOptions.topics.cameras.size() || cameras.size()!=count)
            throw std::runtime_error("Offline camera configuration must contain one to four cameras");
        readerOptions.topics.cameraCount=count;
        for(size_t c=0;c<count;++c) {
            const auto topic=cameras[int(c)]["rostopic"];
            if(!topic.empty()) readerOptions.topics.cameras[c]=std::string(topic);
        }
    }
    HiltiDatasetReader datasetReader(dataset,parameters,readerOptions);
    fs::create_directories(output);

    // 2. Set up the estimator and its output callback before starting any input.
    cgmli::ThreadedSlam estimator(parameters,"",visualization); estimator.setBlocking(true);
    estimator.setFinalTrajectoryCsvFile((output/"trajectory.csv").u8string());
    estimator.setMapCsvFile((output/"map.csv").u8string());
    estimator.setOptimisedGraphCallback([&](const cgmli::State& state,const cgmli::TrackingState& tracking,
        std::shared_ptr<const cgmli::AlignedMap<cgmli::StateId,cgmli::State>>,std::shared_ptr<const cgmli::MapPointVector>) {
        if(!state.T_WS.T().allFinite()) throw std::runtime_error("Non-finite published pose");
        ++publications; if(tracking.trackingQuality!=cgmli::TrackingQuality::Lost) ++trackingUpdates;
        if(tracking.isLidarKeyframe) ++lidarUpdates;
    });

    // 3. Connect reader callbacks, as in the OKVIS synchronous application.
    datasetReader.setImuCallback([&](const cgmli::Time& t,const Eigen::Vector3d& acceleration,const Eigen::Vector3d& gyro) {
        return estimator.addImuMeasurement(t,acceleration,gyro);
    });

    datasetReader.setImagesCallback([&](const cgmli::Time& t,const std::map<size_t,cv::Mat>& images,const std::map<size_t,cgmli::Time>& originalTimes) {
        return estimator.addImagesWithTimestamps(t,images,originalTimes);
    });

    datasetReader.setLidarCallback([&](LidarScan&& scan) {
        ++lidarScans;
        return !readerOptions.decodeLidarPoints || estimator.addLidarScan(scan.timestampNs,std::move(scan.points));
    });

    LOG(INFO) << "[App] Hilti replay; slam_mode="<<cgmli::slamModeName(parameters.mode);
    bool cancelled=false;

    // 4. Stream on the reader worker. The caller owns any desktop window.
    const auto replayStarted=std::chrono::steady_clock::now();
    LOG(INFO)<<"[Timing][Startup] total_ms="<<std::chrono::duration<double,std::milli>(replayStarted-started).count();
    try {
        datasetReader.startStreaming(); int progress=-1,idleAtEof=0;
        auto lastProgress=std::chrono::steady_clock::now();
        const int drainLimit=2*(parameters.estimator.backend_max_retries+1)+4;
        while(datasetReader.isStreaming() || estimator.hasPendingWork()) {
            if(stop && stop->load()) { cancelled=true; break; }
            datasetReader.rethrowIfFailed();
            const bool processed=estimator.processFrame();
            if(estimator.hasFatalError()) throw std::runtime_error(estimator.lastError());
            const int next=int(datasetReader.completion()*100.0);
            const auto now=std::chrono::steady_clock::now();
            if(progress<0 || (next>progress && (next==100 || now-lastProgress>=std::chrono::seconds(5)))
                || now-lastProgress>=std::chrono::seconds(10)) {
                progress=next; lastProgress=now;
                LOG(INFO) << "[App] Progress=" << progress << "% accepted_updates=" << publications.load()
                    << " tracking_updates=" << trackingUpdates.load() << " lidar_scans=" << lidarScans.load()
                    << " elapsed_s=" << std::chrono::duration<double>(now-started).count();
                LOG(INFO)<<"[Timing][Replay] accepted_updates="<<publications.load()
                    <<" replay_elapsed_s="<<std::chrono::duration<double>(now-replayStarted).count();
            }
            // EOF does not mean the last optimization has committed. Retry/join
            // within the backend's configured bound instead of abandoning it.
            if(!datasetReader.isStreaming() && estimator.hasPendingWork() && !processed) {
                if(++idleAtEof>drainLimit) throw std::runtime_error("Final frame did not commit: "+estimator.lastError());
            } else idleAtEof=0;
            if(!processed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if(!cancelled && estimator.awaitingReinitialization())
            throw std::runtime_error("End of input during stationary reinitialization");
    } catch(...) {
        // Release blocking input callbacks before joining the dataset worker.
        datasetReader.requestStop(); estimator.stopThreading(); datasetReader.stopStreaming();
        if((estimator.hasFatalError() || estimator.awaitingReinitialization()) && publications.load()>0) {
            try {
                estimator.setFinalTrajectoryCsvFile((output/"trajectory_partial.csv").u8string());
                estimator.writeFinalTrajectoryCsv();
            } catch(const std::exception& e) {
                LOG(ERROR)<<"[App] Partial trajectory export failed: "<<e.what();
            }
        }
        throw;
    }

    datasetReader.requestStop(); estimator.stopThreading(); datasetReader.stopStreaming();
    datasetReader.rethrowIfFailed();

    // 5. Export only after input/optimization/publication workers have stopped.
    if(!cancelled && parameters.mode==cgmli::SlamMode::Vio && parameters.estimator.do_final_ba) estimator.doFinalBa();
    estimator.writeFinalTrajectoryCsv();
    if(!estimator.saveMap()) throw std::runtime_error("Map export failed");
    if(cgmli::usesLidar(parameters.mode) && !estimator.saveLidarMap((output/"lidar_local_map.csv").u8string()))
        throw std::runtime_error("LiDAR local map export failed");
    const auto& stats=datasetReader.statistics();
    LOG(INFO) << "[App] Replay finished; images=" << stats.imageObservations << " IMU=" << stats.imuSamples
        << " lidar_scans=" << lidarScans.load() << " uncovered_epochs=" << stats.uncoveredImagePackets
        << " unmatched_images=" << stats.grouping.unmatchedImages
        << " accepted_updates=" << publications.load() << " tracking_updates=" << trackingUpdates.load()
        << " lidar_updates="<<lidarUpdates.load()
        << " elapsed_s=" << std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    if(!cancelled && publications.load()==0) throw std::runtime_error("No accepted states; inspect [Init][IMU] rejection reasons in the log");
    if(!cancelled && trackingUpdates.load()==0) throw std::runtime_error("No successful sensor tracking; only inertial/bootstrap updates were accepted");
    LOG(INFO) << "[App] Completed successfully; output=" << output.u8string();
    return 0;
}

template <class Replay>
// 统一处理 headless/桌面显示：有窗口时 UI 主循环与回放线程分工，
// 异常先跨线程保存，退出时 join 后再在调用方重抛。
int runReplay(const fs::path& config,bool headless,bool forceViewer,bool offscreen,Replay replayInput) {
    cgmli::ViParameters parameters{};
    cgmli::ViParametersReader reader(config.u8string());
    if(!reader.getParameters(parameters)) throw std::runtime_error("Cannot read estimator configuration");
    // This executable owns OpenCV startup. Explicit camera/matching jobs
    // already run in parallel. Avoid a second team inside each resize/blur.
    // Do not change process-wide OpenCV state in the embeddable pipeline.
    cv::setNumThreads(1);
    auto& display=parameters.output;
    if(headless) display.display_matches=display.display_overhead=display.display_lidar=false;
    if(forceViewer) {
        display.display_matches=cgmli::usesVision(parameters.mode);
        display.display_overhead=true;
        display.display_lidar=cgmli::usesLidar(parameters.mode);
    }
    const bool showViewer=display.display_overhead || (cgmli::usesVision(parameters.mode) && display.display_matches)
        || (cgmli::usesLidar(parameters.mode) && display.display_lidar);
    if(!showViewer) return replayInput(parameters,std::shared_ptr<cgmli::ViVisualizer::Output>{},
        static_cast<const std::atomic<bool>*>(nullptr));
#ifndef CGMLI_ENABLE_SLAMVIZ
    throw std::runtime_error("Desktop display needs a SlamViz-enabled build. Use --headless to replay without a window.");
#else
    auto viewer=std::make_shared<cgmli::SlamVizVisualizationOutput>(parameters,!offscreen);
    std::atomic<bool> replayDone{false};
    std::atomic<bool> stop{false};
    std::exception_ptr replayError;
    int exitCode=0;
    std::thread replay([&] {
        try {
            exitCode=replayInput(parameters,viewer,&stop);
            if(!offscreen && exitCode) viewer->close();
            else if(!offscreen && !stop.load()) LOG(INFO)<<"[SlamViz] Replay complete. Close the viewer to exit.";
        } catch(...) {
            replayError=std::current_exception();
            if(!offscreen) viewer->close();
        }
        replayDone=true;
    });
    slamviz::Result result;
    try {
        // A headless SDK run drains one batch. Keep consuming on the main
        // thread until replay and its visualization worker have both finished.
        if(offscreen) {
            while(!replayDone.load()) {
                if(viewer->run()!=slamviz::Result::ok) throw std::runtime_error("SlamViz batch failed");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        result=viewer->run();
    } catch(...) {
        stop=true;
        viewer->close();
        replay.join();
        throw;
    }
    stop=true;
    viewer->close();
    replay.join();
    if(replayError) std::rethrow_exception(replayError);
    if(exitCode) return exitCode;
    if(result!=slamviz::Result::ok)
        throw std::runtime_error("Cannot run SlamViz desktop viewer: "+viewer->diagnostics().error);
    for(const auto& stream:viewer->diagnostics().streams)
        LOG(INFO)<<"[SlamViz] "<<stream.name<<" applied="<<stream.applied<<" displayed="<<stream.displayed
            <<" invalid="<<stream.invalid<<" timestamp_errors="<<stream.timestamp_errors;
    return exitCode;
#endif
}

// 命令行分发与日志资源作用域；LocalFileLog 必须活到错误捕获之后，保留失败证据。
int application(int argc,char** argv) {
    google::InitGoogleLogging(argv[0]); FLAGS_logtostderr=true;
    struct LoggingShutdown { ~LoggingShutdown() { google::ShutdownGoogleLogging(); } } shutdown;
    std::unique_ptr<LocalFileLog> localLog; // Outlives catch(), including its failure log.
    try {
        localLog=std::make_unique<LocalFileLog>(localLogRoot(argc,argv),argc,argv);
        // Honor the same environment switch with or without a gflags-enabled glog build.
        if(const char* setting=std::getenv("GLOG_v")) {
            const std::string value(setting); size_t used=0;
            const int level=std::stoi(value,&used);
            if(used!=value.size() || level<0) throw std::invalid_argument("GLOG_v must be a non-negative integer");
            FLAGS_v=level;
        }
        if(argc==3 && std::string(argv[1])=="--inspect") return inspect(fs::u8path(argv[2]));
        int first=1;
        bool csv=false,headless=false,forceViewer=false,offscreen=false;
        for(; first<argc; ++first) {
            const std::string arg(argv[first]);
            if(arg=="--headless") headless=true;
            else if(arg=="--slamviz") forceViewer=true;
            else if(arg=="--slamviz-headless") offscreen=true;
            else if(arg=="--csv") csv=true;
            else break;
        }
        if(int(headless)+int(forceViewer)+int(offscreen)>1)
            throw std::invalid_argument("Choose only one display mode.");
        const int count=argc-first;
        if(count>=2 && fs::u8path(argv[first+1]).extension()==".csv") csv=true;
        if(first>=argc || std::string(argv[first]).rfind("--",0)==0
            || (csv ? count<3 || count>6 : count!=2 && count!=3)) {
            std::cerr<<"Usage: CGMLI-SLAM [--headless|--slamviz|--slamviz-headless] estimator.yaml dataset_directory [output_directory]\n"
                <<"       CGMLI-SLAM [--headless|--slamviz|--slamviz-headless] --csv config.yaml images.csv imu.csv|- [trajectory.csv] [map.csv] [orb_vocabulary.yml]\n"
                <<"       CGMLI-SLAM --inspect dataset_directory\n";
            return 2;
        }
        const auto config=fs::u8path(argv[first]);
        if(csv) return runReplay(config,headless,forceViewer || offscreen,offscreen,[&](auto& parameters,auto sink,const auto* stop) {
            return runCsvOffline(count,argv+first,parameters,std::move(sink),stop);
        });
        const auto dataset=fs::u8path(argv[first+1]);
        const auto output=count==3?fs::u8path(argv[first+2]):(fs::is_directory(dataset)?dataset:dataset.parent_path())/"results";
        return runReplay(config,headless,forceViewer || offscreen,offscreen,[&](auto& parameters,auto sink,const auto* stop) {
            return runHilti(config,dataset,output,parameters,std::move(sink),stop);
        });
    } catch(const std::exception& error) { LOG(ERROR) << "[App] Failed: " << error.what(); return 1; }
}
}
#ifdef _WIN32
int wmain(int argc,wchar_t** argv) {
    std::vector<std::string> storage; storage.reserve(size_t(argc));
    for(int i=0;i<argc;++i) storage.push_back(std::filesystem::path(argv[i]).u8string());
    std::vector<char*> arguments; for(auto& value:storage) arguments.push_back(value.data());
    return application(argc,arguments.data());
}
#else
int main(int argc,char** argv) { return application(argc,argv); }
#endif
