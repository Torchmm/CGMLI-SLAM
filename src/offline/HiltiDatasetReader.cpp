/**
 * 【中文阅读导航】
 * 数据生产线程：将索引记录按图像组/虚拟 LiDAR 时刻组织并经回调送入流水线。
 * 首先裁去无 IMU 覆盖的边界帧；每个传感器按序预取，回调只在交付线程执行。
 * 本线程不执行优化，也不直接访问后端图；异常经 failure_ 交回控制线程。
 */
#include "HiltiDatasetReader.hpp"
#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <chrono>
#include "OrderedPrefetch.hpp"
#include <memory>

namespace cgmli { namespace offline {
namespace {
Time projectTime(int64_t ns) {
    if(ns<0 || uint64_t(ns)/1000000000ULL>std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("Sensor timestamp exceeds project Time range");
    Time result; result.fromNSec(uint64_t(ns)); return result;
}
HiltiTopics activeTopics(HiltiTopics topics,const ViParameters& parameters) {
    topics.readCameras=usesVision(parameters.mode);
    topics.requireLidar=usesLidar(parameters.mode);
    if(topics.readCameras) topics.cameraCount=parameters.nCameraSystem.numCameras();
    return topics;
}
}
// 先建立完整组包与覆盖范围，再确定 IMU 起始游标；不满足左右积分支持的图像会在边界裁去。
// LIO 模式使用扫描时刻构造虚拟图像 epoch，不要求真实相机图像。
HiltiDatasetReader::HiltiDatasetReader(const std::filesystem::path& path,const ViParameters& parameters,
    const HiltiReaderOptions& options):binary_(path,activeTopics(options.topics,parameters)),parameters_(parameters),options_(options) {
    options_.topics=activeTopics(options.topics,parameters);
    if(parameters_.mode==SlamMode::Lio) {
        if(!parameters_.lidar || !parameters_.imu.use || !options_.decodeLidarPoints)
            throw std::runtime_error("LIO replay requires enabled LiDAR decoding, calibration and IMU");
        end_=binary_.lidar().size();
        LOG(INFO)<<"[Dataset] LIO scan-clock input; scans="<<end_<<" IMU="<<binary_.imu().size();
        return;
    }
    const auto cameraCount=binary_.cameraCount();
    if(!parameters_.imu.use || !cameraCount)
        throw std::runtime_error("Offline visual replay requires enabled IMU and calibrated cameras");
    for(size_t c=0;c<cameraCount;++c) if(!parameters_.nCameraSystem.cameraType(c).isUsed)
        throw std::runtime_error("All configured replay cameras must be enabled in the estimator config");
    if(!std::isfinite(parameters_.camera.image_delay) || !std::isfinite(parameters_.imu.max_sample_gap)
        || parameters_.imu.max_sample_gap<=0) throw std::runtime_error("Invalid camera timing or IMU gap limit");
    if(options_.startupPrerollNs<20000000 || options_.startupPrerollNs>5000000000LL)
        throw std::runtime_error("IMU preroll must be between 20 ms and 5 seconds");
    packets_=makeImagePackets(binary_,options_.bundleToleranceNs,&stats_.grouping);
    if(packets_.empty()) throw std::runtime_error("No complete camera bundle within configured timestamp_tolerance");
    const auto& records=binary_.records(); const auto& imu=binary_.imu();
    while(first_<packets_.size() && corrected(packets_[first_])<projectTime(records[imu.front()].sensorNs)+Duration(0.02)) ++first_;
    end_=packets_.size();
    while(end_>first_ && corrected(packets_[end_-1])+Duration(0.02)>projectTime(records[imu.back()].sensorNs)) --end_;
    stats_.uncoveredImagePackets=first_+packets_.size()-end_;
    if(first_==end_) throw std::runtime_error("No image epoch has IMU prehistory and 20 ms look-ahead");
    const auto start=std::max<int64_t>(0,int64_t(corrected(packets_[first_]).toNSec())-options_.startupPrerollNs);
    imuCursor_=size_t(std::lower_bound(imu.begin(),imu.end(),start,[&](size_t i,int64_t t){return records[i].sensorNs<t;})-imu.begin());
    if(imuCursor_) --imuCursor_; // Retain the left interpolation endpoint.
    LOG(INFO) << "[Dataset] Indexed " << path.u8string() << "; records=" << records.size()
        << " usable_epochs=" << end_-first_ << " uncovered_epochs=" << stats_.uncoveredImagePackets
        << " first_image_t_ns=" << packets_[first_].timestampNs << " last_image_t_ns=" << packets_[end_-1].timestampNs
        << " bundle_tolerance_ns=" << options_.bundleToleranceNs << " IMU_preroll_ns=" << options_.startupPrerollNs;
    for(size_t c=0;c<cameraCount;++c) LOG(INFO) << "[Dataset] camera=" << c << " topic=" << options_.topics.cameras[c]
        << " records=" << binary_.cameras()[c].size();
    LOG(INFO) << "[Dataset] imu_topic=" << options_.topics.imu << " samples=" << imu.size()
        << " lidar_topic=" << options_.topics.lidar << " scans=" << binary_.lidar().size();
    LOG(INFO) << "[Dataset] Timing mode=mean-midpoint; complete_bundles=" << packets_.size()
        << " unmatched_images=" << stats_.grouping.unmatchedImages << " max_bundle_span_ns=" << stats_.grouping.maxBundleSpanNs
        << " max_camera_offset_ns=" << stats_.grouping.maxCameraOffsetNs
        << " bearing_time_compensation_enabled=" << parameters_.camera.online_calibration.estimate_td_camera;
    if(stats_.grouping.unmatchedImages) LOG(WARNING) << "[Dataset] Dropped unmatched image records=" << stats_.grouping.unmatchedImages;
    if(stats_.uncoveredImagePackets) LOG(WARNING) << "[Dataset] Trimmed " << stats_.uncoveredImagePackets
        << " image epochs outside IMU coverage; required future support=20 ms";
}
HiltiDatasetReader::~HiltiDatasetReader() { stopStreaming(); }
Time HiltiDatasetReader::corrected(const ImagePacketIndex& packet) const {
    // Coverage only: image input applies image_delay once to the bundle mean.
    return parameters_.camera.correctedImageTime(projectTime(packet.timestampNs));
}
void HiltiDatasetReader::setImuCallback(ImuCallback callback) {
    if(started_) throw std::logic_error("Configure callbacks before streaming");
    imuCallback_=std::move(callback);
}
void HiltiDatasetReader::setImagesCallback(ImagesCallback callback) {
    if(started_) throw std::logic_error("Configure callbacks before streaming");
    imagesCallback_=std::move(callback);
}
void HiltiDatasetReader::setLidarCallback(LidarCallback callback) {
    if(started_) throw std::logic_error("Configure callbacks before streaming");
    lidarCallback_=std::move(callback);
}
void HiltiDatasetReader::startStreaming() {
    if(started_) throw std::logic_error("A dataset reader can stream only once");
    if(!imuCallback_ || (usesVision(parameters_.mode) && !imagesCallback_) || !lidarCallback_)
        throw std::logic_error("Connect image, IMU and LiDAR consumers before streaming");
    LOG(INFO) << "[Dataset] Starting sensor stream";
    started_=true; streaming_=true;
    binary_.streamingReadAhead_=true;
    try { worker_=std::thread(&HiltiDatasetReader::processing,this); }
    catch(...) { streaming_=false; throw; }
}
void HiltiDatasetReader::stopStreaming() {
    requestStop(); if(worker_.joinable()) worker_.join();
    binary_.stopReadAhead();
}
double HiltiDatasetReader::completion() const { return double(delivered_.load())/double(end_-first_); }
// 只有工作线程结束后读取已保存异常；输入正常结束和工作线程错误必须由应用区分。
void HiltiDatasetReader::rethrowIfFailed() const {
    // streaming_'s release/acquire ordering publishes failure_ after worker exit.
    if(!isStreaming() && failure_) std::rethrow_exception(failure_);
}
const HiltiReaderStatistics& HiltiDatasetReader::statistics() const {
    if(worker_.joinable()) throw std::logic_error("Join the dataset reader before reading statistics");
    return stats_;
}
// 生产者主循环：预取/读取图像，围绕当前 epoch 送扫描与 IMU；图像先入队，再补齐未来 IMU。
// 回调可能因估计器队列满而阻塞；submit_block_ms 是反压，不是磁盘读取耗时。
void HiltiDatasetReader::processing() {
    try {
        const auto& records=binary_.records(); const auto& imu=binary_.imu(); const auto& lidar=binary_.lidar();
        size_t lidarCursor=0; int64_t lastImu=-1; double lidarReadMs=0;
        const int64_t lidarOffsetNs=options_.decodeLidarPoints && parameters_.lidar
            ? std::llround(parameters_.lidar->td_lidar_s*1e9) : 0;
        const auto milliseconds=[](const auto& beginning) { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-beginning).count(); };
        size_t lidarEnd=lidar.size();
        if(parameters_.mode==SlamMode::Lio) {
            const auto start=records[lidar.front()].sensorNs+lidarOffsetNs-options_.startupPrerollNs;
            while(imuCursor_+1<imu.size() && records[imu[imuCursor_+1]].sensorNs<start) ++imuCursor_;
            while(lidarCursor<lidarEnd && records[lidar[lidarCursor]].sensorNs+lidarOffsetNs-20000000<records[imu.front()].sensorNs)
                ++lidarCursor;
            while(lidarEnd>lidarCursor && records[lidar[lidarEnd-1]].sensorNs+lidarOffsetNs+20000000>records[imu.back()].sensorNs)
                --lidarEnd;
            delivered_=lidarCursor;
        }
        // File cursors are synchronized per input file by HiltiBinReader.
        // Workers own decoded samples, never the delivery cursors or callbacks.
        OrderedPrefetch<ImuSample> samples(imuCursor_,imu.size(),128,[&](size_t i) {
            return binary_.readImu(imu[i]);
        });
        OrderedPrefetch<LidarScan> scans(lidarCursor,lidarEnd,4,[&](size_t i) {
            return binary_.readLidar(lidar[i],options_.decodeLidarPoints);
        });
        double lidarWaitMs=0,imuWaitMs=0,lidarSubmitMs=0;
        const auto emitLidar=[&]() {
            const auto beginning=std::chrono::steady_clock::now();
            auto item=scans.take(lidarCursor++);
            lidarWaitMs+=milliseconds(beginning);
            lidarReadMs+=item.readMs;
            auto& scan=item.value;
            if(stop_) return;
            const auto points=scan.points.size(),invalidPoints=scan.invalidPoints;
            const auto submit=std::chrono::steady_clock::now();
            if(!lidarCallback_(std::move(scan)) && !stop_) throw std::runtime_error("LiDAR consumer rejected scan");
            lidarSubmitMs+=milliseconds(submit);
            ++stats_.lidarScans; stats_.lidarPoints+=points; stats_.invalidLidarPoints+=invalidPoints;
        };
        const auto emitImu=[&](double& readMs,double& submitMs) {
            const auto imuStarted=std::chrono::steady_clock::now();
            auto item=samples.take(imuCursor_++);
            imuWaitMs+=milliseconds(imuStarted);
            readMs+=item.readMs;
            if(stop_) return;
            const auto& sample=item.value;
            if(lastImu>=0 && double(sample.timestampNs-lastImu)*1e-9>parameters_.imu.max_sample_gap+1e-9)
                throw std::runtime_error("Physical IMU gap exceeds configured max_sample_gap");
            const Eigen::Vector3d acceleration(sample.acceleration[0],sample.acceleration[1],sample.acceleration[2]);
            const Eigen::Vector3d gyro(sample.gyro[0],sample.gyro[1],sample.gyro[2]);
            const auto started=std::chrono::steady_clock::now();
            if(!imuCallback_(projectTime(sample.timestampNs),acceleration,gyro)) {
                if(stop_) return;
                throw std::runtime_error("Estimator rejected IMU input");
            }
            submitMs+=milliseconds(started);
            lastImu=sample.timestampNs; ++stats_.imuSamples;
        };
        if(parameters_.mode==SlamMode::Lio) {
            for(; lidarCursor<lidarEnd && !stop_;) {
                const auto scan=records[lidar[lidarCursor]].sensorNs+lidarOffsetNs;
                // Send the epoch first so the control thread can drain the IMU
                // queue even when the reader has a large prehistory to deliver.
                emitLidar();
                double readMs=0,submitMs=0;
                while(!stop_ && lastImu<scan+20000000 && imuCursor_<imu.size()) emitImu(readMs,submitMs);
                ++delivered_;
            }
            if(!stop_) delivered_=lidar.size();
            LOG(INFO)<<"[Dataset] LIO input ended; lidar_scans="<<stats_.lidarScans
                <<" imu="<<stats_.imuSamples<<" lidar_points="<<stats_.lidarPoints;
            streaming_=false;
            return;
        }
        // Separate sequential camera lanes allow parallel stereo decode.
        // Limit look-ahead to four frames and budget 32 MiB across cameras
        // assuming four bytes per pixel (at least one complete bundle).
        using CameraQueue=OrderedPrefetch<ImageSample>;
        std::vector<std::unique_ptr<CameraQueue>> cameras;
        const size_t count=binary_.cameraCount();
        for(size_t c=0;c<count;++c) {
            const auto model=parameters_.nCameraSystem.cameraGeometry(c);
            const size_t bytes=4*size_t(model->imageWidth())*size_t(model->imageHeight());
            const size_t depth=std::clamp<size_t>((32u<<20)/count/std::max<size_t>(1,bytes),1,4);
            cameras.emplace_back(std::make_unique<CameraQueue>(first_,end_,depth,[this,c,model](size_t p) {
                auto image=binary_.readImage(packets_[p].records.at(c));
                if(image.camera!=c || image.image.cols!=int(model->imageWidth()) || image.image.rows!=int(model->imageHeight()))
                    throw std::runtime_error("Camera or image dimensions differ from calibration: "+image.topic);
                return image;
            }));
        }
        for(size_t p=first_;p<end_ && !stop_;++p) {
            const auto packetStarted=std::chrono::steady_clock::now();
            lidarReadMs=lidarWaitMs=imuWaitMs=lidarSubmitMs=0;
            double imuReadMs=0,imuSubmitMs=0,imageReadMs=0;
            const auto& packet=packets_[p];
            std::map<size_t,cv::Mat> images;
            std::map<size_t,Time> originalTimes;
            for(size_t c=0;c<count && !stop_;++c) {
                auto item=cameras[c]->take(p);
                imageReadMs=std::max(imageReadMs,item.readMs);
                images.emplace(c,std::move(item.value.image));
                originalTimes.emplace(c,projectTime(item.value.timestampNs));
            }
            const double imageWaitMs=milliseconds(packetStarted);
            if(stop_) break;
            if(parameters_.mode==SlamMode::Lvio) {
                const auto reference=int64_t(corrected(packet).toNSec())-lidarOffsetNs;
                // A scan can cover this epoch even when its last point is later.
                // Offline replay has that scan available before submitting the image.
                while(!stop_ && lidarCursor<lidar.size() && (lidarCursor==0 || records[lidar[lidarCursor-1]].sensorNs<reference)
                    && records[lidar[lidarCursor]].sensorNs<=reference+150000000) emitLidar();
            }
            if(stop_) break;
            const auto submitStarted=std::chrono::steady_clock::now();
            // Submit the image before its future IMU support. With bounded input
            // queues the control thread must be able to consume this interval.
            if(images.size()!=binary_.cameraCount() || originalTimes.size()!=binary_.cameraCount()) throw std::runtime_error("Incomplete configured-camera bundle");
            // 先送当前图像 epoch，再供应其所需未来 IMU，控制线程才有机会消费有界队列。
            // 反过来一次塞满 IMU 并等待，会与尚无图像可处理的控制线程形成阻塞环。
            if(!imagesCallback_(projectTime(packet.timestampNs),images,originalTimes)) {
                if(stop_) break;
                throw std::runtime_error("Estimator rejected image input");
            }
            const double imageSubmitMs=milliseconds(submitStarted);
            // 未来 20 ms 是积分右侧包围支持，不是图像到 IMU 的额外时间偏移。
            const auto required=corrected(packet)+Duration(0.02);
            while(!stop_ && (lastImu<0 || projectTime(lastImu)<required)) {
                if(imuCursor_>=imu.size()) throw std::runtime_error("Unexpected IMU exhaustion");
                const auto next=records[imu[imuCursor_]].sensorNs;
                while(!stop_ && lidarCursor<lidar.size() && records[lidar[lidarCursor]].sensorNs<=next-lidarOffsetNs) emitLidar();
                if(stop_) break;
                emitImu(imuReadMs,imuSubmitMs);
            }
            if(!stop_) {
                ++stats_.imagePackets; stats_.imageObservations+=packet.records.size(); ++delivered_;
                const double ioMs=imageReadMs+imuReadMs+lidarReadMs;
                if(VLOG_IS_ON(1) || stats_.imagePackets==1 || stats_.imagePackets%30==0 || ioMs>200 || imageWaitMs+imuWaitMs+lidarWaitMs>40 || imageSubmitMs+imuSubmitMs+lidarSubmitMs>200)
                    LOG(INFO)<<"[Timing][Input] epoch="<<stats_.imagePackets<<" image_read_ms="<<imageReadMs
                        <<" image_wait_ms="<<imageWaitMs<<" imu_read_ms="<<imuReadMs<<" lidar_read_ms="<<lidarReadMs
                        <<" imu_wait_ms="<<imuWaitMs<<" lidar_wait_ms="<<lidarWaitMs
                        <<" prefetch_wait_ms="<<imageWaitMs+imuWaitMs+lidarWaitMs
                        <<" submit_block_ms="<<imageSubmitMs+imuSubmitMs+lidarSubmitMs<<" total_ms="<<milliseconds(packetStarted)
                        <<" lidar_decode="<<options_.decodeLidarPoints;
                VLOG(2) << "[Dataset] epoch=" << stats_.imagePackets << " image_t_ns=" << packet.timestampNs
                    << " cameras=" << packet.records.size() << " bundle_span_ns=" << packet.lastImageNs-packet.firstImageNs
                    << " original_t_ns=" << packet.imageTimestampNs[0] << ',' << packet.imageTimestampNs[1]
                    << ',' << packet.imageTimestampNs[2] << ',' << packet.imageTimestampNs[3] << " last_imu_t_ns=" << lastImu;
            }
        }
        // Remaining scans are still delivered, without queuing unused IMU after
        // the final image. Cancellation does not continue reading the entire tail.
        while(!stop_ && lidarCursor<lidar.size()) emitLidar();
    } catch(...) { failure_=std::current_exception(); }
    if(failure_) LOG(ERROR) << "[Dataset] Sensor stream failed after epochs=" << stats_.imagePackets
        << "; exception will be rethrown on the control thread";
    else LOG(INFO) << "[Dataset] " << (stop_?"Stopped":"Reached EOF") << "; epochs=" << stats_.imagePackets
        << " images=" << stats_.imageObservations << " IMU=" << stats_.imuSamples
        << " lidar_scans=" << stats_.lidarScans << " lidar_points=" << stats_.lidarPoints
        << " invalid_lidar_points=" << stats_.invalidLidarPoints;
    streaming_=false;
}
} }
