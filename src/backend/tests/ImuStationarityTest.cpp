#include <factor/BodyImuFactor.hpp>
#include <factor/ImuError.hpp>
#include <pipeline/ThreadedSlam.hpp>
#include <cameras/PinholeCamera.hpp>
#include <cameras/NoDistortion.hpp>
#include <atomic>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>

namespace {
using namespace cgmli;
void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
Time at(double seconds) {Time t;t.fromNSec(std::llround((10+seconds)*1e9));return t;}
ImuMeasurementDeque stationary(double seconds) {
    ImuMeasurementDeque data;
    for(int i=0;i<=std::llround(seconds*200);++i)
        data.emplace_back(at(i*.005),ImuSensorReadings(Eigen::Vector3d(.001,-.002,.003),Eigen::Vector3d(0,0,9.81)));
    return data;
}
ImuParameters parameters() {
    ImuParameters p{};p.use=true;p.g=9.81;p.g_max=100;p.a_max=100;p.max_sample_gap=.05;
    p.sigma_g_c=.002;p.sigma_a_c=.02;p.sigma_gw_c=.0002;p.sigma_aw_c=.002;
    p.sigma_bg=.01;p.sigma_ba=.1;p.s_a.setOnes();p.g0.setZero();p.a0.setZero();return p;
}
bool accepts(const ImuMeasurementDeque& data) {
    kinematics::Transformation pose;return cgmli::ceres::ImuError::initPose(data,pose);
}
void minimumDuration() {
    for(double seconds:{.4,.5,1.,1.995})require(!accepts(stationary(seconds)),"startup before two stationary seconds must be withheld");
    require(accepts(stationary(2.0)),"exactly two stationary seconds must initialize");
}
void adapterUsesFullHistory() {
    auto data=stationary(2.1);auto p=parameters();kinematics::Transformation pose;SpeedAndBias sb=SpeedAndBias::Zero();std::string error;
    cgmli::ceres::ImuStationarityStatistics stats;
    require(factor::initializeImu(data,p,at(2.003),pose,sb,error,&stats),"off-grid image timestamp must retain a complete stationary interval");
    require(stats.duration>=2.0,"adapter must use two seconds rather than its old half-second tail");
    require(sb.head<3>().norm()==0 && (sb.segment<3>(3)-Eigen::Vector3d(.001,-.002,.003)).norm()<1e-12,"stationary speed and gyro bias semantics preserved");
    data=stationary(2.1);for(size_t i=0;i<220;++i)data[i].measurement.gyroscopes.x()=.3;
    const auto original=pose.T();const auto old=sb;
    require(!factor::initializeImu(data,p,at(2.1),pose,sb,error,&stats),"a short quiet tail must not hide preceding motion");
    require((pose.T()-original).norm()==0 && (sb-old).norm()==0,"rejected startup must not modify pose or speed/bias");
}
void subwindowMeanConsistency() {
    auto accel=stationary(2.0),gyro=accel;
    for(size_t i=0;i<accel.size();++i) {
        accel[i].measurement.accelerometers.x()=i<200?.12:-.12;
        gyro[i].measurement.gyroscopes.x()=i<200?.015:-.015;
    }
    require(!accepts(accel),"opposite low-variance acceleration segments must not cancel in the whole-window mean");
    require(!accepts(gyro),"opposite slow rotations must not cancel in the whole-window mean");
}
void subwindowCovariance() {
    auto data=stationary(2.0);
    for(size_t i=160;i<210;++i)data[i].measurement.gyroscopes.x()=i%2?.08:-.08;
    require(!accepts(data),"a local angular oscillation diluted below the global variance gate must be rejected");
    data=stationary(2.0);
    for(size_t i=351;i<data.size();++i)data[i].measurement.accelerometers.x()=i%2?.8:-.8;
    require(!accepts(data),"the final partial-stride subwindow must also be checked");
}
void gapsAndRecovery() {
    auto data=stationary(3.0);data.erase(data.begin()+100,data.begin()+125);
    require(!accepts(data),"a gap inside two seconds cannot prove continuous stationarity");
    auto p=parameters();kinematics::Transformation pose;SpeedAndBias sb=SpeedAndBias::Zero();std::string error;
    require(factor::initializeImu(data,p,at(3.0),pose,sb,error),"an old gap before the candidate window must not prevent recovery");
    auto inverted=stationary(2.0);for(auto& m:inverted)m.measurement.accelerometers.z()=-9.81;
    require(accepts(inverted),"antiparallel stationary gravity remains supported");
}
void rollingPipeline() {
    ViParameters p{};p.imu=parameters();p.frontend.max_num_keypoints=100;p.frontend.orb_pyramid_levels=1;
    p.estimator.window_size=3;p.estimator.realtime_max_iterations=6;p.estimator.realtime_num_threads=1;
    p.estimator.full_graph_num_threads=1;p.estimator.full_graph_iterations=10;
    for(int c=0;c<2;++c)p.nCameraSystem.addCamera(
        std::make_shared<kinematics::Transformation>(Eigen::Vector3d(.2*c,0,0),Eigen::Quaterniond::Identity()),
        std::make_shared<cameras::PinholeCamera<cameras::NoDistortion>>(160,160,100,100,80,80,cameras::NoDistortion()),cameras::NCameraSystem::NoDistortion,false);
    std::atomic<uint64_t> first{0};std::atomic<int> count{0};ThreadedSlam slam(p,"");slam.setBlocking(true);
    slam.setOptimisedGraphCallback([&](const State& s,const TrackingState&,std::shared_ptr<const AlignedMap<StateId,State>>,std::shared_ptr<const MapPointVector>) {
        uint64_t empty=0;first.compare_exchange_strong(empty,s.timestamp.toNSec());++count;
    });
    for(const auto& m:stationary(2.6))require(slam.addImuMeasurement(m.timeStamp,m.measurement.accelerometers,m.measurement.gyroscopes),"enqueue stationary IMU");
    cv::Mat image(160,160,CV_8UC1,cv::Scalar(128));
    for(int i=1;i<=24;++i){require(slam.addImages(at(i*.1),{{0,image},{1,image}}),"enqueue startup image");require(slam.processFrame(),"process startup attempt");slam.processFrame();}
    slam.stopThreading();require(count>0,"rolling startup retention must eventually permit initialization");
    require(first>=at(2.0).toNSec(),"pipeline must not publish before two stationary seconds");
    require(!slam.hasFatalError(),"stationary startup must not create a fatal fault");
}
}
int main(int argc,char** argv) {
    const std::pair<const char*,std::function<void()>> tests[]={{"minimum_duration",minimumDuration},{"adapter_history",adapterUsesFullHistory},{"subwindow_means",subwindowMeanConsistency},{"subwindow_variance",subwindowCovariance},{"gaps_recovery",gapsAndRecovery},{"rolling_pipeline",rollingPipeline}};
    int failures=0;for(const auto& test:tests){if(argc>1 && std::string(argv[1])!=test.first)continue;try{test.second();std::cout<<"PASS "<<test.first<<'\n';}catch(const std::exception& e){std::cerr<<"FAIL "<<test.first<<": "<<e.what()<<'\n';++failures;}}
    return failures?1:0;
}
