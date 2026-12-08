#include <backend/FixedLagBackend.hpp>
#include <backend/BackendFactors.hpp>
#include <backend/GravityDirection.hpp>
#include <backend/MarginalizationPrior.hpp>
#include <factor/BodyImuFactor.hpp>
#include <pipeline/StateOutput.hpp>
#include <lidar/LocalMap.hpp>
#include <ceres/ceres.h>
#include <iostream>
#include <stdexcept>

namespace {
using namespace cgmli::backend;
using cgmli::Time;using cgmli::State;using cgmli::StateId;using cgmli::ImuParameters;
using cgmli::SpeedAndBias;using cgmli::ImuMeasurementDeque;using cgmli::ImuSensorReadings;
namespace kinematics=cgmli::kinematics;namespace factor=cgmli::factor;namespace pipeline=cgmli::pipeline;
void require(bool value,const char* message) {if(!value) throw std::runtime_error(message);}
Time at(double seconds) {Time t;t.fromNSec(std::llround((1+seconds)*1e9));return t;}
ImuParameters imuParameters() {
    ImuParameters p{};p.use=true;p.g=9.81;p.g_max=100;p.a_max=1000;
    p.sigma_g_c=.001;p.sigma_a_c=.02;p.sigma_gw_c=.00001;p.sigma_aw_c=.0001;
    p.sigma_bg=.01;p.sigma_ba=.1;p.max_sample_gap=.02;p.estimate_gravity_direction=true;
    return p;
}
void nativeImuAndReplay() {
    auto p=imuParameters();p.T_BS.set(Eigen::Vector3d(.25,-.12,.07),expSO3({.2,-.15,.1}));
    const Eigen::Vector3d n=Eigen::Vector3d(.035,-.022,1).normalized(),a(.2,-.1,.04),v(.4,.1,-.02);
    const Eigen::Vector3d omega(.12,-.09,.1),bg(.002,-.001,.003),ba(.01,-.02,.03);
    const auto sensor=[&](double t,uint64_t id) {
        State s{};s.id=StateId(id);s.timestamp=at(t);s.T_WS.set(v*t+.5*a*t*t,expSO3({.3,-.2,.4})*expSO3(omega*t));
        s.v_W=v+a*t;s.b_g=bg;s.b_a=ba;s.omega_S=omega;s.gravityDirection=n;return s;
    };
    ImuMeasurementDeque data;
    for(int i=0;i<=180;++i) {
        const double t=i*.005;const auto s=sensor(t,1);
        data.emplace_back(at(t),ImuSensorReadings(Eigen::Vector3d(omega+bg),Eigen::Vector3d(s.T_WS.C().transpose()*(a+p.g*n)+ba)));
    }
    const auto s0=sensor(.1013,1),s1=sensor(.7352,3);
    auto first=pipeline::bodyPrediction(s0,p.T_BS),last=pipeline::bodyPrediction(s1,p.T_BS);
    auto middle=pipeline::bodyPrediction(sensor(.4077,2),p.T_BS);
    auto pose=s0.T_WS;SpeedAndBias sb;sb<<s0.v_W,bg,ba;
    require(factor::propagateImu(data,p,pose,sb,s0.timestamp,s1.timestamp,nullptr,nullptr,n),"tilted gravity propagation failed");
    require((pose.r()-s1.T_WS.r()).norm()<2e-5 && (sb.head<3>()-s1.v_W).norm()<3e-5,"prediction used a different gravity direction");
    auto left=factor::makeBodyImuRecord(data,p,first,middle),right=factor::makeBodyImuRecord(data,p,middle,last);
    FactorRecord merged;std::string error;
    require(factor::mergeBodyImuRecords(left,right,first,last,1000,merged,error),"gravity IMU replay merge failed");
    require(merged.keys.size()==5 && merged.keys.back()==BlockKey::gravityDirection()
        && merged.imuReplay->integrationMode=="incremental","merge dropped global gravity or incremental replay");
    auto direct=factor::makeBodyImuRecord(data,p,first,last);
    auto x0=ParameterBlock::pose(BlockKey::pose(first.id),first.T_WB,first.id);
    auto x1=ParameterBlock::pose(BlockKey::pose(last.id),last.T_WB,last.id);
    const double* x[]{x0.value.data(),first.speedBias.data(),x1.value.data(),last.speedBias.data(),n.data()};
    factor::BodyImuDiagnostics dm,dd;
    require(factor::diagnoseBodyImu(*merged.cost,x,dm) && factor::diagnoseBodyImu(*direct.cost,x,dd),"gravity IMU diagnostics failed");
    require(dd.physical.head<3>().norm()<2e-5 && dd.physical.segment<3>(6).norm()<3e-5,"gravity IMU physical residual is wrong");
    require((dm.physical-dd.physical).norm()<1e-9 && (dm.covariance-dd.covariance).norm()<1e-15,"gravity merge changed native replay");
    first.speedBias[3]+=.01;first.speedBias[6]+=.03;last.speedBias[0]+=.02;x1.value[0]+=.01;
    factor::BodyImuJacobianCheck check;
    require(factor::checkBodyImuJacobians(*direct.cost,x,check) && check.columns==32 && !check.failedColumns,
        "IMU pose/velocity/bias/S2 Jacobian disagrees with finite differences");
    std::cout<<"IMU derivative columns="<<check.columns<<" max_scaled_error="<<check.maxScaledError<<'\n';
    // Refresh creates a new immutable cost with exactly the same global layout.
    const auto refreshed=factor::makeBodyImuFactor(data,p,first,last);
    require(refreshed->parameter_block_sizes()==direct.cost->parameter_block_sizes(),"refresh lost gravity state");
    require(!factor::bodyImuNeedsRefresh(*refreshed,first.speedBias,.0003,.02),"new IMU reference was not refreshed");
    require(factor::mergeBodyImuRecords(left,right,first,last,1000,merged,error,.2),"long gravity IMU suppression failed");
    require(!merged.solveEnabled && merged.keys.size()==5 && merged.cost->parameter_block_sizes().back()==3,"suppressed interval lost gravity contract");
}

void jointHistory() {
    auto p=imuParameters();const Eigen::Vector3d n=Eigen::Vector3d(.025,-.018,1).normalized(),a(.12,-.06,.02);
    ImuMeasurementDeque data;for(int i=0;i<=500;++i) data.emplace_back(at(i*.005),ImuSensorReadings(Eigen::Vector3d::Zero(),Eigen::Vector3d(a+p.g*n)));
    const auto state=[&](int id) {const double t=.1*(id-1);StateEstimate s;s.id=StateId(id);s.timestamp=at(t);
        s.T_WB.set(.5*a*t*t,Eigen::Quaterniond::Identity());s.speedBias.head<3>()=a*t;
        s.visual=SensorHealth::Invalid;s.lidar=SensorHealth::Valid;s.keyframe=true;return s;};
    BackendOptions options;options.windowSize=4;options.maxIterations=30;options.numThreads=1;
    options.relativeEigenThreshold=1e-12;options.preserveLidarInformation=true;
    FixedLagBackend backend(options);std::string error;
    require(backend.initializeGravityDirection(Eigen::Vector3d::UnitZ(),.1,error),"initialize persistent S2 state");
    double crossPose=0,crossVelocity=0,crossGyro=0,crossAccel=0;size_t priors=0;
    std::shared_ptr<const BackendSnapshot> oldSnapshot;
    for(int id=1;id<=24;++id) {
        auto s=state(id);require(backend.append(s,error),"append gravity test epoch");
        if(id>1) require(backend.addFactor(factor::makeBodyImuRecord(data,p,*backend.window().estimate(StateId(id-1)),s)).accepted(),"append native gravity factor");
        const auto& graph=backend.window().graph();
        auto posePrior=makeParameterPrior(graph.blocks.at(BlockKey::pose(s.id)),1000*Eigen::Matrix<double,6,6>::Identity());
        require(backend.addFactor(std::move(posePrior)).accepted(),"synthetic absolute pose observations");
        if(id==1) require(backend.addFactor(makeParameterPrior(graph.blocks.at(BlockKey::speedBias(s.id)),1000*Eigen::Matrix<double,9,9>::Identity())).accepted(),"initial speed/bias prior");
        const auto step=backend.step(MarginalizationPolicy::MARGIN_OLD);
        if(!step.accepted) throw std::runtime_error("gravity joint solve failed: "+step.message);
        require(step.snapshot->estimatesGravityDirection && validGravityDirection(step.snapshot->gravityDirection),"snapshot omitted S2 state");
        if(id==4) oldSnapshot=step.snapshot;
        if(graph.prior) {
            const auto& prior=*graph.prior;const auto& A=prior.squareRootInformation();int offset=0,gcol=-1;
            for(size_t i=0;i<prior.keys().size();++i) {if(prior.keys()[i]==BlockKey::gravityDirection()) {gcol=offset;require(prior.tangentSizes()[i]==2,"prior uses ambient gravity dimension");}offset+=prior.tangentSizes()[i];}
            require(gcol>=0 && dynamic_cast<const GravityDirectionManifold*>(prior.referenceManifold(prior.keys().size()-1)),"historical prior dropped gravity manifold");
            offset=0;for(size_t i=0;i<prior.keys().size();++i) {
                const int width=prior.tangentSizes()[i];const Eigen::MatrixXd cross=A.middleCols(gcol,2).transpose()*A.middleCols(offset,width);
                if(prior.keys()[i].kind==BlockKind::Pose) crossPose=std::max(crossPose,cross.norm());
                if(prior.keys()[i].kind==BlockKind::SpeedBias) {crossVelocity=std::max(crossVelocity,cross.leftCols(3).norm());crossGyro=std::max(crossGyro,cross.middleCols(3,3).norm());crossAccel=std::max(crossAccel,cross.rightCols(3).norm());}
                offset+=width;
            }
            ++priors;
        }
    }
    const auto snapshot=backend.snapshot();
    require(priors==20 && crossPose>1e-3 && crossVelocity>1e-3 && crossGyro>1e-5 && crossAccel>1e-3,"Schur prior lost gravity-state cross information");
    require((snapshot->gravityDirection-n).norm()<.002,"joint optimizer did not recover gravity direction");
    require(oldSnapshot && oldSnapshot->revision==4 && oldSnapshot->states.size()==4,"old immutable snapshot changed");
    std::cout<<"history priors="<<priors<<" gravity_error="<<(snapshot->gravityDirection-n).norm()
        <<" cross_pose="<<crossPose<<" cross_velocity="<<crossVelocity<<" cross_bg="<<crossGyro<<" cross_ba="<<crossAccel<<'\n';
    // SECOND_NEW retains the same global block and concatenates the two raw IMU
    // intervals when the redundant state has no other incident measurement.
    SlidingWindowManager window(options);require(window.addParameter(ParameterBlock::gravityDirection(n),error),"second-new gravity state");
    for(int id=1;id<=5;++id) {
        auto s=state(id);s.keyframe=id==1;require(window.append(s,error),"second-new append");
        if(id>1) require(window.addFactor(factor::makeBodyImuRecord(data,p,*window.estimate(StateId(id-1)),s)).accepted(),"second-new IMU");
    }
    auto report=window.marginalize(MarginalizationPolicy::MARGIN_SECOND_NEW);
    require(report.success && report.replacedImuFactors==2 && window.graph().blocks.count(BlockKey::gravityDirection()),"SECOND_NEW lost persistent gravity");
    require(window.graph().factors.rbegin()->second.keys.back()==BlockKey::gravityDirection(),"SECOND_NEW merged factor omitted gravity");
}

void pointPlaneAndOutput() {
    using namespace cgmli::lidar;
    PlaneMatch m;m.pointInBody={2,-1,.4};m.normal=Eigen::Vector3d(.3,.4,.5).normalized();m.center={.1,.2,.3};m.dt=.07;m.gravity=9.81;m.invSigma=20;
    m.estimateGravity=true;m.gravityDirection=Eigen::Vector3d(.03,-.02,1).normalized();
    m.raw={2,-1,.4,0,0,0};m.calibrationMotion=PlaneMatch::CalibrationMotion{Eigen::Matrix3d::Identity(),{2,-1,.4},{.2,.3,-.1},.002};
    auto pose=ParameterBlock::pose(BlockKey::pose(StateId(1)),kinematics::Transformation({.1,-.2,.3},expSO3({.2,.1,-.15})),StateId(1));
    auto extrinsic=ParameterBlock::pose({BlockKind::LidarExtrinsic,0},kinematics::Transformation());
    SpeedAndBias sb=SpeedAndBias::Zero();sb.head<3>()=Eigen::Vector3d(.2,-.1,.4);double clock=.006;
    const auto cost=pointPlaneCost(m);const double* x[]{pose.value.data(),sb.data(),extrinsic.value.data(),&clock,m.gravityDirection.data()};
    double r,jg[3],jt;double* J[]{nullptr,nullptr,nullptr,&jt,jg};require(cost->Evaluate(x,&r,J),"gravity point-plane evaluation");
    GravityDirectionManifold sphere;Eigen::Matrix<double,3,2,Eigen::RowMajor> plus;sphere.PlusJacobian(x[4],plus.data());
    const Eigen::RowVector2d analytic=Eigen::Map<Eigen::RowVector3d>(jg)*plus;
    constexpr double h=1e-6;
    for(int i=0;i<2;++i) {Eigen::Vector2d d=Eigen::Vector2d::Zero();Eigen::Vector3d a,b;d[i]=h;sphere.Plus(x[4],d.data(),a.data());d[i]=-h;sphere.Plus(x[4],d.data(),b.data());
        const double* xa[]{x[0],x[1],x[2],x[3],a.data()};const double* xb[]{x[0],x[1],x[2],x[3],b.data()};double ra,rb;cost->Evaluate(xa,&ra,nullptr);cost->Evaluate(xb,&rb,nullptr);
        require(std::abs((ra-rb)/(2*h)-analytic[i])<1e-7,"point-plane gravity Jacobian");}
    double ca=clock+h,cb=clock-h,ra,rb;const double* xa[]{x[0],x[1],x[2],&ca,x[4]};const double* xb[]{x[0],x[1],x[2],&cb,x[4]};cost->Evaluate(xa,&ra,nullptr);cost->Evaluate(xb,&rb,nullptr);
    require(std::abs((ra-rb)/(2*h)-jt)<1e-7,"point-plane time derivative used vertical gravity");
    State state{};state.T_WS=blockPose(pose);state.v_W=sb.head<3>();state.b_g={.01,.02,.03};state.b_a={.1,-.1,.2};state.gravityDirection=m.gravityDirection;
    const Eigen::Matrix3d Q=gravityAlignedRotation(state.gravityDirection);const auto output=pipeline::rotateWorld(state,Q);
    require((output.gravityDirection-Eigen::Vector3d::UnitZ()).norm()<1e-12 && (output.b_g-state.b_g).norm()==0 && (output.b_a-state.b_a).norm()==0,"public world rotation corrupted gravity or sensor bias");
    require((output.T_WS.C().transpose()*output.v_W-state.T_WS.C().transpose()*state.v_W).norm()<1e-12,"public pose and velocity are in different frames");
}
}
int main() {try {nativeImuAndReplay();jointHistory();pointPlaneAndOutput();} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}return 0;}
