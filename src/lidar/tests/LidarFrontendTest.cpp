#include <lidar/LidarFrontend.hpp>
#include <lidar/LocalMap.hpp>
#include <lidar/PipeMotion.hpp>
#include <lidar/PointPlaneNormals.hpp>
#include <lidar/StationaryScan.hpp>
#include <backend/LeftSE3Manifold.hpp>
#include <backend/Marginalizer.hpp>
#include <backend/BackendFactors.hpp>
#include <backend/SlidingWindowManager.hpp>
#include <common/ViParametersReader.hpp>
#include <ceres/ceres.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>


namespace {
using namespace cgmli;
using namespace cgmli::lidar;

void require(bool passed,const char* message) {
    if(!passed) throw std::runtime_error(message);
}

// Compare the host contribution sent to CUDA with Ceres' robust, local-coordinate
// system. Two interleaved anchors deliberately have nonadjacent pose/speed columns.
void tunnelObservability() {
    const Eigen::Matrix3d R=Eigen::AngleAxisd(.92,Eigen::Vector3d(1,2,3).normalized()).toRotationMatrix();
    const Eigen::Matrix3d info=R*Eigen::Vector3d(.01,1.,1.).asDiagonal()*R.transpose();
    const auto tube=translationSupport(info);
    require(tube.weak() && std::abs(tube.axis.dot(R.col(0)))>.999999,"rotated pipe axis missed");
    require(tube.huberScale(R.col(1),1.)==1.5 && tube.huberScale(R.col(0),1.)<tube.huberScale(R.col(0),0.),
        "good metric vision must temper ambiguous axial returns, preserving walls");
    MapUpdate scan;
    // A perfectly smooth tube also lacks rotation about its own axis:
    // two translations and two rotations are all a point-plane scan sees.
    scan.rank=4; scan.translation=tube;
    for(int i=0;i<32;++i) {
        const double a=i*std::acos(-1.)/16.;
        PlaneMatch m{};
        m.normal=std::cos(a)*R.col(1)+std::sin(a)*R.col(2);
        m.center=2.*m.normal+.12*i*R.col(0)+.2*R.col(2);
        if(i%2) m.normal=-m.normal;
        m.invSigma=50.;
        scan.matches.push_back(m);
    }
    const auto wall=fitPipeWall(scan);
    require(std::abs(wall.radius-2.)<1e-8,"rotated cylinder, unordered normal signs");
    PendingMapCommit p;
    p.rank=4; p.translation=tube; p.admitted=p.survivors=32; p.wall=wall;
    auto older=p; older.translation.axis=-tube.axis;
    backend::StateEstimate a,b,c;
    a.timestamp.fromNSec(100000000); b.timestamp.fromNSec(200000000); c.timestamp.fromNSec(300000000);
    for(auto state:{&a,&b,&c}) state->speedBias.head<3>()=-.6*R.col(0);
    const auto constraint=[&] {return pipeVelocityRows(scan,wall,c,p,b,older,a,.03);};
    auto rows=constraint();
    require(rows && ((*rows)*R.col(0)).norm()<1e-10 && ((*rows)*R.col(1)).norm()>0 &&
            ((*rows)*R.col(2)).norm()>0,"reverse travel must retain the axial nullspace");
    c.speedBias.head<3>()*=-1;
    require(!constraint(),"reversal must suspend motion model");
    c.speedBias.setZero();
    require(!constraint(),"stop must suspend motion model");
    c.speedBias=b.speedBias;
    c.T_WB.set(Eigen::Vector3d::Zero(),Eigen::Quaterniond(Eigen::AngleAxisd(.25,R.col(1))));
    require(!constraint(),"turn must suspend motion model");
    c.T_WB=b.T_WB;
    older.survivors=12;
    require(!constraint(),"rejected scan must break continuity");
    older.survivors=32; older.wall.radius=1.;
    require(!constraint(),"radius discontinuity must break continuity");
    scan.matches.front().normal=R.col(0);
    require(fitPipeWall(scan).radius>0,"a seam normal should not invalidate the entire wall");
    scan.rank=3;
    require(fitPipeWall(scan).radius==0,"insufficient transverse support");
    scan.rank=4;
    for(auto& m:scan.matches) m.normal=R.col(1);
    require(fitPipeWall(scan).radius==0,"one wall is not a pipe");
    require(!translationSupport(Eigen::Matrix3d::Identity()).weak(),"isotropic support misclassified");
    const auto empty=translationSupport(Eigen::Matrix3d::Zero());
    require(empty.weak() && empty.axis.isZero(),"empty scan invented an axis");
    const auto pipe=translationSupport(Eigen::Vector3d(0,10,10).asDiagonal());
    require(pipe.weak() && pipe.ratio==0 && pipe.huberScale(Eigen::Vector3d::UnitY(),1.)==1.5,
        "an ideal pipe must retain transverse information");
}

void pointPlaneNormalParity() {
    using Batch = cgmli::lidar::detail::PointPlaneNormals;
    backend::LeftSE3Manifold manifold;
    double pose[2][7]={{2,-3,1,0,0,0,1},{-1,2,4,0,0,0,1}};
    double speed[2][9]={{.3,-.1,.2,.02,-.02,.04,.1,-.02,.07},{-.2,.6,.1,.01,.02,.03,.04,.05,.06}};
    Eigen::Map<Eigen::Quaterniond> q(pose[1]+3);
    q=Eigen::Quaterniond(Eigen::AngleAxisd(.65,Eigen::Vector3d(2,-1,3).normalized()));
    std::vector<backend::FactorRecord> rows;
    ::ceres::Problem::Options options;
    options.cost_function_ownership=options.manifold_ownership=options.loss_function_ownership=::ceres::DO_NOT_TAKE_OWNERSHIP;
    ::ceres::Problem problem(options);
    ::ceres::Problem::EvaluateOptions eval;
    eval.parameter_blocks={pose[1],pose[0],speed[0],speed[1]};
    Batch batch;
    for(int i=0;i<64;++i) {
        const int a=i%2;
        PlaneMatch m;
        m.pointInBody={.1+i*.01,-.3,1.7};
        m.normal=Eigen::Vector3d(std::sin(.2*i),std::cos(.3*i),.6).normalized();
        m.center={1.2,-2.7,2};
        m.dt=.001*i; m.gravity=9.81; m.invSigma=i%3==0?.1:12;
        m.gravityDirection=Eigen::Vector3d(.01,.03,1).normalized();
        m.referenceBias.setConstant(.02);
        for(int j=0;j<18;++j) m.biasJacobian.data()[j]=.002*std::sin(i+j);
        backend::FactorRecord f;
        f.id=100+i; f.kind=backend::FactorKind::Lidar; f.lifecycle=backend::FactorLifecycle::Active;
        f.sensorEpoch=StateId(17+a);
        f.keys={backend::BlockKey::pose(f.sensorEpoch),backend::BlockKey::speedBias(f.sensorEpoch)};
        f.cost=pointPlaneCost(m);
        if(i%4) f.loss=std::make_shared<::ceres::HuberLoss>(1.5+.1*a);
        const Batch::Block p{pose[a],a?0:6,6,&manifold},s{speed[a],a?21:12,9,nullptr};
        if(!i) {
            auto incompatible=f;
            incompatible.loss=std::make_shared<::ceres::CauchyLoss>(1.);
            require(!batch.add(incompatible,p,s),"unsupported loss escaped Ceres");
            incompatible=f; incompatible.lifecycle=backend::FactorLifecycle::Rejected;
            require(!batch.add(incompatible,p,s),"excluded factor entered normal equations");
            incompatible=f; m.estimateGravity=true; incompatible.cost=pointPlaneCost(m);
            require(!batch.add(incompatible,p,s),"gravity calibration escaped Ceres");
            require(!batch.add(f,p,{speed[a],12,3,nullptr}),"speed subset escaped Ceres");
        }
        require(batch.add(f,p,s),"fixed plane factor did not enter fast path");
        problem.AddResidualBlock(f.cost.get(),f.loss.get(),pose[a],speed[a]);
        rows.push_back(std::move(f));
    }
    require(batch.size()==rows.size(),"normal equations lost or duplicated a factor");
    const auto assemble=[&](const Batch& prev,bool shifted,size_t expected,double tolerance=1e-10) {
        Batch current;
        current.startIncremental(prev.history());
        for(const auto& f:rows) {
            int a=int(f.sensorEpoch.value()-17);
            int slot=shifted?1-a:a;
            require(current.add(f,{pose[a],slot?0:6,6,&manifold},{speed[a],slot?21:12,9,nullptr}),"cache assembly");
        }
        Batch::Matrix H=Batch::Matrix::Zero(30,30);
        Eigen::VectorXd g=Eigen::VectorXd::Zero(30);
        double cost=0;
        require(current.accumulate(cost,&H,&g) && current.reused()==expected,"unexpected plane reuse");
        Batch fresh;
        for(const auto& f:rows) {
            int a=int(f.sensorEpoch.value()-17);
            int slot=shifted?1-a:a;
            fresh.add(f,{pose[a],slot?0:6,6,&manifold},{speed[a],slot?21:12,9,nullptr});
        }
        Batch::Matrix reference=Batch::Matrix::Zero(30,30);
        Eigen::VectorXd grad=Eigen::VectorXd::Zero(30);
        double exact=0;
        require(fresh.accumulate(exact,&reference,&grad) && exact==cost && reference.isApprox(H,tolerance)
            && grad.isApprox(g,tolerance),"cache disagrees with fresh normals after window shift");
        return current;
    };
    const auto saved=assemble(batch,false,0);
    // Reusing a group may change robust weights, including crossing Huber's knee.
    speed[1][0]+=150.;
    {
        double shiftedCost=0,referenceCost=0;
        auto shift=Eigen::VectorXd::Zero(30).eval(),reference=shift;
        Batch::Matrix normal=Batch::Matrix::Zero(30,30);
        const auto previous=saved.history();
        require(saved.accumulate(shiftedCost,nullptr,&shift) && previous==saved.history()
            && batch.accumulate(referenceCost,&normal,&reference) && shift.isApprox(reference,1.e-10)
            && shiftedCost==referenceCost,"point-plane chord must update Huber gradient without changing curvature");
        require(!batch.accumulate(shiftedCost,nullptr,&shift),"a gradient refresh needs a cached plane model");
    }
    assemble(saved,true,64);
    speed[1][0]-=150.;
    const auto oldPose=pose[0][0];
    pose[0][0]=oldPose+.0015;
    const auto moved=assemble(saved,true,64,.003);
    pose[0][0]=oldPose+.0025;
    assemble(moved,true,32); // displacement from original anchor exceeds the bound
    pose[0][0]=oldPose;
    auto removed=rows.back();
    rows.pop_back();
    assemble(saved,true,32);
    rows.push_back(removed);
    std::swap(rows[0],rows[2]);
    assemble(saved,true,32);
    std::swap(rows[0],rows[2]);
    speed[1][0]+=.0001;
    const auto next=assemble(saved,true,64);
    pose[0][0]+=.25;
    assemble(next,true,32);
    pose[0][0]-=.25;
    auto original=rows[0].loss;
    rows[0].loss=std::make_shared<::ceres::HuberLoss>(1.5);
    assemble(saved,true,32);
    rows[0].loss=original;
    speed[1][0]-=.0001;
    for(auto& x:pose) problem.SetManifold(x,&manifold);
    for(int trial=0;trial<2;++trial) {
        double reference=0, cost=2, trialCost=3;
        std::vector<double> gradient,residual;
        ::ceres::CRSMatrix sparse;
        require(problem.Evaluate(eval,&reference,&residual,&gradient,&sparse),"Ceres plane reference failed");
        Eigen::MatrixXd J=Eigen::MatrixXd::Zero(sparse.num_rows,sparse.num_cols);
        for(int r=0;r<sparse.num_rows;++r) for(int k=sparse.rows[r];k<sparse.rows[r+1];++k)
            J(r,sparse.cols[k])=sparse.values[k];
        Batch::Matrix H=Batch::Matrix::Constant(30,30,.25);
        Eigen::VectorXd g=Eigen::VectorXd::Constant(30,.5);
        require(batch.accumulate(cost,&H,&g) && batch.accumulate(trialCost),"plane normal or trial evaluation failed");
        require(std::abs(cost-2-reference)<1e-10 && std::abs(trialCost-3-reference)<1e-10,
            "robust plane cost disagrees with Ceres");
        require((H.array()-.25).matrix().isApprox(J.transpose()*J,1e-11),"plane normal matrix disagrees with Ceres");
        require((g.array()-.5).matrix().isApprox(Eigen::Map<const Eigen::VectorXd>(gradient.data(),30),1e-11),
            "plane gradient disagrees with Ceres");
        backend::BackendGraph graph;
        std::vector<backend::FactorId> ids;
        for(const auto& f:rows) { graph.factors.emplace(f.id,f); ids.push_back(f.id); }
        for(int a=0;a<2;++a) {
            const auto id=StateId(17+a);
            const auto p=backend::BlockKey::pose(id),v=backend::BlockKey::speedBias(id);
            auto b=backend::ParameterBlock::pose(p,kinematics::Transformation(),id);
            b.value=Eigen::Map<Eigen::VectorXd>(pose[a],7);
            b.constant=true;
            graph.blocks.emplace(p,b);
            graph.blocks.emplace(v,backend::ParameterBlock::euclidean(v,Eigen::Map<Eigen::VectorXd>(speed[a],9),id));
        }
        backend::LinearizedSystem lin;
        std::string error;
        require(backend::Marginalizer().linearize(graph,ids,false,true,lin,error),"plane-only marginalization failed");
        J.leftCols<6>().swap(J.middleCols<6>(6)); // Graph orders pose 0 before pose 1.
        const Eigen::Map<const Eigen::VectorXd> r(residual.data(),residual.size());
        require(lin.H.isApprox(J.transpose()*J,1e-11) && lin.b.isApprox(J.transpose()*r,1e-11) &&
            std::abs(lin.robustCost-reference)<1e-10 && std::abs(lin.residualSquaredNorm-r.squaredNorm())<1e-10,
            "compressed prior lost frozen derivatives, robust cost or whitened norm");
        pose[0][2]+=.1; speed[1][7]-=.05;
    }
}

Time at(int64_t ns) { Time time; time.fromNSec(ns); return time; }

Point point(int64_t ns) { return {2,0,0,17,3,ns}; }

ImuMeasurementDeque samples(double spin=0) {
    ImuMeasurementDeque result;
    for(int i=0;i<=60;++i) result.emplace_back(at(1000000000+i*5000000),
        ImuSensorReadings(Eigen::Vector3d(0,0,spin),Eigen::Vector3d(0,0,9.81)));
    return result;
}

VirtualFrame staticCloud(int index) {
    VirtualFrame f;f.anchor.time=at(1000000000LL+index*100000000LL);f.end=at(f.anchor.time.toNSec()+100000000);
    for(int repeat=0;repeat<7;++repeat)for(int x=1;x<=22;++x)for(int y=1;y<=22;++y) {
        const auto stamp=int64_t(f.anchor.time.toNSec())+50000000;
        f.raw.push_back({3,.1f*x,.1f*y,0,0,stamp});f.raw.push_back({.1f*x,3,.1f*y,0,0,stamp});f.raw.push_back({.1f*x,.1f*y,3,0,0,stamp});
    }
    return f;
}
ImuMeasurementDeque shiftedSamples(int index) {
    auto result=samples();for(auto& m:result)m.timeStamp=at(m.timeStamp.toNSec()+index*100000000LL);return result;
}
// Known-static hand-built fixtures still pass through the real duration gate.
size_t publishBootstrap(LocalMap& map,const MapUpdate& seed,backend::StateEstimate state) {
    size_t inserted=0;const int64_t start=state.timestamp.toNSec();
    for(int i=0;i<5;++i) {
        auto update=seed;state.timestamp=at(start+i*100000000LL);
        update.bootstrapSupport={int64_t(state.timestamp.toNSec()),int64_t(state.timestamp.toNSec())+100000000LL,true,
            Eigen::Vector3d(0,0,9.81),Eigen::Vector3d::Zero(),"known static test fixture"};
        inserted+=map.commit(update,state);
    }
    return inserted;
}
void bootstrapKeepsFullCloud() {
    ImuParameters imu{};imu.g=9.81;LocalMap map(LidarParameters{},imu);auto f=staticCloud(0);
    const auto original=f.raw;for(int i=0;i<7;++i)f.raw.insert(f.raw.end(),original.begin(),original.end());
    require(f.raw.size()>65536,"large-cloud fixture does not exercise the former CUDA input limit");
    backend::StateEstimate state;state.timestamp=f.anchor.time;state.speedBias.setZero();
    const auto update=map.prepare(f,shiftedSamples(0),state);
    require(update&&update->bootstrap&&update->cloud.size()==f.raw.size(),"bootstrap discarded real geometry using the 5500-point tracking budget");
}
void bootstrapResetsOnMotionAndGaps() {
    ImuParameters imu{};imu.g=9.81;
    for(int mode=0;mode<3;++mode) {
        LocalMap map(LidarParameters{},imu);
        for(int i=0;i<9;++i) {
            if(i==3&&mode==1)continue; // Lost cloud coverage must break continuity.
            auto f=staticCloud(i);auto data=shiftedSamples(i);
            if(i==3&&mode==0)for(auto& m:data)m.measurement.gyroscopes.z()=.2;
            if(i==3&&mode==2)for(auto& m:data)m.measurement.accelerometers.x()=.2;
            backend::StateEstimate state;state.timestamp=f.anchor.time;state.speedBias.setZero();
            auto update=map.prepare(f,data,state);require(bool(update),"interrupted bootstrap prepare failed");
            const auto count=map.commit(*update,state);
            if(i<8)require(!map.ready()&&count==0,"interrupted static periods were joined into a half-second map");
            else require(map.ready()&&map.bootstrapStatistics().resets>0,"a fresh full stationary half second did not recover bootstrap");
            if(i==2) {
                const auto before=map.bootstrapStatistics().duration;
                require(map.commit(*update,state)==0&&map.bootstrapStatistics().duration==before,"duplicate cloud extended the static duration");
            }
        }
    }
}
void bootstrapRejectsUnverifiedAndChangedCalibration() {
    ImuParameters imu{};imu.g=9.81;LocalMap map(LidarParameters{},imu);
    auto f=staticCloud(0);backend::StateEstimate state;state.timestamp=f.anchor.time;state.speedBias.setZero();
    MapUpdate unverified;unverified.bootstrap=true;unverified.cloud=f.raw;
    require(map.commit(unverified,state)==0&&!map.ready(),"unverified point sets bypassed the static map gate");
    auto update=map.prepare(f,shiftedSamples(0),state);require(bool(update),"calibration bootstrap prepare failed");
    Calibration changed{kinematics::Transformation(),0};changed.T_BL.set(Eigen::Vector3d(.001,0,0),Eigen::Quaterniond::Identity());
    require(map.commit(*update,state,&changed)==0&&map.bootstrapStatistics().frames==0,"bootstrap mixed different live calibrations");
    auto missing=shiftedSamples(0);missing.erase(missing.begin()+1,missing.begin()+20);
    require(!map.prepare(f,missing,state),"missing IMU coverage was accepted for a full static cloud");
}
void bootstrapRetainsAllIntervalMeans() {
    ImuParameters imu{};imu.g=9.81;LocalMap map(LidarParameters{},imu);
    auto seed=staticCloud(0);MapUpdate update;update.bootstrap=true;update.cloud=seed.raw;
    for(int i=0;i<30;++i) {
        backend::StateEstimate state;state.speedBias.setZero();state.timestamp=at(1000000000LL+i*500000000LL/30);
        const double gyro=i==1?.006:(i==19?-.006:0);
        update.bootstrapSupport={int64_t(state.timestamp.toNSec()),1000000000LL+(i+1)*500000000LL/30,true,
            Eigen::Vector3d(0,0,9.81),Eigen::Vector3d(0,0,gyro),"known local stationary test means"};
        map.commit(update,state);
    }
    require(!map.ready()&&map.bootstrapStatistics().resets>0,"bootstrap forgot early means while retaining their geometry beyond 16 frames");
}
void bootstrapWaitsHalfSecond() {
    ImuParameters imu{};imu.g=9.81;LocalMap map(LidarParameters{},imu);
    for(int i=0;i<5;++i) {
        auto f=staticCloud(i);backend::StateEstimate state;state.timestamp=f.anchor.time;state.speedBias.setZero();
        auto update=map.prepare(f,shiftedSamples(i),state);require(bool(update),"static bootstrap prepare failed");
        const auto count=map.commit(*update,state);
        if(i<4)require(!map.ready()&&map.empty()&&count==0,"map became visible before one continuous stationary half second");
        else require(map.ready()&&count==5*f.raw.size(),"a full stationary half second did not publish all accumulated geometry");
    }
}

void motionAndMetadata() {
    ImuParameters imu;
    imu.g=9.81;
    kinematics::Transformation T_SL;
    T_SL.set(Eigen::Vector3d::UnitX(),Eigen::Quaterniond(Eigen::AngleAxisd(0.2,Eigen::Vector3d::UnitZ())));
    VirtualFrame frame;
    frame.anchor.time=at(1000000000);
    frame.end=at(1200000000);
    frame.offsetNs=1000000;
    frame.raw={point(999000000),point(1099000000)};
    std::vector<Point> corrected;
    require(deskew(frame,samples(),imu,T_SL,corrected),"static deskew failed");
    require(corrected.size()==2 && std::abs(corrected[1].x-2)<1e-6 && std::abs(corrected[1].y)<1e-6,
        "static deskew changed the cloud");

    frame.anchor.velocity=Eigen::Vector3d(1,-2,0);
    require(deskew(frame,samples(1),imu,T_SL,corrected),"moving deskew failed");
    const Eigen::Vector3d original(2,0,0);
    const Eigen::Vector3d p_S=T_SL.q()*original+T_SL.r();
    const Eigen::Vector3d p_W=Eigen::AngleAxisd(0.1,Eigen::Vector3d::UnitZ())*p_S+Eigen::Vector3d(0.1,-0.2,0);
    const Eigen::Vector3d expected=T_SL.q().conjugate()*(p_W-T_SL.r());
    require((Eigen::Vector3d(corrected[1].x,corrected[1].y,corrected[1].z)-expected).norm()<1e-6,
        "motion correction does not match the known pose");
    require(corrected[1].timestampNs==1099000000 && corrected[1].ring==3 && corrected[1].intensity==17,
        "raw point metadata was modified");
    require(!deskew(frame,{},imu,T_SL,corrected) && corrected.size()==2,"missing IMU changed the output");
    frame.raw.push_back(point(1199000000));
    require(!deskew(frame,samples(),imu,T_SL,corrected),"interval end must be exclusive");
}

void deskewReferenceParity() {
    ImuParameters imu;imu.g=9.81;
    auto measurements=samples();
    for(size_t i=0;i<measurements.size();++i) {
        measurements[i].measurement.gyroscopes={0.2+0.001*i,-0.1+0.002*i,0.3-0.001*i};
        measurements[i].measurement.accelerometers={0.3+0.005*i,-0.2+0.003*i,9.6+0.002*i};
    }
    VirtualFrame f;f.anchor.time=at(1002000000);f.end=at(1197000000);f.offsetNs=-1000000;
    f.anchor.T_WS.set({2,-3,0.2},Eigen::Quaterniond(Eigen::AngleAxisd(0.3,Eigen::Vector3d(1,2,3).normalized())));
    f.anchor.velocity={0.2,-0.5,0.3};f.anchor.gyroBias={0.01,0.02,-0.03};f.anchor.accelBias={-0.1,0.03,0.1};
    f.anchor.gravityDirection=Eigen::Vector3d(0.03,-0.02,1).normalized();
    kinematics::Transformation extrinsic;
    extrinsic.set({0.1,-0.2,0.15},Eigen::Quaterniond(Eigen::AngleAxisd(-0.4,Eigen::Vector3d(2,-1,3).normalized())));
    for(int i=0;i<20000;++i) f.raw.push_back({float(3*sin(i*0.1)),float(5*cos(i*0.1)),float(0.1*(i%15)),float(i%256),uint16_t(i%64),1003000000+int64_t(i)*195000000/20000});
    std::vector<Point> a,b;std::vector<PointBiasJacobian> Ja,Jb;std::vector<PointTimeMotion> ta,tb;
    require(deskew(f,measurements,imu,extrinsic,a,&Ja,&ta)&&deskewReference(f,measurements,imu,extrinsic,b,&Jb,&tb),"reference parity deskew failed");
    require(a.size()==f.raw.size()&&b.size()==a.size(),"deskew lost points");
    for(size_t i=0;i<a.size();++i) {
        require((Eigen::Vector3d(a[i].x,a[i].y,a[i].z)-Eigen::Vector3d(b[i].x,b[i].y,b[i].z)).norm()<2e-6,"CPU/CUDA deskew point mismatch");
        require((Ja[i]-Jb[i]).norm()<1e-10,"CPU/CUDA bias Jacobian mismatch");
        require((ta[i].R_WS-tb[i].R_WS).norm()<1e-10&&(ta[i].pointVelocityWorld-tb[i].pointVelocityWorld).norm()<1e-10,"CPU/CUDA time derivative mismatch");
        require(a[i].timestampNs==f.raw[i].timestampNs&&a[i].ring==f.raw[i].ring&&a[i].intensity==f.raw[i].intensity,"GPU deskew changed raw metadata");
    }
}

void virtualFrames() {
    LidarParameters lidar;
    lidar.td_lidar_s=0.001;
    Frontend frontend(lidar);
    const auto a=at(1000000000),b=at(1100000000),c=at(1200000000),d=at(1300000000);
    FrameStatus status;
    frontend.submitScan(1098000000,{point(999000000),point(1098000000)});
    require(!frontend.take(a,b,false,status),"frame processed before LiDAR coverage");
    frontend.submitScan(1199000000,{point(1099000000),point(1198000000),point(1199000000)});
    require(!frontend.submitScan(1199000000,{point(1199000000)}),"duplicate scan accepted");
    const auto first=frontend.take(a,b,false,status);
    require(first && status==FrameStatus::Deskewed && first->size()==2 && first->back().timestampNs==1098000000,
        "covered first interval was not sliced correctly");
    const auto second=frontend.take(b,c,false,status);
    require(second && status==FrameStatus::Deskewed && second->size()==2 && second->front().timestampNs==1099000000,
        "half-open interval did not retain the next boundary point");
    frontend.submitScan(1300000000,{point(1198000000),point(1300000000)});
    const auto third=frontend.take(c,d,false,status);
    require(third && third->size()==1 && third->front().timestampNs==1199000000,"retired points were reused");
    const auto stats=frontend.statistics();
    require(stats.outOfOrderScans==1 && stats.latePoints==1,"bad ordering or late point was missed");

    Frontend incomplete(lidar);
    const auto remaining=incomplete.take(a,b,true,status);
    require(remaining && remaining->empty() && status==FrameStatus::IncompleteCloud,
        "EOF without coverage did not report the incomplete interval");
}

void decodeCloud() {
    const CloudLayout layout{1,2,32,40,false};
    const std::vector<CloudField> fields{
        {"x",0,7,1},{"y",4,7,1},{"z",8,7,1},{"intensity",12,7,1},{"ring",16,4,1},{"timestamp",24,8,1}};
    std::vector<uint8_t> data(80);
    const auto put=[&](size_t offset,auto value) { std::memcpy(data.data()+offset,&value,sizeof(value)); };
    put(0,2.0f); put(16,uint16_t(3)); put(24,1.01);
    put(40,4.0f); put(56,uint16_t(5)); put(64,1.02);
    size_t invalid=0;
    const auto decoded=decodePoints(layout,fields,data,1020000000,2,invalid);
    require(decoded.size()==2 && invalid==0 && decoded[0].timestampNs==1010000000
        && decoded[1].ring==5 && decoded[1].x==4,"strided point cloud decode failed");
    auto bad=fields;
    bad.back().datatype=7;
    bool rejected=false;
    try { decodePoints(layout,bad,data,1020000000,2,invalid); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"ambiguous point timestamp format was accepted");
}

void stationaryScanEvidence() {
    std::vector<Point> reference,current,floor;
    for(int i=-20;i<=20;++i)for(int j=-20;j<=20;++j) {
        const float x=.10f*i,y=.10f*j;
        // Keep the signed noise balanced on both sides of zero. A signed
        // remainder on i or j would produce a coherent wall tilt.
        const float noise=.003f*((i*17+j*13+600)%7-3);
        reference.push_back({3,x,y});reference.push_back({x,3,y});reference.push_back({x,y,3});
        current.push_back({3+noise,x+.01f,y});current.push_back({x,3-noise,y-.02f});current.push_back({x+.02f,y,3+noise});
        floor.push_back({x,y,3});
    }
    require(stationaryScans(reference,current),"noisy stationary scans rejected");
    require(!stationaryScans(floor,floor),"one plane cannot prove stationarity");
    require(!stationaryScans(reference,{}),"empty scan accepted as stationary");
    auto moved=current;
    for(auto& p:moved)p.x+=.06f;
    require(!stationaryScans(reference,moved),"translated scans accepted as stationary");
    for(auto& p:current) {
        const float x=p.x;
        p.x=.9998f*x-.02f*p.y;p.y=.02f*x+.9998f*p.y;
    }
    require(!stationaryScans(reference,current),"rotated scans accepted as stationary");
}

// A single scan can be accepted first and then receive a refined anchor several
// solves later. Its retired geometry must use the same motion as its factors.
void retiredCloudMatchesPointPlane() {
    for(bool online:{false,true}) {
        ImuParameters imu{};imu.g=9.81;imu.estimate_gravity_direction=true;
        LidarParameters options;
        options.online_calibration.estimate_td_lidar=online;
        options.online_calibration.max_td_deviation_s=.005;
        LocalMap reference(options,imu);
        backend::StateEstimate state;state.timestamp=at(1000000000);state.speedBias.setZero();
        state.lidar=backend::SensorHealth::Valid;
        auto frame=staticCloud(0);
        MapUpdate seed;seed.bootstrap=true;seed.cloud=frame.raw;
        require(publishBootstrap(reference,seed,state)>0&&reference.ready(),"missing test map");
        frame.raw.resize(3*22*22);
        for(size_t i=0;i<frame.raw.size();++i) {
            auto& p=frame.raw[i];
            p.timestampNs=1020000000+int64_t(i)*45000;
            p.x-=float((p.timestampNs-1000000000)*1e-9);
        }
        frame.anchor.velocity.x()=1;
        state.speedBias.x()=1;
        Calibration initial{options.T_SL,0};
        auto update=reference.prepare(frame,samples(),state,online?&initial:nullptr);
        require(update&&update->rank==6&&update->matches.size()>=16,"motion fixture has no plane support");
        const auto matches=update->matches;
        auto pending=reference.pending(std::move(*update),state,online?&initial:nullptr);
        require(pending.qualityPassed,"motion fixture was not admitted");
        auto retired=state;
        retired.T_WB.set({.01,-.02,.03},Eigen::Quaterniond(Eigen::AngleAxisd(.05,Eigen::Vector3d::UnitZ())));
        retired.speedBias<<1.08,.02,-.03,.012,-.008,.015,.04,-.02,.07;
        retired.gravityDirection=Eigen::Vector3d(.02,.01,1).normalized();
        auto calibration=initial;
        calibration.offsetSeconds=.002;
        calibration.T_BL.set({.005,.001,-.003},Eigen::Quaterniond::Identity());
        const auto* live=online?&calibration:nullptr;
        // Isolate this one retired update from old bootstrap samples. Each voxel
        // retains up to 24 samples, so some correct points may be absent.
        LocalMap isolated(options,imu,true);
        auto invalid=retired;
        invalid.gravityDirection.z()=std::numeric_limits<double>::quiet_NaN();
        require(isolated.commit(pending,invalid,live)==0&&isolated.empty(),"invalid gravity contaminated the map");
        require(isolated.commit(pending,retired,live)==frame.raw.size(),"retired scan unexpectedly rejected");
        const auto points=isolated.mapPoints(frame.raw.size());
        size_t exact=0;
        for(const auto& m:matches) {
            const auto target=m.worldPoint(retired.T_WB,retired.speedBias,live,&retired.gravityDirection);
            for(const auto& point:points)if((point.cast<double>()-target).norm()<2e-6) {++exact;break;}
        }
        require(exact*2>=matches.size(),"retired points disagree with point-plane motion after anchor refinement");
    }
}

void stablePlaneFactors() {
    ImuParameters imu{}; imu.g=9.81;
    LidarParameters options;
    LocalMap map(options,imu,true);
    VirtualFrame frame;
    frame.anchor.time=at(1000000000);
    frame.end=at(1100000000);
    for(int i=1;i<=22;++i) for(int j=1;j<=22;++j) {
        const float a=i*0.1f,b=j*0.1f;
        frame.raw.push_back({3,a,b,0,0,1050000000});
        frame.raw.push_back({a,3,b,0,0,1050000000});
        frame.raw.push_back({a,b,3,0,0,1050000000});
    }
    const auto points=frame.raw;
    for(int i=0;i<4;++i) frame.raw.insert(frame.raw.end(),points.begin(),points.end());
    backend::StateEstimate state;
    state.speedBias.setZero(); state.timestamp=frame.anchor.time;
    auto seed=map.prepare(frame,samples(),state,nullptr,true);
    require(seed && seed->bootstrap && map.empty(),"prepare exposed active geometry to the map");
    auto optimized=frame.anchor;
    optimized.T_WS.set(Eigen::Vector3d(0.2,-0.1,0.3),Eigen::Quaterniond::Identity());
    const auto scan=map.displayScan(*seed,{},&optimized,nullptr);
    require(scan.size()==frame.raw.size() && seed->cloud.size()==frame.raw.size(),
        "bootstrap or viewer scan discarded full raw support");
    const Eigen::Vector3d first=Eigen::Vector3d(frame.raw.front().x,frame.raw.front().y,frame.raw.front().z)
        +optimized.T_WS.r();
    require((scan.front().cast<double>()-first).norm()<1e-5,"viewer scan did not use the optimized anchor");
    require(publishBootstrap(map,*seed,state)>0 && !map.planeCenters().empty(),"retired plane geometry did not bootstrap the map");
    require(map.mapPoints(100000).size()>map.size() && map.mapPoints(7).size()==7,
        "viewer map did not keep bounded samples of the inserted points");
    require(map.commit(*seed,state)==0,"an active map accepted a second bootstrap");
    const auto matched=map.prepare(frame,samples(),state);
    require(matched && matched->rank==6 && matched->matches.size()>=16,"three orthogonal planes did not constrain pose");
    for(size_t i=0;i<matched->matches.size();++i) for(size_t j=0;j<i;++j)
        require(!matched->matches[i].center.isApprox(matched->matches[j].center,1e-12),"one map plane was multiplied into independent factors");
    auto supportedState=state;supportedState.lidar=backend::SensorHealth::Valid;
    auto staged=*matched;
    auto pending=map.pending(std::move(staged),supportedState);
    const auto beforeCommit=map.size();
    auto unsafe=supportedState;unsafe.speedBias.x()=1;
    require(map.commit(pending,unsafe)==0&&map.size()==beforeCommit,"single-deskew motion error gate accepted inconsistent geometry");
    require(map.commit(pending,supportedState)>0,"valid frozen pending geometry was not committed");
    auto floorFirst=frame;
    const auto planeOrder=[](const Point& p) { return p.z==3 ? 0 : p.y==3 ? 1 : 2; };
    std::stable_sort(floorFirst.raw.begin(),floorFirst.raw.end(),[&](const Point& a,const Point& b) {
        return planeOrder(a)<planeOrder(b);
    });
    LidarParameters limited=options;
    limited.max_plane_points=16;
    LocalMap balancedMap(limited,imu);
    require(publishBootstrap(balancedMap,*seed,state)>0,"cannot seed the normal coverage test");
    const auto balanced=balancedMap.prepare(floorFirst,samples(),state,nullptr,true);
    require(balanced && balanced->matches.size()==16 && balanced->rank==6,
        "early floor points filled the solver budget before covering other directions");
    std::array<size_t,3> directions{};
    for(const auto& factor:balanced->matches) {
        Eigen::Index axis;
        factor.normal.cwiseAbs().maxCoeff(&axis);
        ++directions[axis];
    }
    require(*std::min_element(directions.begin(),directions.end())==5
        && *std::max_element(directions.begin(),directions.end())==6,
        "populated normal buckets did not share the factor budget");
    size_t associated=0;
    for(const auto& association:balanced->debug->associations) if(association.matchIndex) {
        require(balanced->matches.at(*association.matchIndex).normal.isApprox(association.normal),
            "selected factor lost its debug association");
        ++associated;
    }
    require(associated==balanced->matches.size(),"selected factor missing from debug output");
    auto rankDeficient=*matched;
    rankDeficient.rank=5;
    require(map.commit(rankDeficient,state)==0,"default mapping accepted a rank-deficient update");
    LidarParameters relaxed=options;
    relaxed.enforce_full_rank_for_mapping=false;
    LocalMap relaxedMap(relaxed,imu);
    require(publishBootstrap(relaxedMap,*seed,state)>0 && relaxedMap.commit(rankDeficient,state)==0,
        "diagnostic keyframe switch bypassed the Stable Map directional gate");
    rankDeficient.matches.resize(15);
    require(relaxedMap.commit(rankDeficient,state)==0,"mapping comparison bypassed the minimum match count");
    rankDeficient=*matched;
    rankDeficient.rank=5;
    auto displaced=state;
    displaced.T_WB.set(Eigen::Vector3d(5,5,5),Eigen::Quaterniond::Identity());
    require(relaxedMap.commit(rankDeficient,displaced)==0,"mapping comparison bypassed the final inlier gate");
    const auto& match=matched->matches.back();
    const auto cost=pointPlaneCost(match);
    double pose[7]{0.015,-0.02,0.01,0.009999833334,0,0,0.999950000417};
    double speed[9]{0.05,-0.03,0.01,0.01,0,0,-0.04,0,0};
    double r,poseJ[7],speedJ[9];
    const double* blocks[]{pose,speed}; double* jacobians[]{poseJ,speedJ};
    require(cost->Evaluate(blocks,&r,jacobians),"point-plane evaluation failed");
    backend::LeftSE3Manifold manifold;
    Eigen::Matrix<double,7,6,Eigen::RowMajor> plus;
    require(manifold.PlusJacobian(pose,plus.data()),"pose lift failed");
    const Eigen::Matrix<double,1,6> local=Eigen::Map<const Eigen::Matrix<double,1,7>>(poseJ)*plus;
    constexpr double eps=1e-6;
    for(int col=0;col<6;++col) {
        double delta[6]{},a[7],b[7],ra,rb;
        delta[col]=eps; manifold.Plus(pose,delta,a);
        delta[col]=-eps; manifold.Plus(pose,delta,b);
        const double* pa[]{a,speed}; const double* pb[]{b,speed};
        cost->Evaluate(pa,&ra,nullptr); cost->Evaluate(pb,&rb,nullptr);
        require(std::abs((ra-rb)/(2*eps)-local[col])<1e-6,"point-plane pose Jacobian mismatch");
    }
    for(int col=0;col<9;++col) {
        double ra,rb;
        speed[col]+=eps; cost->Evaluate(blocks,&ra,nullptr);
        speed[col]-=2*eps; cost->Evaluate(blocks,&rb,nullptr);
        speed[col]+=eps;
        require(std::abs((ra-rb)/(2*eps)-speedJ[col])<1e-6,"point-plane velocity/bias Jacobian mismatch");
    }
}

void sparseBootstrap() {
    ImuParameters imu{};imu.g=9.81;LidarParameters options;LocalMap map(options,imu);
    MapUpdate seed;seed.bootstrap=true;backend::StateEstimate state;state.timestamp=at(1000000000);
    for(int cell=0;cell<32;++cell) for(const auto& xy:std::array<Eigen::Vector2d,5>{{{0.1,0.1},{0.3,0.1},{0.1,0.3},{0.3,0.3},{0.2,0.2}}})
        seed.cloud.push_back({float(0.6*cell+xy.x()),float(xy.y()),1,0,0,1000000000});
    require(publishBootstrap(map,seed,state)>0&&map.ready(),"sparse static scans did not accumulate into a usable Stable Map");
    require(map.commit(seed,state)==0,"ready map admitted an extra bootstrap bypass");
}

// An opaque scalar IMU-like bridge isolates information transfer through Schur.
// Use the actual point-plane factory for the outgoing and retained LiDAR costs.
class HeightBridge final : public ::ceres::SizedCostFunction<1,7,7> {
public:
    bool Evaluate(const double* const* x,double* r,double** jacobians) const override {
        r[0]=(x[1][2]-x[0][2])/0.3;
        if(jacobians) for(int i=0;i<2;++i) if(jacobians[i]) {
            Eigen::Map<Eigen::Matrix<double,1,7>> J(jacobians[i]);
            J.setZero(); J[2]=(i==0?-1.0:1.0)/0.3;
        }
        return true;
    }
};

void lidarMarginalizationPolicy() {
    require(backend::BackendOptions{}.preserveLidarInformation,"default must preserve historical LiDAR information");
    for(bool preserve:{true,false}) {
        backend::BackendOptions options; options.windowSize=2; options.preserveLidarInformation=preserve;
        backend::SlidingWindowManager window(options); std::string error;
        for(uint64_t id=1;id<=3;++id) {
            backend::StateEstimate state;state.id=StateId(id);state.timestamp=at(int64_t(id)*1000000000);
            state.T_WB.set(Eigen::Vector3d::Zero(),Eigen::Quaterniond::Identity());state.speedBias.setZero();
            state.lidar=backend::SensorHealth::Valid;state.keyframe=true;
            require(window.append(state,error),"cannot append LiDAR marginalization fixture");
        }
        Eigen::Matrix<double,1,6> anchor=Eigen::Matrix<double,1,6>::Zero();anchor[2]=1;
        require(window.addFactor(backend::makeParameterPrior(window.graph().blocks.at(backend::BlockKey::pose(StateId(1))),anchor)).accepted(),
            "cannot add initial height information");
        const auto bridge=[&](uint64_t first,uint64_t second) {
            backend::FactorRecord f;f.kind=backend::FactorKind::Imu;
            f.keys={backend::BlockKey::pose(StateId(first)),backend::BlockKey::pose(StateId(second))};
            f.cost=std::make_shared<HeightBridge>();return window.addFactor(std::move(f));
        };
        require(bridge(1,2).accepted(),"cannot add outgoing IMU bridge");
        const auto liveImu=bridge(2,3);require(liveImu.accepted(),"cannot add live IMU bridge");
        const auto laser=[&](uint64_t id) {
            PlaneMatch match;match.pointInBody.setZero();match.normal=Eigen::Vector3d::UnitZ();match.center.setZero();match.invSigma=5;
            backend::FactorRecord f;f.kind=backend::FactorKind::Lidar;f.sensorEpoch=StateId(id);
            f.keys={backend::BlockKey::pose(StateId(id)),backend::BlockKey::speedBias(StateId(id))};
            f.cost=pointPlaneCost(match);return window.addFactor(std::move(f));
        };
        const auto outgoing=laser(1),live=laser(2),latest=laser(3);
        require(outgoing.accepted() && live.accepted() && latest.accepted(),"cannot add point-plane factors");
        const auto report=window.marginalize(backend::MarginalizationPolicy::MARGIN_OLD);
        require(report.success && window.valid(error),"LiDAR policy broke marginalization");
        require(report.discardedLidarFactors==(preserve?0:1),"wrong count of discarded outgoing LiDAR factors");
        const auto& graph=window.graph();
        require(!graph.factors.count(outgoing.id) && graph.factors.count(live.id) && graph.factors.count(latest.id)
            && graph.factors.count(liveImu.id),"LiDAR policy removed a retained measurement");
        require(graph.prior && graph.prior->keys()==std::vector<backend::BlockKey>{backend::BlockKey::pose(StateId(2))},
            "outgoing information did not transfer through the IMU bridge");
        const double actual=graph.prior->squareRootInformation().col(2).squaredNorm();
        const double expected=1.0/(0.3*0.3+1.0/(preserve?26.0:1.0));
        require(std::abs(actual-expected)<1e-8,"LiDAR policy changed non-LiDAR information or absorbed live factors");
    }
}

void configurableMapRadius() {
    struct Reader:ViParametersReader {
        bool read(const std::string& extra,LidarParameters& p) {
            cv::FileStorage file("%YAML:1.0\nlidar:\n  T_SL: [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]\n"+extra,cv::FileStorage::READ|cv::FileStorage::MEMORY);
            return getLiDARCalibration(file["lidar"],p);
        }
    } reader;
    const auto inserted=[&](const LidarParameters& p,double distance) {
        ImuParameters imu{};imu.g=9.81;LocalMap map(p,imu);backend::StateEstimate state;state.timestamp=at(1000000000);state.speedBias.setZero();
        MapUpdate seed;seed.bootstrap=true;
        for(int x=0;x<13;++x)for(int y=0;y<13;++y)seed.cloud.push_back({float(distance+.01*x),float(.01*y),.2f,0,0,1000000000});
        return publishBootstrap(map,seed,state);
    };
    LidarParameters p;
    require(reader.read("  plane_min_points: 12\n  plane_max_eigenvalue_m2: 0.001\n  plane_max_eigenvalue_ratio: 0.1\n  bootstrap_static_duration_s: 2.0\n",p)
        &&p.plane_min_points==12&&p.plane_max_eigenvalue_m2==.001&&p.plane_max_eigenvalue_ratio==.1&&p.bootstrap_static_duration_s==2,
        "plane and static-bootstrap YAML controls were not read");
    for(const char* extra:{"  plane_min_points: 5\n","  plane_min_points: 6.5\n","  plane_max_eigenvalue_m2: -1\n",
        "  plane_max_eigenvalue_ratio: 1.0\n","  bootstrap_static_duration_s: 0.49\n","  bootstrap_static_duration_s: .Nan\n"}) {
        LidarParameters invalid;require(!reader.read(extra,invalid),"invalid plane/bootstrap configuration was accepted");
    }
    p=LidarParameters{};
    require(inserted(p,80)>0,"default map radius must admit points beyond the former 55 m boundary");
    require(reader.read("  map_radius_m: 100.0\n",p)&&inserted(p,80)>0,"100 m YAML radius did not reach the map insertion path");
    require(reader.read("  map_radius_m: 40.0\n",p)&&inserted(p,80)==0&&inserted(p,30)>0,"configured radius must control geometric selection");
    for(const char* value:{"0.0","-1.0",".Nan"})require(!reader.read(std::string("  map_radius_m: ")+value+"\n",p),"invalid map radius was accepted");
}
void rangeAdaptivePlaneSearch() {
    ImuParameters imu{}; imu.g=9.81;
    for(const Eigen::Vector3d origin:{Eigen::Vector3d::Zero().eval(),Eigen::Vector3d(-96,42,9.6)}) {
        LidarParameters options;
        options.voxel_size_m=3; // Enough real tangential extent for a 1.25 m search, without extrapolating a tiny patch.
        LocalMap map(options,imu);
        backend::StateEstimate state;
        state.timestamp=at(1000000000);state.speedBias.setZero();
        state.T_WB.set(origin,Eigen::Quaterniond::Identity());
        MapUpdate seed;seed.bootstrap=true;
        for(int cell=0;cell<16;++cell) for(int x=0;x<9;++x) for(int y=0;y<3;++y)
            seed.cloud.push_back({float(.3+.3*x),float(3*cell+.3+.3*y),3.1f,0,0,1100000000});
        require(publishBootstrap(map,seed,state)>0,"cannot seed supported planes for expanded search");
        VirtualFrame frame;frame.anchor.time=state.timestamp;frame.end=at(1200000000);
        frame.anchor.T_WS=state.T_WB;
        for(int cell=0;cell<16;++cell)
            frame.raw.push_back({0.25f,float(3*cell+.6),3.1f,0,0,1100000000});
        const auto nearMatches=map.prepare(frame,samples(),state);
        require(nearMatches && nearMatches->matches.empty(),"near-range radius admitted a plane 1.25 m away");
        auto fixedOptions=options;
        fixedOptions.plane_search_radius_min_m=fixedOptions.plane_search_radius_max_m=1.5;
        fixedOptions.plane_search_range_ratio=0;
        LocalMap fixed(fixedOptions,imu);require(publishBootstrap(fixed,seed,state)>0,"cannot seed fixed search");
        const auto fixedMatches=fixed.prepare(frame,samples(),state,nullptr,true);
        if(!fixedMatches||fixedMatches->matches.size()!=16) {
            std::cerr<<"radius fixture origin="<<origin.transpose()<<" matches="<<(fixedMatches?fixedMatches->matches.size():0)
                <<" associations="<<(fixedMatches&&fixedMatches->debug?fixedMatches->debug->associations.size():0)
                <<" planes="<<fixed.statistics().planes<<'\n';
            if(!fixed.planeCenters().empty()) std::cerr<<"center="<<fixed.planeCenters().front().transpose()<<'\n';
            if(fixedMatches&&fixedMatches->debug&&!fixedMatches->debug->points.empty()) std::cerr<<"query="<<fixedMatches->debug->points.front().transpose()<<'\n';
        }
        require(fixedMatches && fixedMatches->matches.size()==16,"zero range ratio did not retain a fixed enlarged radius");

        // Keep the same world queries but put the sensor farther away. The
        // supporting planes are two x voxels beyond the old 27-cell query.
        auto farState=state;farState.T_WB.set(origin-Eigen::Vector3d(0,45,0),Eigen::Quaterniond::Identity());
        auto farFrame=frame;farFrame.anchor.T_WS=farState.T_WB;
        for(auto& p:farFrame.raw) p.y+=45;
        const auto farMatches=map.prepare(farFrame,samples(),farState);
        require(farMatches && farMatches->matches.size()==16,"range-dependent query did not reach the sparse supporting planes");
        for(const auto& factor:farMatches->matches)
            require(std::abs(factor.normal.z())>0.999 && std::abs(factor.residual(farState.T_WB,farState.speedBias))<1e-5,
                "expanded query chose an inconsistent plane");

        auto cappedOptions=options;cappedOptions.plane_search_radius_max_m=1.0;
        LocalMap capped(cappedOptions,imu);require(publishBootstrap(capped,seed,state)>0,"cannot seed capped search");
        const auto cappedMatches=capped.prepare(farFrame,samples(),farState);
        require(cappedMatches && cappedMatches->matches.empty(),"plane search ignored its maximum radius");
        for(auto& p:farFrame.raw) p.z+=0.3f;
        const auto outliers=map.prepare(farFrame,samples(),farState);
        require(outliers && outliers->matches.empty(),"expanded search bypassed the point-plane NIS gate");
    }
}

void partialImuBiasJacobians() {
    ImuParameters imu{}; imu.g=9.81;
    VirtualFrame frame;
    frame.anchor.time=at(1001400000);
    frame.end=at(1199000000);
    frame.anchor.T_WS.set(Eigen::Vector3d(1,2,-1),Eigen::Quaterniond(Eigen::AngleAxisd(0.23,Eigen::Vector3d::UnitX())));
    frame.anchor.gyroBias=Eigen::Vector3d(0.01,-0.03,0.03);
    frame.anchor.accelBias=Eigen::Vector3d(0.01,0.02,0.03);
    frame.raw={point(1001400000),point(1163400000)};
    kinematics::Transformation T_SL;
    T_SL.set(Eigen::Vector3d(0.1,-0.2,0.3),Eigen::Quaterniond(Eigen::AngleAxisd(0.31,Eigen::Vector3d::UnitY())));
    const auto imuData=samples(0.45);
    std::vector<Point> output;
    std::vector<PointBiasJacobian> jac;
    std::vector<PointTimeMotion> timeMotion;
    require(deskew(frame,imuData,imu,T_SL,output,&jac,&timeMotion) && jac.size()==2 && timeMotion.size()==2,
        "partial IMU derivatives missing");
    for(int col=0;col<6;++col) {
        constexpr double h=0.002;
        auto a=frame,b=frame;
        auto& ap=col<3?a.anchor.gyroBias:a.anchor.accelBias;
        auto& bp=col<3?b.anchor.gyroBias:b.anchor.accelBias;
        ap[col%3]+=h; bp[col%3]-=h;
        std::vector<Point> pa,pb;
        require(deskew(a,imuData,imu,T_SL,pa) && deskew(b,imuData,imu,T_SL,pb),"perturbed deskew failed");
        const Eigen::Vector3d diff(pa[1].x-pb[1].x,pa[1].y-pb[1].y,pa[1].z-pb[1].z);
        require(((frame.anchor.T_WS*T_SL).q()*diff/(2*h)-jac[1].col(col)).norm()<1e-4,
            "partial IMU bias propagation Jacobian mismatch");
    }
    auto a=frame,b=frame;
    a.raw.back().timestampNs+=100000;
    b.raw.back().timestampNs-=100000;
    std::vector<Point> pa,pb;
    require(deskew(a,imuData,imu,T_SL,pa) && deskew(b,imuData,imu,T_SL,pb),"time-perturbed deskew failed");
    const Eigen::Vector3d diff(pa[1].x-pb[1].x,pa[1].y-pb[1].y,pa[1].z-pb[1].z);
    require(((frame.anchor.T_WS*T_SL).q()*diff/0.0002-timeMotion[1].pointVelocityWorld).norm()<0.003,
        "point-time derivative mismatch");
}

void onlineCalibrationRecovery() {
    constexpr double clockTruth=0.007;
    const Eigen::Vector3d translationTruth(0.035,-0.02,0.045);
    const auto rotationTruth=backend::expSO3(Eigen::Vector3d(0.03,-0.025,0.01));
    const kinematics::Transformation truth(translationTruth,rotationTruth);
    double speed[9]{0.3,-0.1,0.2,0,0,0,0,0,0};
    double pose[7]{0.1,-0.15,0.06,0,0,0,1};
    double extrinsic[7]{0,0,0,0,0,0,1},clock[1]{0};
    ::ceres::Problem::Options options;
    options.cost_function_ownership=::ceres::DO_NOT_TAKE_OWNERSHIP;
    options.manifold_ownership=::ceres::DO_NOT_TAKE_OWNERSHIP;
    backend::LeftSE3Manifold manifold;
    std::vector<std::shared_ptr<::ceres::CostFunction>> costs;
    ::ceres::Problem problem(options);
    for(int i=0;i<120;++i) {
        const double angle=i*0.37;
        PlaneMatch m;
        m.raw={float(2+0.4*std::sin(angle)),float(1.7*std::cos(angle*0.7)),float(0.9*std::sin(angle*0.43)),0,0,0};
        const Eigen::Vector3d raw(m.raw.x,m.raw.y,m.raw.z);
        const Eigen::Matrix3d D=backend::expSO3(Eigen::Vector3d(0.03*std::sin(angle),0.04*std::cos(angle),0.02)).toRotationMatrix();
        const Eigen::Vector3d rate(std::cos(angle*0.6),std::sin(angle*0.53),std::cos(angle*0.27));
        m.pointInBody=D*raw+Eigen::Vector3d(0.1,0.02,0);
        m.normal=Eigen::Vector3d(std::sin(angle*0.97),std::cos(angle*0.63),std::sin(angle*0.47+0.5)).normalized();
        m.dt=0.045+0.01*std::sin(angle); m.gravity=9.81; m.invSigma=20;
        m.calibrationMotion=PlaneMatch::CalibrationMotion{D,raw,rate,0};
        const double t=m.dt+clockTruth;
        m.center=m.pointInBody+D*(rotationTruth*raw+translationTruth-raw)+clockTruth*rate
            +Eigen::Map<const Eigen::Vector3d>(pose)+t*Eigen::Map<const Eigen::Vector3d>(speed)-Eigen::Vector3d(0,0,0.5*m.gravity*t*t);
        const lidar::Calibration actual{truth,clockTruth};
        SpeedAndBias s=Eigen::Map<const SpeedAndBias>(speed);
        require(std::abs(m.residual(kinematics::Transformation(Eigen::Vector3d(pose[0],pose[1],pose[2]),
            Eigen::Quaterniond::Identity()),s,&actual))<1e-10,"reference LiDAR calibration residual mismatch");
        costs.push_back(pointPlaneCost(m));
        problem.AddResidualBlock(costs.back().get(),nullptr,pose,speed,extrinsic,clock);
    }
    problem.SetParameterBlockConstant(pose);
    problem.SetParameterBlockConstant(speed);
    problem.SetManifold(extrinsic,&manifold);
    ::ceres::Solver::Options solver;
    solver.linear_solver_type=::ceres::DENSE_QR;
    solver.function_tolerance=1e-12; solver.gradient_tolerance=1e-12; solver.parameter_tolerance=1e-12;
    ::ceres::Solver::Summary summary;
    ::ceres::Solve(solver,&problem,&summary);
    const Eigen::Quaterniond q(extrinsic[6],extrinsic[3],extrinsic[4],extrinsic[5]);
    require(summary.IsSolutionUsable() && (Eigen::Map<const Eigen::Vector3d>(extrinsic)-translationTruth).norm()<1e-6
        && q.angularDistance(rotationTruth)<1e-6 && std::abs(clock[0]-clockTruth)<1e-7,
        "known extrinsics and clock were not recovered from moving point-plane constraints");

    const auto& cost=*costs[17];
    double r,ambient[7],clockJ;
    const double* blocks[]{pose,speed,extrinsic,clock}; double* jac[]{nullptr,nullptr,ambient,&clockJ};
    require(cost.Evaluate(blocks,&r,jac),"calibration Jacobian evaluation failed");
    Eigen::Matrix<double,7,6,Eigen::RowMajor> plus;
    require(manifold.PlusJacobian(extrinsic,plus.data()),"calibration manifold failed");
    const Eigen::Matrix<double,1,6> J=Eigen::Map<const Eigen::Matrix<double,1,7>>(ambient)*plus;
    constexpr double eps=1e-6;
    for(int i=0;i<6;++i) {
        double d[6]{},a[7],b[7],ra,rb;
        d[i]=eps; manifold.Plus(extrinsic,d,a);
        d[i]=-eps; manifold.Plus(extrinsic,d,b);
        const double* pa[]{pose,speed,a,clock}; const double* pb[]{pose,speed,b,clock};
        cost.Evaluate(pa,&ra,nullptr); cost.Evaluate(pb,&rb,nullptr);
        require(std::abs((ra-rb)/(2*eps)-J[i])<1e-6,"LiDAR extrinsic Jacobian mismatch");
    }
    double ca[]{clock[0]+eps},cb[]{clock[0]-eps},ra,rb;
    const double* pa[]{pose,speed,extrinsic,ca}; const double* pb[]{pose,speed,extrinsic,cb};
    cost.Evaluate(pa,&ra,nullptr); cost.Evaluate(pb,&rb,nullptr);
    require(std::abs((ra-rb)/(2*eps)-clockJ)<1e-6,"LiDAR clock Jacobian mismatch");
}
}

int main() {
    try { tunnelObservability(); pointPlaneNormalParity(); stationaryScanEvidence(); }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    int failures=0;
    for(const auto& test:std::array<std::pair<const char*,void(*)()>,5>{{{"bootstrap_full_cloud",bootstrapKeepsFullCloud},{"bootstrap_half_second",bootstrapWaitsHalfSecond},
        {"bootstrap_interruptions",bootstrapResetsOnMotionAndGaps},{"bootstrap_evidence",bootstrapRejectsUnverifiedAndChangedCalibration},
        {"bootstrap_all_means",bootstrapRetainsAllIntervalMeans}}}) {
        try{test.second();}catch(const std::exception& e){++failures;std::cerr<<"FAIL "<<test.first<<": "<<e.what()<<'\n';}
    }
    try { configurableMapRadius();decodeCloud(); motionAndMetadata(); deskewReferenceParity(); virtualFrames(); partialImuBiasJacobians(); retiredCloudMatchesPointPlane(); stablePlaneFactors(); sparseBootstrap(); rangeAdaptivePlaneSearch(); onlineCalibrationRecovery(); lidarMarginalizationPolicy(); }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    return failures?1:0;
}
