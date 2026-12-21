#pragma once
#include "LocalMap.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <optional>

namespace cgmli::lidar {

// Intersect projected normal lines in a local transverse plane. Normal signs
// are arbitrary. Reject narrow arcs, corridors and poorly fitted cylinders.
inline PendingMapCommit::Wall fitPipeWall(const MapUpdate& scan) {
    const auto& axis=scan.translation.axis;
    // A smooth cylinder has two null directions (axial translation
    // and roll). A fifth observed direction is not required for a wall.
    if(scan.bootstrap || scan.rank<4 || !scan.translation.weak() ||
       scan.matches.size()<16 || std::abs(axis.squaredNorm()-1.)>1e-6) return {};
    Eigen::Matrix<double,2,3> P;
    P.row(0)=axis.unitOrthogonal().transpose();
    P.row(1)=axis.cross(P.row(0).transpose()).transpose();
    const auto origin=scan.seed.T_WB.r();
    Eigen::Matrix2d A=Eigen::Matrix2d::Zero();
    Eigen::Vector2d b=Eigen::Vector2d::Zero();
    // Occasional axial normals at seams can carry real range. Leave
    // those rows in the joint solve; exclude them only from the wall fit.
    const auto sideWall=[&](const PlaneMatch& m) {return (P*m.normal).squaredNorm()>.8;};
    size_t walls=0;
    double noise=0;
    for(const auto& m:scan.matches) {
        if(!(m.invSigma>0) || !m.normal.allFinite() || !m.center.allFinite()) return {};
        if(!sideWall(m)) continue;
        ++walls;
        const Eigen::Vector2d n=P*m.normal;
        const Eigen::Matrix2d T=Eigen::Matrix2d::Identity()-n*n.transpose()/n.squaredNorm();
        A+=T;
        b.noalias()+=T*(P*(m.center-origin));
        noise+=1./m.invSigma;
    }
    if(walls<16 || walls*4<scan.matches.size()*3) return {};
    const double count=double(walls);
    if(!(A.determinant()>.1*count*count)) return {};
    const Eigen::Vector2d center=A.llt().solve(b);
    double radius=0,second=0,misalignment=0;
    std::array<bool,8> sectors{};
    for(const auto& m:scan.matches) {
        if(!sideWall(m)) continue;
        const Eigen::Vector2d d=P*(m.center-origin)-center;
        const double r=d.norm();
        if(!(r>0) || !std::isfinite(r)) return {};
        const Eigen::Vector2d n=(P*m.normal).normalized();
        misalignment+=1.-std::pow(n.dot(d)/r,2);
        radius+=r;
        second+=r*r;
        const int sector=int(4.*std::atan2(d.y(),d.x())/std::acos(-1.)+4.);
        sectors[std::clamp(sector,0,7)]=true;
    }
    radius/=count;
    const double scatter=std::sqrt(std::max(0.,second/count-radius*radius));
    if(std::count(sectors.begin(),sectors.end(),true)<6 || center.norm()>=radius ||
       misalignment>.04*count || scatter>.08*radius || noise/count>.15*radius) return {};
    return {radius,std::max(scatter,noise/count)};
}

// No body-axis convention or wheel encoder assumed. Compare the axis in
// both world and body coordinates, allowing roll and eigenvector sign flips.
// This soft nonholonomic constraint has exactly zero axial information.
inline std::optional<Eigen::Matrix<double,2,3>> pipeVelocityRows(
    const MapUpdate& scan,PendingMapCommit::Wall wall,const backend::StateEstimate& current,
    const PendingMapCommit& last,const backend::StateEstimate& b,
    const PendingMapCommit& older,const backend::StateEstimate& a,double velocityNoise) {
    if(!(wall.radius>0 && velocityNoise>0)) return {};
    const auto& axis=scan.translation.axis;
    const Eigen::Vector3d body=current.T_WB.q().conjugate()*axis;
    const Eigen::Vector3d velocity=current.speedBias.head<3>();
    const double speed=velocity.dot(axis);
    if(!(std::abs(speed)>3*velocityNoise && velocity.cross(axis).norm()<.2*std::abs(speed))) return {};
    double spread=wall.scatter/wall.radius;
    const auto stable=[&](const PendingMapCommit& p,const backend::StateEstimate& x) {
        if(p.bootstrap || p.rank<4 || p.survivors<16 || p.survivors*4<p.admitted*3 ||
           !p.translation.weak() || !(p.wall.radius>0) ||
           std::abs(p.wall.radius-wall.radius)>.10*wall.radius) return false;
        Eigen::Vector3d n=p.translation.axis;
        if(n.dot(axis)<0) n=-n;
        const Eigen::Vector3d v=x.speedBias.head<3>();
        const double along=v.dot(axis);
        if(!(axis.dot(n)>.997 && body.dot(x.T_WB.q().conjugate()*n)>.997 &&
             speed*along>0 && std::abs(along)>3*velocityNoise &&
             v.cross(axis).norm()<.2*std::abs(along))) return false;
        spread=std::max({spread,n.cross(axis).norm(),p.wall.scatter/p.wall.radius});
        return true;
    };
    const double t1=(b.timestamp-a.timestamp).toSec(), t2=(current.timestamp-b.timestamp).toSec();
    if(!(t1>0 && t2>0 && t1<=.5 && t2<=.5) || !stable(last,b) || !stable(older,a)) return {};
    Eigen::Matrix<double,2,3> rows;
    rows.row(0)=axis.unitOrthogonal().transpose();
    rows.row(1)=axis.cross(rows.row(0).transpose()).transpose();
    return rows/std::hypot(velocityNoise,std::abs(speed)*spread);
}
}
