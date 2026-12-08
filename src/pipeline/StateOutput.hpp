#pragma once
#include <backend/ViSlamBackend.hpp>
#include <common/ViInterface.hpp>

namespace cgmli { namespace pipeline {
using StateHistory=AlignedMap<StateId,State>;
backend::StateEstimate bodyPrediction(const State&,const kinematics::Transformation& T_BS);
State sensorState(const backend::StateEstimate&,const kinematics::Transformation& T_BS,
    const ImuMeasurementDeque&,const Eigen::Vector3d& fallbackOmega=Eigen::Vector3d::Zero());
AlignedVector<kinematics::Transformation> cameraExtrinsics(const backend::BackendSnapshot&,
    const cameras::NCameraSystem&,const kinematics::Transformation& T_BS);
std::shared_ptr<MapPointVector> mapPoints(const backend::BackendSnapshot&);
// Apply ONE accepted world-frame rotation to a complete public snapshot/history.
// Sensor-frame biases and angular rates remain in their sensor coordinates.
State rotateWorld(State state,const Eigen::Matrix3d& rotation);
StateHistory rotateWorld(const StateHistory&,const Eigen::Matrix3d& rotation);
void rotateWorld(MapPointVector&,const Eigen::Matrix3d& rotation);
double trackingCoverage(const MultiFrame&,const backend::BackendSnapshot&);
double trackingCoverage(const MultiFrame&,const backend::LandmarkStore&,const backend::BackendGraph&);
bool writeTrajectory(const std::string&,const StateHistory&,bool rpg);
bool writeMap(const std::string&,const MapPointVector&);
} }
