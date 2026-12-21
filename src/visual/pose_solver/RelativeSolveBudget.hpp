#pragma once
#include <chrono>
namespace cgmli { namespace pose_solver {
/// Caller-owned deadline for all rotation/relative solves on one frame.
/// A null budget uses PoseLib's original unbounded-by-time scheduler.
struct RelativeSolveBudget {
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline = Clock::time_point::max();
    bool recovery = false;
    // Trusted short-baseline prediction for proposal generation only.
    bool inertialProposals = false;
    // Rotation may remain usable even when axial translation is unobservable.
    bool inertialRotation = false;
    double requiredInlierRatio=0;
    mutable std::size_t translationDraws=0,sixPointDraws=0;
    bool expired() const { return Clock::now() >= deadline; }
};
} }
