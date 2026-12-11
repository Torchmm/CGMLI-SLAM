#pragma once
#include <chrono>
namespace cgmli { namespace pose_solver {
/// Caller-owned deadline for all rotation/relative solves on one frame.
/// A null budget uses PoseLib's original unbounded-by-time scheduler.
struct RelativeSolveBudget {
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline = Clock::time_point::max();
    bool recovery = false;
    bool expired() const { return Clock::now() >= deadline; }
};
} }
