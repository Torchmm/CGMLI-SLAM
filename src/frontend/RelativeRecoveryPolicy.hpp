#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace cgmli::frontend_pose {
inline bool recoveryEnabled(const char* name) {
    const char* value = std::getenv(name);
    return !value || std::strcmp(value,"0")!=0;
}
inline double recoveryBudgetMs() {
    const char* value = std::getenv("CGMLI_RELATIVE_BUDGET_MS");
    if (!value) return 80.0;
    char* end = nullptr;
    const double ms = std::strtod(value,&end);
    return end!=value && !*end && std::isfinite(ms) && ms>0.0 ? ms : 80.0;
}
inline int recoveryTier(bool finite,unsigned pastFrames,unsigned verifiedFrames,bool verifiedStereo) {
    if (finite) return 3;
    if (verifiedStereo || (pastFrames>=2 && verifiedFrames)) return 2;
    return pastFrames>=2 ? 1 : 0;
}
inline bool severelyUnsupported(bool degraded,unsigned reliable,unsigned pairs,double rotationSupport,
                                double independentParallaxFraction,unsigned cameraPairs,double gapSeconds) {
    return degraded && reliable < 4 && 5*reliable < pairs && rotationSupport < 0.60 &&
        (independentParallaxFraction < 0.2 || cameraPairs < 2 || (gapSeconds>0.5 && reliable<3));
}
}
