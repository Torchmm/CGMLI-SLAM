#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
namespace cgmli::frontend_association {
/// Measured support in the current fixed-lag window. A healthy frame is a
/// historical support signal. Stereo verification uses the fixed rig baseline.
struct TrackEvidence {
    bool finite=false;
    std::size_t observedEpochs=0;
    std::size_t validatedEpochs=0;
    bool consistentStereo=false;
    int tier() const {
        if (finite) return 3;
        if (consistentStereo || (observedEpochs>=2 && validatedEpochs>0)) return 2;
        return observedEpochs ? 1 : 0;
    }
};
/// Independent from Options so existing callers and backend views retain their ABI.
struct RecoveryMatching {
    bool boundedSeedSearch=false;
    bool rankSeedContinuations=false;
    bool retainSupportedSeeds=false;
    bool translationUncertain=false;
    std::size_t sourceLimit=2, queriesPerPair=72, candidatesPerQuery=32;
    double nearDepthM=.45, farDepthM=24.;
    double minimumTranslationSlackM=.04, maximumTranslationSlackM=.30;
    double translationSlackMps=.55, rotationSlackRad=.045, maximumEnvelopeRad=.65;
    double largeCaptureGapSeconds=.175, maximumSeedExtensionSeconds=.5;
};
namespace detail {
struct SeedSearchEnvelope {
    std::array<Eigen::Vector3d,3> axes;
    std::array<double,3> cosineLimits;
    double score(const Eigen::Vector3d& unitRay) const {
        double best=-2.0;
        for (std::size_t i=0;i<axes.size();++i) {
            const double cosine=axes[i].dot(unitRay);
            if(cosine>=cosineLimits[i]) best=std::max(best,cosine);
        }
        return best;
    }
    bool contains(const Eigen::Vector3d& unitRay) const { return score(unitRay)>=-1.0; }
};
/// Spherical caps covering a depth interval under a bounded displacement.
/// The centre shift from measured camera lever arms is retained. Slack terms
/// describe a recovery envelope and have no covariance interpretation.
inline SeedSearchEnvelope seedSearchEnvelope(const Eigen::Vector3d& rotatedRay,
    const Eigen::Vector3d& lever, double elapsed, const RecoveryMatching& config) {
    SeedSearchEnvelope result;
    const double slack=std::clamp(config.translationSlackMps*elapsed,
        config.minimumTranslationSlackM,config.maximumTranslationSlackM);
    const double nearest=1.0/config.nearDepthM, farthest=1.0/config.farDepthM;
    for (std::size_t i=0;i<result.axes.size();++i) {
        const double fraction=double(i)/result.axes.size(), next=double(i+1)/result.axes.size();
        const double depthNear=1.0/(nearest+(farthest-nearest)*fraction);
        const double depthFar=1.0/(nearest+(farthest-nearest)*next);
        const Eigen::Vector3d p=rotatedRay*depthNear+lever, q=rotatedRay*depthFar+lever;
        if (p.squaredNorm()<1e-20 || q.squaredNorm()<1e-20) {
            result.axes[i]=rotatedRay;
            result.cosineLimits[i]=std::cos(config.maximumEnvelopeRad);
            continue;
        }
        const Eigen::Vector3d a=p.normalized(), b=q.normalized();
        const Eigen::Vector3d sum=a+b;
        result.axes[i]=sum.squaredNorm()>1e-20 ? sum.normalized() : rotatedRay;
        const double span=.5*std::acos(std::clamp(a.dot(b),-1.0,1.0));
        const double depth=std::clamp(-rotatedRay.dot(lever),depthNear,depthFar);
        const double range=(rotatedRay*depth+lever).norm();
        const double shift=range>slack ? std::asin(slack/range) : config.maximumEnvelopeRad;
        result.cosineLimits[i]=std::cos(std::min(config.maximumEnvelopeRad,span+shift+config.rotationSlackRad));
    }
    return result;
}
}
}
