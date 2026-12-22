#include <debug/ModuleDebug.hpp>
#include <iostream>
#include <set>
#include <string>

int main(int argc,char** argv) {
    std::vector<cgmli::debug::ModuleCase> cases;
    cgmli::debug::registerBackendCases(cases);
    cgmli::debug::registerAssociationCases(cases);
    cgmli::debug::registerPoseCases(cases);
    cgmli::debug::registerPipelineCases(cases);
    const std::set<std::string> selected{
        "timedOldestSchurAndRollback","degradedScanKeepsStereoInliers","fixedPoolBudgetRecovery",
        "reanchorInformationAudit","priorCoupledRetirement","promotionSurvivesImpendingEviction",
        "copyOnWriteObservationIndexes","rollbackJournalEdits","persistentWorkerLifetime","sharedComputeBudget","contiguousWindowTables","parallelWindowRollback","redundantFrameKeepsTracksSparse",
        "vinsKeyframeAnchorsAndSecondNew","vinsDepthMigrationKeepsMatureTrack",
        "vinsMigrationKeepsSurvivingAnchor","vinsMigrationRepeatedAndUnsupported",
        "vinsMigrationSphericalTimingGeometry","vinsMigrationDefersUnsupportedPromotion",
        "vinsMigrationRespectsExplicitDepthConstraints","vinsMigrationRejectsSingularAnchorCandidate",
        "appendRejectsPreviousImage","vinsFrontendKeyframePromotion","optimizedDepthKeepsFrontendDomain",
        "runtimeImuOnlyStationarity","runtimeStationarityAndMotionGuards",
        "runtimeZuptCorrectsDriftAndSurvivesEviction","runtimeZuptRetainsImuHistory",
        "absoluteAnalyticRecoveryAndBudgetGuard","pooledRelativeAndLoopFrames","schurGradientRefresh","centralScaleAndRotationFallback",
        "cRecoveryEvidenceAndExpiredBudget","cachedVisualGateMatchesReference",
        "cAbsoluteRecoveryRespectsImuGate","cHealthyPredictionUsesVisualConsensus",
        "cRejectsInconsistentImuRecovery","cNonKeyframeRecoveryKeepsSeedsAndFailureMarksLost",
        "frontendBatchAtomicity","failedSolveRollbackPreservesNextFrame","failedCommitIsTerminal","unaidedTimeoutStopsPropagation","stationaryReinitializationAfterLoss","stationaryLidarReinitializationAfterLoss",
        "stagedMapMatchingAndCoverageFallback","incrementalMotionShiftsAndInvalidates","incrementalPriorMatchesCeres","conditionedMotionAndRollback","gateStatisticsMatchSortedReference","guidedBucketsMatchDenseMask","vinsMigrationReportsRebuiltNis",
        "automaticEvictionKeepsImuChain","disconnectedImuTailRequiresAnchor","windowImuMedianRejectsBeforeCommit",
        "okvisProjectionSearchIncludesImageBorder","okvisNewestStateRefinementIsPrivate",
        "nonImuBootstrapConsumesRelativePose","okvisBackendKeepsChosenSupportPolicy"
    };
    const std::string filter=argc>1?argv[1]:"selected";
    int failures=0,count=0;
    std::set<std::string> executed;
    for(const auto& test:cases) {
        if(filter=="selected"&&!selected.count(test.name))continue;
        if(filter!="selected"&&filter!="all"&&filter!=test.name)continue;
        ++count;executed.insert(test.name);
        try {test.execute();std::cout<<"PASS "<<test.module<<'/'<<test.name<<std::endl;}
        catch(const std::exception& error) {++failures;std::cout<<"FAIL "<<test.module<<'/'<<test.name<<": "<<error.what()<<std::endl;}
    }
    if(filter=="selected")for(const auto& name:selected)if(!executed.count(name)) {
        ++failures;std::cout<<"FAIL missing selected regression: "<<name<<std::endl;
    }
    std::cout<<"Completed "<<count<<" failures "<<failures<<std::endl;
    return failures||!count?1:0;
}
