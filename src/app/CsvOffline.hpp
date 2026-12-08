#pragma once

#include <visualization/ViVisualizer.hpp>
#include <atomic>
#include <memory>

int runCsvOffline(int argc,char** argv,cgmli::ViParameters& parameters,
    std::shared_ptr<cgmli::ViVisualizer::Output> visualization,const std::atomic<bool>* stop);
