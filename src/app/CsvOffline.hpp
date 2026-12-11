/**
 * 【中文阅读导航】
 * CSV 回放入口声明。参数由应用层读取，visualization 与 stop 由外层控制。
 * 实现见 CsvOffline.cpp；此入口复用同一个 ThreadedSlam，而不是另一套估计算法。
 */
#pragma once

#include <visualization/ViVisualizer.hpp>
#include <atomic>
#include <memory>

int runCsvOffline(int argc,char** argv,cgmli::ViParameters& parameters,
    std::shared_ptr<cgmli::ViVisualizer::Output> visualization,const std::atomic<bool>* stop);
