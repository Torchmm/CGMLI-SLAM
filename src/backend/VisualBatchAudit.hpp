/*
 * 中文阅读导引：VisualBatchAudit.hpp
 * 视觉批量评估的数值审计：以 Ceres 参考残差/Jacobian 为基准，比较批量结果和直接正规方程。
 * 比较需要相同参数顺序、局部 lift、白化和鲁棒核；该层输出诊断，不承担测量生命周期或状态提交。
 */
#pragma once

#include "WindowVisualFactor.hpp"
#include <ceres/problem.h>

namespace cgmli::backend::detail {

struct VisualAuditReport {
    bool host=false,cuda=false,normal=false,schur=false;
    bool direct=false;
    double residual=0,jacobian=0,normalH=0,normalG=0,reducedH=0,reducedG=0;
    double directH=0,directG=0,directStep=0;
};

VisualAuditReport auditVisualWindow(::ceres::Problem&,VisualEvaluationCache&,
    const std::vector<double*>& variables,const std::vector<int>& retained,const std::vector<int>& eliminated,
    const std::vector<::ceres::ResidualBlockId>& visual,double huberScale);

}
