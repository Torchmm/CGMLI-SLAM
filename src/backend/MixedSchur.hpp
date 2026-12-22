#pragma once
#include <vector>

namespace cgmli::backend::detail {

// Workspace for small mixed windows only. The caller fixes column ordering
// within one GPU linearization and supplies the current plane normal each step.
class MixedSchur {
public:
    bool solve(int states,int points,const int* offsets,const int* columns,
        const double* pose,const double* cross,const double* diagonal,const double* gradient,
        const double* planeH,const double* planeG,double lambda,const double* lower,const double* upper,
        bool fresh,double* step,double& predicted,bool& reused);
private:
    std::vector<double> pointH_,system_,factor_,work_,lastPlane_;
    double lastLambda_=0;
    bool factored_=false;
};

}
