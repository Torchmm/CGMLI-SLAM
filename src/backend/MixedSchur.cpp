#include "MixedSchur.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace cgmli::backend::detail {
bool MixedSchur::solve(int n,int m,const int* offsets,const int* columns,
    const double* pose,const double* cross,const double* diag,const double* gradient,
    const double* planeH,const double* planeG,double lambda,const double* lower,const double* upper,
    bool fresh,double* step,double& predicted,bool& reused) {
    using Matrix=Eigen::Map<Eigen::MatrixXd>;
    using Vector=Eigen::Map<Eigen::VectorXd>;
    using Input=Eigen::Map<const Eigen::MatrixXd>;
    const int size=n*n;
    reused=false;
    if(fresh) factored_=false;
    if(!fresh && !factored_) return false;
    pointH_.resize(size); system_.resize(size); factor_.resize(size); work_.resize(2*n);
    Matrix points(pointH_.data(),n,n),A(system_.data(),n,n),L(factor_.data(),n,n);
    // Row-major upper triangles become column-major lower triangles.
    const Input base(pose,n,n),planes(planeH,n,n);
    Vector x(step,n),b(work_.data(),n),ap(work_.data()+n,n);
    b=-Eigen::Map<const Eigen::VectorXd>(gradient,n)-Eigen::Map<const Eigen::VectorXd>(planeG,n);
    const auto subtractOuter=[&](Matrix& target,int k,double inverse) {
        for(int i=offsets[k];i<offsets[k+1];++i) {
            const double v=inverse*cross[i];
            auto* column=target.data()+columns[i]*n;
            for(int j=i;j<offsets[k+1];++j) column[columns[j]]-=v*cross[j];
        }
    };
    // For ordinary depths the damped inverse is 1 / ((1+lambda)*d).
    // Cache their undamped rank-one sum. Points below the damping floor
    // must be treated individually, including entirely unobserved depths.
    if(fresh) {
        points.setZero();
        for(int k=0;k<m;++k) if(diag[k]>=1.e-6) subtractOuter(points,k,1./diag[k]);
    }
    const auto damped=[&](int k){ return diag[k]+lambda*std::max(diag[k],1.e-6); };
    // Reuse only for an identical damped model. fresh invalidates all
    // device blocks, even when the next window happens to have the same size.
    reused=factored_ && lambda==lastLambda_ && lastPlane_.size()==std::size_t(size) &&
        std::equal(lastPlane_.begin(),lastPlane_.end(),planeH);
    if(!reused) {
        A.triangularView<Eigen::Lower>()=base+planes+points*(1./(1.+lambda));
        for(int i=0;i<n;++i) A(i,i)+=lambda*std::max(base(i,i)+planes(i,i),1.e-6);
    }
    for(int k=0;k<m;++k) {
        const double inverse=1./damped(k);
        if(!reused && diag[k]<1.e-6) subtractOuter(A,k,inverse);
        const double g=gradient[n+k]*inverse;
        for(int j=offsets[k];j<offsets[k+1];++j) b[columns[j]]+=cross[j]*g;
    }
    if(!reused) {
        L.triangularView<Eigen::Lower>()=A;
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(L);
        factored_=llt.info()==Eigen::Success;
        if(!factored_) return false;
        lastLambda_=lambda;
        lastPlane_.assign(planeH,planeH+size);
    }
    x=b;
    L.triangularView<Eigen::Lower>().solveInPlace(x);
    L.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
    if(!x.allFinite()) return false;
    for(int i=0;i<n;++i) x[i]=std::clamp(x[i],lower[i],upper[i]);
    // Evaluate the original undamped quadratic at the actual bounded step.
    ap.noalias()=base.selfadjointView<Eigen::Lower>()*x;
    ap.noalias()+=planes.selfadjointView<Eigen::Lower>()*x;
    predicted=0;
    for(int i=0;i<n;++i) predicted-=x[i]*(gradient[i]+planeG[i]+.5*ap[i]);
    for(int k=0;k<m;++k) {
        double g=gradient[n+k];
        for(int j=offsets[k];j<offsets[k+1];++j) g+=cross[j]*x[columns[j]];
        const double delta=-g/damped(k);
        if(!std::isfinite(delta)) return false;
        step[n+k]=std::clamp(delta,lower[n+k],upper[n+k]);
        predicted-=step[n+k]*(g+.5*diag[k]*step[n+k]);
    }
    return std::isfinite(predicted);
}
}
