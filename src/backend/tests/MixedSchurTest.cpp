#include <backend/MixedSchur.hpp>
#include <Eigen/Cholesky>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace cgmli::backend::detail;

int main() {
    // Four retained states and three independent depths. Include an empty
    // support and a weak depth in the absolute damping floor.
    const int offsets[]={0,2,5,5},columns[]={0,2,0,1,3};
    const double pose[]={4,1,0,0, 0,5,0,0, 0,0,3,0, 0,0,0,2};
    const double cross[]={.3,.5,.0001,-.0002,.0001},diag[]={3.,1.e-7,1.};
    double plane[16]={},planeG[]={.4,-.2,0.,.5};
    double g[]={.3,-.2,.2,.5,.4,.00001,-.1},step[7];
    double lower[]={-10,-10,-10,-10,-10,-1000000,-10},upper[]={10,10,10,10,10,1000000,10};
    MixedSchur model;
    const auto check=[&](double lambda,bool fresh,bool clipped,bool expectReuse) {
        Eigen::MatrixXd h=Eigen::MatrixXd::Zero(7,7);
        Eigen::VectorXd rhs=Eigen::Map<Eigen::VectorXd>(g,7);
        for(int i=0;i<4;++i) {
            rhs[i]+=planeG[i];
            for(int j=i;j<4;++j) h(i,j)=h(j,i)=plane[4*i+j]+pose[4*i+j];
        }
        for(int k=0;k<3;++k) {
            h(k+4,k+4)=diag[k];
            for(int j=offsets[k];j<offsets[k+1];++j) h(columns[j],k+4)=h(k+4,columns[j])=cross[j];
        }
        Eigen::MatrixXd a=h;
        a.diagonal()+=lambda*h.diagonal().cwiseMax(1.e-6);
        Eigen::VectorXd x=a.llt().solve(-rhs);
        if(clipped) {
            lower[0]=0.; upper[6]=.01;
            x[0]=0.;
            x.tail(3)=(-rhs.tail(3)-a.bottomLeftCorner(3,4)*x.head(4)).cwiseQuotient(a.diagonal().tail(3));
            x[6]=.01;
        }
        const double reduction=-x.dot(rhs+.5*h*x);
        bool reused=false; double predicted=0;
        if(!model.solve(4,3,offsets,columns,pose,cross,diag,g,plane,planeG,lambda,
            lower,upper,fresh,step,predicted,reused) || reused!=expectReuse ||
            !Eigen::Map<Eigen::VectorXd>(step,7).isApprox(x,1.e-8) || std::abs(reduction-predicted)>1.e-9)
        {
            std::cerr<<"lambda="<<lambda<<" fresh="<<fresh<<" reused="<<reused<<" predicted="<<predicted
                <<" expected="<<reduction<<" error="<<(Eigen::Map<Eigen::VectorXd>(step,7)-x).transpose()<<std::endl;
            throw std::runtime_error("mixed Schur step or model prediction disagrees with dense solve");
        }
    };
    check(.0001,true,false,false);
    g[0]=.8; planeG[1]=.15;
    check(.0001,false,false,true);
    plane[5]=1.e-7;
    check(.0001,false,false,false); // any change to the plane matrix invalidates LLT
    check(.00009999,false,false,false); // damping changed
    for(int i=0;i<4;++i) plane[5*i]=10.*(1<<i);
    check(.1,false,false,false);
    check(.1,true,true,false);
    std::cout<<"Mixed Schur dense reference checks passed\n";
}
