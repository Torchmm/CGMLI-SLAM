// Direct numerical check of a mixed visual/prior chord step on CUDA.
#include <backend/VisualCudaBatch.hpp>
#include <cuda_runtime_api.h>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace cgmli::backend::detail;

static void require(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}

int main() {
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    try {
        // Same-epoch stereo, unit baseline, axial bearing: r(rho)=-atan(rho).
        VisualBatchInput f;
        f.blocks=3; f.extrinsic=1; f.range=2;
        f.offsets[1]=7; f.offsets[2]=14;
        f.sizes[0]=f.sizes[1]=7; f.sizes[2]=1;
        f.derivativeMask=4; f.jacobianSize=2;
        f.anchorStatic[2]=f.measuredStatic[2]=f.measured[2]=1;
        for(int i:{0,4,8}) f.anchorRotation[i]=f.measuredRotation[i]=1;
        f.measuredTranslation[0]=1;
        f.measurement[0]=f.measurement[4]=1;
        DirectVisualLayout row;
        row.width[2]=1; row.huberScale=.4;
        std::vector<double> values(15);
        values[6]=values[13]=1;
        // Prior r=2*rho-1. Keep rho as a retained scalar for readNormal().
        GpuRetainedFactors prior;
        prior.rows=prior.chartSize=1;
        prior.priorData={0.,2.,-1.};
        prior.priorBlocks.push_back({{14,0,1,1,GpuChart::Euclidean},0,0,1});
        prior.priors.push_back({0,1,0,1,1,1,2,0});
        VisualCudaBatch batch;
        for(double rho:{1.,.2}) {
            values[14]=rho;
            require(batch.linearizeSchur({f},values,2,{row},{1.},1,0,true) &&
                batch.configureRetained(prior) && batch.linearizeRetained(),"build CUDA model");
            double h=0,g=0,cost=0,norm=0;
            require(batch.readNormal(&h,&g,cost,norm),"read initial normal");
            const double saved=h;
            const double planeH=3.,planeG=-.25,lambda=.01;
            VisualSchurStep first;
            require(batch.prepareMixedSolve() && batch.solveOnline(lambda,&planeH,&planeG,{-10.},{10.},true,first) &&
                first.hostDownloads==1 && !first.reusedFactor,"each new topology needs a fresh host factor");
            const double next=rho==1.?.2:1.;
            values[14]=next;
            double actual=0;
            require(batch.trialCost(values,actual) && batch.refreshAcceptedGradient(),"refresh accepted trial");
            require(!batch.refreshAcceptedGradient(),"trial cannot be consumed twice");
            require(batch.readNormal(&h,&g,cost,norm),"read chord normal");
            const double angle=std::atan(next);
            const double expectedG=std::min(.4,angle)/(1+rho*rho)+2*(2*next-1);
            const double expectedCost=(angle>.4?.4*(angle-.2):.5*angle*angle)+.5*(2*next-1)*(2*next-1);
            require(saved==h && std::abs(g-expectedG)<1e-11 && std::abs(cost-expectedCost)<1e-11 &&
                cost==actual && std::abs(norm-(std::min(.4,angle)*angle+(2*next-1)*(2*next-1)))<1e-11,
                "stale residual, incorrect Huber transition or changed curvature");
            // The CPU plane block changes even though GPU curvature is frozen.
            const double delta=-(expectedG+planeG)/((h+planeH)*(1+lambda));
            VisualSchurStep step;
            require(batch.solveOnline(lambda,&planeH,&planeG,{-10.},{10.},true,step) &&
                step.hostCholesky && step.reusedFactor && step.hostDownloads==1 && std::abs(step.increment[0]-delta)<1e-11 &&
                std::abs(step.cost-expectedCost)<1e-11 &&
                std::abs(step.predictedReduction+delta*(expectedG+planeG+.5*(h+planeH)*delta))<1e-11,
                "mixed Schur correction uses the new gradient and current plane normal");
            require(batch.trialCost(values,actual) && !batch.refreshAcceptedGradient(),
                "a second chord step needs fresh derivatives");
        }
        // Make the observing body independent. The scalar depth is now
        // eliminated, and its cross term with the observer translation is nonzero.
        f.blocks=4; f.observer=3; f.offsets[3]=15; f.sizes[3]=7;
        f.derivativeMask=12; f.jacobianSize=16;
        row.huberScale=0.; row.column[2]=1; row.width[3]=1; row.plus[3]=1;
        values.resize(22,0.); values[21]=1.; values[14]=.5;
        require(batch.linearizeSchur({f},values,16,{row},{1.,1.,0.,0.,0.,0.,0.,0.},1,1,true) &&
            batch.configureRetained({}) && batch.linearizeRetained() && batch.prepareMixedSolve(),"pack sparse cross");
        const double h=2.,g=-.2;
        bool fresh=true;
        for(const double damping:{.01,.03}) {
            const double a=(h+.16)*(1+damping),b=.32,d=.64*(1+damping);
            const double u=g+.4*std::atan(.5),v=.8*std::atan(.5);
            const double x=(b*v-d*u)/(a*d-b*b),y=(-v-b*x)/d;
            VisualSchurStep step;
            require(batch.solveOnline(damping,&h,&g,{-10.,-10.},{10.,10.},fresh,step) &&
                step.hostDownloads==int(fresh) && !step.reusedFactor &&
                std::abs(x-step.increment[0])<1.e-10 && std::abs(y-step.increment[1])<1.e-10,
                "sparse cross packing, damped retry or depth back-substitution");
            fresh=false;
        }
        // A moving body with a whitened, robust plane. Its only nonzero
        // columns are tx, vx and bgx. Put the speed block before the pose.
        f.blocks=3; f.observer=0; f.derivativeMask=4; f.jacobianSize=2;
        row.column[2]=15; row.width[3]=0; row.plus[2]=123;
        values.resize(31,0.);
        values[21]=1.; values[25]=.1;
        GpuRetainedFactors planes;
        GpuPlane plane{};
        plane.normal[0]=2; plane.point[0]=.5; plane.bias[0]=.25;
        plane.dt=.2; plane.constant=-.05; plane.huber=.5;
        planes.planes.push_back(plane);
        planes.tiles.push_back({15,22,9,0,0,1});
        std::vector<GpuVariable> vars{{{15,9,6,7,GpuChart::LeftSE3},0},{{22,0,9,9},42},{{14,15,1,1},123}};
        std::vector<double> lo(16,-10.),hi(16,10.),lifts(124);
        lifts[123]=1; lo[15]=.01;
        require(batch.linearizeSchur({f},values,2,{row},lifts,16,0,true) &&
            batch.configureRetained(planes) && batch.configureResident(vars,lo,hi) &&
            batch.linearizeRetained(),"resident plane build");
        std::vector<double> H(256),G(16);
        double cost=0,norm=0;
        require(batch.readNormal(H.data(),G.data(),cost,norm),"read full normal");
        require(std::abs(H[9*16+9]-2.)<1e-11 && std::abs(H[9]-.4)<1e-11 &&
            std::abs(G[9]-1.)<1e-11 && std::abs(G[3]-.25)<1e-11 &&
            std::abs(cost-.375-.5*std::pow(std::atan(.5),2))<1e-11,"resident plane normal");
        VisualSchurStep first,chord;
        require(batch.solveOnline(.01,nullptr,nullptr,lo,hi,true,first),"resident initial step");
        require(first.trialValid && first.trialCost<cost && !first.reusedFactor,"resident first trial");
        batch.acceptResident();
        require(batch.refreshAcceptedGradient() && batch.readNormal(H.data(),G.data(),cost,norm) &&
            std::abs(cost-first.trialCost)<1e-11 && std::abs(H[153]-2.)<1e-11 &&
            std::abs(G[9]-2.*.01/3.01)<1e-10,"resident Huber chord gradient");
        require(batch.solveOnline(.01,nullptr,nullptr,lo,hi,true,chord) &&
            chord.trialValid && chord.reusedFactor && chord.trialCost<first.trialCost,"resident factor reuse");
        // Same trials batched on a single stream. Until acceptResident()
        // the extra evaluation must not modify the accepted state.
        require(batch.linearizeSchur({f},values,2,{row},lifts,16,0,true) &&
            batch.configureRetained(planes) && batch.configureResident(vars,lo,hi) &&
            batch.linearizeRetained(),"paired plane build");
        VisualSchurStep a,b;
        std::vector<double> state;
        require(batch.solveOnline(.01,nullptr,nullptr,lo,hi,true,a,true) && a.paired &&
            batch.readResident(state) && state==values && std::abs(a.trialCost-first.trialCost)<1e-11,
            "speculative candidate leaked before acceptance");
        batch.acceptResident();
        require(batch.refreshAcceptedGradient() && batch.solveOnline(.01,nullptr,nullptr,lo,hi,true,b) &&
            b.fromPair && b.reusedFactor && b.trialValid && std::abs(b.trialCost-chord.trialCost)<1e-11 &&
            std::abs(b.predictedReduction-chord.predictedReduction)<1e-11,"paired chord differs from separate steps");
        batch.acceptResident();
        require(batch.readResident(state) && state[14]>=.01 && state[15]!=values[15],"commit paired state");
        // A full tile and a partial tile, same anchor. Rotate the point
        // 90 degrees around Z and include bias, translation and velocity.
        {
            auto x=values;
            x[15]=.3; x[16]=-.1; x[17]=.5;
            x[20]=x[21]=std::sqrt(.5); x[22]=.25; x[24]=-.35;
            auto p=plane;
            p.point[2]=1.; p.normal[0]=1.1; p.normal[1]=-.8; p.normal[2]=.6;
            // Corrected world point before the velocity term = (.3,.425,1.5).
            const double J[15]={.22,-.16,.12,-.2,0,0,0,0,0,1.1,-.8,.6,
                .425*.6+1.5*.8,1.5*1.1-.3*.6,-.3*.8-.425*1.1};
            GpuRetainedFactors tiled;
            tiled.tiles={{15,22,9,0,0,32},{15,22,9,0,32,3}};
            double weights=0,weighted=0,expected=.5*std::pow(std::atan(.5),2);
            for(int k=0;k<35;++k) {
                p.constant=.1*k-2.5; p.huber=k%2?.5:0;
                tiled.planes.push_back(p);
                const double r=.35*1.1-.425*.8+1.43*.6+p.constant;
                const double w=p.huber && std::abs(r)>.5?.5/std::abs(r):1.;
                weights+=w; weighted+=w*r;
                expected+=w<1.?.5*(std::abs(r)-.25):.5*r*r;
            }
            require(batch.linearizeSchur({f},x,2,{row},lifts,16,0,true) &&
                batch.configureRetained(tiled) && batch.linearizeRetained() &&
                batch.readNormal(H.data(),G.data(),cost,norm) && std::abs(cost-expected)<1.e-10,
                "multiple plane tiles robust cost");
            for(int i=0;i<15;++i) {
                require(std::abs(G[i]-weighted*J[i])<1.e-10,"rotated plane gradient");
                for(int j=i;j<15;++j)
                    require(std::abs(H[16*i+j]-weights*J[i]*J[j])<1.e-10,"rotated plane curvature");
            }
        }
        // Repeat with a nonzero depth-pose cross block. Check both the
        // damped retry and the bounded back-substitution after a rejection.
        f.blocks=4; f.observer=3; f.derivativeMask=12; f.jacobianSize=16;
        row.width[3]=6; row.plus[3]=0; row.column[3]=9;
        for(int i=0;i<3;++i) {
            lifts[6*i+i]=1;
            lifts[6*(i+3)+i+3]=.5;
        }
        std::vector<double> reference;
        for(bool paired:{false,true}) {
            require(batch.linearizeSchur({f},values,16,{row},lifts,15,1,true) &&
                batch.configureRetained(planes) && batch.configureResident(vars,lo,hi) &&
                batch.linearizeRetained(),"coupled plane build");
            require(batch.solveOnline(.01,nullptr,nullptr,lo,hi,true,a,paired) &&
                batch.linearizeResident() && batch.solveOnline(.1,nullptr,nullptr,lo,hi,true,a,paired) &&
                !a.reusedFactor && a.trialValid,"discard speculative pair and increase damping");
            batch.acceptResident();
            require(batch.refreshAcceptedGradient() && batch.solveOnline(.1,nullptr,nullptr,lo,hi,true,b) &&
                b.fromPair==paired && b.reusedFactor && b.trialValid,"depth chord");
            batch.acceptResident();
            require(batch.readResident(state),"read depth chord");
            if(!paired) reference=state;
            else for(size_t i=0;i<state.size();++i)
                require(std::abs(state[i]-reference[i])<1.e-9,"paired depth result mismatch");
        }
        std::cout<<"CUDA Schur gradient and prior checks passed\n";
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
