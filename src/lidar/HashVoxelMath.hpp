#pragma once
// Shared CPU/CUDA geometry. No Eigen, allocation, pointers between voxels, or filter state.
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define CGMLI_LIDAR_HD __host__ __device__
#else
#define CGMLI_LIDAR_HD
#endif
namespace cgmli::lidar::hashvoxel {
constexpr int samplesPerVoxel=24;
constexpr int maximumEffectiveSupport=256;
struct Vec {
    double x=0,y=0,z=0;
    CGMLI_LIDAR_HD double& operator[](int i) { return i==0?x:(i==1?y:z); }
    CGMLI_LIDAR_HD double operator[](int i) const { return i==0?x:(i==1?y:z); }
};
CGMLI_LIDAR_HD inline Vec operator+(Vec a,Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
CGMLI_LIDAR_HD inline Vec operator-(Vec a,Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
CGMLI_LIDAR_HD inline Vec operator*(Vec a,double s) { return {a.x*s,a.y*s,a.z*s}; }
CGMLI_LIDAR_HD inline double dot(Vec a,Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
CGMLI_LIDAR_HD inline Vec cross(Vec a,Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
CGMLI_LIDAR_HD inline double maximum(double a,double b) { return a>b?a:b; }
CGMLI_LIDAR_HD inline double minimum(double a,double b) { return a<b?a:b; }
struct Mat {
    double a[9]{};
    CGMLI_LIDAR_HD double& operator()(int r,int c) { return a[3*r+c]; }
    CGMLI_LIDAR_HD double operator()(int r,int c) const { return a[3*r+c]; }
};
CGMLI_LIDAR_HD inline Mat identity() { Mat m; m(0,0)=m(1,1)=m(2,2)=1; return m; }
CGMLI_LIDAR_HD inline Vec operator*(const Mat& m,Vec p) {
    return {m(0,0)*p.x+m(0,1)*p.y+m(0,2)*p.z,m(1,0)*p.x+m(1,1)*p.y+m(1,2)*p.z,m(2,0)*p.x+m(2,1)*p.y+m(2,2)*p.z};
}
CGMLI_LIDAR_HD inline Mat operator+(Mat a,Mat b) { for(int i=0;i<9;++i) a.a[i]+=b.a[i]; return a; }
CGMLI_LIDAR_HD inline Mat operator-(Mat a,Mat b) { for(int i=0;i<9;++i) a.a[i]-=b.a[i]; return a; }
CGMLI_LIDAR_HD inline Mat operator*(Mat a,double s) { for(int i=0;i<9;++i) a.a[i]*=s; return a; }
CGMLI_LIDAR_HD inline Mat transpose(Mat a) { Mat b; for(int i=0;i<3;++i) for(int j=0;j<3;++j) b(i,j)=a(j,i); return b; }
CGMLI_LIDAR_HD inline Mat operator*(Mat a,Mat b) { Mat c; for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k) c(i,j)+=a(i,k)*b(k,j); return c; }
CGMLI_LIDAR_HD inline Mat skew(Vec a) { Mat m; m(0,1)=-a.z;m(0,2)=a.y;m(1,0)=a.z;m(1,2)=-a.x;m(2,0)=-a.y;m(2,1)=a.x;return m; }
CGMLI_LIDAR_HD inline Mat expSO3(Vec a) {
    const double t2=dot(a,a),t=sqrt(t2);
    const double A=t2<1e-12?1-t2/6:sin(t)/t,B=t2<1e-12?0.5-t2/24:(1-cos(t))/t2;
    const Mat K=skew(a); return identity()+K*A+(K*K)*B;
}
CGMLI_LIDAR_HD inline Mat leftJacobian(Vec a) {
    const double t2=dot(a,a),t=sqrt(t2);
    const double B=t2<1e-12?0.5-t2/24:(1-cos(t))/t2,C=t2<1e-12?1.0/6-t2/120:(t-sin(t))/(t2*t);
    const Mat K=skew(a); return identity()+K*B+(K*K)*C;
}
// Deterministic symmetric Jacobi eigensolver. Columns are sorted, orthonormal eigenvectors.
CGMLI_LIDAR_HD inline void eigen(Mat a,double* values,Mat& v) {
    v=identity();
    for(int sweep=0;sweep<16;++sweep) {
        int p=0,q=1;
        if(fabs(a(0,2))>fabs(a(p,q))) {p=0;q=2;}
        if(fabs(a(1,2))>fabs(a(p,q))) {p=1;q=2;}
        if(fabs(a(p,q))<1e-14) break;
        const double angle=0.5*atan2(2*a(p,q),a(q,q)-a(p,p)),c=cos(angle),s=sin(angle);
        Mat j=identity();j(p,p)=j(q,q)=c;j(p,q)=s;j(q,p)=-s;
        a=transpose(j)*a*j; v=v*j;
    }
    for(int i=0;i<3;++i) values[i]=maximum(0,a(i,i));
    for(int i=0;i<2;++i) for(int j=i+1;j<3;++j) if(values[j]<values[i]) {
        const double temp=values[i];values[i]=values[j];values[j]=temp;
        for(int k=0;k<3;++k) {const double t=v(k,i);v(k,i)=v(k,j);v(k,j)=t;}
    }
}
struct Key {
    int x=0,y=0,z=0,level=0;
    CGMLI_LIDAR_HD bool operator==(Key b) const {return x==b.x&&y==b.y&&z==b.z&&level==b.level;}
};
CGMLI_LIDAR_HD inline uint64_t mix(uint64_t x) { x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31); }
CGMLI_LIDAR_HD inline uint64_t hash(Key k) {return mix(uint32_t(k.x))^mix(uint64_t(uint32_t(k.y))+0x12345678ULL)^mix(uint64_t(uint32_t(k.z))+0xabcdef01ULL)^mix(k.level+17);}
enum class State : uint8_t { Empty, Accumulating, Plane, Split, NonPlanar };
struct Sample { Vec point; Mat covariance; };
struct Node {
    Key key;
    State state=State::Empty;
    uint32_t count=0,sampleCount=0;
    uint64_t lastUpdate=0;
    Vec mean,normal;
    Mat covariance,scatter,noiseSum;
    // Sufficient statistics of measurement covariance, relative to the first
    // point in this voxel. They propagate plane uncertainty without keeping a
    // raw scan or estimating geometry from a small, jittering display reservoir.
    Vec statisticsOrigin;
    Mat noiseFirst[3],noiseSecond[6];
    double eigenvalues[3]{},planeCovariance[36]{},curvatureError=0,confidence=0;
    Sample samples[samplesPerVoxel];
};
struct Options {
    double rootSize=0.6,allowedError=0.025,rangeSigma=0.015,angleSigma=0.001;
    int minimumPlanePoints=6;
    double maximumPlaneEigenvalue=0.0025,maximumPlaneEigenvalueRatio=0.25;
    double residualSigma=0.06,searchMin=0.3,searchRatio=0.024,searchMax=1.5,nis=6.634896601;
    double radius=100;
    // Common map uncertainty does not shrink with support count. This is a conservative
    // floor, not an assertion that correlated historic poses have become independent.
    double mapSigma=0.015;
    int maxLevel=2,capacity=4096,slots=8192; // Initial allocation; storage grows before insertion.
};
CGMLI_LIDAR_HD inline double cellSize(const Options& o,int level) {return o.rootSize/double(1<<level);}
CGMLI_LIDAR_HD inline Key keyOf(Vec p,const Options& o,int level) {const double s=cellSize(o,level);return {int(floor(p.x/s)),int(floor(p.y/s)),int(floor(p.z/s)),level};}
CGMLI_LIDAR_HD inline Mat measurementCovariance(Vec ray,Mat rotation,const Options& o) {
    const double r2=dot(ray,ray),tangent=r2*o.angleSigma*o.angleSigma;
    Mat c=identity()*tangent;
    if(r2>1e-12) for(int i=0;i<3;++i) for(int j=0;j<3;++j) c(i,j)+=(o.rangeSigma*o.rangeSigma-tangent)*ray[i]*ray[j]/r2;
    return rotation*c*transpose(rotation);
}
CGMLI_LIDAR_HD inline int symmetricIndex(int a,int b) {
    if(a>b) {const int t=a;a=b;b=t;}
    return a==0?b:(a==1?b+2:5);
}
CGMLI_LIDAR_HD inline void addSample(Node& n,Sample s,uint64_t stamp) {
    if(!n.count) n.statisticsOrigin=s.point;
    const Vec delta=s.point-n.mean;
    ++n.count;n.mean=n.mean+delta*(1.0/n.count);n.lastUpdate=stamp;
    const Vec corrected=s.point-n.mean,local=s.point-n.statisticsOrigin;
    for(int a=0;a<3;++a) for(int b=0;b<3;++b) n.scatter(a,b)+=delta[a]*corrected[b];
    n.noiseSum=n.noiseSum+s.covariance;
    for(int a=0;a<3;++a) {
        n.noiseFirst[a]=n.noiseFirst[a]+s.covariance*local[a];
        for(int b=a;b<3;++b) n.noiseSecond[symmetricIndex(a,b)]=n.noiseSecond[symmetricIndex(a,b)]+s.covariance*(local[a]*local[b]);
    }
    if(n.sampleCount<samplesPerVoxel) n.samples[n.sampleCount++]=s;
    else { // Bounded, deterministic reservoir; never freeze the map after 256 points.
        const uint64_t selected=mix(uint64_t(n.count)^hash(n.key))%n.count;
        if(selected<samplesPerVoxel) n.samples[selected]=s;
    }
    n.state=State::Accumulating;
}
CGMLI_LIDAR_HD inline void fit(Node& n,const Options& o) {
    const double N=n.count;
    n.normal={};n.confidence=0;n.curvatureError=0;
    for(int i=0;i<36;++i) n.planeCovariance[i]=0;
    if(!N) {n.state=State::Empty;return;}
    n.covariance=n.scatter*(1.0/N);
    if(N<o.minimumPlanePoints) {n.state=State::Accumulating;return;}
    Mat v;eigen(n.covariance,n.eigenvalues,v);
    Vec normal{v(0,0),v(1,0),v(2,0)};
    int axis=0;for(int k=1;k<3;++k) if(fabs(normal[k])>fabs(normal[axis])) axis=k;
    if(normal[axis]<0) normal=normal*(-1);
    n.normal=normal;
    const double gap=n.eigenvalues[1]-n.eigenvalues[0];
    const double normalNoise=dot(normal,n.noiseSum*normal)/N;
    // Cylindrical patch approximation: lambda_t / sqrt(5*lambda_n) estimates
    // curvature radius. Remove sensor scatter before applying s²/(8R).
    const double geometric=maximum(0,n.eigenvalues[0]-normalNoise);
    const double curvature=sqrt(5*geometric)/maximum(n.eigenvalues[2],1e-12);
    const double size=cellSize(o,n.key.level);
    n.curvatureError=size*size*curvature/8;
    // A narrow/linear patch needs more two-dimensional support. Subdivision
    // cannot create the missing support and would manufacture uncertain normals.
    if(n.eigenvalues[1]<0.001*(size/0.6)*(size/0.6)||n.eigenvalues[1]<0.01*n.eigenvalues[2]||gap<=1e-7) {
        n.state=State::Accumulating;return;
    }
    // Voxel-SLAM combines absolute thickness with a relative shape test. Keep
    // our additional lambda0/lambda1, 2-D support and curvature safeguards.
    const bool plane=n.eigenvalues[0]<o.maximumPlaneEigenvalue
        && n.eigenvalues[0]<o.maximumPlaneEigenvalueRatio*n.eigenvalues[2]
        && n.eigenvalues[1]>1e-5 && gap>1e-7 && n.eigenvalues[0]<0.12*n.eigenvalues[1]
        && n.curvatureError<=o.allowedError;
    n.state=plane?State::Plane:(n.key.level<o.maxLevel?State::Split:State::NonPlanar);
    if(!plane) return;
    // Exact contraction of sum(J_i Sigma_i J_i^T) using covariance-weighted
    // first/second moments. This is the eigenvector differential used in
    // probabilistic voxel maps, including normal/centre cross covariance.
    // Cap effective independence; common historic-map error has its own floor.
    const double denominator=N*minimum(N,double(maximumEffectiveSupport));
    const Vec meanLocal=n.mean-n.statisticsOrigin;
    Mat centered[6],first[3];
    for(int a=0;a<3;++a) {
        first[a]=n.noiseFirst[a]-n.noiseSum*meanLocal[a];
        for(int b=a;b<3;++b) centered[symmetricIndex(a,b)]=n.noiseSecond[symmetricIndex(a,b)]
            -n.noiseFirst[a]*meanLocal[b]-n.noiseFirst[b]*meanLocal[a]+n.noiseSum*(meanLocal[a]*meanLocal[b]);
    }
    Vec tangent[2];Mat B[2];double gaps[2];
    for(int j=0;j<2;++j) {
        tangent[j]={v(0,j+1),v(1,j+1),v(2,j+1)};gaps[j]=n.eigenvalues[0]-n.eigenvalues[j+1];
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) B[j](r,c)=tangent[j][r]*normal[c]+normal[r]*tangent[j][c];
    }
    for(int j=0;j<2;++j) {
        Vec crossCovariance{};
        for(int a=0;a<3;++a) {const Vec column{B[j](0,a),B[j](1,a),B[j](2,a)};crossCovariance=crossCovariance+transpose(first[a])*column;}
        crossCovariance=crossCovariance*(1.0/(denominator*gaps[j]));
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) {
            n.planeCovariance[6*r+c+3]+=tangent[j][r]*crossCovariance[c];
            n.planeCovariance[6*(c+3)+r]+=tangent[j][r]*crossCovariance[c];
        }
        for(int k=0;k<2;++k) {
            double coefficient=0;
            for(int a=0;a<3;++a) for(int b=0;b<3;++b) {
                const Vec left{B[j](0,a),B[j](1,a),B[j](2,a)},right{B[k](0,b),B[k](1,b),B[k](2,b)};
                coefficient+=dot(left,centered[symmetricIndex(a,b)]*right);
            }
            coefficient/=denominator*gaps[j]*gaps[k];
            for(int r=0;r<3;++r) for(int c=0;c<3;++c) n.planeCovariance[6*r+c]+=coefficient*tangent[j][r]*tangent[k][c];
        }
    }
    for(int r=0;r<3;++r) for(int c=0;c<3;++c) n.planeCovariance[6*(r+3)+c+3]=n.noiseSum(r,c)/denominator;
    n.confidence=minimum(1,N/samplesPerVoxel)*maximum(0,1-n.eigenvalues[0]/n.eigenvalues[1]);
}
struct Query { Vec point;Mat covariance;double range=0; };
struct Association {
    bool found=false;Key key;Vec mean,normal;uint32_t support=0;
    double variance=0,nis=0,score=1e100,curvatureError=0;
};
CGMLI_LIDAR_HD inline void consider(const Node& n,const Query& q,const Options& o,Association& best) {
    if(n.state!=State::Plane) return;
    const Vec d=q.point-n.mean;
    const double radius=minimum(o.searchMax,o.searchMin+o.searchRatio*q.range),d2=dot(d,d);
    if(d2>radius*radius) return;
    // The plane is supported only over its observed tangential footprint,
    // rather than an infinite plane anywhere inside the search radius.
    const double error=dot(n.normal,d);
    if(maximum(0,d2-error*error)>9*n.eigenvalues[2]) return;
    double J[6]{d.x,d.y,d.z,-n.normal.x,-n.normal.y,-n.normal.z};
    double variance=o.residualSigma*o.residualSigma+o.mapSigma*o.mapSigma+dot(n.normal,q.covariance*n.normal)
        +n.curvatureError*n.curvatureError;
    for(int r=0;r<6;++r) for(int c=0;c<6;++c) variance+=J[r]*n.planeCovariance[6*r+c]*J[c];
    variance=maximum(variance,1e-12);
    const double nis=error*error/variance;
    // Gate every candidate BEFORE ranking. Among compatible surfaces, retain
    // geometric proximity; comparing 1-D PDF heights across different planes can
    // jump to a farther surface just because its estimated variance is smaller.
    const double score=fabs(error)+0.12*sqrt(d2);
    const bool passed=nis<=o.nis;
    if(!passed&&best.found) return;
    if(passed==best.found&&score>=best.score) return;
    best={passed,n.key,n.mean,n.normal,n.count,variance,nis,score,n.curvatureError};
}
}
