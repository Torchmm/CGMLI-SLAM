#include <lidar/HierarchicalHashMap.hpp>
#include <lidar/HashVoxelStorage.hpp>
#include <Eigen/Eigenvalues>
#include <array>
#include <iostream>
#include <stdexcept>
using namespace cgmli::lidar;
using namespace cgmli::lidar::hashvoxel;
void require(bool value,const char* message) {if(!value) throw std::runtime_error(message);}
Sample sample(Vec p) {return {p,identity()*0.0001};}
std::vector<Sample> plane(double offset=0) {
    std::vector<Sample> points;
    for(int i=0;i<9;++i) for(int j=0;j<9;++j) points.push_back(sample({offset+0.02+i*0.065,0.02+j*0.065,0.2}));return points;
}
void covarianceDifferential() {
    Options o;Node node;node.key={0,0,0,0};
    for(int i=0;i<24;++i) {
        auto s=sample({0.03+(i%6)*0.09,0.03+(i/6)*0.12,0.2+0.0003*sin(double(i))});
        s.covariance(0,0)=0.0001*(1+0.02*i);s.covariance(1,1)=0.0002;s.covariance(2,2)=0.00015*(0.5+0.04*i);
        s.covariance(0,2)=s.covariance(2,0)=0.00003;s.covariance(1,2)=s.covariance(2,1)=-0.00002;addSample(node,s,1);
    }
    fit(node,o);require(node.state==State::Plane,"well-supported plane was not fitted");
    Eigen::Matrix<double,6,6> numerical=Eigen::Matrix<double,6,6>::Zero();
    const double epsilon=1e-6;
    for(int i=0;i<24;++i) {
        Eigen::Matrix<double,6,3> J;Eigen::Matrix3d covariance;
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) covariance(r,c)=node.samples[i].covariance(r,c);
        for(int axis=0;axis<3;++axis) {
            Node a,b;a.key=b.key=node.key;
            for(int k=0;k<24;++k) {auto plus=node.samples[k],minus=plus;if(k==i) {plus.point[axis]+=epsilon;minus.point[axis]-=epsilon;}
                addSample(a,plus,1);addSample(b,minus,1);}
            fit(a,o);fit(b,o);
            for(int k=0;k<3;++k) {J(k,axis)=(a.normal[k]-b.normal[k])/(2*epsilon);J(k+3,axis)=(a.mean[k]-b.mean[k])/(2*epsilon);}
        }
        numerical+=J*covariance*J.transpose();
    }
    Eigen::Matrix<double,6,6> analytic;for(int i=0;i<6;++i) for(int j=0;j<6;++j) analytic(i,j)=node.planeCovariance[6*i+j];
    require((analytic-numerical).norm()<1e-8,"plane parameter covariance does not match eigenvector differential");
    require(analytic.topRightCorner<3,3>().norm()>1e-9,"heteroscedastic plane/centre cross covariance was discarded");
    require(Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>>(analytic).eigenvalues().minCoeff()>-1e-12,"plane covariance is not PSD");
    Association near,far;Query q{{0.3,0.3,0.205},identity()*0.0001,5};consider(node,q,o,near);
    o.searchMax=2;o.searchMin=2;q.point.x+=.1;consider(node,q,o,far);
    require(near.found&&far.found&&far.variance>near.variance,"normal uncertainty did not grow away from plane support");
    Node line;for(int i=0;i<24;++i) addSample(line,sample({0.01*i,0.2,0.2}),1);fit(line,o);
    require(line.state==State::Accumulating,"collinear support became a plane or was split instead of awaiting 2-D support");
    Node many;
    for(int i=0;i<20;++i) for(int j=0;j<20;++j) addSample(many,sample({0.02+i*0.025,0.02+j*0.025,0.2}),1);
    fit(many,o);
    require(many.count==400&&many.sampleCount==samplesPerVoxel&&std::abs(many.mean.x-0.2575)<1e-12,
        "map statistics were estimated from the display reservoir instead of all committed points");
    require(std::abs(many.planeCovariance[0]-0.0001/(maximumEffectiveSupport*many.covariance(0,0)))<1e-10
        &&std::abs(many.planeCovariance[35]-0.0001/maximumEffectiveSupport)<1e-12,
        "sufficient-statistic uncertainty is inconsistent with the full plane support");
}
void associationProximity() {
    Options o;Query query{{0.45,0.45,0},identity()*0.0001,5};
    Node near,far;near.state=far.state=State::Plane;near.normal=far.normal={0,0,1};near.count=far.count=24;
    near.key={0,0,0,1};far.key={1,1,0,1};near.mean={0.22,0.22,0.002};far.mean={0.45,0.45,0.04};
    near.planeCovariance[0]=near.planeCovariance[7]=0.02;
    near.eigenvalues[2]=far.eigenvalues[2]=.04;
    Association a,b;consider(near,query,o,a);consider(far,query,o,a);
    consider(far,query,o,b);consider(near,query,o,b);
    require(a.found&&b.found&&a.key==near.key&&b.key==near.key,"a farther low-variance surface displaced compatible nearby geometry");
    Association precise;consider(far,query,o,precise);
    require(a.variance>precise.variance,"geometric association discarded the plane uncertainty used for whitening");
}
void absolutePlaneThickness() {
    Options o;o.allowedError=10;Node thick;
    for(int x:{-1,1})for(int y:{-1,1})for(int z:{-1,1})
        addSample(thick,sample({.3+.24*x,.3+.20*y,.3+.06*z}),1);
    fit(thick,o);
    require(thick.state!=State::Plane,"a low relative eigenvalue ratio must not admit an absolutely thick patch");
}
void planeFootprint() {
    Options o;o.searchMin=o.searchMax=1.5;Node patch;
    for(int x=0;x<5;++x)for(int y=0;y<5;++y)addSample(patch,sample({.2+.03*x,.2+.03*y,.2}),1);
    fit(patch,o);require(patch.state==State::Plane,"footprint fixture did not fit");
    Association inside,outside;
    consider(patch,{{.25,.25,.201},identity()*.0001,5},o,inside);
    consider(patch,{{.7,.25,.201},identity()*.0001,5},o,outside);
    require(inside.found&&!outside.found,"plane matching extrapolated beyond three standard deviations of tangential support");
}
void denseInitialSubdivision(bool cuda) {
    Options o;o.capacity=1024;o.slots=2048;HierarchicalHashMap map(o,cuda);std::vector<Sample> points;
    for(int repeat=0;repeat<180;++repeat)for(int i=0;i<15;++i)for(int j=0;j<15;++j) {
        points.push_back(sample({.22,.01+i*.04,.01+j*.04}));points.push_back(sample({.01+i*.04,.22,.01+j*.04}));
    }
    require(points.size()>65536,"dense map fixture missed the former CUDA input limit");
    map.insert(points,{},1000000000);
    const auto match=map.query({{{.222,.48,.35},identity()*.0001,3}}).front();
    require(match.found&&match.key.level>0,"complete dense corner did not produce a supported child plane");
    size_t expected=0;for(const auto& p:points)expected+=keyOf(p.point,o,match.key.level)==match.key;
    require(match.support==expected,"initial subdivision used the display reservoir instead of complete input support");
}
std::vector<Association> geometry(bool cuda) {
    Options o;o.capacity=1024;o.slots=2048;
    HierarchicalHashMap map(o,cuda);map.insert(plane(),{},1000000000);
    require(map.statistics().planes==1,"flat plane unnecessarily split");
    const auto negative=keyOf({-0.001,-0.6,-0.601},o,0);
    require(negative.x==-1&&negative.y==-1&&negative.z==-2,"negative voxel coordinates truncated toward zero");
    std::vector<Sample> corner;
    for(int i=0;i<15;++i) for(int j=0;j<15;++j) {
        corner.push_back(sample({0.22,0.01+i*0.04,0.01+j*0.04}));
        corner.push_back(sample({0.01+i*0.04,0.22,0.01+j*0.04}));
    }
    map.clear();for(int i=0;i<6;++i) map.insert(corner,{},2000000000+i);
    const auto stats=map.statistics();
    require(stats.split>0&&stats.planes>0,"mixed corner did not produce fine, supported hash planes");
    require(map.points(7).size()==7,"bounded display sampling did not cover actual map points");
    std::vector<Query> queries{{{0.222,0.48,0.35},identity()*0.0001,3},{{0.48,0.222,0.35},identity()*0.0001,3},{{0.48,0.48,1.2},identity()*0.0001,3}};
    const auto results=map.query(queries);
    require(results[0].found&&results[1].found&&!results[2].found,"corner association/NIS gate failed");
    require(results[0].key.level>0&&results[1].key.level>0,"split parent competed with its own children");
    require(std::abs(results[0].normal.x)>0.99&&std::abs(results[1].normal.y)>0.99,"corner matched the wrong surface");
    require(map.statistics().nodes==stats.nodes,"queries mutated the Stable Map");
    return results;
}
void capacityAndAging(bool cuda) {
    Options o;o.capacity=16;o.slots=64;o.maxLevel=0;o.radius=100;
    HierarchicalHashMap map(o,cuda);std::vector<Sample> points;
    for(int c=0;c<24;++c) for(int i=0;i<3;++i) for(int j=0;j<3;++j) points.push_back(sample({c*0.6+0.02+i*0.1,0.02+j*0.1,0.2}));
    map.insert(points,{},1000000000);require(map.statistics().nodes==24&&map.statistics().dropped==0,"initial allocation must grow without dropping in-range surfaces");
    require(map.query({{{0.12,0.12,0.2},identity()*0.0001,5},{{13.92,0.12,0.2},identity()*0.0001,5}})[0].found,"growth lost an existing plane");
    map.insert(plane(999.6),{999.6,0,0},2000000000);
    require(map.statistics().nodes==1&&map.statistics().planes==1,"spatial pruning did not recycle the node pool");
    map.insert({}, {999.6,0,0},uint64_t(3601)*1000000000);
    require(map.statistics().nodes==1,"in-range geometry must not expire with time");
    map.clear();require(map.statistics().nodes==0,"clear after growth did not reset the map");
}
void noTemporalExpiry(bool cuda) {
    Options o;o.capacity=16;o.slots=64;HierarchicalHashMap map(o,cuda);
    map.insert(plane(),{},1000000000);map.insert({}, {},uint64_t(3601)*1000000000);
    require(map.statistics().planes==1&&map.query({{{0.2,0.2,0.2},identity()*0.0001,5}})[0].found,"unchanged in-range planes must survive beyond 120 seconds");
}
void exceedsFormerNodeCeiling(bool cuda) {
    Options o;o.capacity=65536;o.slots=131072;o.maxLevel=0;o.rootSize=.25;o.radius=200;
    HierarchicalHashMap map(o,cuda);constexpr int total=120001;
    for(int first=0;first<total;first+=4000) {
        std::vector<Sample> points;
        for(int i=first;i<std::min(first+4000,total);++i)points.push_back(sample({.25*(i%400)+.02,.25*(i/400)+.02,.02}));
        map.insert(std::move(points),{},1000000000);
    }
    require(map.statistics().nodes==total&&map.statistics().dropped==0,"map must retain more than 120000 nodes without a total-node ceiling");
    require(map.points(total).size()==total,"growth or rehash silently lost node samples");
    const auto stats=map.statistics();
    if(cuda) require(stats.peakPoolBytes < stats.poolBytes+16ull*1024*1024,
        "device growth duplicated the original 65536-node pool");
    map.clear();
    for(int i=0;i<32;++i) map.insert({sample({.12,.12,.12})},{},2000000000+i);
    require(map.statistics().nodes==1 && map.points(100).size()==samplesPerVoxel,
        "rehash after clear resurrected inactive pages");
}
void exportHonorsRequestedCount(bool cuda) {
    Options o;o.capacity=16384;o.slots=32768;o.maxLevel=0;o.radius=100;HierarchicalHashMap map(o,cuda);
    for(int first=0;first<11000;first+=500) {
        std::vector<Sample> points;
        for(int c=first;c<std::min(first+500,11000);++c)for(int i=0;i<6;++i)for(int j=0;j<4;++j)
            points.push_back(sample({.6*(c%110)+.02+.07*i,.6*(c/110)+.02+.09*j,.2}));
        map.insert(std::move(points),{},1000000000);
    }
    for(size_t limit:{1u,37u,15113u,263999u}) {
        const auto displayed=map.points(limit);
        require(displayed.size()==limit,"capped display missed its sample quota");
        for(const auto& p:displayed) require(std::abs(p.z-.2)<1.e-6,"capped display selected an uninitialized sample");
    }
    require(map.points(300000).size()==264000,"GPU export must not inherit the old fixed 240000-point staging ceiling");
}
void worldTranslation(bool cuda) {
    Options o;o.capacity=1024;o.slots=2048;o.searchMin=o.searchMax=1.5;o.searchRatio=0;
    for(Vec origin:{Vec{},Vec{-96,42,9.6},Vec{120.6,-120,9.6},Vec{-6000,3600,-1200},Vec{960,-42,-9.6}}) {
        HierarchicalHashMap map(o,cuda);std::vector<Sample> points;std::vector<Query> queries;
        for(int cell=0;cell<16;++cell) {
            for(int x=0;x<3;++x) for(int y=0;y<3;++y) points.push_back(sample(origin+Vec{float(1.35+0.15*x),float(0.6*cell+0.15+0.15*y),3.1f}));
            queries.push_back({origin+Vec{1.25f,float(0.6*cell+0.3),3.1f},identity()*0.0001,5});
        }
        map.insert(points,origin,1000000000);
        const auto results=map.query(queries);
        for(size_t i=0;i<results.size();++i) {
            if(!results[i].found) {
                const auto exact=map.query({{origin+Vec{1.5,0.3,3.1f},identity()*0.0001,5}});
                const auto key=keyOf(queries[i].point,o,0);const auto support=keyOf(origin+Vec{1.5,0.3,3.1f},o,0);
                std::cerr<<"translated hash missing "<<i<<" origin="<<origin.x<<" support="<<results[i].support<<" nis="<<results[i].nis
                    <<" exact="<<exact[0].found<<" queryKey="<<key.x<<','<<key.y<<','<<key.z<<" supportKey="<<support.x<<','<<support.y<<','<<support.z<<'\n';
            }
            require(results[i].found,"world translation changed hash association admission");
        }
    }
}
void curvature(bool cuda) {
    Options o;o.capacity=1024;o.slots=2048;HierarchicalHashMap map(o,cuda);std::vector<Sample> cloud;
    for(int a=0;a<25;++a) for(int z=0;z<18;++z) {
        const double theta=-0.6+1.2*a/24;
        cloud.push_back(sample({0.3+0.4*sin(theta),0.1+0.4*(1-cos(theta)),0.02+z*0.032}));
    }
    for(int i=0;i<8;++i) map.insert(cloud,{},1000000000+i);
    const double theta=0.4;const Vec point{0.3+0.4*sin(theta),0.1+0.4*(1-cos(theta)),0.3};
    const auto association=map.query({{point,identity()*0.0001,5}})[0];
    require(map.statistics().split>0&&association.found&&association.key.level>0,"curved patch stayed an oversized coarse plane");
    require(std::abs(dot(association.normal,Vec{-sin(theta),cos(theta),0}))>0.95,"curved patch normal does not agree with the cylinder");
}
void collisionAndPressure(bool cuda) {
    Options o;o.capacity=16;o.slots=64;o.maxLevel=0;o.radius=5;
    Key first{},second{};bool found=false;
    for(int x=0;x<8&&!found;++x) for(int y=0;y<8&&!found;++y) {
        const Key a{x,y,0,0};
        for(int b=0;b<x*8+y&&!found;++b) {const Key other{b/8,b%8,0,0};if((hash(a)&63)==(hash(other)&63)) {first=other;second=a;found=true;}}
    }
    require(found,"collision fixture has no colliding keys");
    const auto patch=[&](Key k) {
        std::vector<Sample> result;
        for(int repeat=0;repeat<4;++repeat) for(int i=0;i<3;++i) for(int j=0;j<3;++j)
            result.push_back(sample({0.6*k.x+0.02+0.1*i,0.6*k.y+0.02+0.1*j,0.2}));return result;
    };
    const Vec a{.6*first.x+.3,.6*first.y+.3,.3},b{.6*second.x+.3,.6*second.y+.3,.3};
    const auto difference=b-a;const double distance=sqrt(dot(difference,difference));
    const auto initialCenter=(a+b)*.5,pruneCenter=b+difference*((o.radius-.25*distance)/distance);
    HierarchicalHashMap map(o,cuda);map.insert(patch(first),initialCenter,1000000000);map.insert(patch(second),initialCenter,2000000000);
    require(map.statistics().nodes==2,"collision fixture did not retain both surfaces");
    map.insert(patch(second),pruneCenter,11500000000ULL);
    require(map.statistics().nodes==1,"reusing a tombstone shadowed an existing colliding surface");
    for(int i=0;i<40;++i) map.insert(patch(second),pruneCenter,11600000000ULL+uint64_t(i)*100000000);
    const auto q=Vec{0.6*second.x+0.12,0.6*second.y+0.12,0.2};
    require(map.query({{q,identity()*0.0001,5}})[0].found&&map.statistics().nodes==1,"rehashing lost a live surface or duplicated a key");
    o.radius=100;HierarchicalHashMap pressure(o,cuda);
    std::vector<Sample> initial;for(int c=0;c<16;++c) {const auto cloud=patch({c,0,0,0});initial.insert(initial.end(),cloud.begin(),cloud.end());}
    pressure.insert(initial,{},1000000000);require(pressure.statistics().nodes==16,"pressure fixture did not fill the fixed pool");
    pressure.insert(patch({34,0,0,0}),{20,0,0},100000000000ULL);
    require(pressure.query({{{20.52,0.12,0.2},identity()*0.0001,5}})[0].found,"full pool kept stale geometry and rejected all new surfaces");
    require(pressure.statistics().nodes==17&&pressure.statistics().dropped==0,"growing storage must not evict still-in-range older surfaces");
}
void boundedNearField(bool cuda) {
    Options o;o.maxLevel=0;o.capacity=16;o.slots=32;o.radius=200;
    o.poolBudgetBytes=256*1024;
    HierarchicalHashMap map(o,cuda);
    std::vector<Sample> scan;
    for(int k=0;k<180;++k) {
        const auto patch=plane(.6*k);
        scan.insert(scan.end(),patch.begin(),patch.end());
    }
    // Far surfaces appear first in sort order. A budget must retain the close
    // ones, without dropping points halfway through a root's update.
    const auto submitted=map.insert(scan,{105.3,.3,.3},1);
    const auto stats=map.statistics();
    // Capacity depends on the compiled node layout. Independently account
    // for both slot tables, the free list and the old pool during growth.
    size_t slots=1;
    while(slots<2*stats.capacity) slots*=2;
    const auto bytes=[cuda](uint64_t nodes,uint64_t slots) {
        return nodes*(sizeof(Node)+sizeof(int))+2*slots*sizeof(Slot)
            +(cuda?((nodes+nodesPerPage-1)/nodesPerPage)*sizeof(Node*):0);
    };
    require(stats.nodes>0 && stats.dropped==0 && stats.poolBytes==bytes(stats.capacity,slots) &&
        bytes(o.capacity,o.slots)+stats.poolBytes<=o.poolBudgetBytes,
        "node storage exceeded a 256 KiB map budget");
    require(stats.capacity>=stats.nodes&&stats.poolBytes<=stats.peakPoolBytes&&stats.peakPoolBytes<=o.poolBudgetBytes,
        "simultaneous old and new pools exceeded the configured byte limit");
    require(stats.pressureEvents==1&&stats.skippedGroups+stats.nodes==180&&submitted==stats.nodes*81,
        "pressure did not report exactly the skipped roots and admitted samples");
    const auto q=[](int cell) {return Query{{cell*.6+.25,.25,.2},identity()*.0001,1};};
    auto matches=map.query({q(175),q(0)});
    require(matches[0].found&&matches[0].support==81&&!matches[1].found,"budget lost near support or retained far geometry");
    for(int i=0;i<40;++i) map.insert(scan,{.3,.3,.3},2+i);
    matches=map.query({q(175),q(0)});
    require(!matches[0].found&&matches[1].found&&matches[1].support==40*81,"pressure stopped updates after a centre change");
    require(map.statistics().dropped==0&&map.statistics().evictedNodes>=stats.nodes,"pressure leaked stale nodes");
    map.clear();
    require(map.statistics().nodes==0&&map.statistics().pressureEvents==0,"clear retained stale pressure accounting");
}
void boundedSubtrees(bool cuda) {
    Options o;o.capacity=16;o.slots=32;o.radius=100;o.poolBudgetBytes=1024*1024;
    HierarchicalHashMap map(o,cuda);
    std::vector<Sample> points;
    for(int c=-8;c<=8;++c)for(int i=0;i<15;++i)for(int j=0;j<15;++j) {
        points.push_back(sample({c*.6+.22,.01+i*.04,.01+j*.04}));
        points.push_back(sample({c*.6+.01+i*.04,.22,.01+j*.04}));
    }
    for(int cell:{-7,-7,7,7}) {
        const Vec origin{cell*.6,.0,.0};
        const auto submitted=map.insert(points,origin+Vec{.3,.3,.3},uint64_t(cell+10));
        const auto match=map.query({{origin+Vec{.222,.48,.35},identity()*.0001,3}}).front();
        require(submitted>0&&submitted%450==0&&match.found&&match.key.level>0,
            "budget split the closest corner or lost its children");
        const auto stats=map.statistics();
        require(stats.skippedGroups>0&&stats.dropped==0&&stats.split>0&&stats.peakPoolBytes<=o.poolBudgetBytes,
            "bounded hierarchical map attempted partial insertion");
    }
}
void incrementalInventory(bool cuda) {
    Options o;o.capacity=16;o.slots=32;o.maxLevel=0;o.radius=4;
    HierarchicalHashMap map(o,cuda);
    const auto check=[&](int nodes,int samples) {
        const auto stats=map.statistics();
        require(stats.nodes==nodes && stats.planes==nodes && !stats.split && !stats.nonPlanar,
            "incremental plane inventory disagrees with active roots");
        require(map.points(1000,true).size()==nodes && map.points(1000,false).size()==samples,
            "incremental reservoir inventory disagrees with export");
    };
    for(int i=1;i<=35;++i) {
        map.insert(plane(),{},i);
        check(1,samplesPerVoxel);
    }
    map.insert(plane(1.2),{},36);
    check(2,2*samplesPerVoxel);
    map.insert(plane(12),{12,0,0},37);
    check(1,samplesPerVoxel);
    map.clear();
    check(0,0);
    map.insert(plane(),{},38);
    check(1,samplesPerVoxel);
}
void queryOrder(bool cuda) {
    // Extent three puts the earlier root (cell 122) in lane 26 and the
    // later root (cell 171) in lane 11. Lane priority would break this tie.
    Options o;o.rootSize=.5;o.maxLevel=0;
    HierarchicalHashMap map(o,cuda);
    std::vector<Sample> cloud;
    for(int sign:{-1,1}) for(int i=1;i<=9;++i) for(int j=1;j<=9;++j)
        cloud.push_back(sample({sign*i/32.,j/32.,.25}));
    map.insert(cloud,{},1);
    std::vector<Query> queries;
    for(int i=0;i<131;++i)
        queries.push_back({{i%3==2?5.:0.,5./32.,i%3==1?.62:.25},identity()*.0001,i%2?60.:5.});
    const auto matches=map.query(queries);
    require(matches.size()==queries.size(),"partial query block lost results");
    for(size_t i=0;i<matches.size();++i) {
        const auto& m=matches[i];
        require(m.found==(i%3==0),"unexpected admission for symmetric query");
        if(i%3==2) require(!m.support,"empty query returned support");
        else require(m.key.x==-1 && m.support==81,"serial tie order or rejected support changed");
    }
}
int main() {
    int failures=0;
    for(const auto& test:std::array<std::pair<const char*,void(*)()>,2>{{{"absolute_thickness",absolutePlaneThickness},{"plane_footprint",planeFootprint}}}) {
        try{test.second();}catch(const std::exception& e){++failures;std::cerr<<"FAIL "<<test.first<<": "<<e.what()<<'\n';}
    }
    try {
        covarianceDifferential();associationProximity();auto cpu=geometry(false);worldTranslation(false);curvature(false);
        const auto policies=[&](bool cuda) {
            const auto check=[&](const char* name,auto test) {try{test(cuda);std::cout<<"PASS "<<name<<(cuda?" CUDA":" CPU")<<'\n';}catch(const std::exception& e){++failures;std::cerr<<"FAIL "<<name<<(cuda?" CUDA: ":" CPU: ")<<e.what()<<'\n';}};
            check("query_order",queryOrder);
            check("incremental_inventory",incrementalInventory);
            check("bounded_near_field",boundedNearField);check("bounded_subtrees",boundedSubtrees);
            check("dense_initial_subdivision",denseInitialSubdivision);check("dynamic_growth",capacityAndAging);check("no_time_expiry",noTemporalExpiry);check("over_120000_nodes",exceedsFormerNodeCeiling);check("large_export",exportHonorsRequestedCount);check("collision_and_growth",collisionAndPressure);
        };
        policies(false);
#ifdef CGMLI_ENABLE_CUDA_ORB
        auto gpu=geometry(true);policies(true);worldTranslation(true);curvature(true);
        for(size_t i=0;i<cpu.size();++i) {require(cpu[i].found==gpu[i].found,"CPU/CUDA association admission differs");
            if(cpu[i].found) require(cpu[i].key==gpu[i].key&&std::abs(cpu[i].variance-gpu[i].variance)<1e-10,"CPU/CUDA plane statistics differ");}
#endif
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
    return failures?1:0;
}
