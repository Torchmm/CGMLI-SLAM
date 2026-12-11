// 阅读导引：CUDA 分层地图内存池、批处理核函数及逐点去畸变入口；共享算法来自 HashVoxelStorage/DeskewMath。
// 地图存储、查询暂存和显示缓冲由 Impl 独占，主机方法有同步点；同一地图实例由外部串行使用。
#include "CudaHashMap.hpp"
#include "HashMapCapacity.hpp"
#include "DeskewMath.hpp"
// DeskewParameters carries the accepted full gravity vector, including its tilt.
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>
namespace cgmli::lidar {
using namespace hashvoxel;
namespace {
constexpr int batchCapacity=65536;
void check(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(std::string("LiDAR CUDA: ")+cudaGetErrorString(e));}
template<class T> void reserve(T*& p,size_t count) {check(cudaMalloc(reinterpret_cast<void**>(&p),sizeof(T)*count));}
// 按需扩容输入暂存，仅申请新容量后释放旧缓存；输入会重新上传，故无需复制旧内容。
template<class T> void growInput(T*& p,size_t& capacity,size_t count) {
    if(count<=capacity)return;
    T* replacement=nullptr;const size_t next=std::max(count,capacity*2);reserve(replacement,next);
    cudaFree(p);p=replacement;capacity=next;
}
__global__ void prune(Storage s,Options o,Vec center,uint64_t stamp,int level) {const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<o.slots&&s.slots[i].status==2&&s.nodes[s.slots[i].index].key.level==level) pruneSlot(s,o,i,center,stamp);}
__global__ void rehash(Storage s,Options o,Slot* destination) {const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<o.capacity) rehashNode(s,o,i,destination);}
// 每个线程独占一个根体素组；其后代只能由该根写者更新，哈希槽分配则借助原子操作处理碰撞。
__global__ void update(Storage s,Options o,const Group* groups,int count,const Sample* points,uint64_t stamp) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count) updateRoot(s,o,groups[i],points,stamp);
}
__global__ void budget(Storage s,Options o,const Group* groups,int count,const Sample* points,unsigned long long* total) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)atomicAdd(total,static_cast<unsigned long long>(insertionBudget(s,o,groups[i],points)));
}
__global__ void associate(Storage s,Options o,const Query* queries,int count,Association* output) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count) output[i]=hashvoxel::query(s,o,queries[i]);
}
__global__ void countNodes(Storage s,int capacity,int* counts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=capacity || s.nodes[i].state==State::Empty) return;
    atomicAdd(counts,1);const auto state=s.nodes[i].state;
    if(state==State::Plane) atomicAdd(counts+1,1);if(state==State::Split) atomicAdd(counts+2,1);if(state==State::NonPlanar) atomicAdd(counts+3,1);
    atomicAdd(counts+4,int(s.nodes[i].sampleCount));
}
__global__ void exportPoints(Storage s,int capacity,bool centers,int total,int maximum,int* count,Vec* output) {
    // Scan the full allocated map with a deterministic reservoir stride so a
    // display budget cannot show only the first spatial region.
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=capacity) return;const Node& n=s.nodes[i];
    const int N=centers?(n.state==State::Plane?1:0):int(n.sampleCount);
    for(int j=0;j<N;++j) {
        const auto ordinal=uint64_t(atomicAdd(count,1));
        const int before=int(ordinal*maximum/total),after=int((ordinal+1)*maximum/total);
        if(after>before) output[after-1]=centers?n.mean:n.samples[j].point;
    }
}
}
// 设备资源所有者：Storage 指向节点池/哈希槽/计数器，另备输入、关联及显示暂存。
// 构造任何一步失败均 release；clear 复用内存，grow 迁移节点且重建槽而不改变几何键。
struct CudaHashMap::Impl {
    Options options;Storage s{};Slot* spareSlots=nullptr;Sample* samples=nullptr;Group* groups=nullptr;int batches=0;
    Query* queries=nullptr;Association* associations=nullptr;Vec* display=nullptr;int* counts=nullptr;
    unsigned long long* budgetCount=nullptr;int displayAllocated=4096;
    size_t sampleCapacity=batchCapacity,groupCapacity=batchCapacity;
    explicit Impl(Options o):options(o) {
        try {
            reserve(s.slots,o.slots);reserve(spareSlots,o.slots);reserve(s.nodes,o.capacity);reserve(s.allocated,1);reserve(s.freeCount,1);reserve(s.freeList,o.capacity);reserve(s.dropped,1);
            reserve(samples,batchCapacity);reserve(groups,batchCapacity);reserve(queries,batchCapacity);reserve(associations,batchCapacity);
            reserve(display,displayAllocated);reserve(counts,5);reserve(budgetCount,1);
            clear();
        } catch(...) {release();throw;}
    }
    void clear() {batches=0;check(cudaMemset(s.slots,0,sizeof(Slot)*options.slots));check(cudaMemset(s.nodes,0,sizeof(Node)*options.capacity));
        check(cudaMemset(s.allocated,0,sizeof(int)));check(cudaMemset(s.freeCount,0,sizeof(int)));check(cudaMemset(s.dropped,0,sizeof(int)));}
// 先在候选设备池中复制已分配节点/空闲表并重哈希，同步成功才释放原池。
// 计数器沿用原地址；空节点显式清零，避免重哈希把未初始化状态当作有效面。
    void grow(uint64_t required,int allocated,int freeCount) {
        const auto next=detail::grownHashOptions(options,required);if(next.capacity==options.capacity)return;
        Node* nodes=nullptr;int* freeList=nullptr;Slot* slots=nullptr;Slot* spare=nullptr;
        try {
            reserve(nodes,next.capacity);reserve(freeList,next.capacity);reserve(slots,next.slots);reserve(spare,next.slots);
            check(cudaMemset(nodes,0,sizeof(Node)*next.capacity));check(cudaMemset(slots,0,sizeof(Slot)*next.slots));
            if(allocated)check(cudaMemcpy(nodes,s.nodes,sizeof(Node)*allocated,cudaMemcpyDeviceToDevice));
            if(freeCount)check(cudaMemcpy(freeList,s.freeList,sizeof(int)*freeCount,cudaMemcpyDeviceToDevice));
            Storage candidate=s;candidate.nodes=nodes;candidate.freeList=freeList;candidate.slots=slots;
            if(allocated) {rehash<<<(allocated+255)/256,256>>>(candidate,next,slots);check(cudaGetLastError());}
            check(cudaDeviceSynchronize());
        } catch(...) {cudaFree(nodes);cudaFree(freeList);cudaFree(slots);cudaFree(spare);throw;}
        cudaFree(s.nodes);cudaFree(s.freeList);cudaFree(s.slots);cudaFree(spareSlots);
        s.nodes=nodes;s.freeList=freeList;s.slots=slots;spareSlots=spare;options=next;
    }
    void reserveDisplay(int required) {
        if(required<=displayAllocated)return;
        Vec* replacement=nullptr;reserve(replacement,required);cudaFree(display);display=replacement;displayAllocated=required;
    }
    void release() {cudaFree(s.slots);cudaFree(spareSlots);cudaFree(s.nodes);cudaFree(s.allocated);cudaFree(s.freeCount);cudaFree(s.freeList);cudaFree(s.dropped);
        cudaFree(samples);cudaFree(groups);cudaFree(queries);cudaFree(associations);cudaFree(display);cudaFree(counts);cudaFree(budgetCount);}
    ~Impl() {release();}
};
CudaHashMap::CudaHashMap(Options o):impl_(new Impl(o)) {}
CudaHashMap::~CudaHashMap() {delete impl_;}
void CudaHashMap::clear() {impl_->clear();}
// 先按层从深到浅裁剪，上传输入并在设备端估算最坏新增预算，主机取回计数后扩容。
// 每32批清墓碑重哈希，再以根组并行更新，最终 device synchronize 暴露核执行错误。
void CudaHashMap::insert(const std::vector<Sample>& samples,const std::vector<Group>& groups,Vec center,uint64_t stamp) {
    auto& p=*impl_;
    growInput(p.samples,p.sampleCapacity,samples.size());growInput(p.groups,p.groupCapacity,groups.size());
    const auto pruneLevels=[&](Options options) {for(int level=options.maxLevel;level>=0;--level) {
        prune<<<(options.slots+255)/256,256>>>(p.s,options,center,stamp,level);check(cudaGetLastError());}};
    pruneLevels(p.options);
    check(cudaMemset(p.budgetCount,0,sizeof(unsigned long long)));
    if(!groups.empty()) {
        check(cudaMemcpy(p.samples,samples.data(),sizeof(Sample)*samples.size(),cudaMemcpyHostToDevice));
        check(cudaMemcpy(p.groups,groups.data(),sizeof(Group)*groups.size(),cudaMemcpyHostToDevice));
        budget<<<(int(groups.size())+63)/64,64>>>(p.s,p.options,p.groups,int(groups.size()),p.samples,p.budgetCount);check(cudaGetLastError());
    }
    unsigned long long additional=0;int allocated=0,freeCount=0;
    check(cudaMemcpy(&additional,p.budgetCount,sizeof(additional),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&allocated,p.s.allocated,sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&freeCount,p.s.freeCount,sizeof(int),cudaMemcpyDeviceToHost));
    p.grow(uint64_t(allocated-freeCount)+additional,allocated,freeCount);
    if(++p.batches%32==0) {
        check(cudaMemset(p.spareSlots,0,sizeof(Slot)*p.options.slots));
        rehash<<<(p.options.capacity+255)/256,256>>>(p.s,p.options,p.spareSlots);check(cudaGetLastError());std::swap(p.s.slots,p.spareSlots);
    }
    if(!groups.empty()) {
        update<<<(int(groups.size())+31)/32,32>>>(p.s,p.options,p.groups,int(groups.size()),p.samples,stamp);check(cudaGetLastError());
    }
    check(cudaDeviceSynchronize());
}
// 每查询点独立关联；查询暂存上限65536，超限抛 length_error；回传拷贝保证返回数组已就绪。
std::vector<Association> CudaHashMap::query(const std::vector<Query>& queries) const {
    auto& p=*impl_;if(queries.size()>batchCapacity) throw std::length_error("LiDAR CUDA query exceeds fixed pool");
    std::vector<Association> result(queries.size());if(queries.empty()) return result;
    check(cudaMemcpy(p.queries,queries.data(),sizeof(Query)*queries.size(),cudaMemcpyHostToDevice));
    associate<<<(int(queries.size())+63)/64,64>>>(p.s,p.options,p.queries,int(queries.size()),p.associations);check(cudaGetLastError());
    check(cudaMemcpy(result.data(),p.associations,sizeof(Association)*result.size(),cudaMemcpyDeviceToHost));return result;
}
HierarchicalHashMap::Statistics CudaHashMap::statistics() const {
    auto& p=*impl_;check(cudaMemset(p.counts,0,5*sizeof(int)));
    countNodes<<<(p.options.capacity+255)/256,256>>>(p.s,p.options.capacity,p.counts);check(cudaGetLastError());
    int host[5]{};check(cudaMemcpy(host,p.counts,4*sizeof(int),cudaMemcpyDeviceToHost));check(cudaMemcpy(host+4,p.s.dropped,sizeof(int),cudaMemcpyDeviceToHost));
    return {size_t(host[0]),size_t(host[1]),size_t(host[2]),size_t(host[3]),host[4]};
}
// 先统计全图有效样本数，再用全局原子序号控制显示配额；GPU 线程调度可能影响具体选点顺序。
// 该限量导出不改变节点充分统计，也不作为残差或插图输入。
std::vector<Vec> CudaHashMap::points(size_t maximum,bool centers) const {
    auto& p=*impl_;if(!maximum)return {};
    // Spatial distribution across hash indices is already decorrelated. The
    // output is display-only; selection never enters a factor or map update.
    const auto stats=statistics();int total=0;check(cudaMemcpy(&total,p.counts+4,sizeof(int),cudaMemcpyDeviceToHost));
    if(centers) total=int(stats.planes);const int limit=int(std::min(maximum,size_t(total)));if(!limit) return {};
    p.reserveDisplay(limit);
    check(cudaMemset(p.counts,0,sizeof(int)));
    exportPoints<<<(p.options.capacity+255)/256,256>>>(p.s,p.options.capacity,centers,total,limit,p.counts,p.display);check(cudaGetLastError());
    int count=0;check(cudaMemcpy(&count,p.counts,sizeof(int),cudaMemcpyDeviceToHost));count=std::min(count,limit);
    std::vector<Vec> output(count);if(count) check(cudaMemcpy(output.data(),p.display,sizeof(Vec)*count,cudaMemcpyDeviceToHost));return output;
}
namespace detail {
namespace {
__global__ void deskewKernel(DeskewParameters p,const DeskewSegment* segments,int segmentCount,const Point* points,int count,DeskewResult* results) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count) results[i]=deskewOne(points[i],segments,segmentCount,p);
}
// 去畸变暂存与地图池分离；cudaDeskew 以 thread_local 持有，避免不同主机线程共享点结果缓存。
// IMU 段池固定4096，点/结果池按需增长；析构统一 cudaFree。
struct DeskewPool {
    DeskewSegment* segments=nullptr;Point* points=nullptr;DeskewResult* results=nullptr;
    size_t pointCapacity=batchCapacity,resultCapacity=batchCapacity;
    DeskewPool() {try {reserve(segments,4096);reserve(points,batchCapacity);reserve(results,batchCapacity);}
        catch(...) {cudaFree(segments);cudaFree(points);cudaFree(results);throw;}}
    ~DeskewPool() {cudaFree(segments);cudaFree(points);cudaFree(results);}
};
}
// 将主机已积分的段起点与原始点上传，每线程 deskewOne 独立计算一个点并回传同序结果。
// 只负责数值结果，valid 全帧验收及输出交换由 Deskew.cpp 完成。
void cudaDeskew(const DeskewParameters& p,const std::vector<DeskewSegment>& segments,const std::vector<Point>& points,std::vector<DeskewResult>& results) {
    if(segments.size()>4096) throw std::length_error("LiDAR CUDA deskew exceeds segment pool");
    results.resize(points.size());if(points.empty()) return;
    static thread_local DeskewPool pool;
    growInput(pool.points,pool.pointCapacity,points.size());growInput(pool.results,pool.resultCapacity,points.size());
    check(cudaMemcpy(pool.segments,segments.data(),sizeof(DeskewSegment)*segments.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(pool.points,points.data(),sizeof(Point)*points.size(),cudaMemcpyHostToDevice));
    deskewKernel<<<(int(points.size())+127)/128,128>>>(p,pool.segments,int(segments.size()),pool.points,int(points.size()),pool.results);check(cudaGetLastError());
    check(cudaMemcpy(results.data(),pool.results,sizeof(DeskewResult)*results.size(),cudaMemcpyDeviceToHost));
}
}
}
