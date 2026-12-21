// 阅读导引：CUDA 分层地图内存池、批处理核函数及逐点去畸变入口；共享算法来自 HashVoxelStorage/DeskewMath。
// 地图存储、查询暂存和显示缓冲由 Impl 独占，主机方法有同步点；同一地图实例由外部串行使用。
#include "CudaHashMap.hpp"
#include "HashMapCapacity.hpp"
#include "DeskewMath.hpp"
// DeskewParameters carries the accepted full gravity vector, including its tilt.
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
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
__global__ void prune(Storage s,Options o,Vec center,Key origin,int keepShells) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<o.slots)pruneSlot(s,o,i,center,origin,keepShells);
}
__global__ void countShells(Storage s,int slots,Key origin,int* counts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<slots&&s.slots[i].status==2) atomicAdd(counts+shell(rootKey(s.slots[i].key),origin),1);
}
// Slots contain both the complete key and its stable node index. Avoid a
// scattered read of every multi-kilobyte node to rebuild this compact table.
__global__ void rehash(Storage s,Options o,const Slot* source,int count,Slot* destination) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count && source[i].status==2) rehashKey(s,o,source[i].index,source[i].key,destination);
}
// 每个线程独占一个根体素组；其后代只能由该根写者更新，哈希槽分配则借助原子操作处理碰撞。
__global__ void update(Storage s,Options o,const Group* groups,int count,const Sample* points,uint64_t stamp) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count) updateRoot(s,o,groups[i],points,stamp);
}
__global__ void budget(Storage s,Options o,Group* groups,int count,const Sample* points,unsigned long long* total) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        groups[i].budget=uint32_t(insertionBudget(s,o,groups[i],points));
        atomicAdd(total,static_cast<unsigned long long>(groups[i].budget));
    }
}
__global__ void associate(Storage s,Options o,const Query* queries,int count,Association* output) {
    // One warp per query. Reduce only the ranking tuple, then let the
    // winning lane write its own plane (including rejected diagnostics).
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=count) return;
    constexpr unsigned mask=0xffffffffu;
    const int lane=threadIdx.x&31;
    int cell=0x7fffffff;
    const auto best=hashvoxel::query(s,o,queries[i],lane,32,&cell);
    int pass=best.found,winner=lane;
    double score=best.score;
    for(int offset=16;offset;offset/=2) {
        const int p=__shfl_down_sync(mask,pass,offset);
        const double value=__shfl_down_sync(mask,score,offset);
        const int order=__shfl_down_sync(mask,cell,offset);
        const int source=__shfl_down_sync(mask,winner,offset);
        // Equal scores retain the first root in serial traversal order.
        if(lane+offset<32 && (p>pass || (p==pass && (value<score || (value==score && order<cell))))) {
            pass=p;score=value;cell=order;winner=source;
        }
    }
    if(lane==__shfl_sync(mask,winner,0)) output[i]=best;
}
__global__ void exportPoints(Storage s,int capacity,bool centers,int total,int maximum,int* count,Vec* output) {
    // One atomic reservation per nonempty warp. Invert the reservoir stride
    // so a capped snapshot reads only selected samples, not all 24 per voxel.
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const bool live=i<capacity && i<*s.allocated;
    const Node* n=live?&s.node(i):nullptr;
    const int countHere=live?(centers?int(n->state==State::Plane):int(n->sampleCount)):0;
    constexpr unsigned mask=0xffffffffu; // Launched with a multiple of 32 threads.
    const int lane=threadIdx.x%32;
    int inclusive=countHere;
    for(int offset=1;offset<32;offset*=2) {
        const int preceding=__shfl_up_sync(mask,inclusive,offset);
        if(lane>=offset) inclusive+=preceding;
    }
    const int base=lane==31 && inclusive?atomicAdd(count,inclusive):0;
    const int begin=__shfl_sync(mask,base,31)+inclusive-countHere;
    if(!countHere) return;
    if(maximum==total) {
        for(int j=0;j<countHere;++j) output[begin+j]=centers?n->mean:n->samples[j].point;
        return;
    }
    const int first=int(uint64_t(begin)*maximum/total);
    const int end=int(uint64_t(begin+countHere)*maximum/total);
    for(int k=first;k<end;++k) {
        const int j=int((uint64_t(k+1)*total-1)/maximum)-begin;
        output[k]=centers?n->mean:n->samples[j].point;
    }
}
}
// 设备资源所有者：Storage 指向节点池/哈希槽/计数器，另备输入、关联及显示暂存。
// 构造任何一步失败均 release；clear 复用内存，grow 保留整页，仅搬移不足一页的尾部。
struct CudaHashMap::Impl {
    Options options;Storage s{};Slot* spareSlots=nullptr;Sample* samples=nullptr;Group* groups=nullptr;int batches=0;
    Query* queries=nullptr;Association* associations=nullptr;Vec* display=nullptr;int* counts=nullptr;
    unsigned long long* budgetCount=nullptr;int displayAllocated=4096;
    size_t sampleCapacity=batchCapacity,groupCapacity=batchCapacity;
    HierarchicalHashMap::Statistics stats;
    bool currentStats=false;
    int totalSamples=0;
    static uint64_t availablePoolBytes() {
        size_t freeBytes=0,total=0;
        check(cudaMemGetInfo(&freeBytes,&total));
        constexpr size_t workspaceReserve=256ull*1024*1024;
        return freeBytes>workspaceReserve?freeBytes-workspaceReserve:0;
    }
    // One allocation per growth for the complete pages. An unaligned tail
    // owns a separate allocation so that the next growth can replace it.
    std::vector<Node*> blocks;
    std::vector<Node*> pages;
    Node* tail=nullptr;

    void extendPages(int capacity,int allocated) {
        const int full=capacity/nodesPerPage, remainder=capacity%nodesPerPage;
        const int retained=int(pages.size())-(tail?1:0);
        std::vector<Node*> next(pages.begin(),pages.begin()+retained);
        next.resize(pageCount(capacity));
        Node* block=nullptr;
        Node* last=nullptr;
        Node** table=nullptr;
        try {
            if(full>retained) {
                reserve(block,(full-retained)*nodesPerPage);
                for(int i=retained;i<full;++i) next[i]=block+(i-retained)*nodesPerPage;
            }
            if(remainder) { reserve(last,remainder); next.back()=last; }
            if(tail && allocated>retained*nodesPerPage)
                check(cudaMemcpy(next[retained],tail,sizeof(Node)*(allocated-retained*nodesPerPage),cudaMemcpyDeviceToDevice));
            reserve(table,next.size());
            check(cudaMemcpy(table,next.data(),sizeof(Node*)*next.size(),cudaMemcpyHostToDevice));
            if(block) blocks.push_back(block);
        } catch(...) {
            cudaFree(table);cudaFree(last);cudaFree(block);throw;
        }
        cudaFree(s.pages);cudaFree(tail);
        pages.swap(next);s.pages=table;tail=last;
    }
    explicit Impl(Options o):options(o) {
        const auto available=availablePoolBytes();
        detail::grownHashOptions(o,o.capacity,available,true);
        if(detail::poolBytes(o,true)>available)
            throw std::runtime_error("LiDAR CUDA initial pool leaves less than 256 MiB of device headroom");
        try {
            reserve(s.slots,o.slots);reserve(spareSlots,o.slots);extendPages(o.capacity,0);reserve(s.allocated,1);reserve(s.freeCount,1);reserve(s.freeList,o.capacity);reserve(s.dropped,1);reserve(s.inventory,1);
            reserve(samples,batchCapacity);reserve(groups,batchCapacity);reserve(queries,batchCapacity);reserve(associations,batchCapacity);
            reserve(display,displayAllocated);reserve(counts,shellCount);reserve(budgetCount,1);
            clear();
        } catch(...) {release();throw;}
    }
    void clear() {
        stats={};detail::recordPool(stats,options,true);currentStats=false;
        check(cudaMemset(s.inventory,0,sizeof(Inventory)));
        batches=0;check(cudaMemset(s.slots,0,sizeof(Slot)*options.slots));// ensure() initializes a node on first use.
        // Old contents are unreachable through empty slots and export stops at allocated.
        check(cudaMemset(s.allocated,0,sizeof(int)));check(cudaMemset(s.freeCount,0,sizeof(int)));check(cudaMemset(s.dropped,0,sizeof(int)));}
    void grow(uint64_t required,int allocated,int freeCount) {
        if(required<=uint64_t(options.capacity)||detail::poolBytes(options,true)*2>=options.poolBudgetBytes)return;
        const uint64_t reused=uint64_t(options.capacity/nodesPerPage)*nodesPerPage*sizeof(Node);
        const auto next=detail::grownHashOptions(options,required,availablePoolBytes()+reused,true);
        if(next.capacity==options.capacity)return;
        int* freeList=nullptr;Slot* slots=nullptr;Slot* spare=nullptr;
        try {
            reserve(freeList,next.capacity);reserve(slots,next.slots);reserve(spare,next.slots);
            check(cudaMemset(slots,0,sizeof(Slot)*next.slots));
            if(freeCount)check(cudaMemcpy(freeList,s.freeList,sizeof(int)*freeCount,cudaMemcpyDeviceToDevice));
            Storage candidate=s;candidate.freeList=freeList;candidate.slots=slots;
            if(allocated) {
                rehash<<<(options.slots+255)/256,256>>>(candidate,next,s.slots,options.slots,slots);
                check(cudaGetLastError());
            }
            check(cudaDeviceSynchronize());
            extendPages(next.capacity,allocated);
        } catch(...) {cudaFree(freeList);cudaFree(slots);cudaFree(spare);throw;}
        cudaFree(s.freeList);cudaFree(s.slots);cudaFree(spareSlots);
        s.freeList=freeList;s.slots=slots;spareSlots=spare;options=next;
        detail::recordPool(stats,next,true,reused);
    }
    void reserveDisplay(int required) {
        if(required<=displayAllocated)return;
        Vec* replacement=nullptr;reserve(replacement,required);cudaFree(display);display=replacement;displayAllocated=required;
    }
    void release() {cudaFree(s.slots);cudaFree(spareSlots);cudaFree(s.pages);cudaFree(tail);for(auto block:blocks)cudaFree(block);cudaFree(s.allocated);cudaFree(s.freeCount);cudaFree(s.freeList);cudaFree(s.dropped);cudaFree(s.inventory);
        cudaFree(samples);cudaFree(groups);cudaFree(queries);cudaFree(associations);cudaFree(display);cudaFree(counts);cudaFree(budgetCount);}
    ~Impl() {release();}
};
CudaHashMap::CudaHashMap(Options o):impl_(new Impl(o)) {}
CudaHashMap::~CudaHashMap() {delete impl_;}
void CudaHashMap::clear() {impl_->clear();}
// Radius pruning is one pass because every child shares its root's retention
// decision. Download per-group budgets only when the map needs pressure relief.
size_t CudaHashMap::insert(const std::vector<Sample>& samples,std::vector<Group>& groups,Vec center,uint64_t stamp) {
    auto& p=*impl_;
    p.currentStats=false;
    const auto origin=keyOf(center,p.options,0);
    growInput(p.samples,p.sampleCapacity,samples.size());growInput(p.groups,p.groupCapacity,groups.size());
    prune<<<(p.options.slots+255)/256,256>>>(p.s,p.options,center,origin,shellCount);check(cudaGetLastError());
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
    const uint64_t required=uint64_t(allocated-freeCount)+additional;
    p.grow(required,allocated,freeCount);
    size_t admitted=samples.size();
    if(required>uint64_t(p.options.capacity)) {
        detail::ShellCounts counts{};
        check(cudaMemset(p.counts,0,sizeof(int)*shellCount));
        countShells<<<(p.options.slots+255)/256,256>>>(p.s,p.options.slots,origin,p.counts);check(cudaGetLastError());
        check(cudaMemcpy(counts.data(),p.counts,sizeof(int)*shellCount,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(groups.data(),p.groups,sizeof(Group)*groups.size(),cudaMemcpyDeviceToHost));
        const int keep=detail::admitNearby(groups,origin,counts,p.stats,admitted);
        if(keep<shellCount) {
            prune<<<(p.options.slots+255)/256,256>>>(p.s,p.options,center,origin,keep);check(cudaGetLastError());
        }
        if(!groups.empty())check(cudaMemcpy(p.groups,groups.data(),sizeof(Group)*groups.size(),cudaMemcpyHostToDevice));
    }
    if(++p.batches%32==0) {
        check(cudaMemset(p.spareSlots,0,sizeof(Slot)*p.options.slots));
        rehash<<<(p.options.slots+255)/256,256>>>(p.s,p.options,p.s.slots,p.options.slots,p.spareSlots);check(cudaGetLastError());std::swap(p.s.slots,p.spareSlots);
    }
    if(!groups.empty()) {
        update<<<(int(groups.size())+31)/32,32>>>(p.s,p.options,p.groups,int(groups.size()),p.samples,stamp);check(cudaGetLastError());
    }
    // The blocking read also reports asynchronous update errors. Never expose a partial tree.
    check(cudaMemcpy(&p.stats.dropped,p.s.dropped,sizeof(int),cudaMemcpyDeviceToHost));
    if(p.stats.dropped)throw std::runtime_error("LiDAR CUDA insertion exceeded reserved subtree storage");
    return admitted;
}
// 每查询点独立关联；查询暂存上限65536，超限抛 length_error；回传拷贝保证返回数组已就绪。
std::vector<Association> CudaHashMap::query(const std::vector<Query>& queries) const {
    auto& p=*impl_;if(queries.size()>batchCapacity) throw std::length_error("LiDAR CUDA query exceeds fixed pool");
    std::vector<Association> result(queries.size());if(queries.empty()) return result;
    check(cudaMemcpy(p.queries,queries.data(),sizeof(Query)*queries.size(),cudaMemcpyHostToDevice));
    associate<<<(int(queries.size())+3)/4,128>>>(p.s,p.options,p.queries,int(queries.size()),p.associations);check(cudaGetLastError());
    check(cudaMemcpy(result.data(),p.associations,sizeof(Association)*result.size(),cudaMemcpyDeviceToHost));return result;
}
HierarchicalHashMap::Statistics CudaHashMap::statistics() const {
    auto& p=*impl_;if(p.currentStats)return p.stats;
    Inventory host{};
    check(cudaMemcpy(&host,p.s.inventory,sizeof(host),cudaMemcpyDeviceToHost));
    p.stats.nodes=host.nodes;p.stats.planes=host.planes;p.stats.split=host.split;p.stats.nonPlanar=host.nonPlanar;
    p.totalSamples=host.samples;p.currentStats=true;
    return p.stats;
}
// 增量计数提供有效样本数，用全局原子序号控制显示配额，GPU 线程调度可能影响具体选点顺序。
// 该限量导出不改变节点充分统计，也不作为残差或插图输入。
std::vector<Vec> CudaHashMap::points(size_t maximum,bool centers) const {
    auto& p=*impl_;if(!maximum)return {};
    // Spatial distribution across hash indices is already decorrelated. The
    // output is display-only; selection never enters a factor or map update.
    const auto stats=statistics();int total=p.totalSamples;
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
