// 阅读导引：地图后端选择、根体素分组、CPU 存储扩容和统一导出。底层状态机在 HashVoxelStorage.hpp。
// CPU 路径按组顺序执行；CUDA 路径复用相同几何/状态函数，主机对象需要外部串行使用。
#include "HierarchicalHashMap.hpp"
#include "HashVoxelStorage.hpp"
#include "HashMapCapacity.hpp"
#ifdef CGMLI_ENABLE_CUDA_ORB
#include "CudaHashMap.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <thread>
#include <tuple>
namespace cgmli::lidar {
using namespace hashvoxel;
// CPU 节点池与哈希槽分离，freeList 回收节点索引；spareSlots 用于清除墓碑的重哈希。
// 构建允许且请求 CUDA 时，gpu 独占设备存储，CPU 数组不承担地图状态。
struct HierarchicalHashMap::Impl {
    Options options;
    std::vector<Node> nodes;std::vector<Slot> slots,spareSlots;std::vector<int> freeList;
    int allocated=0,freeCount=0,dropped=0,batches=0;
#ifdef CGMLI_ENABLE_CUDA_ORB
    std::unique_ptr<CudaHashMap> gpu;
#endif
    explicit Impl(Options o,bool cuda):options(o) {
        if(o.maxLevel<0||o.maxLevel>3||o.capacity<16||o.slots<=0||(o.slots&(o.slots-1))||int64_t(o.slots)<2*int64_t(o.capacity)
            ||!std::isfinite(o.radius)||o.radius<=0||!std::isfinite(o.rootSize)||o.rootSize<0.05||!std::isfinite(o.searchMax)||o.searchMax>1.5||o.searchMax<=0)
            throw std::invalid_argument("Invalid hierarchical hash capacity/level");
#ifdef CGMLI_ENABLE_CUDA_ORB
        if(cuda) {gpu=std::make_unique<CudaHashMap>(o);return;}
#else
        if(cuda) throw std::runtime_error("CUDA LiDAR backend is not built");
#endif
        nodes.resize(o.capacity);slots.resize(o.slots);spareSlots.resize(o.slots);freeList.resize(o.capacity);
    }
    Storage storage() {return {slots.data(),nodes.data(),&allocated,&freeCount,freeList.data(),&dropped};}
// 扩容先申请新池、复制已分配节点和空闲索引并重建哈希；全部准备完成才交换活动容器。
// 节点索引保持不变，required 是活动节点数加本批最坏新增预算。
    void grow(uint64_t required) {
        const auto next=detail::grownHashOptions(options,required);if(next.capacity==options.capacity)return;
        // Prepare all potentially throwing allocations before replacing the live pool.
        std::vector<Node> nextNodes(next.capacity);std::copy_n(nodes.begin(),allocated,nextNodes.begin());
        std::vector<int> nextFree(next.capacity);std::copy_n(freeList.begin(),freeCount,nextFree.begin());
        std::vector<Slot> nextSlots(next.slots),nextSpare(next.slots);
        Storage candidate{nextSlots.data(),nextNodes.data(),&allocated,&freeCount,nextFree.data(),&dropped};
        for(int i=0;i<allocated;++i)rehashNode(candidate,next,i,nextSlots.data());
        nodes.swap(nextNodes);freeList.swap(nextFree);slots.swap(nextSlots);spareSlots.swap(nextSpare);options=next;
    }
};
HierarchicalHashMap::HierarchicalHashMap(Options o,bool cuda):impl_(std::make_unique<Impl>(o,cuda)) {}
HierarchicalHashMap::~HierarchicalHashMap()=default;
bool HierarchicalHashMap::cuda() const {
#ifdef CGMLI_ENABLE_CUDA_ORB
    return bool(impl_->gpu);
#else
    return false;
#endif
}
// 过滤非有限/超大坐标后按根键稳定排序，形成互不重叠 [begin,end) 组。
// 更新顺序为最深层先裁剪→估算新节点→扩容→每32批重哈希→逐根更新；组内无需指针递归。
void HierarchicalHashMap::insert(std::vector<Sample> points,Vec center,uint64_t stamp) {
    auto& p=*impl_;const auto o=p.options;
    points.erase(std::remove_if(points.begin(),points.end(),[](const Sample& s) {
        return !std::isfinite(s.point.x)||!std::isfinite(s.point.y)||!std::isfinite(s.point.z)
            ||maximum(fabs(s.point.x),maximum(fabs(s.point.y),fabs(s.point.z)))>1e6;
    }),points.end());
    struct KeyIdx { int x, y, z; uint32_t idx; };
    std::vector<KeyIdx> keyed(points.size());
    const double invRoot = 1.0 / o.rootSize;
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& pt = points[i].point;
        keyed[i] = { int(std::floor(pt.x * invRoot)), int(std::floor(pt.y * invRoot)),
            int(std::floor(pt.z * invRoot)), uint32_t(i) };
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const KeyIdx& a, const KeyIdx& b) {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        return a.z < b.z;
    });
    std::vector<Sample> sorted(points.size());
    for (size_t i = 0; i < keyed.size(); ++i) sorted[i] = points[keyed[i].idx];
    points.swap(sorted);
    std::vector<Group> groups;
    for(size_t i=0;i<keyed.size();) {
        const Key key{keyed[i].x, keyed[i].y, keyed[i].z, 0};
        size_t end=i+1;
        while(end<keyed.size() && keyed[end].x==key.x && keyed[end].y==key.y && keyed[end].z==key.z) ++end;
        groups.push_back({key,int(i),int(end)});
        i=end;
    }
#ifdef CGMLI_ENABLE_CUDA_ORB
    if(p.gpu) {p.gpu->insert(points,groups,center,stamp);return;}
#endif
    auto storage=p.storage();
    const auto prune=[&](Options options) {
        for(int level=options.maxLevel;level>=0;--level) for(int i=0;i<options.slots;++i)
            if(p.slots[i].status==2&&p.slots[i].key.level==level) pruneSlot(storage,options,i,center,stamp);
    };
    prune(o);
    uint64_t additional=0;for(const auto& group:groups)additional+=insertionBudget(storage,p.options,group,points.data());
    p.grow(uint64_t(p.allocated-p.freeCount)+additional);storage=p.storage();
    if(++p.batches%32==0) {
        std::fill(p.spareSlots.begin(),p.spareSlots.end(),Slot{});
        for(int i=0;i<p.allocated;++i) rehashNode(storage,p.options,i,p.spareSlots.data());
        p.slots.swap(p.spareSlots);storage=p.storage();
    }
    for(const auto& group:groups) updateRoot(storage,p.options,group,points.data(),stamp);
}
// 只查询当前已提交地图，不改变关联输入；返回可能包含未通过门控面的调试信息，需读取 found。
std::vector<Association> HierarchicalHashMap::query(const std::vector<Query>& queries) const {
    auto& p=*impl_;
#ifdef CGMLI_ENABLE_CUDA_ORB
    if(p.gpu) return p.gpu->query(queries);
#endif
    std::vector<Association> result(queries.size());
    const auto storage = p.storage();
    if (queries.size() >= 256) {
        const size_t threads = std::min<size_t>(4, std::max<size_t>(1, std::thread::hardware_concurrency()));
        if (threads > 1) {
            std::atomic<size_t> next{ 0 };
            auto work = [&]() {
                for (;;) {
                    const size_t begin = next.fetch_add(64, std::memory_order_relaxed);
                    if (begin >= queries.size()) break;
                    const size_t end = std::min(begin + 64, queries.size());
                    for (size_t i = begin; i < end; ++i) result[i] = hashvoxel::query(storage, p.options, queries[i]);
                }
            };
            std::vector<std::thread> workers;
            workers.reserve(threads - 1);
            for (size_t t = 1; t < threads; ++t) workers.emplace_back(work);
            work();
            for (auto& w : workers) w.join();
            return result;
        }
    }
    for(size_t i=0;i<queries.size();++i) result[i]=hashvoxel::query(storage,p.options,queries[i]);
    return result;
}
HierarchicalHashMap::Statistics HierarchicalHashMap::statistics() const {
    auto& p=*impl_;
#ifdef CGMLI_ENABLE_CUDA_ORB
    if(p.gpu) return p.gpu->statistics();
#endif
    Statistics result;result.dropped=p.dropped;
    for(int i=0;i<p.allocated;++i) {const auto state=p.nodes[i].state;if(state==State::Empty) continue;
        ++result.nodes;if(state==State::Plane) ++result.planes;if(state==State::Split) ++result.split;if(state==State::NonPlanar) ++result.nonPlanar;}
    return result;
}
// 遍历全部节点的面中心或有界点库，按全局序号均匀限量导出；与建图用充分统计分离。
std::vector<Vec> HierarchicalHashMap::points(size_t maximum,bool centers) const {
    auto& p=*impl_;
#ifdef CGMLI_ENABLE_CUDA_ORB
    if(p.gpu) return p.gpu->points(maximum,centers);
#endif
    size_t count=0;for(int i=0;i<p.allocated;++i) count+=centers?(p.nodes[i].state==State::Plane?1:0):p.nodes[i].sampleCount;
    const auto limit=std::min(count,maximum);std::vector<Vec> result;result.reserve(limit);if(!limit) return result;
    size_t ordinal=0;
    for(int i=0;i<p.allocated;++i) {const auto& n=p.nodes[i];const int N=centers?(n.state==State::Plane?1:0):n.sampleCount;
        for(int j=0;j<N;++j) if(ordinal++==result.size()*count/limit) result.push_back(centers?n.mean:n.samples[j].point);}
    return result;
}
// 保留已申请内存，清零哈希状态、节点有效状态及计数；旧样本内存不可再视为有效地图。
void HierarchicalHashMap::clear() {
    auto& p=*impl_;
#ifdef CGMLI_ENABLE_CUDA_ORB
    if(p.gpu) {p.gpu->clear();return;}
#endif
    std::fill(p.slots.begin(),p.slots.end(),Slot{});for(auto& n:p.nodes) {n.state=State::Empty;n.sampleCount=0;}
    p.allocated=p.freeCount=p.dropped=p.batches=0;
}
}
