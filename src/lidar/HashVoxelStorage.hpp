// 阅读导引：CPU/CUDA 共用分层哈希状态机；整数键表达父子关系，节点不保存八叉树指针。
// 设备批次每根组一个写者；CPU 原子包装退化为普通访问，CPU Storage 本身并非多线程同步容器。
#pragma once
#include "HashVoxelMath.hpp"
namespace cgmli::lidar::hashvoxel {
// 开放寻址槽：0空、1正在写、2可查、3墓碑；墓碑必须继续探测，不可视为查找结束。
struct Slot { int status=0,index=-1;Key key; }; // 0 empty, 1 writing, 2 ready, 3 tombstone
// 非拥有视图，所有指针由外层 CPU vector 或 CUDA 池管理；扩容后需重新取得 Storage。
struct Inventory { int nodes,planes,split,nonPlanar,samples; };
constexpr int nodesPerPage=8192;
constexpr int pageCount(int capacity) { return (capacity+nodesPerPage-1)/nodesPerPage; }
struct Storage {
    Slot* slots;Node* nodes;int* allocated;int* freeCount;int* freeList;int* dropped;Inventory* inventory;
    Node** pages=nullptr;
    CGMLI_LIDAR_HD Node& node(int i) const {
#ifdef __CUDA_ARCH__
        return pages[i/nodesPerPage][i%nodesPerPage];
#else
        return nodes[i];
#endif
    }
};
// Changes are recorded only at the owning root. A split transfers reservoir
// samples to children, and routing parents remain nodes but own no samples.
CGMLI_LIDAR_HD inline void adjust(int& counter,int delta) {
#ifdef __CUDA_ARCH__
    atomicAdd(&counter,delta);
#else
    counter+=delta;
#endif
}
CGMLI_LIDAR_HD inline void recordState(Inventory& totals,State state,int delta) {
    if(state==State::Plane) adjust(totals.planes,delta);
    if(state==State::Split) adjust(totals.split,delta);
    if(state==State::NonPlanar) adjust(totals.nonPlanar,delta);
}
CGMLI_LIDAR_HD inline void extendNode(Storage s,Node& n,const Sample& sample,uint64_t stamp) {
    recordState(*s.inventory,n.state,-1);
    if(n.sampleCount<samplesPerVoxel) adjust(s.inventory->samples,1);
    addSample(n,sample,stamp);
}
CGMLI_LIDAR_HD inline void fitNode(Storage s,Node& n,const Options& o) {
    recordState(*s.inventory,n.state,-1);
    fit(n,o);
    recordState(*s.inventory,n.state,1);
    if(n.state==State::Split) adjust(s.inventory->samples,-int(n.sampleCount));
}
CGMLI_LIDAR_HD inline void retireNode(Storage s,Node& n) {
    recordState(*s.inventory,n.state,-1);
    adjust(s.inventory->nodes,-1);
    adjust(s.inventory->samples,-int(n.sampleCount));
    n.state=State::Empty;n.sampleCount=0;
}
// 设备使用atomicCAS/atomicAdd，主机仅模拟同样返回值协议；这是按执行后端选择的原语，
// 并没有给CPU节点池附加跨线程原子语义。
CGMLI_LIDAR_HD inline int cas(int* address,int expected,int value) {
#ifdef __CUDA_ARCH__
    return atomicCAS(address,expected,value);
#else
    const int old=*address;if(old==expected) *address=value;return old;
#endif
}
CGMLI_LIDAR_HD inline int increment(int* address) {
#ifdef __CUDA_ARCH__
    return atomicAdd(address,1);
#else
    return (*address)++;
#endif
}
// 线性探测直到空槽或完整一圈，只返回 ready 且完整键相同的节点；槽数必须为2次幂。
CGMLI_LIDAR_HD inline int find(Storage s,const Options& o,Key key) {
// 查找跳过writing和tombstone；只有初始empty可终止探测，因为后续键不会越过真正空槽插入。
    const unsigned mask=o.slots-1,start=unsigned(hash(key))&mask;
    for(unsigned probe=0;probe<unsigned(o.slots);++probe) {
        const auto& slot=s.slots[(start+probe)&mask];
        if(slot.status==0) return -1;
        if(slot.status==2 && slot.key==key) return slot.index;
    }
    return -1;
}
// 优先用 CAS 弹出空闲节点索引，再从 allocated 高水位分配；容量不足累计 dropped 并返回-1。
CGMLI_LIDAR_HD inline int allocate(Storage s,const Options& o) {
    int count=*s.freeCount;
    while(count>0) {const int old=cas(s.freeCount,count,count-1);if(old==count) return s.freeList[count-1];count=old;}
    count=*s.allocated;
    while(count<o.capacity) {const int old=cas(s.allocated,count,count+1);if(old==count) return count;count=old;}
    increment(s.dropped);return -1;
}
// One writer per root group. Descendant keys have exactly one owner in a batch.
// A writing slot is skipped, never spin-locked (safe on pre-Volta warps).
// 先完整查找既有键再复用墓碑，避免碰撞链前方墓碑遮蔽原键而产生重复面。
// 赢得槽写权后初始化节点并发布 ready；设备 threadfence 保证字段先于状态可见，不自旋等写者。
CGMLI_LIDAR_HD inline int ensure(Storage s,const Options& o,Key key) {
    // A tombstone can precede an existing colliding key. Lookup must complete
    // before reuse, otherwise the same surface gets duplicate, shadowing nodes.
    const int existing=find(s,o,key);if(existing>=0) return existing;
    const unsigned mask=o.slots-1,start=unsigned(hash(key))&mask;
    for(unsigned probe=0;probe<unsigned(o.slots);++probe) {
        auto& slot=s.slots[(start+probe)&mask];
        int state=slot.status;
        if(state==2 && slot.key==key) return slot.index;
        if((state==0 || state==3) && cas(&slot.status,state,1)==state) {
            const int index=allocate(s,o);
            if(index<0) {slot.status=3;return -1;}
            adjust(s.inventory->nodes,1);
            // Reset only this allocated record; preallocation owns all sample storage.
            Node& node=s.node(index);node.key=key;node.state=State::Accumulating;node.count=node.sampleCount=0;node.lastUpdate=0;
            node.mean={};node.scatter={};node.noiseSum={};node.statisticsOrigin={};
            for(int i=0;i<3;++i) node.noiseFirst[i]={};for(int i=0;i<6;++i) node.noiseSecond[i]={};
            slot.key=key;slot.index=index;
#ifdef __CUDA_ARCH__
            __threadfence();
#endif
            slot.status=2;return index;
        }
    }
    increment(s.dropped);return -1;
}
struct Group {Key root;int begin=0,end=0;uint32_t budget=0;};
// 估算本批最坏新增节点：新点可触达每层，还要计入已有未分裂节点24点库后续播种的后代。
// 预算是最坏情况上界，空间不足时按根体素整组准入，避免只插入半棵子树。
CGMLI_LIDAR_HD inline uint64_t insertionBudget(Storage s,const Options& o,Group group,const Sample* points) {
    // Current points can create at most one key per level. A previously unsplit
    // touched node can additionally seed descendants from its old reservoir.
    // Account for those OLD samples too, before fitting changes any topology.
    if(o.maxLevel==0)return find(s,o,group.root)<0?1:0;
    uint64_t result=uint64_t(group.end-group.begin)*uint64_t(o.maxLevel+1);
    uint64_t cells=0,levelCells=1;for(int level=0;level<=o.maxLevel;++level) {cells+=levelCells;levelCells*=8;}
    const int rootIndex=find(s,o,group.root);
    if(rootIndex<0) return result<cells?result:cells;
    // A leaf has no descendants. Only its own reservoir can seed a split.
    const auto& root=s.node(rootIndex);
    if(root.state!=State::Split) {
        result+=uint64_t(root.sampleCount)*uint64_t(o.maxLevel);
        return result<cells-1?result:cells-1;
    }
    for(int level=0;level<o.maxLevel;++level) {
        const int divisions=1<<level;
        for(int x=0;x<divisions;++x)for(int y=0;y<divisions;++y)for(int z=0;z<divisions;++z) {
            const Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
            const int index=find(s,o,key);if(index<0)continue;
            const Node& node=s.node(index);if(node.state==State::Split || !node.sampleCount)continue;
            bool touched=false;
            for(int i=group.begin;i<group.end&&!touched;++i)touched=keyOf(points[i].point,o,level)==key;
            if(touched)result+=uint64_t(node.sampleCount)*uint64_t(o.maxLevel-level);
        }
    }
    return result<cells-1?result:cells-1;
}
// 新根路径逐层用本批完整输入拟合/分配，保证密集启动不被24点库削弱。
// 已有根路径先将新点送到当前叶，再按整数网格广度优先拟合；新分裂只播种一次样本库。
CGMLI_LIDAR_HD inline void updateRoot(Storage s,const Options& o,Group group,const Sample* points,uint64_t stamp) {
// 新根当前仍可访问完整输入组：每层只向父状态为Split的子体素送点，再统一拟合该层。
// 若父已能解释为平面，不创建细层；父分裂后不靠有限显示库重建这批密集几何。
    if(find(s,o,group.root)<0) {
        // A new root has the complete input group in memory. On subdivision,
        // distribute those real points, not the 24-point display reservoir.
        // This is essential for the dense stationary startup map.
        for(int level=0;level<=o.maxLevel;++level) {
            for(int i=group.begin;i<group.end;++i) {
                if(level) {
                    const int parent=find(s,o,keyOf(points[i].point,o,level-1));
                    if(parent<0||s.node(parent).state!=State::Split)continue;
                }
                const int index=ensure(s,o,keyOf(points[i].point,o,level));
                if(index>=0)extendNode(s,s.node(index),points[i],stamp);
            }
            const int divisions=1<<level;
            bool descend=false;
            for(int x=0;x<divisions;++x)for(int y=0;y<divisions;++y)for(int z=0;z<divisions;++z) {
                const Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
                const int index=find(s,o,key);if(index<0)continue;
                fitNode(s,s.node(index),o);
                if(s.node(index).state==State::Split) {s.node(index).sampleCount=0;descend=true;}
            }
            if(!descend) break;
        }
        return;
    }
// 已有树先沿Split路径下行，在首个非Split节点吸收新点并退出；路由父仅更新lastUpdate。
// 随后按层拟合，只有本stamp刚更新的非Split节点参与，旧面不会无故重新播种。
    // A scan usually reaches only a few leaves of a populated root. Record
    // their octants as we route the points, including children seeded by a
    // split. Only the optional third level needs a full 8x8x8 traversal.
    uint64_t dirty1=0,dirty2=0;
    unsigned levels=0;
    const auto touch=[&](Key key) {
        levels|=1u<<key.level;
        if(key.level==1) dirty1|=uint64_t(1)<<((key.x&1)*4+(key.y&1)*2+(key.z&1));
        if(key.level==2) dirty2|=uint64_t(1)<<((key.x&3)*16+(key.y&3)*4+(key.z&3));
    };
    for(int i=group.begin;i<group.end;++i) {
        for(int level=0;level<=o.maxLevel;++level) {
            const Key key=keyOf(points[i].point,o,level);
            const int index=ensure(s,o,key);if(index<0) break;
            Node& node=s.node(index);
            if(node.state==State::Split) {node.lastUpdate=stamp;continue;}
            extendNode(s,node,points[i],stamp);touch(key);break;
        }
    }
// 父节点 Split 后清 sampleCount，只保留路由和统计元数据，避免父子面同时作为重复表面竞争。
    // Breadth-first traversal by integer coordinates; no octree pointers and no
    // recursive device stack. Newly split parents seed their children once.
    for(int level=0;level<=o.maxLevel;++level) {
        if(!(levels&(1u<<level))) continue;
        const int divisions=1<<level;
        uint64_t dirty=level==2?dirty2:level==1?dirty1:1;
        for(int cell=0;cell<divisions*divisions*divisions;++cell) {
            if(level<3) {
#ifdef __CUDA_ARCH__
                if(!dirty) break;
                cell=__ffsll(static_cast<long long>(dirty))-1;
                dirty&=dirty-1;
#else
                if(!(dirty&(uint64_t(1)<<cell))) continue;
#endif
            }
            const int x=cell/(divisions*divisions),y=(cell/divisions)%divisions,z=cell%divisions;
            Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
            const int index=find(s,o,key);if(index<0) continue;
            Node& node=s.node(index);
            if(node.state==State::Split || node.lastUpdate!=stamp) continue;
            fitNode(s,node,o);
            if(node.state==State::Split) {
                for(unsigned i=0;i<node.sampleCount;++i) {
                    const int child=ensure(s,o,keyOf(node.samples[i].point,o,level+1));
                    if(child>=0) {extendNode(s,s.node(child),node.samples[i],stamp);touch(s.node(child).key);}
                }
                node.sampleCount=0; // Parent remains routing metadata, never a second surface.
            }
        }
    }
}
// 按量程计算有限搜索半径，扫描邻接根体素；只有 Split 祖先才下降细层。
// 子体素包围盒到查询球的距离先剪枝，再调用 consider 执行面支撑/概率门控，陈旧后代不可越级竞争。
CGMLI_LIDAR_HD inline Association query(Storage s,const Options& o,const Query& q,
    int first=0,int stride=1,int* winningCell=nullptr) {
    Association best{};
    const Key root=keyOf(q.point,o,0);
    const double radius=minimum(o.searchMax,o.searchMin+o.searchRatio*q.range);
    const int extent=int(ceil(radius/o.rootSize));
    const int side=2*extent+1;
    for(int cell=first;cell<side*side*side;cell+=stride) {
        const Key parent{root.x+cell/(side*side)-extent,root.y+(cell/side)%side-extent,root.z+cell%side-extent,0};
        const int rootIndex=find(s,o,parent);
        if(rootIndex<0) continue;
        const auto& node=s.node(rootIndex);
        const bool passed=best.found;
        const double score=best.score;
        if(node.state!=State::Split) {
            consider(node,q,o,best);
        } else {
            // Up to level 3. A bit per split parent avoids eight repeated
            // hash probes and stops the search as soon as a level is terminal.
            uint64_t parents=1;
            for(int level=1;parents && level<=o.maxLevel;++level) {
                const int divisions=1<<level,half=divisions/2;
                const double size=cellSize(o,level);
                uint64_t split=0;
                for(int a=0;a<divisions;++a) for(int b=0;b<divisions;++b) for(int c=0;c<divisions;++c) {
                    const int bit=(a/2*half+b/2)*half+c/2;
                    if(!(parents & (uint64_t(1)<<bit))) continue;
                    Key key{parent.x*divisions+a,parent.y*divisions+b,parent.z*divisions+c,level};
                    Vec lower{key.x*size,key.y*size,key.z*size};
                    double separation=0;
                    for(int k=0;k<3;++k) {
                        const double d=maximum(0,maximum(lower[k]-q.point[k],q.point[k]-lower[k]-size));
                        separation+=d*d;
                    }
                    if(separation>radius*radius) continue;
                    const int index=find(s,o,key);
                    if(index<0) continue;
                    const auto& child=s.node(index);
                    if(child.state==State::Split && level<3)
                        split|=uint64_t(1)<<((a*divisions+b)*divisions+c);
                    else consider(child,q,o,best);
                }
                parents=split;
            }
        }
        if(winningCell && (passed!=best.found || score!=best.score)) *winningCell=cell;
    }
    return best;
}
// Every node in a root must be kept or evicted together. Integer root coordinates
// also make pressure decisions identical on the host and device at shell boundaries.
constexpr int shellCount=2048;
CGMLI_LIDAR_HD inline Key rootKey(Key k) {
    const double d=double(1<<k.level);
    return {int(floor(k.x/d)),int(floor(k.y/d)),int(floor(k.z/d)),0};
}
CGMLI_LIDAR_HD inline int shell(Key root,Key origin) {
    const Vec delta{double(root.x)-origin.x,double(root.y)-origin.y,double(root.z)-origin.z};
    return int(minimum(shellCount-1,floor(sqrt(dot(delta,delta)))));
}
CGMLI_LIDAR_HD inline void pruneSlot(Storage s,const Options& o,int index,Vec center,Key origin,int keepShells) {
    auto& slot=s.slots[index];if(slot.status!=2) return;
    const auto root=rootKey(slot.key);
    if(keepShells<shellCount) {
        if(shell(root,origin)<keepShells) return;
    } else {
        const Vec cellCenter{(root.x+0.5)*o.rootSize,(root.y+0.5)*o.rootSize,(root.z+0.5)*o.rootSize};
        if(dot(cellCenter-center,cellCenter-center)<=o.radius*o.radius) return;
    }
    auto& node=s.node(slot.index);
    retireNode(s,node);slot.status=3;
// 节点回收到空闲表，槽留墓碑保持碰撞链连通；后续批次可复用节点索引。
// 主机/设备外层把裁剪与插入分阶段执行，因此回收后写空闲表不会与本批ensure并发弹出。
    s.freeList[increment(s.freeCount)]=slot.index;
}
// 将非空节点重新发布至全空目标槽表，保持节点索引稳定并清除旧墓碑。
// 若目标槽耗尽，回收该节点并累计 dropped；调用方先确保容量/装载率来避免此退化路径。
CGMLI_LIDAR_HD inline void rehashKey(Storage s,const Options& o,int index,Key key,Slot* destination) {
    const unsigned mask=o.slots-1,start=unsigned(hash(key))&mask;
    for(unsigned probe=0;probe<unsigned(o.slots);++probe) {
        auto& slot=destination[(start+probe)&mask];
        if(cas(&slot.status,0,1)!=0) continue;
        slot.key=key;slot.index=index;
#ifdef __CUDA_ARCH__
        __threadfence();
#endif
        slot.status=2;return;
    }
    retireNode(s,s.node(index));s.freeList[increment(s.freeCount)]=index;increment(s.dropped);
}
CGMLI_LIDAR_HD inline void rehashNode(Storage s,const Options& o,int index,Slot* destination) {
    const Node& n=s.node(index);
    if(n.state!=State::Empty) rehashKey(s,o,index,n.key,destination);
}
}
