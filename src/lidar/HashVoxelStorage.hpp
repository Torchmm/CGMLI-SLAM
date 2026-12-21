// 阅读导引：CPU/CUDA 共用分层哈希状态机；整数键表达父子关系，节点不保存八叉树指针。
// 设备批次每根组一个写者；CPU 原子包装退化为普通访问，CPU Storage 本身并非多线程同步容器。
#pragma once
#include "HashVoxelMath.hpp"
namespace cgmli::lidar::hashvoxel {
// 开放寻址槽：0空、1正在写、2可查、3墓碑；墓碑必须继续探测，不可视为查找结束。
struct Slot { int status=0,index=-1;Key key; }; // 0 empty, 1 writing, 2 ready, 3 tombstone
// 非拥有视图，所有指针由外层 CPU vector 或 CUDA 池管理；扩容后需重新取得 Storage。
struct Storage { Slot* slots;Node* nodes;int* allocated;int* freeCount;int* freeList;int* dropped; };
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
            // Reset only this allocated record; preallocation owns all sample storage.
            Node& node=s.nodes[index];node.key=key;node.state=State::Accumulating;node.count=node.sampleCount=0;node.lastUpdate=0;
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
struct Group {Key root;int begin=0,end=0;};
// 估算本批最坏新增节点：新点可触达每层，还要计入已有未分裂节点24点库后续播种的后代。
// 先预算再拟合，防止拟合改变拓扑后才发现设备池不足；可能高估但不直接改变地图保留。
CGMLI_LIDAR_HD inline uint64_t insertionBudget(Storage s,const Options& o,Group group,const Sample* points) {
    // Current points can create at most one key per level. A previously unsplit
    // touched node can additionally seed descendants from its old reservoir.
    // Account for those OLD samples too, before fitting changes any topology.
    uint64_t result=uint64_t(group.end-group.begin)*uint64_t(o.maxLevel+1);
    if(find(s,o,group.root)<0) {
        uint64_t cells=0,levelCells=1;for(int level=0;level<=o.maxLevel;++level) {cells+=levelCells;levelCells*=8;}
        return result<cells?result:cells;
    }
    for(int level=0;level<o.maxLevel;++level) {
        const int divisions=1<<level;
        for(int x=0;x<divisions;++x)for(int y=0;y<divisions;++y)for(int z=0;z<divisions;++z) {
            const Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
            const int index=find(s,o,key);if(index<0)continue;
            const Node& node=s.nodes[index];if(node.state==State::Split || !node.sampleCount)continue;
            bool touched=false;
            for(int i=group.begin;i<group.end&&!touched;++i)touched=keyOf(points[i].point,o,level)==key;
            if(touched)result+=uint64_t(node.sampleCount)*uint64_t(o.maxLevel-level);
        }
    }
    return result;
}
// 新根路径逐层用本批完整输入拟合/分配，保证密集启动不被24点库削弱。
// 已有根路径先将新点送到当前叶，再按整数网格广度优先拟合；新分裂只播种一次样本库。
CGMLI_LIDAR_HD inline void updateRoot(Storage s,const Options& o,Group group,const Sample* points,uint64_t stamp) {
// 新根当前仍可访问完整输入组：每层只向父状态为Split的子体素送点，再统一拟合该层。
// 若父已能解释为平面，不创建细层；父分裂后不靠有限显示库重建这批密集几何。
    const int existingRoot = find(s,o,group.root);
    if(existingRoot<0) {
        // A new root has the complete input group in memory. On subdivision,
        // distribute those real points, not the 24-point display reservoir.
        // This is essential for the dense stationary startup map.
        int rootIdx = -1;
        for(int i=group.begin;i<group.end;++i) {
            const int index=ensure(s,o,group.root);
            if(index>=0) { rootIdx=index; addSample(s.nodes[index],points[i],stamp); }
        }
        if(rootIdx<0) return;
        fit(s.nodes[rootIdx],o);
        if(s.nodes[rootIdx].state!=State::Split) return;
        s.nodes[rootIdx].sampleCount=0;
        for(int level=1;level<=o.maxLevel;++level) {
            for(int i=group.begin;i<group.end;++i) {
                const int parent=find(s,o,keyOf(points[i].point,o,level-1));
                if(parent<0||s.nodes[parent].state!=State::Split)continue;
                const int index=ensure(s,o,keyOf(points[i].point,o,level));
                if(index>=0)addSample(s.nodes[index],points[i],stamp);
            }
            bool anySplit=false;
            const int divisions=1<<level;
            for(int x=0;x<divisions;++x)for(int y=0;y<divisions;++y)for(int z=0;z<divisions;++z) {
                const Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
                const int index=find(s,o,key);if(index<0)continue;
                fit(s.nodes[index],o);
                if(s.nodes[index].state==State::Split) { s.nodes[index].sampleCount=0; anySplit=true; }
            }
            if(!anySplit) break;
        }
        return;
    }
    if(s.nodes[existingRoot].state!=State::Split) {
        Node& rootNode=s.nodes[existingRoot];
        for(int i=group.begin;i<group.end;++i) addSample(rootNode,points[i],stamp);
        fit(rootNode,o);
        if(rootNode.state!=State::Split) return;
        for(unsigned i=0;i<rootNode.sampleCount;++i) {
            const int child=ensure(s,o,keyOf(rootNode.samples[i].point,o,1));
            if(child>=0) addSample(s.nodes[child],rootNode.samples[i],stamp);
        }
        rootNode.sampleCount=0;
    } else {
        s.nodes[existingRoot].lastUpdate=stamp;
// 已有树先沿Split路径下行，在首个非Split节点吸收新点并退出；路由父仅更新lastUpdate。
// 随后按层拟合，只有本stamp刚更新的非Split节点参与，旧面不会无故重新播种。
        for(int i=group.begin;i<group.end;++i) {
            for(int level=1;level<=o.maxLevel;++level) {
                const Key key=keyOf(points[i].point,o,level);
                const int index=ensure(s,o,key);if(index<0) break;
                Node& node=s.nodes[index];
                if(node.state==State::Split) {node.lastUpdate=stamp;continue;}
                addSample(node,points[i],stamp);break;
            }
        }
    }
// 父节点 Split 后清 sampleCount，只保留路由和统计元数据，避免父子面同时作为重复表面竞争。
    // Breadth-first traversal by integer coordinates; no octree pointers and no
    // recursive device stack. Newly split parents seed their children once.
    for(int level=1;level<=o.maxLevel;++level) {
        bool anySplit=false;
        const int divisions=1<<level;
        for(int x=0;x<divisions;++x) for(int y=0;y<divisions;++y) for(int z=0;z<divisions;++z) {
            Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
            const int index=find(s,o,key);if(index<0) continue;
            Node& node=s.nodes[index];
            if(node.state==State::Split) { anySplit=true; continue; }
            if(node.lastUpdate!=stamp) continue;
            fit(node,o);
            if(node.state==State::Split) {
                anySplit=true;
                for(unsigned i=0;i<node.sampleCount;++i) {
                    const int child=ensure(s,o,keyOf(node.samples[i].point,o,level+1));
                    if(child>=0) addSample(s.nodes[child],node.samples[i],stamp);
                }
                node.sampleCount=0; // Parent remains routing metadata, never a second surface.
            }
        }
        if(!anySplit) break;
    }
}
// 按量程计算有限搜索半径，扫描邻接根体素；只有 Split 祖先才下降细层。
// 子体素包围盒到查询球的距离先剪枝，再调用 consider 执行面支撑/概率门控，陈旧后代不可越级竞争。
CGMLI_LIDAR_HD inline Association query(Storage s,const Options& o,const Query& q) {
    Association best{};
    const double radius=minimum(o.searchMax,o.searchMin+o.searchRatio*q.range);
    const double radius2=radius*radius;
    const double invRoot=1.0/o.rootSize;
    const int minX=int(floor((q.point.x-radius)*invRoot)), maxX=int(floor((q.point.x+radius)*invRoot));
    const int minY=int(floor((q.point.y-radius)*invRoot)), maxY=int(floor((q.point.y+radius)*invRoot));
    const int minZ=int(floor((q.point.z-radius)*invRoot)), maxZ=int(floor((q.point.z+radius)*invRoot));
    auto cellSep2=[&](int gx,int gy,int gz,double size) {
        const double lx=gx*size, ly=gy*size, lz=gz*size;
        const double dx=maximum(0.0,maximum(lx-q.point.x,q.point.x-lx-size));
        const double dy=maximum(0.0,maximum(ly-q.point.y,q.point.y-ly-size));
        const double dz=maximum(0.0,maximum(lz-q.point.z,q.point.z-lz-size));
        return dx*dx+dy*dy+dz*dz;
    };
    Key stack[32];
    for(int px=minX;px<=maxX;++px) for(int py=minY;py<=maxY;++py) for(int pz=minZ;pz<=maxZ;++pz) {
        if(cellSep2(px,py,pz,o.rootSize)>radius2) continue;
        const Key parent{px,py,pz,0};
        const int rootIndex=find(s,o,parent);if(rootIndex<0) continue;
        const auto& node=s.nodes[rootIndex];
        if(node.state!=State::Split) {consider(node,q,o,best);continue;}
        if(o.maxLevel<1) continue;
        int top=0;
        stack[top++]=parent;
        while(top>0) {
            const Key k=stack[--top];
            const int childLevel=k.level+1;
            const double size=cellSize(o,childLevel);
            for(int a=0;a<2;++a) for(int b=0;b<2;++b) for(int c=0;c<2;++c) {
                const Key ck{2*k.x+a,2*k.y+b,2*k.z+c,childLevel};
                if(cellSep2(ck.x,ck.y,ck.z,size)>radius2) continue;
                const int index=find(s,o,ck);if(index<0) continue;
                const auto& child=s.nodes[index];
                if(child.state==State::Split) {
                    if(childLevel<o.maxLevel) stack[top++]=ck;
                } else {
                    consider(child,q,o,best);
                }
            }
        }
    }
    return best;
}
// 裁剪按所属根体素中心到当前中心的距离；无子节点的 Split 也被回收。
// 上层按深→浅调用确保先处理子节点，再判断父是否孤立；stamp 此函数当前未用于年龄裁剪。
CGMLI_LIDAR_HD inline void pruneSlot(Storage s,const Options& o,int index,Vec center,uint64_t stamp) {
    auto& slot=s.slots[index];if(slot.status!=2) return;
    const double divisions=double(1<<slot.key.level);
    const Vec cellCenter{(floor(slot.key.x/divisions)+0.5)*o.rootSize,(floor(slot.key.y/divisions)+0.5)*o.rootSize,
        (floor(slot.key.z/divisions)+0.5)*o.rootSize};
    const bool outOfRadius=dot(cellCenter-center,cellCenter-center)>o.radius*o.radius;
    auto& node=s.nodes[slot.index];
    bool prune=outOfRadius;
    if(!prune && node.state==State::Split) {
        bool orphan=true;
        for(int x=0;x<2&&orphan;++x) for(int y=0;y<2&&orphan;++y) for(int z=0;z<2&&orphan;++z)
            if(find(s,o,{2*node.key.x+x,2*node.key.y+y,2*node.key.z+z,node.key.level+1})>=0) orphan=false;
        prune=orphan;
    }
    if(!prune) return;
    node.state=State::Empty;node.sampleCount=0;slot.status=3;
// 节点回收到空闲表，槽留墓碑保持碰撞链连通；后续批次可复用节点索引。
// 主机/设备外层把裁剪与插入分阶段执行，因此回收后写空闲表不会与本批ensure并发弹出。
    s.freeList[increment(s.freeCount)]=slot.index;
}
// 将非空节点重新发布至全空目标槽表，保持节点索引稳定并清除旧墓碑。
// 若目标槽耗尽，回收该节点并累计 dropped；调用方先确保容量/装载率来避免此退化路径。
CGMLI_LIDAR_HD inline void rehashNode(Storage s,const Options& o,int index,Slot* destination) {
    const Node& n=s.nodes[index];if(n.state==State::Empty) return;
    const unsigned mask=o.slots-1,start=unsigned(hash(n.key))&mask;
    for(unsigned probe=0;probe<unsigned(o.slots);++probe) {
        auto& slot=destination[(start+probe)&mask];
        if(cas(&slot.status,0,1)!=0) continue;
        slot.key=n.key;slot.index=index;
#ifdef __CUDA_ARCH__
        __threadfence();
#endif
        slot.status=2;return;
    }
    s.nodes[index].state=State::Empty;s.nodes[index].sampleCount=0;s.freeList[increment(s.freeCount)]=index;increment(s.dropped);
}
}
