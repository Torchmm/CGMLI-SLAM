#pragma once
#include "HashVoxelMath.hpp"
namespace cgmli::lidar::hashvoxel {
struct Slot { int status=0,index=-1;Key key; }; // 0 empty, 1 writing, 2 ready, 3 tombstone
struct Storage { Slot* slots;Node* nodes;int* allocated;int* freeCount;int* freeList;int* dropped; };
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
CGMLI_LIDAR_HD inline int find(Storage s,const Options& o,Key key) {
    const unsigned mask=o.slots-1,start=unsigned(hash(key))&mask;
    for(unsigned probe=0;probe<unsigned(o.slots);++probe) {
        const auto& slot=s.slots[(start+probe)&mask];
        if(slot.status==0) return -1;
        if(slot.status==2 && slot.key==key) return slot.index;
    }
    return -1;
}
CGMLI_LIDAR_HD inline int allocate(Storage s,const Options& o) {
    int count=*s.freeCount;
    while(count>0) {const int old=cas(s.freeCount,count,count-1);if(old==count) return s.freeList[count-1];count=old;}
    count=*s.allocated;
    while(count<o.capacity) {const int old=cas(s.allocated,count,count+1);if(old==count) return count;count=old;}
    increment(s.dropped);return -1;
}
// One writer per root group. Descendant keys have exactly one owner in a batch.
// A writing slot is skipped, never spin-locked (safe on pre-Volta warps).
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
CGMLI_LIDAR_HD inline void updateRoot(Storage s,const Options& o,Group group,const Sample* points,uint64_t stamp) {
    if(find(s,o,group.root)<0) {
        // A new root has the complete input group in memory. On subdivision,
        // distribute those real points, not the 24-point display reservoir.
        // This is essential for the dense stationary startup map.
        for(int level=0;level<=o.maxLevel;++level) {
            for(int i=group.begin;i<group.end;++i) {
                if(level) {
                    const int parent=find(s,o,keyOf(points[i].point,o,level-1));
                    if(parent<0||s.nodes[parent].state!=State::Split)continue;
                }
                const int index=ensure(s,o,keyOf(points[i].point,o,level));
                if(index>=0)addSample(s.nodes[index],points[i],stamp);
            }
            const int divisions=1<<level;
            for(int x=0;x<divisions;++x)for(int y=0;y<divisions;++y)for(int z=0;z<divisions;++z) {
                const Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
                const int index=find(s,o,key);if(index<0)continue;
                fit(s.nodes[index],o);if(s.nodes[index].state==State::Split)s.nodes[index].sampleCount=0;
            }
        }
        return;
    }
    for(int i=group.begin;i<group.end;++i) {
        for(int level=0;level<=o.maxLevel;++level) {
            const Key key=keyOf(points[i].point,o,level);
            const int index=ensure(s,o,key);if(index<0) break;
            Node& node=s.nodes[index];
            if(node.state==State::Split) {node.lastUpdate=stamp;continue;}
            addSample(node,points[i],stamp);break;
        }
    }
    // Breadth-first traversal by integer coordinates; no octree pointers and no
    // recursive device stack. Newly split parents seed their children once.
    for(int level=0;level<=o.maxLevel;++level) {
        const int divisions=1<<level;
        for(int x=0;x<divisions;++x) for(int y=0;y<divisions;++y) for(int z=0;z<divisions;++z) {
            Key key{group.root.x*divisions+x,group.root.y*divisions+y,group.root.z*divisions+z,level};
            const int index=find(s,o,key);if(index<0) continue;
            Node& node=s.nodes[index];
            if(node.state==State::Split || node.lastUpdate!=stamp) continue;
            fit(node,o);
            if(node.state==State::Split) {
                for(unsigned i=0;i<node.sampleCount;++i) {
                    const int child=ensure(s,o,keyOf(node.samples[i].point,o,level+1));
                    if(child>=0) addSample(s.nodes[child],node.samples[i],stamp);
                }
                node.sampleCount=0; // Parent remains routing metadata, never a second surface.
            }
        }
    }
}
CGMLI_LIDAR_HD inline Association query(Storage s,const Options& o,const Query& q) {
    Association best{};
    const Key root=keyOf(q.point,o,0);
    const double radius=minimum(o.searchMax,o.searchMin+o.searchRatio*q.range);
    const int extent=int(ceil(radius/o.rootSize));
    const int side=2*extent+1;
    for(int cell=0;cell<side*side*side;++cell) {
        const Key parent{root.x+cell/(side*side)-extent,root.y+(cell/side)%side-extent,root.z+cell%side-extent,0};
        const int rootIndex=find(s,o,parent);if(rootIndex<0) continue;
        const auto& node=s.nodes[rootIndex];
        if(node.state!=State::Split) {consider(node,q,o,best);continue;}
        for(int level=1;level<=o.maxLevel;++level) {
            const int divisions=1<<level;const double size=cellSize(o,level);
            for(int a=0;a<divisions;++a) for(int b=0;b<divisions;++b) for(int c=0;c<divisions;++c) {
                Key key{parent.x*divisions+a,parent.y*divisions+b,parent.z*divisions+c,level};
                // Only descend through split ancestors. Stale descendants can never
                // compete against a retained coarser plane.
                if(level>1) {const int ancestor=find(s,o,{int(floor(key.x/2.0)),int(floor(key.y/2.0)),int(floor(key.z/2.0)),level-1});
                    if(ancestor<0 || s.nodes[ancestor].state!=State::Split) continue;}
                Vec lower{key.x*size,key.y*size,key.z*size};double separation=0;
                for(int k=0;k<3;++k) {const double d=maximum(0,maximum(lower[k]-q.point[k],q.point[k]-lower[k]-size));separation+=d*d;}
                if(separation>radius*radius) continue;
                const int index=find(s,o,key);if(index>=0) consider(s.nodes[index],q,o,best);
            }
        }
    }
    return best;
}
CGMLI_LIDAR_HD inline void pruneSlot(Storage s,const Options& o,int index,Vec center,uint64_t stamp) {
    auto& slot=s.slots[index];if(slot.status!=2) return;
    auto& node=s.nodes[slot.index];
    const double divisions=double(1<<node.key.level);
    const Vec cellCenter{(floor(node.key.x/divisions)+0.5)*o.rootSize,(floor(node.key.y/divisions)+0.5)*o.rootSize,
        (floor(node.key.z/divisions)+0.5)*o.rootSize};
    bool orphan=false;
    if(node.state==State::Split) {
        orphan=true;
        for(int x=0;x<2&&orphan;++x) for(int y=0;y<2&&orphan;++y) for(int z=0;z<2&&orphan;++z)
            if(find(s,o,{2*node.key.x+x,2*node.key.y+y,2*node.key.z+z,node.key.level+1})>=0) orphan=false;
    }
    if(!orphan&&dot(cellCenter-center,cellCenter-center)<=o.radius*o.radius) return;
    node.state=State::Empty;node.sampleCount=0;slot.status=3;
    s.freeList[increment(s.freeCount)]=slot.index;
}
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
