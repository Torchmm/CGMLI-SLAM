/**
 * 【中文阅读导航】
 * CUDA 工作区的非复制 RAII 内存容器。
 * Pinned=true 分配锁页主机内存，否则分配设备内存；reserve 是容量增长，不拷贝旧元素。
 * 容器不负责同步 stream，调用方须在扩容、交换用途或销毁前保证设备不再访问旧指针。
 */
#pragma once

#include <algorithm>
#include <cuda_runtime.h>
#include <cstddef>
#include <utility>

namespace cgmli::cuda {

/// Reusable device or pinned host allocation. The owner synchronizes its
/// stream before changing the capacity or destroying the workspace.
template<class T,bool Pinned=false>
class Array {
public:
    Array()=default;
    ~Array() { release(); }
    Array(const Array&)=delete;
    Array& operator=(const Array&)=delete;
    // 扩容成功才释放旧分配；失败保留原指针与容量。新缓冲内容未初始化，旧数据也不迁移。
    bool reserve(std::size_t count) {
        if(count<=capacity_) return true;
        const std::size_t grown=capacity_?std::max(count,capacity_+capacity_/2):count;
        auto allocate=[&](std::size_t target)->void* {
            void* buffer=nullptr;
            const auto status=Pinned?cudaMallocHost(&buffer,target*sizeof(T)):cudaMalloc(&buffer,target*sizeof(T));
            return status==cudaSuccess?buffer:nullptr;
        };
        std::size_t allocated=grown;
        void* buffer=allocate(grown);
        if(!buffer && grown>count) {
            allocated=count;
            buffer=allocate(count);
        }
        if(!buffer) return false;
        release();
        pointer_=static_cast<T*>(buffer);
        capacity_=allocated;
        return true;
    }
    T* data() const { return pointer_; }
    void swap(Array& other) noexcept {
        std::swap(pointer_,other.pointer_);
        std::swap(capacity_,other.capacity_);
    }
private:
    void release() {
        if(pointer_) {
            if constexpr(Pinned) cudaFreeHost(pointer_);
            else cudaFree(pointer_);
        }
    }
    T* pointer_=nullptr;
    std::size_t capacity_=0;
};

}
