#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace cgmli {

// Count running pipeline jobs, not idle pool threads. Independent jobs may
// always make progress. Optional helpers borrow the remaining CPU capacity
// without waiting or holding a lock during Ceres, GPU waits or join().
class ComputeBudget {
    inline static std::atomic<int> busy_{0};
    inline static std::atomic<size_t> limited_{0};
    inline static thread_local int depth_=0;
    inline static thread_local int nesting_=0;
    int extra_=0;
public:
    static int capacity() {
        static const int n=std::max(1,int(std::thread::hardware_concurrency()));
        return n;
    }
    static size_t limited() { return limited_.load(std::memory_order_relaxed); }
    class Lane {
        const bool counted_;
    public:
        explicit Lane(bool helper=false):counted_(depth_++==0 && !helper) {
            if(counted_) busy_.fetch_add(1,std::memory_order_relaxed);
            if(helper) ++nesting_;
            helper_=helper;
        }
        ~Lane() {
            if(helper_) --nesting_;
            if(counted_) busy_.fetch_sub(1,std::memory_order_relaxed);
            --depth_;
        }
        Lane(const Lane&)=delete;
    private:
        bool helper_;
    };
    // A scope owns at most requested-1 extra workers. Nested regions
    // (including callbacks on a borrowed pool worker) execute serially.
    explicit ComputeBudget(int requested) {
        if(++nesting_==1 && requested>1) {
            int busy=busy_.load(std::memory_order_relaxed);
            do {
                extra_=std::clamp(capacity()-busy-(depth_==0),0,requested-1);
            } while(extra_ && !busy_.compare_exchange_weak(busy,busy+extra_,std::memory_order_relaxed));
        }
        if(requested>threads()) limited_.fetch_add(1,std::memory_order_relaxed);
    }
    ComputeBudget(const ComputeBudget&)=delete;
    ~ComputeBudget() {
        if(extra_) busy_.fetch_sub(extra_,std::memory_order_relaxed);
        --nesting_;
    }
    int threads() const {return 1+extra_;}
};

// Like an async future, a discarded ticket waits for a task borrowing its
// caller's stack. A plain packaged_task future would not wait on destruction.
template<class T> class JoinedTask {
    std::future<T> result_;
public:
    JoinedTask()=default;
    explicit JoinedTask(std::future<T>&& result):result_(std::move(result)) {}
    JoinedTask(JoinedTask&&)=default;
    JoinedTask& operator=(JoinedTask&& other) noexcept {
        if(valid()) wait();
        result_=std::move(other.result_);
        return *this;
    }
    ~JoinedTask() { if(valid()) wait(); }
    bool valid() const { return result_.valid(); }
    void wait() const { result_.wait(); }
    bool ready() const { return result_.wait_for(std::chrono::seconds(0))==std::future_status::ready; }
    T get() { return result_.get(); }
    // Only transfer completion for jobs owning all their inputs.
    std::shared_future<T> shareOwned() && { return result_.share(); }
};

// Fixed-width, bounded FIFO. Threads start on demand, persist across frames,
// and drain pending jobs on shutdown. Nested work runs inline, so a worker
// cannot wait behind itself. Never drops a graph or sensor task.
class TaskPool {
    using Job=std::function<void()>;
    const size_t width_;
    const bool helper_;
    std::mutex mutex_;
    std::condition_variable wake_,space_;
    std::deque<Job> queue_;
    std::vector<std::thread> workers_;
    bool stop_=false;
    static const TaskPool*& current() {
        static thread_local const TaskPool* active=nullptr;
        return active;
    }
    void loop() {
        current()=this;
        for(;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock,[&]{return stop_ || !queue_.empty();});
                if(queue_.empty()) break;
                job=std::move(queue_.front());
                queue_.pop_front();
            }
            space_.notify_one();
            ComputeBudget::Lane lane(helper_);
            job();
        }
        current()=nullptr;
    }
public:
    explicit TaskPool(size_t width,bool helper=false):width_(std::max<size_t>(1,width)),helper_(helper) { workers_.reserve(width_); }
    TaskPool(const TaskPool&)=delete;
    TaskPool& operator=(const TaskPool&)=delete;
    ~TaskPool() { shutdown(); }
    bool onWorker() const { return current()==this; }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_=true;
        }
        space_.notify_all();
        wake_.notify_all();
        for(auto& worker:workers_) if(worker.joinable()) worker.join();
    }
    template<class Fn> auto submit(Fn&& fn) {
        using R=std::invoke_result_t<std::decay_t<Fn>&>;
        auto task=std::make_shared<std::packaged_task<R()>>(std::forward<Fn>(fn));
        auto result=task->get_future();
        if(onWorker()) {
            (*task)();
        } else {
            std::unique_lock<std::mutex> lock(mutex_);
            space_.wait(lock,[&]{return stop_ || queue_.size()<width_;});
            if(stop_) throw std::logic_error("submit after worker shutdown");
            if(workers_.size()<width_) workers_.emplace_back([this]{loop();});
            queue_.emplace_back([task=std::move(task)]{ (*task)(); });
            lock.unlock();
            wake_.notify_one();
        }
        return JoinedTask<R>(std::move(result));
    }
};

// NIS ranges and read-only graph validation are short, independent jobs.
// Keep them off the map/retirement queues and let the calling thread help.
inline TaskPool& numericWorkers() {
    static TaskPool pool(3,true);
    return pool;
}


// Preserve the number and identity of work units (notably floating point
// reductions). Only the number of concurrent consumers varies with load.
template<class Fn> void parallelSlots(size_t count,int requested,Fn&& run) {
    if(!count) return;
    const int slots=int(std::min<size_t>(count,4));
    ComputeBudget budget(std::min(slots,requested));
    if(budget.threads()==1) {
        for(size_t i=0;i<count;++i) run(i);
        return;
    }
    std::atomic<size_t> next{0};
    const auto consume=[&] {
        for(;;) {
            const size_t i=next.fetch_add(1,std::memory_order_relaxed);
            if(i>=count) break;
            run(i);
        }
    };
    std::array<JoinedTask<void>,3> tasks;
    for(int i=1;i<budget.threads();++i) tasks[i-1]=numericWorkers().submit(consume);
    consume();
    for(auto& task:tasks) if(task.valid()) task.get();
}

}
