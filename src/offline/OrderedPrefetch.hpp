#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace cgmli::offline {

// Single producer, single consumer. Wait for a free slot *before* decoding.
// Failed records are observed in order, never ahead of a queued good record.
template<class T>
class OrderedPrefetch {
public:
    struct Item { T value; double readMs; };
    template<class Loader>
    OrderedPrefetch(std::size_t first,std::size_t end,std::size_t capacity,Loader load):next_(first),end_(end) {
        if(!capacity || first>end) throw std::invalid_argument("invalid prefetch range");
        if(first==end) return;
        worker_=std::thread([this,first,end,capacity,load=std::move(load)]() mutable {
            try {
                for(std::size_t i=first;i<end;++i) {
                    {
                        std::unique_lock<std::mutex> lock(mutex_);
                        changed_.wait(lock,[&]{return closing_ || queue_.size()<capacity;});
                        if(closing_) return;
                    }
                    const auto start=std::chrono::steady_clock::now();
                    auto value=load(i);
                    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        if(closing_) return;
                        queue_.push_back({std::move(value),ms});
                    }
                    changed_.notify_one();
                }
            } catch(...) {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    failure_=std::current_exception();
                }
                changed_.notify_one();
            }
        });
    }
    ~OrderedPrefetch() {
        if(worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                closing_=true;
            }
            changed_.notify_all();
            worker_.join();
        }
    }
    Item take(std::size_t index) {
        if(index!=next_ || index>=end_) throw std::out_of_range("unexpected prefetch index");
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock,[&]{return !queue_.empty() || failure_;});
        if(queue_.empty()) std::rethrow_exception(failure_);
        auto result=std::move(queue_.front());
        queue_.pop_front();
        ++next_;
        lock.unlock();
        changed_.notify_one();
        return result;
    }
private:
    std::size_t next_,end_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Item> queue_;
    std::exception_ptr failure_;
    bool closing_=false;
    std::thread worker_;
};

}
