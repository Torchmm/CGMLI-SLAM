// 阅读导引：融合生产者/消费者之间的复制式 FIFO；所有队列结构访问在 mutex_ 下，条件变量分别等待非空/腾位。
// Shutdown 是唤醒协议，不是线程 join；析构前所有使用线程必须结束，Resume 前也要处理完旧等待者。

#ifndef INCLUDE_CGMLI_THREADSAFE_THREADSAFEQUEUE_HPP_
#define INCLUDE_CGMLI_THREADSAFE_THREADSAFEQUEUE_HPP_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <queue>

#include <glog/logging.h>

/// \brief cgmli Main namespace of this package.
namespace cgmli {

/// \brief Namespace for helper classes for threadsafe operation.
namespace threadsafe {

/**
 * @brief Class that implements a threadsafe FIFO queue.
 * @tparam QueueType Datatype that is safed in the queue.
 */
// Queue 自身拥有元素副本；单次调用原子不代表多次调用的组合原子，Size/peek 返回后队列可能变化。
// 非阻塞 Push/丢旧 Push/非阻塞 Pop 不检查 shutdown_；阻塞/超时接口检查关闭并返回false，调用者按场景选择。
template<typename QueueType, class Allocator = std::allocator<QueueType>>
class Queue {

 public:

  /// \brief Notify all waiting threads. Only used in destructor and when shutting down.
// 仅发通知，不修改状态；等待者总要在锁内重查谓词，因此单独NotifyAll不会把空队列变成可消费。
  virtual void NotifyAll() const final {
    condition_empty_.notify_all();
    condition_full_.notify_all();
  }

  /// \brief Constructor.
  Queue() {
    shutdown_ = false;
  }

  /// \brief Destructor. All threads using this queue must have been joined.
  virtual ~Queue() {
    // The owner must Shutdown() and join all users before destruction.
    Shutdown();
  }

  /// \brief Tell the queue shut down. This will notify all threads to wake up.
// 锁内置位再 notify_all，确保空队列消费者与满队列生产者都能从谓词等待中退出；不清空现有元素。
  virtual void Shutdown() final {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      shutdown_ = true;
    }
    NotifyAll();
  }

  /// \brief Resume after shutdown. Join previous waiting users before resuming.
// 只清关闭标志并通知，不清空队列；必须先join旧等待用户，防止其错过原shutdown而继续新一轮等待。
  virtual void Resume() final {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      shutdown_ = false;
    }
    NotifyAll();
  }

  /// \brief Push non-blocking to the queue.
  void Push(const QueueType& value) {
    PushNonBlocking(value);
  }

  /// \brief Push to the queue.
// 无界复制入队，不等待容量也不因shutdown拒绝；锁内push后锁外notify_one唤醒一个非空等待者。
  void PushNonBlocking(const QueueType& value) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.push(value);
    }
    condition_empty_.notify_one();
  }

  /// \brief Return the size of the queue.
// Size/Empty只是在本次锁定时刻的快照，不能据此保证下一次Pop一定成功；需要原子检查消费时用PopFrontIf。
  virtual size_t Size() const final {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
  }

  /// \brief Return true if the queue is empty.
  virtual bool Empty() const final {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.empty();
  }

  /// \brief Push to the queue if the size is less than max_queue_size, else block.
  /// \param[in] value New entry in queue.
  /// \param[in] max_queue_size Maximum queue size.
  /// \return False if shutdown is requested.
// 容量由本次调用参数给出而非队列构造参数；零容量抛异常。
// 谓词同时关注 shutdown 和容量，解锁后通知消费者，避免唤醒线程立即争用仍持有的锁。
  bool PushBlockingIfFull(const QueueType& value, size_t max_queue_size) {
    if (max_queue_size == 0) {
      throw std::invalid_argument("max_queue_size must be greater than zero");
    }
    std::unique_lock<std::mutex> lock(mutex_);
    condition_full_.wait(lock, [this, max_queue_size] {
      return shutdown_.load() || queue_.size() < max_queue_size;
    });
    if (shutdown_) {
      return false;
    }
    queue_.push(value);
    lock.unlock();
    condition_empty_.notify_one();
    return true;
  }

  /// \brief Push to the queue. If full, drop the oldest entry.
  /// \param[in] value New entry in queue.
  /// \param[in] max_queue_size Maximum queue size.
  /// \return True if oldest was dropped because queue was full.
// 满时只弹出一个最旧元素再入队，返回true表示发生丢旧，不表示提交失败。
// 该策略适合只关心新状态的流；如果原队列已远超指定容量，此调用不会一次裁剪至上限。
  bool PushNonBlockingDroppingIfFull(const QueueType& value,
                                     size_t max_queue_size) {
    if (max_queue_size == 0) {
      throw std::invalid_argument("max_queue_size must be greater than zero");
    }
    std::unique_lock<std::mutex> lock(mutex_);
    bool result = false;
    if (queue_.size() >= max_queue_size) {
      queue_.pop();
      result = true;
    }
    queue_.push(value);
    lock.unlock();
    condition_empty_.notify_one();
    return result;
  }

  /**
   * @brief Get the oldest entry still in the queue. Blocking if queue is empty.
   * @param[out] value Oldest entry in queue.
   * @return False if shutdown is requested.
   */
  bool Pop(QueueType* value) {
    return PopBlocking(value);
  }

  /**
   * @brief Get the oldest entry still in the queue. Blocking if queue is empty.
   * @param[out] value Oldest entry in queue.
   * @return False if shutdown is requested.
   */
// 等待非空或关闭，关闭优先返回false且不改输出；成功在锁内复制弹出，解锁后通知等待容量的生产者。
  bool PopBlocking(QueueType* value) {
    CHECK_NOTNULL(value);
    std::unique_lock<std::mutex> lock(mutex_);
    condition_empty_.wait(lock, [this] {
      return shutdown_.load() || !queue_.empty();
    });
    if (shutdown_) {
      return false;
    }
    QueueType result = queue_.front();
    queue_.pop();
    lock.unlock();
    condition_full_.notify_one();
    *value = result;
    return true;
  }

  /**
   * @brief Get the oldest entry still in the queue. If queue is empty value is not altered.
   * @param[out] value Oldest entry in queue if queue was not empty.
   * @return True if queue was not empty.
   */
  /// Atomically reserve the previously peeked front item. Producers may drop an
  /// old front on overflow, so a separate peek followed by Pop is not sufficient.
  /// The predicate runs under the queue lock and must not reenter this queue.
// 在同一临界区检查前项身份并弹出，防止 peek→Pop 间生产者因溢出替换前项。
// matches 在锁内执行，必须快速且不能重入此队列；成功才写输出并通知腾位。
  template<class Predicate>
  bool PopFrontIf(QueueType* value, Predicate matches) {
    CHECK_NOTNULL(value);
    std::unique_lock<std::mutex> lock(mutex_);
    if(queue_.empty() || !matches(queue_.front())) return false;
    *value=queue_.front(); queue_.pop();
    lock.unlock(); condition_full_.notify_one(); return true;
  }

// 只根据是否有元素决定成功，当前实现即使shutdown也允许取剩余队列项；
// 与PopBlocking/PopTimeout的“关闭优先失败”语义不同，输出仅成功时写入。
  bool PopNonBlocking(QueueType* value) {
    CHECK_NOTNULL(value);
    std::unique_lock<std::mutex> lock(mutex_);
    if (queue_.empty()) {
      return false;
    }
    *value = queue_.front();
    queue_.pop();
    lock.unlock();
    condition_full_.notify_one();
    return true;
  }

  /**
   * @brief Get the oldest entry still in the queue. If the queue is empty wait for a given
   *        amount of time. If during this time an entry was pushed alter the value. If the
   *        queue is still empty, the value is not altered and it will return false
   * @param[out] value Oldest entry in queue if queue was not empty.
   * @param timeout_nanoseconds Maximum amount of time to wait for an entry if queue is empty.
   * @return True if value was updated. False on timeout or shutdown.
   *         Nonpositive timeouts perform an immediate check.
   */
// timeout_nanoseconds 为最大相对等待纳秒；使用谓词 wait_for 抵抗伪唤醒，超时/关闭不改输出。
// 非正超时仅立即检查，若已有元素仍可取出；关闭则即便队列有元素也返回false。
  bool PopTimeout(QueueType* value, int64_t timeout_nanoseconds) {
    CHECK_NOTNULL(value);
    std::unique_lock<std::mutex> lock(mutex_);
    if (shutdown_) {
      return false;
    }
    if (queue_.empty()) {
      // A monotonic clock avoids changes caused by system clock adjustment.
      // wait_for uses a steady-clock deadline and a predicate for spurious wakes.
      if (timeout_nanoseconds <= 0 ||
          !condition_empty_.wait_for(
              lock, std::chrono::nanoseconds(timeout_nanoseconds), [this] {
                return shutdown_.load() || !queue_.empty();
              })) {
        return false;
      }
    }
    if (shutdown_) {
      return false;
    }
    QueueType result = queue_.front();
    queue_.pop();
    lock.unlock();
    condition_full_.notify_one();
    *value = result;
    return true;
  }

  /**
   * @brief Get a copy of the front / oldest element in the queue. If queue is empty
   *        value is not altered. The queue itself is not changed, i.e. the returned
   *        element is still in the queue.
   * @param[out] value Oldest entry in queue if queue was not empty.
   * @return True if queue was not empty and value was updated.
   */
// 非阻塞窥视首项，返回副本且不弹出；如需检查后仍消费同一项，应使用带谓词的PopFrontIf。
  bool getCopyOfFront(QueueType* value) {
    CHECK_NOTNULL(value);
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) {
      return false;
    }
    *value = queue_.front();
    return true;
  }

  /**
   * @brief Get a copy of the front / oldest element in the queue. Blocking if queue is empty.
   *        The queue itself is not changed, i.e. the returned element is still in the queue.
   * @param value Oldest entry in the queue.
   * @return False if shutdown is requested.
   */
// 阻塞窥视只复制不弹出，故不通知腾位；返回后前项可能被其他消费者或丢旧策略改变。
  bool getCopyOfFrontBlocking(QueueType* value) {
    CHECK_NOTNULL(value);
    std::unique_lock<std::mutex> lock(mutex_);
    condition_empty_.wait(lock, [this] {
      return shutdown_.load() || !queue_.empty();
    });
    if (shutdown_) {
      return false;
    }
    *value = queue_.front();
    return true;
  }

  /**
   * @brief Get a copy of the back / newest element in the queue. If queue is empty
   *        value is not altered. The queue itself is not changed, i.e. the returned
   *        element is still in the queue.
   * @param[out] value Newest entry in queue if queue was not empty.
   * @return True if queue was not empty and value was updated.
   */
// 非阻塞窥视最新项，适合读取最新快照；不清旧项、不通知容量，也不保证返回后仍是最新。
  bool getCopyOfBack(QueueType* value) {
    CHECK_NOTNULL(value);
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) {
      return false;
    }
    *value = queue_.back();
    return true;
  }


  mutable std::mutex mutex_;                ///< The queue mutex.

  /// \brief Condition variable to wait and signal that queue is not empty.
  mutable std::condition_variable condition_empty_;

  /// \brief Condition variable to wait and signal when an element is popped.
  mutable std::condition_variable condition_full_;

  std::queue<QueueType,
      std::deque<QueueType, Allocator>> queue_;  ///< Actual queue.
// 关闭标志可被等待谓词读取，但队列结构仍必须持mutex；原子标志不替代容器互斥。
  std::atomic_bool shutdown_;                    ///< Flag if shutdown is requested.

};

}  // namespace threadsafe

}  // namespace cgmli

#endif  // INCLUDE_CGMLI_THREADSAFE_THREADSAFEQUEUE_HPP_
