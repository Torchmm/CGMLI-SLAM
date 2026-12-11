/**
 * 【中文阅读导航】
 * 与 ROS 消息类型解耦的多相机有界同步队列。
 * 每相机时间必须严格递增；若队首跨度超过容差，则丢弃最旧图像继续尝试。
 * 成功组包时间取原始时间的整数纳秒均值，每条图像只消费一次；不改变实际曝光时间。
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cgmli::ros2 {

// Assemble one observation from each enabled camera, in calibration order.
// Per-camera messages must be time ordered. When all fronts are present, a
// front older than the allowed span cannot match a later observation.
template<class Image>
class ImageSynchronizer {
public:
    struct Observation { uint64_t stamp; Image image; };
    struct Bundle { uint64_t stamp; std::vector<Observation> observations; };

    ImageSynchronizer(size_t cameras, uint64_t tolerance, size_t capacity)
        : queues_(cameras), latest_(cameras), tolerance_(tolerance), capacity_(capacity) {
        if (!cameras || !capacity) throw std::invalid_argument("Image synchronizer requires cameras and queue capacity");
    }

    // 每个相机单独拒绝乱序/重复时间；容量满时丢该相机最老消息，不阻塞其他相机。
    void push(size_t camera, uint64_t stamp, Image image) {
        auto& latest = latest_.at(camera);
        if (latest && stamp <= *latest) {
            ++discarded_;
            return;
        }
        latest = stamp;
        auto& queue = queues_[camera];
        if (queue.size() == capacity_) {
            queue.pop_front();
            ++discarded_;
        }
        queue.push_back({stamp, std::move(image)});
    }

    // 只比较各队首；时间跨度过大时最旧队首不可能匹配未来消息，丢弃后重新尝试。
    // 所有相机都有可接受队首才消费并返回一组，不复制或复用某相机图像补齐缺口。
    std::optional<Bundle> pop() {
        while (std::none_of(queues_.begin(), queues_.end(), [](const auto& queue) { return queue.empty(); })) {
            const auto [oldest, newest] = std::minmax_element(queues_.begin(), queues_.end(),
                [](const auto& a, const auto& b) { return a.front().stamp < b.front().stamp; });
            const uint64_t first = oldest->front().stamp;
            if (newest->front().stamp - first > tolerance_) {
                oldest->pop_front();
                ++discarded_;
                continue;
            }
            Bundle result{first, {}};
            result.observations.reserve(queues_.size());
            uint64_t offsets = 0;
            for (auto& queue : queues_) {
                offsets += queue.front().stamp - first;
                result.observations.push_back(std::move(queue.front()));
                queue.pop_front();
            }
            result.stamp += (offsets + queues_.size() / 2) / queues_.size();
            return result;
        }
        return std::nullopt;
    }

    size_t discarded() const { return discarded_; }

private:
    std::vector<std::deque<Observation>> queues_;
    std::vector<std::optional<uint64_t>> latest_;
    uint64_t tolerance_;
    size_t capacity_;
    size_t discarded_ = 0;
};

}
