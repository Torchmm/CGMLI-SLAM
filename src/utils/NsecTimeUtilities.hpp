// 阅读导引：有符号64位纪元纳秒与std::chrono::system_clock互转，供日志/时间工具使用。
// 这些是绝对墙钟工具，不是steady_clock耗时；浮点秒大纪元值可能损失纳秒精度。

#ifndef INCLUDE_CGMLI_TIMING_NSECTIMEUTILITIES_HPP_
#define INCLUDE_CGMLI_TIMING_NSECTIMEUTILITIES_HPP_
#include <chrono>
#include <cstdint>

namespace cgmli {

/// \brief The namespace for timing-related things.
namespace timing {

/// \brief Nanoseconds since the epoch.
// 整数纳秒以system_clock纪元为基准，最小int64值预留为无效哨兵；不承担雷达/IMU时钟偏移校正。
typedef std::int64_t NsecTime;

/// \brief Convert nanoseconds since the epoch to std::chrono
std::chrono::system_clock::time_point nsecToChrono( const NsecTime & time );

/// \brief Convert std::chrono to nanoseconds since the epoch.
NsecTime chronoToNsec( const std::chrono::system_clock::time_point & time );

/// \brief Get the epoch time as nanoseconds since the epoch.
NsecTime nsecNow();

/// \brief Convert the time (in integer nanoseconds) to decimal seconds.
double nsecToSec( const NsecTime & time );

/// \brief Convert the time (in seconds) to integer nanoseconds
NsecTime secToNsec( const double & time );

/// \brief return a magic number representing an invalid timestamp
constexpr NsecTime getInvalidTime();

/// \brief Is the time valid? This uses a magic number
///        std::numeric_limits<NsecTime>::min() to represent an invalid time
// 此名称的实际返回语义应以.cpp为准：当前实现返回“等于无效哨兵”，与名称直觉不同；
// 注释仅记录实现，不在阅读注释任务中更改它。
bool isValid(const NsecTime & time);

} // namespace timing
} // namespace cgmli

#endif /* INCLUDE_CGMLI_TIMING_NSECTIMEUTILITIES_HPP_ */
