// 阅读导引：纪元纳秒工具的直接数值转换实现；system_clock适合绝对时间，系统调时可能让now不单调。

#include <utils/NsecTimeUtilities.hpp>

namespace cgmli {
namespace timing {

/// \brief Convert nanoseconds since the epoch to std::chrono
std::chrono::system_clock::time_point nsecToChrono( const NsecTime & time ) {
  std::chrono::nanoseconds tt(time);
  std::chrono::system_clock::time_point tp(std::chrono::duration_cast<std::chrono::system_clock::duration>(tt));
  return tp;
}


/// \brief Convert std::chrono to nanoseconds since the epoch.
NsecTime chronoToNsec( const std::chrono::system_clock::time_point & time ) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>( time.time_since_epoch()).count();
}


/// \brief Get the epoch time as nanoseconds since the epoch.
NsecTime nsecNow() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>( std::chrono::system_clock::now().time_since_epoch() ).count();

}


/// \brief Convert the time (in integer nanoseconds) to decimal seconds.
double nsecToSec( const NsecTime & time ) {
  return (double) time * 1e-9;
}


/// \brief Convert the time (in seconds) to integer nanoseconds
// double乘1e9后强转int64，截断而非四舍五入；调用者应保证有限及可表示范围。
NsecTime secToNsec( const double & time ) {
  return std::int64_t( time * 1e9 );
}

constexpr NsecTime getInvalidTime() {
  return std::numeric_limits<NsecTime>::min();
}

// 按当前表达式，返回true表示time等于最小int64哨兵；这里说明真实行为，避免把函数名解释成相反条件。
bool isValid(const NsecTime& time) {
   return getInvalidTime() == time;
}

} // namespace timing
} // namespace cgmli
