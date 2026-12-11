// 阅读导引：Duration/WallDuration 有符号秒纳秒规范化及显式模板实例化；用于Time相减和时长构造。
// 此处只处理数值表示，不访问时钟；休眠实现位于Time.cpp。

#include <utils/Duration.h>

/// \brief cgmli Main namespace of this package.
namespace cgmli {

// 纳秒过大向秒进位，负纳秒向秒借位，之后检查秒是否在int32范围。
// 按现有循环条件，仅 nsec>1e9 时进位，恰好1e9会保留；阅读比较/表示边界时应依据此实现。
void normalizeSecNSecSigned(int64_t& sec, int64_t& nsec) {
  int64_t nsec_part = nsec;
  int64_t sec_part = sec;

  while (nsec_part > 1000000000L) {
    nsec_part -= 1000000000L;
    ++sec_part;
  }
  while (nsec_part < 0) {
    nsec_part += 1000000000L;
    --sec_part;
  }

  if (sec_part < INT_MIN || sec_part > INT_MAX)
    throw std::runtime_error("Duration is out of dual 32-bit range");

  sec = sec_part;
  nsec = nsec_part;
}

// 窄字段先扩成64位完成进借位与范围检查，再写回，避免规范化过程中的窄中间量溢出。
void normalizeSecNSecSigned(int32_t& sec, int32_t& nsec) {
  int64_t sec64 = sec;
  int64_t nsec64 = nsec;

  normalizeSecNSecSigned(sec64, nsec64);

  sec = (int32_t) sec64;
  nsec = (int32_t) nsec64;
}

template class DurationBase<Duration> ;
template class DurationBase<WallDuration> ;
}

