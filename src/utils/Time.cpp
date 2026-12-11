// 阅读导引：Time/WallTime 的平台系统时钟、休眠与秒纳秒规范化实现；不提供传感器时钟同步。
// POSIX 使用 CLOCK_REALTIME/gettimeofday，Windows 组合 FILETIME 纪元和高精计数器；性能耗时应使用 steady_clock Timer。

#ifdef _MSC_VER
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <utils/Time.h>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <stdexcept>
#include <limits>

/*********************************************************************
 ** Preprocessor
 *********************************************************************/

// Could probably do some better and more elaborate checking
// and definition here.
#define HAS_CLOCK_GETTIME (_POSIX_C_SOURCE >= 199309L)

/*********************************************************************
 ** Namespaces
 *********************************************************************/

/// \brief cgmli Main namespace of this package.
namespace cgmli {

/*********************************************************************
 ** Variables
 *********************************************************************/

const Duration DURATION_MAX(std::numeric_limits < int32_t > ::max(), 999999999);
const Duration DURATION_MIN(std::numeric_limits < int32_t > ::min(), 0);

const Time TIME_MAX(std::numeric_limits < uint32_t > ::max(), 999999999);
const Time TIME_MIN(0, 1);

/*********************************************************************
 ** Cross Platform Functions
 *********************************************************************/
/*
 * These have only internal linkage to this translation unit.
 * (i.e. not exposed to users of the time classes)
 */
// 读取平台墙钟到无符号秒/纳秒，时间纪元按Unix秒表达；系统调时可能影响墙钟，不能当单调计时器。
void cgmli_walltime(uint32_t& sec, uint32_t& nsec)
#ifndef WIN32    
                        /*throw (NoHighPerformanceTimersException)*/ // sleutene: deprecated
#endif
{
#ifndef WIN32
#if HAS_CLOCK_GETTIME
  timespec start;
  clock_gettime(CLOCK_REALTIME, &start);
  sec = start.tv_sec;
  nsec = start.tv_nsec;
#else
  struct timeval timeofday;
  gettimeofday(&timeofday, nullptr);
  sec = timeofday.tv_sec;
  nsec = timeofday.tv_usec * 1000;
#endif
#else
  // Win32 implementation
  // unless I've missed something obvious, the only way to get high-precision
  // time on Windows is via the QueryPerformanceCounter() call. However,
  // this is somewhat problematic in Windows XP on some processors, especially
  // AMD, because the Windows implementation can freak out when the CPU clocks
  // down to save power. Time can jump or even go backwards. Microsoft has
  // fixed this bug for most systems now, but it can still show up if you have
  // not installed the latest CPU drivers (an oxymoron). They fixed all these
  // problems in Windows Vista, and this API is by far the most accurate that
  // I know of in Windows, so I'll use it here despite all these caveats
  static LARGE_INTEGER cpu_freq, init_cpu_time;
  uint32_t start_sec = 0;
  uint32_t start_nsec = 0;
  if ( ( start_sec == 0 ) && ( start_nsec == 0 ) )
  {
    QueryPerformanceFrequency(&cpu_freq);
    if (cpu_freq.QuadPart == 0) {
      throw NoHighPerformanceTimersException();
    }
    QueryPerformanceCounter(&init_cpu_time);
    // compute an offset from the Epoch using the lower-performance timer API
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    LARGE_INTEGER start_li;
    start_li.LowPart = ft.dwLowDateTime;
    start_li.HighPart = ft.dwHighDateTime;
    // why did they choose 1601 as the time zero, instead of 1970?
    // there were no outstanding hard rock bands in 1601.
#ifdef _MSC_VER
    start_li.QuadPart -= 116444736000000000Ui64;
#else
    start_li.QuadPart -= 116444736000000000ULL;
#endif
    start_sec = (uint32_t)(start_li.QuadPart / 10000000);  // 100-ns units. odd.
    start_nsec = (start_li.LowPart % 10000000) * 100;
  }
  LARGE_INTEGER cur_time;
  QueryPerformanceCounter(&cur_time);
  LARGE_INTEGER delta_cpu_time;
  delta_cpu_time.QuadPart = cur_time.QuadPart - init_cpu_time.QuadPart;
  // todo: how to handle cpu clock drift. not sure it's a big deal for us.
  // also, think about clock wraparound. seems extremely unlikey, but possible
  double d_delta_cpu_time = delta_cpu_time.QuadPart / (double) cpu_freq.QuadPart;
  uint32_t delta_sec = (uint32_t) floor(d_delta_cpu_time);
  uint32_t delta_nsec = (uint32_t) std::round((d_delta_cpu_time-delta_sec) * 1e9);

  int64_t sec_sum = (int64_t)start_sec + (int64_t)delta_sec;
  int64_t nsec_sum = (int64_t)start_nsec + (int64_t)delta_nsec;

  // Throws an exception if we go out of 32-bit range
  normalizeSecNSecUnsigned(sec_sum, nsec_sum);

  sec = sec_sum;
  nsec = nsec_sum;
#endif
}
/**
 * @brief Simple representation of the rt library nanosleep function.
 */
// 平台相对休眠桥接：Windows 转成负的100ns相对到期值，POSIX 转timespec；返回平台调用成功/失败。
int cgmli_nanosleep(const uint32_t &sec, const uint32_t &nsec) {
#if defined(WIN32)
  HANDLE timer = nullptr;
  LARGE_INTEGER sleepTime;
  sleepTime.QuadPart = -
  static_cast<int64_t>(sec)*10000000LL -
  static_cast<int64_t>(nsec) / 100LL;

  timer = CreateWaitableTimer(NULL, TRUE, NULL);
  if (timer == NULL)
  {
    return -1;
  }

  if (!SetWaitableTimer (timer, &sleepTime, 0, NULL, NULL, 0))
  {
    return -1;
  }

  if (WaitForSingleObject (timer, INFINITE) != WAIT_OBJECT_0)
  {
    return -1;
  }
  return 0;
#else
  timespec req = { sec, nsec };
  return nanosleep(&req, nullptr);
#endif
}

/**
 * @brief Go to the wall!
 *
 * @todo Fully implement the win32 parts, currently just like a regular sleep.
 */
// POSIX 遇中断使用剩余时间继续睡眠；Windows 调用上述桥接。此函数实现最终返回true，
// 调用者不能把返回值视为所有平台底层错误的完整传播。
bool cgmli_wallsleep(uint32_t sec, uint32_t nsec) {
#if defined(WIN32)
  cgmli_nanosleep(sec,nsec);
#else
  timespec req = { sec, nsec };
  timespec rem = { 0, 0 };
  while (nanosleep(&req, &rem)) {
    req = rem;
  }
#endif
  return true;
}

/*********************************************************************
 ** Class Methods
 *********************************************************************/

// 本工程固定使用系统时钟，isSimTime=false；init/shutdown不维护ROS式全局时钟状态。
bool Time::useSystemTime() {
  return true;
}

bool Time::isSimTime() {
  return false;
}

bool Time::isSystemTime() {
  return !isSimTime();
}

Time Time::now() {

  Time t;
  cgmli_walltime(t.sec, t.nsec);

  return t;
}

void Time::setNow(const Time&) {
  throw std::runtime_error("Unimplemented function");
}

void Time::init() {
}

void Time::shutdown() {
}

bool Time::isValid() {
  return true;
}

bool Time::waitForValid() {
  return waitForValid(cgmli::WallDuration());
}

bool Time::waitForValid(const cgmli::WallDuration& /*timeout*/) {
  /*cgmli::WallTime start = ros::WallTime::now();
  while (!isValid() && !stopped_) {
    cgmli::WallDuration(0.01).sleep();
    if (timeout > cgmli::WallDuration(0, 0) && (cgmli::WallTime::now() - start > timeout)) {
        return false;
    }
  }
  if (stopped_) {
    return false;
  }
  return true;*/
  throw std::runtime_error("Unimplemented function");
  return false;
}

std::ostream& operator<<(std::ostream& os, const Time &rhs) {
  os << rhs.sec << "." << std::setw(9) << std::setfill('0') << rhs.nsec;
  return os;
}

std::ostream& operator<<(std::ostream& os, const Duration& rhs) {
  os << rhs.sec << "." << std::setw(9) << std::setfill('0') << rhs.nsec;
  return os;
}

// 系统路径只对未来截止点睡正Duration，已经到期立即成功；保留的模拟路径当前不会被useSystemTime选择。
bool Time::sleepUntil(const Time& end) {
  if (Time::useSystemTime()) {
    Duration d(end - Time::now());
    if (d > Duration(0)) {
      return d.sleep();
    }

    return true;
  } else {
    Time start = Time::now();
    while ((Time::now() < end)) {
      cgmli_nanosleep(0, 1000000);
      if (Time::now() < start) {
        return false;
      }
    }

    return true;
  }
}

bool WallTime::sleepUntil(const WallTime& end) {
  WallDuration d(end - WallTime::now());
  if (d > WallDuration(0)) {
    return d.sleep();
  }

  return true;
}

bool Duration::sleep() const {
  if (Time::useSystemTime()) {
    return cgmli_wallsleep(sec, nsec);
  } else {
    Time start = Time::now();
    Time end = start + *this;
    if (start.isZero()) {
      end = TIME_MAX;
    }

    while ((Time::now() < end)) {
      cgmli_wallsleep(0, 1000000);

      // If we started at time 0 wait for the first actual time to arrive before starting the timer on
      // our sleep
      if (start.isZero()) {
        start = Time::now();
        end = start + *this;
      }

      // If time jumped backwards from when we started sleeping, return immediately
      if (Time::now() < start) {
        return false;
      }
    }

    return true;
  }
}

std::ostream &operator<<(std::ostream& os, const WallTime &rhs) {
  os << rhs.sec << "." << std::setw(9) << std::setfill('0') << rhs.nsec;
  return os;
}

WallTime WallTime::now() {
  WallTime t;
  cgmli_walltime(t.sec, t.nsec);

  return t;
}

std::ostream &operator<<(std::ostream& os, const WallDuration& rhs) {
  os << rhs.sec << "." << std::setw(9) << std::setfill('0') << rhs.nsec;
  return os;
}

bool WallDuration::sleep() const {
  return cgmli_wallsleep(sec, nsec);
}

void normalizeSecNSec(uint64_t& sec, uint64_t& nsec) {
  uint64_t nsec_part = nsec % 1000000000UL;
  uint64_t sec_part = nsec / 1000000000UL;

  if (sec_part > UINT_MAX)
    throw std::runtime_error("Time is out of dual 32-bit range");

  sec += sec_part;
  nsec = nsec_part;
}

void normalizeSecNSec(uint32_t& sec, uint32_t& nsec) {
  uint64_t sec64 = sec;
  uint64_t nsec64 = nsec;

  normalizeSecNSec(sec64, nsec64);

  sec = (uint32_t) sec64;
  nsec = (uint32_t) nsec64;
}

// 用带符号64位中间量对纳秒进借位，使纳秒落在[0,1e9)，再按当前实现的秒范围检查。
// 注意此实现检查上界 INT_MAX；不要根据函数名推断它接受完整 uint32_t 秒范围。
void normalizeSecNSecUnsigned(int64_t& sec, int64_t& nsec) {
  int64_t nsec_part = nsec;
  int64_t sec_part = sec;

  while (nsec_part >= 1000000000L) {
    nsec_part -= 1000000000L;
    ++sec_part;
  }
  while (nsec_part < 0) {
    nsec_part += 1000000000L;
    --sec_part;
  }

  if (sec_part < 0 || sec_part > INT_MAX)
    throw std::runtime_error("Time is out of dual 32-bit range");

  sec = sec_part;
  nsec = nsec_part;
}

template class TimeBase<Time, Duration> ;
template class TimeBase<WallTime, WallDuration> ;
}

