// 阅读导引：按tag的性能计时统计实现，steady_clock差值转纳秒再乘1e-9存秒；输出仅诊断。
// 单例记录不带完整并发锁，调用方负责避免记录/重置/查询/新增tag相互竞争。

#include <map>
#include <utils/assert_macros.hpp>
#include <utils/Timer.hpp>
#include <stdio.h>

namespace cgmli{
namespace timing {
  
#ifndef DEACTIVATE_TIMERS
  Timing & Timing::instance() {
    static Timing t;
    return t;
  }
  
  Timing::Timing() :
    m_maxTagLength(0)
  {
  }
  
  Timing::~Timing() {
    
  }
  
  // Static functions to query the timers:
// 已有tag直接返回handle，新tag在插入路径加锁创建累加器；读路径与首次查找在锁外，
// 因此该锁不构成整个注册表并发读写协议，适合由调用方预先建立tag。
  size_t Timing::getHandle(std::string const & tag) {
    // Search for an existing tag.
    map_t::iterator i = instance().m_tagMap.find(tag);
    if (i == instance().m_tagMap.end()) {
      std::lock_guard<std::mutex> l(instance().addNewHandleMutex_);
      // If it is not there, create a tag.
      size_t handle = instance().m_timers.size();
      instance().m_tagMap[tag] = handle;
      instance().m_timers.push_back(TimerMapValue());
      // Track the maximum tag length to help printing a table of timing values later.
      instance().m_maxTagLength = std::max(instance().m_maxTagLength,tag.size());
      return handle;
    } else {
      return i->second;
    }
  }
  
  std::string Timing::getTag(size_t handle ){
    std::string tag;
    bool found = false;
    
    // Perform a linear search for the tag
    map_t::iterator i = instance().m_tagMap.begin();
    for ( ; i != instance().m_tagMap.end(); i++) {
      if (i->second == handle){
        found = true;
        tag = i->first;
        break;
      }
    }
    
    CGMLI_ASSERT_TRUE(TimerException,found,"Unable to find the tag associated with handle " << handle);
    return tag;
  }
  
  // Class functions used for timing.
  Timer::Timer(size_t handle, bool constructStopped) : 
    m_timing(false),
    m_handle(handle)
  {
    CGMLI_ASSERT_TRUE(TimerException,handle < Timing::instance().m_timers.size(),"The handle is invalid. Handle: " << handle << ", number of timers: " << Timing::instance().m_timers.size());
    if(!constructStopped)
      start();
  }
  
  Timer::Timer(std::string const & tag, bool constructStopped) :
    m_timing(false),
    m_handle(Timing::getHandle(tag))
  {
    if(!constructStopped)
      start();
  }
  
  Timer::~Timer(){
    if(isTiming())
      stop();
  }
  
  void Timer::start(){
    CGMLI_ASSERT_TRUE(TimerException,!m_timing,"The timer " + Timing::getTag(m_handle) + " is already running");
    m_timing = true;
    m_time = std::chrono::steady_clock::now();
  }
  
// 停止需处于运行态，将steady_clock区间记录一次后清m_timing；重复stop或运行时start会触发异常断言。
  void Timer::stop()
  {
    CGMLI_ASSERT_TRUE(TimerException, m_timing,"The timer " + Timing::getTag(m_handle) + " is not running");
    const auto end = std::chrono::steady_clock::now();
    const auto t = std::chrono::duration_cast<std::chrono::nanoseconds>(end - m_time);
    const double dt = t.count() * 1e-9;
    Timing::instance().addTime(m_handle,dt);
    m_timing = false;
  }
  
  bool Timer::isTiming()
  {
    return m_timing;
  }

  void Timer::discardTiming()
  {
    m_timing=false;
  }
  
  
  void Timing::addTime(size_t handle, double seconds){
    m_timers[handle].m_acc(seconds);
  }
  
  double Timing::getTotalSeconds(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return boost::accumulators::extract::sum(instance().m_timers[handle].m_acc);
  }
  double Timing::getTotalSeconds(std::string const & tag) {
    return getTotalSeconds(getHandle(tag));
  }
  double Timing::getMeanSeconds(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return boost::accumulators::extract::mean(instance().m_timers[handle].m_acc);
  }
  double Timing::getMeanSeconds(std::string const & tag) {
    return getMeanSeconds(getHandle(tag));
  }
  size_t Timing::getNumSamples(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return boost::accumulators::extract::count(instance().m_timers[handle].m_acc);
  }
  size_t Timing::getNumSamples(std::string const & tag) {
    return getNumSamples(getHandle(tag));
  }
  double Timing::getVarianceSeconds(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return boost::accumulators::extract::variance(instance().m_timers[handle].m_acc);
  }
  double Timing::getVarianceSeconds(std::string const & tag) {
    return getVarianceSeconds(getHandle(tag));
  }
  double Timing::getMinSeconds(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return boost::accumulators::extract::min(instance().m_timers[handle].m_acc);
  }
  double Timing::getMinSeconds(std::string const & tag) {
    return getMinSeconds(getHandle(tag));
  }
  double Timing::getMaxSeconds(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return boost::accumulators::extract::max(instance().m_timers[handle].m_acc);		
  }
  double Timing::getMaxSeconds(std::string const & tag) {
    return getMaxSeconds(getHandle(tag));
  }
  
// 返回最近50个耗时样本的滚动均值倒数，是处理耗时推算的Hz，并非传感器时间戳到达频率。
  double Timing::getHz(size_t handle)
  {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    return 1.0/boost::accumulators::extract::rolling_mean(instance().m_timers[handle].m_acc);		
  }
  
  double Timing::getHz(std::string const & tag)
  {
    return getHz(getHandle(tag));
  }

  void Timing::reset(size_t handle) {
    CGMLI_ASSERT_TRUE(TimerException, handle < instance().m_timers.size(), "Handle is out of range: " << handle << ", number of timers: " << instance().m_timers.size());
    instance().m_timers[handle] = TimerMapValue();
  }

  void Timing::reset(std::string const & tag)
  {
    return reset(getHandle(tag));
  }

  void Timing::resetAll() {
    for(auto& timer : instance().m_timers) {
      timer = TimerMapValue();
    }
  }

  std::string Timing::secondsToTimeString(double seconds) {
    
    double secs = fmod(seconds,60);
    int minutes = (long)(seconds/60);
    int hours = (long)(seconds/3600);
    minutes = minutes - (hours*60);
    
    char buffer[256];
#ifdef WIN32
    sprintf_s(buffer,256,"%02d:%02d:%09.6f",hours,minutes,secs);
#else
    snprintf(buffer,256,"%02d:%02d:%09.6f",hours,minutes,secs);
#endif
    return buffer;
  }
  
// 按tag字典序展示次数、总耗时、均值±标准差及最小/最大；无样本只打印次数避免读空统计。
  void Timing::print(std::ostream & out) {
    map_t & tagMap = instance().m_tagMap;
    //list_t & timers = instance().m_timers;
    out << "CGMLI Timing\n";
    out << "-----------\n";
    std::map<std::string, size_t> orderedMap(tagMap.begin(),tagMap.end());
    auto t = orderedMap.begin();
    for( ; t != orderedMap.end(); t++) {
      size_t i = t->second;
      out.width((std::streamsize)instance().m_maxTagLength);
      out.setf(std::ios::left,std::ios::adjustfield);
      out << t->first << "\t";
      out.width(7);

      out.setf(std::ios::right,std::ios::adjustfield);
      out << getNumSamples(i) << "\t";
      if (getNumSamples(i) > 0) {
        out << secondsToTimeString(getTotalSeconds(i)) << "\t";
        double meansec = getMeanSeconds(i);
        double stddev = sqrt(getVarianceSeconds(i));
        out << "(" << secondsToTimeString(meansec) << " +- ";
        out << secondsToTimeString(stddev) << ")\t";

       double minsec = getMinSeconds(i);
       double maxsec = getMaxSeconds(i);

        // The min or max are out of bounds.
        out << "[" << secondsToTimeString(minsec) << "," << secondsToTimeString(maxsec) << "]";
      }
      out << std::endl;
    }
  }
  std::string Timing::print()
  {
    std::stringstream ss;
    print(ss);
    return ss.str();
  }
#endif
} // namespace timing
} // end namespace cgmli
