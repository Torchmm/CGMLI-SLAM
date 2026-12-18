/*
 * 中文阅读导引：
 * 默认稀疏盒滤波描述后端：把 512 个端点在编译期去重为 375 个位置，用积分图计算变形后位置的局部均值，再恢复 256 个比较位。
 * 盒半宽用参考高斯方差经 warp 后的对角分量近似，滤波相关/剪切被有意近似；它与高斯整块参考不是同一描述子 profile。
 * 积分图坐标是像素单元边界，中心需加 0.5；分数边界双线性积分对应分段常量像素的精确面积积分。
 * 支持域检查还覆盖重力极点纹理方向探针；任意方向包围圈用于方向尚未求出时的保守筛选。
 */

#pragma once
#include <visual/features/OrbBriefPattern.hpp>
#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>

namespace cgmli {
    namespace features {
        namespace detail {
            struct SparseDescriptorTiming { double coordinatesMs=0,samplingMs=0,packMs=0; };
            struct SparseOrbPattern {
                int points[512][2]{};
                int pairs[256][2]{};
                int count = 0;
            };
            // 编译期给相同 (x,y) 建统一索引；保留每 bit 的有序端点映射，去重不会改变比较方向和 bit 打包顺序。
            constexpr SparseOrbPattern uniqueOrbPattern() {
                SparseOrbPattern result;
                int indices[31][31]{}; // index+1; bounded linear work at compile time.
                for (int bit = 0; bit < 256; ++bit) for (int end = 0; end < 2; ++end) {
                    const int x = kOrbPattern[bit][2 * end], y = kOrbPattern[bit][2 * end + 1];
                    int& entry = indices[y + 15][x + 15];
                    if (entry == 0) {
                        result.points[result.count][0] = x; result.points[result.count][1] = y;
                        entry = ++result.count;
                    }
                    result.pairs[bit][end] = entry - 1;
                }
                return result;
            }
            inline constexpr SparseOrbPattern kSparseOrbPattern = uniqueOrbPattern();
            static_assert(kSparseOrbPattern.count == 375, "OpenCV ORB pattern must contain 375 unique positions");

            // 根据 warp 的两行范数取二维盒宽，最小半宽 0.5 表示至少覆盖一个像素单元，避免压缩变形退化为点采样。
            inline Eigen::Vector2d sparseBoxHalfSize(const Eigen::Matrix2d& warp) {
                // Uniform-box variance h^2/3 matches the diagonal of sigma_ref^2 W W^T,
                // sigma_ref=2. Correlation/shear of the filter itself is intentionally approximated.
                return Eigen::Vector2d(std::max(0.5, 3.4641016151377546 * warp.row(0).norm()),
                    std::max(0.5, 3.4641016151377546 * warp.row(1).norm()));
            }
            // 在计算任何整数索引前检查有限坐标与整块支持边界；无效积分为零才接受，掩膜中间的洞也会被拒绝。
            inline bool sparseSupportValid(const cv::Size& size, const cv::Mat& invalidIntegral,
                const Eigen::Vector2d& centre, const Eigen::Matrix2d& warp, bool anyRotation = false,const Eigen::Vector2d* preparedHalf=nullptr) {
                if (!warp.allFinite() || !centre.allFinite() || invalidIntegral.type() != CV_64FC1 ||
                    invalidIntegral.cols != size.width + 1 || invalidIntegral.rows != size.height + 1) return false;
                const Eigen::Vector2d half = preparedHalf?*preparedHalf:sparseBoxHalfSize(warp);
                Eigen::Vector2d extent;
                // Full reference 31x31 enclosure, including texture orientation probes.
                for (int axis = 0; axis < 2; ++axis)
                    extent[axis] = (anyRotation ? 21.213203435596427 * warp.row(axis).norm()
                        : 15 * warp.row(axis).cwiseAbs().sum()) + half[axis];
                const Eigen::Vector2d lower = centre + Eigen::Vector2d::Constant(0.5) - extent;
                const Eigen::Vector2d upper = centre + Eigen::Vector2d::Constant(0.5) + extent;
                if (!lower.allFinite() || !upper.allFinite() || lower.x() < 0 || lower.y() < 0 ||
                    upper.x() > size.width || upper.y() > size.height) return false;
                const int left = static_cast<int>(std::floor(lower.x())), top = static_cast<int>(std::floor(lower.y()));
                const int right = static_cast<int>(std::ceil(upper.x())), bottom = static_cast<int>(std::ceil(upper.y()));
                return invalidIntegral.at<double>(bottom, right) - invalidIntegral.at<double>(top, right) -
                    invalidIntegral.at<double>(bottom, left) + invalidIntegral.at<double>(top, left) == 0;
            }
            inline double fractionalIntegral(const cv::Mat& integral, double x, double y) {
                // Coordinates are pixel-cell boundaries. Bilinear interpolation of the prefix
                // table exactly integrates the piecewise-constant pixel image at fractional boundaries.
                const int ix = std::min(static_cast<int>(std::floor(x)), integral.cols - 2);
                const int iy = std::min(static_cast<int>(std::floor(y)), integral.rows - 2);
                const double dx = x - ix, dy = y - iy;
                const double* a = integral.ptr<double>(iy), * b = integral.ptr<double>(iy + 1);
                return (1 - dy) * ((1 - dx) * a[ix] + dx * a[ix + 1]) +
                    dy * ((1 - dx) * b[ix] + dx * b[ix + 1]);
            }
            template<class Pixel,bool Reciprocal=false> class BasicSparseBoxSampler {
            public:
                BasicSparseBoxSampler(const cv::Mat& integral,const Eigen::Vector2d& half,bool optimized=false)
                    : integral_(integral),half_(half),area_(4*half.x()*half.y()),inverseArea_(Reciprocal && area_>0?1/area_:0),
                      optimized_(optimized),base_(integral.data),stride_(integral.step),maxX_(integral.cols-2),maxY_(integral.rows-2),
                      valid_(integral.type()==cv::traits::Type<Pixel>::value && integral.cols>=2 && integral.rows>=2
                          && half.allFinite() && half.minCoeff()>=0.5) {}
                bool valid() const { return valid_; }
                // 由四个分数前缀查询作矩形面积差，除以盒面积得到均值。
                // 支持同时覆盖上下边界和右下端点，使用 cols-2/rows-2 限制双线性索引基点。
                bool sample(const Eigen::Vector2d& pixel,float& value) const {
                    return optimized_?sampleOptimized(pixel,value):sampleReference(pixel,value);
                }
                bool sampleOptimized(const Eigen::Vector2d& pixel,float& value) const {
                    if(!valid_ || !pixel.allFinite()) return false;
                    const double x0=pixel.x()+0.5-half_.x(),x1=pixel.x()+0.5+half_.x();
                    const double y0=pixel.y()+0.5-half_.y(),y1=pixel.y()+0.5+half_.y();
                    if(x0<0 || y0<0 || x1>maxX_+1 || y1>maxY_+1) return false;
                    const int ix0=std::min(int(std::floor(x0)),maxX_),ix1=std::min(int(std::floor(x1)),maxX_);
                    const int iy0=std::min(int(std::floor(y0)),maxY_),iy1=std::min(int(std::floor(y1)),maxY_);
                    const double dx0=x0-ix0,dx1=x1-ix1,dy0=y0-iy0,dy1=y1-iy1;
                    const double cx0=1-dx0,cx1=1-dx1,cy0=1-dy0,cy1=1-dy1;
                    const auto* a=reinterpret_cast<const Pixel*>(base_+size_t(iy0)*stride_);
                    const auto* b=reinterpret_cast<const Pixel*>(base_+size_t(iy0+1)*stride_);
                    const auto* c=reinterpret_cast<const Pixel*>(base_+size_t(iy1)*stride_);
                    const auto* d=reinterpret_cast<const Pixel*>(base_+size_t(iy1+1)*stride_);
                    const double sum=(cy1*(cx1*c[ix1]+dx1*c[ix1+1])+dy1*(cx1*d[ix1]+dx1*d[ix1+1]))
                        -(cy1*(cx0*c[ix0]+dx0*c[ix0+1])+dy1*(cx0*d[ix0]+dx0*d[ix0+1]))
                        -(cy0*(cx1*a[ix1]+dx1*a[ix1+1])+dy0*(cx1*b[ix1]+dx1*b[ix1+1]))
                        +(cy0*(cx0*a[ix0]+dx0*a[ix0+1])+dy0*(cx0*b[ix0]+dx0*b[ix0+1]));
                    value=static_cast<float>(Reciprocal?sum*inverseArea_:sum/area_); return std::isfinite(value);
                }
                bool sampleReference(const Eigen::Vector2d& pixel,float& value) const {
                    if(!valid_ || !pixel.allFinite()) return false;
                    const double x0=pixel.x()+0.5-half_.x(),x1=pixel.x()+0.5+half_.x();
                    const double y0=pixel.y()+0.5-half_.y(),y1=pixel.y()+0.5+half_.y();
                    if(x0<0 || y0<0 || x1>integral_.cols-1 || y1>integral_.rows-1) return false;
                    // Four boundaries, not eight repeated floor operations for
                    // four corners. Preserve the reference interpolation/sum order.
                    const int ix0=std::min(int(std::floor(x0)),integral_.cols-2);
                    const int ix1=std::min(int(std::floor(x1)),integral_.cols-2);
                    const int iy0=std::min(int(std::floor(y0)),integral_.rows-2);
                    const int iy1=std::min(int(std::floor(y1)),integral_.rows-2);
                    const double dx0=x0-ix0,dx1=x1-ix1,dy0=y0-iy0,dy1=y1-iy1;
                    const auto query=[](const Pixel* a,const Pixel* b,int x,double dx,double dy) {
                        return (1-dy)*((1-dx)*a[x]+dx*a[x+1])+dy*((1-dx)*b[x]+dx*b[x+1]);
                    };
                    const Pixel* top0=integral_.ptr<Pixel>(iy0); const Pixel* bottom0=integral_.ptr<Pixel>(iy0+1);
                    const Pixel* top1=integral_.ptr<Pixel>(iy1); const Pixel* bottom1=integral_.ptr<Pixel>(iy1+1);
                    const double sum=query(top1,bottom1,ix1,dx1,dy1)-query(top1,bottom1,ix0,dx0,dy1)
                        -query(top0,bottom0,ix1,dx1,dy0)+query(top0,bottom0,ix0,dx0,dy0);
                    value=static_cast<float>(Reciprocal?sum*inverseArea_:sum/area_); return std::isfinite(value);
                }
            private:
                const cv::Mat& integral_;
                Eigen::Vector2d half_;
                double area_,inverseArea_;
                bool optimized_;
                const uchar* base_;
                size_t stride_;
                int maxX_,maxY_;
                bool valid_;
            };
            using SparseBoxSampler=BasicSparseBoxSampler<double>; // Independent double reference remains available.
            inline bool sparseBoxIntensity(const cv::Mat& integral, const Eigen::Vector2d& pixel,
                const Eigen::Vector2d& half, float& value) {
                if(integral.type()==CV_32SC1) return BasicSparseBoxSampler<int>(integral,half).sample(pixel,value);
                return SparseBoxSampler(integral,half).sample(pixel,value);
            }
            // 重力极点使用参考圆盘上 29 个固定探针估计一阶灰度矩；若纹理矩相对总灰度太小则拒绝不稳定方向。
            template<class Pixel,bool Reciprocal=false> inline bool sparseTextureOrientationTyped(const cv::Mat& integral, const Eigen::Vector2d& centre,
                const Eigen::Matrix2d& warp, double& angleDegrees,bool optimized=false,const Eigen::Vector2d* preparedHalf=nullptr) {
                const Eigen::Vector2d half = preparedHalf?*preparedHalf:sparseBoxHalfSize(warp);
                const BasicSparseBoxSampler<Pixel,Reciprocal> sampler(integral,half,optimized); if(!sampler.valid()) return false;
                double mx = 0, my = 0, mass = 0;
                // 29 fixed probes in a reference-plane disk; no dense pole tile either.
                for (int y = -3; y <= 3; ++y) for (int x = -3; x <= 3; ++x) {
                    if (x * x + y * y > 9) continue;
                    float intensity;
                    if (!sampler.sample(centre + warp * Eigen::Vector2d(4 * x, 4 * y), intensity)) return false;
                    mx += x * intensity; my += y * intensity; mass += std::abs(intensity);
                }
                if (std::hypot(mx, my) <= 1e-6 * std::max(1.0, 3 * mass)) return false;
                angleDegrees = std::atan2(my, mx) * 180.0 / 3.14159265358979323846;
                return true;
            }
            inline bool sparseTextureOrientation(const cv::Mat& integral,const Eigen::Vector2d& centre,
                const Eigen::Matrix2d& warp,double& angleDegrees,bool optimized=false,const Eigen::Vector2d* preparedHalf=nullptr,bool reciprocal=false) {
                if(reciprocal) return integral.type()==CV_32SC1?sparseTextureOrientationTyped<int,true>(integral,centre,warp,angleDegrees,optimized,preparedHalf)
                    :sparseTextureOrientationTyped<double,true>(integral,centre,warp,angleDegrees,optimized,preparedHalf);
                return integral.type()==CV_32SC1?sparseTextureOrientationTyped<int>(integral,centre,warp,angleDegrees,optimized,preparedHalf)
                    :sparseTextureOrientationTyped<double>(integral,centre,warp,angleDegrees,optimized,preparedHalf);
            }
            // 把 375 个参考点经同一 warp+centre 映到层图像，批矩阵或逐点两路径共享采样与比较语义。
            // 先全部采样成功再清零 bits 并按表打包，任一支持失败则整体返回 false。
            template<class Pixel,bool Reciprocal=false> inline bool sparseOrbDescriptorTyped(const cv::Mat& integral, const Eigen::Vector2d& centre,
                const Eigen::Matrix2d& warp, std::array<uchar, 32>& bits,bool batchCoordinates=true,bool optimized=false,const Eigen::Vector2d* preparedHalf=nullptr,SparseDescriptorTiming* timing=nullptr,bool bytePacking=false) {
                const Eigen::Vector2d half = preparedHalf?*preparedHalf:sparseBoxHalfSize(warp);
                const BasicSparseBoxSampler<Pixel,Reciprocal> sampler(integral,half,optimized); if(!sampler.valid()) return false;
                std::array<float, kSparseOrbPattern.count> values{};
                using Coordinates=Eigen::Matrix<double,2,kSparseOrbPattern.count>;
                static const Coordinates pattern=[]() {
                    Coordinates p;
                    for(int i=0;i<kSparseOrbPattern.count;++i) {
                        p(0,i)=kSparseOrbPattern.points[i][0]; p(1,i)=kSparseOrbPattern.points[i][1];
                    }
                    return p;
                }();
                const auto tick=[&] { return timing?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{}; };
                const auto elapsed=[](auto start) { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(); };
                const auto coordinateStart=tick();
                Coordinates pixels;
                if(batchCoordinates) { pixels.noalias()=warp*pattern; pixels.colwise()+=centre; }
                if(timing) timing->coordinatesMs+=elapsed(coordinateStart);
                const auto sampleStart=tick();
                const auto collect=[&](auto&& lookup) {
                    for(int i=0;i<kSparseOrbPattern.count;++i) {
                        const Eigen::Vector2d pixel=batchCoordinates?Eigen::Vector2d(pixels.col(i)):
                            Eigen::Vector2d(centre+warp*Eigen::Vector2d(kSparseOrbPattern.points[i][0],kSparseOrbPattern.points[i][1]));
                        if(!lookup(pixel,values[i])) return false;
                    }
                    return true;
                };
                // Choose once per descriptor, not once for each of its 375 samples.
                const bool sampled=optimized?collect([&](const auto& p,float& v) { return sampler.sampleOptimized(p,v); })
                    :collect([&](const auto& p,float& v) { return sampler.sampleReference(p,v); });
                if(!sampled) { if(timing) timing->samplingMs+=elapsed(sampleStart); return false; }
                if(timing) timing->samplingMs+=elapsed(sampleStart);
                const auto packStart=tick();
                if(bytePacking) {
                    for(int byte=0;byte<32;++byte) {
                        unsigned packed=0;
                        for(int b=0;b<8;++b) {
                            const int bit=byte*8+b;
                            packed|=unsigned(values[kSparseOrbPattern.pairs[bit][0]]<values[kSparseOrbPattern.pairs[bit][1]])<<b;
                        }
                        bits[byte]=static_cast<uchar>(packed);
                    }
                } else {
                bits.fill(0);
                for (int bit = 0; bit < 256; ++bit)
                    if (values[kSparseOrbPattern.pairs[bit][0]] < values[kSparseOrbPattern.pairs[bit][1]])
                        bits[bit / 8] |= static_cast<uchar>(1u << (bit % 8));
                }
                if(timing) timing->packMs+=elapsed(packStart);
                return true;
            }
            inline bool sparseOrbDescriptor(const cv::Mat& integral,const Eigen::Vector2d& centre,
                const Eigen::Matrix2d& warp,std::array<uchar,32>& bits,bool batchCoordinates=true,bool optimized=false,const Eigen::Vector2d* preparedHalf=nullptr,SparseDescriptorTiming* timing=nullptr,bool bytePacking=false,bool reciprocal=false) {
                if(reciprocal) return integral.type()==CV_32SC1?sparseOrbDescriptorTyped<int,true>(integral,centre,warp,bits,batchCoordinates,optimized,preparedHalf,timing,bytePacking)
                    :sparseOrbDescriptorTyped<double,true>(integral,centre,warp,bits,batchCoordinates,optimized,preparedHalf,timing,bytePacking);
                // Dispatch once per feature, not once per sampling location. Int32
                // prefix sums are exact; interpolation still uses double arithmetic.
                return integral.type()==CV_32SC1?sparseOrbDescriptorTyped<int>(integral,centre,warp,bits,batchCoordinates,optimized,preparedHalf,timing,bytePacking)
                    :sparseOrbDescriptorTyped<double>(integral,centre,warp,bits,batchCoordinates,optimized,preparedHalf,timing,bytePacking);
            }
        }
    }
}
