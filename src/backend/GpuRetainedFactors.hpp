/*
 * 中文阅读导引：GpuRetainedFactors.hpp
 * 设备端保留变量和冻结因子的轻量布局：预积分量、偏置参考、白化矩阵及先验块列索引。
 * 这些结构是一次求解的数值快照，不拥有后端图或测量生命周期；offset 指参数数组，column/width 指局部正规方程。
 */
#pragma once

#include <vector>

namespace cgmli::backend::detail {

struct FrozenImuData {
    double duration=0,gravity=0;
    double sensorPosition[3]{},sensorQuaternion[4]{},gyros[6]{};
    double deltaQuaternion[4]{},deltaVelocity[3]{},deltaPosition[3]{},referenceBias[6]{};
    double rotationGyro[9]{},velocityGyro[9]{},positionGyro[9]{},velocityAccel[9]{},positionAccel[9]{};
    double whitening[225]{};
};

enum class GpuChart { Euclidean, LeftSE3, RotationOnly };
struct GpuRetainedBlock {
    int offset=0, column=0, width=0, size=0;
    GpuChart chart=GpuChart::Euclidean;
};
struct GpuVariable {
    GpuRetainedBlock state;
    int lift=0;
};
struct GpuImuFactor {
    GpuRetainedBlock blocks[4];
    FrozenImuData imu;
    int firstRow=0;
};
struct GpuPriorBlock {
    GpuRetainedBlock state;
    int reference=0,chartOffset=0,tangentSize=0;
};
struct GpuPriorFactor {
    int firstBlock=0,blockCount=0,firstRow=0,rows=0,columns=0;
    int matrix=0,residual=0,chartOffset=0;
};
// Fixed calibration/gravity point-to-plane rows. normal includes whitening,
// point subtracts the reference bias, constant includes deskew gravity.
struct GpuPlane {
    double normal[3],point[3],bias[18],dt,constant,huber;
};
struct GpuPlaneTile {
    int pose,speed,poseColumn,speedColumn,first,count;
};
struct GpuRetainedFactors {
    std::vector<GpuPlane> planes;
    std::vector<GpuPlaneTile> tiles;
    int clockColumn=-1;
    std::vector<GpuImuFactor> imu;
    std::vector<GpuPriorFactor> priors;
    std::vector<GpuPriorBlock> priorBlocks;
    std::vector<double> priorData; ///< References, square-root matrices (row-major), and residuals.
    int rows=0,chartSize=0;
};

}
