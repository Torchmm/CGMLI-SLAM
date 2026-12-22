# 中文阅读导航：跨平台 CMake 构建入口。
# cgmli_core 汇集当前生产实现；离线程序另加读取器，ROS 2 目标由 CGMLI_BUILD_ROS2 控制。
# CUDA 开关同时影响 ORB、视觉后端及 LiDAR 的设备实现，不代表每条运行路径都会用 GPU。
# Windows 现有 Visual Studio 工程也是实际入口，阅读时不要把 CMake 默认开关当作运行配置。
cmake_minimum_required(VERSION 3.18)
project(cgmli_slam VERSION 0.1.0 LANGUAGES CXX)

option(CGMLI_BUILD_ROS2 "Build the ROS 2 VIO node with ament" ON)
option(CGMLI_ENABLE_CUDA "Build the CUDA ORB and backend paths" OFF)
option(CGMLI_BUILD_LIDAR_CUDA_REFERENCE_TESTS "Compare LiDAR CUDA against the CPU reference" OFF)
option(CGMLI_BUILD_ORB_BENCHMARK "Build the saved-input ORB equivalence/performance replay" OFF)
set(CGMLI_LOCAL_SLAMVIZ "${CMAKE_CURRENT_SOURCE_DIR}/../visualization/slam_windows/build-bundled/install-check")
set(CGMLI_SLAMVIZ_DEFAULT OFF)
if(WIN32 AND EXISTS "${CGMLI_LOCAL_SLAMVIZ}/lib/cmake/SlamViz/SlamVizConfig.cmake")
    set(CGMLI_SLAMVIZ_DEFAULT ON)
endif()
option(CGMLI_ENABLE_SLAMVIZ "Enable the SlamViz desktop output in the offline player" ${CGMLI_SLAMVIZ_DEFAULT})

if(CGMLI_BUILD_ROS2)
    find_package(ament_cmake REQUIRED)
    find_package(rclcpp REQUIRED)
    find_package(builtin_interfaces REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package(nav_msgs REQUIRED)
    find_package(visualization_msgs REQUIRED)
    find_package(cv_bridge REQUIRED)
endif()

find_package(Threads REQUIRED)
find_package(Boost REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV 4 REQUIRED COMPONENTS core calib3d features2d imgproc imgcodecs)
find_package(Ceres 2.2 REQUIRED)
find_package(glog CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(PoseLib CONFIG REQUIRED)
find_path(DBoW2_INCLUDE_DIR NAMES DBoW2/DBoW2.h REQUIRED)
find_library(DBoW2_LIBRARY NAMES DBoW2 dbow2 REQUIRED)

add_library(cgmli_core STATIC
    src/backend/BackendFactors.cpp
    src/backend/BackendOptimizer.cpp
    src/backend/MixedSchur.cpp
    src/backend/BackendTypes.cpp
    src/backend/FixedLagBackend.cpp
    src/backend/FrameStore.cpp
    src/backend/GlobalSlamGraph.cpp
    src/backend/LandmarkReanchoring.cpp
    src/backend/LandmarkStore.cpp
    src/backend/LeftSE3Manifold.cpp
    src/backend/MarginalizationPrior.cpp
    src/backend/Marginalizer.cpp
    src/backend/ProjectBackendAdapter.cpp
    src/backend/SlidingWindowData.cpp
    src/backend/SlidingWindowManager.cpp
    src/backend/ViSlamBackend.cpp
    src/backend/VisualBatchAudit.cpp
    src/backend/WindowVisualFactor.cpp
    src/cameras/CameraBase.cpp
    src/cameras/NCameraSystem.cpp
    src/common/ViInterface.cpp
    src/common/ViParametersReader.cpp
    src/factor/BodyImuFactor.cpp
    src/factor/ErrorInterface.cpp
    src/factor/ImuError.cpp
    src/factor/PoseLocalParameterization.cpp
    src/frontend/Frontend.cpp
    src/frontend/FrontendAssociation.cpp
    src/frontend/FrontendPoseAdapter.cpp
    src/frontend/OrbFrontendFeatures.cpp
    src/frontend/stereo_triangulation.cpp
    src/lidar/LidarFrontend.cpp
    src/lidar/Deskew.cpp
    src/lidar/LocalMap.cpp
    src/lidar/PointPlaneFactor.cpp
    src/lidar/HierarchicalHashMap.cpp
    src/lidar/PointCloud.cpp
    src/pipeline/StateOutput.cpp
    src/pipeline/ThreadedSlam.cpp
    src/utils/Duration.cpp
    src/utils/Time.cpp
    src/utils/Timer.cpp
    src/visual/features/OrbFeatureExtractor.cpp
    src/visual/features/OrbFrameAdapter.cpp
    src/visual/features/OrbMatcher.cpp
    src/visual/pose_solver/AbsolutePoseSolver.cpp
    src/visual/pose_solver/PoseSolverTypes.cpp
    src/visual/pose_solver/RelativePoseSolver.cpp
    src/visual/pose_solver/RotationPoseSolver.cpp
    src/visualization/ViVisualizer.cpp)
target_compile_features(cgmli_core PUBLIC cxx_std_17)
target_compile_definitions(cgmli_core PUBLIC GLOG_NO_ABBREVIATED_SEVERITIES)
target_include_directories(cgmli_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" ${OpenCV_INCLUDE_DIRS}
    PRIVATE ${DBoW2_INCLUDE_DIR})
target_link_libraries(cgmli_core PUBLIC Eigen3::Eigen Ceres::ceres glog::glog PoseLib::PoseLib
    Boost::boost Threads::Threads ${OpenCV_LIBS} PRIVATE "${DBoW2_LIBRARY}")

if(MSVC)
    target_compile_definitions(cgmli_core PUBLIC NOMINMAX _USE_MATH_DEFINES)
endif()

if(CGMLI_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(cgmli_core PRIVATE src/backend/VisualCudaBatch.cu
        src/visual/features/OrbCuda.cu src/visual/features/OrbMatchCuda.cu src/lidar/CudaHashMap.cu)
    set_target_properties(cgmli_core PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_compile_definitions(cgmli_core PUBLIC CGMLI_ENABLE_CUDA_ORB)
    target_compile_options(cgmli_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    # CUDA 的主机预处理也必须按 UTF-8 读取中文注释，不能只给普通 C++ 配置编码。
    if(MSVC)
        target_compile_options(cgmli_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
    target_link_libraries(cgmli_core PRIVATE CUDA::cudart CUDA::cusolver CUDA::cublas)
endif()

add_executable(cgmli_offline src/app/offline_main.cpp src/app/CsvOffline.cpp
    src/offline/HiltiBinReader.cpp src/offline/HiltiDatasetReader.cpp)
target_link_libraries(cgmli_offline PRIVATE cgmli_core)
if(CGMLI_BUILD_ORB_BENCHMARK)
    add_executable(cgmli_orb_benchmark src/visual/features/tests/OrbExtractionBenchmark.cpp)
    target_compile_definitions(cgmli_orb_benchmark PRIVATE CGMLI_ORB_OPTIMIZATION_OPTIONS CGMLI_ORB_LAYERED_GRID_OPTIONS CGMLI_ORB_DESCRIPTOR_OPTIONS)
    target_link_libraries(cgmli_orb_benchmark PRIVATE cgmli_core)
endif()
if(glog_VERSION VERSION_GREATER_EQUAL "0.6")
    target_compile_definitions(cgmli_offline PRIVATE CGMLI_GLOG_MESSAGE_TIME)
endif()
if(TARGET yaml-cpp::yaml-cpp)
    set(CGMLI_YAML_TARGET yaml-cpp::yaml-cpp)
else()
    set(CGMLI_YAML_TARGET yaml-cpp)
endif()
target_link_libraries(cgmli_offline PRIVATE ${CGMLI_YAML_TARGET})
if(CGMLI_ENABLE_SLAMVIZ)
    find_package(SlamViz 0.2 CONFIG REQUIRED HINTS "${CGMLI_LOCAL_SLAMVIZ}")
    target_sources(cgmli_offline PRIVATE src/visualization/SlamVizVisualizationOutput.cpp)
    target_compile_definitions(cgmli_offline PRIVATE CGMLI_ENABLE_SLAMVIZ)
    target_link_libraries(cgmli_offline PRIVATE SlamViz::slamviz)
    if(WIN32)
        add_custom_command(TARGET cgmli_offline POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:SlamViz::slamviz>" "$<TARGET_FILE_DIR:cgmli_offline>")
        if(CGMLI_BUILD_ROS2)
            install(FILES "$<TARGET_FILE:SlamViz::slamviz>" DESTINATION lib/${PROJECT_NAME})
        else()
            install(FILES "$<TARGET_FILE:SlamViz::slamviz>" DESTINATION bin)
        endif()
    endif()
endif()
if(MINGW)
    target_link_options(cgmli_offline PRIVATE -municode)
endif()

include(CTest)
if(CGMLI_BUILD_LIDAR_CUDA_REFERENCE_TESTS AND NOT CGMLI_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()
if(BUILD_TESTING)
    add_executable(cgmli_mixed_schur_test src/backend/tests/MixedSchurTest.cpp)
    target_link_libraries(cgmli_mixed_schur_test PRIVATE cgmli_core)
    add_test(NAME cgmli_mixed_schur COMMAND cgmli_mixed_schur_test)
    if(CGMLI_ENABLE_CUDA)
        add_executable(cgmli_schur_gradient_test src/backend/tests/SchurGradientTest.cpp)
        target_link_libraries(cgmli_schur_gradient_test PRIVATE cgmli_core CUDA::cudart)
        add_test(NAME cgmli_schur_gradient COMMAND cgmli_schur_gradient_test)
        set_tests_properties(cgmli_schur_gradient PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(cgmli_selected_restoration_test src/backend/tests/SelectedRestorationTest.cpp
        src/backend/tests/ManagedWindowRegression.cpp src/frontend/tests/FrontendBackendRegression.cpp
        src/frontend/tests/FrontendPoseRegression.cpp
        src/pipeline/tests/NativeSlamRegression.cpp)
    target_compile_definitions(cgmli_selected_restoration_test PRIVATE CGMLI_EMBED_MODULE_TESTS)
    target_link_libraries(cgmli_selected_restoration_test PRIVATE cgmli_core)
    add_test(NAME cgmli_selected_restoration COMMAND cgmli_selected_restoration_test selected)
    add_executable(cgmli_imu_stationarity_test src/backend/tests/ImuStationarityTest.cpp)
    target_link_libraries(cgmli_imu_stationarity_test PRIVATE cgmli_core)
    add_test(NAME cgmli_imu_stationarity COMMAND cgmli_imu_stationarity_test)
    add_executable(cgmli_native_pipeline_test src/pipeline/tests/NativeSlamRegression.cpp)
    target_link_libraries(cgmli_native_pipeline_test PRIVATE cgmli_core)
    add_test(NAME cgmli_native_pipeline COMMAND cgmli_native_pipeline_test)
    add_executable(cgmli_gravity_direction_test src/backend/tests/GravityDirectionTest.cpp)
    target_link_libraries(cgmli_gravity_direction_test PRIVATE cgmli_core)
    add_test(NAME cgmli_gravity_direction COMMAND cgmli_gravity_direction_test)
    add_executable(cgmli_image_synchronizer_test src/ros2/tests/ImageSynchronizerTest.cpp)
    target_compile_features(cgmli_image_synchronizer_test PRIVATE cxx_std_17)
    add_test(NAME cgmli_image_synchronizer COMMAND cgmli_image_synchronizer_test)
    add_executable(cgmli_lidar_frontend_test src/lidar/tests/LidarFrontendTest.cpp)
    target_link_libraries(cgmli_lidar_frontend_test PRIVATE cgmli_core)
    add_test(NAME cgmli_lidar_frontend COMMAND cgmli_lidar_frontend_test)
    add_executable(cgmli_hash_voxel_map_test src/lidar/tests/HashVoxelMapTest.cpp)
    target_link_libraries(cgmli_hash_voxel_map_test PRIVATE cgmli_core)
    add_test(NAME cgmli_hash_voxel_map COMMAND cgmli_hash_voxel_map_test)
    if(CGMLI_BUILD_LIDAR_CUDA_REFERENCE_TESTS AND NOT CGMLI_ENABLE_CUDA)
        add_executable(cgmli_lidar_cuda_reference_test src/lidar/tests/LidarFrontendTest.cpp
            src/lidar/Deskew.cpp src/lidar/HierarchicalHashMap.cpp src/lidar/CudaHashMap.cu)
        target_link_libraries(cgmli_lidar_cuda_reference_test PRIVATE cgmli_core CUDA::cudart)
        target_compile_definitions(cgmli_lidar_cuda_reference_test PRIVATE CGMLI_ENABLE_CUDA_ORB)
        add_executable(cgmli_hash_voxel_cuda_reference_test src/lidar/tests/HashVoxelMapTest.cpp
            src/lidar/HierarchicalHashMap.cpp src/lidar/CudaHashMap.cu)
        target_link_libraries(cgmli_hash_voxel_cuda_reference_test PRIVATE cgmli_core CUDA::cudart)
        target_compile_definitions(cgmli_hash_voxel_cuda_reference_test PRIVATE CGMLI_ENABLE_CUDA_ORB)
        foreach(t cgmli_lidar_cuda_reference_test cgmli_hash_voxel_cuda_reference_test)
            set_target_properties(${t} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 61)
            target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        endforeach()
        add_test(NAME cgmli_lidar_cuda_reference COMMAND cgmli_lidar_cuda_reference_test)
        add_test(NAME cgmli_hash_voxel_cuda_reference COMMAND cgmli_hash_voxel_cuda_reference_test)
    endif()
    add_executable(cgmli_hilti_reader_test src/offline/tests/HiltiOfflineRegression.cpp
        src/offline/HiltiBinReader.cpp src/offline/HiltiDatasetReader.cpp)
    target_link_libraries(cgmli_hilti_reader_test PRIVATE cgmli_core ${CGMLI_YAML_TARGET})
    if(MSVC)
        target_compile_options(cgmli_hilti_reader_test PRIVATE /utf-8)
    endif()
    add_test(NAME cgmli_hilti_reader COMMAND cgmli_hilti_reader_test)
endif()

if(CGMLI_BUILD_ROS2)
    add_executable(cgmli_slam_node src/ros2/SlamNode.cpp src/ros2/RosVisualizationOutput.cpp)
    ament_target_dependencies(cgmli_slam_node PUBLIC rclcpp builtin_interfaces sensor_msgs nav_msgs visualization_msgs cv_bridge)
    target_link_libraries(cgmli_slam_node PRIVATE cgmli_core)
    install(TARGETS cgmli_slam_node cgmli_offline DESTINATION lib/${PROJECT_NAME})
    install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
    ament_package()
else()
    install(TARGETS cgmli_offline RUNTIME DESTINATION bin)
endif()
