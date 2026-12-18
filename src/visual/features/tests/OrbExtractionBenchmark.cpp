// Standalone Release replay: identical saved pixels/gravity, separate CPU/CUDA runs.
// Binary output preserves row order and all keypoint/descriptor fields for comparison.
#include <visual/features/OrbFeatureExtractor.hpp>
#include <cameras/PinholeCamera.hpp>
#include <cameras/EquidistantDistortion.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <fstream>
#include <future>
#include <iostream>
#include <iomanip>
#include <stdexcept>

using namespace cgmli;
using namespace cgmli::features;
namespace {
template<class T> void write(std::ofstream& out,const T& value) {
    out.write(reinterpret_cast<const char*>(&value),sizeof(value));
}
struct Input { cv::Mat image,mask; Eigen::Vector3d gravity; };
struct Output { std::vector<cv::KeyPoint> points; cv::Mat rows; OrbExtractionTiming timing; double total; };
}
int main(int argc,char** argv) try {
    if(argc!=10 && argc!=11) throw std::runtime_error("manifest.yml output_prefix features cell cuda single_pass detailed repeats reference_storage");
    cv::setNumThreads(1);
    OrbExtractorOptions options;
    options.maxFeatures=std::stoi(argv[3]);
    const int cellSize=std::stoi(argv[4]); options.cellSize=cellSize?cellSize:48;
#ifdef CGMLI_ORB_LAYERED_GRID_OPTIONS
    if(cellSize) options.cellSizes.clear(); // Zero selects the default octave-dependent grid.
#else
    if(!cellSize) throw std::runtime_error("Layered grids require the current benchmark build");
#endif
    options.useCuda=std::stoi(argv[5])!=0; options.boundaryFast=false;
#ifdef CGMLI_ORB_OPTIMIZATION_OPTIONS
    options.singlePassFast=std::stoi(argv[6])!=0;
    options.detailedTiming=std::stoi(argv[7])!=0;
    if(std::stoi(argv[9])) { options.sparseGeometryReset=false; options.reuseCellCandidates=false; }
#endif
#ifdef CGMLI_ORB_DESCRIPTOR_OPTIONS
    const int flags=argc==11?std::stoi(argv[10]):198;
    options.cudaDescriptorThreads=(flags&256)?256:128;
    if(flags&512) options.cudaEarlyIntegral=false;
    options.reciprocalDescriptorArea=(flags&1024)!=0;
    options.byteDescriptorPacking=(flags&128)!=0;
    options.reuseDescriptorPreparation=(flags&64)!=0;
    options.optimizedSparseSampler=(flags&1)!=0;
    options.reuseDescriptorBuffers=(flags&2)!=0;
    options.compactDescriptorOutput=(flags&4)!=0;
    options.cudaPreparedSampling=(flags&8)!=0;
    if(flags&16) options.batchDescriptorCoordinates=false;
#endif
    const int repeats=std::stoi(argv[8]);
    cv::FileStorage manifest(argv[1],cv::FileStorage::READ);
    if(!manifest.isOpened()) throw std::runtime_error("Cannot read manifest");
    std::vector<std::unique_ptr<OrbFeatureExtractor>> extractors;
    double referenceFocal=0;
    for(const auto& node:manifest["cameras"]) {
        std::vector<double> f,c,d; std::vector<int> size;
        node["focal_length"]>>f; node["principal_point"]>>c;
        node["distortion_coefficients"]>>d; node["image_dimension"]>>size;
        if(!referenceFocal) referenceFocal=f[0]; options.virtualFocalLength=referenceFocal;
        auto camera=std::make_shared<cameras::PinholeCamera<cameras::EquidistantDistortion>>(
            size[0],size[1],f[0],f[1],c[0],c[1],cameras::EquidistantDistortion(d[0],d[1],d[2],d[3]));
        extractors.push_back(std::make_unique<OrbFeatureExtractor>(camera,options));
        extractors.back()->prepareStaticCaches();
        if(options.useCuda && !extractors.back()->cudaReady()) throw std::runtime_error("Requested CUDA unavailable (no silent CPU benchmark)");
    }
    std::vector<std::vector<Input>> groups;
    for(const auto& group:manifest["groups"]) {
        std::vector<Input> inputs;
        for(const auto& frame:group) {
            std::string path,maskPath; std::vector<double> g;
            frame["image"]>>path; frame["mask"]>>maskPath; frame["gravity"]>>g;
            Input in; in.image=cv::imread(path,cv::IMREAD_GRAYSCALE);
            if(in.image.empty()) throw std::runtime_error("Missing replay image: "+path);
            if(!maskPath.empty()) in.mask=cv::imread(maskPath,cv::IMREAD_GRAYSCALE);
            in.gravity=Eigen::Vector3d(g.at(0),g.at(1),g.at(2)); inputs.push_back(in);
        }
        if(inputs.size()!=extractors.size()) throw std::runtime_error("Rig size mismatch");
        groups.push_back(std::move(inputs));
    }
    std::ofstream csv(std::string(argv[2])+".csv"),binary(std::string(argv[2])+".bin",std::ios::binary);
    csv<<std::setprecision(10)<<"repeat,group,camera,points,image_cells,direction_bins,detect_ms,describe_ms,total_ms,extract_wall_ms,fast_ms,fast_raw_scan_ms,fast_nms_scan_ms,fast_fallback_ms,candidate_sort_ms,candidate_filter_ms,geometry_evals,geometry_memo_hits,geometry_expansion_rounds,balance_ms,cuda,gpu_integral_ms,gpu_descriptor_ms,gpu_download_ms,preparation_ms,integral_ms,support_ms,pole_ms,coordinates_ms,sampling_ms,pack_ms,output_ms\n";
    // Warm up on the same replay, with no measured rows. Then preserve state across
    // repeats so stale geometry after masks/gravity/exceptions is observable.
    for(int repeat=-1;repeat<repeats;++repeat) for(size_t group=0;group<groups.size();++group) {
        if(group==1) for(size_t camera=0;camera<extractors.size();++camera) {
            auto& extractor=extractors[camera];
            extractor->clearExtractionDirection();
            bool threw=false;
            try { std::vector<cv::KeyPoint> p; cv::Mat d; extractor->detectAndCompute(groups[group][camera].image,cv::noArray(),p,d); }
            catch(const std::logic_error&) { threw=true; }
            if(!threw) throw std::runtime_error("Missing-gravity guard failed");
        }
        const auto start=std::chrono::steady_clock::now();
        std::vector<std::future<Output>> workers;
        for(size_t camera=0;camera<extractors.size();++camera) workers.push_back(std::async(std::launch::async,[&,camera] {
            auto& extractor=*extractors[camera]; const auto& in=groups[group][camera]; Output out;
            extractor.setExtractionDirection(in.gravity);
#ifdef CGMLI_ORB_DESCRIPTOR_OPTIONS
            if(flags&32) extractor.detect(in.image,out.points,in.mask);
#endif
            const auto begin=std::chrono::steady_clock::now();
            extractor.detectAndCompute(in.image,in.mask,out.points,out.rows
#ifdef CGMLI_ORB_DESCRIPTOR_OPTIONS
                ,(flags&32)!=0
#endif
            );
            out.total=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            out.timing=extractor.lastTiming(); return out;
        }));
        std::vector<Output> outputs; for(auto& worker:workers) outputs.push_back(worker.get());
        const auto wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(repeat<0) continue;
        for(size_t camera=0;camera<outputs.size();++camera) {
            const auto& out=outputs[camera]; const auto& t=out.timing;
            const auto distribution=extractors[camera]->distribution(out.points);
            csv<<repeat<<','<<group<<','<<camera<<','<<out.points.size()<<','<<distribution.occupiedImageCells<<','<<distribution.occupiedDirectionBins
                <<','<<t.detectionMs<<','<<t.descriptorMs<<','<<out.total<<','<<wall<<','<<t.fastMs<<','<<t.fastRawScanMs<<','<<t.fastNmsScanMs<<','<<t.fastFallbackMs
                <<','<<t.candidateSortMs<<','<<t.candidateFilterMs<<','<<t.geometryEvaluations<<','<<t.geometryMemoHits<<','<<t.geometryExpansionRounds<<','<<t.balanceMs<<','<<t.usedCuda<<','<<t.gpuIntegralMs<<','<<t.gpuDescriptorMs<<','<<t.gpuDescriptorsDownloadMs
#ifdef CGMLI_ORB_DESCRIPTOR_OPTIONS
                <<','<<t.descriptorPreparationMs<<','<<t.descriptorIntegralMs<<','<<t.descriptorSupportMs<<','<<t.descriptorPoleMs
                <<','<<t.descriptorCoordinatesMs<<','<<t.descriptorSamplingMs<<','<<t.descriptorPackMs<<','<<t.descriptorOutputMs
#endif
                <<'\n';
            write(binary,int(out.points.size()));
            for(size_t k=0;k<out.points.size();++k) {
                const auto& p=out.points[k]; write(binary,p.pt.x); write(binary,p.pt.y); write(binary,p.size);
                write(binary,p.angle); write(binary,p.response); write(binary,p.octave); write(binary,p.class_id);
                binary.write(reinterpret_cast<const char*>(out.rows.ptr(int(k))),32);
            }
        }
    }
    if(!csv || !binary) throw std::runtime_error("Cannot write replay results");
    std::cout<<"replayed "<<groups.size()<<" groups x "<<repeats<<", "<<extractors.size()<<" cameras\n";
    return 0;
} catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
