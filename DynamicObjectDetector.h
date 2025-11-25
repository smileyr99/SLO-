#pragma once
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <Eigen/Dense>
#include <unordered_map>
#include <vector>
#include <deque>
#include "Param.h"  // 여기에 PointXYZIL이 정의되어 있음

// VTK 시각화 관련 헤더
#include <vtkActor.h>
#include <vtkPolyData.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkLine.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkRenderer.h>
#include <vtkSmartPointer.h>
#include <random>
#include "ColorConfig.h"
#include <omp.h>
#include <unordered_set> 
#include <vtkCellData.h>
#include <vtkPointData.h>
#include <vtkVertex.h>
#include <vtkVertexGlyphFilter.h>
#include <set>
#include <map>


// LabelGroup 구조체 정의
struct LabelGroup {
    std::vector<PointXYZIL> points;
    Eigen::Vector3f centroid;
    uint32_t label;
    size_t voxel_index;
    
    void updateCentroid();
    bool operator<(const LabelGroup& other) const;
};

// Voxel 구조체 정의
struct Voxel {
    std::unordered_map<uint32_t, LabelGroup> label_groups;
    Eigen::Vector3i index;
    
    void addPoint(const PointXYZIL& point);
    void updateCentroids();
};

// DynamicObjectDetector 클래스 정의
class DynamicObjectDetector {
public:
    using SortedLabelGroups = std::vector<LabelGroup>;
    using VoxelMap = std::unordered_map<size_t, Voxel>;

    // 프레임 정보를 저장하는 구조체
    struct FrameInfo {
        VoxelMap map;
        Eigen::Matrix4f pose;
    };

    struct Params {
        float voxel_size;
        float dynamic_threshold;
        int history_frames;
        int min_points_per_label;
            
        Params() 
            : voxel_size(3.0f)    
            , dynamic_threshold(0.3f)  
            , history_frames(5)
            , min_points_per_label(10)
        {}
    };

    DynamicObjectDetector(const Params& params = Params()) : params_(params) {}

    // 기본 인터페이스
    void processFrame(const pcl::PointCloud<PointXYZIL>::Ptr& cloud,
                      const Eigen::Matrix4f& pose,
                      const Eigen::Matrix4f& transform_to_map = Eigen::Matrix4f::Identity());
    void visualizeVoxelGroups(vtkRenderer* renderer);
    const std::vector<uint32_t>& getDynamicLabels() const { return dynamic_labels_; }
    SortedLabelGroups getSortedLabelGroups(const VoxelMap& voxel_map);
    bool isLabelDynamic(uint32_t label) const;
    void printDynamicLabels() const;
    
    // 필터링 함수
    pcl::PointCloud<PointXYZIL>::Ptr filterDynamicPoints(const pcl::PointCloud<PointXYZIL>::Ptr& cloud);


    void clearDynamicLabels();
    void clearFrameHistory();
    void setDetectionMode(bool enable_history_based);

private:
    Params params_;
    std::deque<FrameInfo> frame_history_;  // 프레임 히스토리 (맵과 포즈 정보)
    std::vector<uint32_t> dynamic_labels_;
    std::set<uint32_t> ground_plane_labels_;  // 바닥 평면 라벨 집합

    std::map<uint32_t, int> dynamic_consecutive_count_;  

    std::set<std::pair<size_t, uint32_t>> dynamic_voxel_labels_;
    

    // 내부 함수들
    size_t computeVoxelIndex(const Eigen::Vector3i& grid_index) const;
    VoxelMap createVoxelMap(const pcl::PointCloud<PointXYZIL>::Ptr& cloud);
    void detectDynamicObjects(const VoxelMap& current_map, 
                              const Eigen::Matrix4f& transform_current_to_map);
    bool isPointInRange(const PointXYZIL& point) const;
    
    // 바닥 평면 감지 함수
    void detectGroundPlane(const pcl::PointCloud<PointXYZIL>::Ptr& cloud);
};