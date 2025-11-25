#pragma once
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>
#include <Eigen/Dense>
#include <map>
#include <vector>
#include <unordered_map>
#include <memory>
#include <deque>
#include <set>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include "Param.h"

// 공간 인덱싱을 위한 구조체
struct SpatialIndex {
    int64_t x, y, z;
    
    bool operator==(const SpatialIndex& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
    
    bool operator<(const SpatialIndex& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

// 해시 함수 정의
namespace std {
    template<>
    struct hash<SpatialIndex> {
        size_t operator()(const SpatialIndex& idx) const {
            return ((hash<int64_t>()(idx.x) 
                 ^ (hash<int64_t>()(idx.y) << 1)) >> 1) 
                 ^ (hash<int64_t>()(idx.z) << 1);
        }
    };
}

class LocalMap {
public:
    struct MapRegion {
        // 프레임 ID별 포인트 클라우드 저장
        std::map<size_t, std::map<uint32_t, pcl::PointCloud<PointXYZIL>::Ptr>> frame_corner_clouds;
        std::map<size_t, std::map<uint32_t, pcl::PointCloud<PointXYZIL>::Ptr>> frame_surface_clouds;
        
        // 기존 코드와의 호환성을 위한 병합된 클라우드 (모든 프레임의 포인트)
        std::map<uint32_t, pcl::PointCloud<PointXYZIL>::Ptr> corner_clouds;
        std::map<uint32_t, pcl::PointCloud<PointXYZIL>::Ptr> surface_clouds;
        
        Eigen::Vector3f center;
        float radius;
        bool is_filtered;
        
        MapRegion() : is_filtered(false) {}
    };

    struct CachedMap {
        pcl::PointCloud<PointXYZIL>::Ptr corners;
        pcl::PointCloud<PointXYZIL>::Ptr surfaces;
        Eigen::Vector3f position;
        float radius;
        bool valid;
        
        CachedMap() : corners(new pcl::PointCloud<PointXYZIL>),
                      surfaces(new pcl::PointCloud<PointXYZIL>),
                      valid(false) {}
    };

    // 생성자
    LocalMap(float voxel_size = 0.2f, size_t max_frames = 5) 
        : region_size_(20.0f)  // 고정값
        , voxel_size_(voxel_size)
        , max_frames_(max_frames)
        , cache_threshold_(region_size_ * 0.1f) 
        , visualization_enabled_(false)
        , next_frame_id_(0) {}

    // 소멸자
    ~LocalMap() {
        disableVisualization();
    }

    // 기본 LocalMap 기능
    void addPointCloud(
        const pcl::PointCloud<PointXYZIL>::Ptr& corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
        const Eigen::Matrix4f& pose);

    std::pair<pcl::PointCloud<PointXYZIL>::Ptr, pcl::PointCloud<PointXYZIL>::Ptr>
    getLocalMap(const Eigen::Vector3f& position, float radius);

    void setMaxFrames(size_t max_frames) {
        max_frames_ = max_frames;
    }

    // 시각화 기능
    void enableVisualization(bool enable = true);
    void disableVisualization();
    void updateVisualization();
    void setVisualizationRefreshRate(int fps = 10);
    
    // 시각화 설정
    struct VisualizationSettings {
        bool show_grid = true;
        bool show_labels = true;
        bool show_frame_numbers = true;
        bool show_statistics = true;
        float point_size_corners = 3.0f;
        float point_size_surfaces = 2.0f;
        float grid_opacity = 0.6f;
        
        // 색상 설정 (RGB 0-1 범위)
        struct Color { float r, g, b; };
        Color new_region_color = {0.5f, 0.5f, 1.0f};      // 파란색
        Color active_region_color = {0.5f, 1.0f, 0.5f};   // 초록색
        Color old_region_color = {1.0f, 0.5f, 0.5f};      // 빨간색
        Color corner_color = {1.0f, 0.2f, 0.2f};          // 빨간색
        Color surface_color = {0.2f, 1.0f, 0.2f};         // 초록색
    } viz_settings;

    // 공개 멤버 (시각화에서 접근 필요)
    size_t max_frames_;
    std::deque<std::pair<size_t, SpatialIndex>> frame_queue_;
    size_t next_frame_id_;
    std::map<size_t, SpatialIndex> frame_to_index_;

    // 통계 정보 가져오기
    struct Statistics {
        size_t active_frames;
        size_t active_regions;
        size_t total_corner_points;
        size_t total_surface_points;
        float region_size;
        float voxel_size;
        double avg_processing_time_ms;
        Eigen::Vector3f last_position;
    };
    
    Statistics getStatistics() const;

private:
    // LocalMap 데이터
    std::unordered_map<SpatialIndex, MapRegion> region_map_;
    float region_size_;
    float voxel_size_;
    float cache_threshold_;
    CachedMap cache_;

    // 시각화 관련 멤버
    pcl::visualization::PCLVisualizer::Ptr viewer_;
    std::atomic<bool> visualization_enabled_;
    std::thread visualization_thread_;
    mutable std::mutex visualization_mutex_;
    int visualization_fps_;
    
    // 성능 측정
    mutable std::mutex stats_mutex_;
    std::vector<double> processing_times_;
    Eigen::Vector3f last_robot_position_;

    // 내부 함수들
    SpatialIndex getIndex(const Eigen::Vector3f& position) {
        return {
            static_cast<int64_t>(floor(position.x() / region_size_)),
            static_cast<int64_t>(floor(position.y() / region_size_)),
            static_cast<int64_t>(floor(position.z() / region_size_))
        };
    }

    void addToRegion(MapRegion& region, 
        const pcl::PointCloud<PointXYZIL>::Ptr& corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
        size_t frame_id);
                    
    void filterRegion(MapRegion& region);
    
    std::pair<pcl::PointCloud<PointXYZIL>::Ptr, pcl::PointCloud<PointXYZIL>::Ptr>
    generateLocalMap(const Eigen::Vector3f& position, float radius);
    
    void manageOldFrames();

    // 시각화 내부 함수들
    void visualizationLoop();
    void visualizeRegionGrid();
    void visualizePointClouds();
    void visualizeStatistics();
    void drawRegionCube(const SpatialIndex& idx, const Eigen::Vector3f& center, 
                       int frame_count, bool is_newest = false);
    void drawGridLines();
    void clearVisualization();
    
    // 색상 및 스타일 관리
    VisualizationSettings::Color getRegionColor(int frame_count, bool is_newest = false);
    std::string generateUniqueId(const std::string& prefix, const SpatialIndex& idx, 
                                int additional_id = 0);
    
};