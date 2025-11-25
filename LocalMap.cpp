#define PCL_NO_PRECOMPILE
#include "LocalMap.h"
#include <pcl/common/transforms.h>
#include <iostream>
#include <sstream>
#include <iomanip>
#include "ColorConfig.h"

// ==================== 기본 LocalMap 기능 ====================

void LocalMap::addPointCloud(
    const pcl::PointCloud<PointXYZIL>::Ptr& corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
    const Eigen::Matrix4f& pose) 
{
    auto start_time = std::chrono::steady_clock::now();
    
    // 현재 위치에서 공간 인덱스 계산
    Eigen::Vector3f position(pose(0,3), pose(1,3), pose(2,3));
    SpatialIndex idx = getIndex(position);
    
    // 통계를 위한 위치 저장
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        last_robot_position_ = position;
    }
    
    // 새 프레임 ID 생성 및 큐에 추가
    size_t frame_id = next_frame_id_++;
    frame_queue_.push_back({frame_id, idx});
    frame_to_index_[frame_id] = idx;
    
    std::cout << "\n>>> Adding frame ID: " << frame_id << " at index: (" 
              << idx.x << "," << idx.y << "," << idx.z << ")" << std::endl;
    std::cout << ">>> Position: (" << position.x() << ", " << position.y() 
              << ", " << position.z() << ")" << std::endl;
    std::cout << ">>> frame_queue_ size: " << frame_queue_.size() << std::endl;
    std::cout << ">>> region_map_ size: " << region_map_.size() << std::endl;
    
    // 오래된 프레임 관리
    manageOldFrames();
    
    // 지역 생성 또는 가져오기
    auto& region = region_map_[idx];
    if (region.corner_clouds.empty() && region.surface_clouds.empty()) {
        region.center = position;
        region.radius = region_size_ * 0.5f;
        std::cout << ">>> New region created at (" << idx.x << "," << idx.y 
                  << "," << idx.z << ")" << std::endl;
    }

    // 포인트 클라우드 변환
    pcl::PointCloud<PointXYZIL>::Ptr transformed_corners(new pcl::PointCloud<PointXYZIL>);
    pcl::PointCloud<PointXYZIL>::Ptr transformed_surfaces(new pcl::PointCloud<PointXYZIL>);

    pcl::transformPointCloud(*corners, *transformed_corners, pose);
    pcl::transformPointCloud(*surfaces, *transformed_surfaces, pose);

    // 지역에 포인트 추가
    addToRegion(region, transformed_corners, transformed_surfaces, frame_id);

    // 지역 필터링
    filterRegion(region);
    
    // 캐시 무효화
    cache_.valid = false;

    std::cout << "\n##### Current submap size: " << frame_queue_.size() << " frames ####\n" << std::endl;

    // 성능 측정 종료
    auto end_time = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count();
    
    // 성능 통계 업데이트
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        processing_times_.push_back(elapsed);
        if (processing_times_.size() > 100) {  // 최근 100개만 유지
            processing_times_.erase(processing_times_.begin());
        }
    }
    
    std::cout << "addPointCloud completed in " << elapsed << " ms" << std::endl;
}

void LocalMap::manageOldFrames() {
    while (frame_queue_.size() > max_frames_) {
        auto oldest = frame_queue_.front();
        size_t oldest_id = oldest.first;
        SpatialIndex oldest_idx = oldest.second;
        
        std::cout << ">>> Removing oldest frame ID: " << oldest_id 
                  << " at index: (" << oldest_idx.x << "," 
                  << oldest_idx.y << "," << oldest_idx.z << ")" << std::endl;
        
        // 해당 인덱스를 사용하는 활성 프레임 수 계산
        int frames_using_region = 0;
        for (const auto& [id, idx] : frame_queue_) {
            if (idx == oldest_idx) {
                frames_using_region++;
            }
        }
        
        // 이 프레임이 지역을 사용하는 유일한 프레임이면 지역 삭제
        if (frames_using_region <= 1) {
            std::cout << ">>> Removing region: (" << oldest_idx.x << "," 
                      << oldest_idx.y << "," << oldest_idx.z << ")" << std::endl;
            region_map_.erase(oldest_idx);
        } else {
            std::cout << ">>> Keeping region: (" << oldest_idx.x << "," 
                      << oldest_idx.y << "," << oldest_idx.z 
                      << ") with " << (frames_using_region-1) << " other frames" << std::endl;
            
            // 프레임별 포인트 제거 및 지역 재구성
            if (region_map_.find(oldest_idx) != region_map_.end()) {
                auto& region = region_map_[oldest_idx];
                
                // 코너 클라우드 재구성
                auto frame_corners_it = region.frame_corner_clouds.find(oldest_id);
                if (frame_corners_it != region.frame_corner_clouds.end()) {
                    // 모든 라벨별 클라우드 초기화
                    for (auto& [label, cloud] : region.corner_clouds) {
                        cloud->clear();
                    }
                    
                    // 다른 프레임들의 포인트 다시 추가
                    for (auto& [frame_id, label_clouds] : region.frame_corner_clouds) {
                        if (frame_id == oldest_id) continue;
                        
                        for (auto& [label, cloud] : label_clouds) {
                            if (region.corner_clouds.find(label) == region.corner_clouds.end()) {
                                region.corner_clouds[label].reset(new pcl::PointCloud<PointXYZIL>);
                            }
                            *region.corner_clouds[label] += *cloud;
                        }
                    }
                    
                    region.frame_corner_clouds.erase(oldest_id);
                }
                
                // 서피스 클라우드 재구성
                auto frame_surfaces_it = region.frame_surface_clouds.find(oldest_id);
                if (frame_surfaces_it != region.frame_surface_clouds.end()) {
                    for (auto& [label, cloud] : region.surface_clouds) {
                        cloud->clear();
                    }
                    
                    for (auto& [frame_id, label_clouds] : region.frame_surface_clouds) {
                        if (frame_id == oldest_id) continue;
                        
                        for (auto& [label, cloud] : label_clouds) {
                            if (region.surface_clouds.find(label) == region.surface_clouds.end()) {
                                region.surface_clouds[label].reset(new pcl::PointCloud<PointXYZIL>);
                            }
                            *region.surface_clouds[label] += *cloud;
                        }
                    }
                    
                    region.frame_surface_clouds.erase(oldest_id);
                }
                
                // 필터링 다시 수행
                region.is_filtered = false;
                filterRegion(region);
                
                std::cout << ">>> Removed points from frame ID: " << oldest_id 
                         << " in region: (" << oldest_idx.x << "," 
                         << oldest_idx.y << "," << oldest_idx.z << ")" << std::endl;
            }
        }
        
        // 프레임 제거
        frame_to_index_.erase(oldest_id);
        frame_queue_.pop_front();
        cache_.valid = false;
    }
}

void LocalMap::addToRegion(
    MapRegion& region,
    const pcl::PointCloud<PointXYZIL>::Ptr& corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
    size_t frame_id)
{
    static std::mutex region_mutex;
    std::lock_guard<std::mutex> lock(region_mutex);

    // 프레임별 포인트 클라우드 초기화
    auto& frame_corners = region.frame_corner_clouds[frame_id];
    auto& frame_surfaces = region.frame_surface_clouds[frame_id];
    
    // 코너 포인트 추가
    for(const auto& point : corners->points) {
        if(frame_corners.find(point.label) == frame_corners.end()) {
            frame_corners[point.label].reset(new pcl::PointCloud<PointXYZIL>);
        }
        frame_corners[point.label]->points.push_back(point);
        
        // 통합 클라우드에도 추가
        if(region.corner_clouds.find(point.label) == region.corner_clouds.end()) {
            region.corner_clouds[point.label].reset(new pcl::PointCloud<PointXYZIL>);
        }
        region.corner_clouds[point.label]->points.push_back(point);
    }
    
    // 서피스 포인트 추가
    for(const auto& point : surfaces->points) {
        if(frame_surfaces.find(point.label) == frame_surfaces.end()) {
            frame_surfaces[point.label].reset(new pcl::PointCloud<PointXYZIL>);
        }
        frame_surfaces[point.label]->points.push_back(point);
        
        // 통합 클라우드에도 추가
        if(region.surface_clouds.find(point.label) == region.surface_clouds.end()) {
            region.surface_clouds[point.label].reset(new pcl::PointCloud<PointXYZIL>);
        }
        region.surface_clouds[point.label]->points.push_back(point);
    }
    
    region.is_filtered = false;
}

void LocalMap::filterRegion(MapRegion& region) {
    if(region.is_filtered) return;

    static std::mutex filter_mutex;
    std::lock_guard<std::mutex> lock(filter_mutex);

    pcl::VoxelGrid<PointXYZIL> voxel_filter;
    voxel_filter.setLeafSize(voxel_size_, voxel_size_, voxel_size_);

    size_t total_points_before = 0;
    size_t total_points_after = 0;

    // 코너 클라우드 필터링
    for(auto& [label, cloud] : region.corner_clouds) {
        if(cloud->empty()) continue;
        
        total_points_before += cloud->size();
        pcl::PointCloud<PointXYZIL>::Ptr filtered(new pcl::PointCloud<PointXYZIL>);
        voxel_filter.setInputCloud(cloud);
        voxel_filter.filter(*filtered);
        cloud = filtered;
        total_points_after += cloud->size();
    }

    // 서피스 클라우드 필터링
    for(auto& [label, cloud] : region.surface_clouds) {
        if(cloud->empty()) continue;
        
        total_points_before += cloud->size();
        pcl::PointCloud<PointXYZIL>::Ptr filtered(new pcl::PointCloud<PointXYZIL>);
        voxel_filter.setInputCloud(cloud);
        voxel_filter.filter(*filtered);
        cloud = filtered;
        total_points_after += cloud->size();
    }

    std::cout << ">>> Filtering reduced points from " << total_points_before 
              << " to " << total_points_after << " ("
              << (100.0 * total_points_after / total_points_before) << "%)" << std::endl;

    region.is_filtered = true;
}

std::pair<pcl::PointCloud<PointXYZIL>::Ptr, pcl::PointCloud<PointXYZIL>::Ptr>
LocalMap::generateLocalMap(const Eigen::Vector3f& position, float radius) 
{
    pcl::PointCloud<PointXYZIL>::Ptr local_corners(new pcl::PointCloud<PointXYZIL>);
    pcl::PointCloud<PointXYZIL>::Ptr local_surfaces(new pcl::PointCloud<PointXYZIL>);
    
    SpatialIndex current_idx = getIndex(position);
    int search_radius = std::max(1, static_cast<int>(std::ceil(radius / region_size_)));
    
    std::set<SpatialIndex> nearby_regions;
    for (const auto& [id, idx] : frame_queue_) {
        int dx = std::abs(idx.x - current_idx.x);
        int dy = std::abs(idx.y - current_idx.y);
        int dz = std::abs(idx.z - current_idx.z);
        
        if (dx <= search_radius && dy <= search_radius && dz <= search_radius) {
            nearby_regions.insert(idx);
        }
    }
    
    for (const auto& idx : nearby_regions) {
        auto it = region_map_.find(idx);
        if (it != region_map_.end()) {
            const auto& region = it->second;
            if ((region.center - position).norm() <= radius) {
                for (const auto& [label, cloud] : region.corner_clouds) {
                    if (!cloud->empty()) {
                        *local_corners += *cloud;
                    }
                }
                for (const auto& [label, cloud] : region.surface_clouds) {
                    if (!cloud->empty()) {
                        *local_surfaces += *cloud;
                    }
                }
            }
        }
    }
    
    return {local_corners, local_surfaces};
}

std::pair<pcl::PointCloud<PointXYZIL>::Ptr, pcl::PointCloud<PointXYZIL>::Ptr>
LocalMap::getLocalMap(const Eigen::Vector3f& position, float radius) 
{
    float distance_moved = 0.0f;
    if (cache_.valid) {
        distance_moved = (cache_.position - position).norm();
    }
    
    bool need_update = !cache_.valid || 
                       distance_moved > cache_threshold_ ||
                       cache_.radius < radius;
    
    if (!need_update) {
        std::cout << ">>> Using cached local map (distance moved: " 
                  << distance_moved << " m)" << std::endl;
        return {cache_.corners, cache_.surfaces};
    }
    
    std::cout << ">>> Cache invalid or position changed (" 
              << distance_moved << " m), generating new local map" << std::endl;
    
    auto [corners, surfaces] = generateLocalMap(position, radius);
    
    cache_.corners = corners;
    cache_.surfaces = surfaces;
    cache_.position = position;
    cache_.radius = radius;
    cache_.valid = true;
    
    // 빈 맵 처리
    if (corners->empty()) {
        PointXYZIL p;
        p.x = position.x();
        p.y = position.y();
        p.z = position.z();
        p.label = 1;
        corners->push_back(p);
        std::cout << ">>> Warning: Empty corner map, added placeholder point" << std::endl;
    }

    if (surfaces->empty()) {
        PointXYZIL p;
        p.x = position.x();
        p.y = position.y();
        p.z = position.z();
        p.label = 1;
        surfaces->push_back(p);
        std::cout << ">>> Warning: Empty surface map, added placeholder point" << std::endl;
    }

    return {corners, surfaces};
}

LocalMap::Statistics LocalMap::getStatistics() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    
    Statistics stats;
    stats.active_frames = frame_queue_.size();
    stats.active_regions = region_map_.size();
    stats.region_size = region_size_;
    stats.voxel_size = voxel_size_;
    stats.last_position = last_robot_position_;
    
    // 포인트 수 계산
    stats.total_corner_points = 0;
    stats.total_surface_points = 0;
    for (const auto& [idx, region] : region_map_) {
        for (const auto& [label, cloud] : region.corner_clouds) {
            stats.total_corner_points += cloud->size();
        }
        for (const auto& [label, cloud] : region.surface_clouds) {
            stats.total_surface_points += cloud->size();
        }
    }
    
    // 평균 처리 시간 계산
    if (!processing_times_.empty()) {
        double sum = 0.0;
        for (double time : processing_times_) {
            sum += time;
        }
        stats.avg_processing_time_ms = sum / processing_times_.size();
    } else {
        stats.avg_processing_time_ms = 0.0;
    }
    
    return stats;
}

// ==================== 시각화 기능 ====================

void LocalMap::enableVisualization(bool enable) {
    if (enable && !visualization_enabled_) {
        visualization_enabled_ = true;
        visualization_fps_ = 20;  // 기본 10 FPS
        
        // PCL Visualizer 초기화
        viewer_.reset(new pcl::visualization::PCLVisualizer("LocalMap 격자 시스템 시각화"));
        viewer_->setBackgroundColor(0.05, 0.05, 0.1);
        viewer_->addCoordinateSystem(region_size_ * 0.5);
        viewer_->initCameraParameters();
        
        // 카메라 초기 위치 설정
        viewer_->setCameraPosition(
            region_size_ * 3, region_size_ * 3, region_size_ * 2,  // 카메라 위치
            0, 0, 0,  // 바라보는 지점
            0, 0, 1   // 업벡터
        );
        
        // 시각화 스레드 시작
        visualization_thread_ = std::thread(&LocalMap::visualizationLoop, this);
        
        std::cout << "\nLocalMap 시각화 활성화!" << std::endl;
        std::cout << "실시간 격자 시스템 모니터링 시작" << std::endl;
        std::cout << "마우스로 회전, 휠로 줌 조절 가능" << std::endl;
    }
}

void LocalMap::disableVisualization() {
    if (visualization_enabled_) {
        visualization_enabled_ = false;
        
        if (visualization_thread_.joinable()) {
            visualization_thread_.join();
        }
        
        if (viewer_) {
            viewer_->close();
            viewer_.reset();
        }
        
        std::cout << "LocalMap 시각화 비활성화" << std::endl;
    }
}

void LocalMap::setVisualizationRefreshRate(int fps) {
    visualization_fps_ = std::max(1, std::min(fps, 60));  // 1-60 FPS 제한
}

void LocalMap::visualizationLoop() {
    while (visualization_enabled_) {
        if (viewer_ && !viewer_->wasStopped()) {
            updateVisualization();
            viewer_->spinOnce(1000 / visualization_fps_);  // FPS에 따른 업데이트
        } else {
            break;
        }
        
        std::this_thread::sleep_for(
            std::chrono::milliseconds(1000 / visualization_fps_)
        );
    }
}

void LocalMap::updateVisualization() {
    std::lock_guard<std::mutex> lock(visualization_mutex_);
    
    if (!viewer_ || !visualization_enabled_) return;
    
    // 기존 시각화 요소들 제거
    clearVisualization();
    
    // 격자 시각화
    if (viz_settings.show_grid) {
        visualizeRegionGrid();
    }
    
    // 포인트 클라우드 시각화
    visualizePointClouds();
    
    // 통계 정보 시각화
    if (viz_settings.show_statistics) {
        visualizeStatistics();
    }
    
}

void LocalMap::clearVisualization() {
    if (!viewer_) return;
    
    // 모든 포인트 클라우드 제거
    viewer_->removeAllPointClouds();
    
    // 모든 도형 제거
    viewer_->removeAllShapes();
}

void LocalMap::visualizeRegionGrid() {
    if (!viewer_) return;
    
    // 각 지역별 프레임 수 계산
    std::map<SpatialIndex, int> region_frame_count;
    std::map<SpatialIndex, size_t> region_newest_frame;
    
    for (const auto& [frame_id, idx] : frame_queue_) {
        region_frame_count[idx]++;
        if (region_newest_frame.find(idx) == region_newest_frame.end() || 
            frame_id > region_newest_frame[idx]) {
            region_newest_frame[idx] = frame_id;
        }
    }
    
    // 격자 큐브들 그리기
    for (const auto& [idx, region] : region_map_) {
        int frame_count = region_frame_count[idx];
        bool is_newest = (region_newest_frame[idx] == next_frame_id_ - 1);
        drawRegionCube(idx, region.center, frame_count, is_newest);
    }
    
    // 전체 격자 라인 그리기
    drawGridLines();
}


void LocalMap::drawRegionCube(const SpatialIndex& idx, const Eigen::Vector3f& center, 
                             int frame_count, bool is_newest) {
    if (!viewer_) return;
    
    float half_size = region_size_ * 0.5f;
    
    // 격자 좌표 기반 큐브 중심점 계산
    Eigen::Vector3f cube_center(
        idx.x * region_size_ + half_size,
        idx.y * region_size_ + half_size, 
        idx.z * region_size_ + half_size
    );
    
    // 큐브 ID 생성
    std::string cube_id = generateUniqueId("region_cube", idx);
    
    // 색상 결정
    auto color = getRegionColor(frame_count, is_newest);
    
    // 와이어프레임 큐브 추가
    viewer_->addCube(
        cube_center.x() - half_size, cube_center.x() + half_size,
        cube_center.y() - half_size, cube_center.y() + half_size,
        cube_center.z() - half_size, cube_center.z() + half_size,
        color.r, color.g, color.b, cube_id
    );
    
    // 와이어프레임 스타일 설정
    viewer_->setShapeRenderingProperties(
        pcl::visualization::PCL_VISUALIZER_REPRESENTATION,
        pcl::visualization::PCL_VISUALIZER_REPRESENTATION_WIREFRAME,
        cube_id
    );
    
    viewer_->setShapeRenderingProperties(
        pcl::visualization::PCL_VISUALIZER_OPACITY, 
        viz_settings.grid_opacity, 
        cube_id
    );
    
    // 선 굵기 설정 (4.0)
    viewer_->setShapeRenderingProperties(
        pcl::visualization::PCL_VISUALIZER_LINE_WIDTH,
        4.0f,
        cube_id
    );
    
    // 지역 라벨 표시
    if (viz_settings.show_labels) {
        std::stringstream label;
        label << "(" << idx.x << "," << idx.y << "," << idx.z << ")";
        if (viz_settings.show_frame_numbers) {
            label << "\nF:" << frame_count;
        }
        if (is_newest) {
            label << " [NEW]";
        }
        
        std::string label_id = generateUniqueId("label", idx);
        
        viewer_->addText3D(
            label.str(), 
            pcl::PointXYZ(cube_center.x(), cube_center.y(), cube_center.z() + half_size + 2),
            1.0, color.r, color.g, color.b, label_id
        );
    }
}

void LocalMap::drawGridLines() {
    if (!viewer_ || region_map_.empty()) return;

    // 모든 지역의 변환된 포인트들이 실제로 위치하는 격자 인덱스 수집
    std::set<SpatialIndex> occupied_indices;
    
    for (const auto& [idx, region] : region_map_) {
        // 이 지역에 저장된 모든 포인트들을 검사
        for (const auto& [label, cloud] : region.corner_clouds) {
            if (!cloud->empty()) {
                for (const auto& point : cloud->points) {
                    Eigen::Vector3f point_pos(point.x, point.y, point.z);
                    SpatialIndex point_idx = getIndex(point_pos);
                    occupied_indices.insert(point_idx);
                }
            }
        }
        
        for (const auto& [label, cloud] : region.surface_clouds) {
            if (!cloud->empty()) {
                for (const auto& point : cloud->points) {
                    Eigen::Vector3f point_pos(point.x, point.y, point.z);
                    SpatialIndex point_idx = getIndex(point_pos);
                    occupied_indices.insert(point_idx);
                }
            }
        }
    }
    
    if (occupied_indices.empty()) {
        std::cout << "포인트가 없어서 격자를 그리지 않습니다." << std::endl;
        return;
    }

    int cell_count = 0;
    float half_size = region_size_ * 0.5f;
    float grid_r = 1.0f, grid_g = 1.0f, grid_b = 1.0f;  // 격자 색상

    std::cout << "실제 점유된 격자 셀: " << occupied_indices.size() << "개" << std::endl;

    // 포인트가 있는 각 격자 셀에 대해 개별 와이어프레임 박스 그리기
    for (const auto& idx : occupied_indices) {
        // 격자 셀의 중심점 계산
        Eigen::Vector3f cell_center(
            idx.x * region_size_ + half_size,
            idx.y * region_size_ + half_size,
            idx.z * region_size_ + half_size
        );
        
        // 각 격자 셀의 고유 ID 생성
        std::string cell_id = "grid_cell_" + std::to_string(idx.x) + "_" + 
                              std::to_string(idx.y) + "_" + std::to_string(idx.z);
        
        // 와이어프레임 박스 추가
        viewer_->addCube(
            cell_center.x() - half_size, cell_center.x() + half_size,  // X 범위
            cell_center.y() - half_size, cell_center.y() + half_size,  // Y 범위
            cell_center.z() - half_size, cell_center.z() + half_size,  // Z 범위
            grid_r, grid_g, grid_b, cell_id
        );
        
        // 와이어프레임으로 설정
        viewer_->setShapeRenderingProperties(
            pcl::visualization::PCL_VISUALIZER_REPRESENTATION,
            pcl::visualization::PCL_VISUALIZER_REPRESENTATION_WIREFRAME,
            cell_id
        );
        
        // 투명도 설정
        viewer_->setShapeRenderingProperties(
            pcl::visualization::PCL_VISUALIZER_OPACITY, 
            0.3f,  // 30% 투명도
            cell_id
        );
        
        // 선 굵기 설정
        viewer_->setShapeRenderingProperties(
            pcl::visualization::PCL_VISUALIZER_LINE_WIDTH,
            3.0f,
            cell_id
        );
        
        cell_count++;
    }

    std::cout << "격자 셀 생성 완료: " << cell_count << "개 (포인트가 있는 셀만)" << std::endl;
}

void LocalMap::visualizePointClouds() {
    if (!viewer_) return;

    for (const auto& [idx, region] : region_map_) {
        // 코너 포인트 시각화
        for (const auto& [label, corner_cloud] : region.corner_clouds) {
            if (!corner_cloud->empty()) {
                std::string corner_id = generateUniqueId("corners", idx, label);

                const Eigen::Vector3d& color = ColorConfig::getColor(label);
                pcl::visualization::PointCloudColorHandlerCustom<PointXYZIL> 
                    corner_color(corner_cloud, 
                                 static_cast<int>(color.x() * 255),
                                 static_cast<int>(color.y() * 255),
                                 static_cast<int>(color.z() * 255));

                viewer_->addPointCloud<PointXYZIL>(corner_cloud, corner_color, corner_id);
                viewer_->setPointCloudRenderingProperties(
                    pcl::visualization::PCL_VISUALIZER_POINT_SIZE,
                    viz_settings.point_size_corners,
                    corner_id
                );
            }
        }

        // 서피스 포인트 시각화
        for (const auto& [label, surface_cloud] : region.surface_clouds) {
            if (!surface_cloud->empty()) {
                std::string surface_id = generateUniqueId("surfaces", idx, label);

                const Eigen::Vector3d& color = ColorConfig::getColor(label);
                pcl::visualization::PointCloudColorHandlerCustom<PointXYZIL> 
                    surface_color(surface_cloud,
                                  static_cast<int>(color.x() * 255),
                                  static_cast<int>(color.y() * 255),
                                  static_cast<int>(color.z() * 255));

                viewer_->addPointCloud<PointXYZIL>(surface_cloud, surface_color, surface_id);
                viewer_->setPointCloudRenderingProperties(
                    pcl::visualization::PCL_VISUALIZER_POINT_SIZE,
                    viz_settings.point_size_surfaces,
                    surface_id
                );
            }
        }
    }
}


void LocalMap::visualizeStatistics() {
    if (!viewer_) return;
    
    Statistics stats = getStatistics();
    
    std::stringstream stats_text;
    stats_text << std::fixed << std::setprecision(1);
    stats_text << "LocalMap 실시간 통계\n";
    stats_text << "────────────────────────\n";
    stats_text << "활성 프레임: " << stats.active_frames << " / " << max_frames_ << "\n";
    stats_text << "활성 지역: " << stats.active_regions << "\n";
    stats_text << "코너 포인트: " << stats.total_corner_points << "\n";
    stats_text << "서피스 포인트: " << stats.total_surface_points << "\n";
    stats_text << "지역 크기: " << stats.region_size << "m\n";
    stats_text << "Voxel 크기: " << stats.voxel_size << "m\n";
    stats_text << "평균 처리시간: " << stats.avg_processing_time_ms << "ms\n";
    stats_text << "로봇 위치: (" 
               << stats.last_position.x() << ", " 
               << stats.last_position.y() << ", " 
               << stats.last_position.z() << ")\n";
    stats_text << "────────────────────────\n";
    stats_text << "조작: 마우스로 회전, 휠로 줌";
    
    viewer_->removeShape("statistics");
    viewer_->addText(stats_text.str(), 10, 10, 14, 1.0, 1.0, 1.0, "statistics");
}

LocalMap::VisualizationSettings::Color LocalMap::getRegionColor(int frame_count, bool is_newest) {
    if (is_newest) {
        return {1.0f, 1.0f, 0.0f};  // 노란색 (가장 최신)
    } else if (frame_count == 1) {
        return viz_settings.new_region_color;      // 파란색 (새 지역)
    } else if (frame_count < 5) {
        return viz_settings.active_region_color;   // 초록색 (활성 지역)
    } else {
        return viz_settings.old_region_color;      // 빨간색 (오래된 지역)
    }
}

std::string LocalMap::generateUniqueId(const std::string& prefix, const SpatialIndex& idx, 
                                      int additional_id) {
    std::stringstream ss;
    ss << prefix << "_" << idx.x << "_" << idx.y << "_" << idx.z;
    if (additional_id != 0) {
        ss << "_" << additional_id;
    }
    return ss.str();
}

