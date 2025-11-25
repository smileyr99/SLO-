#include "DynamicObjectDetector.h"
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <algorithm>
#include <unordered_set>
#include <iostream>
#include <pcl/kdtree/kdtree_flann.h>

// 바닥 평면 검출 및 필터링 함수 구현
void DynamicObjectDetector::detectGroundPlane(const pcl::PointCloud<PointXYZIL>::Ptr& cloud) {
    static bool ground_detected = false;
    if (ground_detected && !ground_plane_labels_.empty()) {
        return;
    }
    
    pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    pcl::SACSegmentation<PointXYZIL> seg;
    
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(100);
    seg.setDistanceThreshold(0.3);
    
    seg.setInputCloud(cloud);
    seg.segment(*inliers, *coefficients);
    
    if (inliers->indices.empty()) {
        std::cout << "바닥 평면 검출 실패" << std::endl;
        return;
    }
    
    Eigen::Vector3f plane_normal(
        coefficients->values[0],
        coefficients->values[1],
        coefficients->values[2]
    );
    plane_normal.normalize();
    
    Eigen::Vector3f z_axis(0, 0, 1);
    float angle = std::acos(std::abs(plane_normal.dot(z_axis)));
    
    if (angle > 0.35f) {
        std::cout << "검출된 평면이 바닥이 아닐 수 있음 (각도: " 
                  << angle * 180.0f / M_PI << "도)" << std::endl;
        return;
    }
    
    std::map<uint32_t, int> plane_label_counts;
    std::map<uint32_t, int> total_label_counts;
    
    for (const auto& point : cloud->points) {
        total_label_counts[point.label]++;
    }
    
    for (const auto& idx : inliers->indices) {
        uint32_t label = cloud->points[idx].label;
        plane_label_counts[label]++;
    }
    
    for (const auto& [label, count] : plane_label_counts) {
        int total_count = total_label_counts[label];
        float ratio = static_cast<float>(count) / total_count;
        if (ratio > 0.7f && total_count > params_.min_points_per_label * 2) {
            ground_plane_labels_.insert(label);
            std::cout << "라벨 " << label << ": 바닥 평면으로 분류 (비율: " 
                      << ratio * 100.0f << "%, 포인트 수: " << count << ")" << std::endl;
        }
    }
    
    ground_detected = true;
    std::cout << "바닥 평면 라벨 수: " << ground_plane_labels_.size() << std::endl;
}

DynamicObjectDetector::VoxelMap DynamicObjectDetector::createVoxelMap(
    const pcl::PointCloud<PointXYZIL>::Ptr& cloud) 
{
    detectGroundPlane(cloud);
    
    const size_t estimated_voxels = cloud->size() / 100;
    std::vector<VoxelMap> thread_maps(omp_get_max_threads());
    for (auto& map : thread_maps) {
        map.reserve(estimated_voxels / omp_get_max_threads());
    }

    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        auto& local_map = thread_maps[thread_id];
        
        #pragma omp for nowait
        for (int i = 0; i < cloud->points.size(); i++) {
            const auto& point = cloud->points[i];
            
            if (!isPointInRange(point)) {
                continue;
            }

            Eigen::Vector3i grid_index(
                std::floor(point.x / params_.voxel_size),
                std::floor(point.y / params_.voxel_size),
                std::floor(point.z / params_.voxel_size)
            );
            
            size_t voxel_index = computeVoxelIndex(grid_index);
            local_map[voxel_index].index = grid_index;
            local_map[voxel_index].addPoint(point);
        }
    }

    VoxelMap final_map;
    final_map.reserve(estimated_voxels);
    
    for (const auto& local_map : thread_maps) {
        for (const auto& [voxel_idx, voxel] : local_map) {
            auto& target_voxel = final_map[voxel_idx];
            target_voxel.index = voxel.index;
            
            for (const auto& [label, group] : voxel.label_groups) {
                auto& target_group = target_voxel.label_groups[label];
                target_group.points.insert(
                    target_group.points.end(),
                    group.points.begin(), 
                    group.points.end()
                );
                target_group.label = label;
                target_group.voxel_index = voxel_idx;
            }
        }
    }

    std::vector<std::pair<size_t, Voxel*>> voxels;
    voxels.reserve(final_map.size());
    
    for (auto& pair : final_map) {
        voxels.push_back({pair.first, &pair.second});
    }

    #pragma omp parallel for
    for (size_t i = 0; i < voxels.size(); ++i) {
        voxels[i].second->updateCentroids();
    }
    
    std::cout << "생성된 총 복셀 수: " << final_map.size() << std::endl;
    return final_map;
}

void DynamicObjectDetector::detectDynamicObjects(
    const VoxelMap& current_map, 
    const Eigen::Matrix4f& transform_current_to_map) 
{
    if (frame_history_.size() < params_.history_frames) {
        return;
    }

    size_t prev_idx = frame_history_.size() - params_.history_frames;
    const auto& prev_map = frame_history_[prev_idx].map;
    const Eigen::Matrix4f& prev_pose = frame_history_[prev_idx].pose;
    const Eigen::Matrix4f& current_pose = frame_history_.back().pose;
    
    Eigen::Vector3f prev_vehicle_pos = prev_pose.block<3,1>(0,3);
    Eigen::Vector3f current_vehicle_pos = current_pose.block<3,1>(0,3);
    float vehicle_movement = (current_vehicle_pos - prev_vehicle_pos).norm();
    
    const float dynamic_threshold = vehicle_movement;
    const float MAX_RANGE = 25.0f;
    
    std::cout << "\n=== Dynamic Object Detection ===" << std::endl;
    std::cout << "Vehicle movement: " << vehicle_movement << "m" << std::endl;
    
    // 1. current map 라벨별 KD-Tree + voxel_idx 저장
    std::map<uint32_t, pcl::PointCloud<pcl::PointXYZ>::Ptr> label_clouds;
    std::map<uint32_t, pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr> label_trees;
    std::map<uint32_t, std::vector<size_t>> label_voxel_indices;  // 각 포인트의 voxel_idx
    
    for (const auto& [voxel_idx, voxel] : current_map) {
        for (const auto& [label, group] : voxel.label_groups) {
            if (ground_plane_labels_.count(label) > 0) continue;
            if (group.points.size() < params_.min_points_per_label) continue;
            
            if (!label_clouds[label]) {
                label_clouds[label].reset(new pcl::PointCloud<pcl::PointXYZ>);
            }
            
            Eigen::Vector4f local(group.centroid.x(), group.centroid.y(), group.centroid.z(), 1.0f);
            Eigen::Vector4f global = current_pose * local;
            
            pcl::PointXYZ pt;
            pt.x = global.x(); pt.y = global.y(); pt.z = global.z();
            label_clouds[label]->push_back(pt);
            label_voxel_indices[label].push_back(voxel_idx);
        }
    }
    
    for (auto& [label, cloud] : label_clouds) {
        if (cloud && !cloud->empty()) {
            label_trees[label].reset(new pcl::KdTreeFLANN<pcl::PointXYZ>);
            label_trees[label]->setInputCloud(cloud);
        }
    }
    
    // 2. prev map 검사 -> current의 voxel_idx를 동적으로 마킹
    dynamic_voxel_labels_.clear();
    
    Eigen::Vector3f sensor_pos = current_pose.block<3,1>(0,3);
    int total = 0, dynamic_count = 0;
    
    for (const auto& [voxel_idx, voxel] : prev_map) {
        for (const auto& [label, group] : voxel.label_groups) {
            if (ground_plane_labels_.count(label) > 0) continue;
            if (group.points.size() < params_.min_points_per_label) continue;
            
            Eigen::Vector4f local(group.centroid.x(), group.centroid.y(), group.centroid.z(), 1.0f);
            Eigen::Vector4f prev_global = prev_pose * local;
            
            if ((prev_global.head<3>() - sensor_pos).norm() > MAX_RANGE) continue;
            
            total++;
            
            auto tree_it = label_trees.find(label);
            if (tree_it == label_trees.end() || !tree_it->second) {
                continue;  // current에 없으면 스킵 (필터링 대상 아님)
            }
            
            pcl::PointXYZ search_pt;
            search_pt.x = prev_global.x();
            search_pt.y = prev_global.y();
            search_pt.z = prev_global.z();
            
            std::vector<int> idx(1);
            std::vector<float> dist(1);
            
            if (tree_it->second->nearestKSearch(search_pt, 1, idx, dist) > 0) {
                float movement = std::sqrt(dist[0]);
                if (movement > dynamic_threshold) {
                    // current의 voxel_idx를 동적으로 마킹
                    size_t current_voxel_idx = label_voxel_indices[label][idx[0]];
                    dynamic_voxel_labels_.insert({current_voxel_idx, label});
                    dynamic_count++;
                }
            }
        }
    }
    
    std::cout << "Total groups: " << total << ", Dynamic: " << dynamic_count << std::endl;
    std::cout << "=== DEBUG dynamic_voxel_labels_ ===" << std::endl;
    for (const auto& [voxel_idx, label] : dynamic_voxel_labels_) {
        std::cout << "voxel: " << voxel_idx << ", label: " << label << std::endl;
    }
    std::cout << "===================================" << std::endl;
}
void DynamicObjectDetector::processFrame(
    const pcl::PointCloud<PointXYZIL>::Ptr& cloud,
    const Eigen::Matrix4f& pose,
    const Eigen::Matrix4f& transform_to_map)
{
    if (!cloud || cloud->empty()) {
        std::cout << "빈 포인트 클라우드 - 프레임 처리 건너뛰기" << std::endl;
        return;
    }
    
    std::cout << "\n프레임 처리 시작 (포인트 수: " << cloud->size() << ")" << std::endl;
    
    auto current_voxel_map = createVoxelMap(cloud);
    
    if (current_voxel_map.empty()) {
        std::cout << "복셀 맵이 비어있음 - 프레임 처리 건너뛰기" << std::endl;
        return;
    }
    
    frame_history_.push_back({current_voxel_map, pose});

    if (frame_history_.size() >= params_.history_frames) {
        std::cout << " 동적 객체 감지 시작 (히스토리: " << frame_history_.size() << ")" << std::endl;
        detectDynamicObjects(current_voxel_map, transform_to_map);
        
        // 여기서 필터링 테스트
        auto filtered = filterDynamicPoints(cloud);
        std::cout << "필터링 결과: " << cloud->size() << " -> " << filtered->size() << std::endl;

        if (frame_history_.size() > params_.history_frames * 2) {
            frame_history_.pop_front();
        }
    } else {
        std::cout << "히스토리 누적 중: " << frame_history_.size() 
                  << " / " << params_.history_frames << std::endl;
    }

    std::cout << " 프레임 처리 완료\n" << std::endl;
}

pcl::PointCloud<PointXYZIL>::Ptr DynamicObjectDetector::filterDynamicPoints(
    const pcl::PointCloud<PointXYZIL>::Ptr& cloud) 
{
    pcl::PointCloud<PointXYZIL>::Ptr filtered(new pcl::PointCloud<PointXYZIL>);
    filtered->reserve(cloud->size());
    
    std::set<size_t> found_voxels;
    int removed = 0;
    
    for (const auto& point : cloud->points) {
        Eigen::Vector3i grid_index(
            std::floor(point.x / params_.voxel_size),
            std::floor(point.y / params_.voxel_size),
            std::floor(point.z / params_.voxel_size)
        );
        size_t voxel_idx = computeVoxelIndex(grid_index);
        found_voxels.insert(voxel_idx);
        
        if (dynamic_voxel_labels_.count({voxel_idx, point.label}) > 0) {
            removed++;
        } else {
            filtered->points.push_back(point);
        }
    }
    
    // 디버깅: 겹치는지 확인
    std::cout << "[DEBUG filter] Cloud voxel range: " << *found_voxels.begin() 
              << " ~ " << *found_voxels.rbegin() << std::endl;
    std::cout << "[DEBUG filter] Dynamic voxels: ";
    for (const auto& [v, l] : dynamic_voxel_labels_) {
        std::cout << v << " ";
    }
    std::cout << std::endl;
    std::cout << "[DEBUG filter] Removed: " << removed << std::endl;
    
    filtered->width = filtered->points.size();
    filtered->height = 1;
    
    return filtered;
}

bool DynamicObjectDetector::isLabelDynamic(uint32_t label) const {
    return std::find(dynamic_labels_.begin(), dynamic_labels_.end(), label) != dynamic_labels_.end();
}

void DynamicObjectDetector::printDynamicLabels() const {
    std::vector<uint32_t> sorted_dynamic(dynamic_labels_.begin(), dynamic_labels_.end());
    std::sort(sorted_dynamic.begin(), sorted_dynamic.end());
    
    std::cout << "현재 동적 라벨: ";
    for (const auto& label : sorted_dynamic) {
        std::cout << label << " ";
    }
    std::cout << std::endl;
    
    std::cout << "동적 (복셀, 라벨) 쌍: " << dynamic_voxel_labels_.size() << std::endl;
    
    std::vector<uint32_t> sorted_ground;
    sorted_ground.reserve(ground_plane_labels_.size());
    
    for (const auto& label : ground_plane_labels_) {
        sorted_ground.push_back(label);
    }
    std::sort(sorted_ground.begin(), sorted_ground.end());
    
    std::cout << "바닥 평면 라벨: ";
    for (const auto& label : sorted_ground) {
        std::cout << label << " ";
    }
    std::cout << std::endl;
}

void Voxel::updateCentroids() {
    for (auto& [label, group] : label_groups) {
        group.centroid.setZero();
        for (const auto& point : group.points) {
            group.centroid += Eigen::Vector3f(point.x, point.y, point.z);
        }
        if (!group.points.empty()) {
            group.centroid /= static_cast<float>(group.points.size());
        }
    }
}

void Voxel::addPoint(const PointXYZIL& point) {
    label_groups[point.label].points.push_back(point);
    label_groups[point.label].label = point.label;
}

size_t DynamicObjectDetector::computeVoxelIndex(const Eigen::Vector3i& grid_index) const {
    const size_t offset = 1000;
    const size_t max_coord = 2000;
    
    size_t x = std::min(static_cast<size_t>(grid_index[0] + offset), max_coord);
    size_t y = std::min(static_cast<size_t>(grid_index[1] + offset), max_coord);
    size_t z = std::min(static_cast<size_t>(grid_index[2] + offset), max_coord);
    
    return (x << 22) | (y << 11) | z;
}

bool DynamicObjectDetector::isPointInRange(const PointXYZIL& point) const {
    const float max_range = 50.0f;
    float distance = std::sqrt(point.x * point.x + point.y * point.y);
    return distance <= max_range;
}

void LabelGroup::updateCentroid() {
    centroid.setZero();
    for (const auto& point : points) {
        centroid += Eigen::Vector3f(point.x, point.y, point.z);
    }
    if (!points.empty()) {
        centroid /= points.size();
    }
}

void DynamicObjectDetector::clearDynamicLabels() {
    dynamic_labels_.clear();
    dynamic_consecutive_count_.clear();
    ground_plane_labels_.clear();
    std::cout << "🧹 모든 동적 라벨 정보 초기화됨" << std::endl;
}

void DynamicObjectDetector::clearFrameHistory() {
    frame_history_.clear();
    std::cout << "🧹 프레임 히스토리 초기화됨" << std::endl;
}

void DynamicObjectDetector::setDetectionMode(bool enable_history_based) {
    if (!enable_history_based) {
        clearFrameHistory();
        clearDynamicLabels();
        std::cout << "단순 모드로 전환 - 히스토리 및 동적 라벨 초기화됨" << std::endl;
    } else {
        std::cout << "히스토리 기반 모드로 전환" << std::endl;
    }
}
void DynamicObjectDetector::visualizeVoxelGroups(vtkRenderer* renderer) {
    if (!renderer || frame_history_.empty()) return;

    const auto& current_frame = frame_history_.back();
    const auto& current_map = current_frame.map;
    const Eigen::Matrix4f& current_pose = current_frame.pose;  //  현재 포즈 가져오기
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(0.3, 1.0);

    //  1단계: 복셀 경계만 먼저 모두 그리기
    for (auto it = current_map.begin(); it != current_map.end(); ++it) {
        const size_t voxel_idx = it->first;
        const Voxel& voxel = it->second;
        
        //  복셀 최소 좌표 (센서 좌표계)
        Eigen::Vector3f voxel_min_local(
            voxel.index[0] * params_.voxel_size,
            voxel.index[1] * params_.voxel_size,
            voxel.index[2] * params_.voxel_size
        );
        
        //  센서 좌표 → 글로벌 좌표 변환
        Eigen::Vector4f voxel_min_homo(voxel_min_local.x(), voxel_min_local.y(), voxel_min_local.z(), 1.0f);
        Eigen::Vector4f voxel_min_global_homo = current_pose * voxel_min_homo;
        Eigen::Vector3f voxel_min_global = voxel_min_global_homo.head<3>();

        auto cubePoints = vtkSmartPointer<vtkPoints>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();
        
        float x = voxel_min_global.x();
        float y = voxel_min_global.y();
        float z = voxel_min_global.z();
        float size = params_.voxel_size;
        
        //  큐브의 8개 꼭지점 (글로벌 좌표)
        cubePoints->InsertNextPoint(x, y, z);
        cubePoints->InsertNextPoint(x + size, y, z);
        cubePoints->InsertNextPoint(x + size, y + size, z);
        cubePoints->InsertNextPoint(x, y + size, z);
        cubePoints->InsertNextPoint(x, y, z + size);
        cubePoints->InsertNextPoint(x + size, y, z + size);
        cubePoints->InsertNextPoint(x + size, y + size, z + size);
        cubePoints->InsertNextPoint(x, y + size, z + size);

        // 큐브의 12개 선분
        for(int i = 0; i < 4; i++) {
            auto line = vtkSmartPointer<vtkLine>::New();
            line->GetPointIds()->SetId(0, i);
            line->GetPointIds()->SetId(1, (i + 1) % 4);
            lines->InsertNextCell(line);
        }

        for(int i = 0; i < 4; i++) {
            auto line = vtkSmartPointer<vtkLine>::New();
            line->GetPointIds()->SetId(0, i);
            line->GetPointIds()->SetId(1, i + 4);
            lines->InsertNextCell(line);
        }

        for(int i = 0; i < 4; i++) {
            auto line = vtkSmartPointer<vtkLine>::New();
            line->GetPointIds()->SetId(0, i + 4);
            line->GetPointIds()->SetId(1, ((i + 1) % 4) + 4);
            lines->InsertNextCell(line);
        }

        auto cubeData = vtkSmartPointer<vtkPolyData>::New();
        cubeData->SetPoints(cubePoints);
        cubeData->SetLines(lines);

        auto cubeMapper = vtkSmartPointer<vtkPolyDataMapper>::New();
        cubeMapper->SetInputData(cubeData);

        auto cubeActor = vtkSmartPointer<vtkActor>::New();
        cubeActor->SetMapper(cubeMapper);

        // 동적 객체가 있는 복셀인지 확인
        bool has_dynamic_object = false;
        for (const auto& [label, group] : voxel.label_groups) {
            if (std::find(dynamic_labels_.begin(), dynamic_labels_.end(), label) != dynamic_labels_.end()) {
                has_dynamic_object = true;
                break;
            }
        }

        // 동적 객체가 있는 복셀은 빨간색, 없는 복셀은 흰색
        if (has_dynamic_object) {
            cubeActor->GetProperty()->SetColor(1.0, 0.0, 0.0);
            cubeActor->GetProperty()->SetLineWidth(3.0);
        } else {
            cubeActor->GetProperty()->SetColor(1.0, 1.0, 1.0);
            cubeActor->GetProperty()->SetLineWidth(1.0);
        }

        renderer->AddActor(cubeActor);
    }

    //  2단계: 포인트 클라우드를 나중에 그리기 (글로벌 좌표)
    for (auto it = current_map.begin(); it != current_map.end(); ++it) {
        const size_t voxel_idx = it->first;
        const Voxel& voxel = it->second;
        
        for (auto label_it = voxel.label_groups.begin(); label_it != voxel.label_groups.end(); ++label_it) {
            const uint32_t label = label_it->first;
            const LabelGroup& group = label_it->second;
            
            auto points = vtkSmartPointer<vtkPoints>::New();
            
            //  각 포인트를 글로벌 좌표로 변환
            for (const auto& point : group.points) {
                Eigen::Vector4f point_homo(point.x, point.y, point.z, 1.0f);
                Eigen::Vector4f point_global_homo = current_pose * point_homo;
                points->InsertNextPoint(
                    point_global_homo.x(), 
                    point_global_homo.y(), 
                    point_global_homo.z()
                );
            }

            auto vertices = vtkSmartPointer<vtkCellArray>::New();
            for (vtkIdType i = 0; i < points->GetNumberOfPoints(); i++) {
                vertices->InsertNextCell(1);
                vertices->InsertCellPoint(i);
            }

            auto polyData = vtkSmartPointer<vtkPolyData>::New();
            polyData->SetPoints(points);
            polyData->SetVerts(vertices);

            auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
            mapper->SetInputData(polyData);

            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            actor->GetProperty()->SetPointSize(3);
            
            const Eigen::Vector3d& color = ColorConfig::getColor(label);
            actor->GetProperty()->SetColor(color[0], color[1], color[2]);

            renderer->AddActor(actor);
        }
    }
}
