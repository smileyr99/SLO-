#include "MapMatcher.h"                      // MapMatcher 클래스의 헤더 파일 포함
#include "Param.h"                           // 매개변수 관련 헤더 파일 포함
#include <pcl/common/transforms.h>           // PCL의 좌표 변환 관련 함수 포함
#include <pcl/filters/voxel_grid.h>          // PCL의 voxel grid 필터 관련 함수 포함
#include <numeric>                          // 수치 연산 관련 라이브러리 포함
#include <thread>                           // 멀티스레딩 관련 헤더
#include <chrono>                           // 시간 관련 함수 포함
#include <vtkInteractorStyleTrackballCamera.h> // VTK의 카메라 인터랙션 스타일 포함
#include <vtkPoints.h>                       // VTK 포인트 데이터 구조 포함
#include <vtkPolyData.h>                     // VTK 폴리데이터 관련 클래스 포함
#include <vtkVertexGlyphFilter.h>            // VTK의 정점 필터 포함
#include <vtkProperty.h>                     // VTK 객체의 속성 설정 관련 헤더
#include <vtkPolyDataMapper.h>               // VTK의 데이터 매퍼 포함
#include "DynamicObjectDetector.h"           // DynamicObjectDetector 클래스 포함

//  MapMatcher 클래스 생성자 - ROS2 지원 추가
#ifdef ROS2_ENABLED
MapMatcher::MapMatcher(const MapMatcherParams& params, std::shared_ptr<rclcpp::Node> node) 
#else
MapMatcher::MapMatcher(const MapMatcherParams& params) 
#endif
    : params_(params)
    , local_map_(params.submap_voxel_size, params.max_window_size)
    , enable_visualization_(false)
    , enable_dynamic_detection_(true)        //  기본값: 동적 감지 활성화
    , enable_history_based_detection_(true)  //  기본값: 히스토리 기반 감지 활성화
#ifdef ROS2_ENABLED
    , enable_ros2_publishing_(false)
    , ros2_node_(node)
#endif
{
    local_map_.setMaxFrames(params.max_window_size);

    matcher_ = FeatureLabelGICP(
        params.num_threads,
        params.registration_voxel_size,
        params.num_neighbors,
        params.max_correspondence_distance,
        params.min_points_per_label
    );
    
    // DynamicObjectDetector 파라미터 개선
    DynamicObjectDetector::Params detector_params;
    detector_params.voxel_size = 2.0f;
    detector_params.dynamic_threshold = 1.5f;
    detector_params.history_frames = 5;
    detector_params.min_points_per_label = params.min_points_per_label;
    dynamic_detector_ = DynamicObjectDetector(detector_params);
    
#ifdef ROS2_ENABLED
    if (ros2_node_) {
        setupROS2Publishers();
        std::cout << "🚀 MapMatcher 초기화 완료 (ROS2 지원)" << std::endl;
    } else {
        std::cout << "🚀 MapMatcher 초기화 완료 (로컬 모드)" << std::endl;
    }
#else
    std::cout << "🚀 MapMatcher 초기화 완료" << std::endl;
#endif
    
    std::cout << "  - 동적 객체 감지: " << (enable_dynamic_detection_ ? "활성화" : "비활성화") << std::endl;
    std::cout << "  - 히스토리 기반 감지: " << (enable_history_based_detection_ ? "활성화" : "비활성화") << std::endl;
    std::cout << "  - 시각화: " << (enable_visualization_ ? "활성화" : "비활성화") << std::endl;
#ifdef ROS2_ENABLED
    std::cout << "  - ROS2 발행: " << (enable_ros2_publishing_ ? "활성화" : "비활성화") << std::endl;
#endif
}

void MapMatcher::setVisualizationEnabled(bool enabled) {
    enable_visualization_ = enabled;
    std::cout << "🎨 시각화: " << (enabled ? "활성화" : "비활성화") << std::endl;
}

void MapMatcher::setDynamicDetectionEnabled(bool enabled) {
    enable_dynamic_detection_ = enabled;
    std::cout << "🔍 동적 객체 감지: " << (enabled ? "활성화" : "비활성화") << std::endl;
    
    if (!enabled) {
        // 동적 감지 비활성화 시 모든 동적 라벨 초기화
        dynamic_detector_.clearDynamicLabels();
        std::cout << "  - 기존 동적 라벨 목록 초기화됨" << std::endl;
    }
}

void MapMatcher::setHistoryBasedDetectionEnabled(bool enabled) {
    enable_history_based_detection_ = enabled;
    std::cout << "📚 히스토리 기반 감지: " << (enabled ? "활성화" : "비활성화") << std::endl;
    
    if (!enabled) {
        // 히스토리 기반 감지 비활성화 시 프레임 히스토리 초기화
        frame_window_.clear();
        dynamic_detector_.clearFrameHistory();
        std::cout << "  - 프레임 히스토리 초기화됨" << std::endl;
    }
}

//  ROS2 발행 활성화/비활성화 함수 추가
#ifdef ROS2_ENABLED
void MapMatcher::setROS2PublishingEnabled(bool enabled) {
    enable_ros2_publishing_ = enabled;
    std::cout << "📡 ROS2 발행: " << (enabled ? "활성화" : "비활성화") << std::endl;
}
#endif

// 새로운 프레임을 프레임 윈도우에 추가하는 함수
void MapMatcher::addFrame(const Frame& frame) {
    frame_window_.push_back(frame); // 프레임을 deque에 추가
    // 최대 윈도우 사이즈를 초과하면 오래된 프레임들을 제거
    if (frame_window_.size() > params_.max_window_size) {
        removeOldFrames();
    }
}

// 프레임 윈도우에서 오래된 프레임을 제거하는 함수
void MapMatcher::removeOldFrames() {
    // 프레임 윈도우 크기가 최대값보다 클 경우, 앞쪽(오래된) 프레임부터 제거
    while (frame_window_.size() > params_.max_window_size) {
        frame_window_.pop_front();
    }
}

// 코너와 서피스 포인트 클라우드, 그리고 pose를 이용해 새로운 프레임을 생성하는 함수
Frame MapMatcher::createFrame(
    const pcl::PointCloud<PointXYZIL>::Ptr& corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
    const Eigen::Matrix4f& pose) 
{
    Frame frame;
    frame.corners = corners;    // 코너 포인트 클라우드를 다운샘플링하여 저장
    frame.surfaces = surfaces;   // 서피스 포인트 클라우드를 다운샘플링하여 저장
    frame.pose = pose;                         // 프레임의 pose 저장
    return frame;                              // 생성된 프레임 반환
}

// 현재 pose가 keyframe인지 판단하는 함수
bool MapMatcher::isKeyframe(const Eigen::Matrix4f& current_pose) {
    // 프레임 윈도우가 비어있으면 첫 프레임이므로 keyframe으로 판단
    if (frame_window_.empty()) return true;
    
    // 마지막 저장된 프레임의 pose를 가져옴
    const auto& last_keyframe = frame_window_.back();
    
    // 현재 pose와 마지막 keyframe 사이의 위치 차이 계산
    Eigen::Vector3f position_diff(
        current_pose(0,3) - last_keyframe.pose(0,3),
        current_pose(1,3) - last_keyframe.pose(1,3),
        current_pose(2,3) - last_keyframe.pose(2,3)
    );

    // 만약 위치 차이가 최소 keyframe 거리보다 크면 keyframe으로 판단
    if (position_diff.norm() >= params_.min_keyframe_distance) {
        return true;
    }

    // 회전 차이 계산: 현재 회전 행렬과 마지막 회전 행렬의 차이 계산
    Eigen::Matrix3f current_rotation = current_pose.block<3,3>(0,0);
    Eigen::Matrix3f last_rotation = last_keyframe.pose.block<3,3>(0,0);
    Eigen::Matrix3f rotation_diff = current_rotation * last_rotation.transpose();
    
    // 회전 차이를 각도로 변환 (trace를 이용)
    float rotation_angle = std::acos((rotation_diff.trace() - 1.0f) / 2.0f);
    // 회전 각이 최소 threshold 이상이면 keyframe으로 판단
    return std::abs(rotation_angle) >= params_.min_keyframe_rotation;
}

// 현재 프레임의 코너 및 서피스 포인트 클라우드를 로컬 맵(서브맵)과 매칭하는 함수
FeatureLabelGICP::RegistrationResults MapMatcher::matchWithMap(
    const pcl::PointCloud<PointXYZIL>::Ptr& current_corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& current_surfaces,
    const Eigen::Matrix4f& initial_guess)
{
    auto start_time = std::chrono::steady_clock::now();
    
    FeatureLabelGICP::RegistrationResults results;
    
    if (frame_window_.empty()) {
        results.transformation = Eigen::Matrix4f::Identity();
        results.converged = true;
        return results;
    }

    // 초기 추정치에서 현재 위치 추출
    Eigen::Vector3f current_position(initial_guess(0,3), 
                                    initial_guess(1,3), 
                                    initial_guess(2,3));
    
    // 현재 프레임을 전역 좌표계로 변환
    pcl::PointCloud<PointXYZIL>::Ptr transformed_corners(new pcl::PointCloud<PointXYZIL>);
    pcl::PointCloud<PointXYZIL>::Ptr transformed_surfaces(new pcl::PointCloud<PointXYZIL>);
    pcl::transformPointCloud(*current_corners, *transformed_corners, initial_guess);
    pcl::transformPointCloud(*current_surfaces, *transformed_surfaces, initial_guess);
    
    // 로컬 맵 가져오기
    auto [local_map_corners, local_map_surfaces] = 
        local_map_.getLocalMap(current_position, params_.max_range);

    // 변환된 프레임과 로컬 맵 매칭
    results = matcher_.align(transformed_corners, local_map_corners, 
                           transformed_surfaces, local_map_surfaces);

    //  동적 객체 감지는 updateMap에서만 수행하도록 변경
    // (중복 제거)
 
    auto end_time = std::chrono::steady_clock::now();
    metrics_.matching_time += std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count() / 1000.0;
    
    return results;
}

// DynamicObjectDetector를 사용한 동적 객체 감지 함수
void MapMatcher::detectDynamicObjectsWithDetector(
    const pcl::PointCloud<PointXYZIL>::Ptr& current_corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& current_surfaces,
    const Eigen::Matrix4f& transform_current_to_map)
{
    auto start_time = std::chrono::steady_clock::now();
    
    // 코너와 서피스 포인트를 합친 전체 포인트 클라우드 생성
    pcl::PointCloud<PointXYZIL>::Ptr combined_cloud(new pcl::PointCloud<PointXYZIL>);
    *combined_cloud = *current_corners;
    *combined_cloud += *current_surfaces;

    // (수정) 마지막 프레임 pose를 가져와서 사용
    Eigen::Matrix4f last_pose = frame_window_.back().pose;
    
    // DynamicObjectDetector에 현재 프레임 전달하여 처리
    dynamic_detector_.processFrame(combined_cloud, last_pose, transform_current_to_map);
    
    // 동적 라벨 목록 가져오기
    const auto& dynamic_labels = dynamic_detector_.getDynamicLabels();
    
    // 기존의 동적 라벨 집합 업데이트
    dynamic_labels_.clear();
    for (const auto& label : dynamic_labels) {
        dynamic_labels_.insert(label);
    }
    
    // 디버깅 정보 출력
    std::cout << "\n=== Dynamic Object Detection Results ===\n";
    std::cout << "Detected " << dynamic_labels.size() << " dynamic labels\n";
    dynamic_detector_.printDynamicLabels();
    
    auto end_time = std::chrono::steady_clock::now();
    double detection_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count() / 1000.0;
    std::cout << "Dynamic detection time: " << detection_time << "s\n";
    std::cout << "=======================================\n";
}

// MapMatcher.cpp에 아래 함수 추가
void MapMatcher::logLabelMotionData(
    const std::map<uint32_t, float>& label_errors,
    const std::map<uint32_t, int>& label_counts,
    float global_avg_error,
    float dynamic_threshold)
{
    // 타임스탬프 또는 프레임 ID 생성
    auto now = std::chrono::system_clock::now();
    auto timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count();
    
    // JSON 파일 경로 설정
    std::string filePath = "label_motion_data.json";
    
    // 파일이 존재하지 않으면 새로 생성
    bool fileExists = std::ifstream(filePath).good();
    
    std::ofstream jsonFile;
    if (!fileExists) {
        // 새 파일 생성 - 배열 시작
        jsonFile.open(filePath);
        jsonFile << "[\n";
    } else {
        // 기존 파일에 추가 - 마지막 "]" 제거 후 추가
        std::string fileContent;
        std::ifstream inFile(filePath);
        std::stringstream buffer;
        buffer << inFile.rdbuf();
        fileContent = buffer.str();
        inFile.close();
        
        // 마지막 "]" 제거
        fileContent = fileContent.substr(0, fileContent.rfind("]"));
        
        jsonFile.open(filePath);
        jsonFile << fileContent;
        // 기존 데이터가 있으면 쉼표 추가
        if (fileContent.find("{") != std::string::npos) {
            jsonFile << ",\n";
        }
    }
    
    // 현재 프레임 데이터 로깅
    jsonFile << "  {\n";
    jsonFile << "    \"frameId\": " << metrics_.frame_count << ",\n";
    jsonFile << "    \"timestamp\": " << timestamp << ",\n";
    jsonFile << "    \"globalAvgError\": " << global_avg_error << ",\n";
    jsonFile << "    \"dynamicThreshold\": " << dynamic_threshold << ",\n";
    jsonFile << "    \"labels\": [\n";
    
    // 레이블별 데이터 로깅
    bool firstLabel = true;
    for (auto& [label, total_error] : label_errors) {
        int count = label_counts.at(label);
        if (count > params_.min_points_per_label) {
            float avg_error = total_error / count;
            
            if (!firstLabel) jsonFile << ",\n";
            firstLabel = false;
            
            jsonFile << "      {\n";
            jsonFile << "        \"id\": " << label << ",\n";
            jsonFile << "        \"error\": " << avg_error << ",\n";
            jsonFile << "        \"count\": " << count << ",\n";
            jsonFile << "        \"isDynamic\": " << (dynamic_labels_.find(label) != dynamic_labels_.end() ? "true" : "false") << "\n";
            jsonFile << "      }";
        }
    }
    
    jsonFile << "\n    ]\n  }\n]";
    jsonFile.close();
}

void MapMatcher::visualizeRegistration(
    const pcl::PointCloud<PointXYZIL>::Ptr& current_cloud,
    const pcl::PointCloud<PointXYZIL>::Ptr& map_cloud,
    const Eigen::Matrix4f& transform)
{
    if (!renderer || !renderWindow) return;
    
    renderer->RemoveAllViewProps();
    
    // 1. 변환된 현재 프레임 (빨간색)
    pcl::PointCloud<PointXYZIL>::Ptr transformed_cloud(new pcl::PointCloud<PointXYZIL>);
    pcl::transformPointCloud(*current_cloud, *transformed_cloud, transform);
    auto current_actor = createCloudActor(transformed_cloud, 1.0, 0.0, 0.0);
    renderer->AddActor(current_actor);
    
    // 2. 서브맵 (녹색)
    auto map_actor = createCloudActor(map_cloud, 0.0, 1.0, 0.0);
    renderer->AddActor(map_actor);
    
    //  등록 결과 시각화도 현재 위치 따라가기
    Eigen::Vector3f current_position(0, 0, 0);
    if (!frame_window_.empty()) {
        const auto& last_frame = frame_window_.back();
        current_position = Eigen::Vector3f(
            last_frame.pose(0,3), 
            last_frame.pose(1,3), 
            last_frame.pose(2,3)
        );
    }
    
    auto camera = renderer->GetActiveCamera();
    float height_offset = 100.0f;    // 높이 증가
    float distance_offset = 80.0f;   // 거리 증가
    
    //  차량을 딱 수직 위에서 내려다보기 (등록 시각화)
    camera->SetPosition(
        current_position.x(),
        current_position.y(),
        current_position.z() + 100.0f
    );
    camera->SetFocalPoint(
        current_position.x(),
        current_position.y(),
        current_position.z()
    );
    camera->SetViewUp(0.0, 1.0, 0.0);
    camera->SetFocalPoint(current_position.x(), current_position.y(), current_position.z());
    camera->SetViewUp(0.0, 0.0, 1.0);
    
    renderWindow->Render();
    renderWindowInteractor->Start();
}

// 맵 업데이트: 새로운 프레임을 추가하고, 조건에 따라 서브맵 업데이트 및 시각화 업데이트 수행
void MapMatcher::updateMap(
    const pcl::PointCloud<PointXYZIL>::Ptr& corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
    const Eigen::Matrix4f& pose)
{
    auto start_time = std::chrono::steady_clock::now();
    
    // 프레임 레이트 계산
    if (metrics_.frame_count > 0) {
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            start_time - metrics_.last_frame_time).count() / 1000.0;
        metrics_.current_fps = 1.0 / elapsed;
    }
    metrics_.last_frame_time = start_time;
    metrics_.frame_count++;
    
    // 필터링된 포인트 클라우드 초기화
    pcl::PointCloud<PointXYZIL>::Ptr filtered_corners(new pcl::PointCloud<PointXYZIL>);
    pcl::PointCloud<PointXYZIL>::Ptr filtered_surfaces(new pcl::PointCloud<PointXYZIL>);
    
    //  동적 객체 감지 옵션 확인
    if (enable_dynamic_detection_ && enable_history_based_detection_ && frame_window_.size() >= 5) {
        std::cout << "🔍 히스토리 기반 동적 객체 감지 수행" << std::endl;
        
        auto dynamic_detection_start = std::chrono::steady_clock::now();
        
        // 현재 프레임의 모든 포인트를 합침
        pcl::PointCloud<PointXYZIL>::Ptr current_combined(new pcl::PointCloud<PointXYZIL>);
        *current_combined = *corners;
        *current_combined += *surfaces;
        
        // DynamicObjectDetector에 현재 프레임 전달
        dynamic_detector_.processFrame(current_combined, pose, Eigen::Matrix4f::Identity());
        
        // 동적 객체 감지 결과를 바탕으로 필터링
        filterDynamicObjects(corners, surfaces, filtered_corners, filtered_surfaces);
        
        auto dynamic_detection_end = std::chrono::steady_clock::now();
        double detection_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            dynamic_detection_end - dynamic_detection_start).count() / 1000.0;
        
        std::cout << " 동적 객체 감지 시간: " << detection_time << "초" << std::endl;
        dynamic_detector_.printDynamicLabels();
        
    } else {
        // 동적 감지 비활성화 또는 히스토리 부족 - 모든 포인트 사용
        *filtered_corners = *corners;
        *filtered_surfaces = *surfaces;
        
        if (!enable_dynamic_detection_) {
            std::cout << " 동적 객체 감지 비활성화 - 모든 포인트 사용" << std::endl;
        } else if (!enable_history_based_detection_) {
            std::cout << " 히스토리 기반 감지 비활성화 - 모든 포인트 사용" << std::endl;
        } else {
            std::cout << " 프레임 히스토리 부족 - 동적 객체 감지 건너뛰기 (" 
                      << frame_window_.size() << "/5)" << std::endl;
        }
    }
    
 
    Frame new_frame = createFrame(filtered_corners, filtered_surfaces, pose);
    addFrame(new_frame);
    
    // 서브맵 업데이트
    auto map_update_start = std::chrono::steady_clock::now();
    local_map_.addPointCloud(filtered_corners, filtered_surfaces, pose);
    auto map_update_end = std::chrono::steady_clock::now();
    
    metrics_.map_update_time += std::chrono::duration_cast<std::chrono::milliseconds>(
        map_update_end - map_update_start).count() / 1000.0;
    
    // 시각화 업데이트 (필요시)
    auto vis_start = std::chrono::steady_clock::now();
    if (enable_visualization_) {
        updateVisualization();
        updateVoxelVisualization();
    }
    auto vis_end = std::chrono::steady_clock::now();
    
    metrics_.visualization_time += std::chrono::duration_cast<std::chrono::milliseconds>(
        vis_end - vis_start).count() / 1000.0;
    
    printPerformanceInfo();
}

// 새로운 필터링 함수 추가
void MapMatcher::filterDynamicObjects(
    const pcl::PointCloud<PointXYZIL>::Ptr& input_corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& input_surfaces,
    pcl::PointCloud<PointXYZIL>::Ptr& filtered_corners,
    pcl::PointCloud<PointXYZIL>::Ptr& filtered_surfaces)
{
    // DynamicObjectDetector의 filterDynamicPoints 사용
    filtered_corners = dynamic_detector_.filterDynamicPoints(input_corners);
    filtered_surfaces = dynamic_detector_.filterDynamicPoints(input_surfaces);
    
    // 필터링 통계 출력
    size_t removed_corners = input_corners->size() - filtered_corners->size();
    size_t removed_surfaces = input_surfaces->size() - filtered_surfaces->size();
    
    std::cout << "동적 객체 필터링 결과:" << std::endl;
    std::cout << "  - 코너: " << removed_corners << " / " << input_corners->size() 
              << " 제거 (" << (100.0f * removed_corners / input_corners->size()) << "%)" << std::endl;
    std::cout << "  - 서피스: " << removed_surfaces << " / " << input_surfaces->size() 
              << " 제거 (" << (100.0f * removed_surfaces / input_surfaces->size()) << "%)" << std::endl;
}

// VTK 기반의 시각화 초기화 함수
void MapMatcher::initializeVisualizer() {
    // 렌더러 객체 생성 및 배경색 설정
    renderer = vtkSmartPointer<vtkRenderer>::New();
    renderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    renderWindow->AddRenderer(renderer);
    renderWindow->SetSize(1200, 800); // 창 크기 설정
    
    // 렌더 윈도우 인터랙터 생성 및 연결
    renderWindowInteractor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    renderWindowInteractor->SetRenderWindow(renderWindow);

    // 트랙볼 카메라 인터랙션 스타일 설정
    auto style = vtkSmartPointer<vtkInteractorStyleTrackballCamera>::New();
    renderWindowInteractor->SetInteractorStyle(style);
    
    // 인터랙터 초기화 및 렌더러 배경색 설정
    renderWindowInteractor->Initialize();
    renderer->SetBackground(0.0, 0.0, 0.0); // 검정색 배경
}

void MapMatcher::updateVisualization() {
    if (!renderer || !renderWindow) return;
    
    // 기존 포인트 클라우드 액터들만 제거 (격자, 축은 유지)
    for (auto& [key, actor] : mapActors) {
        renderer->RemoveActor(actor);
    }
    mapActors.clear();
    
    // 현재 위치 계산
    Eigen::Vector3f current_position(0, 0, 0);
    if (!frame_window_.empty()) {
        const auto& last_frame = frame_window_.back();
        current_position = Eigen::Vector3f(
            last_frame.pose(0,3), 
            last_frame.pose(1,3), 
            last_frame.pose(2,3)
        );
    }
    
    // 로컬 맵 포인트 클라우드 가져오기
    auto [local_corners, local_surfaces] = local_map_.getLocalMap(current_position, params_.max_range);
    
    // 라벨별로 포인트 클라우드 분류
    std::map<uint32_t, pcl::PointCloud<PointXYZIL>::Ptr> corner_label_clouds;
    std::map<uint32_t, pcl::PointCloud<PointXYZIL>::Ptr> surface_label_clouds;
    
    // 코너 포인트 분류
    for (const auto& point : local_corners->points) {
        if (corner_label_clouds.find(point.label) == corner_label_clouds.end()) {
            corner_label_clouds[point.label].reset(new pcl::PointCloud<PointXYZIL>);
        }
        corner_label_clouds[point.label]->points.push_back(point);
    }
    
    // 서피스 포인트 분류
    for (const auto& point : local_surfaces->points) {
        if (surface_label_clouds.find(point.label) == surface_label_clouds.end()) {
            surface_label_clouds[point.label].reset(new pcl::PointCloud<PointXYZIL>);
        }
        surface_label_clouds[point.label]->points.push_back(point);
    }
    
    // 각 라벨별로 코너 포인트 클라우드를 시각화
    for (const auto& [label, cloud] : corner_label_clouds) {
        const Eigen::Vector3d& color = ColorConfig::getColor(label);
        std::string actor_key = "corner_" + std::to_string(label);
        mapActors[actor_key] = createCloudActor(cloud, color[0], color[1], color[2]);
        renderer->AddActor(mapActors[actor_key]);
    }

    // 각 라벨별로 서피스 포인트 클라우드를 시각화
    for (const auto& [label, cloud] : surface_label_clouds) {
        const Eigen::Vector3d& color = ColorConfig::getColor(label);
        std::string actor_key = "surface_" + std::to_string(label);
        mapActors[actor_key] = createCloudActor(cloud, color[0], color[1], color[2]);
        renderer->AddActor(mapActors[actor_key]);
    }
    
    //  차량을 딱 수직 위에서 내려다보기 (탑다운 뷰)
    auto camera = renderer->GetActiveCamera();
    float height_offset = 300.0f;     // 차량 위로 올라갈 높이
    
    // 카메라 위치: 차량 정확히 위에
    camera->SetPosition(
        current_position.x(),                     // X 위치 (차량과 동일)
        current_position.y(),                     // Y 위치 (차량과 동일)
        current_position.z() + height_offset     // Z 위치 (차량 위쪽)
    );
    
    // 카메라가 차량을 수직으로 내려다보도록 설정
    camera->SetFocalPoint(
        current_position.x(),                     // 차량 X 위치
        current_position.y(),                     // 차량 Y 위치  
        current_position.z()                      // 차량 Z 위치
    );
    
    camera->SetViewUp(0.0, 1.0, 0.0);  // Y축이 위쪽 (탑다운 뷰용)
    
    renderWindow->Render();
}


// 시각화 창을 실행하는 함수 (인터랙션 시작)
void MapMatcher::startVisualization() {
    renderWindowInteractor->Start();
}

// 주어진 포인트 클라우드와 색상을 기반으로 VTK 액터(시각화 객체)를 생성하는 함수
vtkSmartPointer<vtkActor> MapMatcher::createCloudActor(
    const pcl::PointCloud<PointXYZIL>::Ptr& cloud,
    double r, double g, double b)
{
    // vtkPoints 객체 생성 후 각 포인트를 추가
    auto points = vtkSmartPointer<vtkPoints>::New();
    for (const auto& point : cloud->points) {
        points->InsertNextPoint(point.x, point.y, point.z);
    }
    
    // 포인트로 구성된 vtkPolyData 생성
    auto polyData = vtkSmartPointer<vtkPolyData>::New();
    polyData->SetPoints(points);
    
    // 정점 필터를 적용하여 점 데이터를 glyph 형식으로 변환
    auto vertexFilter = vtkSmartPointer<vtkVertexGlyphFilter>::New();
    vertexFilter->SetInputData(polyData);
    vertexFilter->Update();
    
    // vtkPolyDataMapper를 이용해 데이터를 매핑
    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputConnection(vertexFilter->GetOutputPort());
    
    // vtkActor 생성 후 매퍼와 색상, 포인트 크기 설정
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetColor(r, g, b); // 지정된 색상 적용
    actor->GetProperty()->SetPointSize(2);   // 포인트 사이즈 설정
    
    return actor; // 생성된 액터 반환
}

void MapMatcher::printPerformanceInfo() {
    double total_time = metrics_.map_update_time + metrics_.matching_time + metrics_.visualization_time;
    
    // 각 단계별 FPS 계산
    double map_update_fps = metrics_.frame_count / metrics_.map_update_time;
    double matching_fps = metrics_.frame_count / metrics_.matching_time;
    double visualization_fps = metrics_.visualization_time > 0 ? metrics_.frame_count / metrics_.visualization_time : 0;
    double total_fps = metrics_.frame_count / total_time;
    
    std::cout << "\n=== Performance Metrics (FPS) ===" << std::endl;
    std::cout << "Current FPS: " << metrics_.current_fps << std::endl;
    std::cout << "Average FPS: " << total_fps << std::endl;
    std::cout << "Frame count: " << metrics_.frame_count << std::endl;
    std::cout << "Map update: " << map_update_fps << " FPS (" << metrics_.map_update_time * 1000 / metrics_.frame_count << " ms/frame)" << std::endl;
    std::cout << "Matching: " << matching_fps << " FPS (" << metrics_.matching_time * 1000 / metrics_.frame_count << " ms/frame)" << std::endl;
    std::cout << "Visualization: " << visualization_fps << " FPS (" << metrics_.visualization_time * 1000 / metrics_.frame_count << " ms/frame)" << std::endl;
    std::cout << "===================================" << std::endl;
}

void MapMatcher::initializeVoxelVisualizer() {
    voxelRenderer = vtkSmartPointer<vtkRenderer>::New();
    voxelRenderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    voxelRenderWindow->AddRenderer(voxelRenderer);
    voxelRenderWindow->SetSize(1200, 800);
    voxelRenderWindow->SetWindowName("Voxel Visualization");
    
    voxelInteractor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    voxelInteractor->SetRenderWindow(voxelRenderWindow);

    auto style = vtkSmartPointer<vtkInteractorStyleTrackballCamera>::New();
    voxelInteractor->SetInteractorStyle(style);
    
    voxelInteractor->Initialize();
    voxelRenderer->SetBackground(0.0, 0.0, 0.0);
}

void MapMatcher::updateVoxelVisualization() {
    if (!voxelRenderer || !voxelRenderWindow) return;
    
    voxelRenderer->RemoveAllViewProps();
    dynamic_detector_.visualizeVoxelGroups(voxelRenderer);
    
    // 현재 위치 계산
    Eigen::Vector3f current_position(0, 0, 0);
    if (!frame_window_.empty()) {
        const auto& last_frame = frame_window_.back();
        current_position = Eigen::Vector3f(
            last_frame.pose(0,3), 
            last_frame.pose(1,3), 
            last_frame.pose(2,3)
        );
    }
    
    auto camera = voxelRenderer->GetActiveCamera();
    float height_offset = 300.0f;
    
    // 카메라 설정 (한 번씩만!)
    camera->SetPosition(
        current_position.x(),
        current_position.y(),
        current_position.z() + height_offset
    );
    camera->SetFocalPoint(
        current_position.x(),
        current_position.y(),
        current_position.z()
    );
    camera->SetViewUp(0.0, 1.0, 0.0);  // Y축만 사용
    
    voxelRenderWindow->Render();
}

//  시각화 활성화 상태 확인 함수
bool MapMatcher::isVisualizationEnabled() const {
    return enable_visualization_;
}

//  Non-blocking 시각화 업데이트 함수
void MapMatcher::updateVisualizationNonBlocking() {
    if (!renderer || !renderWindow || !enable_visualization_) return;
    
    updateVisualization();
    
    // 단순 렌더링만 수행
    renderWindow->Render();
}

//  ===== ROS2 관련 함수들 추가 =====
#ifdef ROS2_ENABLED

// ROS2 퍼블리셔 설정
void MapMatcher::setupROS2Publishers() {
    if (!ros2_node_) return;
    
    // QoS 설정 (RVIZ 호환성을 위해)
    auto qos = rclcpp::QoS(rclcpp::KeepLast(10));
    qos.best_effort();
    qos.durability_volatile();
    
    // 기존 퍼블리셔들
    corners_pub_ = ros2_node_->create_publisher<sensor_msgs::msg::PointCloud2>(
        "/liom/corners", qos);
    surfaces_pub_ = ros2_node_->create_publisher<sensor_msgs::msg::PointCloud2>(
        "/liom/surfaces", qos);
    local_map_pub_ = ros2_node_->create_publisher<sensor_msgs::msg::PointCloud2>(
        "/liom/local_map", qos);
    pose_pub_ = ros2_node_->create_publisher<geometry_msgs::msg::PoseStamped>(
        "/liom/current_pose", qos);
    dynamic_labels_pub_ = ros2_node_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/liom/dynamic_labels", qos);
    
    // 🛤️ 궤적 퍼블리셔 추가
    trajectory_pub_ = ros2_node_->create_publisher<nav_msgs::msg::Path>(
        "/liom/trajectory", qos);
    
    // TF2 브로드캐스터 초기화
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(ros2_node_);
    
    std::cout << "✅ ROS2 퍼블리셔 설정 완료" << std::endl;
    std::cout << "  - 토픽 목록:" << std::endl;
    std::cout << "    /liom/corners" << std::endl;
    std::cout << "    /liom/surfaces" << std::endl;
    std::cout << "    /liom/local_map" << std::endl;
    std::cout << "    /liom/current_pose" << std::endl;
    std::cout << "    /liom/dynamic_labels" << std::endl;
    std::cout << "    /liom/trajectory" << std::endl;  // 🛤️ 궤적 토픽 추가
}

// ROS2 토픽 발행 함수
void MapMatcher::publishToROS2(
    const pcl::PointCloud<PointXYZIL>::Ptr& corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
    const Eigen::Matrix4f& pose,
    int frame_id)
{
    if (!enable_ros2_publishing_ || !ros2_node_) return;
    
    // 타임스탬프 생성
    auto timestamp = ros2_node_->now();
    std::string frame_name = "map";
    std::string base_frame = "base_link";
    
    // 기존 발행들...
    // 1. 코너 포인트 클라우드 발행
    if (corners_pub_->get_subscription_count() > 0) {
        auto corners_msg = convertToROS2PointCloud(corners, frame_name);
        corners_msg.header.stamp = timestamp;
        corners_pub_->publish(corners_msg);
    }
    
    // 2. 서피스 포인트 클라우드 발행
    if (surfaces_pub_->get_subscription_count() > 0) {
        auto surfaces_msg = convertToROS2PointCloud(surfaces, frame_name);
        surfaces_msg.header.stamp = timestamp;
        surfaces_pub_->publish(surfaces_msg);
    }
    
    // 3. 로컬 맵 발행
    if (local_map_pub_->get_subscription_count() > 0) {
        Eigen::Vector3f current_position(pose(0,3), pose(1,3), pose(2,3));
        auto [local_corners, local_surfaces] = local_map_.getLocalMap(current_position, params_.max_range);
        
        pcl::PointCloud<PointXYZIL>::Ptr combined_map(new pcl::PointCloud<PointXYZIL>);
        *combined_map = *local_corners;
        *combined_map += *local_surfaces;
        
        auto map_msg = convertToROS2PointCloud(combined_map, frame_name);
        map_msg.header.stamp = timestamp;
        local_map_pub_->publish(map_msg);
    }
    
    // 4. 현재 포즈 발행
    if (pose_pub_->get_subscription_count() > 0) {
        auto pose_msg = eigenToROS2Pose(pose, frame_name);
        pose_msg.header.stamp = timestamp;
        pose_pub_->publish(pose_msg);
    }
    
    // 🛤️ 5. 궤적 발행 (새로 추가)
    if (trajectory_pub_->get_subscription_count() > 0) {
        // 현재 포즈를 궤적에 추가
        geometry_msgs::msg::PoseStamped pose_stamped = eigenToROS2Pose(pose, frame_name);
        pose_stamped.header.stamp = timestamp;
        trajectory_path_.poses.push_back(pose_stamped);
        
        // 궤적이 너무 길어지지 않도록 제한 (최대 1000개 포인트)
        if (trajectory_path_.poses.size() > 1000) {
            trajectory_path_.poses.erase(trajectory_path_.poses.begin());
        }
        
        // 궤적 헤더 설정
        trajectory_path_.header.stamp = timestamp;
        trajectory_path_.header.frame_id = frame_name;
        
        // 궤적 발행
        trajectory_pub_->publish(trajectory_path_);
    }
    
    // 6. 동적 라벨 마커 발행
    if (dynamic_labels_pub_->get_subscription_count() > 0) {
        auto markers_msg = createDynamicLabelsMarkers();
        for (auto& marker : markers_msg.markers) {
            marker.header.stamp = timestamp;
            marker.header.frame_id = frame_name;
        }
        dynamic_labels_pub_->publish(markers_msg);
    }
    
    // 7. TF 변환 발행
    geometry_msgs::msg::TransformStamped transform_stamped;
    transform_stamped.header.stamp = timestamp;
    transform_stamped.header.frame_id = frame_name;
    transform_stamped.child_frame_id = base_frame;
    
    // 위치 설정
    transform_stamped.transform.translation.x = pose(0,3);
    transform_stamped.transform.translation.y = pose(1,3);
    transform_stamped.transform.translation.z = pose(2,3);
    
    // 회전 행렬을 쿼터니언으로 변환
    Eigen::Matrix3f rotation_matrix = pose.block<3,3>(0,0);
    Eigen::Quaternionf quat(rotation_matrix);
    transform_stamped.transform.rotation.x = quat.x();
    transform_stamped.transform.rotation.y = quat.y();
    transform_stamped.transform.rotation.z = quat.z();
    transform_stamped.transform.rotation.w = quat.w();
    
    tf_broadcaster_->sendTransform(transform_stamped);
}

// PCL을 ROS2 PointCloud2로 변환
sensor_msgs::msg::PointCloud2 MapMatcher::convertToROS2PointCloud(
    const pcl::PointCloud<PointXYZIL>::Ptr& cloud,
    const std::string& frame_id)
{
    // RGB 색상이 포함된 포인트 클라우드 생성
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
    
    for (const auto& point : cloud->points) {
        pcl::PointXYZRGB colored_point;
        colored_point.x = point.x;
        colored_point.y = point.y;
        colored_point.z = point.z;
        
        // ColorConfig에서 정확한 색상 가져오기
        const Eigen::Vector3d& color = ColorConfig::getColor(point.label);
        colored_point.r = static_cast<uint8_t>(color[0] * 255.0);
        colored_point.g = static_cast<uint8_t>(color[1] * 255.0);
        colored_point.b = static_cast<uint8_t>(color[2] * 255.0);
        
        colored_cloud->points.push_back(colored_point);
    }
    
    colored_cloud->width = colored_cloud->points.size();
    colored_cloud->height = 1;
    colored_cloud->is_dense = true;
    
    sensor_msgs::msg::PointCloud2 ros_cloud;
    pcl::toROSMsg(*colored_cloud, ros_cloud);
    ros_cloud.header.frame_id = frame_id;
    return ros_cloud;
}

// Eigen 포즈를 ROS2 PoseStamped로 변환
geometry_msgs::msg::PoseStamped MapMatcher::eigenToROS2Pose(
    const Eigen::Matrix4f& pose,
    const std::string& frame_id)
{
    geometry_msgs::msg::PoseStamped pose_msg;
    pose_msg.header.frame_id = frame_id;
    
    // 위치 설정
    pose_msg.pose.position.x = pose(0,3);
    pose_msg.pose.position.y = pose(1,3);
    pose_msg.pose.position.z = pose(2,3);
    
    // 회전 행렬을 쿼터니언으로 변환
    Eigen::Matrix3f rotation_matrix = pose.block<3,3>(0,0);
    Eigen::Quaternionf quat(rotation_matrix);
    pose_msg.pose.orientation.x = quat.x();
    pose_msg.pose.orientation.y = quat.y();
    pose_msg.pose.orientation.z = quat.z();
    pose_msg.pose.orientation.w = quat.w();
    
    return pose_msg;
}

// 동적 라벨을 RVIZ 마커로 변환
visualization_msgs::msg::MarkerArray MapMatcher::createDynamicLabelsMarkers()
{
    visualization_msgs::msg::MarkerArray marker_array;
    
    int marker_id = 0;
    for (const auto& label : dynamic_labels_) {
        visualization_msgs::msg::Marker marker;
        marker.header.frame_id = "map";
        marker.ns = "dynamic_labels";
        marker.id = marker_id++;
        marker.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        marker.action = visualization_msgs::msg::Marker::ADD;
        
        // 라벨 위치는 대략적으로 설정 (실제 구현에서는 라벨별 중심점 계산)
        marker.pose.position.x = 0.0;
        marker.pose.position.y = 0.0;
        marker.pose.position.z = 5.0 + marker_id * 2.0;  // 높이를 다르게 설정
        marker.pose.orientation.w = 1.0;
        
        // 마커 스케일
        marker.scale.z = 2.0;
        
        // 빨간색으로 설정 (동적 객체)
        marker.color.r = 1.0;
        marker.color.g = 0.0;
        marker.color.b = 0.0;
        marker.color.a = 1.0;
        
        // 텍스트 내용
        marker.text = "Dynamic Label: " + std::to_string(label);
        
        marker_array.markers.push_back(marker);
    }
    
    return marker_array;
}

#endif  // ROS2_ENABLED













