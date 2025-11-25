#pragma once

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/search/kdtree.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <deque>
#include <map>
#include <set>
#include <chrono>
#include <Eigen/Dense>
#include <vtkSmartPointer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkActor.h>
#include <vtkFollower.h>
#include <vtkVectorText.h>
#include <vtkCamera.h>  
#include "LocalMap.h"
#include "FeatureLabelGICP.h"
#include "DynamicObjectDetector.h"
#include <memory>

// ROS2 관련 헤더 (조건부 포함)
#ifdef ROS2_ENABLED
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/path.hpp> 
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <tf2_ros/transform_broadcaster.h>
// #include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#endif

// Frame 구조체 정의
struct Frame {
    pcl::PointCloud<PointXYZIL>::Ptr corners;
    pcl::PointCloud<PointXYZIL>::Ptr surfaces;
    Eigen::Matrix4f pose;
    
    Frame() {
        corners.reset(new pcl::PointCloud<PointXYZIL>());
        surfaces.reset(new pcl::PointCloud<PointXYZIL>());
        pose = Eigen::Matrix4f::Identity();
    }
};

// MapMatcher 파라미터 구조체
struct MapMatcherParams {
    double max_range = 100.0;
    int min_points_per_label = 10;
    double max_correspondence_distance = 1.0;
    int max_iterations = 30;
    int num_threads = 8;
    int num_neighbors = 20;
    size_t max_window_size = 5;
    
    float min_keyframe_distance = 0.3f;
    float min_keyframe_rotation = 0.1f;
    float error_ratio_threshold = 1.2f;

    double submap_voxel_size = 0.2f;
    double registration_voxel_size = 0.6f;
};

// MapMatcher 클래스 정의
class MapMatcher {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    
    //  ROS2 노드를 받는 생성자 추가
#ifdef ROS2_ENABLED
    MapMatcher(const MapMatcherParams& params = MapMatcherParams(), 
               std::shared_ptr<rclcpp::Node> node = nullptr);
#else
    MapMatcher(const MapMatcherParams& params = MapMatcherParams());
#endif

    void addFrame(const Frame& frame);

    Frame createFrame(
        const pcl::PointCloud<PointXYZIL>::Ptr& corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
        const Eigen::Matrix4f& pose
    );

    bool isKeyframe(const Eigen::Matrix4f& current_pose);

    FeatureLabelGICP::RegistrationResults matchWithMap(
        const pcl::PointCloud<PointXYZIL>::Ptr& current_corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& current_surfaces,
        const Eigen::Matrix4f& initial_guess
    );

    void updateMap(
        const pcl::PointCloud<PointXYZIL>::Ptr& corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
        const Eigen::Matrix4f& pose
    );

    // VTK 시각화 함수들
    void initializeVisualizer();
    void updateVisualization();
    void initializeVoxelVisualizer();
    void updateVoxelVisualization();
    void startVisualization();
    void spinOnce(int delay_ms = 100);

    // 로깅 및 설정 함수들
    void logLabelMotionData(
        const std::map<uint32_t, float>& label_errors,
        const std::map<uint32_t, int>& label_counts,
        float global_avg_error,
        float dynamic_threshold
    );

    void setVisualizationEnabled(bool enabled);
    void setDynamicDetectionEnabled(bool enabled);
    void setHistoryBasedDetectionEnabled(bool enabled);
    
    bool isVisualizationEnabled() const;
    void updateVisualizationNonBlocking();

    //  ROS2 토픽 발행 관련 함수들
#ifdef ROS2_ENABLED
    void setROS2PublishingEnabled(bool enabled);
    void publishToROS2(
        const pcl::PointCloud<PointXYZIL>::Ptr& corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& surfaces,
        const Eigen::Matrix4f& pose,
        int frame_id
    );
    void setupROS2Publishers();
#endif

private:
    void removeOldFrames();

    void detectDynamicObjectsWithDetector(
        const pcl::PointCloud<PointXYZIL>::Ptr& current_corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& current_surfaces,
        const Eigen::Matrix4f& transform_current_to_map
    );

    vtkSmartPointer<vtkActor> createCloudActor(
        const pcl::PointCloud<PointXYZIL>::Ptr& cloud,
        double r, double g, double b
    );

    vtkSmartPointer<vtkActor> addTextLabel(
        const std::string& text, 
        double x, double y, double z,
        double r, double g, double b
    );

    void visualizeRegistration(
        const pcl::PointCloud<PointXYZIL>::Ptr& current_cloud,
        const pcl::PointCloud<PointXYZIL>::Ptr& map_cloud,
        const Eigen::Matrix4f& transform
    );

    void HSVtoRGB(float h, float s, float v, float& r, float& g, float& b);
    void printPerformanceInfo();

    void addCoordinateAxes();
    void addGridPlane();
    void addInfoDisplay();
    void setupCameraAndLighting();
    void updateInfoDisplay();
    
    void filterDynamicObjects(
        const pcl::PointCloud<PointXYZIL>::Ptr& input_corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& input_surfaces,
        pcl::PointCloud<PointXYZIL>::Ptr& filtered_corners,
        pcl::PointCloud<PointXYZIL>::Ptr& filtered_surfaces);

#ifdef ROS2_ENABLED
    // ROS2 관련 private 함수들
    visualization_msgs::msg::MarkerArray createDynamicLabelsMarkers();
    sensor_msgs::msg::PointCloud2 convertToROS2PointCloud(
        const pcl::PointCloud<PointXYZIL>::Ptr& cloud,
        const std::string& frame_id
    );
    geometry_msgs::msg::PoseStamped eigenToROS2Pose(
        const Eigen::Matrix4f& pose,
        const std::string& frame_id
    );
#endif

    // 멤버 변수
    LocalMap local_map_;
    FeatureLabelGICP matcher_;
    MapMatcherParams params_;
    std::deque<Frame> frame_window_;
    DynamicObjectDetector dynamic_detector_;

    std::set<uint32_t> dynamic_labels_;

    // VTK 시각화 관련 변수
    vtkSmartPointer<vtkRenderer> renderer;
    vtkSmartPointer<vtkRenderWindow> renderWindow;
    vtkSmartPointer<vtkRenderWindowInteractor> renderWindowInteractor;
    std::map<std::string, vtkSmartPointer<vtkActor>> mapActors;

    vtkSmartPointer<vtkRenderer> voxelRenderer;
    vtkSmartPointer<vtkRenderWindow> voxelRenderWindow;
    vtkSmartPointer<vtkRenderWindowInteractor> voxelInteractor;
    
    // 설정 플래그들
    bool enable_visualization_;  
    bool enable_dynamic_detection_; 
    bool enable_history_based_detection_;

#ifdef ROS2_ENABLED
    bool enable_ros2_publishing_;
    std::shared_ptr<rclcpp::Node> ros2_node_;
    
    // ROS2 퍼블리셔들
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr corners_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr surfaces_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr local_map_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr dynamic_labels_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr trajectory_pub_; 
    nav_msgs::msg::Path trajectory_path_; 
    
    // TF2 브로드캐스터
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
#endif
    
    // 성능 측정 관련 변수
    struct {
        double map_update_time{0.0};
        double matching_time{0.0};
        double visualization_time{0.0};
        std::chrono::steady_clock::time_point last_frame_time;
        int frame_count{0};
        double current_fps{0.0};
    } metrics_;
};
