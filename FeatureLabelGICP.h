#pragma once

// PCL 사용자 정의 포인트 타입을 위한 매크로
#define PCL_NO_PRECOMPILE

// PCL과 Eigen 관련 헤더
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <Eigen/Core>
#include <Eigen/Dense>

// small_gicp 관련 헤더
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <small_gicp/registration/registration_result.hpp>

// 표준 라이브러리
#include <map>
#include <memory>
#include <vector>

// 사용자 정의 헤더
#include "Param.h"  // PointXYZIL 정의가 포함된 헤더

using namespace liom;  // PointXYZIL이 정의된 네임스페이스

class FeatureLabelGICP {
public:
    struct RegistrationResults {
        Eigen::Matrix4f transformation = Eigen::Matrix4f::Identity();
        bool converged = false;
        double error = 0.0;
        int iterations = 0;
        int num_inliers = 0;
    };

    FeatureLabelGICP(
        int num_threads = 8,
        double downsampling_resolution = 0.5,
        int num_neighbors = 20,
        double max_correspondence_distance = 1.0,
        int min_points_per_label = 10
    );

    RegistrationResults align(
        const pcl::PointCloud<PointXYZIL>::Ptr& source_corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& target_corners,
        const pcl::PointCloud<PointXYZIL>::Ptr& source_surfaces,
        const pcl::PointCloud<PointXYZIL>::Ptr& target_surfaces
    );

private:
    // 내부 변수
    int num_threads_;
    double downsampling_resolution_;
    int num_neighbors_;
    double max_correspondence_distance_;
    int min_points_per_label_;

    // 유틸리티 함수들
    std::vector<Eigen::Vector4f> convertPoints(const pcl::PointCloud<PointXYZIL>::Ptr& cloud);
    std::vector<uint32_t> convertLabels(const pcl::PointCloud<PointXYZIL>::Ptr& cloud);
    
    std::map<int, std::vector<size_t>> groupPointsByLabel(
        const std::shared_ptr<small_gicp::PointCloud>& cloud,
        int min_points);
    
    std::shared_ptr<small_gicp::PointCloud> createSubCloud(
        const std::shared_ptr<small_gicp::PointCloud>& cloud,
        const std::vector<size_t>& indices);

    template <typename Func>
    double measureTime(const std::string& stage_name, Func&& func);
};