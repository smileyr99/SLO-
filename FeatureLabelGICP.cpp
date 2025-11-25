// FeatureLabelGICP.cpp
#include "FeatureLabelGICP.h"
#include <chrono>
#include <iostream>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/util/downsampling_omp.hpp>
#include <small_gicp/util/normal_estimation_omp.hpp>
#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <set>

using namespace small_gicp;

FeatureLabelGICP::FeatureLabelGICP(
    int num_threads,
    double downsampling_resolution,
    int num_neighbors,
    double max_correspondence_distance,
    int min_points_per_label)
    : num_threads_(num_threads)
    , downsampling_resolution_(downsampling_resolution)
    , num_neighbors_(num_neighbors)
    , max_correspondence_distance_(max_correspondence_distance)
    , min_points_per_label_(min_points_per_label)
{
}

std::vector<Eigen::Vector4f> FeatureLabelGICP::convertPoints(const pcl::PointCloud<PointXYZIL>::Ptr& cloud) {
    std::vector<Eigen::Vector4f> converted_points;
    converted_points.reserve(cloud->size());
    
    for (const auto& point : cloud->points) {
        converted_points.push_back(Eigen::Vector4f(
            point.x,
            point.y,
            point.z,
            1.0 
        ));
    }
    return converted_points;
}

std::vector<uint32_t> FeatureLabelGICP::convertLabels(const pcl::PointCloud<PointXYZIL>::Ptr& cloud) {
    std::vector<uint32_t> converted_labels;
    converted_labels.reserve(cloud->size());
    
    for (const auto& point : cloud->points) {
        converted_labels.push_back(point.label);
    }
    return converted_labels;
}

std::map<int, std::vector<size_t>> FeatureLabelGICP::groupPointsByLabel(
    const std::shared_ptr<PointCloud>& cloud,
    int min_points)
{
    std::map<int, std::vector<size_t>> label_groups;
    std::set<int> excluded_labels = {};  // 제외할 라벨들을 여기에 추가

    // 포인트를 라벨별로 그룹화
    for (size_t i = 0; i < cloud->size(); i++) {
        int label = traits::label(*cloud, i);
        if (excluded_labels.count(label) > 0) continue;
        label_groups[label].push_back(i);
    }

    // 최소 포인트 수를 만족하는 그룹만 남기기
    std::map<int, std::vector<size_t>> valid_groups;
    for (auto& [label, indices] : label_groups) {
        if (indices.size() >= min_points) {
            // 라벨 그룹 내 포인트 인덱스를 x, y, z 기준으로 정렬
            std::sort(indices.begin(), indices.end(), [&](size_t idx1, size_t idx2) {
                const auto& pt1 = traits::point(*cloud, idx1);
                const auto& pt2 = traits::point(*cloud, idx2);
                if (pt1.x() != pt2.x()) return pt1.x() < pt2.x();
                if (pt1.y() != pt2.y()) return pt1.y() < pt2.y();
                return pt1.z() < pt2.z();
            });
            valid_groups[label] = indices;
        }
    }
    return valid_groups;
}

std::shared_ptr<PointCloud> FeatureLabelGICP::createSubCloud(
    const std::shared_ptr<PointCloud>& cloud,
    const std::vector<size_t>& indices)
{
    auto sub_cloud = std::make_shared<PointCloud>();
    sub_cloud->points.reserve(indices.size());
    sub_cloud->labels.reserve(indices.size());
    
    for(size_t idx : indices) {
        sub_cloud->points.push_back(traits::point(*cloud, idx));
        sub_cloud->labels.push_back(traits::label(*cloud, idx));
    }
    
    return sub_cloud;
}

template <typename Func>
double FeatureLabelGICP::measureTime(const std::string& stage_name, Func&& func) {
    auto start = std::chrono::high_resolution_clock::now();
    func();
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    double fps = 1.0 / elapsed.count();
    std::cout << stage_name << " completed in " << elapsed.count() << " seconds (" << fps << " FPS)" << std::endl;
    return elapsed.count();
}

FeatureLabelGICP::RegistrationResults FeatureLabelGICP::align(
    const pcl::PointCloud<PointXYZIL>::Ptr& source_corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& target_corners,
    const pcl::PointCloud<PointXYZIL>::Ptr& source_surfaces,
    const pcl::PointCloud<PointXYZIL>::Ptr& target_surfaces)
 {
     auto start_time = std::chrono::high_resolution_clock::now();
     RegistrationResults results;
     results.transformation = Eigen::Matrix4f::Identity();
     
     // 라벨 통계 출력 함수
     auto printLabelStats = [](const std::string& name, const pcl::PointCloud<PointXYZIL>::Ptr& cloud) {
         std::map<int, int> label_counts;
         for (const auto& point : cloud->points) {
             label_counts[point.label]++;
         }
         
         std::cout << "=== " << name << " ===" << std::endl;
         std::cout << "총 포인트: " << cloud->size() << ", 고유 라벨: " << label_counts.size() << std::endl;
         std::cout << "라벨별 포인트 수: ";
         for (const auto& [label, count] : label_counts) {
             std::cout << "[" << label << ":" << count << "] ";
         }
         std::cout << std::endl;
         
         // 첫 10개 포인트의 라벨 확인
         std::cout << "첫 10개 라벨: ";
         for (size_t i = 0; i < std::min(size_t(10), cloud->size()); i++) {
             std::cout << cloud->points[i].label << " ";
         }
         std::cout << std::endl << std::endl;
     };
     
     auto printEigenLabelStats = [](const std::string& name, const std::vector<uint32_t>& labels) {
         std::map<uint32_t, int> label_counts;
         for (const auto& label : labels) {
             label_counts[label]++;
         }
         
         std::cout << "=== " << name << " ===" << std::endl;
         std::cout << "총 라벨: " << labels.size() << ", 고유 라벨: " << label_counts.size() << std::endl;
         std::cout << "라벨별 포인트 수: ";
         for (const auto& [label, count] : label_counts) {
             std::cout << "[" << label << ":" << count << "] ";
         }
         std::cout << std::endl;
         
         // 첫 10개 라벨 확인
         std::cout << "첫 10개 라벨: ";
         for (size_t i = 0; i < std::min(size_t(10), labels.size()); i++) {
             std::cout << labels[i] << " ";
         }
         std::cout << std::endl << std::endl;
     };
     
     auto printPointCloudLabelStats = [](const std::string& name, const std::shared_ptr<PointCloud>& cloud) {
         std::map<uint32_t, int> label_counts;
         for (size_t i = 0; i < cloud->size(); i++) {
             uint32_t label = traits::label(*cloud, i);
             label_counts[label]++;
         }
         
         std::cout << "=== " << name << " ===" << std::endl;
         std::cout << "총 포인트: " << cloud->size() << ", 고유 라벨: " << label_counts.size() << std::endl;
         std::cout << "라벨별 포인트 수: ";
         for (const auto& [label, count] : label_counts) {
             std::cout << "[" << label << ":" << count << "] ";
         }
         std::cout << std::endl;
         
         // 첫 10개 포인트의 라벨 확인
         std::cout << "첫 10개 라벨: ";
         for (size_t i = 0; i < std::min(size_t(10), cloud->size()); i++) {
             std::cout << traits::label(*cloud, i) << " ";
         }
         std::cout << std::endl << std::endl;
     };
     
     try {
 
         // === 포인트 및 라벨 변환 & 다운샘플링 === 
         std::shared_ptr<PointCloud> source_surface_downsampled, target_surface_downsampled;
         auto source_corners_eigen = convertPoints(source_corners);
         auto target_corners_eigen = convertPoints(target_corners);
         auto source_surfaces_eigen = convertPoints(source_surfaces);
         auto target_surfaces_eigen = convertPoints(target_surfaces);
 
         auto source_corners_labels = convertLabels(source_corners);
         auto target_corners_labels = convertLabels(target_corners);
         auto source_surfaces_labels = convertLabels(source_surfaces);
         auto target_surfaces_labels = convertLabels(target_surfaces);
 
         measureTime("Point Conversion and Downsampling", [&]() {
             // 코너점은 다운샘플링 없이 그대로 사용
             source_surface_downsampled = small_gicp::voxelgrid_sampling_with_label_omp(
                 *std::make_shared<PointCloud>(source_surfaces_eigen),
                 source_surfaces_labels,
                 downsampling_resolution_,
                 num_threads_);
 
             target_surface_downsampled = small_gicp::voxelgrid_sampling_with_label_omp(
                 *std::make_shared<PointCloud>(target_surfaces_eigen),
                 target_surfaces_labels,
                 downsampling_resolution_,
                 num_threads_);
         });
 
 
         // === 라벨별 KdTree 구성 ===
         std::map<int, std::shared_ptr<KdTree<PointCloud>>> target_corner_label_trees, target_surface_label_trees;
         std::map<int, std::vector<size_t>>  source_corner_groups, target_corner_groups, source_surface_groups, target_surface_groups;
         
         // === 코너 포인트 클라우드 생성 ===
         auto source_corners_cloud = std::make_shared<PointCloud>(source_corners_eigen);
         auto target_corners_cloud = std::make_shared<PointCloud>(target_corners_eigen);
 
         // 여기가 중요! 코너 포인트클라우드에 라벨 수동 할당
         source_corners_cloud->labels = source_corners_labels;
         target_corners_cloud->labels = target_corners_labels;
 
         measureTime("Label-based Tree Construction", [&]() {
             // 라벨별로 포인트 그룹화
             source_corner_groups = groupPointsByLabel(source_corners_cloud, min_points_per_label_);
             target_corner_groups = groupPointsByLabel(target_corners_cloud, min_points_per_label_);
 
             source_surface_groups = groupPointsByLabel(source_surface_downsampled, min_points_per_label_);
             target_surface_groups = groupPointsByLabel(target_surface_downsampled, min_points_per_label_);
            
             
             // 타겟 코너 포인트클라우드의 라벨별 KdTree 구성
             for(const auto& [label, target_corner_indices] : target_corner_groups) {
                 auto target_corner_sub_cloud = createSubCloud(target_corners_cloud, target_corner_indices);
    
                 
                 target_corner_label_trees[label] = std::make_shared<KdTree<PointCloud>>(
                     target_corner_sub_cloud,
                     KdTreeBuilderOMP(num_threads_)
                 );
             }
 
             // 타겟 서피스 포인트클라우드의 라벨별 KdTree 구성
             for(const auto& [label, target_surface_indices] : target_surface_groups) {
                 auto target_surface_sub_cloud = createSubCloud(target_surface_downsampled, target_surface_indices);
                 
                 // 서피스는 라벨이 많으니 처음 3개만 확인
                 static int surface_check_count = 0;
                 if (surface_check_count < 3) {
                     std::cout << "\n6단계: Target Surface 서브클라우드 라벨 " << label << " 확인" << std::endl;
                     printPointCloudLabelStats("Target Surface SubCloud Label " + std::to_string(label), target_surface_sub_cloud);
                     surface_check_count++;
                 }
                 
                 target_surface_label_trees[label] = std::make_shared<KdTree<PointCloud>>(
                     target_surface_sub_cloud,
                     KdTreeBuilderOMP(num_threads_)
                 );
             }
         });
 
         // === 전체 포인트클라우드에 대한 공분산 계산 ===
         measureTime("Covariance Estimation", [&]() {
             auto temp_corner_target_tree = std::make_shared<small_gicp::KdTree<PointCloud>>(
                 target_corners_cloud, 
                 small_gicp::KdTreeBuilderOMP(num_threads_));
             small_gicp::estimate_covariances_omp(*target_corners_cloud, *temp_corner_target_tree,
                 num_neighbors_, num_threads_);
 
             auto temp_surface_target_tree = std::make_shared<small_gicp::KdTree<PointCloud>>(
                 target_surface_downsampled, 
                 small_gicp::KdTreeBuilderOMP(num_threads_));
             small_gicp::estimate_covariances_omp(*target_surface_downsampled, *temp_surface_target_tree,
                 num_neighbors_, num_threads_);
 
             auto temp_corner_source_tree = std::make_shared<small_gicp::KdTree<PointCloud>>(
                 source_corners_cloud, 
                 small_gicp::KdTreeBuilderOMP(num_threads_));
             small_gicp::estimate_covariances_omp(*source_corners_cloud, *temp_corner_source_tree,
                 num_neighbors_, num_threads_);
 
             auto temp_surface_source_tree = std::make_shared<small_gicp::KdTree<PointCloud>>(
                 source_surface_downsampled, 
                 small_gicp::KdTreeBuilderOMP(num_threads_));
             small_gicp::estimate_covariances_omp(*source_surface_downsampled, *temp_surface_source_tree,
                 num_neighbors_, num_threads_);
         });

         // === GICP 정합 수행 ===
         LabeledRegistration<LabelGICPFactor, LabelParallelReductionOMP> registration;
         registration.reduction.num_threads = num_threads_;
         registration.rejector.max_dist_sq = max_correspondence_distance_ * max_correspondence_distance_;
 
         measureTime("GICP Registration", [&]() {
             auto corner_result = registration.align(
                 *target_corners_cloud,
                 *source_corners_cloud,
                 target_corner_label_trees,     // 라벨별 KdTree 전달
                 source_corner_groups,          // source의 라벨 그룹 정보 전달
                 target_corner_groups,          // target의 라벨 그룹 정보 전달
                 Eigen::Isometry3d::Identity()
             );
 
             // corner result의 통계 업데이트
             corner_result.is_corner = true;
             corner_result.updateFeatureStats();
 
             results.transformation = corner_result.T_target_source.cast<float>().matrix();
             results.converged = corner_result.converged;
             results.error = corner_result.error;
             results.iterations = corner_result.iterations;
             results.num_inliers = corner_result.num_inliers;
 
             std::cout << "\n=== corner GICP Summary ===" << std::endl;
             std::cout << "corner Iterations: " << results.iterations << std::endl;
             std::cout << "corner Number of inliers: " << results.num_inliers << std::endl;
             std::cout << "corner Converged: " << (results.converged ? "Yes" : "No") << std::endl;
             std::cout << "corner Final error: " << results.error << std::endl;
 
             auto surface_result = registration.align(
                 *target_surface_downsampled,
                 *source_surface_downsampled,
                 target_surface_label_trees,     // 라벨별 KdTree 전달
                 source_surface_groups,          // source의 라벨 그룹 정보 전달
                 target_surface_groups,          // target의 라벨 그룹 정보 전달
                 corner_result.T_target_source
             );
             
             // surface result의 통계 업데이트
             surface_result.is_corner = false;
             surface_result.updateFeatureStats();
             
             results.transformation = surface_result.T_target_source.cast<float>().matrix();
             results.converged = surface_result.converged;
             results.error = surface_result.error;
             results.iterations = surface_result.iterations;
             results.num_inliers = surface_result.num_inliers;
 
             std::cout << "\n=== surface GICP Summary ===" << std::endl;
             std::cout << "surface Iterations: " << results.iterations << std::endl;
             std::cout << "surface Number of inliers: " << results.num_inliers << std::endl;
             std::cout << "surface Converged: " << (results.converged ? "Yes" : "No") << std::endl;
             std::cout << "surface Final error: " << results.error << std::endl;
 
             results.converged = surface_result.converged;
             results.error = surface_result.error + corner_result.error;
             results.iterations = surface_result.iterations + corner_result.iterations;
             results.num_inliers = surface_result.num_inliers + corner_result.num_inliers;
 
             std::cout << "\n=== Total GICP Summary ===" << std::endl;
             std::cout << "Total Iterations: " << results.iterations << std::endl;
             std::cout << "Total Number of inliers: " << results.num_inliers << std::endl;
             std::cout << "Total Converged: " << (results.converged ? "Yes" : "No") << std::endl;
             std::cout << "Total Final error: " << results.error << std::endl;
         });
 
     }catch(const std::exception& e) {
         std::cerr << "Error during alignment: " << e.what() << std::endl;
         results.converged = false;
         results.error = std::numeric_limits<double>::max();
     }
 
     auto end_time = std::chrono::high_resolution_clock::now();
     std::chrono::duration<double> elapsed = end_time - start_time;
     double fps = 1.0 / elapsed.count();
     std::cout << "Total Registration completed in " << elapsed.count() 
               << " seconds (" << fps << " FPS)" << std::endl;
 
     return results;
 }