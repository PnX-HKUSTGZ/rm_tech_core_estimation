#pragma once

#include <opencv2/core.hpp>

#include <map>
#include <vector>

#include "tech_core_estimation/pnp_estimator.hpp"

namespace tech_core_estimation::detail
{

/** @brief 选中的模型点与图像点，按对应顺序排列。 */
struct Correspondences
{
  std::vector<cv::Point3d> points;  ///< 核心系坐标，单位 m。
  std::vector<cv::Point2d> pixels;  ///< 原图坐标，单位 pixel。

  /** @brief 按选中观测内的下标取出支持集。 */
  Correspondences subset(const std::vector<int> & indices) const;
};

/** @brief 一帧内所有假设共用的 OpenCV 针孔标定。 */
struct Calibration
{
  cv::Matx33d matrix;              ///< 焦距与主点，单位 pixel。
  const std::vector<double> & distortion;  ///< OpenCV 畸变参数。
};

/** @brief 核心系到相机光学系的刚体变换，采用 OpenCV 参数化。 */
struct Pose
{
  cv::Vec3d rotation;     ///< Rodrigues 旋转向量，单位 rad。
  cv::Vec3d translation;  ///< 核心系原点在相机光学系中的位置，单位 m。
};

/** @brief 初始位姿及支持它的观测。 */
struct Seed
{
  Pose pose;                 ///< 核心系在相机光学系中的初始位姿。
  std::vector<int> support;  ///< 选中观测内的下标。
};

/** @brief 单帧候选及各支持集的秩检验结果，供 LM 和 Huber 复用。 */
struct Hypotheses
{
  std::vector<Seed> seeds;  ///< 按生成顺序排列的初始位姿及支持集。
  std::map<std::vector<int>, bool> noncollinear;  ///< 按升序下标记录模型点与图像点是否均非共线。

  /**
   * @brief 对首次出现的支持集检查模型点与图像点的秩。
   * @param[in] observations 核心系模型点（m）及原图观测（pixel）。
   * @param[in] support 升序排列的观测下标。
   * @return 两组点都至少张成二维时返回 true。
   */
  bool isNoncollinear(const Correspondences & observations, const std::vector<int> & support);
};

/**
 * @brief 检验完整点集并生成有序的 RANSAC 与子集 PnP 假设。
 * @param[in] observations 核心系模型点（m）及原图观测（pixel）。
 * @param[in] camera 相机光学系标定，焦距和主点单位 pixel。
 * @param[in] config 单帧参数，重投影阈值单位 pixel。
 * @param[out] hypotheses 核心系在相机光学系中的初始位姿、支持集及秩检验结果。
 * @return 完整模型点或图像点共线时返回 false，无候选时仍可返回 true。
 */
bool generateSeeds(const Correspondences & observations, const Calibration & camera,
                   const PnPConfig & config, Hypotheses & hypotheses);

}  // namespace tech_core_estimation::detail
