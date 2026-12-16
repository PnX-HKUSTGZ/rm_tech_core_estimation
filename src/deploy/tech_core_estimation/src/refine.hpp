#pragma once

#include "candidates.hpp"

namespace tech_core_estimation::detail
{

/** @brief 细化后的候选解，附带在全部选中观测上的残差。 */
struct Fit
{
  Pose pose;                      ///< 核心系在相机光学系中的位姿。
  std::vector<double> residuals;  ///< 欧氏重投影误差，单位 pixel。
  std::vector<int> inliers;       ///< 最终支持观测的下标。
};

/**
 * @brief 对各初始位姿做 LM 拟合，支持集变化时重拟合。
 * @param[in] observations 核心系模型点（m）及原图观测（pixel）。
 * @param[in] camera 相机光学系标定，焦距和主点单位 pixel。
 * @param[in] config 单帧参数，重投影阈值单位 pixel。
 * @param[in,out] hypotheses 初始位姿及本帧支持集的秩检验结果。
 * @param[out] saw_positive_depth 是否有拟合结果使全部观测处于相机前方。
 * @return 满足内点条件的拟合结果，按生成顺序排列。
 */
std::vector<Fit> refineSeeds(const Correspondences & observations, const Calibration & camera,
                             const PnPConfig & config, Hypotheses & hypotheses,
                             bool & saw_positive_depth);

/**
 * @brief 在邻近观测上最小化 Huber 损失，失去一致集时保留原拟合。
 * @param[in] observations 核心系模型点（m）及原图观测（pixel）。
 * @param[in] camera 相机光学系标定，焦距和主点单位 pixel。
 * @param[in] threshold 内点半径，单位 pixel。
 * @param[in,out] hypotheses 本帧候选及支持集的秩检验结果。
 * @param[in,out] best 选中的核心系在相机光学系中的位姿及其残差和内点。
 */
void refineHuber(const Correspondences & observations, const Calibration & camera, double threshold,
                 Hypotheses & hypotheses, Fit & best);

}  // namespace tech_core_estimation::detail
