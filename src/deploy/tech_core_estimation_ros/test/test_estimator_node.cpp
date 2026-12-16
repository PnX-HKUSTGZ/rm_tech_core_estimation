#include "estimator_node.hpp"

#include <gtest/gtest.h>

namespace tech_core_estimation_ros
{

/** @brief 无效迭代次数须在访问模型目录前触发参数异常。 */
TEST(EstimatorNode, RejectsZeroRansacIterationsBeforeLoadingModel)
{
  rclcpp::init(0, nullptr);
  rclcpp::NodeOptions options;
  options.append_parameter_override("model_dir", "unused");
  options.append_parameter_override("pnp.ransac_iterations", 0);
  EXPECT_THROW(EstimatorNode{options}, rclcpp::exceptions::InvalidParameterValueException);
  rclcpp::shutdown();
}

}  // namespace tech_core_estimation_ros
