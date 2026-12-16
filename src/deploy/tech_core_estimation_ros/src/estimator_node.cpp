#include "estimator_node.hpp"

#include "conversions.hpp"

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <image_transport/image_transport.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/distortion_models.hpp>
#include <tech_core_estimation_ros/estimator_parameters.hpp>

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace tech_core_estimation_ros
{
namespace pnp = tech_core_estimation;
namespace model = tech_core_estimation_model;
using pnp::PoseFailure;

EstimatorNode::EstimatorNode(const rclcpp::NodeOptions & options)
: Node("tech_core_estimation", options), buffer_(get_clock()), listener_(buffer_, this), updater_(this)
{
  const Params params = ParamListener(this).get_params();
  const model::ModelOptions model_options{params.model_dir, model::Backend::kOpenVino, params.device};
  std::string error;
  model_ = model::TechCoreModel::load(model_options, error);
  if (!model_) {
    RCLCPP_ERROR(get_logger(), "Model load failed: %s", error.c_str());
    throw std::runtime_error(error);
  }
  for (const auto & point : model_->geometry().points_m) {
    keypoints_.points.emplace_back(point.x, point.y, point.z);
  }

  world_frame_ = params.world_frame;
  core_frame_ = params.core_frame;
  tf_timeout_ = params.tf_timeout;
  config_.reprojection_threshold = params.pnp.reprojection_threshold;
  config_.ransac_iterations = static_cast<int>(params.pnp.ransac_iterations);
  config_.ransac_confidence = params.pnp.ransac_confidence;
  config_.local_optimization_steps = static_cast<int>(params.pnp.local_optimization_steps);
  config_.huber_refinement = params.pnp.huber_refinement;
  if (params.publish_tf) {
    broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);
  }
  pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("~/core_pose", 10);
  debug_pub_ = create_publisher<Image>("~/debug_image", 1);
  updater_.setHardwareID(model_options.device);
  updater_.add("Pose estimation", this, &EstimatorNode::diagnostics);
  enable_sub_ = create_subscription<std_msgs::msg::Bool>(
    "~/enable_estimation", rclcpp::QoS(1).reliable().transient_local(),
    [this](const std_msgs::msg::Bool & message) { setEstimationEnabled(message.data); });
  setEstimationEnabled(params.start_estimation_init);
}

void EstimatorNode::setEstimationEnabled(bool enabled)
{
  if (enabled == static_cast<bool>(camera_sub_)) {
    return;
  }
  if (enabled) {
    camera_sub_ = image_transport::create_camera_subscription(this, "image",
      std::bind(&EstimatorNode::onFrame, this, std::placeholders::_1, std::placeholders::_2),
      "raw", rmw_qos_profile_sensor_data);
  } else {
    camera_sub_ = {};
  }
  RCLCPP_INFO(get_logger(), "Pose estimation %s", enabled ? "enabled" : "disabled");
}

void EstimatorNode::onFrame(const Image::ConstSharedPtr & image, const CameraInfo::ConstSharedPtr & info)
{
  ++frames_;
  if (image->header.stamp.sec == 0 && image->header.stamp.nanosec == 0) {
    ++invalid_stamp_;
    return;
  }
  const auto width = (info->roi.width ? info->roi.width : info->width) / std::max(1u, info->binning_x);
  const auto height = (info->roi.height ? info->roi.height : info->height) / std::max(1u, info->binning_y);
  if (image->width != width || image->height != height) {
    RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
      "Image size %ux%u differs from CameraInfo size %ux%u after ROI and binning (pixel)",
      image->width, image->height, width, height);
    ++invalid_calibration_;
    return;
  }
  namespace distortion = sensor_msgs::distortion_models;
  if (!info->distortion_model.empty() && info->distortion_model != distortion::PLUMB_BOB &&
      info->distortion_model != distortion::RATIONAL_POLYNOMIAL) {
    ++invalid_calibration_;
    return;
  }
  const auto camera = intrinsics(*info);
  if (!calibration_ || camera.camera_matrix != calibration_->camera_matrix ||
      camera.distortion != calibration_->distortion) {
    calibration_ = camera;
    std::string error;
    estimator_ = pnp::TechCoreEstimator::create(keypoints_, camera, config_, error);
    if (!estimator_) {
      RCLCPP_ERROR(get_logger(), "Cannot create PnP estimator: %s", error.c_str());
    }
  }
  if (!estimator_) {
    ++invalid_calibration_;
    return;
  }
  cv_bridge::CvImageConstPtr bgr;
  try {
    bgr = bgrImage(image);
  } catch (const cv_bridge::Exception & error) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
    ++invalid_image_;
    return;
  }
  const auto start = Clock::now();
  const auto output = model_->infer(bgr->image);
  const auto inferred = Clock::now();
  inference_s_ = std::chrono::duration<double>(inferred - start).count();
  pnp::PoseEstimate estimate;
  if (output.detected) {
    estimate = estimator_->estimate(observation(output));
    solve_s_ = std::chrono::duration<double>(Clock::now() - inferred).count();
    if (estimate.failure == PoseFailure::kNone) {
      publishPose(image->header, estimate.camera_from_core);
    } else {
      ++pnp_failures_[estimate.failure];
    }
  } else {
    ++no_detection_;
    solve_s_ = 0.0;
  }
  if (debug_pub_->get_subscription_count() > 0) {
    debug_pub_->publish(debugImage(*bgr, output, model_->geometry(), camera, estimate));
  }
}

void EstimatorNode::publishPose(const std_msgs::msg::Header & header, const Eigen::Isometry3d & camera_from_core)
{
  geometry_msgs::msg::TransformStamped world_from_camera;
  try {
    world_from_camera = buffer_.lookupTransform(world_frame_, header.frame_id, header.stamp,
                                                rclcpp::Duration::from_seconds(tf_timeout_));
  } catch (const tf2::TransformException &) {
    ++tf_timeout_count_;
    return;
  }
  const auto pose = corePose(world_from_camera, camera_from_core, header.stamp);
  pose_pub_->publish(pose);
  ++published_;
  if (broadcaster_) {
    geometry_msgs::msg::TransformStamped world_from_core;
    world_from_core.header = pose.header;
    world_from_core.child_frame_id = core_frame_;
    world_from_core.transform.translation.x = pose.pose.position.x;
    world_from_core.transform.translation.y = pose.pose.position.y;
    world_from_core.transform.translation.z = pose.pose.position.z;
    world_from_core.transform.rotation = pose.pose.orientation;
    broadcaster_->sendTransform(world_from_core);
  }
}

void EstimatorNode::diagnostics(diagnostic_updater::DiagnosticStatusWrapper & status)
{
  const auto now = Clock::now();
  const double elapsed = std::chrono::duration<double>(now - last_report_).count();
  const auto received = frames_ - previous_frames_;
  const bool estimating = static_cast<bool>(camera_sub_);
  using Status = diagnostic_msgs::msg::DiagnosticStatus;
  if (!estimating) {
    status.summary(Status::OK, "Pose estimation disabled");
  } else if (received == 0) {
    status.summary(Status::STALE, "No synchronized images");
  } else if (published_ == previous_published_) {
    status.summary(Status::WARN, "No poses published");
  } else {
    status.summary(Status::OK, "Publishing poses");
  }
  status.add("estimating", estimating);
  status.add("frame_rate_hz", received / elapsed);
  status.add("published", published_);
  status.add("no_detection", no_detection_);
  status.add("invalid_stamp", invalid_stamp_);
  status.add("invalid_calibration", invalid_calibration_);
  status.add("invalid_image", invalid_image_);
  status.add("tf_timeout", tf_timeout_count_);
  status.add("too_few_points", pnp_failures_[PoseFailure::kTooFewPoints]);
  status.add("degenerate", pnp_failures_[PoseFailure::kDegenerate]);
  status.add("no_consensus", pnp_failures_[PoseFailure::kNoConsensus]);
  status.add("no_positive_depth", pnp_failures_[PoseFailure::kNoPositiveDepth]);
  status.add("inference_s", inference_s_);
  status.add("solve_s", solve_s_);
  previous_frames_ = frames_;
  previous_published_ = published_;
  last_report_ = now;
}

}  // namespace tech_core_estimation_ros

RCLCPP_COMPONENTS_REGISTER_NODE(tech_core_estimation_ros::EstimatorNode)
