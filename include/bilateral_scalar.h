#pragma once

#include <opencv2/core.hpp>

// Apply a scalar bilateral filter to an 8-bit, three-channel BGR image.
// radius controls the square neighborhood; each sigma controls one Gaussian.
cv::Mat bilateralFilterScalar(const cv::Mat& source,
                              int radius,
                              double sigma_spatial,
                              double sigma_color);
