#pragma once

#include <opencv2/core.hpp>

// Returns true when this CPU and executable can run the AVX2 implementation.
bool bilateralSimdAvailable();

// Apply the AVX2 bilateral filter when available; otherwise use the scalar
// implementation as a safe runtime fallback.
cv::Mat bilateralFilterSimd(const cv::Mat& source,
                            int radius,
                            double sigma_spatial,
                            double sigma_color);
