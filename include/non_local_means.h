#pragma once

#include <opencv2/core.hpp>

// Apply a scalar color Non-Local Means filter to an 8-bit BGR image.
// noise_sigma and h use the 8-bit pixel scale; radii are measured in pixels.
cv::Mat nonLocalMeansScalar(const cv::Mat& source,
                            int search_radius,
                            int patch_radius,
                            double noise_sigma,
                            double h);
