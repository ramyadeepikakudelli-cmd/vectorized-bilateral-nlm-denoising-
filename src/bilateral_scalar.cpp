#include "bilateral_scalar.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

cv::Mat bilateralFilterScalar(const cv::Mat& source,
                              int radius,
                              double sigma_spatial,
                              double sigma_color)
{
    if (source.empty() || source.type() != CV_8UC3)
    {
        throw std::invalid_argument("The scalar bilateral filter requires a non-empty CV_8UC3 image.");
    }
    if (radius < 0)
    {
        throw std::invalid_argument("The bilateral filter radius cannot be negative.");
    }
    if (!std::isfinite(sigma_spatial) || sigma_spatial <= 0.0 ||
        !std::isfinite(sigma_color) || sigma_color <= 0.0)
    {
        throw std::invalid_argument("Both bilateral filter sigma values must be finite and greater than zero.");
    }

    // A radius larger than the image cannot include any additional pixels.
    radius = std::min(radius, std::max(source.rows, source.cols) - 1);

    const int neighborhood_width = 2 * radius + 1;
    std::vector<double> spatial_weights(static_cast<std::size_t>(neighborhood_width));

    // Precompute exp(-0.5 * (offset / sigma_spatial)^2) for each axis offset.
    for (int offset = -radius; offset <= radius; ++offset)
    {
        const double normalized_distance = static_cast<double>(offset) / sigma_spatial;
        spatial_weights[static_cast<std::size_t>(offset + radius)] =
            std::exp(-0.5 * normalized_distance * normalized_distance);
    }

    cv::Mat filtered(source.size(), source.type());

    for (int y = 0; y < source.rows; ++y)
    {
        for (int x = 0; x < source.cols; ++x)
        {
            const cv::Vec3b center = source.at<cv::Vec3b>(y, x);
            double weighted_blue = 0.0;
            double weighted_green = 0.0;
            double weighted_red = 0.0;
            double weight_sum = 0.0;

            // Clip the neighborhood to the image, so no out-of-bounds access occurs.
            const int first_y = std::max(0, y - radius);
            const int last_y = std::min(source.rows - 1, y + radius);
            const int first_x = std::max(0, x - radius);
            const int last_x = std::min(source.cols - 1, x + radius);

            for (int neighbor_y = first_y; neighbor_y <= last_y; ++neighbor_y)
            {
                const int delta_y = neighbor_y - y;
                const double spatial_y =
                    spatial_weights[static_cast<std::size_t>(delta_y + radius)];

                for (int neighbor_x = first_x; neighbor_x <= last_x; ++neighbor_x)
                {
                    const int delta_x = neighbor_x - x;
                    const double spatial_x =
                        spatial_weights[static_cast<std::size_t>(delta_x + radius)];
                    const cv::Vec3b neighbor = source.at<cv::Vec3b>(neighbor_y, neighbor_x);

                    // Color distance is the squared Euclidean distance in BGR space.
                    const double blue_difference =
                        static_cast<double>(center[0]) - static_cast<double>(neighbor[0]);
                    const double green_difference =
                        static_cast<double>(center[1]) - static_cast<double>(neighbor[1]);
                    const double red_difference =
                        static_cast<double>(center[2]) - static_cast<double>(neighbor[2]);
                    const double normalized_blue = blue_difference / sigma_color;
                    const double normalized_green = green_difference / sigma_color;
                    const double normalized_red = red_difference / sigma_color;
                    const double normalized_color_distance_squared =
                        normalized_blue * normalized_blue +
                        normalized_green * normalized_green +
                        normalized_red * normalized_red;

                    // The color weight is exp(-0.5 * sum((channel difference / sigma_color)^2)).
                    // Multiplying the axis weights gives the 2-D spatial Gaussian.
                    const double color_weight =
                        std::exp(-0.5 * normalized_color_distance_squared);
                    const double weight = spatial_x * spatial_y * color_weight;

                    weighted_blue += weight * static_cast<double>(neighbor[0]);
                    weighted_green += weight * static_cast<double>(neighbor[1]);
                    weighted_red += weight * static_cast<double>(neighbor[2]);
                    weight_sum += weight;
                }
            }

            // The center pixel always contributes a weight of one, so weight_sum is positive.
            filtered.at<cv::Vec3b>(y, x) = cv::Vec3b(
                cv::saturate_cast<unsigned char>(weighted_blue / weight_sum),
                cv::saturate_cast<unsigned char>(weighted_green / weight_sum),
                cv::saturate_cast<unsigned char>(weighted_red / weight_sum));
        }
    }

    return filtered;
}
