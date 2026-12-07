#include "non_local_means.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace
{
int reflectedIndex(int index, int length)
{
    return cv::borderInterpolate(index, length, cv::BORDER_REFLECT_101);
}
} // namespace

cv::Mat nonLocalMeansScalar(const cv::Mat& source,
                            int search_radius,
                            int patch_radius,
                            double noise_sigma,
                            double h)
{
    if (source.empty() || source.type() != CV_8UC3)
    {
        throw std::invalid_argument(
            "Non-Local Means requires a non-empty CV_8UC3 BGR image.");
    }
    if (search_radius < 0 || patch_radius < 0)
    {
        throw std::invalid_argument("NLM radii cannot be negative.");
    }
    if (!std::isfinite(noise_sigma) || noise_sigma < 0.0 ||
        !std::isfinite(h) || h <= 0.0)
    {
        throw std::invalid_argument(
            "NLM noise_sigma must be finite and non-negative; h must be finite and positive.");
    }

    const int effective_search_radius =
        std::min(search_radius, std::max(source.rows, source.cols) - 1);
    const int patch_width = 2 * patch_radius + 1;
    const double patch_sample_count =
        static_cast<double>(patch_width) * patch_width * source.channels();
    const double noise_bias = 2.0 * noise_sigma * noise_sigma;
    const double inverse_h_squared = 1.0 / (h * h);
    cv::Mat filtered(source.size(), source.type());

    for (int y = 0; y < source.rows; ++y)
    {
        cv::Vec3b* output_row = filtered.ptr<cv::Vec3b>(y);
        for (int x = 0; x < source.cols; ++x)
        {
            double weighted_blue = 0.0;
            double weighted_green = 0.0;
            double weighted_red = 0.0;
            double weight_sum = 0.0;

            for (int delta_y = -effective_search_radius;
                 delta_y <= effective_search_radius;
                 ++delta_y)
            {
                for (int delta_x = -effective_search_radius;
                     delta_x <= effective_search_radius;
                     ++delta_x)
                {
                    double squared_distance = 0.0;
                    for (int patch_y = -patch_radius;
                         patch_y <= patch_radius;
                         ++patch_y)
                    {
                        const int first_y =
                            reflectedIndex(y + patch_y, source.rows);
                        const int second_y =
                            reflectedIndex(y + delta_y + patch_y, source.rows);
                        const cv::Vec3b* first_row =
                            source.ptr<cv::Vec3b>(first_y);
                        const cv::Vec3b* second_row =
                            source.ptr<cv::Vec3b>(second_y);

                        for (int patch_x = -patch_radius;
                             patch_x <= patch_radius;
                             ++patch_x)
                        {
                            const int first_x =
                                reflectedIndex(x + patch_x, source.cols);
                            const int second_x =
                                reflectedIndex(x + delta_x + patch_x, source.cols);
                            const cv::Vec3b& first = first_row[first_x];
                            const cv::Vec3b& second = second_row[second_x];
                            for (int channel = 0; channel < 3; ++channel)
                            {
                                const double difference =
                                    static_cast<double>(first[channel]) -
                                    static_cast<double>(second[channel]);
                                squared_distance += difference * difference;
                            }
                        }
                    }

                    const double mean_squared_distance =
                        squared_distance / patch_sample_count;
                    const double denoised_distance =
                        std::max(0.0, mean_squared_distance - noise_bias);
                    const double weight =
                        std::exp(-denoised_distance * inverse_h_squared);
                    const int candidate_y =
                        reflectedIndex(y + delta_y, source.rows);
                    const int candidate_x =
                        reflectedIndex(x + delta_x, source.cols);
                    const cv::Vec3b& candidate =
                        source.ptr<cv::Vec3b>(candidate_y)[candidate_x];

                    weighted_blue += weight * candidate[0];
                    weighted_green += weight * candidate[1];
                    weighted_red += weight * candidate[2];
                    weight_sum += weight;
                }
            }

            // The zero-offset candidate has weight one, so normalization is safe.
            output_row[x] = cv::Vec3b(
                cv::saturate_cast<unsigned char>(weighted_blue / weight_sum),
                cv::saturate_cast<unsigned char>(weighted_green / weight_sum),
                cv::saturate_cast<unsigned char>(weighted_red / weight_sum));
        }
    }

    return filtered;
}
