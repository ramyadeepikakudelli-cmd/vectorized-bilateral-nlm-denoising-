#include "bilateral_simd.h"

#include "bilateral_scalar.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define COA_HAS_TARGETED_AVX2 1
#else
#define COA_HAS_TARGETED_AVX2 0
#endif

namespace
{
void validateInput(const cv::Mat& source,
                   int radius,
                   double sigma_spatial,
                   double sigma_color)
{
    if (source.empty() || source.type() != CV_8UC3)
    {
        throw std::invalid_argument("The SIMD bilateral filter requires a non-empty CV_8UC3 image.");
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
}

#if COA_HAS_TARGETED_AVX2
// Approximate exp(-x) for 0 <= x <= 80 using AVX2 float arithmetic.
// Range reduction converts exp(-x) to 2^(-n) * exp(-r), where
// n=floor(x/log(2)) and 0<=r<log(2). A degree-7 Taylor polynomial
// approximates exp(-r); the polynomial error is below about 2e-6.
__attribute__((target("avx2")))
__m256 expNegativeAvx2(__m256 x)
{
    const __m256 zero = _mm256_setzero_ps();
    const __m256 upper_limit = _mm256_set1_ps(80.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, zero), upper_limit);

    const __m256 log2_e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 log_two = _mm256_set1_ps(0.6931471805599453f);
    const __m256 scaled = _mm256_mul_ps(x, log2_e);
    const __m256i exponent_index = _mm256_cvttps_epi32(scaled);
    const __m256 exponent_index_float = _mm256_cvtepi32_ps(exponent_index);
    const __m256 remainder =
        _mm256_sub_ps(x, _mm256_mul_ps(exponent_index_float, log_two));

    // Horner form of 1-r+r^2/2!-...-r^7/7!, evaluated in parallel.
    __m256 polynomial = _mm256_set1_ps(-1.0f / 5040.0f);
    polynomial = _mm256_add_ps(
        _mm256_mul_ps(polynomial, remainder), _mm256_set1_ps(1.0f / 720.0f));
    polynomial = _mm256_add_ps(
        _mm256_mul_ps(polynomial, remainder), _mm256_set1_ps(-1.0f / 120.0f));
    polynomial = _mm256_add_ps(
        _mm256_mul_ps(polynomial, remainder), _mm256_set1_ps(1.0f / 24.0f));
    polynomial = _mm256_add_ps(
        _mm256_mul_ps(polynomial, remainder), _mm256_set1_ps(-1.0f / 6.0f));
    polynomial = _mm256_add_ps(
        _mm256_mul_ps(polynomial, remainder), _mm256_set1_ps(0.5f));
    polynomial = _mm256_add_ps(
        _mm256_mul_ps(polynomial, remainder), _mm256_set1_ps(-1.0f));
    polynomial = _mm256_add_ps(_mm256_mul_ps(polynomial, remainder),
                               _mm256_set1_ps(1.0f));

    // Construct the normal-float bit pattern for 2^(-exponent_index).
    const __m256i power_bits =
        _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), exponent_index), 23);
    const __m256 power_of_two = _mm256_castsi256_ps(power_bits);
    return _mm256_mul_ps(polynomial, power_of_two);
}

struct VectorAccumulator
{
    __m256 blue;
    __m256 green;
    __m256 red;
    __m256 weights;
};

__attribute__((target("avx2"), always_inline)) inline void processLanesAvx2(
    const float* center_blue,
    const float* center_green,
    const float* center_red,
    const float* neighbor_blue,
    const float* neighbor_green,
    const float* neighbor_red,
    const float* spatial_weights,
    float inverse_sigma_color,
    VectorAccumulator& sums)
{
    const __m256 center_b = _mm256_loadu_ps(center_blue);
    const __m256 center_g = _mm256_loadu_ps(center_green);
    const __m256 center_r = _mm256_loadu_ps(center_red);
    const __m256 blue = _mm256_loadu_ps(neighbor_blue);
    const __m256 green = _mm256_loadu_ps(neighbor_green);
    const __m256 red = _mm256_loadu_ps(neighbor_red);
    const __m256 spatial = _mm256_loadu_ps(spatial_weights);
    const __m256 inverse_sigma = _mm256_set1_ps(inverse_sigma_color);

    const __m256 difference_blue =
        _mm256_mul_ps(_mm256_sub_ps(center_b, blue), inverse_sigma);
    const __m256 difference_green =
        _mm256_mul_ps(_mm256_sub_ps(center_g, green), inverse_sigma);
    const __m256 difference_red =
        _mm256_mul_ps(_mm256_sub_ps(center_r, red), inverse_sigma);

    __m256 color_distance = _mm256_mul_ps(difference_blue, difference_blue);
    color_distance = _mm256_add_ps(
        color_distance, _mm256_mul_ps(difference_green, difference_green));
    color_distance = _mm256_add_ps(
        color_distance, _mm256_mul_ps(difference_red, difference_red));
    color_distance = _mm256_mul_ps(color_distance, _mm256_set1_ps(0.5f));

    const __m256 color_weight = expNegativeAvx2(color_distance);
    const __m256 weight = _mm256_mul_ps(spatial, color_weight);

    sums.blue = _mm256_add_ps(sums.blue, _mm256_mul_ps(weight, blue));
    sums.green = _mm256_add_ps(sums.green, _mm256_mul_ps(weight, green));
    sums.red = _mm256_add_ps(sums.red, _mm256_mul_ps(weight, red));
    sums.weights = _mm256_add_ps(sums.weights, weight);
}

__attribute__((target("avx2")))
cv::Mat bilateralFilterAvx2(const cv::Mat& source,
                            int radius,
                            double sigma_spatial,
                            double sigma_color)
{
    radius = std::min(radius, std::max(source.rows, source.cols) - 1);
    constexpr int vector_width = 8;
    const float inverse_sigma_color =
        static_cast<float>(1.0 / sigma_color);
    const float inverse_sigma_spatial =
        static_cast<float>(1.0 / sigma_spatial);

    std::vector<float> spatial_weights(static_cast<std::size_t>(2 * radius + 1));
    for (int offset = -radius; offset <= radius; ++offset)
    {
        const float normalized =
            static_cast<float>(offset) * inverse_sigma_spatial;
        spatial_weights[static_cast<std::size_t>(offset + radius)] =
            std::exp(-0.5f * normalized * normalized);
    }

    cv::Mat filtered(source.size(), source.type());

    for (int y = 0; y < source.rows; ++y)
    {
        const int first_y = std::max(0, y - radius);
        const int last_y = std::min(source.rows - 1, y + radius);
        unsigned char* output_row = filtered.ptr<unsigned char>(y);

        for (int block_x = 0; block_x < source.cols; block_x += vector_width)
        {
            float center_blue[vector_width] = {};
            float center_green[vector_width] = {};
            float center_red[vector_width] = {};
            for (int lane = 0; lane < vector_width; ++lane)
            {
                const int x = block_x + lane;
                if (x < source.cols)
                {
                    const unsigned char* pixel = source.ptr<unsigned char>(y) + 3 * x;
                    center_blue[lane] = static_cast<float>(pixel[0]);
                    center_green[lane] = static_cast<float>(pixel[1]);
                    center_red[lane] = static_cast<float>(pixel[2]);
                }
            }

            VectorAccumulator sums{
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps()};

            for (int neighbor_y = first_y; neighbor_y <= last_y; ++neighbor_y)
            {
                const int delta_y = neighbor_y - y;
                const float spatial_y =
                    spatial_weights[static_cast<std::size_t>(delta_y + radius)];

                for (int delta_x = -radius; delta_x <= radius; ++delta_x)
                {
                    float neighbor_blue[vector_width] = {};
                    float neighbor_green[vector_width] = {};
                    float neighbor_red[vector_width] = {};
                    float spatial_weight[vector_width] = {};
                    const unsigned char* row = source.ptr<unsigned char>(neighbor_y);
                    const float spatial_x =
                        spatial_weights[static_cast<std::size_t>(delta_x + radius)];

                    for (int lane = 0; lane < vector_width; ++lane)
                    {
                        const int x = block_x + lane;
                        const int neighbor_x = x + delta_x;
                        if (x < source.cols && neighbor_x >= 0 &&
                            neighbor_x < source.cols)
                        {
                            const unsigned char* pixel = row + 3 * neighbor_x;
                            neighbor_blue[lane] = static_cast<float>(pixel[0]);
                            neighbor_green[lane] = static_cast<float>(pixel[1]);
                            neighbor_red[lane] = static_cast<float>(pixel[2]);
                            spatial_weight[lane] = spatial_x * spatial_y;
                        }
                    }

                    processLanesAvx2(
                        center_blue,
                        center_green,
                        center_red,
                        neighbor_blue,
                        neighbor_green,
                        neighbor_red,
                        spatial_weight,
                        inverse_sigma_color,
                        sums);
                }
            }

            alignas(32) float blue_sums[vector_width];
            alignas(32) float green_sums[vector_width];
            alignas(32) float red_sums[vector_width];
            alignas(32) float weight_sums[vector_width];
            _mm256_store_ps(blue_sums, sums.blue);
            _mm256_store_ps(green_sums, sums.green);
            _mm256_store_ps(red_sums, sums.red);
            _mm256_store_ps(weight_sums, sums.weights);

            for (int lane = 0; lane < vector_width; ++lane)
            {
                const int x = block_x + lane;
                if (x < source.cols)
                {
                    const double total_weight = weight_sums[lane];
                    output_row[3 * x] = cv::saturate_cast<unsigned char>(
                        blue_sums[lane] / total_weight);
                    output_row[3 * x + 1] = cv::saturate_cast<unsigned char>(
                        green_sums[lane] / total_weight);
                    output_row[3 * x + 2] = cv::saturate_cast<unsigned char>(
                        red_sums[lane] / total_weight);
                }
            }
        }
    }

    return filtered;
}
#endif
} // namespace

bool bilateralSimdAvailable()
{
#if COA_HAS_TARGETED_AVX2
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

cv::Mat bilateralFilterSimd(const cv::Mat& source,
                            int radius,
                            double sigma_spatial,
                            double sigma_color)
{
    validateInput(source, radius, sigma_spatial, sigma_color);

#if COA_HAS_TARGETED_AVX2
    if (bilateralSimdAvailable())
    {
        return bilateralFilterAvx2(source, radius, sigma_spatial, sigma_color);
    }
#endif

    // Keep the application usable on processors without AVX2.
    return bilateralFilterScalar(source, radius, sigma_spatial, sigma_color);
}
