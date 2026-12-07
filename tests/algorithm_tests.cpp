#include <opencv2/core.hpp>

#include "bilateral_simd.h"
#include "non_local_means.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

double psnr(const cv::Mat& reference, const cv::Mat& comparison)
{
    const double squared_error =
        cv::norm(reference, comparison, cv::NORM_L2SQR);
    if (squared_error == 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }
    const double mse =
        squared_error / (static_cast<double>(reference.total()) * 3.0);
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}
} // namespace

int main()
{
    try
    {
        cv::Mat clean(37, 43, CV_8UC3);
        for (int y = 0; y < clean.rows; ++y)
        {
            cv::Vec3b* row = clean.ptr<cv::Vec3b>(y);
            for (int x = 0; x < clean.cols; ++x)
            {
                row[x] = cv::Vec3b(
                    static_cast<unsigned char>((3 * x + y) % 256),
                    static_cast<unsigned char>((x + 5 * y) % 256),
                    static_cast<unsigned char>((7 * x + 2 * y) % 256));
            }
        }

        cv::Mat noise(clean.size(), CV_32FC3);
        cv::RNG rng(20261020);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, 25.0);
        cv::Mat clean_float;
        clean.convertTo(clean_float, CV_32FC3);
        cv::Mat noisy_float;
        cv::add(clean_float, noise, noisy_float);
        cv::Mat noisy;
        noisy_float.convertTo(noisy, CV_8UC3);

        const cv::Mat nlm =
            nonLocalMeansScalar(noisy, 2, 1, 25.0, 25.0);
        require(nlm.size() == noisy.size() && nlm.type() == noisy.type(),
                "NLM changed image dimensions or type.");
        require(psnr(clean, nlm) > psnr(clean, noisy),
                "NLM did not improve PSNR on the deterministic test image.");

        const cv::Mat identity =
            nonLocalMeansScalar(noisy, 0, 0, 25.0, 25.0);
        require(cv::norm(noisy, identity, cv::NORM_INF) == 0.0,
                "A zero-search-radius NLM call should preserve the input.");

        bool invalid_argument_caught = false;
        try
        {
            (void)nonLocalMeansScalar(noisy, -1, 1, 25.0, 25.0);
        }
        catch (const std::invalid_argument&)
        {
            invalid_argument_caught = true;
        }
        require(invalid_argument_caught, "NLM accepted a negative search radius.");

        cv::Mat small(1, 2, CV_8UC3, cv::Scalar(30, 80, 120));
        const cv::Mat border_result =
            nonLocalMeansScalar(small, 3, 2, 25.0, 25.0);
        require(border_result.size() == small.size(),
                "NLM failed for a tiny image with a larger neighborhood.");

        std::cout << "Algorithm tests passed.\n";
        std::cout << "AVX2 runtime support: "
                  << (bilateralSimdAvailable() ? "available" : "unavailable")
                  << "\n";
        std::cout << "Synthetic noisy PSNR: " << psnr(clean, noisy) << " dB\n";
        std::cout << "Synthetic scalar NLM PSNR: " << psnr(clean, nlm) << " dB\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Algorithm test failure: " << error.what() << "\n";
        return 1;
    }
}
