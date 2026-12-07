#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "bilateral_scalar.h"
#include "bilateral_simd.h"

#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>

namespace
{
struct BenchmarkResult
{
    cv::Mat image;
    double average_milliseconds;
};

template <typename Filter>
BenchmarkResult benchmarkFilter(Filter filter, int warmup_runs, int timed_runs)
{
    cv::Mat output;
    for (int run = 0; run < warmup_runs; ++run)
    {
        output = filter();
    }

    double elapsed_milliseconds = 0.0;
    for (int run = 0; run < timed_runs; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        output = filter();
        const auto end = std::chrono::steady_clock::now();
        elapsed_milliseconds +=
            std::chrono::duration<double, std::milli>(end - start).count();
    }

    return {output, elapsed_milliseconds / static_cast<double>(timed_runs)};
}

double calculatePsnr(const cv::Mat& reference, const cv::Mat& comparison)
{
    const double squared_error = cv::norm(reference, comparison, cv::NORM_L2SQR);
    const double sample_count =
        static_cast<double>(reference.total()) * reference.channels();
    const double mean_squared_error = squared_error / sample_count;
    return mean_squared_error == 0.0
               ? std::numeric_limits<double>::infinity()
               : 10.0 * std::log10((255.0 * 255.0) / mean_squared_error);
}

// This is global, per-channel SSIM (not the common sliding-window variant).
double calculateGlobalSsim(const cv::Mat& reference, const cv::Mat& comparison)
{
    const cv::Scalar reference_mean = cv::mean(reference);
    const cv::Scalar comparison_mean = cv::mean(comparison);
    double channel_ssim_sum = 0.0;
    constexpr double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    const double sample_count = static_cast<double>(reference.total());

    for (int channel = 0; channel < reference.channels(); ++channel)
    {
        double reference_variance_sum = 0.0;
        double comparison_variance_sum = 0.0;
        double covariance_sum = 0.0;

        for (int y = 0; y < reference.rows; ++y)
        {
            const cv::Vec3b* reference_row = reference.ptr<cv::Vec3b>(y);
            const cv::Vec3b* comparison_row = comparison.ptr<cv::Vec3b>(y);
            for (int x = 0; x < reference.cols; ++x)
            {
                const double reference_difference =
                    static_cast<double>(reference_row[x][channel]) - reference_mean[channel];
                const double comparison_difference =
                    static_cast<double>(comparison_row[x][channel]) - comparison_mean[channel];
                reference_variance_sum += reference_difference * reference_difference;
                comparison_variance_sum += comparison_difference * comparison_difference;
                covariance_sum += reference_difference * comparison_difference;
            }
        }

        const double reference_variance = reference_variance_sum / sample_count;
        const double comparison_variance = comparison_variance_sum / sample_count;
        const double covariance = covariance_sum / sample_count;
        const double mean_product = reference_mean[channel] * comparison_mean[channel];
        const double numerator =
            (2.0 * mean_product + c1) * (2.0 * covariance + c2);
        const double denominator =
            (reference_mean[channel] * reference_mean[channel] +
             comparison_mean[channel] * comparison_mean[channel] + c1) *
            (reference_variance + comparison_variance + c2);
        channel_ssim_sum += numerator / denominator;
    }

    return channel_ssim_sum / static_cast<double>(reference.channels());
}
} // namespace

int main(int argc, char* argv[])
{
    bool show_windows = true;
    if (argc == 2 && std::string(argv[1]) == "--no-gui")
    {
        show_windows = false;
    }
    else if (argc != 1)
    {
        std::cerr << "Usage: bilateral_denoise.exe [--no-gui]\n";
        return 1;
    }

    try
    {
        const std::filesystem::path image_path = "images/original.png";
        const std::filesystem::path results_dir = "results";

        // Create the output directory if it does not exist yet.
        std::filesystem::create_directories(results_dir);

        // imread loads a color image as an 8-bit, three-channel BGR image.
        const cv::Mat original = cv::imread(image_path.string(), cv::IMREAD_COLOR);
        if (original.empty())
        {
            std::cerr << "Could not load the input image: " << image_path.string() << "\n";
            std::cerr << "Place a PNG image at images/original.png and run the program "
                         "from the project folder.\n";
            return 1;
        }

        std::cout << "Image dimensions: " << original.cols << " x " << original.rows << "\n";

        const auto total_start = std::chrono::steady_clock::now();

        // A fixed seed makes the same input produce the same noise each run.
        cv::RNG random_generator(0xC0A2026);
        cv::Mat noise(original.size(), CV_16SC3);
        random_generator.fill(noise, cv::RNG::NORMAL, 0.0, 25.0);

        // Work in signed 16-bit values so negative noise is represented safely.
        cv::Mat original_signed;
        original.convertTo(original_signed, CV_16SC3);
        cv::Mat noisy_signed;
        cv::add(original_signed, noise, noisy_signed);

        cv::Mat noisy;
        noisy_signed.convertTo(noisy, CV_8UC3);

        const auto noise_end = std::chrono::steady_clock::now();
        if (!cv::imwrite((results_dir / "noisy.png").string(), noisy))
        {
            std::cerr << "Could not save results/noisy.png.\n";
            return 1;
        }

        // The bilateral filter smooths similar-color areas while preserving edges.
        constexpr int filter_radius = 4;
        constexpr int filter_diameter = 2 * filter_radius + 1;
        constexpr double sigma_spatial = 75.0;
        constexpr double sigma_color = 75.0;

        cv::Mat opencv_result;
        const auto opencv_start = std::chrono::steady_clock::now();
        cv::bilateralFilter(
            noisy, opencv_result, filter_diameter, sigma_color, sigma_spatial);
        const auto opencv_end = std::chrono::steady_clock::now();
        if (!cv::imwrite((results_dir / "bilateral_opencv.png").string(), opencv_result))
        {
            std::cerr << "Could not save results/bilateral_opencv.png.\n";
            return 1;
        }

        constexpr int warmup_runs = 1;
        constexpr int timed_runs = 5;
        const BenchmarkResult scalar_benchmark = benchmarkFilter(
            [&]() {
                return bilateralFilterScalar(
                    noisy, filter_radius, sigma_spatial, sigma_color);
            },
            warmup_runs,
            timed_runs);
        if (!cv::imwrite(
                (results_dir / "bilateral_scalar.png").string(), scalar_benchmark.image))
        {
            std::cerr << "Could not save results/bilateral_scalar.png.\n";
            return 1;
        }

        const bool avx2_available = bilateralSimdAvailable();
        const BenchmarkResult simd_benchmark = benchmarkFilter(
            [&]() {
                return bilateralFilterSimd(
                    noisy, filter_radius, sigma_spatial, sigma_color);
            },
            warmup_runs,
            timed_runs);
        if (!cv::imwrite(
                (results_dir / "bilateral_simd.png").string(), simd_benchmark.image))
        {
            std::cerr << "Could not save results/bilateral_simd.png.\n";
            return 1;
        }

        const auto total_end = std::chrono::steady_clock::now();

        const auto noise_time =
            std::chrono::duration<double, std::milli>(noise_end - total_start).count();
        const auto opencv_time =
            std::chrono::duration<double, std::milli>(opencv_end - opencv_start).count();
        const auto total_time =
            std::chrono::duration<double, std::milli>(total_end - total_start).count();

        const double scalar_simd_psnr =
            calculatePsnr(scalar_benchmark.image, simd_benchmark.image);
        const double scalar_original_psnr =
            calculatePsnr(original, scalar_benchmark.image);
        const double simd_original_psnr =
            calculatePsnr(original, simd_benchmark.image);
        const double opencv_original_psnr = calculatePsnr(original, opencv_result);
        const double scalar_original_ssim =
            calculateGlobalSsim(original, scalar_benchmark.image);
        const double simd_original_ssim =
            calculateGlobalSsim(original, simd_benchmark.image);
        const double opencv_original_ssim =
            calculateGlobalSsim(original, opencv_result);
        const double speedup =
            scalar_benchmark.average_milliseconds / simd_benchmark.average_milliseconds;

        std::cout << "Saved noisy image: results/noisy.png\n";
        std::cout << "Saved OpenCV reference: results/bilateral_opencv.png\n";
        std::cout << "Saved scalar result: results/bilateral_scalar.png\n";
        std::cout << "Saved SIMD result: results/bilateral_simd.png\n";
        std::cout << "Noise generation time: " << noise_time << " ms\n";
        std::cout << "OpenCV bilateral filter time: " << opencv_time << " ms\n";
        std::cout << "Benchmark: " << warmup_runs << " warm-up and "
                  << timed_runs << " timed runs; reported filter times are timed-run averages.\n";
        std::cout << "AVX2 support: " << (avx2_available ? "available" : "unavailable") << "\n";
        std::cout << "SIMD execution path: "
                  << (avx2_available ? "AVX2" : "scalar fallback") << "\n";
        std::cout << "Scalar bilateral average time: "
                  << scalar_benchmark.average_milliseconds << " ms\n";
        std::cout << "SIMD bilateral average time: "
                  << simd_benchmark.average_milliseconds << " ms\n";
        std::cout << "Scalar / SIMD speedup: " << speedup << "x\n";
        std::cout << "Scalar-vs-SIMD PSNR: " << scalar_simd_psnr << " dB\n";
        std::cout << "Scalar vs clean original: PSNR " << scalar_original_psnr
                  << " dB, global SSIM " << scalar_original_ssim << "\n";
        std::cout << "SIMD vs clean original: PSNR " << simd_original_psnr
                  << " dB, global SSIM " << simd_original_ssim << "\n";
        std::cout << "OpenCV vs clean original: PSNR " << opencv_original_psnr
                  << " dB, global SSIM " << opencv_original_ssim << "\n";
        std::cout << "Total processing time: " << total_time << " ms\n";

        if (show_windows)
        {
            try
            {
                cv::imshow("Original image", original);
                cv::imshow("Image with Gaussian noise", noisy);
                cv::imshow("OpenCV bilateral reference", opencv_result);
                cv::imshow("Custom scalar bilateral denoising", scalar_benchmark.image);
                cv::imshow("Custom AVX2 bilateral denoising", simd_benchmark.image);
                std::cout << "Press any key while an image window is active to close the windows.\n";
                cv::waitKey(0);
                cv::destroyAllWindows();
            }
            catch (const cv::Exception& error)
            {
                std::cerr << "Image windows are unavailable; output files were still saved. "
                          << error.what() << "\n";
            }
        }
        else
        {
            std::cout << "GUI display skipped (--no-gui).\n";
        }

        return 0;
    }
    catch (const cv::Exception& error)
    {
        std::cerr << "OpenCV error: " << error.what() << "\n";
        return 1;
    }
    catch (const std::filesystem::filesystem_error& error)
    {
        std::cerr << "File-system error: " << error.what() << "\n";
        return 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Unexpected error: " << error.what() << "\n";
        return 1;
    }
}
