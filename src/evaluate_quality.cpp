#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "bilateral_scalar.h"
#include "bilateral_simd.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr int expected_image_count = 68;
constexpr int filter_radius = 4;
constexpr double sigma_spatial = 75.0;
constexpr double sigma_color = 75.0;
constexpr int ssim_window_size = 11;
constexpr double ssim_gaussian_sigma = 1.5;
constexpr double ssim_c1 = (0.01 * 255.0) * (0.01 * 255.0);
constexpr double ssim_c2 = (0.03 * 255.0) * (0.03 * 255.0);

struct ImagePair
{
    std::string name;
    cv::Mat clean;
    cv::Mat noisy;
};

struct QualityMetrics
{
    std::string name;
    double noisy_psnr;
    double scalar_psnr;
    double simd_psnr;
    double noisy_ssim;
    double scalar_ssim;
    double simd_ssim;
};

struct Options
{
    std::filesystem::path clean_directory = "dataset/clean";
    std::filesystem::path noisy_directory = "dataset/noisy_sigma25_corrected";
    std::filesystem::path output_csv = "results/quality_metrics_corrected.csv";
};

Options parseArguments(int argc, char* argv[])
{
    Options options;
    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--clean-dir" && index + 1 < argc)
        {
            options.clean_directory = argv[++index];
        }
        else if (argument == "--noisy-dir" && index + 1 < argc)
        {
            options.noisy_directory = argv[++index];
        }
        else if (argument == "--output" && index + 1 < argc)
        {
            options.output_csv = argv[++index];
        }
        else
        {
            throw std::invalid_argument(
                "Usage: evaluate_quality.exe [--clean-dir PATH] [--noisy-dir PATH] "
                "[--output CSV]");
        }
    }
    return options;
}

std::vector<std::filesystem::path> pngFiles(const std::filesystem::path& directory)
{
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(directory))
    {
        if (entry.is_regular_file() && entry.path().extension() == ".png")
        {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::vector<ImagePair> loadValidPairs(const Options& options,
                                      std::vector<std::string>& failures)
{
    if (!std::filesystem::is_directory(options.clean_directory))
    {
        throw std::runtime_error("Missing clean-image folder: " +
                                 options.clean_directory.string());
    }
    if (!std::filesystem::is_directory(options.noisy_directory))
    {
        throw std::runtime_error("Missing noisy-image folder: " +
                                 options.noisy_directory.string());
    }

    std::map<std::string, std::filesystem::path> clean_by_name;
    std::map<std::string, std::filesystem::path> noisy_by_name;
    for (const auto& path : pngFiles(options.clean_directory))
    {
        clean_by_name.emplace(path.filename().string(), path);
    }
    for (const auto& path : pngFiles(options.noisy_directory))
    {
        noisy_by_name.emplace(path.filename().string(), path);
    }
    if (clean_by_name.size() != expected_image_count ||
        noisy_by_name.size() != expected_image_count)
    {
        throw std::runtime_error(
            "Expected 68 clean PNGs and 68 corrected noisy PNGs; found " +
            std::to_string(clean_by_name.size()) + " clean and " +
            std::to_string(noisy_by_name.size()) + " noisy.");
    }

    std::vector<ImagePair> pairs;
    for (const auto& [name, clean_path] : clean_by_name)
    {
        const auto noisy_iterator = noisy_by_name.find(name);
        if (noisy_iterator == noisy_by_name.end())
        {
            failures.push_back(name + ": matching noisy PNG is missing");
            continue;
        }

        ImagePair pair;
        pair.name = name;
        pair.clean = cv::imread(clean_path.string(), cv::IMREAD_COLOR);
        pair.noisy = cv::imread(noisy_iterator->second.string(), cv::IMREAD_COLOR);
        if (pair.clean.empty())
        {
            failures.push_back(name + ": clean image could not be decoded");
            continue;
        }
        if (pair.noisy.empty())
        {
            failures.push_back(name + ": noisy image could not be decoded");
            continue;
        }
        if (pair.clean.type() != CV_8UC3 || pair.noisy.type() != CV_8UC3)
        {
            failures.push_back(name + ": expected 8-bit, three-channel color images");
            continue;
        }
        if (pair.clean.size() != pair.noisy.size())
        {
            failures.push_back(name + ": clean/noisy dimensions do not match");
            continue;
        }
        pairs.push_back(std::move(pair));
    }

    for (const auto& [name, noisy_path] : noisy_by_name)
    {
        (void)noisy_path;
        if (clean_by_name.find(name) == clean_by_name.end())
        {
            failures.push_back(name + ": matching clean PNG is missing");
        }
    }
    if (!failures.empty())
    {
        for (const std::string& failure : failures)
        {
            std::cerr << "Invalid pair: " << failure << "\n";
        }
    }
    return pairs;
}

double calculatePsnr(const cv::Mat& reference, const cv::Mat& comparison)
{
    if (reference.empty() || comparison.empty() ||
        reference.type() != CV_8UC3 || comparison.type() != CV_8UC3 ||
        reference.size() != comparison.size())
    {
        throw std::invalid_argument("PSNR requires matching non-empty CV_8UC3 images.");
    }

    const double squared_error = cv::norm(reference, comparison, cv::NORM_L2SQR);
    if (squared_error == 0.0)
    {
        return std::numeric_limits<double>::infinity();
    }
    const double sample_count =
        static_cast<double>(reference.total()) * reference.channels();
    const double mean_squared_error = squared_error / sample_count;
    return 10.0 * std::log10((255.0 * 255.0) / mean_squared_error);
}

double calculateSsim(const cv::Mat& reference, const cv::Mat& comparison)
{
    if (reference.empty() || comparison.empty() ||
        reference.type() != CV_8UC3 || comparison.type() != CV_8UC3 ||
        reference.size() != comparison.size())
    {
        throw std::invalid_argument("SSIM requires matching non-empty CV_8UC3 images.");
    }
    if (cv::norm(reference, comparison, cv::NORM_INF) == 0.0)
    {
        return 1.0;
    }

    std::vector<cv::Mat> reference_channels;
    std::vector<cv::Mat> comparison_channels;
    cv::split(reference, reference_channels);
    cv::split(comparison, comparison_channels);

    double channel_ssim_sum = 0.0;
    for (int channel = 0; channel < reference.channels(); ++channel)
    {
        cv::Mat first;
        cv::Mat second;
        reference_channels[static_cast<std::size_t>(channel)].convertTo(first, CV_32F);
        comparison_channels[static_cast<std::size_t>(channel)].convertTo(second, CV_32F);

        // Gaussian-weighted local means, variances, and covariance form the
        // standard Wang et al. SSIM map with an 11x11, sigma-1.5 window.
        cv::Mat first_mean;
        cv::Mat second_mean;
        cv::GaussianBlur(first, first_mean, cv::Size(ssim_window_size, ssim_window_size),
                         ssim_gaussian_sigma, ssim_gaussian_sigma);
        cv::GaussianBlur(second, second_mean, cv::Size(ssim_window_size, ssim_window_size),
                         ssim_gaussian_sigma, ssim_gaussian_sigma);

        cv::Mat first_squared;
        cv::Mat second_squared;
        cv::Mat product;
        cv::multiply(first, first, first_squared);
        cv::multiply(second, second, second_squared);
        cv::multiply(first, second, product);

        cv::Mat first_squared_mean;
        cv::Mat second_squared_mean;
        cv::Mat product_mean;
        cv::GaussianBlur(first_squared, first_squared_mean,
                         cv::Size(ssim_window_size, ssim_window_size),
                         ssim_gaussian_sigma, ssim_gaussian_sigma);
        cv::GaussianBlur(second_squared, second_squared_mean,
                         cv::Size(ssim_window_size, ssim_window_size),
                         ssim_gaussian_sigma, ssim_gaussian_sigma);
        cv::GaussianBlur(product, product_mean,
                         cv::Size(ssim_window_size, ssim_window_size),
                         ssim_gaussian_sigma, ssim_gaussian_sigma);

        cv::Mat first_variance;
        cv::Mat second_variance;
        cv::Mat covariance;
        cv::multiply(first_mean, first_mean, first_variance);
        cv::multiply(second_mean, second_mean, second_variance);
        cv::multiply(first_mean, second_mean, covariance);
        first_variance = first_squared_mean - first_variance;
        second_variance = second_squared_mean - second_variance;
        covariance = product_mean - covariance;
        cv::max(first_variance, 0.0, first_variance);
        cv::max(second_variance, 0.0, second_variance);

        cv::Mat luminance_numerator;
        cv::Mat luminance_denominator;
        cv::Mat contrast_numerator;
        cv::Mat contrast_denominator;
        cv::multiply(first_mean, second_mean, luminance_numerator);
        luminance_numerator = 2.0 * luminance_numerator + ssim_c1;
        cv::multiply(first_mean, first_mean, luminance_denominator);
        cv::multiply(second_mean, second_mean, product);
        luminance_denominator += product + ssim_c1;

        contrast_numerator = 2.0 * covariance + ssim_c2;
        contrast_denominator = first_variance + second_variance + ssim_c2;

        // SSIM = ((2*mu_x*mu_y+C1)*(2*sigma_xy+C2)) /
        //        ((mu_x^2+mu_y^2+C1)*(sigma_x^2+sigma_y^2+C2)).
        cv::Mat ssim_map;
        cv::divide(luminance_numerator.mul(contrast_numerator),
                   luminance_denominator.mul(contrast_denominator),
                   ssim_map);
        channel_ssim_sum += cv::mean(ssim_map)[0];
    }

    // The three BGR channel scores are averaged; channel order does not affect the result.
    return channel_ssim_sum / static_cast<double>(reference.channels());
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0)
    {
        return (values[middle - 1] + values[middle]) / 2.0;
    }
    return values[middle];
}

double mean(const std::vector<double>& values)
{
    double sum = 0.0;
    for (const double value : values)
    {
        sum += value;
    }
    return sum / static_cast<double>(values.size());
}
} // namespace

int main(int argc, char* argv[])
{
    try
    {
        const Options options = parseArguments(argc, argv);
        if (!bilateralSimdAvailable())
        {
            throw std::runtime_error(
                "AVX2 is unavailable; refusing to report scalar fallback output as SIMD.");
        }

        std::vector<std::string> failures;
        const std::vector<ImagePair> pairs = loadValidPairs(options, failures);
        if (pairs.empty())
        {
            std::cerr << "No valid clean/noisy pairs were available for evaluation.\n";
            for (const std::string& failure : failures)
            {
                std::cerr << "Invalid pair: " << failure << "\n";
            }
            return 1;
        }

        if (!options.output_csv.parent_path().empty())
        {
            std::filesystem::create_directories(options.output_csv.parent_path());
        }
        std::ofstream csv(options.output_csv, std::ios::out | std::ios::trunc);
        if (!csv)
        {
            throw std::runtime_error("Could not open output CSV for writing: " +
                                     options.output_csv.string());
        }
        csv << "image_name,noisy_psnr,scalar_psnr,simd_psnr,"
               "noisy_ssim,scalar_ssim,simd_ssim\n";
        csv << std::fixed << std::setprecision(8);

        std::vector<QualityMetrics> metrics;
        metrics.reserve(pairs.size());
        for (const ImagePair& pair : pairs)
        {
            try
            {
                const cv::Mat scalar_output = bilateralFilterScalar(
                    pair.noisy, filter_radius, sigma_spatial, sigma_color);
                const cv::Mat simd_output = bilateralFilterSimd(
                    pair.noisy, filter_radius, sigma_spatial, sigma_color);

                QualityMetrics result{
                    pair.name,
                    calculatePsnr(pair.clean, pair.noisy),
                    calculatePsnr(pair.clean, scalar_output),
                    calculatePsnr(pair.clean, simd_output),
                    calculateSsim(pair.clean, pair.noisy),
                    calculateSsim(pair.clean, scalar_output),
                    calculateSsim(pair.clean, simd_output)};

                csv << result.name << ','
                    << result.noisy_psnr << ','
                    << result.scalar_psnr << ','
                    << result.simd_psnr << ','
                    << result.noisy_ssim << ','
                    << result.scalar_ssim << ','
                    << result.simd_ssim << '\n';
                csv.flush();
                if (!csv)
                {
                    throw std::runtime_error("Failed while writing output CSV: " +
                                             options.output_csv.string());
                }
                metrics.push_back(result);
                std::cout << result.name
                          << ": PSNR noisy/scalar/SIMD = "
                          << result.noisy_psnr << " / "
                          << result.scalar_psnr << " / "
                          << result.simd_psnr << " dB; SSIM = "
                          << result.noisy_ssim << " / "
                          << result.scalar_ssim << " / "
                          << result.simd_ssim << "\n";
            }
            catch (const std::exception& error)
            {
                failures.push_back(pair.name + ": evaluation failed: " + error.what());
            }
        }
        csv.close();
        if (!csv)
        {
            throw std::runtime_error("Failed to finish writing output CSV: " +
                                     options.output_csv.string());
        }

        const auto report_metric = [&metrics](const std::string& label,
                                              double QualityMetrics::*member) {
            std::vector<double> values;
            values.reserve(metrics.size());
            for (const QualityMetrics& result : metrics)
            {
                values.push_back(result.*member);
            }
            std::cout << label << " mean: " << mean(values)
                      << ", median: " << median(std::move(values)) << "\n";
        };

        std::cout << "AVX2 path: confirmed\n";
        std::cout << "Clean-image folder: " << options.clean_directory.string() << "\n";
        std::cout << "Noisy-image folder: " << options.noisy_directory.string() << "\n";
        std::cout << "Valid image pairs evaluated: " << metrics.size() << "\n";
        report_metric("Noisy PSNR (dB)", &QualityMetrics::noisy_psnr);
        report_metric("Scalar PSNR (dB)", &QualityMetrics::scalar_psnr);
        report_metric("SIMD PSNR (dB)", &QualityMetrics::simd_psnr);
        report_metric("Noisy SSIM", &QualityMetrics::noisy_ssim);
        report_metric("Scalar SSIM", &QualityMetrics::scalar_ssim);
        report_metric("SIMD SSIM", &QualityMetrics::simd_ssim);
        std::cout << "Invalid pairs or evaluation failures: " << failures.size() << "\n";
        for (const std::string& failure : failures)
        {
            std::cerr << "Failure: " << failure << "\n";
        }
        std::cout << "CSV saved: " << options.output_csv.string() << "\n";
        return failures.empty() ? 0 : 1;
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
        std::cerr << "Quality evaluation error: " << error.what() << "\n";
        return 1;
    }
}
