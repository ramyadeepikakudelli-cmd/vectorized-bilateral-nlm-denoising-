#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "bilateral_scalar.h"
#include "bilateral_simd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr int expected_image_count = 68;
constexpr int filter_radius = 4;
constexpr double sigma_spatial = 75.0;
constexpr double sigma_color = 75.0;
constexpr int warmup_runs = 1;
constexpr int timed_runs = 5;

struct Options
{
    std::filesystem::path clean_directory = "dataset/clean";
    std::filesystem::path noisy_directory = "dataset/noisy_sigma25_corrected";
    std::filesystem::path output_csv = "results/benchmark_corrected.csv";
};

struct DatasetImage
{
    std::string name;
    cv::Mat clean;
    cv::Mat noisy;
};

struct ImageBenchmark
{
    std::string name;
    int width;
    int height;
    double scalar_median_ms;
    double simd_median_ms;
    double speedup;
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
                "Usage: benchmark.exe [--clean-dir PATH] [--noisy-dir PATH] "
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

std::vector<DatasetImage> loadAndValidateDataset(const Options& options)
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

    const auto clean_files = pngFiles(options.clean_directory);
    const auto noisy_files = pngFiles(options.noisy_directory);
    if (clean_files.size() != expected_image_count ||
        noisy_files.size() != expected_image_count)
    {
        throw std::runtime_error(
            "Expected 68 clean PNGs and 68 corrected noisy PNGs; found " +
            std::to_string(clean_files.size()) + " clean and " +
            std::to_string(noisy_files.size()) + " noisy.");
    }

    std::map<std::string, std::filesystem::path> noisy_by_name;
    for (const auto& path : noisy_files)
    {
        noisy_by_name.emplace(path.filename().string(), path);
    }

    std::map<std::string, std::filesystem::path> clean_by_name;
    for (const auto& path : clean_files)
    {
        clean_by_name.emplace(path.filename().string(), path);
    }
    for (const auto& [name, path] : noisy_by_name)
    {
        (void)path;
        if (clean_by_name.find(name) == clean_by_name.end())
        {
            throw std::runtime_error("No clean reference matches noisy image: " + name);
        }
    }

    std::vector<DatasetImage> images;
    images.reserve(clean_files.size());
    for (const auto& clean_path : clean_files)
    {
        const std::string name = clean_path.filename().string();
        const auto noisy_iterator = noisy_by_name.find(name);
        if (noisy_iterator == noisy_by_name.end())
        {
            throw std::runtime_error("No noisy image matches clean image: " + name);
        }

        DatasetImage image;
        image.name = name;
        image.clean = cv::imread(clean_path.string(), cv::IMREAD_COLOR);
        image.noisy = cv::imread(noisy_iterator->second.string(), cv::IMREAD_COLOR);
        if (image.clean.empty())
        {
            throw std::runtime_error("Could not load clean image: " + clean_path.string());
        }
        if (image.noisy.empty())
        {
            throw std::runtime_error("Could not load noisy image: " +
                                     noisy_iterator->second.string());
        }
        if (image.clean.type() != CV_8UC3 || image.noisy.type() != CV_8UC3)
        {
            throw std::runtime_error("Image pair must be 8-bit, three-channel color: " + name);
        }
        if (image.clean.size() != image.noisy.size())
        {
            throw std::runtime_error("Clean/noisy dimensions differ for: " + name);
        }
        images.push_back(std::move(image));
    }
    return images;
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

template <typename Filter>
double timeOneRun(Filter&& filter, double& output_checksum)
{
    const auto start = std::chrono::steady_clock::now();
    cv::Mat output = filter();
    const auto end = std::chrono::steady_clock::now();

    // Consume the result after stopping the timer so filtering cannot be discarded.
    const cv::Scalar channel_sums = cv::sum(output);
    output_checksum += channel_sums[0] + channel_sums[1] + channel_sums[2];

    return std::chrono::duration<double, std::milli>(end - start).count();
}

ImageBenchmark benchmarkImage(const DatasetImage& image,
                              std::size_t image_index,
                              double& output_checksum)
{
    const auto scalar_filter = [&image]() {
        return bilateralFilterScalar(
            image.noisy, filter_radius, sigma_spatial, sigma_color);
    };
    const auto simd_filter = [&image]() {
        return bilateralFilterSimd(
            image.noisy, filter_radius, sigma_spatial, sigma_color);
    };

    for (int run = 0; run < warmup_runs; ++run)
    {
        if ((image_index + static_cast<std::size_t>(run)) % 2 == 0)
        {
            (void)timeOneRun(scalar_filter, output_checksum);
            (void)timeOneRun(simd_filter, output_checksum);
        }
        else
        {
            (void)timeOneRun(simd_filter, output_checksum);
            (void)timeOneRun(scalar_filter, output_checksum);
        }
    }

    std::vector<double> scalar_times;
    std::vector<double> simd_times;
    scalar_times.reserve(timed_runs);
    simd_times.reserve(timed_runs);
    for (int run = 0; run < timed_runs; ++run)
    {
        // Reverse the order on alternating repetitions to reduce order bias.
        const bool scalar_first =
            (image_index + static_cast<std::size_t>(run)) % 2 == 0;
        if (scalar_first)
        {
            scalar_times.push_back(timeOneRun(scalar_filter, output_checksum));
            simd_times.push_back(timeOneRun(simd_filter, output_checksum));
        }
        else
        {
            simd_times.push_back(timeOneRun(simd_filter, output_checksum));
            scalar_times.push_back(timeOneRun(scalar_filter, output_checksum));
        }
    }

    const double scalar_median_ms = median(std::move(scalar_times));
    const double simd_median_ms = median(std::move(simd_times));
    return {image.name,
            image.noisy.cols,
            image.noisy.rows,
            scalar_median_ms,
            simd_median_ms,
            scalar_median_ms / simd_median_ms};
}
} // namespace

int main(int argc, char* argv[])
{
    try
    {
        const Options options = parseArguments(argc, argv);
        if (!bilateralSimdAvailable())
        {
            std::cerr << "AVX2 is not available to this executable on this CPU. "
                         "Benchmark stopped to avoid measuring the scalar fallback.\n";
            return 1;
        }
        std::cout << "AVX2 runtime support: available; SIMD calls use the AVX2 path.\n";

        const std::vector<DatasetImage> images = loadAndValidateDataset(options);
        std::cout << "Validated clean/noisy pairs: " << images.size() << "\n";
        std::cout << "Clean-image folder: " << options.clean_directory.string() << "\n";
        std::cout << "Noisy-image folder: " << options.noisy_directory.string() << "\n";
        std::cout << "Filter parameters: radius=" << filter_radius
                  << ", sigma_spatial=" << sigma_spatial
                  << ", sigma_color=" << sigma_color << "\n";
        std::cout << "Timing: " << warmup_runs << " warm-up and "
                  << timed_runs << " timed repetitions per implementation and image.\n";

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
        csv << "image_name,image_width,image_height,scalar_median_ms,"
               "simd_median_ms,speedup,repetition_count\n";
        csv << std::fixed << std::setprecision(6);

        std::vector<ImageBenchmark> results;
        results.reserve(images.size());
        std::vector<std::string> failed_images;
        double output_checksum = 0.0;

        for (std::size_t index = 0; index < images.size(); ++index)
        {
            const DatasetImage& image = images[index];
            try
            {
                ImageBenchmark result =
                    benchmarkImage(image, index, output_checksum);
                csv << result.name << ','
                    << result.width << ','
                    << result.height << ','
                    << result.scalar_median_ms << ','
                    << result.simd_median_ms << ','
                    << result.speedup << ','
                    << timed_runs << '\n';
                csv.flush();
                if (!csv)
                {
                    throw std::runtime_error("Failed while writing output CSV: " +
                                             options.output_csv.string());
                }
                std::cout << result.name
                          << ": scalar median " << result.scalar_median_ms
                          << " ms, SIMD median " << result.simd_median_ms
                          << " ms, speedup " << result.speedup << "x\n";
                results.push_back(std::move(result));
            }
            catch (const std::exception& error)
            {
                std::cerr << "Benchmark failed for " << image.name << ": "
                          << error.what() << "\n";
                failed_images.push_back(image.name);
            }
        }
        csv.close();
        if (!csv)
        {
            throw std::runtime_error("Failed to finish writing output CSV: " +
                                     options.output_csv.string());
        }

        if (results.empty())
        {
            std::cerr << "No images were successfully benchmarked.\n";
            return 1;
        }

        std::vector<double> speedups;
        speedups.reserve(results.size());
        double total_scalar_ms = 0.0;
        double total_simd_ms = 0.0;
        double speedup_sum = 0.0;
        for (const ImageBenchmark& result : results)
        {
            total_scalar_ms += result.scalar_median_ms;
            total_simd_ms += result.simd_median_ms;
            speedup_sum += result.speedup;
            speedups.push_back(result.speedup);
        }

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Successfully benchmarked images: " << results.size() << "\n";
        std::cout << "Failed images: " << failed_images.size() << "\n";
        for (const std::string& name : failed_images)
        {
            std::cout << "  Failed: " << name << "\n";
        }
        std::cout << "Sum of per-image scalar medians: " << total_scalar_ms << " ms\n";
        std::cout << "Sum of per-image SIMD medians: " << total_simd_ms << " ms\n";
        std::cout << "Aggregate speedup (total scalar / total SIMD): "
                  << total_scalar_ms / total_simd_ms << "x\n";
        std::cout << "Median per-image speedup: " << median(speedups) << "x\n";
        std::cout << "Mean per-image speedup: "
                  << speedup_sum / static_cast<double>(speedups.size()) << "x\n";
        std::cout << "Output checksum: " << output_checksum << "\n";
        std::cout << "CSV saved: " << options.output_csv.string() << "\n";
        return failed_images.empty() ? 0 : 1;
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
        std::cerr << "Benchmark setup error: " << error.what() << "\n";
        return 1;
    }
}
