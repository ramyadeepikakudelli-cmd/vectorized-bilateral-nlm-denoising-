#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr double default_sigma = 25.0;
constexpr std::uint64_t base_seed = 0xCB5D680025ULL;

struct Options
{
    std::filesystem::path clean_directory = "dataset/clean";
    std::filesystem::path noisy_directory = "dataset/noisy";
    double sigma = default_sigma;
};

std::uint64_t stableImageSeed(const std::string& filename)
{
    // FNV-1a gives each filename a repeatable stream of Gaussian noise.
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char character : filename)
    {
        hash ^= character;
        hash *= 1099511628211ULL;
    }
    return base_seed ^ hash;
}

bool isSupportedImage(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return extension == ".png" || extension == ".jpg" ||
           extension == ".jpeg" || extension == ".bmp";
}

Options parseArguments(int argc, char* argv[])
{
    Options options;
    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--sigma" && index + 1 < argc)
        {
            std::size_t parsed_characters = 0;
            options.sigma = std::stod(argv[++index], &parsed_characters);
            if (parsed_characters != std::string(argv[index]).size() ||
                !std::isfinite(options.sigma) || options.sigma <= 0.0)
            {
                throw std::invalid_argument("--sigma must be a positive finite number.");
            }
        }
        else if (argument == "--clean-dir" && index + 1 < argc)
        {
            options.clean_directory = argv[++index];
        }
        else if (argument == "--noisy-dir" && index + 1 < argc)
        {
            options.noisy_directory = argv[++index];
        }
        else
        {
            throw std::invalid_argument(
                "Usage: prepare_dataset.exe [--sigma 25] "
                "[--clean-dir PATH] [--noisy-dir PATH]");
        }
    }
    return options;
}

void generateNoisyImage(const cv::Mat& clean,
                        cv::Mat& noisy,
                        double sigma,
                        const std::string& filename)
{
    // OpenCV's normal-distribution RNG requires floating-point matrix data.
    cv::Mat noise(clean.size(), CV_32FC3);
    cv::RNG random_generator(stableImageSeed(filename));
    random_generator.fill(noise, cv::RNG::NORMAL, 0.0, sigma);

    cv::Mat clean_float;
    clean.convertTo(clean_float, CV_32FC3);
    cv::Mat noisy_float;
    cv::add(clean_float, noise, noisy_float);
    noisy_float.convertTo(noisy, CV_8UC3);
}
} // namespace

int main(int argc, char* argv[])
{
    try
    {
        const Options options = parseArguments(argc, argv);
        if (!std::filesystem::is_directory(options.clean_directory))
        {
            std::cerr << "Clean-image folder does not exist: "
                      << options.clean_directory.string() << "\n";
            std::cerr << "Download the clean CBSD68 PNG images into this folder first.\n";
            return 1;
        }

        std::filesystem::create_directories(options.noisy_directory);

        std::vector<std::filesystem::path> clean_files;
        for (const auto& entry : std::filesystem::directory_iterator(options.clean_directory))
        {
            if (entry.is_regular_file() && isSupportedImage(entry.path()))
            {
                clean_files.push_back(entry.path());
            }
        }
        std::sort(clean_files.begin(), clean_files.end());

        if (clean_files.empty())
        {
            std::cerr << "No supported clean images were found in: "
                      << options.clean_directory.string() << "\n";
            return 1;
        }

        std::size_t loaded_count = 0;
        std::size_t generated_count = 0;
        std::size_t existing_count = 0;
        std::size_t error_count = 0;

        std::cout << "Noise sigma: " << options.sigma
                  << " (8-bit pixel scale)\n";
        std::cout << "Fixed base seed: " << base_seed
                  << " (combined with each image filename)\n";

        for (const auto& clean_path : clean_files)
        {
            const cv::Mat clean = cv::imread(clean_path.string(), cv::IMREAD_COLOR);
            if (clean.empty() || clean.type() != CV_8UC3)
            {
                std::cerr << "Could not load a supported 8-bit color image: "
                          << clean_path.string() << "\n";
                ++error_count;
                continue;
            }
            ++loaded_count;

            const std::filesystem::path noisy_path =
                options.noisy_directory / (clean_path.stem().string() + ".png");
            if (std::filesystem::exists(noisy_path))
            {
                const cv::Mat existing =
                    cv::imread(noisy_path.string(), cv::IMREAD_COLOR);
                if (existing.empty() || existing.size() != clean.size())
                {
                    std::cerr << "Existing noisy image is unreadable or has different "
                                 "dimensions; it was not overwritten: "
                              << noisy_path.string() << "\n";
                    ++error_count;
                    continue;
                }

                std::cout << "Already exists; dimensions match: "
                          << clean_path.filename().string() << " ("
                          << clean.cols << " x " << clean.rows << ")\n";
                ++existing_count;
                continue;
            }

            cv::Mat noisy;
            generateNoisyImage(clean, noisy, options.sigma,
                               clean_path.filename().string());
            if (noisy.size() != clean.size())
            {
                std::cerr << "Generated noisy image has unexpected dimensions for: "
                          << clean_path.filename().string() << "\n";
                ++error_count;
                continue;
            }
            if (!cv::imwrite(noisy_path.string(), noisy))
            {
                std::cerr << "Could not save noisy image: "
                          << noisy_path.string() << "\n";
                ++error_count;
                continue;
            }

            const cv::Mat saved_noisy =
                cv::imread(noisy_path.string(), cv::IMREAD_COLOR);
            if (saved_noisy.empty() || saved_noisy.size() != clean.size())
            {
                std::cerr << "Saved noisy image failed its load/dimension check: "
                          << noisy_path.string() << "\n";
                ++error_count;
                continue;
            }

            std::cout << "Generated and verified: "
                      << clean_path.filename().string() << " -> "
                      << noisy_path.filename().string() << " ("
                      << clean.cols << " x " << clean.rows << ")\n";
            ++generated_count;
        }

        std::cout << "Clean images successfully loaded: " << loaded_count << "\n";
        std::cout << "Noisy images generated and verified: " << generated_count << "\n";
        std::cout << "Existing noisy images verified (not overwritten): "
                  << existing_count << "\n";
        std::cout << "Errors: " << error_count << "\n";
        return loaded_count > 0 && error_count == 0 ? 0 : 1;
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
        std::cerr << "Dataset preparation error: " << error.what() << "\n";
        return 1;
    }
}
