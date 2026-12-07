# COA Image Denoising — Scalar and AVX2 Bilateral Filters

This beginner-friendly program adds repeatable Gaussian noise to a color image, then compares a custom scalar bilateral filter, a custom AVX2 bilateral filter, and OpenCV's bilateral filter reference.

## Project layout

```text
COA-Image-Denoising/
|-- images/
|   `-- original.png
|-- results/
|   |-- noisy.png
|   |-- bilateral_opencv.png
|   |-- bilateral_scalar.png
|   `-- bilateral_simd.png
|-- include/
|   |-- bilateral_scalar.h
|   `-- bilateral_simd.h
|-- dataset/
|   |-- clean/
|   `-- noisy/
|-- src/
|   |-- main.cpp
|   |-- bilateral_scalar.cpp
|   |-- bilateral_simd.cpp
|   `-- prepare_dataset.cpp
`-- .vscode/
    |-- c_cpp_properties.json
    `-- tasks.json
```

Put the input color image at `images/original.png`. The program creates `results/` if it is missing and saves:

- `results/noisy.png` — the source image with generated Gaussian noise.
- `results/bilateral_opencv.png` — OpenCV's result, kept as a reference.
- `results/bilateral_scalar.png` — the result from the custom scalar implementation.
- `results/bilateral_simd.png` — the result from the custom AVX2 implementation, or scalar fallback if AVX2 is unavailable.

## Requirements

- Windows and the MSYS2 **UCRT64** environment.
- UCRT64 GCC and OpenCV installed in `C:\msys64\ucrt64`.
- The matching UCRT64 Qt6 runtime for this OpenCV build's HighGUI windows. If a GUI-related DLL is missing, open the **MSYS2 UCRT64** terminal and install it with:

  ```bash
  pacman -S mingw-w64-ucrt-x86_64-qt6-base
  ```

The compiler, headers, and libraries must all come from UCRT64. Do not link MSVC or MINGW64 libraries into this build.

## CBSD68 dataset preparation

The official repository is [clausmichele/CBSD68-dataset](https://github.com/clausmichele/CBSD68-dataset). Its `CBSD68/original_png/` folder contains 68 clean lossless PNG references, named `0000.png` through `0067.png`. Put those clean images in `dataset/clean/`; their combined file payload is about 19.2 MiB, before Git metadata and transfer overhead. Other folders named `noisy5`, `noisy10`, `noisy15`, `noisy25`, `noisy35`, and `noisy50` already contain noisy images; do not use those as clean inputs for this utility.

The clean CBSD68 PNGs should be present in `dataset/clean/`. The corrected sigma-25 noisy images used for the current benchmark and quality comparison are in `dataset/noisy_sigma25_corrected/`. GitHub reports the repository's overall size as about 185,652 KB. The sparse-checkout commands below request only the clean PNG folder, not the full repository history or the other noisy folders; actual transfer size also includes Git metadata. Use them only if you still need to download the dataset.

In the MSYS2 UCRT64 terminal, from the project folder:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/clausmichele/CBSD68-dataset.git cbsd68-download
cd cbsd68-download
git sparse-checkout set CBSD68/original_png
cd ..
mkdir -p dataset/clean dataset/noisy
cp -n cbsd68-download/CBSD68/original_png/*.png dataset/clean/
```

The `cp -n` option skips files already in `dataset/clean`; it does not replace existing clean images. Keep the official CBSD68 filenames in `dataset/clean/`. The utility writes generated PNGs with matching base filenames under `dataset/noisy/`.

### Build and run the noise-generation utility

From the project folder in the UCRT64 terminal:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -I/ucrt64/include/opencv5 src/prepare_dataset.cpp -L/ucrt64/lib -lopencv_imgcodecs -lopencv_core -o prepare_dataset.exe
./prepare_dataset.exe
```

By default, the utility reads `dataset/clean/`, writes `dataset/noisy/`, and generates additive Gaussian noise with sigma 25 on the 8-bit pixel scale. To choose a different positive sigma:

```bash
./prepare_dataset.exe --sigma 25
```

Optional `--clean-dir PATH` and `--noisy-dir PATH` arguments let you test or use other folders. For example:

```bash
./prepare_dataset.exe --clean-dir dataset/clean --noisy-dir dataset/noisy --sigma 25
```

Each clean file gets a deterministic random-number seed derived from a fixed seed and its filename. With the same clean image and sigma, its noisy output can be reproduced. Gaussian noise is generated in a floating-point matrix because OpenCV's normal-distribution RNG does not correctly produce the requested values into a signed 16-bit matrix. Existing noisy output files are loaded and checked for matching dimensions, then left untouched rather than generated again. To generate a different noise level without mixing it with existing outputs, use a new output folder, for example `./prepare_dataset.exe --sigma 50 --noisy-dir dataset/noisy_sigma50`. The utility reports how many clean images loaded, how many noisy images were generated and verified, how many existing outputs were verified, and any errors. It also checks saved noisy images against the corresponding clean dimensions. Only PNG, JPEG, and BMP inputs are scanned.

Before running the utility, confirm `dataset/clean/` contains the official clean CBSD68 images. The program prints errors and exits unsuccessfully if the clean folder is empty or an image cannot be loaded.

If you launch `prepare_dataset.exe` from PowerShell and it exits immediately without a message, PowerShell may not have the UCRT64 runtime DLL folder on its `PATH`. Add it for the current terminal session, then run the program:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\prepare_dataset.exe --sigma 25
```

This changes `PATH` only for the current PowerShell session. In the MSYS2 UCRT64 terminal, the UCRT64 DLL folder is normally already on `PATH`.

### Build and run the scalar-versus-AVX2 dataset benchmark

The benchmark first validates all 68 clean/noisy filename pairs, image readability, color format, and dimensions. It stops instead of benchmarking if AVX2 is unavailable, so its SIMD measurements cannot silently be measurements of the scalar fallback. It uses the same noisy images and bilateral parameters as the demo (radius 4, spatial sigma 75, color sigma 75), performs one warm-up and five timed repetitions per filter per image, alternates which filter runs first, and reports per-image medians. Image loading and CSV writing are outside the timed filter calls.

From the MSYS2 UCRT64 terminal, run:

```bash
cd /c/COA_Project/COA-Image-Denoising
g++ -std=c++17 -O2 -Wall -Wextra -I/ucrt64/include/opencv5 -Iinclude src/benchmark.cpp src/bilateral_scalar.cpp src/bilateral_simd.cpp -L/ucrt64/lib -lopencv_imgcodecs -lopencv_core -o benchmark.exe
./benchmark.exe
```

The corrected benchmark defaults to `dataset/clean/` and `dataset/noisy_sigma25_corrected/`, and saves per-image results to `results/benchmark_corrected.csv`. Scalar and SIMD receive the same loaded `cv::Mat` for each image and identical filter parameters (radius 4, spatial sigma 75, color sigma 75). Both implementations exclude neighbors outside image bounds. The SIMD implementation uses a vectorized exponential approximation, so tiny output differences from scalar are possible. The terminal reports the sum of per-image median times for each implementation, aggregate speedup (`total scalar / total SIMD`), median per-image speedup, mean per-image speedup, and any image failures. It requires 68 matching, readable, dimension-compatible clean/noisy pairs and stops on an invalid dataset. Run from the project directory so the relative paths work. The previous `results/benchmark.csv` is not overwritten.

```bash
./benchmark.exe
```

Optional arguments select other inputs or a different output file:

```bash
./benchmark.exe --clean-dir dataset/clean --noisy-dir dataset/noisy_sigma25_corrected --output results/benchmark_corrected.csv
```

### Evaluate image quality

Build and run the separate quality evaluator from the UCRT64 terminal:

```bash
cd /c/COA_Project/COA-Image-Denoising
g++ -std=c++17 -O2 -Wall -Wextra -I/ucrt64/include/opencv5 -Iinclude src/evaluate_quality.cpp src/bilateral_scalar.cpp src/bilateral_simd.cpp -L/ucrt64/lib -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o evaluate_quality.exe
./evaluate_quality.exe
```

The evaluator compares each noisy image and each filter output against the matching clean reference. Its default noisy input is `dataset/noisy_sigma25_corrected/`, generated by the fixed floating-point utility, and its corrected output is `results/quality_metrics_corrected.csv`; optional `--clean-dir`, `--noisy-dir`, and `--output` arguments select other paths. Scalar and SIMD use the same noisy image and the demo's parameters (radius 4, spatial sigma 75, color sigma 75). PSNR is computed over all BGR samples; identical images return positive infinity. SSIM is a local-window calculation: it uses an 11×11 Gaussian window with sigma 1.5, the usual `C1` and `C2` constants for an 8-bit range, computes the map independently for each BGR channel, then averages the map over pixels and channels. OpenCV's Gaussian border handling is used consistently. This is a local SSIM metric, not a simplified global mean/variance score.

Per-image values are saved to `results/quality_metrics_corrected.csv`. The program reports mean and median for all six metrics and prints any missing, unreadable, mismatched, or failed image pairs rather than silently treating them as successes. An older build of the dataset utility generated invalid noisy images because it asked OpenCV's normal-distribution RNG to fill a signed 16-bit matrix. The fixed utility generates Gaussian values in `CV_32FC3`. Existing files in `dataset/noisy/` are deliberately not overwritten; corrected copies were generated in a separate directory:

```bash
./prepare_dataset.exe --sigma 25 --noisy-dir dataset/noisy_sigma25_corrected
./evaluate_quality.exe --noisy-dir dataset/noisy_sigma25_corrected --output results/quality_metrics_corrected.csv
```

The quality evaluator's default arguments already use the corrected noisy folder and corrected CSV filename, so it can also be run with `./evaluate_quality.exe`.

### Create the final experimental summary and graphs

The Python analysis utility reads benchmark and quality CSV files, checks row coverage and values, joins results by image filename, and writes:

- `results/final_summary.csv`
- `results/per_image_comparison.csv`
- `results/experiment_report.md`
- Four graphs under `results/graphs/`

Python 3 and Matplotlib are required. Run it from the project directory:

```powershell
python tools\analyze_experiment.py
```

The utility keeps the mean per-image speedup distinct from aggregate speedup (sum of scalar medians divided by sum of SIMD medians). It also reports any missing, duplicate, unmatched, or invalid rows. To analyze only the corrected CSV files and create separate corrected outputs without reading image folders or overwriting earlier reports, run:

```powershell
python tools\analyze_experiment.py `
  --csv-only `
  --benchmark-csv results\benchmark_corrected.csv `
  --quality-csv results\quality_metrics_corrected.csv `
  --benchmark-noisy-dir dataset\noisy_sigma25_corrected `
  --quality-noisy-dir dataset\noisy_sigma25_corrected `
  --summary-output results\final_summary_corrected.csv `
  --comparison-output results\per_image_comparison_corrected.csv `
  --report-output results\experiment_report_corrected.md `
  --graphs-dir results\graphs_corrected
```

This uses the known 68 CBSD68 filenames (`0000.png`–`0067.png`) to check CSV coverage. It reads no image files and does not alter the original or corrected benchmark/quality CSVs.

## Build and run in the MSYS2 UCRT64 terminal

Open the **MSYS2 UCRT64** terminal, change to this project folder, and compile:

```bash
cd /c/COA_Project/COA-Image-Denoising
g++ -std=c++17 -O2 -Wall -Wextra -I/ucrt64/include/opencv5 -Iinclude src/main.cpp src/bilateral_scalar.cpp src/bilateral_simd.cpp -L/ucrt64/lib -lopencv_highgui -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o bilateral_denoise.exe
```

To display the original, noisy, and denoised images, run:

```bash
./bilateral_denoise.exe
```

Press a key while an image window is active to close the windows. To run without opening GUI windows (for example, in a terminal-only session), use:

```bash
./bilateral_denoise.exe --no-gui
```

Run the commands from the project folder so that `images/original.png` and the `results/` output paths resolve correctly.

In VS Code, you can also open this project folder and press **Ctrl+Shift+B** to build using the included UCRT64 task. Then use the integrated terminal to run either command above.

## What the program does

1. Loads `images/original.png` as a three-channel color image and reports an error if it is missing or invalid.
2. Uses OpenCV's random-number generator with a fixed seed to create zero-mean Gaussian noise. The fixed seed makes noise generation repeatable for the same input image.
3. Adds the noise using signed 16-bit temporary values, then converts back to an 8-bit color image so values below 0 and above 255 are safely clipped.
4. Saves the noisy image as `results/noisy.png`.
5. Runs OpenCV's `bilateralFilter` once as a reference and saves `results/bilateral_opencv.png`.
6. Warms up and times the custom scalar and SIMD filters on the same noisy image with matching parameters. It saves `results/bilateral_scalar.png` and `results/bilateral_simd.png`.
7. Reports average filter times, scalar-to-SIMD speedup, PSNR between the scalar and SIMD outputs, and PSNR/SSIM for each filtered result versus the original clean image.
8. Displays the original, noisy, OpenCV, scalar, and SIMD images when GUI windows are available.

### How the scalar bilateral filter works

For each source pixel, the scalar implementation visits neighboring pixels inside a square radius. It clips that square at the image edges, so it never reads outside the image. For each neighbor it computes:

- A spatial Gaussian weight from the horizontal and vertical pixel offsets.
- A color Gaussian weight from the squared Euclidean distance between the center and neighbor BGR colors.
- The product of the two weights, which is used to accumulate each color channel and the total weight.

In formula form, the combined weight is `exp(-0.5 * ((dx/sigma_spatial)^2 + (dy/sigma_spatial)^2 + (dB/sigma_color)^2 + (dG/sigma_color)^2 + (dR/sigma_color)^2))`. The filter output channel is the sum of `weight * neighbor_channel`, divided by the sum of all neighbor weights.

It divides each weighted channel sum by the total weight and stores the normalized color. Floating-point intermediates avoid integer overflow and reduce rounding during accumulation. The spatial Gaussian for each offset is precomputed once and reused.

The scalar and SIMD filters use radius 4 (diameter 9), spatial sigma 75, and color sigma 75, matching the values passed to OpenCV. The SIMD implementation processes eight adjacent output pixels at a time. Each AVX2 lane handles one output pixel while visiting the same clipped neighborhood as the scalar implementation. Safe scalar pixel loads gather BGR values into vectors; lanes beyond the right image edge receive zero weights. Color-distance arithmetic, exponential color weights, and weighted channel accumulation use AVX2 float vectors.

The SIMD exponential uses range reduction and a degree-7 Taylor polynomial to approximate `exp(-x)` for `0 <= x <= 80`; the estimated polynomial error is below about `2e-6`. The calculation uses single-precision vectors, while the scalar baseline accumulates in double precision. The measured PSNR between their output images shows the actual image-level effect of these approximations and rounding differences.

AVX2 code is isolated using GCC's per-function `target("avx2")` attribute and selected only after a runtime CPU feature check. This deliberately avoids compiling the whole application with `-mavx2`, so the program can safely call the preserved scalar filter when AVX2 is unavailable. On a CPU without AVX2, the SIMD API falls back to the scalar implementation and its reported speedup will not represent SIMD acceleration.

PSNR and SSIM against `images/original.png` use the original clean image as ground truth. Metrics are printed for the scalar, SIMD, and OpenCV reference results. SSIM here is a global per-channel calculation, not the usual sliding-window SSIM. Filter times are averages of five measured runs after one warm-up run; image I/O, quality metrics, and GUI display are excluded. OpenCV is shown as a reference, not as the custom SIMD implementation.

The build uses `-O2`, so GCC optimizes both the scalar baseline and AVX2 implementation. The earlier scalar timing from an unoptimized build is not directly comparable to these measurements. Noise generation is reported separately; image I/O, quality metrics, and GUI display are excluded from the filter times.

## Troubleshooting

- **Input image error:** check that the file is named `original.png` and is inside the project's `images/` folder.
- **Header not found:** ensure you are using MSYS2 UCRT64 and that OpenCV headers are installed under `/ucrt64/include/opencv5`.
- **Undefined filter or OpenCV references:** compile all three source files, include `-Iinclude`, and keep the four `-l` arguments after the source files.
- **No AVX2 acceleration:** the program prints the detected path and automatically uses the scalar fallback if AVX2 is unavailable. The custom AVX2 path requires an x86/x64 GCC build with function-target attribute support.
- **OpenCV or Qt DLL missing when running:** launch from an MSYS2 UCRT64 terminal, which provides `/ucrt64/bin` on `PATH`. If Qt runtime DLLs are missing, install `mingw-w64-ucrt-x86_64-qt6-base` as shown above.
- **GUI/display error:** run `./bilateral_denoise.exe --no-gui`. The program still saves both output images.

The project now has scalar and AVX2 bilateral implementations, with OpenCV retained as a reference. Non-Local Means is not implemented yet.
