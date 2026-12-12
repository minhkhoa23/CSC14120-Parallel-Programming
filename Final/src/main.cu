#include "versions.h"
#include "cuda_utils.cuh"
#include "v4/streaming.cuh"
#include "v5/workspace.cuh"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>

using namespace std;

namespace {
constexpr array<const char *, 6> stage_names{
    "Preprocess", "DoG detection", "BRIEF", "Hamming matching", "RANSAC / DLT", "Warp & blend"
};
constexpr array pipelines{run_v0, run_v1, run_v2, run_v3};
constexpr int streaming_version = 4;
constexpr int workspace_version = 5;
constexpr array<const char *, 4> ransac_steps{
    "select_ms", "collect_inliers_ms", "refit_ms", "score_refined_ms"
};

std::string cuda_device_name() {
    int device;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    return properties.name;
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw runtime_error(
                "Usage: stitch left right output --version <0|1|2|3|4|5> [--runs N] [--metrics result.json]"
                " [--profile-ransac]");
        int runs = 5, version = 0;
        string metrics;
        Params params;
        for (int i = 4; i < argc; ++i) {
            string arg = argv[i];
            if (arg == "--profile-ransac") {
                params.profile_ransac = true;
                continue;
            }
            if (i + 1 >= argc)
                throw runtime_error("Missing option value");
            string value = argv[++i];
            if (arg == "--metrics")
                metrics = value;
            else {
                size_t used = 0;
                int number = stoi(value, &used);
                if (used != value.size())
                    throw runtime_error("Invalid integer option");
                if (arg == "--runs")
                    runs = number;
                else if (arg == "--version")
                    version = number;
                else
                    throw runtime_error("Unknown option: " + arg);
            }
        }
        if (version < 0 || version > workspace_version)
            throw runtime_error("Available versions are 0 through 5");
        if (runs < 1)
            throw runtime_error("Runs must be positive");
        bool uses_cuda = version != 0;
        if (params.profile_ransac && !uses_cuda)
            throw runtime_error("--profile-ransac requires a CUDA version (1 through 5)");
        auto a = read_image(argv[1]), b = read_image(argv[2]);
        optional<v4::InputStaging> staging;
        optional<v5::Workspace> workspace;
        double stream_setup_ms = 0;
        if (version == streaming_version || version == workspace_version) {
            auto begin = chrono::high_resolution_clock::now();
            if (version == workspace_version)
                workspace.emplace(a.rgb.size(), b.rgb.size());
            else
                staging.emplace(a.rgb.size(), b.rgb.size());
            stream_setup_ms = chrono::duration<double, milli>(
                chrono::high_resolution_clock::now() - begin).count();
        }
        PipelineResult result;
        auto pipeline = [&] {
            if (workspace)
                return run_v5(a, b, params, *workspace, move(result.panorama));
            if (staging)
                return run_v4(a, b, params, *staging);
            return pipelines[version](a, b, params);
        };
        const bool streams = staging || workspace;
        double warmup_ms = 0, warmup_host_panorama_ms = 0;
        size_t warmup_growths = 0;
        if (streams) {
            const auto begin = chrono::high_resolution_clock::now();
            auto warmup = pipeline();
            warmup_ms = chrono::duration<double, milli>(
                chrono::high_resolution_clock::now() - begin).count();
            if (workspace) {
                result.panorama = move(warmup.panorama);
                warmup_growths = workspace->device_growths;
                warmup_host_panorama_ms = workspace->host_panorama_prepare_ms;
            }
        } else {
            pipeline();
        }
        string gpu = uses_cuda ? cuda_device_name() : "";
        vector<array<double, 6>> stages;
        vector<double> totals;
        double h2d = 0, d2h = 0;
        double image_h2d = 0, input_preprocess_span = 0;
        double host_panorama_prepare_ms = 0;
        array<double, ransac_steps.size()> ransac_profile{};
        for (int run = 0; run < runs; ++run) {
            auto begin = chrono::high_resolution_clock::now();
            auto current = pipeline();
            auto end = chrono::high_resolution_clock::now();
            totals.push_back(chrono::duration<double, milli>(end - begin).count());
            stages.push_back(current.ms);
            h2d += current.h2d_ms / runs;
            d2h += current.d2h_ms / runs;
            image_h2d += current.image_h2d_ms / runs;
            input_preprocess_span += current.input_preprocess_span_ms / runs;
            if (workspace)
                host_panorama_prepare_ms += workspace->host_panorama_prepare_ms / runs;
            if (params.profile_ransac)
                for (size_t step = 0; step < ransac_profile.size(); ++step)
                    ransac_profile[step] += current.ransac_profile_ms[step] / runs;
            result = move(current);
        }
        write_image(argv[3], result.panorama);
        array<double, 6> means{};
        for (const auto &row : stages)
            for (int s = 0; s < 6; ++s)
                means[s] += row[s] / runs;
        double mean = accumulate(totals.begin(), totals.end(), 0.0) / runs, variance = 0;
        for (double t : totals)
            variance += (t - mean) * (t - mean) / runs;
        double kernel = accumulate(means.begin(), means.end(), 0.0);
        double fastest = *min_element(totals.begin(), totals.end());
        double stddev = sqrt(variance);
        cout << "V" << version << ' ' << (version == 0 ? "CPU" : gpu)
             << ", " << runs << " timed runs after warm-up\n";
        for (int s = 0; s < 6; ++s)
            cout << "Stage " << s + 1 << " (" << stage_names[s] << "): " << means[s] << " ms\n";
        if (uses_cuda) {
            cout << "Total GPU kernel time: " << kernel << " ms\n";
            cout << "Total H2D + D2H transfer time: " << h2d + d2h << " ms\n";
        }
        if (streams) {
            cout << "RGB H2D on both streams (sum): " << image_h2d << " ms\n"
                 << "RGB H2D + preprocessing (elapsed): " << input_preprocess_span << " ms\n"
                 << "One-time stream and pinned buffer setup: " << stream_setup_ms << " ms\n";
        }
        if (workspace) {
            cout << "Host panorama preparation: " << host_panorama_prepare_ms << " ms\n"
                 << "V5 workspace growths during measurement: "
                 << workspace->device_growths - warmup_growths << '\n'
                 << "V5 cached device scratch: " << workspace->device_bytes() << " bytes\n";
        }
        cout << "End-to-end excluding disk I/O: " << mean << " ms (min " << fastest
             << " ms, stddev " << stddev << " ms)\n";
        if (params.profile_ransac)
            for (size_t step = 0; step < ransac_profile.size(); ++step)
                cout << "RANSAC " << ransac_steps[step] << ": " << ransac_profile[step] << " ms\n";
        if (!metrics.empty()) {
            ofstream out(metrics);
            if (!out)
                throw runtime_error("Cannot write metrics");
            out << setprecision(12) << "{\n\"version\":" << version << ",\"runs\":" << runs
                << ",\"seed\":" << params.seed << ",\"input_a\":[" << a.w << ',' << a.h << "],\"input_b\":[" << b.w
                << ',' << b.h << "],\n";
            out << "\"params\":{\"max_keypoints\":" << params.max_keypoints
                << ",\"contrast\":" << params.contrast << ",\"ratio\":" << params.ratio
                << ",\"ransac_iterations\":" << params.iterations
                << ",\"reprojection_px\":" << params.reprojection
                << ",\"brief_bits\":256,\"patch_size\":31},\n";
            out << "\"stage_mean_ms\":[";
            for (int s = 0; s < 6; ++s)
                out << (s ? "," : "") << means[s];
            out << "],\"runs_stage_ms\":[";
            for (int r = 0; r < runs; ++r) {
                out << (r ? ",[" : "[");
                for (int s = 0; s < 6; ++s)
                    out << (s ? "," : "") << stages[r][s];
                out << ']';
            }
            out << "],\"runs_e2e_ms\":[";
            for (int r = 0; r < runs; ++r)
                out << (r ? "," : "") << totals[r];
            out << "],\"mean_ms\":" << mean
                << ",\"min_ms\":" << fastest << ",\"stddev_ms\":" << stddev;
            out << ",\"keypoints\":[" << result.points_a << ',' << result.points_b
                << "],\"matches\":" << result.matches
                << ",\"inliers\":" << result.model.inliers.size()
                << ",\"inlier_error_px\":" << result.model.error << ",\"H_B_to_A\":[";
            for (int i = 0; i < 9; ++i)
                out << (i ? "," : "") << result.model.h[i];
            out << "],\"panorama_size\":[" << result.panorama.w << ',' << result.panorama.h
                << "],\"panorama_origin\":[" << result.panorama.origin[0] << ','
                << result.panorama.origin[1] << ']';
            if (uses_cuda) {
                out << ",\"gpu\":" << quoted(gpu) << ",\"gpu_kernel_ms\":" << kernel
                    << ",\"transfer_ms\":" << h2d + d2h << ",\"h2d_ms\":" << h2d
                    << ",\"d2h_ms\":" << d2h;
            } else {
                out << ",\"gpu\":null,\"gpu_kernel_ms\":null,\"transfer_ms\":null"
                       ",\"h2d_ms\":null,\"d2h_ms\":null";
            }
            if (streams) {
                out << ",\"streaming\":{\"image_h2d_ms\":" << image_h2d
                    << ",\"input_preprocess_span_ms\":" << input_preprocess_span
                    << ",\"setup_ms\":" << stream_setup_ms
                    << ",\"warmup_ms\":" << warmup_ms << '}';
            }
            if (workspace) {
                out << ",\"workspace\":{\"host_panorama_prepare_ms\":" << host_panorama_prepare_ms
                    << ",\"warmup_host_panorama_prepare_ms\":" << warmup_host_panorama_ms
                    << ",\"warmup_device_growths\":" << warmup_growths
                    << ",\"timed_device_growths\":" << workspace->device_growths - warmup_growths
                    << ",\"cached_device_bytes\":" << workspace->device_bytes()
                    << ",\"cached_host_panorama_bytes\":" << result.panorama.rgb.capacity() << '}';
            }
            if (params.profile_ransac) {
                out << ",\"ransac_profile_ms\":{";
                for (size_t step = 0; step < ransac_profile.size(); ++step)
                    out << (step ? "," : "") << quoted(ransac_steps[step]) << ':' << ransac_profile[step];
                out << '}';
            }
            out << "}\n";
            if (!out)
                throw runtime_error("Cannot finish writing metrics");
        }
    } catch (const exception &e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
