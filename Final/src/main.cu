#include "versions.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace std;

namespace {
constexpr array<const char *, 6> stage_names{
    "Preprocess", "DoG detection", "BRIEF", "Hamming matching", "RANSAC / DLT", "Warp & blend"
};
}

int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw runtime_error(
                "Usage: stitch left right output --version <0|1> [--runs N] [--metrics result.json]");
        int runs = 5, version = 0;
        string metrics;
        for (int i = 4; i < argc; ++i) {
            string arg = argv[i];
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
        if (version != 0 && version != 1)
            throw runtime_error("Available versions are 0 and 1");
        if (runs < 1)
            throw runtime_error("Runs must be positive");
        auto pipeline = version == 0 ? run_v0 : run_v1;
        auto a = read_image(argv[1]), b = read_image(argv[2]);
        Params params;
        pipeline(a, b, params);
        string gpu = version == 1 ? gpu_name_v1() : "";
        vector<array<double, 6>> stages;
        vector<double> totals;
        double h2d = 0, d2h = 0;
        PipelineResult result;
        for (int run = 0; run < runs; ++run) {
            auto begin = chrono::high_resolution_clock::now();
            auto current = pipeline(a, b, params);
            auto end = chrono::high_resolution_clock::now();
            totals.push_back(chrono::duration<double, milli>(end - begin).count());
            stages.push_back(current.ms);
            h2d += current.h2d_ms / runs;
            d2h += current.d2h_ms / runs;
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
        if (version == 1) {
            cout << "Total GPU kernel time: " << kernel << " ms\n";
            cout << "Total H2D + D2H transfer time: " << h2d + d2h << " ms\n";
        }
        cout << "End-to-end excluding disk I/O: " << mean << " ms (min " << fastest
             << " ms, stddev " << stddev << " ms)\n";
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
            if (version == 1) {
                out << ",\"gpu\":" << quoted(gpu) << ",\"gpu_kernel_ms\":" << kernel
                    << ",\"transfer_ms\":" << h2d + d2h << ",\"h2d_ms\":" << h2d
                    << ",\"d2h_ms\":" << d2h;
            } else {
                out << ",\"gpu\":null,\"gpu_kernel_ms\":null,\"transfer_ms\":null"
                       ",\"h2d_ms\":null,\"d2h_ms\":null";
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
