// C++17 ONNX Runtime Inference & Edge Benchmark for YOLO11n VisDrone UAV Detector
// Zero external dependencies beyond ONNX Runtime C++ API (no OpenCV C++ required).
// Supports:
//   1) Raw PPM (P6) RGB image input -> pure C++ bilinear letterbox (1024x1024, pad=114) -> NCHW float32
//   2) Raw float32 NCHW tensor input (.bin) for bit-exact parity testing against Python ORT
//   3) YOLO11 [1, 4+C, N] output decoding + class-aware IoU NMS
//   4) Multi-run latency profiling (mean, p50, p95, p99, FPS)

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Detection {
    float x1, y1, x2, y2;
    float conf;
    int cls;
};

struct LetterboxMeta {
    int src_w, src_h;
    int dst_size;
    float scale;
    int pad_left, pad_top;
};

static std::vector<float> load_bin_tensor(const std::string& path, size_t expected_floats) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open binary tensor: " + path);
    std::vector<float> buf(expected_floats);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected_floats * sizeof(float)));
    if (static_cast<size_t>(ifs.gcount()) != expected_floats * sizeof(float)) {
        throw std::runtime_error("Unexpected binary tensor size in: " + path);
    }
    return buf;
}

static std::vector<float> load_ppm_and_letterbox(
    const std::string& path, int imgsz, LetterboxMeta& meta
) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open PPM image: " + path);

    std::string magic;
    ifs >> magic;
    if (magic != "P6") throw std::runtime_error("Only binary P6 PPM images are supported: " + path);

    auto skip_ws_comments = [&]() {
        while (true) {
            int c = ifs.peek();
            if (c == '#') {
                std::string dummy;
                std::getline(ifs, dummy);
            } else if (std::isspace(c)) {
                ifs.get();
            } else {
                break;
            }
        }
    };

    skip_ws_comments();
    int w = 0, h = 0, maxval = 0;
    ifs >> w;
    skip_ws_comments();
    ifs >> h;
    skip_ws_comments();
    ifs >> maxval;
    ifs.get(); // single trailing whitespace byte before binary pixel data
    if (w <= 0 || h <= 0 || maxval != 255) {
        throw std::runtime_error("Invalid PPM header in: " + path);
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));

    float scale = std::min(static_cast<float>(imgsz) / h, static_cast<float>(imgsz) / w);
    int nw = static_cast<int>(std::lround(w * scale));
    int nh = static_cast<int>(std::lround(h * scale));
    int pad_left = (imgsz - nw) / 2;
    int pad_top = (imgsz - nh) / 2;
    meta = {w, h, imgsz, scale, pad_left, pad_top};

    const float pad_val = 114.0f / 255.0f;
    const size_t plane = static_cast<size_t>(imgsz) * imgsz;
    std::vector<float> nchw(3 * plane, pad_val);

    // Bilinear resize directly into NCHW [0, 1] RGB tensor
    const float sx = static_cast<float>(w) / nw;
    const float sy = static_cast<float>(h) / nh;
    for (int dy = 0; dy < nh; ++dy) {
        float fy = (dy + 0.5f) * sy - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, h - 1);
        int y1 = std::clamp(y0 + 1, 0, h - 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);

        int out_y = pad_top + dy;
        for (int dx = 0; dx < nw; ++dx) {
            float fx = (dx + 0.5f) * sx - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, w - 1);
            int x1 = std::clamp(x0 + 1, 0, w - 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);

            const uint8_t* p00 = &rgb[(static_cast<size_t>(y0) * w + x0) * 3];
            const uint8_t* p01 = &rgb[(static_cast<size_t>(y0) * w + x1) * 3];
            const uint8_t* p10 = &rgb[(static_cast<size_t>(y1) * w + x0) * 3];
            const uint8_t* p11 = &rgb[(static_cast<size_t>(y1) * w + x1) * 3];

            size_t out_idx = static_cast<size_t>(out_y) * imgsz + (pad_left + dx);
            for (int c = 0; c < 3; ++c) {
                float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                float val = top * (1.0f - wy) + bot * wy;
                nchw[c * plane + out_idx] = val / 255.0f;
            }
        }
    }
    return nchw;
}

static float compute_iou(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    float denom = area_a + area_b - inter;
    return denom > 0.0f ? (inter / denom) : 0.0f;
}

static std::vector<Detection> decode_and_nms(
    const float* out_data,
    int num_channels,
    int num_anchors,
    float conf_thresh,
    float iou_thresh,
    int max_det
) {
    const int num_classes = num_channels - 4;
    std::vector<Detection> cands;
    cands.reserve(512);

    // Output layout is [1, 4 + C, N]
    for (int i = 0; i < num_anchors; ++i) {
        int best_cls = -1;
        float best_score = conf_thresh;
        for (int c = 0; c < num_classes; ++c) {
            float sc = out_data[(4 + c) * num_anchors + i];
            if (sc > best_score) {
                best_score = sc;
                best_cls = c;
            }
        }
        if (best_cls < 0) continue;

        float cx = out_data[0 * num_anchors + i];
        float cy = out_data[1 * num_anchors + i];
        float bw = out_data[2 * num_anchors + i];
        float bh = out_data[3 * num_anchors + i];
        cands.push_back({
            cx - bw * 0.5f,
            cy - bh * 0.5f,
            cx + bw * 0.5f,
            cy + bh * 0.5f,
            best_score,
            best_cls
        });
    }

    std::sort(cands.begin(), cands.end(), [](const Detection& a, const Detection& b) {
        return a.conf > b.conf;
    });

    std::vector<Detection> kept;
    kept.reserve(std::min(static_cast<int>(cands.size()), max_det));
    std::vector<uint8_t> suppressed(cands.size(), 0);

    for (size_t i = 0; i < cands.size(); ++i) {
        if (suppressed[i]) continue;
        kept.push_back(cands[i]);
        if (static_cast<int>(kept.size()) >= max_det) break;
        for (size_t j = i + 1; j < cands.size(); ++j) {
            if (suppressed[j] || cands[j].cls != cands[i].cls) continue;
            if (compute_iou(cands[i], cands[j]) > iou_thresh) {
                suppressed[j] = 1;
            }
        }
    }
    return kept;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string input_path;
    int imgsz = 1024;
    int warmup = 5;
    int runs = 30;
    int threads = 0; // 0 = ORT default (matches Python default)
    float conf_thresh = 0.25f;
    float iou_thresh = 0.60f;
    int max_det = 500;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--model") model_path = need(a);
        else if (a == "--input") input_path = need(a);
        else if (a == "--imgsz") imgsz = std::stoi(need(a));
        else if (a == "--warmup") warmup = std::stoi(need(a));
        else if (a == "--runs") runs = std::stoi(need(a));
        else if (a == "--threads") threads = std::stoi(need(a));
        else if (a == "--conf") conf_thresh = std::stof(need(a));
        else if (a == "--iou") iou_thresh = std::stof(need(a));
    }

    if (model_path.empty()) {
        std::cerr << "Usage: uav_infer --model <path.onnx> [--input <img.ppm|tensor.bin>] "
                  << "[--imgsz 1024] [--warmup 5] [--runs 30] [--threads 0]\n";
        return 1;
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "uav_cpp_infer");
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (threads > 0) {
        opts.SetIntraOpNumThreads(threads);
    }

    Ort::Session session(env, model_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions allocator;

    auto input_name_alloc = session.GetInputNameAllocated(0, allocator);
    auto output_name_alloc = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {input_name_alloc.get()};
    const char* output_names[] = {output_name_alloc.get()};

    const size_t total_floats = static_cast<size_t>(3) * imgsz * imgsz;
    std::vector<float> input_tensor_values;
    LetterboxMeta meta{imgsz, imgsz, imgsz, 1.0f, 0, 0};

    double preproc_ms = 0.0;
    if (input_path.empty()) {
        input_tensor_values.assign(total_floats, 0.5f);
    } else if (input_path.size() >= 4 && input_path.substr(input_path.size() - 4) == ".bin") {
        input_tensor_values = load_bin_tensor(input_path, total_floats);
    } else {
        auto tp0 = std::chrono::steady_clock::now();
        input_tensor_values = load_ppm_and_letterbox(input_path, imgsz, meta);
        auto tp1 = std::chrono::steady_clock::now();
        preproc_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    }

    std::vector<int64_t> input_shape = {1, 3, imgsz, imgsz};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_tensor_values.data(), input_tensor_values.size(),
        input_shape.data(), input_shape.size()
    );

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        auto out = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    }

    // Timed inference + postprocess
    std::vector<double> infer_times_ms;
    std::vector<double> post_times_ms;
    infer_times_ms.reserve(runs);
    post_times_ms.reserve(runs);

    std::vector<Detection> final_dets;
    int out_c = 0, out_n = 0;

    for (int i = 0; i < runs; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
        auto t1 = std::chrono::steady_clock::now();

        auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        out_c = static_cast<int>(shape[1]);
        out_n = static_cast<int>(shape[2]);
        const float* out_ptr = outputs[0].GetTensorData<float>();

        auto dets = decode_and_nms(out_ptr, out_c, out_n, conf_thresh, iou_thresh, max_det);
        auto t2 = std::chrono::steady_clock::now();

        infer_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        post_times_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        if (i == runs - 1) final_dets = std::move(dets);
    }

    double mean_infer = std::accumulate(infer_times_ms.begin(), infer_times_ms.end(), 0.0) / infer_times_ms.size();
    double mean_post = std::accumulate(post_times_ms.begin(), post_times_ms.end(), 0.0) / post_times_ms.size();
    double p50_infer = percentile(infer_times_ms, 50.0);
    double p95_infer = percentile(infer_times_ms, 95.0);
    double p99_infer = percentile(infer_times_ms, 99.0);
    double total_mean = mean_infer + mean_post;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n"
              << "  \"model\": \"" << model_path << "\",\n"
              << "  \"imgsz\": " << imgsz << ",\n"
              << "  \"runs\": " << runs << ",\n"
              << "  \"threads\": " << threads << ",\n"
              << "  \"preproc_ms\": " << preproc_ms << ",\n"
              << "  \"infer_mean_ms\": " << mean_infer << ",\n"
              << "  \"infer_p50_ms\": " << p50_infer << ",\n"
              << "  \"infer_p95_ms\": " << p95_infer << ",\n"
              << "  \"infer_p99_ms\": " << p99_infer << ",\n"
              << "  \"postproc_nms_mean_ms\": " << mean_post << ",\n"
              << "  \"e2e_infer_nms_ms\": " << total_mean << ",\n"
              << "  \"fps\": " << (1000.0 / total_mean) << ",\n"
              << "  \"num_detections\": " << final_dets.size() << ",\n"
              << "  \"top_detections\": [\n";
    size_t show = std::min<size_t>(final_dets.size(), 25);
    for (size_t i = 0; i < show; ++i) {
        const auto& d = final_dets[i];
        std::cout << "    {\"cls\": " << d.cls
                  << ", \"conf\": " << d.conf
                  << ", \"xyxy\": [" << d.x1 << ", " << d.y1 << ", " << d.x2 << ", " << d.y2 << "]}"
                  << (i + 1 < show ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
