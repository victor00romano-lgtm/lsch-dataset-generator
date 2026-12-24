// Inferencia: ONNX Runtime + modelos MediaPipe convertidos para ONNX.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

using Points = std::vector<cv::Point2f>;

// Recorte quadrado e rotacionado. angle em radianos: 0 = sem rotacao.
struct Roi { cv::Point2f center; float size = 0, angle = 0; };

class Model {
public:
    Model(Ort::Env& env, const std::string& path) : session_(env, path.c_str(), options()) {
        Ort::AllocatorWithDefaultOptions alloc;
        input_ = session_.GetInputNameAllocated(0, alloc).get();
        for (std::size_t i = 0; i < session_.GetOutputCount(); ++i)
            outputs_.push_back(session_.GetOutputNameAllocated(i, alloc).get());
    }

    // Entrada NHWC RGB float. O tensor aponta para o buffer interno, sem copia.
    std::vector<Ort::Value> run(const cv::Mat& bgr, float scale, float shift) {
        cv::cvtColor(bgr, rgb_, cv::COLOR_BGR2RGB);
        rgb_.convertTo(input_buffer_, CV_32FC3, scale, shift);
        const std::array<int64_t, 4> shape{1, bgr.rows, bgr.cols, 3};
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input_buffer_.ptr<float>(),
                                                            input_buffer_.total() * 3, shape.data(), shape.size());
        const char* in = input_.c_str();
        std::vector<const char*> out;
        for (const auto& s : outputs_) out.push_back(s.c_str());
        return session_.Run(Ort::RunOptions{nullptr}, &in, &tensor, 1, out.data(), out.size());
    }

private:
    static Ort::SessionOptions options() {
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(2);
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return o;
    }
    Ort::Session session_;
    std::string input_;
    std::vector<std::string> outputs_;
    cv::Mat rgb_, input_buffer_;  // reaproveitados
};

// Roda um modelo de pontos sobre o ROI e devolve os pontos em coordenadas do quadro.
struct Landmarks { Points points; std::vector<float> visibility; float presence = 0; };

class LandmarkModel {
public:
    LandmarkModel(Ort::Env& env, const std::string& path, int input, int count, int stride)
        : model_(env, path), input_(input), count_(count), stride_(stride) {}

    Landmarks run(const cv::Mat& frame, const Roi& roi, bool presence_is_logit) {
        const float k = roi.size / input_, c = std::cos(roi.angle) * k, s = std::sin(roi.angle) * k;
        const float half = input_ / 2.f;
        // matriz: coordenada do recorte -> coordenada do quadro
        const cv::Matx23f m(c, -s, roi.center.x - c * half + s * half,
                            s, c, roi.center.y - s * half - c * half);
        cv::warpAffine(frame, crop_, m, {input_, input_}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                       cv::BORDER_CONSTANT);
        auto out = model_.run(crop_, 1.f / 255.f, 0.f);
        const float* p = out[0].GetTensorData<float>();
        Landmarks r;
        r.presence = out[1].GetTensorData<float>()[0];
        if (presence_is_logit) r.presence = 1.f / (1.f + std::exp(-r.presence));
        for (int i = 0; i < count_; ++i, p += stride_) {
            r.points.push_back({m(0, 0) * p[0] + m(0, 1) * p[1] + m(0, 2), m(1, 0) * p[0] + m(1, 1) * p[1] + m(1, 2)});
            if (stride_ > 3) r.visibility.push_back(1.f / (1.f + std::exp(-p[3])));
        }
        return r;
    }

private:
    Model model_;
    int input_, count_, stride_;
    cv::Mat crop_;
};

// BlazeFace (curto alcance): acha o rosto para iniciar o rastreamento.
class FaceDetector {
public:
    FaceDetector(Ort::Env& env, const std::string& path) : model_(env, path) {
        for (int y = 0; y < 16; ++y) for (int x = 0; x < 16; ++x) for (int a = 0; a < 2; ++a)
            anchors_.push_back({(x + .5f) * 8, (y + .5f) * 8});
        for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) for (int a = 0; a < 6; ++a)
            anchors_.push_back({(x + .5f) * 16, (y + .5f) * 16});
    }

    std::optional<cv::Rect2f> detect(const cv::Mat& frame) {
        // procura em um quadrado na parte superior central, onde o rosto fica maior
        const int side = std::min(frame.cols, frame.rows);
        const std::array<cv::Rect, 2> areas{cv::Rect((frame.cols - side * 2 / 3) / 2, 0, side * 2 / 3, side * 2 / 3),
                                            cv::Rect((frame.cols - side) / 2, 0, side, side)};
        for (const auto& area : areas) {
            cv::resize(frame(area), small_, {128, 128});
            auto out = model_.run(small_, 2.f / 255.f, -1.f);
            const float* box = out[0].GetTensorData<float>();
            const float* score = out[1].GetTensorData<float>();
            const int best = int(std::max_element(score, score + anchors_.size()) - score);
            if (score[best] < 0.4f) continue;  // logit; ~0.6 de probabilidade
            const float k = area.width / 128.f;
            const float* b = box + best * 16;
            const float cx = (anchors_[best].x + b[0]) * k + area.x, cy = (anchors_[best].y + b[1]) * k + area.y;
            return cv::Rect2f(cx - b[2] * k / 2, cy - b[3] * k / 2, b[2] * k, b[3] * k);
        }
        return std::nullopt;
    }

private:
    Model model_;
    std::vector<cv::Point2f> anchors_;
    cv::Mat small_;
};
