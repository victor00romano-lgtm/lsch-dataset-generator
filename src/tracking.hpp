// Rastreamento quadro a quadro: corpo/rosto e maos.
#pragma once
#include "models.hpp"

struct Pose {
    Points body;                       // 39 pontos do MediaPipe Pose
    std::vector<float> visibility;
    Points face;                       // 478 pontos (vazio = sem rosto)
    std::array<Points, 2> hands;       // 0 = esquerda do sinalizante, 1 = direita
};

inline float norm2(cv::Point2f p) { return std::hypot(p.x, p.y); }

inline cv::Rect2f bounds(const Points& p) {
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (const auto& q : p) { x0 = std::min(x0, q.x); y0 = std::min(y0, q.y); x1 = std::max(x1, q.x); y1 = std::max(y1, q.y); }
    return {x0, y0, x1 - x0, y1 - y0};
}

class BodyTracker {
public:
    BodyTracker(Ort::Env& env, const std::string& dir)
        : detector_(env, dir + "/face_detector.onnx"), face_(env, dir + "/face_mesh.onnx", 256, 478, 3),
          pose_(env, dir + "/pose.onnx", 256, 39, 5) {}

    void process(const cv::Mat& frame, Pose& out) {
        cv::Rect2f face = face_box_;
        if (face.area() <= 0) {
            if (auto found = detector_.detect(frame)) face = *found;
            else return;
        }
        const cv::Point2f fc(face.x + face.width / 2, face.y + face.height / 2);
        Landmarks f = face_.run(frame, {fc, std::max(face.width, face.height) * 1.5f, 0}, true);
        if (f.presence < 0.5f) { face_box_ = {}; body_roi_ = {}; return; }
        face_box_ = bounds(f.points);
        out.face = std::move(f.points);

        // primeira vez: estima o corpo a partir do rosto; depois usa os pontos auxiliares 33 e 34
        Roi roi = body_roi_.size > 0 ? body_roi_
                                     : Roi{{fc.x, fc.y + face.height * 2.0f}, face.height * 8.0f, 0};
        Landmarks b = pose_.run(frame, roi, false);
        if (b.presence < 0.5f) { body_roi_ = {}; return; }
        body_roi_ = {b.points[33], norm2(b.points[34] - b.points[33]) * 2.5f, 0};
        out.body = std::move(b.points);
        out.visibility = std::move(b.visibility);
    }

private:
    FaceDetector detector_;
    LandmarkModel face_, pose_;
    cv::Rect2f face_box_;
    Roi body_roi_;
};

class HandTracker {
public:
    HandTracker(Ort::Env& env, const std::string& dir, int side)
        : model_(env, dir + "/hand.onnx", 224, 21, 3), side_(side) {}

    void process(const cv::Mat& frame, Pose& pose) {
        Points found;
        if (previous_.size() == 21) found = attempt(frame, from_hand(previous_));
        if (found.empty() && pose.body.size() == 39) {
            const auto guess = from_body(pose);
            if (guess) {
                found = attempt(frame, *guess);
                if (!found.empty()) {  // segunda passada, com o recorte ajustado a propria mao
                    Points better = attempt(frame, from_hand(found));
                    if (!better.empty()) found = std::move(better);
                }
            }
        }
        // descarta se a mao encontrada estiver longe do pulso deste lado (troca de maos)
        if (!found.empty() && pose.body.size() == 39) {
            const float mine = norm2(found[0] - pose.body[15 + side_]);
            const float other = norm2(found[0] - pose.body[16 - side_]);
            const float limit = norm2(pose.body[11] - pose.body[12]) * 0.6f;
            if (mine > limit && other < mine) found.clear();
        }
        previous_ = found;
        pose.hands[side_] = std::move(found);
    }

private:
    Points attempt(const cv::Mat& frame, const Roi& roi) {
        Landmarks r = model_.run(frame, roi, false);
        return r.presence >= 0.5f ? std::move(r.points) : Points{};
    }
    // angulo que deixa o vetor "pulso -> dedos" apontando para cima
    static float upright(cv::Point2f dir) { return std::atan2(dir.x, -dir.y); }

    static Roi from_hand(const Points& h) {
        const cv::Point2f dir = h[9] - h[0];
        const cv::Rect2f b = bounds(h);
        cv::Point2f center(b.x + b.width / 2, b.y + b.height / 2);
        const float palm = norm2(dir);
        return {center, std::max({b.width, b.height, palm * 1.6f}) * 1.9f, upright(dir)};
    }

    std::optional<Roi> from_body(const Pose& p) const {
        const int wrist = 15 + side_, pinky = 17 + side_, index = 19 + side_;
        const cv::Rect2f frame_face = bounds(p.face);
        if (p.visibility[wrist] < 0.3f || frame_face.area() <= 0) return std::nullopt;
        const cv::Point2f dir = (p.body[pinky] + p.body[index]) * 0.5f - p.body[wrist];
        return Roi{p.body[wrist] + dir, std::max(norm2(dir) * 3.5f, frame_face.width * 1.6f), upright(dir)};
    }

    LandmarkModel model_;
    int side_;
    Points previous_;
};
