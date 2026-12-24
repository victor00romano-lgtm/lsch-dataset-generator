// Animacao 2D desenhada com OpenCV.
#pragma once
#include <array>
#include <cstdio>
#include <string>
#include <vector>
#include <opencv2/freetype.hpp>
#include <opencv2/imgproc.hpp>

// Estado de cada parte: 0 sem deteccao, 1 detectada, 2 interpolada.
struct RenderFrame {
    std::vector<cv::Point2f> body;                   // ombros, cotovelos, pulsos (E, D)
    std::vector<cv::Point2f> face;                   // 107 pontos selecionados
    std::array<std::vector<cv::Point2f>, 2> hands;   // 21 pontos; 0 = esquerda
    int body_state = 0, face_state = 0;
    std::array<int, 2> hand_state{0, 0};
};

inline cv::Scalar rgb(unsigned v) { return {double(v & 255), double((v >> 8) & 255), double((v >> 16) & 255)}; }

class Renderer {
public:
    static constexpr int kFigW = 960, kH = 540, kPanelW = 320;

    Renderer(cv::Size source, const std::string& font)
        : scale_(std::min(float(kFigW) / source.width, float(kH) / source.height)),
          offset_((kFigW - source.width * scale_) / 2, (kH - source.height * scale_) / 2),
          text_(cv::freetype::createFreeType2()) {
        text_->loadFontData(font, 0);
    }

    // canvas precisa ter (kFigW + kPanelW) x kH, CV_8UC3
    void draw(const RenderFrame& f, int index, double fps, cv::Mat& canvas) {
        cv::Mat fig = canvas(cv::Rect(0, 0, kFigW, kH));
        background(fig);
        if (f.body_state && f.face_state) figure(fig, f);
        for (int side : {1, 0})
            if (f.hand_state[side]) {
                std::vector<cv::Point2f> pts;
                for (const auto& p : f.hands[side]) pts.push_back(map(p));
                hand_alpha(fig, pts, f.hand_state[side]);
            }
        cv::Mat band = fig(cv::Rect(0, 0, kFigW, 28));
        band.convertTo(band, -1, 0.28);
        char label[64];
        std::snprintf(label, sizeof label, "quadro %d  ·  %.2f s", index, index / fps);
        write(fig, label, {10, 19}, 13, rgb(0xe8e8f4));
        write(fig, "prova do pipeline · não é LSCh validada", {kFigW - 270, 19}, 13, rgb(0xe8e8f4));

        cv::Mat panel = canvas(cv::Rect(kFigW, 0, kPanelW, kH));
        panel.setTo(rgb(0x0e1224));
        inset(panel(cv::Rect(10, 10, kPanelW - 20, 250)), "Mão esquerda do sinalizante", f.hands[0], f.hand_state[0]);
        inset(panel(cv::Rect(10, 280, kPanelW - 20, 250)), "Mão direita do sinalizante", f.hands[1], f.hand_state[1]);
    }

private:
    using Pts = std::vector<cv::Point2f>;
    static constexpr unsigned kSkin = 0xf0a35a, kSkinD = 0xc97a3a, kInk = 0x1a0f2e, kSuit = 0x6a2bb5,
                              kSuitD = 0x4c1d87, kLapel = 0x2ec4b6, kGold = 0xffc233;

    cv::Point2f map(cv::Point2f p) const { return p * scale_ + offset_; }

    static std::vector<cv::Point> fixed(const Pts& p) {  // subpixel: 4 bits de fracao
        std::vector<cv::Point> o;
        o.reserve(p.size());
        for (const auto& q : p) o.emplace_back(cvRound(q.x * 16), cvRound(q.y * 16));
        return o;
    }
    static void poly(cv::Mat& m, const Pts& p, unsigned fill, int stroke = 0, unsigned ink = kInk) {
        const std::vector<std::vector<cv::Point>> v{fixed(p)};
        cv::fillPoly(m, v, rgb(fill), cv::LINE_AA, 4);
        if (stroke) cv::polylines(m, v, true, rgb(ink), stroke, cv::LINE_AA, 4);
    }
    static void line(cv::Mat& m, const Pts& p, unsigned color, int width) {
        cv::polylines(m, std::vector<std::vector<cv::Point>>{fixed(p)}, false, rgb(color), width, cv::LINE_AA, 4);
    }
    // segmento com pontas quadradas
    static void segment(cv::Mat& m, cv::Point2f a, cv::Point2f b, float width, unsigned color) {
        cv::Point2f d = b - a;
        const float len = std::hypot(d.x, d.y);
        d = len > 1e-3f ? d * (width / 2 / len) : cv::Point2f(width / 2, 0);
        const cv::Point2f n(-d.y, d.x);
        poly(m, {a - d + n, b + d + n, b + d - n, a - d - n}, color);
    }
    void write(cv::Mat& m, const std::string& s, cv::Point at, int size, cv::Scalar color) {
        text_->putText(m, s, at, size, color, -1, cv::LINE_AA, true);
    }

    static void background(cv::Mat& m) {
        m.setTo(rgb(0x141a36));
        poly(m, {{0, 0}, {420, 0}, {0, 300}}, 0x1d2650);
        poly(m, {{960, 0}, {960, 330}, {600, 0}}, 0x2a1b57);
        poly(m, {{0, 540}, {0, 380}, {330, 540}}, 0x0f5c63);
        poly(m, {{960, 540}, {960, 400}, {760, 540}}, 0x7a2a6e);
        poly(m, {{300, 0}, {620, 0}, {470, 150}}, 0x222d63);
        poly(m, {{0, 0}, {0, 70}, {90, 0}}, 0xc2410c);
        poly(m, {{960, 0}, {880, 0}, {960, 60}}, 0xffc233);
    }

    void figure(cv::Mat& m, const RenderFrame& f) const {
        const auto P = [&](int i) { return map(f.body[i]); };
        const cv::Point2f shL = P(0), shR = P(1), elL = P(2), elR = P(3);
        const cv::Point2f endL = f.hand_state[0] ? map(f.hands[0][0]) : P(4);
        const cv::Point2f endR = f.hand_state[1] ? map(f.hands[1][0]) : P(5);
        // tronco
        const cv::Point2f mid = (shL + shR) * 0.5f, tl(shL.x + 16, shL.y + 4), tr(shR.x - 16, shR.y + 4);
        poly(m, {tr, tl, {tl.x + 22, float(kH)}, {tr.x - 22, float(kH)}}, kSuit, 3);
        poly(m, {{mid.x - 34, shR.y - 2}, {mid.x + 34, shL.y - 2}, {mid.x, mid.y + 150}}, kLapel, 3);
        for (int k = 1; k <= 3; ++k) {
            const float y = mid.y + k * 55;
            poly(m, {{mid.x - 6, y}, {mid.x, y - 6}, {mid.x + 6, y}, {mid.x, y + 6}}, kGold, 2);
        }
        // grupos do rosto, na ordem: oval, sobrancelhas, olhos, labios, nariz
        std::size_t next = 0;
        const auto take = [&](int n) {
            Pts g;
            for (int i = 0; i < n; ++i) g.push_back(map(f.face[next++]));
            return g;
        };
        const Pts oval = take(36), browL = take(5), browR = take(5), eyeL = take(6), eyeR = take(6),
                  lipOut = take(20), lipIn = take(20), nose = take(9);
        const cv::Point2f chin = oval[18];
        poly(m, {{chin.x - 26, chin.y - 14}, {chin.x + 26, chin.y - 14}, {mid.x + 34, shL.y + 2}, {mid.x - 34, shR.y + 2}},
             kSkinD, 3);
        Pts head;
        for (std::size_t i = 0; i < oval.size(); i += 3) head.push_back(oval[i]);
        poly(m, head, kSkin, 3);
        line(m, browL, kInk, 5);
        line(m, browR, kInk, 5);
        for (const Pts* e : {&eyeL, &eyeR}) {
            poly(m, *e, 0xfff7e6, 2);
            const cv::Rect2f r = cv::boundingRect(*e);
            cv::Point2f c(0, 0);
            for (const auto& p : *e) c += p;
            c *= 1.f / e->size();
            if (r.height > 3) poly(m, {{c.x - 3, c.y - 3}, {c.x + 3, c.y - 3}, {c.x + 3, c.y + 3}, {c.x - 3, c.y + 3}}, kInk);
        }
        line(m, Pts(nose.begin(), nose.begin() + 7), kSkinD, 3);
        poly(m, lipOut, 0xc2384a, 2);
        if (cv::boundingRect(lipIn).height > 3) poly(m, lipIn, 0x2a0f20);
        // bracos (atras das maos)
        const auto arm = [&](cv::Point2f sh, cv::Point2f el, cv::Point2f end) {
            line(m, {sh, el, end}, kInk, 34);
            line(m, {sh, el, end}, kSuitD, 28);
            line(m, {el, end}, kSuit, 18);
        };
        arm(shR, elR, endR);
        arm(shL, elL, endL);
    }

    static void hand(cv::Mat& m, const Pts& p) {
        static constexpr unsigned colors[5] = {0xff7a1a, 0xffd23f, 0x3ddc84, 0x2ec4ff, 0xff4fa3};
        const float size = std::hypot(p[9].x - p[0].x, p[9].y - p[0].y);
        const float w = std::max(3.2f, size * 0.15f);
        poly(m, {p[0], p[1], p[5], p[9], p[13], p[17]}, kSkin, std::max(2, int(w * 0.35f)));
        for (int finger : {4, 3, 2, 1, 0}) {
            const int base = 1 + finger * 4;
            const float thumb = finger == 0 ? 1.25f : 1.f;
            for (int pass = 0; pass < 2; ++pass)
                for (int k = 0; k < 3; ++k) {
                    const float lw = w * thumb * (1 - 0.1f * k);
                    segment(m, p[base + k], p[base + k + 1], pass ? lw : lw + 3, pass ? colors[finger] : kInk);
                }
        }
    }
    void hand_alpha(cv::Mat& m, const Pts& p, int state) {  // interpolada = translucida
        if (state != 2) return hand(m, p);
        m.copyTo(layer_);
        hand(layer_, p);
        cv::addWeighted(layer_, 0.55, m, 0.45, 0, m);
    }

    void inset(cv::Mat box, const std::string& label, const Pts& pts, int state) {
        box.setTo(rgb(0x1b2250));
        poly(box, {{0, float(box.rows)}, {0, box.rows * 0.55f}, {box.cols * 0.6f, float(box.rows)}}, 0x243071);
        if (state) {
            cv::Point2f c(0, 0);
            for (const auto& p : pts) c += p;
            c *= 1.f / pts.size();
            Pts zoom;
            for (const auto& p : pts)
                zoom.push_back(cv::Point2f(box.cols / 2.f, box.rows / 2.f + 6) + (p - c) * (2 * scale_));
            hand_alpha(box, zoom, state);
        } else {
            write(box, "sem detecção neste quadro", {60, box.rows / 2 + 20}, 14, rgb(0x8f95c4));
        }
        static const char* names[] = {"sem detecção", "detectada", "interpolada"};
        write(box, label, {8, 18}, 13, rgb(0xcfd2ec));
        write(box, std::string("(") + names[state] + ")", {8, 36}, 13, rgb(0xcfd2ec));
        cv::rectangle(box, {0, 0, box.cols, box.rows}, rgb(0x3a4390), 2);
    }

    float scale_;
    cv::Point2f offset_;
    cv::Ptr<cv::freetype::FreeType2> text_;
    cv::Mat layer_;
};
