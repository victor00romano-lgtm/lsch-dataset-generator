// LSCh Dataset Generator: video em LSCh -> animacao 2D.
// Etapa 1: decodificacao -> corpo/rosto -> maos, cada uma em sua thread.
// Etapa 2: interpolacao e suavizacao. Etapa 3: desenho -> codificacao.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <thread>
#include <sys/resource.h>
#include <opencv2/videoio.hpp>
#include "queue.hpp"
#include "render.hpp"
#include "smooth.hpp"
#include "tracking.hpp"

// indices da malha facial do MediaPipe, na ordem em que o desenho consome
static constexpr int kFace[107] = {
    10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365,
    397, 288, 361, 323, 454, 356, 389, 251, 284, 332, 297, 338,
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    76, 184, 40, 39, 37, 0, 267, 269, 270, 408, 306, 375, 321, 405, 314, 17, 84, 181, 91, 146,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    168, 6, 197, 195, 5, 4, 1, 98, 327};

struct Item { int index; FramePool::Ptr image; Pose pose; };

// Tempo ocupado em cada estagio (sem contar espera em fila). Cada contador tem uma unica thread escritora.
struct Busy {
    double seconds = 0;
    template <class F> auto time(F&& work) {
        struct Stop {
            double& total; std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            ~Stop() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
        } stop{seconds};
        return work();
    }
};

// Compara com uma pose de referencia (arquivo JSON): erro medio em pixels.
static void compare(const std::string& path, const std::vector<RenderFrame>& frames) {
    cv::FileStorage file(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!file.isOpened()) { std::cerr << "nao abri o gabarito\n"; return; }
    const cv::FileNode list = file["frames"];
    const char* keys[] = {"p", "f", "hl", "hr"};
    double sum[4]{};
    long count[4]{};
    std::size_t i = 0;
    for (auto it = list.begin(); it != list.end() && i < frames.size(); ++it, ++i) {
        const RenderFrame& f = frames[i];
        const std::vector<cv::Point2f>* mine[] = {&f.body, &f.face, &f.hands[0], &f.hands[1]};
        const int states[] = {f.body_state, f.face_state, f.hand_state[0], f.hand_state[1]};
        const int theirs[] = {int((*it)["ps"]), int((*it)["fs"]), int((*it)["hls"]), int((*it)["hrs"])};
        for (int part = 0; part < 4; ++part) {
            if (states[part] != 1 || theirs[part] != 1) continue;
            std::vector<float> v;
            (*it)[keys[part]] >> v;
            for (std::size_t k = 0; k < mine[part]->size() && 2 * k + 1 < v.size(); ++k) {
                sum[part] += norm2((*mine[part])[k] - cv::Point2f(v[2 * k], v[2 * k + 1]));
                ++count[part];
            }
        }
    }
    const char* names[] = {"bracos", "rosto", "mao esquerda", "mao direita"};
    std::cout << "erro medio contra o gabarito (pixels):\n";
    for (int p = 0; p < 4; ++p) std::cout << "  " << names[p] << ": " << (count[p] ? sum[p] / count[p] : 0) << "\n";
}

int main(int argc, char** argv) {
    std::string input, output = "animacao.mp4", models = "models", gabarito,
                font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a == "--saida" && i + 1 < argc) output = argv[++i];
        else if (a == "--modelos" && i + 1 < argc) models = argv[++i];
        else if (a == "--gabarito" && i + 1 < argc) gabarito = argv[++i];
        else if (a == "--fonte" && i + 1 < argc) font = argv[++i];
        else input = a;
    }
    if (input.empty()) {
        std::cerr << "uso: " << argv[0] << " video.mp4 [--saida animacao.mp4] [--gabarito pose.json] [--bench]\n";
        return 2;
    }
    try {
        const auto start = std::chrono::steady_clock::now();
        cv::VideoCapture cap(input);
        if (!cap.isOpened()) throw std::runtime_error("nao foi possivel abrir " + input);
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (!(fps > 1 && fps < 240)) fps = 30;
        const cv::Size size(int(cap.get(cv::CAP_PROP_FRAME_WIDTH)), int(cap.get(cv::CAP_PROP_FRAME_HEIGHT)));

        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "lsch_generator");
        BodyTracker body(env, models);
        HandTracker left(env, models, 0), right(env, models, 1);

        std::vector<Pose> poses;
        Busy t_decode, t_body, t_hands, t_draw, t_encode;
        {
            FramePool pool(12, size, CV_8UC3);  // declarado antes das filas: destruido depois delas
            BoundedQueue<Item> decoded(4), with_body(4);

            std::jthread hands([&](std::stop_token stop) {
                while (auto it = with_body.pop(stop)) {
                    t_hands.time([&] {
                        left.process(*it->image, it->pose);
                        right.process(*it->image, it->pose);
                    });
                    poses.push_back(std::move(it->pose));  // fila FIFO: ordem preservada
                }
            });
            std::jthread bodies([&](std::stop_token stop) {
                while (auto it = decoded.pop(stop)) {
                    t_body.time([&] { body.process(*it->image, it->pose); });
                    with_body.push_wait(std::move(*it), stop);
                }
                with_body.close();
            });
            std::jthread decode([&](std::stop_token stop) {
                for (int i = 0; !stop.stop_requested(); ++i) {
                    auto buf = pool.acquire();
                    while (!buf) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        buf = pool.acquire();
                    }
                    if (!t_decode.time([&] { return cap.read(*buf); })) break;
                    decoded.push_wait(Item{i, std::move(buf), {}}, stop);
                }
                decoded.close();
            });
            // join explicito: o destrutor de jthread pede parada antes de esperar
            decode.join();
            bodies.join();
            hands.join();
        }
        const int n = int(poses.size());
        if (n == 0) throw std::runtime_error("video sem quadros");

        Track tb, tf;
        std::array<Track, 2> th;
        static constexpr int kBody[] = {11, 12, 13, 14, 15, 16};
        for (const Pose& p : poses) {
            std::vector<cv::Point2f> b, f;
            if (p.body.size() == 39) for (int k : kBody) b.push_back(p.body[k]);
            if (p.face.size() == 478) for (int k : kFace) f.push_back(p.face[k]);
            tb.points.push_back(std::move(b));
            tf.points.push_back(std::move(f));
            for (int s = 0; s < 2; ++s) th[s].points.push_back(p.hands[s]);
        }
        fill_gaps(tb, 15, true);
        fill_gaps(tf, 15, true);
        smooth(tb, 3);
        smooth(tf, 1);
        for (auto& t : th) { fill_gaps(t, 6, false); smooth(t, 1); }

        std::vector<RenderFrame> frames(n);
        for (int i = 0; i < n; ++i)
            frames[i] = {tb.points[i], tf.points[i], {th[0].points[i], th[1].points[i]},
                         tb.state[i], tf.state[i], {th[0].state[i], th[1].state[i]}};

        // Saida: original a esquerda, animacao e lupas a direita.
        Renderer renderer(size, font);
        const int canvas_w = Renderer::kFigW + Renderer::kPanelW;
        const int left_w = cvRound(double(size.width) * Renderer::kH / size.height / 2) * 2;
        const cv::Size out_size(left_w + canvas_w, Renderer::kH);
        cv::VideoWriter writer(output, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, out_size);
        if (!writer.isOpened()) throw std::runtime_error("nao foi possivel criar " + output);
        {
            FramePool pool(8, out_size, CV_8UC3);
            BoundedQueue<FramePool::Ptr> ready(6);
            std::jthread encode([&](std::stop_token stop) {
                while (auto m = ready.pop(stop)) t_encode.time([&] { writer.write(**m); });
            });
            cv::VideoCapture again(input);
            cv::Mat original;
            for (int i = 0; i < n && again.read(original); ++i) {
                auto buf = pool.acquire();
                while (!buf) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    buf = pool.acquire();
                }
                cv::Mat view = (*buf)(cv::Rect(0, 0, left_w, Renderer::kH));
                cv::resize(original, view, view.size());
                cv::Mat canvas = (*buf)(cv::Rect(left_w, 0, canvas_w, Renderer::kH));
                t_draw.time([&] { renderer.draw(frames[i], i, fps, canvas); });
                ready.push_wait(std::move(buf), {});
            }
            ready.close();
            encode.join();
        }
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        std::cout << n << " quadros em " << took.count() << " s -> " << output << "\n";
        if (bench) {
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            std::printf("| Stage | ms/frame | FPS |\n|---|---:|---:|\n");
            auto row = [&](const char* name, double s) { std::printf("| %s | %.1f | %.0f |\n", name, 1000 * s / n, n / s); };
            row("Decode", t_decode.seconds);
            row("Body and face", t_body.seconds);
            row("Hands", t_hands.seconds);
            row("Drawing", t_draw.seconds);
            row("Encoding", t_encode.seconds);
            row("**End to end**", took.count());
            std::printf("\nPeak memory (RSS): %.0f MB. %d frames at %dx%d.\n", usage.ru_maxrss / 1024.0, n,
                        size.width, size.height);
        }
        if (!gabarito.empty()) compare(gabarito, frames);
    } catch (const std::exception& e) {
        std::cerr << "erro: " << e.what() << "\n";
        return 1;
    }
}
