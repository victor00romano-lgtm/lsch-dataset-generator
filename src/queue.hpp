// Primitivas de concorrencia e memoria: fila limitada e pool de quadros.
#pragma once
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <vector>
#include <opencv2/core.hpp>

// Fila limitada. push() nunca bloqueia: se estiver cheia, descarta o item mais antigo,
// porque em tempo real um quadro velho vale menos que um novo.
template <class T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {}

    void push(T item) {
        std::optional<T> old;  // destruido fora do lock
        {
            std::lock_guard lock(mutex_);
            if (closed_) return;
            if (items_.size() == capacity_) {
                old = std::move(items_.front());
                items_.pop_front();
                ++dropped_;
            }
            items_.push_back(std::move(item));
        }
        ready_.notify_one();
    }

    // Para reprocessar arquivos sem perder quadros: espera abrir espaco.
    void push_wait(T item, std::stop_token stop) {
        {
            std::unique_lock lock(mutex_);
            space_.wait(lock, stop, [this] { return closed_ || items_.size() < capacity_; });
            if (closed_ || stop.stop_requested()) return;
            items_.push_back(std::move(item));
        }
        ready_.notify_one();
    }

    // Bloqueia ate haver item. Retorna vazio quando a fila fecha e esvazia, ou no pedido de parada.
    std::optional<T> pop(std::stop_token stop) {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, stop, [this] { return closed_ || !items_.empty(); });
        if (items_.empty()) return std::nullopt;
        T item = std::move(items_.front());
        items_.pop_front();
        lock.unlock();
        space_.notify_one();
        return item;
    }

    void close() {
        { std::lock_guard lock(mutex_); closed_ = true; }
        ready_.notify_all();
        space_.notify_all();
    }

    std::size_t dropped() const { std::lock_guard lock(mutex_); return dropped_; }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable_any ready_, space_;
    std::deque<T> items_;
    std::size_t dropped_ = 0;
    bool closed_ = false;
};

// Pool de quadros pre-alocados. acquire() entrega um unique_ptr cujo deleter devolve o
// buffer ao pool em vez de liberar a memoria. O pool precisa viver mais que os ponteiros.
class FramePool {
public:
    struct Release {
        FramePool* pool;
        void operator()(cv::Mat* m) const { pool->release(m); }
    };
    using Ptr = std::unique_ptr<cv::Mat, Release>;

    FramePool(std::size_t n, cv::Size size, int type) {
        storage_.reserve(n);
        free_.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            storage_.push_back(std::make_unique<cv::Mat>(size, type));
            free_.push_back(storage_.back().get());
        }
    }
    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;

    // Retorna nullptr se todos os buffers estiverem em uso.
    Ptr acquire() {
        std::lock_guard lock(mutex_);
        if (free_.empty()) return Ptr(nullptr, Release{this});
        cv::Mat* m = free_.back();
        free_.pop_back();
        return Ptr(m, Release{this});
    }

private:
    void release(cv::Mat* m) {
        std::lock_guard lock(mutex_);
        free_.push_back(m);  // capacidade reservada: nao aloca
    }
    std::mutex mutex_;
    std::vector<std::unique_ptr<cv::Mat>> storage_;
    std::vector<cv::Mat*> free_;
};
