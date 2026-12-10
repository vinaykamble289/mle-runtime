#include "internal.hpp"

#include <algorithm>

namespace mle {

ThreadPool::ThreadPool(int threads) {
    int extra = std::max(0, threads - 1);
    workers_.reserve(static_cast<size_t>(extra));
    for (int i = 0; i < extra; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::worker_loop() {
    uint64_t seen = 0;
    for (;;) {
        const std::function<void(int64_t, int64_t)>* job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            job = job_;
            ++active_;
        }
        for (;;) {
            int64_t b, e;
            {
                std::lock_guard<std::mutex> lk(mu_);
                // A worker that woke after its generation finished must not take chunks of a
                // later generation: it holds that generation's (possibly null/destroyed) job.
                if (generation_ != seen || job == nullptr || next_ >= n_ || error_) break;
                b = next_;
                e = std::min(n_, b + chunk_);
                next_ = e;
            }
            try {
                (*job)(b, e);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!error_) error_ = std::current_exception();
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            --active_;
        }
        done_cv_.notify_all();
    }
}

void ThreadPool::parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)>& fn) {
    if (n <= 0) return;
    std::lock_guard<std::mutex> run_lock(run_mu_);
    int64_t parts = static_cast<int64_t>(size()) * 4;
    int64_t chunk = std::max<int64_t>(min_chunk, (n + parts - 1) / parts);
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_ = &fn;
        n_ = n;
        chunk_ = chunk;
        next_ = 0;
        error_ = nullptr;
        ++generation_;
    }
    cv_.notify_all();
    // The calling thread participates.
    for (;;) {
        int64_t b, e;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (next_ >= n_ || error_) break;
            b = next_;
            e = std::min(n_, b + chunk_);
            next_ = e;
        }
        try {
            fn(b, e);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!error_) error_ = std::current_exception();
        }
    }
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return active_ == 0 && (next_ >= n_ || error_); });
        // Workers that wake late for this generation see a changed generation or no work and stop.
        job_ = nullptr;
        err = error_;
    }
    if (err) std::rethrow_exception(err);
}

}  // namespace mle
