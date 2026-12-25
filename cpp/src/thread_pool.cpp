#include "sentinel/thread_pool.hpp"

#include <algorithm>

namespace sentinel {

ThreadPool::ThreadPool(unsigned n_threads) {
    const unsigned total = n_threads == 0 ? 1 : n_threads;
    // `total - 1` persistent workers; the caller is the implicit last worker in
    // parallel_for, so a size-1 pool spawns no threads at all.
    workers_.reserve(total - 1);
    for (unsigned i = 1; i < total; ++i) {
        workers_.emplace_back([this] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
                    if (stop_ && tasks_.empty()) {
                        return;
                    }
                    task = std::move(tasks_.front());
                    tasks_.pop();
                }
                task();
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& w : workers_) {
        w.join();
    }
}

std::future<void> ThreadPool::submit(std::function<void()> task) {
    auto packaged = std::make_shared<std::packaged_task<void()>>(std::move(task));
    std::future<void> future = packaged->get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        tasks_.emplace([packaged] { (*packaged)(); });
    }
    cv_.notify_one();
    return future;
}

void ThreadPool::parallel_for(std::size_t n,
                              const std::function<void(std::size_t, std::size_t)>& body) {
    if (n == 0) {
        return;
    }
    const std::size_t workers = size();
    if (workers <= 1) {
        body(0, n);
        return;
    }

    const std::size_t chunk = (n + workers - 1) / workers;
    std::vector<std::future<void>> pending;
    pending.reserve(workers - 1);
    for (std::size_t w = 1; w < workers; ++w) {
        const std::size_t start = std::min(w * chunk, n);
        const std::size_t stop = std::min(start + chunk, n);
        if (start < stop) {
            // `body` is captured by reference: parallel_for blocks on every
            // future below before returning, so body outlives all tasks.
            pending.push_back(submit([&body, start, stop] { body(start, stop); }));
        }
    }
    body(0, std::min(chunk, n));
    for (std::future<void>& f : pending) {
        f.get();  // waits, and re-throws any exception from the worker
    }
}

}  // namespace sentinel
