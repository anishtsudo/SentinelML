#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

namespace sentinel {

// A fixed-size pool of worker threads that outlive individual jobs, so repeated
// batch scoring does not pay std::thread spawn/join on every call (the overhead
// the Phase 5 benchmark exposed for short jobs). Threads are created once in the
// constructor and joined in the destructor.
//
// Not copyable or movable (it owns running threads).
class ThreadPool {
public:
    // Creates `n_threads` workers (clamped to at least 1). A pool of size 1 runs
    // everything on the calling thread in parallel_for (no workers needed).
    explicit ThreadPool(unsigned n_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return 1 + workers_.size(); }

    // Partition [0, n) into `size()` contiguous chunks and run
    // `body(start, stop)` on each, blocking until all chunks complete. The
    // calling thread runs the first chunk while the workers run the rest, so a
    // size-1 pool is purely serial. `body` must be safe to call concurrently on
    // disjoint ranges.
    void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& body);

private:
    // Enqueue a task and return a future that is ready when it has run.
    [[nodiscard]] std::future<void> submit(std::function<void()> task);

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_ = false;
};

}  // namespace sentinel
