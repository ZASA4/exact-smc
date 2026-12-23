#include "exact_smc_pool.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace {

thread_local bool g_in_worker = false;

class ThreadPool {
public:
    ThreadPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 1u;
        const unsigned capped = std::min(hw, 32u);
        total_threads_ = capped;
        const unsigned spawn = capped > 1u ? (capped - 1u) : 0u;
        workers_.reserve(spawn);
        for (unsigned i = 0; i < spawn; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(work_mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    uint32_t num_threads() const { return total_threads_; }

    void parallel_for(size_t total, size_t grain, esmc_parallel_fn_t fn, void* ctx) {
        if (total == 0) return;
        const size_t chunk = (grain == 0) ? 1 : grain;
        if (g_in_worker || workers_.empty() || total <= chunk) {
            fn(0, total, ctx);
            return;
        }

        std::lock_guard<std::mutex> dispatch_lock(dispatch_mu_);
        {
            std::lock_guard<std::mutex> lk(work_mu_);
            fn_ = fn;
            ctx_ = ctx;
            total_ = total;
            grain_ = chunk;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_workers_ = workers_.size();
            ++generation_;
        }
        cv_work_.notify_all();

        const bool prev = g_in_worker;
        g_in_worker = true;
        execute_chunks(fn, ctx, total, chunk);
        g_in_worker = prev;

        std::unique_lock<std::mutex> lk(work_mu_);
        cv_done_.wait(lk, [this]() { return remaining_workers_ == 0; });
    }

private:
    void execute_chunks(esmc_parallel_fn_t fn, void* ctx, size_t total, size_t grain) {
        for (;;) {
            const size_t start = next_idx_.fetch_add(grain, std::memory_order_relaxed);
            if (start >= total) break;
            const size_t end = std::min(start + grain, total);
            fn(start, end, ctx);
        }
    }

    void worker_loop() {
        g_in_worker = true;
        uint64_t seen_gen = 0;
        for (;;) {
            esmc_parallel_fn_t fn = nullptr;
            void* ctx = nullptr;
            size_t total = 0;
            size_t grain = 1;
            {
                std::unique_lock<std::mutex> lk(work_mu_);
                cv_work_.wait(lk, [this, seen_gen]() {
                    return stop_ || generation_ != seen_gen;
                });
                if (stop_ && generation_ == seen_gen) {
                    return;
                }
                seen_gen = generation_;
                fn = fn_;
                ctx = ctx_;
                total = total_;
                grain = grain_;
            }

            execute_chunks(fn, ctx, total, grain);

            {
                std::lock_guard<std::mutex> lk(work_mu_);
                if (--remaining_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t total_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex dispatch_mu_;
    std::mutex work_mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;

    bool stop_ = false;
    uint64_t generation_ = 0;
    size_t remaining_workers_ = 0;

    esmc_parallel_fn_t fn_ = nullptr;
    void* ctx_ = nullptr;
    size_t total_ = 0;
    size_t grain_ = 1;
    std::atomic<size_t> next_idx_{0};
};

ThreadPool& global_pool() {
    static ThreadPool pool;
    return pool;
}

}

extern "C" uint32_t esmc_pool_num_threads(void) {
    return global_pool().num_threads();
}

extern "C" esmc_status_t esmc_parallel_for(
    size_t total,
    size_t grain,
    esmc_parallel_fn_t fn,
    void* ctx) {
    if (!fn) {
        return ESMC_ERR_INVALID_ARG;
    }
    global_pool().parallel_for(total, grain, fn, ctx);
    return ESMC_OK;
}
