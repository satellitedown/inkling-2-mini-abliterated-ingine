#include "engine/scheduler.h"

#include "engine/log.h"

#include <cxxabi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <span>
#include <typeinfo>
#include <utility>

namespace ingine::engine {
namespace {

// uuid.uuid4().hex: 32 random hex digits.
std::string random_hex32() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^ (uint64_t(std::random_device{}()) << 32)};
  char buf[33];
  std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng()));
  return buf;
}

std::string type_name(const std::exception& e) {
  int status = 0;
  char* name = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
  std::string out = status == 0 && name ? name : typeid(e).name();
  std::free(name);
  return out;
}

}  // namespace

Job::Job(std::vector<int32_t> prompt_ids_, int max_new_tokens_, model::Sampling sampling_,
         std::vector<model::PromptImage> images_)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_)),
      images(std::move(images_)),
      max_new_tokens(max_new_tokens_),
      sampling(sampling_),
      t_submit(Clock::now()) {}

std::optional<Clock::time_point> Job::t_start() const {
  std::lock_guard lock(mutex_);
  return t_start_;
}

JobBatch Job::take(Clock::duration timeout) {
  std::unique_lock lock(mutex_);
  cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_ || end_; });
  JobBatch batch;
  batch.tokens.assign(tokens_.begin(), tokens_.end());
  tokens_.clear();
  // The failure and the end are reported once, after every token pushed before them.
  batch.failure = std::exchange(failure_, std::nullopt);
  batch.end = std::exchange(end_, false);
  return batch;
}

void Job::started() {
  std::lock_guard lock(mutex_);
  t_start_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
  if (tokens.empty()) return;
  {
    std::lock_guard lock(mutex_);
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  }
  cv_.notify_all();
}

void Job::fail(std::string message) {
  {
    std::lock_guard lock(mutex_);
    failure_ = std::move(message);
  }
  cv_.notify_all();
}

void Job::finish() {
  {
    std::lock_guard lock(mutex_);
    end_ = true;
  }
  cv_.notify_all();
}

Scheduler::Scheduler(model::Generator& generator, std::vector<int32_t> stop_ids, int max_queue)
    : generator_(generator),
      stop_list_(std::move(stop_ids)),
      stop_ids_(stop_list_.begin(), stop_list_.end()),
      max_queue_(max_queue),
      thread_([this] { loop(); }) {
  generator_.on_prefill_start = [this](int reused, int prompt) {
    prefill_counted_ = true;
    counters_.prompt_tokens.fetch_add(std::uint64_t(prompt), std::memory_order_relaxed);
    counters_.reused_tokens.fetch_add(std::uint64_t(reused), std::memory_order_relaxed);
  };
  generator_.on_prefill_chunk = [this](int tokens) {
    counters_.prefilled_tokens.fetch_add(std::uint64_t(tokens), std::memory_order_relaxed);
  };
}

// Generators without the prefill hooks (FakeGenerator): count the prompt when the request ends.
void Scheduler::count_prompt(const model::GenerateStats& st) {
  constexpr auto r = std::memory_order_relaxed;
  counters_.prompt_tokens.fetch_add(std::uint64_t(st.prompt_tokens), r);
  counters_.reused_tokens.fetch_add(std::uint64_t(st.reused_tokens), r);
  counters_.prefilled_tokens.fetch_add(std::uint64_t(std::max(0, st.prompt_tokens - st.reused_tokens)), r);
}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
  {
    std::lock_guard lock(mutex_);
    if (closed_ || int(waiting_.size()) + (active_ != nullptr) > max_queue_) {
      counters_.rejected.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    waiting_.push_back(std::move(job));
  }
  cv_.notify_all();
  return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
  job->withdrawn_.store(true, std::memory_order_release);
  job->cancel();
  std::lock_guard lock(mutex_);
  auto it = std::find(waiting_.begin(), waiting_.end(), job);
  if (it != waiting_.end()) waiting_.erase(it);
}

SchedulerStats Scheduler::stats() const {
  std::lock_guard lock(mutex_);
  return {int(waiting_.size()), active_ != nullptr, max_queue_};
}

void Scheduler::close() {
  {
    std::lock_guard lock(mutex_);
    closed_ = true;
    for (auto& job : waiting_) {
      job->cancel();
      job->fail("server shutting down");
      job->finish();
    }
    waiting_.clear();
    if (active_) active_->cancel();
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void Scheduler::loop() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
      if (closed_) return;
      job = active_ = waiting_.front();
      waiting_.pop_front();
    }
    run(*job);
    if (job->withdrawn_.load(std::memory_order_acquire))
      counters_.cancelled.fetch_add(1, std::memory_order_relaxed);
    job->finish();
    std::lock_guard lock(mutex_);
    active_ = nullptr;
  }
}

void Scheduler::run(Job& job) {
  if (job.cancelled()) return;
  job.started();
  int n = 0;
  bool first = true;
  prefill_counted_ = false;
  std::vector<int32_t> out;
  const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
    out.clear();
    bool more = true;
    for (int32_t tok : tokens) {
      if (job.cancelled()) {
        more = false;
        break;
      }
      out.push_back(tok);
      ++n;
      if (stop_ids_.contains(tok) || n >= job.max_new_tokens || job.cancelled()) {
        more = false;
        break;
      }
    }
    if (!out.empty()) {
      if (first) {
        first = false;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - job.t_submit);
        counters_.ttft_micros.fetch_add(std::uint64_t(us.count()), std::memory_order_relaxed);
        counters_.ttft_count.fetch_add(1, std::memory_order_relaxed);
      }
      counters_.generation_tokens.fetch_add(out.size(), std::memory_order_relaxed);
    }
    job.push(out);
    return more;
  };
  try {
    const model::GenerateStats st = generator_.generate(model::Prompt{job.prompt_ids, job.images}, job.max_new_tokens,
                                                        job.sampling, stop_list_, on_tokens);
    {
      auto& c = counters_;
      constexpr auto r = std::memory_order_relaxed;
      if (!prefill_counted_) count_prompt(st);  // generators without the hooks (FakeGenerator)
      c.image_tokens.fetch_add(std::uint64_t(st.image_tokens), r);
      c.images_encoded.fetch_add(std::uint64_t(st.images_encoded), r);
      c.spec_rounds.fetch_add(std::uint64_t(st.spec_rounds), r);
      c.spec_drafted.fetch_add(std::uint64_t(st.spec_drafted), r);
      c.spec_accepted.fetch_add(std::uint64_t(st.spec_accepted), r);
      c.prefill_micros.fetch_add(std::uint64_t(st.prefill_seconds * 1e6), r);
      c.decode_micros.fetch_add(std::uint64_t(st.decode_seconds * 1e6), r);
      if (!job.withdrawn_.load(std::memory_order_acquire)) c.completed.fetch_add(1, r);
    }
    // prefix reuse of the prompt: the path, the tokens reused and prefilled, the prefill time
    server_log().info("{}: reuse={} reused={} prefilled={} prefill={:.3f}s", job.id, model::to_string(st.reuse),
                      st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.prefill_seconds);
    if (!job.images.empty()) {  // images: all of the prompt, those the vision tower encoded now, its time
      server_log().info("{}: images={} image_tokens={} encoded={} vit={:.3f}s", job.id, job.images.size(),
                        st.image_tokens, st.images_encoded, st.vision_seconds);
    }
  } catch (const std::exception& e) {  // report to the client instead of killing the worker
    server_log().error("generator failed: {}: {}", type_name(e), e.what());
    counters_.failed.fetch_add(1, std::memory_order_relaxed);
    job.fail("generation failed: " + type_name(e) + ": " + e.what());
  } catch (...) {
    server_log().error("generator failed: unknown exception");
    counters_.failed.fetch_add(1, std::memory_order_relaxed);
    job.fail("generation failed: unknown exception");
  }
}

}  // namespace ingine::engine
