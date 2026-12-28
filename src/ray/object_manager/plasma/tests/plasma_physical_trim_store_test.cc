// Copyright 2026 The Ray Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//  http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "flatbuffers/flatbuffers.h"
#include "gtest/gtest.h"
#include "ray/asio/instrumented_io_context.h"
#include "ray/common/file_system_monitor.h"
#include "ray/common/id.h"
#include "ray/common/ray_config.h"
#include "ray/object_manager/plasma/client.h"
#include "ray/object_manager/plasma/create_request_queue.h"
#include "ray/object_manager/plasma/object_lifecycle_manager.h"
#include "ray/object_manager/plasma/plasma_generated.h"
#include "ray/object_manager/plasma/protocol.h"
#include "ray/object_manager/plasma/store.h"
#include "ray/observability/fake_metric.h"

namespace plasma {
namespace {

constexpr size_t kPageSize = 4096;
constexpr int64_t kMsToNs = 1000LL * 1000LL;

uint8_t *FakeStoreArenaBase() {
  return reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(0x30000000ULL));
}

std::string MakeUniqueSocketPath() {
  std::filesystem::path p =
      std::filesystem::temp_directory_path() /
      ("plasma_trim_store_" + ray::UniqueID::FromRandom().Hex().substr(0, 12) + ".sock");
  std::error_code ec;
  std::filesystem::remove(p, ec);
  return p.string();
}

std::vector<uint8_t> BuildCreateRequestBytes(const ray::ObjectID &object_id,
                                             int64_t data_size,
                                             int device_num = 0,
                                             bool try_immediately = false) {
  flatbuffers::FlatBufferBuilder fbb;
  auto message = flatbuf::CreatePlasmaCreateRequest(
      fbb,
      fbb.CreateString(object_id.Binary()),
      fbb.CreateString(ray::NodeID::FromRandom().Binary()),
      fbb.CreateString("127.0.0.1"),
      12345,
      fbb.CreateString(ray::WorkerID::FromRandom().Binary()),
      /*is_mutable=*/false,
      static_cast<uint64_t>(data_size),
      /*metadata_size=*/0,
      flatbuf::ObjectSource::CreatedByWorker,
      device_num,
      try_immediately,
      fbb.CreateString(ray::WorkerID::Nil().Binary()));
  fbb.Finish(message);
  return std::vector<uint8_t>(fbb.GetBufferPointer(),
                              fbb.GetBufferPointer() + fbb.GetSize());
}

class StoreTestBackingSystem : public PhysicalBackingSystemInterface {
 public:
  bool IsPlatformSupported() const override { return true; }
  size_t GetPageSize() const override { return kPageSize; }
  int CheckIsTmpfs(MEMFD_TYPE_NON_UNIQUE, bool *is_tmpfs) const override {
    *is_tmpfs = true;
    return 0;
  }
  int64_t NowNanos() const override { return now_ns.load(); }
  BackingBytesResult GetBackingBytes(MEMFD_TYPE_NON_UNIQUE) const override {
    return BackingBytesResult{backing_bytes.load(), 0};
  }
  SyscallResult FallocateKeepSize(MEMFD_TYPE_NON_UNIQUE,
                                  int64_t,
                                  int64_t) const override {
    return SyscallResult{0};
  }
  SyscallResult MadviseRemove(void *, size_t length) const override {
    ++remove_calls;
    int64_t cur = backing_bytes.load();
    backing_bytes.store(std::max<int64_t>(0, cur - static_cast<int64_t>(length)));
    return SyscallResult{0};
  }
  bool ProbeCapabilities(const std::string &, size_t, std::string *) const override {
    return true;
  }

  void AdvanceMs(int64_t ms) { now_ns.fetch_add(ms * kMsToNs); }

  mutable std::atomic<int64_t> now_ns{1000 * kMsToNs};
  mutable std::atomic<int64_t> backing_bytes{200 * static_cast<int64_t>(kPageSize)};
  mutable std::atomic<int> remove_calls{0};
};

}  // namespace

class StoreTestAllocator : public IAllocator {
 public:
  StoreTestAllocator(size_t num_pages,
                     PhysicalPageTrimConfig cfg,
                     std::shared_ptr<StoreTestBackingSystem> backing)
      : config_(cfg),
        backing_(std::move(backing)),
        ledger_(std::make_unique<PageStateLedger>(FakeStoreArenaBase(),
                                                  num_pages * kPageSize,
                                                  kPageSize,
                                                  /*initial_sparse_unknown=*/false)) {
    arena_.base = FakeStoreArenaBase();
    arena_.size = num_pages * kPageSize;
    arena_.fd = INT2FD(77);
    arena_.unique_fd_id = 77;
    arena_.page_size = kPageSize;
  }

  std::optional<Allocation> Allocate(size_t bytes) override {
    ++primary_alloc_calls;
    if (inject_admission_error != BackingAdmissionError::kOk) {
      last_error_ = inject_admission_error;
      return std::nullopt;
    }
    last_error_ = BackingAdmissionError::kOk;
    if (fail_primary_oom) {
      return std::nullopt;
    }
    allocated_ += static_cast<int64_t>(bytes);
    return Allocation(FakeStoreArenaBase(),
                      static_cast<int64_t>(bytes),
                      {arena_.fd, arena_.unique_fd_id},
                      0,
                      0,
                      static_cast<int64_t>(arena_.size),
                      false);
  }

  std::optional<Allocation> FallbackAllocate(size_t bytes) override {
    ++fallback_alloc_calls;
    if (fail_fallback) {
      return std::nullopt;
    }
    allocated_ += static_cast<int64_t>(bytes);
    fallback_allocated_ += static_cast<int64_t>(bytes);
    return Allocation(FakeStoreArenaBase(),
                      static_cast<int64_t>(bytes),
                      {INT2FD(88), 88},
                      0,
                      0,
                      static_cast<int64_t>(bytes),
                      true);
  }

  void Free(Allocation allocation) override {
    allocated_ = std::max<int64_t>(0, allocated_ - allocation.size_);
    if (allocation.fallback_allocated_) {
      fallback_allocated_ = std::max<int64_t>(0, fallback_allocated_ - allocation.size_);
    }
  }

  int64_t GetFootprintLimit() const override {
    return static_cast<int64_t>(arena_.size);
  }
  int64_t Allocated() const override { return allocated_; }
  int64_t FallbackAllocated() const override { return fallback_allocated_; }
  BackingAdmissionError LastPrimaryAllocationError() const override {
    return last_error_;
  }
  bool IsPhysicalTrimEnabled() const override { return trim_enabled && !fused_off_; }
  PrimaryArenaInfo GetPrimaryArenaInfo() const override { return arena_; }
  PageStateLedger *GetPageStateLedger() override { return ledger_.get(); }
  const PageStateLedger *GetPageStateLedger() const override { return ledger_.get(); }
  PhysicalPageTrimConfig GetPhysicalTrimConfig() const override { return config_; }
  std::shared_ptr<PhysicalBackingSystemInterface> GetBackingSystem() const override {
    return backing_;
  }
  void FuseOffPhysicalTrim(const std::string &) override { fused_off_ = true; }
  bool IsPhysicalTrimFusedOff() const override { return fused_off_; }

  PhysicalPageTrimConfig config_;
  std::shared_ptr<StoreTestBackingSystem> backing_;
  PrimaryArenaInfo arena_;
  std::unique_ptr<PageStateLedger> ledger_;

  int64_t allocated_ = 0;
  int64_t fallback_allocated_ = 0;
  bool trim_enabled = true;
  bool fused_off_ = false;
  bool fail_primary_oom = false;
  bool fail_fallback = false;
  BackingAdmissionError inject_admission_error = BackingAdmissionError::kOk;
  BackingAdmissionError last_error_ = BackingAdmissionError::kOk;
  int primary_alloc_calls = 0;
  int fallback_alloc_calls = 0;
};

namespace {

class FakeQueueClient : public ClientInterface {
 public:
  ray::Status SendFd(MEMFD_TYPE) override { return ray::Status::OK(); }
  const std::unordered_set<ray::ObjectID> &GetObjectIDs() override { return object_ids_; }
  void MarkObjectAsUsed(const ray::ObjectID &object_id,
                        std::optional<MEMFD_TYPE>) override {
    object_ids_.insert(object_id);
  }
  bool MarkObjectAsUnused(const ray::ObjectID &object_id) override {
    return object_ids_.erase(object_id) > 0;
  }
  std::unordered_set<ray::ObjectID> object_ids_;
};

PhysicalPageTrimConfig MakeFastStoreTrimConfig() {
  PhysicalPageTrimConfig cfg;
  cfg.enabled = true;
  cfg.start_ratio = 0.50;
  cfg.stop_ratio = 0.60;
  cfg.low_ratio_grace_ms = 50;
  cfg.check_interval_ms = 20;
  cfg.quantum_bytes = 16 * static_cast<int64_t>(kPageSize);
  cfg.syscall_bytes = 8 * static_cast<int64_t>(kPageSize);
  cfg.quantum_time_ms = 10;
  cfg.min_yield_ms = 10;
  cfg.foreground_max_defer_ms = 100;
  return cfg;
}

TEST(PlasmaBackingErrorProtocolTest, ReadCreateReplyMapsBackingAdmissionErrors) {
  auto roundtrip_error = [](flatbuf::PlasmaError code) {
    flatbuffers::FlatBufferBuilder fbb;
    flatbuf::PlasmaObjectSpec spec(0, 0, 0, 0, 0, 0, 0, 0, false, 0, false);
    const ray::ObjectID id = ray::ObjectID::FromRandom();
    auto id_str = fbb.CreateString(id.Binary());
    flatbuf::PlasmaCreateReplyBuilder crb(fbb);
    crb.add_error(code);
    crb.add_plasma_object(&spec);
    crb.add_object_id(id_str);
    crb.add_retry_with_request_id(0);
    crb.add_store_fd(-1);
    crb.add_unique_fd_id(-1);
    crb.add_mmap_size(0);
    fbb.Finish(crb.Finish());

    std::vector<uint8_t> buf(fbb.GetBufferPointer(),
                             fbb.GetBufferPointer() + fbb.GetSize());
    ray::ObjectID out_id;
    uint64_t retry_id = 999;
    PlasmaObject out_obj = {};
    MEMFD_TYPE out_fd = {INVALID_FD, INVALID_UNIQUE_FD_ID};
    int64_t out_mmap = -1;
    ray::Status status = ReadCreateReply(buf.data(),
                                         buf.size(),
                                         &out_id,
                                         &retry_id,
                                         &out_obj,
                                         &out_fd,
                                         &out_mmap);
    EXPECT_EQ(out_id, id);
    EXPECT_EQ(retry_id, 0U);
    return status;
  };

  // ENOSPC/EDQUOT -> BackingStoreFull -> Status::ObjectStoreFull.
  ray::Status full_status = roundtrip_error(flatbuf::PlasmaError::BackingStoreFull);
  EXPECT_TRUE(full_status.IsObjectStoreFull()) << full_status.ToString();

  // Other errno (including ENOMEM) -> BackingStoreError -> Status::UnknownError.
  ray::Status err_status = roundtrip_error(flatbuf::PlasmaError::BackingStoreError);
  EXPECT_TRUE(err_status.IsUnknownError()) << err_status.ToString();
  EXPECT_FALSE(err_status.IsObjectStoreFull());
}

TEST(PlasmaBackingErrorLifecycleTest,
     LifecycleManagerAndQueueDoNotRetryGcSpillOrFallbackOnAdmissionErrors) {
  auto backing = std::make_shared<StoreTestBackingSystem>();
  StoreTestAllocator allocator(64, MakeFastStoreTrimConfig(), backing);

  std::vector<ray::ObjectID> deleted_ids;
  ObjectLifecycleManager lifecycle(
      allocator, [&](const ray::ObjectID &id) { deleted_ids.push_back(id); });

  // Seed one evictable sealed object so we can prove eviction is NOT invoked.
  ray::ObjectInfo seed_info;
  seed_info.object_id = ray::ObjectID::FromRandom();
  seed_info.data_size = 4096;
  auto [seed_obj, seed_err] =
      lifecycle.CreateObject(seed_info, flatbuf::ObjectSource::CreatedByWorker, false);
  ASSERT_NE(seed_obj, nullptr);
  ASSERT_EQ(seed_err, flatbuf::PlasmaError::OK);
  ASSERT_NE(lifecycle.SealObject(seed_info.object_id), nullptr);

  // Inject BackingStoreFull and BackingStoreError through BOTH ObjectLifecycleManager
  // and CreateRequestQueue with fallback=true.
  for (auto [inject_err, expected_code] :
       std::vector<std::pair<BackingAdmissionError, flatbuf::PlasmaError>>{
           {BackingAdmissionError::kBackingStoreFull,
            flatbuf::PlasmaError::BackingStoreFull},
           {BackingAdmissionError::kBackingStoreError,
            flatbuf::PlasmaError::BackingStoreError}}) {
    allocator.inject_admission_error = inject_err;
    allocator.primary_alloc_calls = 0;
    allocator.fallback_alloc_calls = 0;

    int spill_calls = 0;
    int global_gc_calls = 0;
    int64_t now_ns = 0;
    ray::FileSystemMonitor monitor({"/"}, 1);
    CreateRequestQueue queue(
        monitor,
        /*oom_grace_period_s=*/5,
        /*spill_objects_callback=*/
        [&]() {
          ++spill_calls;
          return true;
        },
        /*on_global_gc=*/[&]() { ++global_gc_calls; },
        /*get_time=*/[&]() { return now_ns; });

    ray::ObjectInfo req_info;
    req_info.object_id = ray::ObjectID::FromRandom();
    req_info.data_size = 8192;
    bool observed_oom = false;

    auto client = std::make_shared<FakeQueueClient>();
    auto req_id = queue.AddRequest(
        req_info.object_id,
        client,
        [&](bool allow_fallback, PlasmaObject *) {
          auto [obj, err] = lifecycle.CreateObject(
              req_info,
              flatbuf::ObjectSource::CreatedByWorker,
              allow_fallback,
              &observed_oom);
          EXPECT_EQ(obj, nullptr);
          return err;
        },
        static_cast<size_t>(req_info.data_size));

    EXPECT_TRUE(queue.ProcessRequests().ok());
    PlasmaObject out_obj = {};
    flatbuf::PlasmaError out_err = flatbuf::PlasmaError::OK;
    ASSERT_TRUE(queue.GetRequestResult(req_id, &out_obj, &out_err));
    EXPECT_EQ(out_err, expected_code);
    EXPECT_FALSE(observed_oom);
    // Exactly 1 primary attempt, 0 eviction retries, 0 fallback, 0 spill, 0 global GC,
    // no object inserted, seed object untouched.
    EXPECT_EQ(allocator.primary_alloc_calls, 1);
    EXPECT_EQ(allocator.fallback_alloc_calls, 0);
    EXPECT_EQ(spill_calls, 0);
    EXPECT_EQ(global_gc_calls, 0);
    EXPECT_EQ(lifecycle.GetObject(req_info.object_id), nullptr);
    EXPECT_NE(lifecycle.GetObject(seed_info.object_id), nullptr);
    EXPECT_TRUE(deleted_ids.empty());
  }
}

}  // namespace

// Friend-accessible PlasmaStore integration tests matching the FRIEND_TEST
// declarations in store.h.

TEST(PlasmaPhysicalTrimStoreTest, DeduplicationAndShutdown) {
  instrumented_io_context io_context("PlasmaTrimStoreTest");
  auto backing = std::make_shared<StoreTestBackingSystem>();
  PhysicalPageTrimConfig cfg = MakeFastStoreTrimConfig();
  cfg.low_ratio_grace_ms = 0;
  StoreTestAllocator allocator(256, cfg, backing);
  allocator.ledger_->MarkFreeSafeWindow(0, 128);
  ray::FileSystemMonitor monitor({"/"}, 1);
  const std::string sock = MakeUniqueSocketPath();

  {
    PlasmaStore store(io_context,
                      allocator,
                      monitor,
                      sock,
                      /*delay_on_oom_ms=*/10,
                      /*spill_objects_callback=*/[]() { return false; },
                      /*object_store_full_callback=*/[]() {},
                      /*add_object_callback=*/[](const ray::ObjectInfo &) {},
                      /*delete_object_callback=*/[](const ray::ObjectID &) {});
    store.Start();
    {
      absl::MutexLock lock(&store.mutex_);
      const uint64_t gen1 = store.trim_callback_generation_;
      EXPECT_GT(gen1, 0U);
      // Repeated scheduling replaces the single slot and bumps generation.
      store.ApplyTrimScheduleDirective(
          TrimScheduleDirective{TrimScheduleAction::kSchedule, 50});
      EXPECT_EQ(store.trim_callback_generation_, gen1 + 1);
      store.ApplyTrimScheduleDirective(
          TrimScheduleDirective{TrimScheduleAction::kSchedule, 0});
      EXPECT_EQ(store.trim_callback_generation_, gen1 + 2);
    }
    // Stop cancels timers and prevents any already-posted callbacks from running.
    store.Stop();
    EXPECT_TRUE(store.GetPhysicalTrimTelemetry().state == PhysicalTrimmerState::kIdle ||
                store.GetPhysicalTrimTelemetry().state == PhysicalTrimmerState::kDisabled);
  }

  // Drain any remaining posted handlers AFTER PlasmaStore destruction:
  // alive_flag_ must guard against any dangling `this` dereference!
  io_context.poll();
  EXPECT_EQ(backing->remove_calls.load(), 0);
  std::error_code ec;
  std::filesystem::remove(sock, ec);
}

TEST(PlasmaPhysicalTrimStoreTest, OomSuspensionFallbackAndSeparateTurnResume) {
  instrumented_io_context io_context("PlasmaTrimStoreOomTest");
  auto backing = std::make_shared<StoreTestBackingSystem>();
  PhysicalPageTrimConfig cfg = MakeFastStoreTrimConfig();
  cfg.low_ratio_grace_ms = 50;
  cfg.check_interval_ms = 20;
  StoreTestAllocator allocator(256, cfg, backing);
  allocator.ledger_->MarkFreeSafeWindow(0, 128);
  ray::FileSystemMonitor monitor({"/"}, 1);
  const std::string sock = MakeUniqueSocketPath();

  PlasmaStore store(io_context,
                    allocator,
                    monitor,
                    sock,
                    /*delay_on_oom_ms=*/10,
                    /*spill_objects_callback=*/[]() { return false; },
                    /*object_store_full_callback=*/[]() {},
                    /*add_object_callback=*/[](const ray::ObjectInfo &) {},
                    /*delete_object_callback=*/[](const ray::ObjectID &) {});
  store.Start();

  // Force primary OOM while fallback succeeds!
  allocator.fail_primary_oom = true;
  allocator.fail_fallback = false;
  ray::local_stream_socket dummy_sock(io_context);
  auto client = Client::Create(
      [](std::shared_ptr<Client>, flatbuf::MessageType, const std::vector<uint8_t> &) {
        return ray::Status::OK();
      },
      [](std::shared_ptr<Client>, const boost::system::error_code &) {},
      std::move(dummy_sock));

  const auto req_bytes = BuildCreateRequestBytes(ray::ObjectID::FromRandom(), 4096);
  PlasmaObject obj = {};
  {
    absl::MutexLock lock(&store.mutex_);
    // Even though fallback succeeds (returns PlasmaError::OK), observed primary
    // OOM must still suspend trimming into SUSPENDED_OOM!
    auto err = store.HandleCreateObjectRequest(
        client, req_bytes, /*fallback_allocator=*/true, &obj);
    EXPECT_EQ(err, PlasmaError::OK);
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kSuspendedOom);

    // No pending primary Create remains -> ProcessCreateRequests triggers
    // separate zero-delay OOM resume callback (does NOT resume synchronously).
    store.ProcessCreateRequests();
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kSuspendedOom);
  }

  // Running posted turns executes OnOomResumeCallback -> IDLE without reclaiming.
  io_context.poll();
  EXPECT_EQ(store.GetPhysicalTrimTelemetry().state, PhysicalTrimmerState::kIdle);
  EXPECT_EQ(backing->remove_calls.load(), 0);

  // Also verify fresh grace period requirement after OOM resume:
  // first timer sample after check_interval_ms starts a fresh grace window
  // (50 ms) instead of immediately trimming.
  {
    absl::MutexLock lock(&store.mutex_);
    backing->AdvanceMs(20);
    auto d = store.physical_page_trimmer_.OnTimerCallback();
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kIdle);
    EXPECT_EQ(d.delay_ms, cfg.check_interval_ms);
    backing->AdvanceMs(30);
    d = store.physical_page_trimmer_.OnTimerCallback();
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kIdle);
    EXPECT_EQ(backing->remove_calls.load(), 0);
  }

  store.Stop();
  io_context.poll();
  std::error_code ec;
  std::filesystem::remove(sock, ec);
}

TEST(PlasmaPhysicalTrimStoreTest, DeviceSelectionErrorNotOomPressure) {
  instrumented_io_context io_context("PlasmaTrimStoreDevTest");
  auto backing = std::make_shared<StoreTestBackingSystem>();
  StoreTestAllocator allocator(256, MakeFastStoreTrimConfig(), backing);
  ray::FileSystemMonitor monitor({"/"}, 1);
  const std::string sock = MakeUniqueSocketPath();

  int spill_calls = 0;
  int full_cb_calls = 0;
  PlasmaStore store(
      io_context,
      allocator,
      monitor,
      sock,
      /*delay_on_oom_ms=*/10,
      [&]() {
        ++spill_calls;
        return false;
      },
      [&]() { ++full_cb_calls; },
      [](const ray::ObjectInfo &) {},
      [](const ray::ObjectID &) {});
  store.Start();

  ray::local_stream_socket dummy_sock(io_context);
  auto client = Client::Create(
      [](std::shared_ptr<Client>, flatbuf::MessageType, const std::vector<uint8_t> &) {
        return ray::Status::OK();
      },
      [](std::shared_ptr<Client>, const boost::system::error_code &) {},
      std::move(dummy_sock));

  const auto gpu_req =
      BuildCreateRequestBytes(ray::ObjectID::FromRandom(), 4096, /*device_num=*/1);
  PlasmaObject obj = {};
  {
    absl::MutexLock lock(&store.mutex_);
    auto err = store.HandleCreateObjectRequest(client, gpu_req, false, &obj);
    EXPECT_EQ(err, PlasmaError::OutOfMemory);
    // Device-selection error must NOT enter SUSPENDED_OOM!
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kIdle);
  }

  // Also test the full ProcessClientMessage (ordinary queued Create) path:
  // non-zero device_num must be rejected BEFORE CreateRequestQueue so it does
  // not trigger GC/spilling, pending create timers, or SUSPENDED_OOM.
  const auto queued_gpu_req = BuildCreateRequestBytes(
      ray::ObjectID::FromRandom(), 4096, /*device_num=*/1, /*try_immediately=*/false);
  EXPECT_TRUE(
      store
          .ProcessClientMessage(
              client, flatbuf::MessageType::PlasmaCreateRequest, queued_gpu_req)
          .ok());
  {
    absl::MutexLock lock(&store.mutex_);
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kIdle);
    EXPECT_FALSE(store.HasPendingPrimaryCreate());
    EXPECT_EQ(store.create_timer_, nullptr);
    EXPECT_EQ(spill_calls, 0);
    EXPECT_EQ(full_cb_calls, 0);
    EXPECT_EQ(allocator.primary_alloc_calls, 0);
    EXPECT_EQ(allocator.fallback_alloc_calls, 0);
  }

  store.Stop();
  io_context.poll();
  std::error_code ec;
  std::filesystem::remove(sock, ec);
}

TEST(PlasmaPhysicalTrimStoreTest, NonExtendingForegroundDeferral) {
  instrumented_io_context io_context("PlasmaTrimStoreDeferTest");
  auto backing = std::make_shared<StoreTestBackingSystem>();
  PhysicalPageTrimConfig cfg = MakeFastStoreTrimConfig();
  cfg.low_ratio_grace_ms = 0;
  cfg.foreground_max_defer_ms = 200;
  StoreTestAllocator allocator(256, cfg, backing);
  allocator.ledger_->MarkFreeSafeWindow(0, 128);
  ray::FileSystemMonitor monitor({"/"}, 1);
  const std::string sock = MakeUniqueSocketPath();

  PlasmaStore store(io_context,
                    allocator,
                    monitor,
                    sock,
                    /*delay_on_oom_ms=*/10,
                    []() { return false; },
                    []() {},
                    [](const ray::ObjectInfo &) {},
                    [](const ray::ObjectID &) {});
  store.Start();

  {
    absl::MutexLock lock(&store.mutex_);
    // Enter TRIMMING by running one timer callback.
    store.ApplyTrimScheduleDirective(store.physical_page_trimmer_.OnTimerCallback());
    ASSERT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kTrimming);

    // First foreground notification sets fixed deferral deadline.
    store.ApplyTrimScheduleDirective(store.physical_page_trimmer_.OnForegroundRequest());
    EXPECT_TRUE(store.physical_page_trimmer_.is_foreground_deferred());
    const int64_t deadline = store.physical_page_trimmer_.foreground_defer_deadline_ns();
    const uint64_t gen_after_first = store.trim_callback_generation_;

    // Subsequent foreground requests must NOT extend the deadline or reschedule.
    backing->AdvanceMs(50);
    store.ApplyTrimScheduleDirective(store.physical_page_trimmer_.OnForegroundRequest());
    EXPECT_EQ(store.physical_page_trimmer_.foreground_defer_deadline_ns(), deadline);
    EXPECT_EQ(store.trim_callback_generation_, gen_after_first);

    // Verify debug dump includes trimmer telemetry.
    const std::string dump = store.GetDebugDump();
    EXPECT_NE(dump.find("Physical page trimmer:"), std::string::npos);
    EXPECT_NE(dump.find("TRIMMING"), std::string::npos);
  }

  store.Stop();
  io_context.poll();
  std::error_code ec;
  std::filesystem::remove(sock, ec);
}

TEST(PlasmaPhysicalTrimStoreTest, DisconnectClearsPendingCreatePressure) {
  instrumented_io_context io_context("PlasmaTrimStoreDisconnectTest");
  auto backing = std::make_shared<StoreTestBackingSystem>();
  StoreTestAllocator allocator(256, MakeFastStoreTrimConfig(), backing);
  ray::FileSystemMonitor monitor({"/"}, 1);
  const std::string sock = MakeUniqueSocketPath();

  PlasmaStore store(io_context,
                    allocator,
                    monitor,
                    sock,
                    /*delay_on_oom_ms=*/50,
                    []() { return false; },
                    []() {},
                    [](const ray::ObjectInfo &) {},
                    [](const ray::ObjectID &) {});
  store.Start();

  ray::local_stream_socket dummy_sock(io_context);
  auto client = Client::Create(
      [](std::shared_ptr<Client>, flatbuf::MessageType, const std::vector<uint8_t> &) {
        return ray::Status::OK();
      },
      [](std::shared_ptr<Client>, const boost::system::error_code &) {},
      std::move(dummy_sock));

  {
    absl::MutexLock lock(&store.mutex_);
    // Enqueue a pending primary Create that returns OOM so the queue holds it.
    store.create_request_queue_.AddRequest(
        ray::ObjectID::FromRandom(),
        client,
        [](bool, PlasmaObject *) { return PlasmaError::OutOfMemory; },
        4096);
    store.ApplyTrimScheduleDirective(
        store.physical_page_trimmer_.OnPrimaryAllocationPressure());
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kSuspendedOom);
    EXPECT_TRUE(store.HasPendingPrimaryCreate());

    // Disconnecting the client drains pending primary Creates and requests the
    // separate zero-delay OOM resume callback.
    store.DisconnectClient(client);
    EXPECT_FALSE(store.HasPendingPrimaryCreate());
    EXPECT_EQ(store.physical_page_trimmer_.state(), PhysicalTrimmerState::kSuspendedOom);
  }

  // Polling runs the separate resume callback -> IDLE.
  io_context.poll();
  EXPECT_EQ(store.GetPhysicalTrimTelemetry().state, PhysicalTrimmerState::kIdle);

  store.Stop();
  io_context.poll();
  std::error_code ec;
  std::filesystem::remove(sock, ec);
}

TEST(PlasmaClientLatencyMetricsTest,
     PeriodicMaxLatencyReEmitsAcrossExportClearsAndIsMonotonicUnderConcurrency) {
  const bool prev_enabled = RayConfig::instance().plasma_physical_trim_enabled();
  RayConfig::instance().initialize(R"({"plasma_physical_trim_enabled": true})");
  PlasmaClient::ResetLatencyMetricsForTest();

  ray::observability::FakeGauge fake_max_gauge;
  auto lookup_request_type = [&fake_max_gauge](const std::string &type) -> double {
    const auto map = fake_max_gauge.GetTagToValue();
    for (const auto &[tags, val] : map) {
      auto it = tags.find("RequestType");
      if (it != tags.end() && it->second == type) {
        return val;
      }
    }
    return -1.0;
  };

  // Before any samples are recorded, periodic emission publishes nothing.
  PlasmaClient::RecordLatencyMetricsToGaugeForTest(fake_max_gauge);
  EXPECT_TRUE(fake_max_gauge.GetTagToValue().empty());

  // Record a higher sample followed by lower samples, plus concurrent updates
  // across threads. The published peak must never regress.
  PlasmaClient::RecordLatencySampleForTest("Create", 12.5);
  PlasmaClient::RecordLatencySampleForTest("Create", 3.25);
  PlasmaClient::RecordLatencySampleForTest("Get", 2.0);

  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([t]() {
      for (int i = 0; i < 200; ++i) {
        PlasmaClient::RecordLatencySampleForTest("Create",
                                                 static_cast<double>(t * 5 + (i % 10)));
      }
    });
  }
  PlasmaClient::RecordLatencySampleForTest("Create", 42.75);
  for (auto &th : threads) {
    th.join();
  }

  // First periodic scrape publishes the monotonic peaks.
  PlasmaClient::RecordLatencyMetricsToGaugeForTest(fake_max_gauge);
  EXPECT_NEAR(lookup_request_type("Create"), 42.75, 1e-3);
  EXPECT_NEAR(lookup_request_type("Get"), 2.0, 1e-3);
  EXPECT_LT(lookup_request_type("Seal"), 0.0);

  // Simulate OpenTelemetry clearing gauge observations after export: the next
  // periodic tick must re-emit the exact same peaks even with no new requests.
  fake_max_gauge.Clear();
  ASSERT_TRUE(fake_max_gauge.GetTagToValue().empty());
  PlasmaClient::RecordLatencyMetricsToGaugeForTest(fake_max_gauge);
  EXPECT_NEAR(lookup_request_type("Create"), 42.75, 1e-3);
  EXPECT_NEAR(lookup_request_type("Get"), 2.0, 1e-3);

  // When trimming is disabled, periodic reporting emits nothing.
  RayConfig::instance().initialize(R"({"plasma_physical_trim_enabled": false})");
  fake_max_gauge.Clear();
  PlasmaClient::RecordLatencyMetricsToGaugeForTest(fake_max_gauge);
  EXPECT_TRUE(fake_max_gauge.GetTagToValue().empty());

  PlasmaClient::ResetLatencyMetricsForTest();
  RayConfig::instance().initialize(
      prev_enabled ? R"({"plasma_physical_trim_enabled": true})"
                   : R"({"plasma_physical_trim_enabled": false})");
}

}  // namespace plasma
