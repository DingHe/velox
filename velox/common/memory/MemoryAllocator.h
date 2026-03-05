/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_set>

#include <fmt/format.h>
#include <gflags/gflags.h>
#include "velox/common/base/CheckedArithmetic.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/Allocation.h"
#include "velox/common/time/Timer.h"

DECLARE_bool(velox_time_allocations);

namespace facebook::velox::memory {

struct SizeClassStats {
  //// Size of the tracked size class  in pages.
  int32_t size{0};

  /// Cumulative CPU clocks spent inside allocation.
  std::atomic<uint64_t> allocateClocks{0};

  /// Cumulative CPU clocks spent inside free.
  std::atomic<uint64_t> freeClocks{0};

  /// Cumulative count of distinct allocations.
  std::atomic<int64_t> numAllocations{0};

  /// Cumulative count of bytes allocated. This is not size * numAllocations for
  /// large classes where the allocation does not have the exact size of the
  /// size class.
  std::atomic<int64_t> totalBytes{0};

  SizeClassStats() = default;
  SizeClassStats(const SizeClassStats& other) {
    *this = other;
  }

  void operator=(const SizeClassStats& other) {
    size = other.size;
    allocateClocks = static_cast<int64_t>(other.allocateClocks);
    freeClocks = static_cast<int64_t>(other.freeClocks);
    numAllocations = static_cast<int64_t>(other.numAllocations);
    totalBytes = static_cast<int64_t>(other.totalBytes);
  }

  SizeClassStats operator-(const SizeClassStats& other) const {
    SizeClassStats result;
    result.size = size;
    result.allocateClocks = allocateClocks - other.allocateClocks;
    result.allocateClocks = freeClocks - other.freeClocks;
    result.numAllocations = numAllocations - other.numAllocations;
    result.totalBytes = totalBytes - other.totalBytes;
    return result;
  }

  /// Returns the total clocks for this size class.
  uint64_t clocks() const {
    return allocateClocks + freeClocks;
  }
};

struct Stats {
  /// 20 size classes in powers of 2 are tracked, from 4K to 4G. The
  /// allocation is recorded to the class corresponding to the closest
  /// power of 2 >= the allocation size.
  static constexpr int32_t kNumSizes = 20;
  Stats() {
    for (size_t i = 0; i < sizes.size(); ++i) {
      sizes[i].size = 1 << i;
    }
  }

  Stats operator-(const Stats& stats) const;

  template <typename Op>
  void recordAllocate(int64_t bytes, int32_t count, Op op) {
    if (FLAGS_velox_time_allocations) {
      auto index = sizeIndex(bytes);
      velox::ClockTimer timer(sizes[index].allocateClocks);
      op();
      sizes[index].numAllocations += count;
      sizes[index].totalBytes += bytes * count;
    } else {
      op();
    }
  }

  template <typename Op>
  void recordFree(int64_t bytes, Op op) {
    if (FLAGS_velox_time_allocations) {
      auto index = sizeIndex(bytes);
      ClockTimer timer(sizes[index].freeClocks);
      op();
    } else {
      op();
    }
  }

  std::string toString() const;

  /// Returns the size class index for a given size. Here the accounting is in
  /// steps of powers of two. Allocators may have their own size classes or
  /// allocate exact sizes.
  static int32_t sizeIndex(int64_t size) {
    if (size == 0) {
      return 0;
    }
    const auto power = bits::nextPowerOfTwo(size / AllocationTraits::kPageSize);
    return std::min(kNumSizes - 1, 63 - bits::countLeadingZeros(power));
  }

  /// Counters for each size class.
  std::array<SizeClassStats, kNumSizes> sizes;

  /// Cumulative count of pages advised away, if the allocator exposes this.
  int64_t numAdvise{0};
};

class MemoryAllocator;

/// A general cache interface using 'MemoryAllocator' to allocate memory, that
/// is also able to free up memory upon request by shrinking itself.
class Cache {
 public:
  virtual ~Cache() = default;

  /// This method should be implemented so that it tries to
  /// accommodate the passed in 'allocate' by freeing up space from
  /// 'this' if needed. 'numPages' is the number of pages 'allocate
  /// needs to be free for allocate to succeed. This should return
  /// true if 'allocate' succeeds, and false otherwise. 'numPages' can
  /// be less than the planned allocation, even 0 but not
  /// negative. This is possible if 'allocate' brings its own memory
  /// that is exchanged for the new allocation.
  virtual bool makeSpace(
      memory::MachinePageCount numPages,
      std::function<bool(Allocation&)> allocate) = 0;

  /// This method is implemented to shrink the cache space with the specified
  /// 'targetBytes'. The method returns the actually freed cache space in bytes.
  virtual uint64_t shrink(uint64_t targetBytes) = 0;

  virtual MemoryAllocator* allocator() const = 0;
};

/// Sets a thread level failure message describing cache state. Used
/// for example to expose why space could not be freed from
/// cache. This is defined here with the abstract Cache base class
/// and not the cache implementation because allocator cannot depend
/// on cache.
void setCacheFailureMessage(std::string message);

/// Returns and clears a thread local message set with
/// setCacheFailureMessage().
std::string getAndClearCacheFailureMessage();

/// This class provides interface for the actual memory allocations from memory
/// pool. It allocates runs of machine pages from predefined size classes, and
/// supports both contiguous and non-contiguous memory allocations. An
/// non-contiguous allocation that does not match a size class is composed of
/// multiple runs from different size classes. To get 11 pages, one could have a
/// run of 8, one of 2 and one of 1 page. This is intended for all high volume
/// allocations, like caches, IO buffers and hash tables for join/group by.
/// Implementations may use malloc or mmap/madvise. Caches subclass this to
/// provide allocation that is fungible with cached capacity, i.e. a cache can
/// evict data to make space for non-cache memory users. The point is to have
/// all large allocation come from a single source to have dynamic balancing
/// between different users. Proxy subclasses may provide context specific
/// tracking while delegating the allocation to a root allocator.
// 在 Facebook Velox 项目中，MemoryAllocator 是一个底层的核心类。它不直接面向普通的业务算子，而是作为 Memory Pool（内存池） 的底座，负责执行最原始的物理内存分配。
// MemoryAllocator 是一个抽象基类，定义了 Velox 如何从操作系统或预留资源中申请物理内存的接口。其核心作用包括：
// 统一的内存来源：它是所有大额内存分配（如 Cache、IO 缓冲区、Hash 表）的单一入口。通过这种方式，Velox 能在不同的查询和用户之间动态平衡内存。
// 页面级管理：它以“机器页”（Machine Pages）为单位进行管理，支持预定义的尺寸分级（Size Classes）。这有助于减少内存碎片。
// 支持多种分配模式：
// 非连续分配（Non-contiguous）：为了分配大量内存（如 11 页），它可以组合多个不同尺寸的块（如 8+2+1 页）。
// 连续分配（Contiguous）：支持 mmap 方式的大块连续内存申请。
// 缓存集成：它允许注册 Cache 对象。当内存压力大时，分配器可以触发 Cache 淘汰机制来释放空间，实现“可回收内存”与“不可回收内存”的动态互换。
class MemoryAllocator : public std::enable_shared_from_this<MemoryAllocator> {
 public:
  /// Defines the memory allocator kinds.
  // 在 Velox 中，选择哪种 Kind 决定了底层物理内存是如何从操作系统申请并管理的。
  enum class Kind {
    /// The default memory allocator kind which is implemented by
    /// MallocAllocator. It delegates the memory allocations to std::malloc.
    // 实现类：MallocAllocator。
    // 工作原理：它是一个简单的包装器，将内存分配请求委托给底层的标准库函数 std::malloc。
    // 简单直接：依赖系统默认的分配器（如 JEMalloc 或 Glibc malloc）。
    kMalloc,
    /// The memory allocator kind which is implemented by MmapAllocator. It
    /// manages the large chunk of memory allocations on its own by leveraging
    /// mmap and madvise, to optimize the memory fragmentation in the long
    /// running service such as Prestissimo.
    // 实现类：MmapAllocator。
    // 工作原理：它不再依赖 malloc，而是直接通过系统调用 mmap 向内核申请大块的地址空间，并结合 madvise 进行精细化管理。
    // 高性能/低碎片：通过内部实现的 Size Classes（尺寸分级） 管理物理页，能显著降低长生命周期服务（如 Prestissimo）中的内存碎片。
    // 透明回收：利用 madvise(MADV_DONTNEED)，它可以在不释放虚拟地址空间的情况下，将物理内存页归还给操作系统。
    kMmap,
  };
  // 其作用是将 MemoryAllocator::Kind 枚举值转换为易读的字符串。
  // 如果输入是 Kind::kMalloc，返回 "MALLOC"。
  // 如果输入是 Kind::kMmap，返回 "MMAP"。
  static std::string kindString(Kind kind);

  virtual ~MemoryAllocator() = default;
  // 定义了最多支持多少种不同的尺寸分级。
  static constexpr int32_t kMaxSizeClasses = 12;
  // 定义了内存对齐的最小（通常是 max_align_t）和最大值（64 字节，适配缓存行）。
  static constexpr uint16_t kMinAlignment = alignof(max_align_t);
  static constexpr uint16_t kMaxAlignment = 64;

  /// Returns the kind of this memory allocator. For AsyncDataCache, it returns
  /// the kind of the delegated memory allocator underneath.
  // 作用：返回当前分配器的具体类型（kMalloc 或 kMmap）。
  // 特殊逻辑：如果你使用的是 AsyncDataCache（它包装了一个实际的分配器），该方法会透传并返回底层实际负责分配的那个分配器的类型。
  virtual Kind kind() const = 0;

  /// Registers a 'Cache' that is used for freeing up space when this allocator
  /// is under memory pressure. The allocator of registered 'Cache' needs to be
  /// the same as 'this'.
  // 作用：将一个 Cache 对象注册到分配器中。
  // 核心逻辑：当分配器在申请内存发现空间不足（Memory Pressure）时，它会尝试调用已注册 Cache 的释放接口，通过剔除缓存数据来腾出物理页。
  virtual void registerCache(const std::shared_ptr<Cache>& cache) = 0;
  // 作用：定义了内存预留回调的签名。
  // 第一个参数：本次操作涉及的字节数。
  // 第二个参数：isPreAllocation（是否为分配前调用）。
  // 设计初衷：解耦分配器与内存池。分配器只管物理内存，而内存池通过这个回调管账（Accounting）。
  using ReservationCallback = std::function<void(uint64_t, bool)>;

  /// Returns the capacity of the allocator in bytes.
  // 作用：返回该分配器允许管理的最大内存容量（字节）。
  virtual size_t capacity() const = 0;

  /// Allocates one or more runs that add up to at least 'numPages', with the
  /// smallest run being at least 'minSizeClass' pages. 'minSizeClass' must be
  /// <= the size of the largest size class. The new memory is returned in 'out'
  /// and any memory formerly referenced by 'out' is freed. 'reservationCB' is
  /// called with the actual allocation bytes and a flag indicating if it is
  /// called for pre-allocation or post-allocation failure. The flag is true for
  /// pre-allocation call and false for post-allocation failure call. The latter
  /// is to let user have a chance to rollback if needed. As for now, it is only
  /// used by 'MemoryPoolImpl' object to make memory counting reservation in
  /// 'reservationCB' before the actual memory allocation so it needs to release
  /// the reservation if the actual allocation fails halfway. The function
  /// returns true if the allocation succeeded. If it returns false, 'out'
  /// references no memory and any partially allocated memory is freed. The
  /// function might retry allocation failure by making space from 'cache()' if
  /// registered. But sufficient space is not guaranteed.
  ///
  /// NOTE:
  ///  - 'out' is guaranteed to be freed if it's not empty.
  ///  - Allocation is not guaranteed even if collateral 'out' is larger than
  ///    'numPages', because this method is not atomic.
  ///  - Throws if allocation exceeds capacity.
  // 分配总计至少为 numPages 的内存页，这些页面在物理上不一定连续。
  // out (Allocation&)：分配成功后，内存块的元数据（多个 Run）会填充到此对象中。如果 out 原本持有内存，会先被释放。
  // reservationCB：这是一个双向回调。在真正物理分配前，它被调用（flag=true）用于在 MemoryPool 中预扣配额；如果物理分配失败，它会再次被调用（flag=false）用于回滚（Rollback）配额。
  // minSizeClass：限制分配时使用的最小尺寸分级，防止产生过于细碎的内存块。
  bool allocateNonContiguous(
      MachinePageCount numPages,
      Allocation& out,
      ReservationCallback reservationCB = nullptr,
      MachinePageCount minSizeClass = 0);

  /// Frees non-contiguous 'allocation'. 'allocation' is empty on return. The
  /// function returns the actual freed bytes.
  // 释放 Allocation 对象中持有的所有非连续内存页。
  virtual int64_t freeNonContiguous(Allocation& allocation) = 0;

  /// Makes a contiguous mmap of 'numPages' or 'maxPages'. 'maxPages' defaults
  /// to 'numPages'.  Advises away the required number of free pages so as not
  /// to have resident size exceed the capacity if capacity is bounded. Returns
  /// false if sufficient free pages do not exist. 'collateral' and 'allocation'
  /// are freed and unmapped or advised away to provide pages to back the new
  /// 'allocation'. This will always succeed if collateral and allocation
  /// together cover the new size of allocation. 'allocation' is newly mapped
  /// and hence zeroed. The contents of 'allocation' and 'collateral' are freed
  /// in all cases, also if the allocation fails. 'reservationCB' is used in the
  /// same way as allocate does. It may throw and the end state will be
  /// consistent, with no new allocation and 'allocation' and 'collateral'
  /// cleared.
  ///
  /// NOTE: - 'collateral' and passed in 'allocation' are guaranteed
  /// to be freed. If 'maxPages' is non-0, 'maxPages' worth of address space is
  /// mapped but the utilization in the allocator and pool is incremented by
  /// 'numPages'. This allows reserving a large range of addresses for use with
  /// huge pages without declaring the whole range as held by the query. The
  /// reservation will be increased as and if addresses in the range are used.
  /// See growContiguous().
  // 作用：分配一块虚拟地址空间完全连续的内存（通常基于 mmap）。
  // 地址空间预留：如果指定了 maxPages，分配器会映射 maxPages 大小的地址空间，但初始仅标记 numPages 为已使用。这对于需要动态增长（如 Huge Pages）但不希望立即消耗物理内存配额的场景非常有效。
  // 资源置换（Collateral）：允许传入一个 collateral（抵押内存）。分配器会释放 collateral 和旧的 allocation 来腾出空间。如果这两者之和大于请求的大小，分配通常保证成功。
  // 自动清零：新分配的连续内存会被初始化为零。
  bool allocateContiguous(
      MachinePageCount numPages,
      Allocation* collateral,
      ContiguousAllocation& allocation,
      ReservationCallback reservationCB = nullptr,
      MachinePageCount maxPages = 0);

  /// Frees contiguous 'allocation'. 'allocation' is empty on return.
  // 作用：释放连续内存。执行后 allocation 对象会被清空，虚拟地址空间被取消映射或归还系统。
  virtual void freeContiguous(ContiguousAllocation& allocation) = 0;

  /// Increments the reserved part of 'allocation' by
  /// 'increment'. false if would exceed capacity, Throws if size
  /// would exceed maxSize given in allocateContiguous(). Calls reservationCB
  /// before increasing the utilization and returns false with no effect if this
  /// fails. The function might retry allocation failure by making
  /// space from 'cache()' if registered. But sufficient space is not guaranteed
  // 作用：在 allocateContiguous 预留的虚拟地址范围内，增加实际使用的物理内存页数（increment）。
  // 特性：它会先调用 reservationCB 进行记账，只有在配额足够时才真正增加物理内存映射。
  bool growContiguous(
      MachinePageCount increment,
      ContiguousAllocation& allocation,
      ReservationCallback reservationCB = nullptr);

  /// Allocates contiguous 'bytes' and return the first byte. Returns nullptr if
  /// there is no space. The function might retry allocation failure by making
  /// space from 'cache()' if registered. But sufficient space is not
  /// guaranteed.
  ///
  /// NOTE: 'alignment' must be power of two and in range of
  /// [kMinAlignment, kMaxAlignment].
  // 作用：分配指定字节数且满足对齐要求的连续内存。
  // 约束：alignment 必须是 2 的幂，且在 [kMinAlignment, kMaxAlignment] 之间。
  // 失败处理：如果没有足够的空间，返回 nullptr。它也会尝试通过淘汰 Cache 来获取空间。
  void* allocateBytes(uint64_t bytes, uint16_t alignment = kMinAlignment);

  /// Allocates a zero-filled contiguous bytes. Returns nullptr if there is no
  /// space. The function might retry allocation failure by making space from
  /// 'cache()' if registered. But sufficient space is not guaranteed.
  // 作用：分配指定字节的内存，并确保其内容已填充为 0（类似于 calloc）。
  void* allocateZeroFilled(uint64_t bytes);

  /// Frees contiguous memory allocated by allocateBytes, allocateZeroFilled,
  /// reallocateBytes.
  // 作用：释放通过上述字节接口分配的内存。调用者必须提供分配时的准确 size 以便分配器准确扣减统计信息。
  virtual void freeBytes(void* p, uint64_t size) noexcept = 0;

  /// Unmaps the unused memory space to return the backing physical pages back
  /// to the operating system. This only works for MmapAllocator implementation
  /// which manages the physical memory on its own by mmap. The function returns
  /// the number of actual unmapped physical pages.
  // 作用：物理内存归还。
  // 背景：在 MmapAllocator 实现中，释放内存可能只是将页标记为“未使用”，并不会立即还给系统（保留在 numMapped_ 中）。调用此方法会通过 madvise(MADV_DONTNEED) 等手段强制将物理页交还给 OS。
  virtual MachinePageCount unmap(MachinePageCount targetPages) = 0;

  /// Checks internal consistency of allocation data structures. Returns true if
  /// OK.
  // 作用：一致性检查。遍历分配器的内部数据结构（如 Free List、Size Class 链表），确保没有损坏或非法状态。
  virtual bool checkConsistency() const = 0;

  /// Returns the largest class size.
  // 作用：返回当前分配器支持的最大尺寸分级的页数。例如，如果 sizeClassSizes_ 最后一位是 256，则返回 256。
  virtual MachinePageCount largestSizeClass() const {
    return sizeClassSizes_.back();
  }
  // 作用：返回分配器支持的所有尺寸分级的列表。
  virtual const std::vector<MachinePageCount>& sizeClasses() const {
    return sizeClassSizes_;
  }

  /// Returns the total number of used bytes by this allocator
  // 作用：返回该分配器当前已分配出去的总字节数。
  virtual size_t totalUsedBytes() const = 0;
  // 作用：返回当前已分配的页面数量（MachinePageCount）。
  virtual MachinePageCount numAllocated() const = 0;
  // 作用：返回当前已映射的页面总数。
  virtual MachinePageCount numMapped() const = 0;
  // 作用：记录通过 allocateContiguous 分配的、不在标准尺寸分级（Size Classes）管理下的外部映射页数。
  virtual MachinePageCount numExternalMapped() const = 0;
  // 作用：返回 Stats 结构体的快照，包含了分配次数、失败次数等累积统计量。
  virtual Stats stats() const {
    return stats_;
  }
  // 作用：将上述所有度量指标序列化为一个易读的字符串。在分析排查 OOM（内存溢出）的日志中，这是最核心的信息源。
  virtual std::string toString() const = 0;

  /// Invoked to check if 'alignmentBytes' is valid and 'allocateBytes' is
  /// multiple of 'alignmentBytes'. Returns true if check succeeds, false
  /// otherwise
  // 作用：检查对齐请求是否合法。
  // 校验逻辑：

  //alignmentBytes 必须是 2 的幂。

  // alignmentBytes 必须在 kMinAlignment 和 kMaxAlignment 之间。

  // allocateBytes（申请的大小）必须是 alignmentBytes 的整数倍。
  static bool isAlignmentValid(uint64_t allocateBytes, uint16_t alignmentBytes);

  /// Invoked to check if 'alignmentBytes' is valid and 'allocateBytes' is
  /// multiple of 'alignmentBytes'. Semantically the same as isAlignmentValid().
  /// Throws if check fails.
  static void alignmentCheck(uint64_t allocateBytes, uint16_t alignmentBytes);

  /// Causes 'failure' to occur in memory allocation calls. This is a test-only
  /// function for validating error paths which are rare to trigger in unit
  /// test. If 'persistent' is false, then we only inject failure once in the
  /// next call. Otherwise, we keep injecting failures until next
  /// 'testingClearFailureInjection' call.
  // 故障注入类型（InjectedFailure）。这套机制专为压力测试和单元测试设计，允许开发人员在受控环境下模拟极端的内核级错误，从而验证 Velox 系统的健壮性。
  enum class InjectedFailure {
    //作用：默认状态。不注入任何故障，分配器按正常逻辑运行。
    kNone,
    /// Mimic case of not finding anything to advise away.
    ///
    /// NOTE: this only applies for MmapAllocator.
    // 作用：模拟 madvise 系统调用失败。
    kMadvise,
    /// Mimic running out of mmaps for process.
    ///
    /// NOTE: this only applies for MmapAllocator.
    // 作用：模拟进程的 mmap 资源枯竭。
    // 背景：Linux 进程对内存映射（VMA）的数量有限制（由 /proc/sys/vm/max_map_count 定义）。当系统达到这个上限，无法再建立新的映射时，触发此错误。
    kMmap,
    /// Mimic the actual memory allocation failure.
    // 作用：模拟最通用的内存分配失败。
    // 背景：模拟底层的 malloc 返回 NULL 或者 mmap 申请物理空间失败（如 OOM）。这是测试算子（Operator）和内存池如何处理分配异常最常用的注入类型。
    kAllocate,
    /// Mimic the case that exceeds the memory allocator's internal cap limit.
    ///
    /// NOTE: this only applies for MmapAllocator.
    // 作用：模拟超过分配器内部设定的容量限制。
    // 背景：当分配器被配置了硬限制（Capacity），即便系统还有物理内存，但该分配器已达到预设水位线时，触发此错误。
    kCap
  };
  void testingSetFailureInjection(
      InjectedFailure failure,
      bool persistent = false) {
    injectedFailure_ = failure;
    isPersistentFailureInjection_ = persistent;
  }

  void testingClearFailureInjection() {
    injectedFailure_ = InjectedFailure::kNone;
    isPersistentFailureInjection_ = false;
  }

  /// Sets a thread level failure message describing the reason for the last
  /// allocation failure.
  void setAllocatorFailureMessage(std::string message);

  /// Returns extra information after returning false from any of the allocate
  /// functions. The error message is scoped to the most recent call on the
  /// thread. The message is cleared after return.
  std::string getAndClearFailureMessage();

  void getTracingHooks(
      std::function<void()>& init,
      std::function<std::string()>& report,
      std::function<int64_t()> ioVolume = nullptr);

 protected:
  MemoryAllocator(MachinePageCount largestSizeClassPages = 256)
      : sizeClassSizes_(makeSizeClassSizes(largestSizeClassPages)) {}

  static std::vector<MachinePageCount> makeSizeClassSizes(
      MachinePageCount largest);

  /// Represents a mix of blocks of different sizes for covering a single
  /// allocation.
  struct SizeMix {
    // Index into 'sizeClassSizes_'
    std::vector<int32_t> sizeIndices;
    // Number of items of the class of the corresponding element in
    // '"sizeIndices'.
    std::vector<int32_t> sizeCounts;
    // Number of valid elements in 'sizeCounts' and 'sizeIndices'.
    int32_t numSizes{0};
    // Total number of pages.
    int32_t totalPages{0};

    SizeMix() {
      sizeIndices.reserve(kMaxSizeClasses);
      sizeCounts.reserve(kMaxSizeClasses);
    }
  };

  /// The actual memory allocation function implementation without retry
  /// attempts by making space from cache.
  virtual bool allocateContiguousWithoutRetry(
      MachinePageCount numPages,
      Allocation* collateral,
      ContiguousAllocation& allocation,
      MachinePageCount maxPages = 0) = 0;

  virtual bool allocateNonContiguousWithoutRetry(
      const SizeMix& sizeMix,
      Allocation& out) = 0;

  virtual void* allocateBytesWithoutRetry(
      uint64_t bytes,
      uint16_t alignment) = 0;

  virtual void* allocateZeroFilledWithoutRetry(uint64_t bytes);

  virtual bool growContiguousWithoutRetry(
      MachinePageCount increment,
      ContiguousAllocation& allocation) = 0;

  // 'Cache' getter. The cache is only responsible for freeing up memory space
  // by shrinking itself when there is not enough space upon allocating. The
  // free of space is not guaranteed.
  virtual Cache* cache() const = 0;

  // Returns the size class size that corresponds to 'bytes'.
  static MachinePageCount roundUpToSizeClassSize(
      size_t bytes,
      const std::vector<MachinePageCount>& sizes);

  // Returns a mix of standard sizes and allocation counts for covering
  // 'numPages' worth of memory. 'minSizeClass' is the size of the
  // smallest usable size class.
  SizeMix allocationSize(
      MachinePageCount numPages,
      MachinePageCount minSizeClass) const;

  FOLLY_ALWAYS_INLINE bool testingHasInjectedFailure(InjectedFailure failure) {
    if (FOLLY_LIKELY(injectedFailure_ != failure)) {
      return false;
    }
    if (!isPersistentFailureInjection_) {
      injectedFailure_ = InjectedFailure::kNone;
    }
    return true;
  }

  // If 'data' is sufficiently large, enables/disables adaptive  huge pages
  // for the address range.
  void useHugePages(const ContiguousAllocation& data, bool enable);

  // The machine page counts corresponding to different sizes in order
  // of increasing size.
  // 存储预定义的页面分级（如 1, 2, 4, 8... 页）。分配时会优先匹配这些分级。
  const std::vector<MachinePageCount>
      sizeClassSizes_{1, 2, 4, 8, 16, 32, 64, 128, 256};

  // Tracks the number of allocated pages. Allocated pages are the memory
  // pages that are currently being used.
  // 原子计数器，记录当前正在被使用的总页数。
  std::atomic<MachinePageCount> numAllocated_{0};

  // Tracks the number of mapped pages. Mapped pages are the memory pages that
  // meet following requirements:
  // 1. They are obtained from the operating system from mmap calls directly,
  // without going through std::malloc.
  // 2. They are currently being allocated (used) or they were allocated
  // (used) and freed in the past but haven't been returned to the operating
  // system by 'this' (via madvise calls).
  // 记录已从操作系统申请但尚未归还的总页数（包括空闲但未释放的）。
  std::atomic<MachinePageCount> numMapped_{0};

  // Number of pages allocated and explicitly mmap'd by the
  // application via allocateContiguous, outside of
  // 'sizeClasses'. These pages are counted in 'numAllocated_' and
  // 'numMapped_'. Allocation requests are decided against
  // 'numAllocated_' and 'numMapped_'. This counter is informational
  // only.
  // 记录通过 allocateContiguous 显式映射的大块内存页数。
  std::atomic<MachinePageCount> numExternalMapped_{0};

  // Indicates if the failure injection is persistent or transient.
  //
  // NOTE: this is only used for testing purpose.
  // 用于测试的错误注入标记。
  InjectedFailure injectedFailure_{InjectedFailure::kNone};
  bool isPersistentFailureInjection_{false};
  // 存储分配器的统计信息快照。
  Stats stats_;
};

std::ostream& operator<<(std::ostream& out, const MemoryAllocator::Kind& kind);
} // namespace facebook::velox::memory
template <>
struct fmt::formatter<facebook::velox::memory::MemoryAllocator::InjectedFailure>
    : fmt::formatter<int> {
  auto format(
      facebook::velox::memory::MemoryAllocator::InjectedFailure s,
      format_context& ctx) const {
    return formatter<int>::format(static_cast<int>(s), ctx);
  }
};
