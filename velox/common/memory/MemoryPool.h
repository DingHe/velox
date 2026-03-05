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

#include <atomic>
#include <memory>
#include <optional>

#include <fmt/format.h>
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Portability.h"
#include "velox/common/memory/Allocation.h"
#include "velox/common/memory/MemoryAllocator.h"
#include "velox/common/memory/MemoryArbitrator.h"

DECLARE_bool(velox_memory_leak_check_enabled);
DECLARE_bool(velox_memory_pool_capacity_transfer_across_tasks);

namespace facebook::velox::exec {
class ParallelMemoryReclaimer;
}

namespace facebook::velox::memory {
class TestArbitrator;
class MemoryManager;

constexpr int64_t kMaxMemory = std::numeric_limits<int64_t>::max();

template <typename T>
class StlAllocator;

/// This class provides the memory allocation interfaces for a query execution.
/// Each query execution entity creates a dedicated memory pool object. The
/// memory pool objects from a query are organized as a tree with four levels
/// which reflects the query's physical execution plan:
///
/// The top level is a single root pool object (query pool) associated with the
/// query. The query pool is created on the first executed query task and owned
/// by QueryCtx. Note that the query pool is optional as not all the engines
/// using memory pool are creating multiple tasks for the same query in the same
/// process.
///
/// The second level is a number of intermediate pool objects (task pool) with
/// one per each query task. The query pool is the parent of all the task pools
/// of the same query. The task pool is created by the query task and owned by
/// Task.
///
/// The third level is a number of intermediate pool objects (node pool) with
/// one per each query plan node. The task pool is the parent of all the node
/// pools from the task's physical query plan fragment. The node pool is created
/// by the first operator instantiated for the corresponding plan node. It is
/// owned by Task via 'childPools_'.
///
/// The bottom level consists of per-operator pools. These are children of the
/// node pool that corresponds to the plan node from which the operator is
/// created. Operator and node pools are owned by the Task via 'childPools_'.
///
/// The query pool is created from MemoryManager::addRootPool(), it has no
/// parent and is the root node of its corresponding subtree. Each query pool is
/// owned by QueryCtx (such as in Prestissimo), and the memory manager also
/// tracks the current alive query pools in MemoryManager::pools_ through weak
/// pointers.
///
/// Each child pool object holds a shared reference to its parent pool object.
/// The parent object tracks its child pool objects through weak pointers
/// protected by a mutex. The child pool object destruction first removes its
/// weak pointer from its parent through dropChild() and then drops the shared
/// reference on the parent.
///
/// NOTE: for the users that integrate at expression evaluation level, we don't
/// need to build the memory pool hierarchy as described above. Users can either
/// create a single memory pool from MemoryManager::addLeafPool() to share with
/// all the concurrent expression evaluations or create one dedicated memory
/// pool for each expression evaluation if they need per-expression memory quota
/// enforcement.
///
/// In addition to providing memory allocation functions, the memory pool object
/// also provides memory usage accounting.
// 在 Facebook Velox 项目中，MemoryPool 是内存管理系统的核心抽象。
// 它不仅负责内存的分配和释放，还承担了查询执行过程中的内存配额控制、层级记账（Accounting）和内存仲裁（Arbitration）等关键任务。
// MemoryPool 的设计主要为了解决大规模分布式查询引擎在执行过程中的三个核心问题：
// 层级记账 (Hierarchical Accounting)：Velox 将内存池组织成一棵树。根部是 Query Pool，向下依次是 Task Pool、Node Pool，最底层是 Operator Pool。这种结构允许引擎精确统计一个算子、一个任务或整个查询占用的总内存。
// 内存配额与限制 (Quota Enforcement)：通过层级结构，可以在任何层级设置 maxCapacity，防止单个查询或算子耗尽系统资源。
// 内存仲裁与回写 (Arbitration & Reclamation)：当内存不足时，内存管理器可以通过 MemoryPool 接口通知正在运行的算子释放内存（如溢写磁盘 Spilling），从而实现动态的内存资源平衡。

class MemoryPool : public std::enable_shared_from_this<MemoryPool> {
 public:
  // 核心作用是提供一种符合 C++ 标准库（STL）规范的分配器接口，
  // 使得 Velox 的 MemoryPool 能够与标准库容器（如 std::vector、std::map、std::list）无缝集成。
  // 通常情况下，STL 容器默认使用 std::allocator，它直接从系统堆（malloc/free）分配内存。而通过使用 TStlAllocator，容器可以从 Velox 指定的 MemoryPool 中申请内存。
  template <typename T>
  using TStlAllocator = StlAllocator<T>;

  /// Defines the kinds of a memory pool.
  // Velox 通过将内存池分为“管理型”和“执行型”两类，实现了内存记账（Accounting）与实际分配（Allocation）的职责分离。
  enum class Kind {
    /// The leaf memory pool is used for memory allocation. User can allocate
    /// memory from this kind of pool but can't create child pool from it.
    // 实际执行分配的“苦力”。
    kLeaf = 0,
    /// The aggregation memory pool is used to manage the memory pool hierarchy
    /// and aggregate the memory usage from the leaf pools. The user can't
    /// directly allocate memory from this kind of pool but can create child
    /// pools from it.
    // 管理层和“统计员”。
    // 聚合池 / 中间池
    kAggregate = 1,
  };
  // 作用是将枚举类型 Kind 转换为人类可读的字符串。
  // 作用：主要用于日志打印、调试输出（如 toString() 方法）或错误信息提示。
  static std::string kindString(Kind kind);

  /// 'DebugOptions' is used to configure the per memory pool wise debug options
  /// for memory pool when adding root memory pools.
  // 创建**根内存池（Root Memory Pool）**时，配置针对该内存池及其子树的特殊监控行为。
  struct DebugOptions {
    /// Regex for filtering on memory pool name when 'debugEnabled' is true.
    /// This allows us to only track the callsites of memory allocations for
    /// memory pools whose name matches the specified regular expression. Empty
    /// string means no match for all.
    // 内存池名称的正则表达式过滤器。
    // Velox 的内存池系统中可能存在数千个小池（每个算子都有）。如果开启全局调试（如追踪分配调用栈），开销巨大。
    // 通过这个正则，可以只对名称匹配的池（例如包含 "Aggregation" 的池）开启深度追踪（Callsite tracking）。
    std::string debugPoolNameRegex;

    /// Warning threshold in bytes for debug memory pools. When set to a
    /// non-zero value, a warning will be logged once per memory pool when
    /// allocations cause the pool to exceed this threshold. A value of
    /// 0 means no warning threshold is enforced.
    // 内存警报阈值（字节）
    // 这是一个“软限制”警告检查。当该内存池分配的内存超过此设定值时，Velox 会在日志中记录一条警告。
    uint64_t debugPoolWarnThresholdBytes{0};
  };

  struct Options {
    /// Specifies the memory allocation alignment through this memory pool.
    // 指定通过此内存池分配内存时的对齐字节数。
    // 默认值：MemoryAllocator::kMaxAlignment（通常为 64 字节，适配现代 CPU 的缓存行大小）。
    // 意义：合理的对齐可以显著提高 SIMD 指令的执行效率，并减少跨缓存行访问带来的性能损失。
    uint16_t alignment{MemoryAllocator::kMaxAlignment};

    /// Specifies the max memory capacity of this memory pool.
    // 该内存池及其所有子池允许使用的内存最大上限。
    int64_t maxCapacity{kMaxMemory};

    /// If true, tracks the memory usage from the leaf memory pool and aggregate
    /// up to the root memory pool for capacity enforcement. Otherwise there is
    /// no memory usage tracking.
    ///
    /// NOTE: there are some use cases which doesn't need the memory usage
    /// tracking and the capacity enforcement on top of that, but are sensitive
    /// to its cpu cost so we provide an options for user to turn it off. We can
    /// only turn on/off this feature at the root memory pool and automatically
    /// applies to all its child pools, and we don't support to selectively
    /// enable it on a subset of memory pools.
    // 是否开启内存使用量统计。
    // 如果为 true，内存分配会从叶子节点向上递归更新到根节点，以便进行容量限制检查。
    bool trackUsage{true};

    /// If true, tracks the leaf memory pool usage in a thread-safe mode
    /// otherwise not. This only applies for leaf memory pool with memory usage
    /// tracking enabled. We use non-thread safe tracking mode for single
    /// threaded use case.
    ///
    /// NOTE: user can turn on/off the thread-safe mode of each individual leaf
    /// memory pools from the same root memory pool independently.
    // 是否以线程安全模式更新叶子内存池的使用情况。
    bool threadSafe{true};

    /// Terminates the process and generates a core file on an allocation
    /// failure
    // 内存分配失败时是否终止进程并生成 Core Dump 文件。
    // 这是一种激进的调试手段。在生产环境中通常关闭，但在排查难以复现的内存分配崩溃问题时非常有用，可以直接捕获失败现场。
    bool coreOnAllocationFailureEnabled{false};

    /// Provides the customized get preferred size function. If not set, uses
    /// the memory pool's default function.
    // 自定义**“首选分配大小”**的函数。
    // Velox 默认会尝试将请求的大小向上对齐到 JEMalloc 友好的大小（如 8, 12, 16, 24...）。用户可以通过此回调覆盖默认逻辑。
    std::function<size_t(size_t)> getPreferredSize{nullptr};

    /// If non-empty, enables debug mode for the created memory pool.
    // 是否启用调试模式。
    std::optional<DebugOptions> debugOptions{std::nullopt};
  };

  /// Constructs a named memory pool with specified 'name', 'parent' and 'kind'.
  ///
  /// NOTE: we can't create a memory pool with no 'parent' but has 'kind' of
  /// kLeaf.
  MemoryPool(
      const std::string& name, // 池的唯一名称。
      Kind kind, // 指定池的类型（kLeaf 或 kAggregate）。决定了该池是否可以进行物理分配（Leaf）或者是否可以创建子池（Aggregate）
      std::shared_ptr<MemoryPool> parent, // 指向父内存池的智能指针。树状结构：通过这个指针，内存池被串联成一个层级体系。
      const Options& options); // 初始化对齐方式（alignment）、最大容量（maxCapacity）、记账开关（trackUsage）、线程安全开关（threadSafe）等行为特征。

  /// Removes this memory pool's tracking from its parent through dropChild().
  /// Drops the shared reference to its parent.
  virtual ~MemoryPool();

  /// Tree methods used to access and manage the memory hierarchy.

  /// Returns the name of this memory pool.
  // 获取内存池的名称。
  // 返回值：返回构造时指定的字符串引用（如 "task.1.node.2"）。
  virtual const std::string& name() const;

  /// Returns the kind of this memory pool.
  // 获取内存池的类型（kLeaf 或 kAggregate）。
  // 用途：用于在运行时判断该池是否可以分配内存，或者是否可以拥有子池。
  virtual Kind kind() const;

  /// Returns the raw pointer to the parent pool. The root memory pool has
  /// no parent.
  ///
  /// NOTE: users are only safe to access the returned parent pool pointer while
  /// they hold the shared reference on this child memory pool. Otherwise, the
  /// parent memory pool might have been destroyed.
  // 作用：返回指向父内存池的原始指针（Raw Pointer）。
  virtual MemoryPool* parent() const;

  /// Returns the root of this memory pool.
  // 返回整个内存池树的**根节点（Root Pool）**指针。
  // 实现逻辑：通常会递归向上查找，直到发现 parent() == nullptr 的节点。
  virtual MemoryPool* root() const;

  /// Returns the number of child memory pools.
  // 作用：返回当前内存池拥有的直接子池数量。
  // 实现逻辑：返回内部 children_ 映射表的大小。
  virtual uint64_t getChildCount() const;

  /// Returns true if this memory pool tracks memory usage.
  // 判断当前池是否开启了内存使用量追踪
  // 返回值：直接返回成员变量 trackUsage_。
  virtual bool trackUsage() const {
    return trackUsage_;
  }

  /// Returns true if this memory pools is thread safe which only applies for a
  /// leaf memory pool with memory usage tracking enabled.
  // 作用：返回当前内存池在记账（Accounting）时是否是线程安全的。
  // 这主要针对 Leaf 节点。如果一个算子保证只在单线程中运行，可以将此设为 false，从而在增加/减少内存计数时跳过原子操作或锁，追求极致性能。
  virtual bool threadSafe() const {
    return threadSafe_;
  }

  /// Invoked to visit the memory pool's direct children, and calls 'visitor' on
  /// each visited child memory pool. Note that the traversal stops if 'visitor'
  /// returns false.
  // 遍历当前内存池的所有直接子池。
  // 工作机制：接受一个 Lambda 表达式作为 visitor。如果 visitor 返回 false，遍历会立即停止。
  virtual void visitChildren(
      const std::function<bool(MemoryPool*)>& visitor) const;

  /// Invoked to create a named leaf child memory pool.
  ///
  /// NOTE: 'threadSafe' and 'reclaimer' only applies if the leaf memory pool
  /// has enabled memory usage tracking which inherits from its parent.
  // 创建一个名为 name 的叶子内存池。
  // threadSafe：指定该叶子池是否需要线程安全记账。
  // reclaimer：可选的内存回收器，用于在内存不足时触发该池的溢写（Spill）逻辑。
  virtual std::shared_ptr<MemoryPool> addLeafChild(
      const std::string& name,
      bool threadSafe = true,
      std::unique_ptr<MemoryReclaimer> reclaimer = nullptr);

  /// Invoked to create a named aggregate child memory pool.
  ///
  /// NOTE: 'reclaimer' only applies if the aggregate memory pool has enabled
  /// memory usage tracking which inherits from its parent.
  // 创建一个中间层级的聚合内存池。
  // 用途：用于组织更复杂的层级，例如在 Task Pool 下为每个 PlanNode 创建 Node Pool。
  // 特性：新创建的池类型固定为 Kind::kAggregate。
  virtual std::shared_ptr<MemoryPool> addAggregateChild(
      const std::string& name,
      std::unique_ptr<MemoryReclaimer> reclaimer = nullptr);

  /// Allocates a buffer with specified 'size'.
  // 分配指定大小的连续内存块。
  // 对齐：如果未提供 alignment，则使用池默认的对齐方式（通常为 64 字节）。
  virtual void* allocate(
      int64_t size,
      std::optional<uint32_t> alignment = std::nullopt) = 0;

  /// Allocates a zero-filled buffer with capacity that can store 'numEntries'
  /// entries with each size of 'sizeEach'.
  // 作用：分配 numEntries * sizeEach 大小的内存，并将所有字节初始化为 0。
  // 用途：类似于标准 C 中的 calloc，常用于初始化位图（Bitmap）或需要清零的计数器。
  virtual void* allocateZeroFilled(int64_t numEntries, int64_t sizeEach) = 0;

  /// Re-allocates from an existing buffer with 'newSize' and update memory
  /// usage counting accordingly.
  // 作用：调整指针 p 指向的内存大小，从 size 变为 newSize。
  // 记账逻辑：它不仅处理物理内存的重新分配，还会自动向父池汇报 newSize - size 的增量。
  // 注意：如果内存无法原地扩展，它会申请新空间并拷贝数据，随后释放旧空间。
  virtual void* reallocate(void* p, int64_t size, int64_t newSize) = 0;

  /// Frees an allocated buffer.
  // 作用：释放由 allocate 申请的内存。
  // 参数要求：调用者必须准确提供分配时的 size，因为 Velox 的记账系统依赖这个值来精确扣减当前池的使用量。
  virtual void free(void* p, int64_t size) = 0;

  /// Transfer the ownership of memory at 'buffer' for 'size' bytes to the
  /// memory pool 'dest'. Returns true if the transfer succeeds.
  // 作用：将当前内存池分配的某块内存（buffer）的所有权转移给目标池 dest。
  // 意义：这在算子之间传递数据（如 Shuffle）时非常有用。它只改变记账信息（当前池 usedBytes 减少，dest 增加），而不需要物理拷贝数据。默认返回 false（表示不支持），由 MemoryPoolImpl 实现逻辑。
  virtual bool
  transferTo(MemoryPool* /*dest*/, void* /*buffer*/, uint64_t /*size*/) {
    return false;
  }

  /// Allocates one or more runs that add up to at least 'numPages', with the
  /// smallest run being at least 'minSizeClass' pages. 'minSizeClass' must be
  /// <= the size of the largest size class. The new memory is returned in 'out'
  /// on success and any memory formerly referenced by 'out' is freed. The
  /// function throws if allocation fails and 'out' references no memory and any
  /// partially allocated memory is freed. 'out' will always be freed regardless
  /// of success or not.
  // 分配多个物理上不连续的内存序列（Run），总大小至少为 numPages。
  // 参数：out 是一个 Allocation 对象，记录了分配到的所有离散内存块。
  virtual void allocateNonContiguous(
      MachinePageCount numPages,
      Allocation& out,
      MachinePageCount minSizeClass = 0) = 0;

  /// Frees non-contiguous 'allocation'. 'allocation' is empty on return.
  // 释放上述离散分配的页面
  virtual void freeNonContiguous(Allocation& allocation) = 0;

  /// Returns the largest class size used by non-contiguous memory allocation.
  // 返回底层分配器支持的页面分级尺寸（类似于伙伴系统或 JEMalloc 的分级）。
  virtual MachinePageCount largestSizeClass() const = 0;

  /// Returns the list of supported size class sizes used by non-contiguous
  /// memory allocation.
  // 返回底层分配器支持的页面分级尺寸（类似于伙伴系统或 JEMalloc 的分级）。
  virtual const std::vector<MachinePageCount>& sizeClasses() const = 0;

  /// Makes a large contiguous mmap of 'numPages'. The new mapped
  /// pages are returned in 'out' on success. Any formly mapped pages
  /// referenced by 'out' is unmapped in all the cases even if the
  /// allocation fails. If 'maxPages' is not given, this defaults to
  /// 'numPages'. 'maxPages' gives the size of the mmap in
  /// addresses. 'numPages' gives the amount to declare as
  /// used. growContiguous() is used to increase the
  /// reservation up to 'maxPages'. This allows reserving a large
  /// range of addresses for huge pages. The range can be larger than
  /// is likely to be used because usage can be declared as needed but
  /// the number of huge pages  can be set according to an assumption of large
  /// utilization.
  // 通过 mmap 分配一块虚拟地址空间连续的内存。
  // 参数：maxPages 允许先预留一大块地址空间，但初期只实际映射/使用 numPages。
  // 用途：需要大块连续地址的场景，如大型缓冲区的动态增长。
  virtual void allocateContiguous(
      MachinePageCount numPages,
      ContiguousAllocation& out,
      MachinePageCount maxPages = 0) = 0;

  /// Frees contiguous 'allocation'. 'allocation' is empty on return.
  // 取消映射并释放空间。
  virtual void freeContiguous(ContiguousAllocation& allocation) = 0;
  // 在预留的地址空间内增加实际使用的页面数。
  virtual void growContiguous(
      MachinePageCount increment,
      ContiguousAllocation& allocation) = 0;

  /// Rounds up to a power of 2 >= size, or to a size halfway between
  /// two consecutive powers of two, i.e 8, 12, 16, 24, 32, .... This
  /// coincides with JEMalloc size classes.
  // 作用：根据 JEMalloc 的分级策略（8, 12, 16, 24, 32...），将请求的大小向上取整。
  virtual size_t preferredSize(size_t size);

  /// Returns the memory allocation alignment size applied internally by this
  /// memory pool object.  Must be a power of two.
  // 返回当前池强制执行的对齐字节数。
  virtual uint16_t alignment() const {
    return alignment_;
  }

  /// Resource governing methods used to track and limit the memory usage
  /// through this memory pool object.

  /// Returns the max capacity of the root memory pool which is a hard limit of
  /// the memory pool's capacity.
  // 该池的绝对上限（硬限制）。
  virtual int64_t maxCapacity() const {
    return parent_ != nullptr ? parent_->maxCapacity() : maxCapacity_;
  }

  /// Returns the current capacity of the root memory pool. The memory
  /// arbitrator allocates an initial memory capacity for a newly created memory
  /// pool, and continuously adjusts its capacity during the query execution and
  /// ensures it is within 'maxCapacity()' limit. Without memory arbitrator,
  /// 'capacity()' is fixed and set to 'maxCapacity()' on creation.
  // 当前仲裁器分配给该池的可支配额度。在动态环境中，这通常小于 maxCapacity。
  virtual int64_t capacity() const = 0;

  /// Returns the currently used memory in bytes of this memory pool. For
  /// non-leaf memory pool, the function returns the aggregated used memory from
  /// all its child memory pools.
  // 当前实际已使用的字节。
  virtual int64_t usedBytes() const = 0;

  /// Returns the peak memory usage in bytes of this memory pool.
  // 历史最高使用记录。
  virtual int64_t peakBytes() const = 0;

  /// Returns the reserved but not used memory in bytes of this memory pool.
  ///
  /// NOTE: this is always zero for non-leaf memory pool as it only aggregates
  /// the memory reservations from its child memory pools but not
  /// differentiating whether the aggregated reservations have been actually
  /// used in child pools or not.
  // 已预留但尚未真正 allocate 的内存（用于缓冲）。
  virtual int64_t availableReservation() const = 0;

  /// Returns the reserved but not used memory in bytes that can be released by
  /// calling 'release()'. This might be different from 'availableReservation()'
  /// because leaf memory pool makes quantized memory reservation.
  ///
  /// NOTE: For non-leaf memory pool, it returns the aggregated releasable
  /// memory reservations from all its leaf memory pool.
  // 可以被安全释放并交还给系统的预留量。
  virtual int64_t releasableReservation() const = 0;

  /// Returns the reserved memory reservation in bytes including both used and
  /// unused reservations.
  // 已从父池申请到的总额度（包括已用和未用的）。
  virtual int64_t reservedBytes() const = 0;

  /// Checks if it is likely that the reservation on this memory pool can be
  /// incremented by 'size'. Returns false if this seems unlikely. Otherwise
  /// attempts the reservation increment and returns true if succeeded.
  // 关键接口。在进行大分配前先“打招呼”。如果当前额度不够，会尝试向父池或仲裁器申请，失败则返回 false。
  virtual bool maybeReserve(uint64_t size) = 0;

  /// If a minimum reservation has been set with maybeReserve(), resets the
  /// minimum reservation. If the current usage is below the minimum
  /// reservation, decreases reservation and usage down to the rounded actual
  /// usage.
  // 主动收缩预留量，释放多余的额度。
  virtual void release() = 0;

  /// Memory arbitration related interfaces.

  /// Returns the free memory capacity in bytes that haven't been reserved for
  /// use from the root of this memory pool. The memory arbitrator can reclaim
  /// the free bytes from the root memory pool by reducing its memory capacity
  /// without actually freeing the used memory.
  // 池内已申请但完全空闲的额度，可直接被仲裁器收回。
  virtual uint64_t freeBytes() const = 0;

  /// Sets the memory reclaimer for this memory pool.
  ///
  /// NOTE: this shall only be called at most once if the memory pool hasn't set
  /// reclaimer on construction.
  // 关联一个 MemoryReclaimer 对象。该对象知道如何释放实际业务内存（如触发磁盘溢写 Spilling）
  virtual void setReclaimer(std::unique_ptr<MemoryReclaimer> reclaimer) = 0;

  /// Returns the memory reclaimer of this memory pool if not null.
  // 关联一个 MemoryReclaimer 对象。该对象知道如何释放实际业务内存（如触发磁盘溢写 Spilling）
  virtual MemoryReclaimer* reclaimer() const = 0;

  /// Function estimates the number of reclaimable bytes and returns in
  /// 'reclaimableBytes'. If the 'reclaimer' is not set, the function returns
  /// std::nullopt. Otherwise, it will invoke the corresponding method of the
  /// reclaimer.
  // 询问该池：如果你现在需要腾空间，你最多能通过溢写等方式释放多少字节？
  virtual std::optional<uint64_t> reclaimableBytes() const = 0;

  /// Invoked by the memory arbitrator to reclaim memory from this memory pool
  /// with specified reclaim target bytes. If 'targetBytes' is zero, then it
  /// tries to reclaim all the reclaimable memory from the memory pool. It is
  /// noop if the reclaimer is not set, otherwise invoke the reclaimer's
  /// corresponding method. If not zero, 'maxWaitMs' specifies the max time in
  /// milliseconds to wait for reclaim. The memory reclaim might fail if exceeds
  /// the timeout. The function returns the actually freed capacity from the
  /// root of this memory pool.
  // 作用：强制回收内存。仲裁器调用此方法要求池释放 targetBytes 空间。
  virtual uint64_t reclaim(
      uint64_t targetBytes,
      uint64_t maxWaitMs,
      memory::MemoryReclaimer::Stats& stats) = 0;

  /// Invoked by the memory arbitrator to abort a root memory pool. The function
  /// forwards the request to the corresponding query object to abort its
  /// execution through the reclaimer. The function throws if the reclaimer is
  /// not set, otherwise returns a future to wait for the abort processing to
  /// completion. We expect the query object to release its used memory soon
  /// after the abort completes. 'error' should be the cause of the abortion. It
  /// will be propagated to task level for accurate error exposure.
  // 彻底终止该池及其关联的任务。
  // 触发场景：当 reclaim 无法释放足够空间，且系统已无内存可分时，作为最后的手段自杀。
  virtual void abort(const std::exception_ptr& error) = 0;

  /// Returns true if this memory pool has been aborted.
  // 检查当前池是否已经处于终止状态。
  virtual bool aborted() const;

  /// The memory pool's execution stats.
  // Stats 结构体是 MemoryPool 的“仪表盘”，记录了该内存池生命周期内所有关键的度量指标。这些统计数据对于性能调优、资源监控和故障排查（如发现内存泄漏或过度分配）至关重要。
  struct Stats {
    /// The current memory usage.
    // 作用：当前实际已分配并正在使用的内存字节数。
    uint64_t usedBytes{0};
    /// The current reserved memory.
    // 作用：当前已向父池或系统预留的总内存。
    // 关系：通常 $reservedBytes \ge usedBytes$。多出来的部分是缓冲，用于减少频繁向父池申请内存的开销。
    uint64_t reservedBytes{0};
    /// The peak memory usage.
    // 作用：该内存池自创建以来，usedBytes 达到过的历史最大值。
    uint64_t peakBytes{0};
    /// The accumulative memory usage.
    uint64_t cumulativeBytes{0};
    /// The number of memory allocations.
    uint64_t numAllocs{0};
    /// The number of memory frees.
    uint64_t numFrees{0};
    /// The number of memory reservations.
    ///
    /// NOTE: this only counts the explicit memory reservations called by
    /// maybeReserve().
    uint64_t numReserves{0};
    /// The number of memory reservation releases.
    ///
    /// NOTE: this only counts the explicit memory reservation releases called
    /// by release().
    uint64_t numReleases{0};
    /// The number of memory capacity shrinks.
    uint64_t numShrinks{0};
    /// The number of memory reclamation which triggers to actually freeing used
    /// memory.
    uint64_t numReclaims{0};
    /// The number of internal memory reservation collisions caused by
    /// concurrent memory requests.
    uint64_t numCollisions{0};
    /// The number of memory capacity growth attempts through the memory
    /// arbitration.
    ///
    /// NOTE: this only applies for the root memory pool.
    uint64_t numCapacityGrowths{0};

    bool operator==(const Stats& rhs) const;

    std::string toString() const;

    /// Returns true if the current and reserved bytes are zero.
    /// Note that peak or cumulative bytes might be non-zero and we are still
    /// empty at this moment.
    bool empty() const {
      return usedBytes == 0 && reservedBytes == 0;
    }
  };

  /// Returns the stats of this memory pool.
  // 作用：获取当前内存池的完整统计数据快照。
  virtual Stats stats() const = 0;
  // 作用：将内存池的关键状态（如名称、已用空间、容量）格式化为字符串。
  virtual std::string toString(bool detail = false) const = 0;

  /// Invoked to generate a descriptive memory usage summary of the entire tree.
  /// If 'skipEmptyPool' is true, then skip print out the child memory pools
  /// with empty memory usage.
  // 作用：递归生成整个内存池树的使用情况摘要。
  virtual std::string treeMemoryUsage(bool skipEmptyPool = true) const = 0;

  /// Indicates if this is a leaf memory pool or not.
  // 作用：快速判断当前池在树中的角色。
  FOLLY_ALWAYS_INLINE bool isLeaf() const {
    return kind_ == Kind::kLeaf;
  }

  /// Indicates if this is a root memory pool or not.
  // isRoot 检查 parent_ 是否为空。
  FOLLY_ALWAYS_INLINE bool isRoot() const {
    return parent_ == nullptr;
  }

  /// Returns the next higher quantized size for the internal memory reservation
  /// propagation. Small sizes are at MB granularity, larger ones at coarser
  /// granularity.
  // 作用：量化内存大小。
  // 逻辑：将较小的请求向上舍入到 1MB 的倍数，较大的请求舍入到 4MB 或 8MB。
  FOLLY_ALWAYS_INLINE static uint64_t quantizedSize(uint64_t size) {
    if (size < 16 * kMB) {
      return bits::roundUp(size, kMB);
    }
    if (size < 64 * kMB) {
      return bits::roundUp(size, 4 * kMB);
    }
    return bits::roundUp(size, 8 * kMB);
  }

  // Overrides getPreferredSize to allow specializing behavior for this pool.
  // 作用：标记当前线程或池进入/退出仲裁状态。
  void setPreferredSize(std::function<size_t(size_t)> getPreferredSizeFunc);

 protected:
  static constexpr uint64_t kMB = 1 << 20;

  static size_t getPreferredSize(size_t size);

  /// Invoked by the memory arbitrator to enter memory arbitration processing.
  /// It is a noop if 'reclaimer' is not set, otherwise invoke the reclaimer's
  /// corresponding method.
  // 作用：标记当前线程或池进入/退出仲裁状态。
  virtual void enterArbitration() = 0;

  /// Invoked by the memory arbitrator to leave memory arbitration processing.
  /// It is a noop if 'reclaimer' is not set, otherwise invoke the reclaimer's
  /// corresponding method.
  // 作用：标记当前线程或池进入/退出仲裁状态。
  virtual void leaveArbitration() noexcept = 0;

  /// Invoked to free up to the specified amount of free memory by reducing
  /// this memory pool's capacity without actually freeing any used memory. The
  /// function returns the actually freed memory capacity in bytes. If
  /// 'targetBytes' is zero, the function frees all the free memory capacity.
  // 作用：削减容量。仲裁器调用此方法来回收当前池“多占”的但未使用的额度。
  virtual uint64_t shrink(uint64_t targetBytes = 0) = 0;

  /// Invoked to increase the memory pool's capacity by 'growBytes' and commit
  /// the reservation by 'reservationBytes'. The function makes the two updates
  /// atomic. The function returns true if the updates succeed, otherwise false
  /// and neither change will apply.
  ///
  /// NOTE: this should only be called by memory arbitrator when a root memory
  /// pool tries to grow its capacity for a new reservation request which
  /// exceeds its current capacity limit.
  // 作用：原子化增长。同时增加池的 capacity 并提交一部分 reservation。
  virtual bool grow(uint64_t growBytes, uint64_t reservationBytes = 0) = 0;

  /// Invoked by addLeafChild() and addAggregateChild() to create a child memory
  /// pool object. 'parent' is a shared pointer created from this, ie,
  /// shared_from_this().
  // addLeafChild 等公开方法会准备好参数，最后调用 genChild 来实例化具体的 MemoryPoolImpl 对象。
  virtual std::shared_ptr<MemoryPool> genChild(
      std::shared_ptr<MemoryPool> parent,
      const std::string& name,
      Kind kind,
      bool threadSafe,
      const std::function<size_t(size_t)>& getPreferredSize,
      std::unique_ptr<MemoryReclaimer> reclaimer) = 0;
  // 作用：获取导致该池被终止的原始异常信息。
  virtual std::exception_ptr abortError() const;

  /// Invoked only on destruction to remove this memory pool from its parent's
  /// child memory pool tracking.
  // 作用：注销子池。
  virtual void dropChild(const MemoryPool* child);
  // 作用：快速检查当前池是否开启了调试模式。
  virtual inline bool debugEnabled() const {
    return debugOptions_.has_value();
  }
  // name_ (string)：池的唯一名称，便于调试和日志记录（如 op.2.0.0.Aggregation）。
  const std::string name_;
  // kind_ (Kind)：区分池的类型：kLeaf（叶子池，实际分配内存）或 kAggregate（聚合池，仅用于管理子池和统计）。
  const Kind kind_;
  // alignment_ (uint16_t)：内存分配的对齐要求，默认 64 字节。
  const uint16_t alignment_;
  // parent_ (shared_ptr)：指向父池的指针，形成树状结构。
  const std::shared_ptr<MemoryPool> parent_;
  // maxCapacity_ (int64_t)：硬限制上限，该池及其子池的总内存不能超过此值。
  const int64_t maxCapacity_;
  // trackUsage_ (bool)：开关。若关闭，则不进行昂贵的内存统计。
  const bool trackUsage_;
  // threadSafe_ (bool)：是否在多线程环境下保护记账逻辑。
  const bool threadSafe_;
  // debugOptions_：包含正则表达式和阈值，用于特定池的内存分配追踪和报警。
  const std::optional<DebugOptions> debugOptions_;
  const bool coreOnAllocationFailureEnabled_;
  std::function<size_t(size_t)> getPreferredSize_;

  /// Indicates if the memory pool has been aborted by the memory arbitrator or
  /// not.
  ///
  /// NOTE: this flag is only set for a root memory pool if it has memory
  /// reclaimer. We process a query abort request from the root memory pool.
  // aborted_ (atomic<bool>)：标记该池（通常是根池）是否因内存不足或其他原因被终止。
  std::atomic<bool> aborted_{false};
  /// Saves the aborted error exception which is only set if 'aborted_' is true.
  // abortError_：存储导致终止的异常信息。
  std::exception_ptr abortError_{nullptr};
  // poolMutex_：保护子池列表的读写访问。
  mutable folly::SharedMutex poolMutex_;
  // children_：使用 weak_ptr 存储所有子池，避免循环引用导致的内存泄漏。
  std::unordered_map<std::string, std::weak_ptr<MemoryPool>> children_;

  friend class MemoryReclaimer;
  friend class velox::exec::ParallelMemoryReclaimer;
  friend class MemoryManager;
  friend class MemoryArbitrator;
  friend class velox::memory::TestArbitrator;
  friend class MemoryPoolArbitrationSection;
  friend class ArbitrationParticipant;

  VELOX_FRIEND_TEST(MemoryPoolTest, shrinkAndGrowAPIs);
  VELOX_FRIEND_TEST(MemoryPoolTest, grow);
  VELOX_FRIEND_TEST(MemoryPoolTest, growFailures);
  VELOX_FRIEND_TEST(MemoryPoolTest, grownonContiguousAllocateFailures);
};

std::ostream& operator<<(std::ostream& out, MemoryPool::Kind kind);

std::ostream& operator<<(std::ostream& os, const MemoryPool::Stats& stats);



class MemoryPoolImpl : public MemoryPool {
 public:
  /// The callback invoked on the root memory pool destruction. It is set by
  /// memory manager to removes the pool from 'MemoryManager::pools_'.
  using DestructionCallback = std::function<void(MemoryPool*)>;

  MemoryPoolImpl(
      MemoryManager* manager,
      const std::string& name,
      Kind kind,
      std::shared_ptr<MemoryPool> parent,
      std::unique_ptr<MemoryReclaimer> reclaimer,
      const Options& options = Options{});

  ~MemoryPoolImpl() override;

  void* allocate(int64_t size, std::optional<uint32_t> alignment = std::nullopt)
      override;

  void* allocateZeroFilled(int64_t numEntries, int64_t sizeEach) override;

  void* reallocate(void* p, int64_t size, int64_t newSize) override;

  void free(void* p, int64_t size) override;

  bool transferTo(MemoryPool* dest, void* buffer, uint64_t size) override;

  void allocateNonContiguous(
      MachinePageCount numPages,
      Allocation& out,
      MachinePageCount minSizeClass = 0) override;

  void freeNonContiguous(Allocation& allocation) override;

  MachinePageCount largestSizeClass() const override;

  const std::vector<MachinePageCount>& sizeClasses() const override;

  void allocateContiguous(
      MachinePageCount numPages,
      ContiguousAllocation& out,
      MachinePageCount maxPages = 0) override;

  void freeContiguous(ContiguousAllocation& allocation) override;

  void growContiguous(
      MachinePageCount increment,
      ContiguousAllocation& allocation) override;

  int64_t capacity() const override;

  int64_t usedBytes() const override;

  int64_t peakBytes() const override {
    std::lock_guard<std::mutex> l(mutex_);
    return peakBytes_;
  }

  int64_t availableReservation() const override {
    std::lock_guard<std::mutex> l(mutex_);
    return availableReservationLocked();
  }

  int64_t releasableReservation() const override;

  int64_t reservedBytes() const override {
    return reservationBytes_;
  }

  bool maybeReserve(uint64_t size) override;

  void release() override;

  uint64_t freeBytes() const override;

  void setReclaimer(std::unique_ptr<MemoryReclaimer> reclaimer) override;

  MemoryReclaimer* reclaimer() const override;

  std::optional<uint64_t> reclaimableBytes() const override;

  uint64_t reclaim(
      uint64_t targetBytes,
      uint64_t maxWaitMs,
      memory::MemoryReclaimer::Stats& stats) override;

  void abort(const std::exception_ptr& error) override;

  void setDestructionCallback(const DestructionCallback& callback);

  std::string toString(bool detail = false) const override;

  /// Detailed debug pool state printout by traversing the pool structure from
  /// the root memory pool.
  ///
  /// Exceeded memory cap of 5.00MB when requesting 2.00MB
  /// default_root_1 usage 5.00MB peak 5.00MB
  ///     task.test_cursor_1 usage 5.00MB peak 5.00MB
  ///         node.N/A usage 0B peak 0B
  ///             op.N/A.0.0.CallbackSink usage 0B peak 0B
  ///         node.2 usage 4.00MB peak 4.00MB
  ///             op.2.0.0.Aggregation usage 3.77MB peak 3.77MB
  ///         node.1 usage 1.00MB peak 1.00MB
  ///             op.1.0.0.FilterProject usage 12.00KB peak 12.00KB
  ///         node.3 usage 0B peak 0B
  ///             op.3.0.0.OrderBy usage 0B peak 0B
  ///         node.0 usage 0B peak 0B
  ///             op.0.0.0.Values usage 0B peak 0B
  ///
  /// Top 5 leaf memory pool usages:
  ///     op.2.0.0.Aggregation usage 3.77MB peak 3.77MB
  ///     op.1.0.0.FilterProject usage 12.00KB peak 12.00KB
  ///     op.N/A.0.0.CallbackSink usage 0B peak 0B
  ///     op.3.0.0.OrderBy usage 0B peak 0B
  ///     op.0.0.0.Values usage 0B peak 0B
  std::string treeMemoryUsage(bool skipEmptyPool = true) const override;

  Stats stats() const override;

  void testingSetCapacity(int64_t bytes);

  void testingSetReservation(int64_t bytes);

  MemoryManager* testingManager() const {
    return manager_;
  }

  MemoryAllocator* testingAllocator() const {
    return allocator_;
  }

  void testingCheckIfAborted() const {
    checkIfAborted();
  }

  uint64_t testingMinReservationBytes() const {
    return minReservationBytes_;
  }

  /// Structure to store allocation details in debug mode.
  struct AllocationRecord {
    uint64_t size;
    process::StackTrace callStack;
  };

  std::unordered_map<uint64_t, AllocationRecord>& testingDebugAllocRecords() {
    return debugAllocRecords_;
  }

 private:
  void enterArbitration() override;

  void leaveArbitration() noexcept override;

  uint64_t shrink(uint64_t targetBytes = 0) override;

  bool grow(uint64_t growBytes, uint64_t reservationBytes = 0) override;

  FOLLY_ALWAYS_INLINE static MemoryPoolImpl* toImpl(MemoryPool* pool) {
    return static_cast<MemoryPoolImpl*>(pool);
  }

  FOLLY_ALWAYS_INLINE static MemoryPoolImpl* toImpl(
      const std::shared_ptr<MemoryPool>& pool) {
    return static_cast<MemoryPoolImpl*>(pool.get());
  }

  std::shared_ptr<MemoryPool> genChild(
      std::shared_ptr<MemoryPool> parent,
      const std::string& name,
      Kind kind,
      bool threadSafe,
      const std::function<size_t(size_t)>& getPreferredSize,
      std::unique_ptr<MemoryReclaimer> reclaimer) override;

  FOLLY_ALWAYS_INLINE int64_t capacityLocked() const {
    return toImpl(root())->capacity_;
  }

  FOLLY_ALWAYS_INLINE int64_t availableReservationLocked() const {
    return !isLeaf()
        ? 0
        : std::max<int64_t>(0, reservationBytes_ - usedReservationBytes_);
  }

  FOLLY_ALWAYS_INLINE int64_t sizeAlign(int64_t size) const {
    return (size + alignment_ - 1) & ~(alignment_ - 1);
  }

  // Returns a rounded up delta based on adding 'delta' to 'size'. Adding the
  // rounded delta to 'size' will result in 'size' a quantized size, rounded to
  // the MB or 8MB for larger sizes.
  FOLLY_ALWAYS_INLINE static int64_t roundedDelta(int64_t size, int64_t delta) {
    return quantizedSize(size + delta) - size;
  }

  // Reserve memory for a new allocation/reservation with specified 'size'.
  // 'reserveThreadSafe' processes the memory reservation with mutex lock
  // protection to prevent concurrent updates to the same leaf memory pool.
  // 'reserveNonThreadSafe' processes the memory reservation without mutex lock
  // at the leaf memory pool.
  void reserve(uint64_t size, bool reserveOnly = false);

  FOLLY_ALWAYS_INLINE void reserveNonThreadSafe(
      uint64_t size,
      bool reserveOnly = false) {
    VELOX_CHECK(isLeaf());

    int32_t numAttempts{0};
    for (;; ++numAttempts) {
      int64_t increment = reservationSizeLocked(size);
      if (FOLLY_LIKELY(increment == 0)) {
        if (FOLLY_UNLIKELY(reserveOnly)) {
          minReservationBytes_ = tsanAtomicValue(reservationBytes_);
        } else {
          usedReservationBytes_ += size;
          cumulativeBytes_ += size;
          maybeUpdatePeakBytesLocked(usedReservationBytes_);
        }
        sanityCheckLocked();
        break;
      }
      incrementReservationNonThreadSafe(this, increment);
    }

    // NOTE: in case of concurrent reserve requests to the same root memory pool
    // from the other leaf memory pools, we might have to retry
    // incrementReservation(). This should happen rarely in production
    // as the leaf tracker does quantized memory reservation so that we don't
    // expect high concurrency at the root memory pool.
    if (FOLLY_UNLIKELY(numAttempts > 1)) {
      numCollisions_ += numAttempts - 1;
    }
  }

  void reserveThreadSafe(uint64_t size, bool reserveOnly = false);

  // Increments the reservation and checks against limits at root memory pool.
  // Provokes root memory pool to grow capacity through arbitrator if exceeds
  // capacity. Should be called without holding 'mutex_'. This function throws
  // if max capacity is exceeded or arbitration fails.
  void incrementReservationThreadSafe(MemoryPool* requestor, uint64_t size);

  FOLLY_ALWAYS_INLINE void incrementReservationNonThreadSafe(
      MemoryPool* requestor,
      uint64_t size) {
    VELOX_CHECK_NOT_NULL(parent_);
    VELOX_CHECK(isLeaf());
    toImpl(parent_)->incrementReservationThreadSafe(requestor, size);
    reservationBytes_ += size;
  }

  // Returns the needed reservation size. If there is sufficient unused memory
  // reservation, this function returns zero.
  FOLLY_ALWAYS_INLINE int64_t reservationSizeLocked(int64_t size) {
    const int64_t neededSize =
        size - (reservationBytes_ - usedReservationBytes_);
    if (neededSize <= 0) {
      return 0;
    }
    return roundedDelta(reservationBytes_, neededSize);
  }

  FOLLY_ALWAYS_INLINE void maybeUpdatePeakBytesLocked(int64_t newPeak) {
    peakBytes_ = std::max<int64_t>(peakBytes_, newPeak);
  }

  // Tries to increment the reservation 'size' if it is within the limit and
  // returns true, otherwise the function returns false.
  bool maybeIncrementReservation(uint64_t size);

  void incrementReservationLocked(uint64_t bytes);

  // Release memory reservation for an allocation free or memory release with
  // specified 'size'. If 'releaseOnly' is true, then we only release the unused
  // reservation if 'minReservationBytes_' is set. 'releaseThreadSafe' processes
  // the memory reservation release with mutex lock protection at the leaf
  // memory pool while 'reserveThreadSafe' doesn't.
  void release(uint64_t bytes, bool releaseOnly = false);

  void releaseThreadSafe(uint64_t size, bool releaseOnly);

  // Invoked to grow capacity of the root memory pool from the memory
  // arbitrator. 'requestor' is the leaf memory pool that triggers the memory
  // capacity growth. 'size' is the memory capacity growth in bytes.
  void growCapacity(MemoryPool* requestor, uint64_t size);

  FOLLY_ALWAYS_INLINE void releaseNonThreadSafe(
      uint64_t size,
      bool releaseOnly) {
    VELOX_CHECK(isLeaf());
    VELOX_DCHECK_NOT_NULL(parent_);

    int64_t newQuantized;
    if (FOLLY_UNLIKELY(releaseOnly)) {
      VELOX_DCHECK_EQ(size, 0);
      if (minReservationBytes_ == 0) {
        return;
      }
      newQuantized = quantizedSize(usedReservationBytes_);
      minReservationBytes_ = 0;
    } else {
      usedReservationBytes_ -= size;
      const int64_t newCap =
          std::max(minReservationBytes_, usedReservationBytes_);
      newQuantized = quantizedSize(newCap);
    }

    const int64_t freeable = reservationBytes_ - newQuantized;
    if (FOLLY_UNLIKELY(freeable > 0)) {
      reservationBytes_ = newQuantized;
      sanityCheckLocked();
      toImpl(parent_)->decrementReservation(freeable);
    }
  }

  // Decrements the reservation in 'this' and parents.
  void decrementReservation(uint64_t size) noexcept;

  FOLLY_ALWAYS_INLINE void sanityCheckLocked() const {
    if (FOLLY_UNLIKELY(
            (reservationBytes_ < usedReservationBytes_) ||
            (reservationBytes_ < minReservationBytes_) ||
            (usedReservationBytes_ < 0))) {
      VELOX_FAIL("Bad memory usage track state: {}", toStringLocked());
    }
  }

  void setAbortError(const std::exception_ptr& error);

  // Check if this memory pool has been aborted. If already aborted, we rethrow
  // the preserved abort error to prevent this pool from triggering additional
  // memory arbitration. The associated query should also abort soon.
  void checkIfAborted() const;

  Stats statsLocked() const;

  FOLLY_ALWAYS_INLINE std::string toStringLocked() const {
    std::stringstream out;
    out << "Memory Pool[" << name_ << " " << kindString(kind_) << " root["
        << root()->name() << "] parent["
        << (isRoot() ? "null" : parent_->name()) << "] "
        << MemoryAllocator::kindString(allocator_->kind())
        << (trackUsage_ ? " track-usage" : " no-usage-track")
        << (threadSafe_ ? " thread-safe" : " non-thread-safe") << "]<";
    if (maxCapacity() != kMaxMemory) {
      out << "max capacity " << succinctBytes(maxCapacity()) << " ";
    } else {
      out << "unlimited max capacity ";
    }
    if (capacityLocked() != kMaxMemory) {
      out << "capacity " << succinctBytes(capacityLocked()) << " ";
    } else {
      out << "unlimited capacity ";
    }
    out << "used " << succinctBytes(usedBytes()) << " available "
        << succinctBytes(availableReservationLocked());
    out << " reservation [used " << succinctBytes(usedReservationBytes_)
        << ", reserved " << succinctBytes(reservationBytes_) << ", min "
        << succinctBytes(minReservationBytes_);
    out << "] counters [allocs " << numAllocs_ << ", frees " << numFrees_
        << ", reserves " << numReserves_ << ", releases " << numReleases_
        << ", collisions " << numCollisions_ << "])";
    out << ">";
    return out.str();
  }

  // Recording on every allocation is very expensive and normally will result
  // in CPU saturation. Modify this method while debugging to limit the number
  // of times that the allocations are recorded. 'isAlloc' will be true at
  // allocation sites, false at free sites. A good example of this filter would
  // be based on the 'name_' of the MemoryPool.
  bool needRecordDbg(bool isAlloc);

  // Invoked to record the call stack of a buffer allocation if debug mode of
  // this memory pool is enabled.
  void recordAllocDbg(const void* addr, uint64_t size);

  // Invoked to record the call stack of a non-contiguous allocation if debug
  // mode of this memory pool is enabled.
  void recordAllocDbg(const Allocation& allocation);

  // Invoked to record the call stack of a contiguous allocation if debug mode
  // of this memory pool is enabled.
  void recordAllocDbg(const ContiguousAllocation& allocation);

  // Invoked to free the call stack of a buffer allocation if debug mode of this
  // memory pool is enabled.
  void recordFreeDbg(const void* addr, uint64_t size);

  // Invoked to free the call stack of a non-contiguous allocation if debug mode
  // of this memory pool is enabled.
  void recordFreeDbg(const Allocation& allocation);

  // Invoked to free the call stack of a contiguous allocation if debug mode
  // of this memory pool is enabled.
  void recordFreeDbg(const ContiguousAllocation& allocation);

  // Accounts for ContiguousAllocation size change in growContiguous().
  void recordGrowDbg(const void* addr, uint64_t newSize);

  // Invoked by memory pool destructor to detect the sources of leaked memory
  // allocations from the call sites which are still recorded in
  // 'debugAllocRecords_'. If there is no memory leaks, 'debugAllocRecords_'
  // should be empty as all the memory allocations should have been freed on
  // memory pool destruction. We only check this if debug mode of this memory
  // pool is enabled.
  void leakCheckDbg();

  // Holds formatted string of dumped allocation records for a leaf memory pool,
  // along with the total pool size in bytes.
  struct MemoryPoolDump {
    std::string dumpedRecords;
    int64_t bytes;
  };

  // Recursively collects 'MemoryPoolDump' records for this memory pool and
  // all its descendants in the tree. Called during memory capacity-exceeded
  // exceptions to extend the error message with additional debug information.
  void treeAllocationRecordsDbg(std::vector<MemoryPoolDump>& poolDumps) const;

  // Wraps the message of a memory capacity exceeded exception with debug
  // allocation records from all memory pools in the subtree. This function is
  // called from the root memory pool.
  std::exception_ptr wrapExceptionDbg(
      const VeloxRuntimeError& veloxError) const;

  // Dump the recorded call sites of the memory allocations in
  // 'debugAllocRecords_' to the string.
  std::string dumpRecordsDbgLocked() const;

  std::string dumpRecordsDbg() const {
    std::lock_guard<std::mutex> l(debugAllocMutex_);
    return dumpRecordsDbgLocked();
  }

  void handleAllocationFailure(const std::string& failureMessage);

  MemoryManager* const manager_;
  MemoryAllocator* const allocator_;
  MemoryArbitrator* const arbitrator_;

  // Serializes updates on 'reservationBytes_', 'usedReservationBytes_'
  // and 'minReservationBytes_' to make reservation decision on a consistent
  // read/write of those counters. incrementReservation()/decrementReservation()
  // work based on atomic 'reservationBytes_' without mutex as children updating
  // the same parent do not have to be serialized.
  mutable std::mutex mutex_;

  DestructionCallback destructionCb_;

  // Used by memory arbitration to reclaim memory from the associated query
  // object if not null. For example, a memory pool can reclaim the used memory
  // from a spillable operator through disk spilling. If null, we can't reclaim
  // memory from this memory pool.
  std::unique_ptr<MemoryReclaimer> reclaimer_;

  // The memory cap in bytes to enforce.
  tsan_atomic<int64_t> capacity_;

  // The number of reservation bytes.
  tsan_atomic<int64_t> reservationBytes_{0};

  // The number of used reservation bytes which is maintained at the leaf
  // tracker and protected by mutex for consistent memory reservation/release
  // decisions.
  tsan_atomic<int64_t> usedReservationBytes_{0};

  // Minimum amount of reserved memory in bytes to hold until explicit
  // release().
  tsan_atomic<int64_t> minReservationBytes_{0};

  tsan_atomic<int64_t> peakBytes_{0};
  tsan_atomic<int64_t> cumulativeBytes_{0};

  // Stats counters.
  // The number of memory allocations.
  std::atomic_uint64_t numAllocs_{0};

  // The number of memory frees.
  std::atomic_uint64_t numFrees_{0};

  // The number of external memory reservations made through maybeReserve().
  std::atomic_uint64_t numReserves_{0};

  // The number of external memory releases made through release().
  std::atomic_uint64_t numReleases_{0};

  // The number of internal memory reservation collisions caused by concurrent
  // memory reservation requests.
  std::atomic_uint64_t numCollisions_{0};

  // The number of memory capacity growth attempts through the memory
  // arbitration.
  //
  // NOTE: this only applies for root memory pool.
  std::atomic_uint64_t numCapacityGrowths_{0};

  // Mutex for 'debugAllocRecords_'.
  mutable std::mutex debugAllocMutex_;

  // Map from address to 'AllocationRecord'.
  std::unordered_map<uint64_t, AllocationRecord> debugAllocRecords_;

  // Flag to track if warning threshold has been exceeded once for this pool.
  bool debugWarnThresholdExceeded_{false};
};

/// An Allocator backed by a memory pool for STL containers.
// 这是对 StlAllocator 类的详细解析。这个类是 MemoryPool 与 C++ 标准模板库（STL）之间的桥梁，它允许 std::vector、std::map 等标准容器直接在 Velox 的内存池中申请内存。
// StlAllocator 实现了 C++ Allocator 规范（Allocator Requirements）。它的存在是为了让 STL 容器具备 Velox 的内存管理特性：
// 资源受控：容器的内存增长受 MemoryPool 的配额限制。
// 统一记账：容器占用的内存会反映在 MemoryPool 的 usedBytes 统计中。
// 异常处理：当内存不足时，由 MemoryPool 抛出 Velox 风格的错误，而不是标准的 std::bad_alloc。
template <typename T>
class StlAllocator {
 public:
  typedef T value_type;
  // 持有一个指向具体内存池的指针。
  MemoryPool* pool;

  /* implicit */ StlAllocator(MemoryPool& pool) : pool{&pool} {}

  explicit StlAllocator(MemoryPool* pool) : pool{pool} {
    VELOX_CHECK_NOT_NULL(pool);
  }

  template <typename U>
  /* implicit */ StlAllocator(const StlAllocator<U>& a) : pool{a.pool} {}
  // 分配可容纳 n 个 T 类型元素的空间。
  T* allocate(size_t n) {
    return static_cast<T*>(pool->allocate(checkedMultiply(n, sizeof(T))));
  }
  // 释放由指针 p 指向的 n 个元素的空间。
  void deallocate(T* p, size_t n) {
    pool->free(p, checkedMultiply(n, sizeof(T)));
  }
  // 判断两个分配器是否等价。
  template <typename T1>
  bool operator==(const StlAllocator<T1>& rhs) const {
    if constexpr (std::is_same_v<T, T1>) {
      return this->pool == rhs.pool;
    }
    return false;
  }
};
} // namespace facebook::velox::memory

template <>
struct fmt::formatter<facebook::velox::memory::MemoryPool::Kind>
    : formatter<std::string> {
  auto format(facebook::velox::memory::MemoryPool::Kind s, format_context& ctx)
      const {
    return formatter<std::string>::format(
        facebook::velox::memory::MemoryPool::kindString(s), ctx);
  }
};
