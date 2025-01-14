#ifndef _ALBIREO_BLOCK_MANAGER_
#define _ALBIREO_BLOKC_MANAGER_

#pragma once

#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <functional>
#include <pybind11/stl.h>

#include "sequence.h"

namespace py = pybind11;


/**
 * @brief Represents the state of a block in the KV cache.
 * 
 */
struct PhysicalTokenBlock {
public:
    PhysicalTokenBlock(
        Device device           = Device::GPU, 
        int block_number        = INVALID_BLOCK_NUMBER, 
        int block_size          = INVALID_INTEGER, 
        int block_hash          = INVALID_INTEGER, 
        int num_hashed_tokens   = INVALID_INTEGER
    ) {
        this->device            = device;
        this->block_number      = block_number;
        this->block_size        = block_size;
        this->block_hash        = block_hash;
        this->num_hashed_tokens = num_hashed_tokens;
        this->ref_count         = 0;
	    this->last_accessed     = DEFAULT_LAST_ACCESSED_TIME;
        this->computed          = false;
    }

    std::string to_string() {
        std::stringstream ss;
        ss << "PhysicalTokenBlock on " << device_to_string(this->device)
           << ": No.="                 << this->block_number
           << ", Size="                << this->block_size
           << ", Hash="                << this->block_hash
           << ", HashedTokens="        << this->num_hashed_tokens
           << ", Ref="                 << this->ref_count
           << ", LastAccessed="        << this->last_accessed
           << ", Computed="            << (this->computed ? "Yes" : "No");
        return ss.str();
    }

public:
    bool computed; 
    Device device;
    int block_number;
    int block_size;
    int block_hash;
    int num_hashed_tokens;
    int ref_count;
    double last_accessed;
};



/**
 * @brief Holds a list of blocks with caching of their associated block_ids
 * 
 */
class BlockTable {
public:
    BlockTable() { }

    BlockTable(const BlockTable& other) {
        for (auto& block: other.blocks_) 
            this->append(block);
    }

    BlockTable& operator=(const BlockTable& other) {
        for (auto& block: other.blocks_) 
            this->append(block);
        return *this;
    }

    BlockTable(std::deque<PhysicalTokenBlock*>& blocks) {
        for (auto& block : blocks) 
            this->append(block);
    }

    inline void append(PhysicalTokenBlock* block) {
        this->blocks_.push_back(block);
        this->block_ids_.push_back(block->block_number);
    }

    inline PhysicalTokenBlock* getitem(int block_id) {
        if (block_id >= 0)
            return this->blocks_[block_id];
        else
            return this->blocks_[this->len()+block_id];
    }

    inline void setitem(int id, PhysicalTokenBlock* block) {
        if (id >= 0) {
            this->blocks_[id] = block;
            this->block_ids_[id] = block->block_number;
        } else {
            this->blocks_[this->len()+id] = block;
            this->block_ids_[this->len()+id] = block->block_number;
        }
    }

    void setitem(const py::slice& ids, std::deque<PhysicalTokenBlock*>& blocks) {
        py::object start = ids.attr("start");
        py::object stop  = ids.attr("stop");
        py::object step  = ids.attr("step");

        int start_block_id = start.is_none() ? 0 : start.cast<int>();
        int stop_block_id  = stop.is_none()  ? this->len() : stop.cast<int>();
        int step_block_id  = step.is_none()  ? 1 : step.cast<int>();

        int iter = 0;
        for (int block_id = start_block_id; 
            (step_block_id > 0) ? (block_id < stop_block_id) : (block_id > stop_block_id); 
            block_id += step_block_id
        ) {
            this->setitem(block_id, blocks[iter++]);
        }
    }

    inline void reset() {
        this->blocks_.clear();
        this->block_ids_.clear();
    }

    inline int len() { 
        return (int) (this->blocks_.size()); 
    }

    inline BlockTable* copy() { 
        return new BlockTable(this->blocks_); 
    }

    inline std::deque<PhysicalTokenBlock*>& list() { 
        return this->blocks_; 
    }

    inline std::deque<int>& ids() { 
        return this->block_ids_; 
    }

    std::string to_string() {
        std::stringstream ss;
        ss << "BlockTable with " << this->blocks_.size() << " blocks" << std::endl;
        for (int i = 0; i < ((int) this->blocks_.size()); i++) 
            ss << "  ID=" << this->block_ids_[i] << ": " << this->blocks_[i]->to_string() << std::endl;
        return ss.str();
    }

public:
    std::deque<PhysicalTokenBlock*> blocks_;
    std::deque<int> block_ids_;
};


/**
 * +-----------------------------------------------------------------------------------+
 * |                                Block Allocator                                    |
 * | +---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+ |
 * | |===|===|===|===|===|===|===|===|===|   |   |   |   |   |   |   |   |   |   |   | |
 * | +---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+ |
 * | |                                   |<--------------- free blocks ------------->| |
 * | |<---------------------------- total blocks ----------------------------------->| |
 * +-----------------------------------------------------------------------------------+
 */
class BlockAllocatorBase {
public: 
    BlockAllocatorBase(Device device, int block_size, int num_blocks) {}
    virtual ~BlockAllocatorBase() {}

    /**
     * @brief Allocate a cache block
     * 
     * @param block_hash Associate a hash value to the block
     * @param num_hashed_tokens Number of tokens in the block to calculate the hash
     * @return PhysicalTokenBlock* 
     */
    virtual PhysicalTokenBlock* allocate(int block_hash = 0, int num_hashed_tokens = 0) = 0;
    virtual int get_num_free_blocks()  = 0;
    virtual int get_num_total_blocks() = 0;
    /**
     * @brief Release a block to the block pool
     * 
     * @param block 
     */
    virtual void free(PhysicalTokenBlock* block) = 0;
    /**
     * @brief Update the hash for the given block
     * 
     * @param block_hash 
     * @param block 
     */
    virtual void update_hash(int block_hash, PhysicalTokenBlock* block) {}
    /**
     * @brief Whether contains a block
     * 
     * @param block_hash 
     * @return true 
     * @return false 
     */
    virtual bool contains_block(int block_hash) {
        return false;
    }
    virtual double get_prefix_cache_hit_rate() {
        return -1.0;
    }
};



/**
 * Manages free physical token blocks for a device.
 * 
 * The allocator maintains a list of free blocks and allocates a block when
 * requested. When a block is freed, its reference count is decremented. If
 * the reference count becomes zero, the block is added back to the free list.
 */
class UncachedBlockAllocator : public BlockAllocatorBase {
public:
    UncachedBlockAllocator(Device device, int block_size, int num_blocks) : 
        BlockAllocatorBase(device, block_size, num_blocks
    ) {
        this->device_     = device;
        this->block_size_ = block_size;
        this->num_blocks_ = num_blocks;

        for (int i = 0; i < num_blocks; i++) {
            auto block = new PhysicalTokenBlock(device, i, block_size, -1, 0);
            this->free_blocks_.push_back(block);
            this->all_blocks_.push_back(block);
        }
    }

    ~UncachedBlockAllocator() {
#ifdef ENABLE_DEBUG
        printf("Freeing %s Allocator ...\n", device_to_string(this->device_).c_str());
        if (all_blocks_.size() != free_blocks_.size()) {
            printf("%lu blocks are allocated, but only %lu are released\n", all_blocks_.size(), free_blocks_.size());
        }
#endif
        for (auto it = this->all_blocks_.begin(); it != this->all_blocks_.end(); it++) {
            if (*it != nullptr) {
                delete *it;
            }
        } 
    }

    virtual PhysicalTokenBlock* allocate(int block_hash = 0, int num_hashed_tokens = 0) override {
        // if (unlikely(this->free_blocks_.size() == 0)) {
        //     throw std::runtime_error("No block is available\n");
        // }
        auto block = this->free_blocks_.front();
        this->free_blocks_.pop_front();
        block->ref_count = 1;
        block->computed = false;
        return block;
    }

    virtual void free(PhysicalTokenBlock* block) override {
        block->ref_count--;
        if (block->ref_count == 0) {
            this->free_blocks_.push_back(block);
        }
    }

    virtual int get_num_free_blocks() override {
        return this->free_blocks_.size();
    }

    virtual int get_num_total_blocks() override {
        return this->num_blocks_;
    }

private:
    int block_size_;
    int num_blocks_;
    Device device_;
    std::deque<PhysicalTokenBlock*> free_blocks_;
    std::deque<PhysicalTokenBlock*> all_blocks_;
};



struct BlockBudget {
public:
    int num_blocks_;
    int num_free_;
    int* ref_counter_;

public:
    BlockBudget(int num_blocks) {
        this->num_blocks_ = num_blocks;
        this->num_free_   = num_blocks;
        this->ref_counter_  = new int[num_blocks];
    }

    ~BlockBudget() {
        albireo_delete_arr(this->ref_counter_);
    }

    void reset() {
        this->num_free_ = this->num_blocks_;
        memset(this->ref_counter_, 0, sizeof(int) * this->num_blocks_);
    }

    void free(int num = 1) {
        this->num_free_ += num;
    }

    void free(PhysicalTokenBlock* block) {
        if (this->ref_counter_[block->block_number] > 0) {
            this->ref_counter_[block->block_number]--;
            if (this->ref_counter_[block->block_number] == 0) {
                this->num_free_++;
            }
        } else {
            throw std::runtime_error("Cannot free block, reference counter is 0");
        }
    }

    void free(BlockTable* table) {
        auto& ids = table->block_ids_;
        for (auto id: ids) {
            if (this->ref_counter_[id] > 0) {
                this->ref_counter_[id]--;
                if (this->ref_counter_[id] == 0) {
                    this->num_free_++;
                }
            } else {
                throw std::runtime_error("Cannot free block");
            }
        }
    }

    void allocate(int num) {
        this->num_free_ -= num;
    }

    void allocate(PhysicalTokenBlock* block) {
        if (this->ref_counter_[block->block_number] == 0) {
            this->num_free_--;
        }
        this->ref_counter_[block->block_number]++;
    }

    void allocate(BlockTable* table) {
        auto& ids = table->block_ids_;
        for (auto id: ids) {
            if (this->ref_counter_[id] == 0) {
                this->num_free_--;
            }
            this->ref_counter_[id]++;
        }
    }

    int get_num_free_blocks() {
        return this->num_free_;
    }

    int get_num_total_blocks() {
        return this->num_blocks_;
    }
};


class BlockTableAllocator {
public:
    BlockTableAllocator(int num = 1024, int reserved=512) {
        this->reserved_ = (size_t) reserved;
        for (int i = 0; i < num + reserved; i++) {
            auto table = new BlockTable();
            free_tables_.push_back(table);
            all_tables_.push_back(table);
        }
    }

    ~BlockTableAllocator() {
#ifdef ENABLE_DEBUG
        printf("Freeing BlockTables ...\n");
        if (all_tables_.size() != free_tables_.size()) {
            printf("%lu block tables are allocated, but only %lu are released\n", all_tables_.size(), free_tables_.size());
        }
#endif
        for (auto it = all_tables_.begin(); it != all_tables_.end(); it++) {
            if (*it != nullptr) {
                delete *it;
            }
        }
    }

    BlockTable* alloc() {
        BlockTable* ret = nullptr;
        if (free_tables_.size() > this->reserved_) {
            ret = free_tables_.front();
            free_tables_.pop_front();
            ret->reset();
        } else {
            ret = new BlockTable();
            all_tables_.push_back(ret);
        }
        return ret;
    }

    void free(BlockTable* table) {
        free_tables_.push_back(table);
    }

private:
    size_t reserved_;
    std::deque<BlockTable*> free_tables_;
    std::deque<BlockTable*> all_tables_;
};


/**
 * Manages the mapping between logical and physical token blocks.
 */
class BlockSpaceManagerV1 {
public:
    BlockSpaceManagerV1(
        int block_size, 
        int num_gpu_blocks, 
        int num_cpu_blocks, 
        double watermark     = 0.01, 
        int sliding_window   = 0, 
        bool enable_cacheing = false
    );

    ~BlockSpaceManagerV1();

    /**
     * @brief Are there enough blocks to schedule a Sequence in the WAITING state into the GPU?
     * 
     * @param sg A Sequence Group containing only one prompt
     * @return AllocStatus 
     *         OK: Idle blocks can meet scheduling requirements
     *         LATER: After some blocks of the Sequence Group are evicted later, the scheduling requirements can be met
     *         NEVER: Demand exceeds GPU capacity limit
     */
    AllocStatus can_allocate(SequenceGroup* sg);
    /**
     * @brief Is it possible to reschedule a Sequence Group in SWAP state to the GPU?
     * 
     * @param sg A preempted sequence group
     * @param num_lookahead_slots ignored, used in multi-step scheduling, which is not supported in albireo.
     *         OK: Idle blocks can meet scheduling requirements
     *         LATER: After some blocks of the Sequence Group are evicted later, the scheduling requirements can be met
     *         NEVER: Demand exceeds GPU capacity limit
     */
    AllocStatus can_swap_in(SequenceGroup* sg, int num_lookahead_slots = 0);
    bool can_append_slots(SequenceGroup* sg, int num_running_tokens, int num_lookahead_slots = 0);
    bool can_swap_out(SequenceGroup* sg);

    PhysicalTokenBlock* _maybe_promote_last_block(Sequence* seq, PhysicalTokenBlock* last_block);
    PhysicalTokenBlock* _allocate_last_physical_block(Sequence* seq);
    /**
     * @brief Allocate a new block for the given sequence if its last block is full
     */
    std::pair<int, int> append_slots(Sequence* seq, int num_lookahead_slots = 0);

    /**
     * @brief Allocate block table and block for a given sequence group
     * 
     * @param sg A new request or preempted request
     */
    void allocate(SequenceGroup* sg);
    /**
     * @brief Fork parent sequence's block table
     * 
     * @param parent_seq 
     * @param child_seq 
     */
    void fork(Sequence* parent_seq, Sequence* child_seq);

    std::deque<int>& get_block_table(Sequence* seq);
    std::deque<int>  get_cross_block_table(SequenceGroup* sg);
    void _get_physical_blocks(SequenceGroup* sg, std::deque<PhysicalTokenBlock*>& blocks);

    BlockTable* _swap_block_table(BlockTable* block_table, 
        BlockAllocatorBase* src_allocator, 
        BlockAllocatorBase* dst_allocator, 
        std::unordered_map<PhysicalTokenBlock*, PhysicalTokenBlock*>& mapping);

    std::deque<std::pair<int, int>> swap_in(SequenceGroup* sg);
    std::deque<std::pair<int, int>> swap_out(SequenceGroup* sg);

    void mark_blocks_as_computed(SequenceGroup* sg, int token_chunk_size);
    void _free_block_table(BlockTable* block_table);
    void free(Sequence* seq);
    void reset();
    void access_all_blocks_in_seq(Sequence* seq, double access_time);
    void compute_full_blocks_in_seq(Sequence* seq, int token_chunk_size);
    std::vector<int> get_all_computed_blocks(Sequence* seq);

    inline int _get_seq_num_required_blocks(Sequence* seq) {
        return seq == nullptr ? 0 : seq->_n_blocks();
    }
    inline void free_cross(SequenceGroup* sg) {
        // TODO
    }
    inline int get_num_free_gpu_blocks() {
        return this->gpu_allocator_->get_num_free_blocks();
    }
    inline int get_num_free_cpu_blocks() {
        return this->cpu_allocator_->get_num_free_blocks();
    }
    inline std::vector<int> get_common_computed_block_ids(std::deque<Sequence*>& seqs) {
        return std::vector<int>();
    }
    inline double get_prefix_cache_hit_rate(Device device) {
        return 0.0;
    }

#ifdef SHOW_GPU_BLOCKS
public:
    int over_provided;
#endif
private:
    bool enable_caching_;
    int block_sliding_window_;
    int block_size_;
    int num_total_gpu_blocks_;
    int num_total_cpu_blocks_;
    int watermark_blocks_;

    // BlockBudget* gpu_budget_;
    BlockAllocatorBase* gpu_allocator_;
    BlockAllocatorBase* cpu_allocator_;
    BlockTableAllocator table_allocator_;
    std::unordered_map<int, BlockTable*> block_tables_;
    std::unordered_map<std::string, BlockTable*> cross_block_tables_;
};


#endif
