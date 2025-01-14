#include <bits/types/struct_sched_param.h>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <cmath>
#include <deque>
#include <exception>
#include <unordered_map>
#include <functional>
#include <pybind11/stl.h>

#include "sequence.h"
#include "block_manager.h"


BlockSpaceManagerV1::BlockSpaceManagerV1(
    int block_size, 
    int num_gpu_blocks, 
    int num_cpu_blocks, 
    double watermark, 
    int sliding_window, 
    bool enable_cacheing
) {
    printf("Initializing BlockSpaceManagerV1 ...\n");
    this->block_size_           = block_size;
    this->num_total_gpu_blocks_ = num_gpu_blocks;
    this->num_total_cpu_blocks_ = num_cpu_blocks;

    if (enable_cacheing == true and sliding_window > 0) {
        throw std::runtime_error("Cannot enable cacheing and set sliding window");
    }
    this->block_sliding_window_ = 0;
    if (sliding_window > 0) {
        this->block_sliding_window_ = std::ceil(sliding_window / block_size);
    }
    this->enable_caching_   = enable_cacheing;
    this->watermark_blocks_ = int(watermark * this->num_total_gpu_blocks_);

    if (this->enable_caching_ == true) {
        // TODO
    } else {
        // this->gpu_budget_    = new BlockBudget(num_total_gpu_blocks_);
        this->gpu_allocator_ = new UncachedBlockAllocator(Device::GPU, block_size, num_total_gpu_blocks_);
        this->cpu_allocator_ = new UncachedBlockAllocator(Device::CPU, block_size, num_total_cpu_blocks_);
    }
}

BlockSpaceManagerV1::~BlockSpaceManagerV1() {
    printf("Freeing BlockSpaceManagerV1 ...\n");
    // albireo_delete_ptr(gpu_budget_);
    albireo_delete_ptr(gpu_allocator_);
    albireo_delete_ptr(cpu_allocator_);
}

AllocStatus BlockSpaceManagerV1::can_allocate(SequenceGroup* sg) {
    // TODO: check_no_caching_or_swa_for_blockmgr_encdec(sg);
    int self_num_required_blocks  = this->_get_seq_num_required_blocks(sg->get_seqs(SequenceStatus::WAITING).front());
    int cross_num_required_blocks = 0; // TODO
    int num_required_blocks       = self_num_required_blocks + cross_num_required_blocks;
    if (this->block_sliding_window_ > 0) {
        // TODO
    }
    int num_free_gpu_blocks = this->gpu_allocator_->get_num_free_blocks();
    // printf("SG %s: required=%d freed=%d\n", sg->request_id.c_str(), num_required_blocks,  num_free_gpu_blocks);
    // int num_free_gpu_blocks = this->gpu_budget_->get_num_free_blocks();
    if (this->num_total_gpu_blocks_ - num_required_blocks < this->watermark_blocks_) {
        return AllocStatus::NEVER;
    }
    if (num_free_gpu_blocks - num_required_blocks > this->watermark_blocks_) {
        return AllocStatus::OK;
    } else {
        return AllocStatus::LATER;
    }
}

void BlockSpaceManagerV1::allocate(SequenceGroup* sg) {
    bool is_encoder_decoder = sg->is_encoder_decoder();
    // TODO: check_no_caching_or_swa_for_blockmgr_encdec(sg)
    auto wait_seqs = sg->get_seqs(SequenceStatus::WAITING);
    auto seq = wait_seqs.front();
    // auto bt = this->_allocate_sequence(seq, sg->num_seqs(), is_encoder_decoder);
    int num_prompt_blocks = this->_get_seq_num_required_blocks(seq);
    int ref_count = sg->num_seqs();
    BlockTable* bt = table_allocator_.alloc();
    // BlockTable* bt = new BlockTable();
// #ifdef ENABLE_DEBUG
//     int num_free_gpu_blocks = this->gpu_allocator_->get_num_free_blocks();
//     printf(
//         "SG %s: len=%d, len_=%d, requires [%d/%d] blocks\n", 
//         sg->request_id.c_str(), seq->data->get_len(), seq->data->get_scheduled(), num_prompt_blocks, num_free_gpu_blocks
//     );
// #endif
    for (int i = 0; i < num_prompt_blocks; i++) {
        PhysicalTokenBlock* block = nullptr;
        if (this->block_sliding_window_ > 0) {
            // TODO
        } else if (is_encoder_decoder == false && this->enable_caching_ == true) {
            // TODO
        } else {
            block = this->gpu_allocator_->allocate();
            block->ref_count = ref_count;
        }
        bt->append(block);
    }

    if (wait_seqs.size() == 1) {
        this->block_tables_[seq->seq_id] = bt;
    } else {
        for (auto s : wait_seqs) {
            if (s->seq_id != seq->seq_id) {
                this->block_tables_[s->seq_id] = bt->copy();
            } else {
                this->block_tables_[s->seq_id] = bt;
            }
        }
    }

    if (is_encoder_decoder) {
        // TODO
    }
}

// void BlockSpaceManagerV1::reserve(SequenceGroup* sg, bool is_prompt) {
//     bool is_encoder_decoder = sg->is_encoder_decoder();
//     // TODO: check_no_caching_or_swa_for_blockmgr_encdec(sg)

//     if (is_prompt) {
//         auto wait_seqs = sg->get_seqs(SequenceStatus::WAITING);
//         auto seq = wait_seqs.front();
//         int num_prompt_blocks = this->_get_seq_num_required_blocks(seq);
//         this->gpu_budget->allocate(num_prompt_blocks);
//     } else {
//         auto running_seqs = sg->get_seqs(SequenceStatus::RUNNING);
//         for (auto& seq: running_seqs) {
//             auto bt = this->block_tables_[seq->seq_id];
//             this->gpu_budget_->allocate(bt);
//         }
//     }
// }

// void BlockSpaceManagerV1::release(SequenceGroup* sg, bool is_prompt) {
//     bool is_encoder_decoder = sg->is_encoder_decoder();
//     // TODO: check_no_caching_or_swa_for_blockmgr_encdec(sg)

//     if (is_prompt) {
//         auto wait_seqs = sg->get_seqs(SequenceStatus::WAITING);
//         auto seq = wait_seqs.front();
//         int num_prompt_blocks = this->_get_seq_num_required_blocks(seq);
//         this->gpu_budget->free(num_prompt_blocks);
//     } else {
//         auto running_seqs = sg->get_seqs(SequenceStatus::RUNNING);
//         for (auto& seq: running_seqs) {
//             auto bt = this->block_tables_[seq->seq_id];
//             this->gpu_budget_->free(bt);
//         }
//     }
// }

bool BlockSpaceManagerV1::can_append_slots(SequenceGroup* sg, int num_running_tokens, int num_lookahead_slots) {
    // return this->gpu_allocator_->get_num_free_blocks() >= sg->num_seqs(SequenceStatus::RUNNING);
    // return this->gpu_budget_->get_num_free_blocks() >= sg->num_seqs(SequenceStatus::RUNNING);
    int required = 0;
    for (auto& seq: sg->get_seqs(SequenceStatus::RUNNING)) {
        int n_blocks = (seq->data->get_scheduled() + num_running_tokens + seq->block_size - 1) / seq->block_size;
        auto& bt = this->block_tables_[seq->seq_id];
        // printf(
        //     "* Seq %d [%d:%d]: bt_len=%lu n_blocks=%d len=%d avail=%d running_tokens=%d scheduled=%d\n", 
        //     seq->seq_id, seq->data->round_preparation, seq->data->round_scheduling,
        //     bt->len(), n_blocks, seq->_get_len(), this->gpu_allocator_->get_num_free_blocks(), 
        //     num_running_tokens, seq->data->get_scheduled()
        // );
        if (bt->len() < n_blocks) {
            required++;
        }
    }
    return this->gpu_allocator_->get_num_free_blocks() >= required;
}

PhysicalTokenBlock* BlockSpaceManagerV1::_maybe_promote_last_block(Sequence* seq, PhysicalTokenBlock* last_block) {
    int len = seq->data->get_len();
    if (len > 0 && (len % seq->block_size == 0)) { // The last block is full
        // TODO: enable cache
        this->gpu_allocator_->update_hash(0, last_block);
        return last_block;
    } else {
        return last_block;
    }
}

PhysicalTokenBlock* BlockSpaceManagerV1::_allocate_last_physical_block(Sequence* seq) {
    if (this->enable_caching_ == false) {
        return this->gpu_allocator_->allocate();
    }
    // TODO : enable cache
    return nullptr;
}

std::pair<int, int> BlockSpaceManagerV1::append_slots(Sequence* seq, int num_lookahead_slots) {
    int n_blocks = seq->_n_blocks();
    auto& bt = this->block_tables_[seq->seq_id];
    // printf(
    //     "  Seq %d [%d:%d]: bt_len=%lu n_blocks=%d len=%d avail=%d scheduled=%d\n", 
    //     seq->seq_id,  seq->data->round_preparation, seq->data->round_scheduling, 
    //     bt->len(), n_blocks, seq->_get_len(), this->gpu_allocator_->get_num_free_blocks(), seq->data->get_scheduled()
    // );
    if (bt->len() < n_blocks) {
#ifdef SHOW_GPU_BLOCKS
        if (seq->get_len() % seq->block_size != 0) {
            over_provided++;
        }
#endif
        if (this->block_sliding_window_ > 0 && bt->len() > this->block_sliding_window_) {
            // TODO: reuse a block
        } else {
            auto new_block = this->_allocate_last_physical_block(seq);
            bt->append(new_block);
            return std::pair<int, int>(-1, -1);
        }
    }

    auto last_block = bt->getitem(bt->len()-1);
    if (last_block->ref_count == 1) {
        if (this->enable_caching_) {
            // TODO: reuse a block
        }
        return std::pair<int, int>(-1, -1);
    } else {
        auto new_block = this->_allocate_last_physical_block(seq);
        bt->setitem(bt->len()-1, new_block);
        this->gpu_allocator_->free(last_block);
        return std::make_pair(last_block->block_number, new_block->block_number);
    }
}

// void BlockSpaceManagerV1::reserve(SequenceGroup* sg, int num_lookahead_slots) {
//     sg->init_multi_step(num_lookahead_slots+1);
//     auto seqs = sg->get_seqs(SequenceStatus::RUNNING);
//     for (auto& seq: seqs) {
//         int n_blocks = seq->_n_blocks();
//         auto& bt = this->block_tables_[seq->seq_id];
//         if (bt->len() < n_blocks) {
//             if (this->block_sliding_window_ > 0 && bt->len() > this->block_sliding_window_) {
//                 // reuse a block
//             } else {
//                 this->gpu_budget_->allocate();
//                 return;
//             }
//         }
//     }
//     if (sg->use_beam_search) {
//         this->gpu_budget_->allocate(sg->best_of - seqs.size());
//     }
// }

void BlockSpaceManagerV1::fork(Sequence* parent_seq, Sequence* child_seq) {
    if (this->block_tables_.find(parent_seq->seq_id) == this->block_tables_.end()) {
        return;
    }
    auto src_bt = this->block_tables_[parent_seq->seq_id];
    this->block_tables_[child_seq->seq_id] = src_bt->copy();
    for (int i = 0; i < src_bt->len(); i++) {
        auto block = src_bt->getitem(i);
        block->ref_count++;
    }
}

void BlockSpaceManagerV1::_get_physical_blocks(SequenceGroup* sg, std::deque<PhysicalTokenBlock*>& blocks) {
    for (auto& seq: sg->get_seqs()) {
        if (seq->is_finished()) {
            continue;
        }
        auto bt = this->block_tables_[seq->seq_id];
        blocks.insert(blocks.end(), bt->blocks_.begin(), bt->blocks_.end());
    }
    if (sg->is_encoder_decoder()) {
        // TODO
    }
}

AllocStatus BlockSpaceManagerV1::can_swap_in(SequenceGroup* sg, int num_lookahead_slots) {
    std::deque<PhysicalTokenBlock*> blocks;
    this->_get_physical_blocks(sg, blocks);
    int num_swapped_seqs = sg->num_seqs(SequenceStatus::SWAPPED);
    if (sg->is_encoder_decoder()) {
        // TODO
    }
    int num_free_blocks = this->gpu_allocator_->get_num_free_blocks();
    int num_required_blocks = blocks.size() + num_swapped_seqs;
    if (this->gpu_allocator_->get_num_total_blocks() < num_required_blocks) {
        return AllocStatus::NEVER;
    } else if (num_free_blocks - num_required_blocks >= this->watermark_blocks_) {
        return AllocStatus::OK;
    } 
    return AllocStatus::LATER;
}

bool BlockSpaceManagerV1::can_swap_out(SequenceGroup* sg) {
    std::deque<PhysicalTokenBlock*> blocks;
    this->_get_physical_blocks(sg, blocks);
    return ((int) blocks.size()) <= this->cpu_allocator_->get_num_free_blocks();
}

BlockTable* BlockSpaceManagerV1::_swap_block_table(
    BlockTable* block_table, 
    BlockAllocatorBase* src_allocator, 
    BlockAllocatorBase* dst_allocator, 
    std::unordered_map<PhysicalTokenBlock*, PhysicalTokenBlock*>& mapping
) {
    auto new_block_table = table_allocator_.alloc();
    // auto new_block_table = new BlockTable();
    for (int i = 0; i < block_table->len(); i++) {
        PhysicalTokenBlock* to_block = nullptr;
        auto from_block = block_table->getitem(i);
        if (mapping.find(from_block) != mapping.end()) {
            to_block = mapping[from_block];
            to_block->ref_count++;
        } else {
            to_block = dst_allocator->allocate();
            mapping[from_block] = to_block;
        }
        new_block_table->append(to_block);
        src_allocator->free(from_block);
    }
    return new_block_table; 
}

std::deque<std::pair<int, int>> BlockSpaceManagerV1::swap_in(SequenceGroup* sg) {
    std::deque<std::pair<int, int>> ret;
    std::unordered_map<PhysicalTokenBlock*, PhysicalTokenBlock*> mapping;
    for (auto seq : sg->get_seqs(SequenceStatus::SWAPPED)) {
        this->block_tables_[seq->seq_id] = 
            this->_swap_block_table(this->block_tables_[seq->seq_id], this->cpu_allocator_, this->gpu_allocator_, mapping);
    }
    if (sg->is_encoder_decoder()) {
        // TODO
    }
    for (auto it = mapping.begin(); it != mapping.end(); it++) {
        ret.push_back(std::make_pair(it->first->block_number, it->second->block_number));
    }
    return ret;
}

std::deque<std::pair<int, int>> BlockSpaceManagerV1::swap_out(SequenceGroup* sg) {
    std::deque<std::pair<int, int>> ret;
    std::unordered_map<PhysicalTokenBlock*, PhysicalTokenBlock*> mapping;
    for (auto seq : sg->get_seqs(SequenceStatus::RUNNING)) {
        this->block_tables_[seq->seq_id] = 
            this->_swap_block_table(this->block_tables_[seq->seq_id], this->gpu_allocator_, this->cpu_allocator_, mapping);
    }
    if (sg->is_encoder_decoder()) {
        // TODO
    }
    for (auto it = mapping.begin(); it != mapping.end(); it++) {
        ret.push_back(std::make_pair(it->first->block_number, it->second->block_number));
    }
    return ret;
}

void BlockSpaceManagerV1::_free_block_table(BlockTable* block_table) {
    // TODO: sliding window
    for (int i = 0; i < block_table->len(); i++) {
        auto block = block_table->getitem(i);
        if (block->device == Device::GPU) {
            this->gpu_allocator_->free(block);
        } else {
            this->cpu_allocator_->free(block);
        }
    }
    table_allocator_.free(block_table);
}

void BlockSpaceManagerV1::free(Sequence* seq) {
    auto it = this->block_tables_.find(seq->seq_id);
    if (it == this->block_tables_.end()) {
        // Already freed or haven't been scheduled yet.
        return;
    }
    this->_free_block_table(it->second);
    this->block_tables_.erase(it);
}

void BlockSpaceManagerV1::reset() {
    for (auto it = this->block_tables_.begin(); it != this->block_tables_.end(); it++) {
        this->_free_block_table(it->second);
    }
    this->block_tables_.clear();

    // TODO: reset cross_block_tables_
}

std::deque<int>& BlockSpaceManagerV1::get_block_table(Sequence* seq) {
    return this->block_tables_[seq->seq_id]->ids();
}

std::deque<int> BlockSpaceManagerV1::get_cross_block_table(SequenceGroup* sg) {
    return std::deque<int>();
}

void BlockSpaceManagerV1::access_all_blocks_in_seq(Sequence* seq, double access_time) {
    // TODO
    return;
}

void BlockSpaceManagerV1::compute_full_blocks_in_seq(Sequence* seq, int token_chunk_size) {
    // TODO
    return;
}

std::vector<int> BlockSpaceManagerV1::get_all_computed_blocks(Sequence* seq) {
    // TODO
    return std::vector<int>();
}

void BlockSpaceManagerV1::mark_blocks_as_computed(SequenceGroup* sg, int token_chunk_size) {
    // TODO
    return;
}
