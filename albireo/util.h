#pragma once
#ifndef _AlBIREO_UTIL_
#define _ALBIREO_UTIL_

#define USE_SHM
#define ENABLE_DEBUG
// #define SHOW_GPU_BLOCKS

#include <set>
#include <list>
#include <deque>
#include <vector>
#include <string>
#include <sstream>
#include <utility>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <pybind11/stl.h>
#include <sys/time.h>

#ifdef USE_SHM
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/containers/map.hpp>
#include <boost/interprocess/containers/string.hpp>
#include <boost/unordered_map.hpp>

namespace bip = boost::interprocess;

typedef bip::allocator<int, bip::managed_shared_memory::segment_manager> allocator_int;
typedef bip::allocator<char, bip::managed_shared_memory::segment_manager> allocator_char;
typedef bip::basic_string<char, std::char_traits<char>, allocator_char> shm_string;
typedef bip::allocator<shm_string, bip::managed_shared_memory::segment_manager> allocator_str;

#define SHM_NAME_BOOST "shm_albireo"
#define SHM_SIZE_BOOST (1024UL * 1024UL * 1024UL)

typedef std::deque<int, allocator_int> deque_int;
typedef std::deque<shm_string, allocator_str> deque_str;
#endif

namespace py = pybind11;

#define ASYNC_WINDOW 4

#ifndef likely
#define likely(x)    __builtin_expect(!!(x), 1)
#endif
#ifndef unlikely
#define unlikely(x)  __builtin_expect(!!(x), 0)
#endif

/**
 * @brief free memory allocated by new, delete the pointer after freeing.
 */
#ifndef albireo_delete_ptr
#define albireo_delete_ptr(ptr)                             \
do {                                                        \
    if (ptr != nullptr) {                                   \
        delete ptr;                                         \
        ptr = nullptr;                                      \
    }                                                       \
} while (0)
#endif
/**
 * @brief free memory allocated by new[] in C++.
 */
#ifndef albireo_delete_arr
#define albireo_delete_arr(ptr)                             \
do {                                                        \
    if (ptr != nullptr) {                                   \
        delete []ptr;                                       \
        ptr = nullptr;                                      \
    }                                                       \
} while (0)
#endif
/**
 * @brief free objects allocated by malloc() in C++.
 */
#ifndef albireo_free_ptr
#define albireo_free_ptr(ptr)                               \
do {                                                        \
    if (ptr != NULL) {                                      \
        free(ptr);                                          \
        ptr = NULL;                                         \
    }                                                       \
} while (0)
#endif

#ifndef albireo_free_deque
#define albireo_free_deque(all_elems_)                      \
do {                                                        \
    for (auto e: all_elems_) {                              \
        albireo_delete_ptr(e);                              \
    }                                                       \
} while(0)
#endif

#ifdef USE_SHM
#ifndef DS_PUSH_BACK
#define DS_PUSH_BACK(shm, q, val)                            \
do {                                                         \
    allocator_char alloc_inst((shm)->get_segment_manager()); \
    q->emplace_back(val.c_str(), alloc_inst);                \
} while(0);
#endif
#endif

#define DEFAULT_LAST_ACCESSED_TIME ((double) (-1.0))
#define INVALID_BLOCK_NUMBER       -1
#define INVALID_INTEGER            -1
#define INVALID_TOKEN_ID           -1
#define INVALID_DOUBLE             ((double) (-1.0))
#define INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET 5

enum class Device {
    GPU = 1,
    CPU = 2,
    UNKNOWN
};
std::string device_to_string(Device device);

enum class EarlyStoppingType {
    TRUE  = 1,
    FALSE = 2,
    NEVER = 3,
    UNKNOWN
};
std::string early_stopping_type_to_string(EarlyStoppingType type);

enum class AllocStatus {
    OK    = 1,
    LATER = 2,
    NEVER = 3,
    UNKNOWN
};
std::string alloc_status_to_string(AllocStatus status);

enum class SequenceStage {
    PREFILL = 1,
    DECODE  = 2,
    UNKNOWN
};
std::string sequence_stage_to_string(SequenceStage stage);

enum class SequenceStatus {
    WAITING                = 0,
    RUNNING                = 1,
    SWAPPED                = 2,
    FINISHED_STOPPED       = 3,
    FINISHED_LENGTH_CAPPED = 4,
    FINISHED_ABORTED       = 5,
    FINISHED_IGNORED       = 6,
    UNKNOWN
};
std::string sequence_status_to_string(SequenceStatus status);

inline std::string is_none(py::object& obj) {
    if (obj.is_none()) {
        return " is None";
    } else {
        return " is not None";
    }
}

inline bool ends_with(const std::string& str, const std::string& suffix) {
    if (suffix.size() > str.size()) return false;
    return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool is_ascii(unsigned char byte) {
    return (byte & 0x80) == 0; 
}

inline bool is_utf8_start(unsigned char byte) {
    return (byte & 0xE0) == 0xC0 ||  
           (byte & 0xF0) == 0xE0 ||  
           (byte & 0xF8) == 0xF0;
}

inline bool is_utf8_continuation(unsigned char byte) {
    return (byte & 0xC0) == 0x80;
}

inline bool is_utf8_replacement_char(const std::string& text) {
    // UTF-8 replacement character: 0xEF, 0xBF, 0xBD
    const char REPLACEMENT_CHAR[] = { static_cast<char>(0xEF), static_cast<char>(0xBF), static_cast<char>(0xBD) };
    
    size_t len = text.length();
    
    // Check if the last three characters are the UTF-8 replacement character
    if (len >= 3 && 
        text[len - 3] == REPLACEMENT_CHAR[0] &&
        text[len - 2] == REPLACEMENT_CHAR[1] &&
        text[len - 1] == REPLACEMENT_CHAR[2]) {
        return true;
    }
    
    return false;
}


#ifdef USE_SHM
/**
 * @brief Create a shared memory object
 * 
 * @param shm_name Name of the shared memory object
 * @return bip::managed_shared_memory 
 */
inline bip::managed_shared_memory shm_create(std::string& shm_name, size_t shm_size, bool remove=false) {
    if (remove)
        bip::shared_memory_object::remove(shm_name.c_str());
    bip::managed_shared_memory shm(bip::open_or_create, shm_name.c_str(), shm_size);
    return shm;
}

inline bip::managed_shared_memory shm_open_only(std::string& shm_name) {
    bip::managed_shared_memory shm(bip::open_only, shm_name.c_str());
    return shm;
}

inline bip::managed_shared_memory shm_open_only(const char* shm_name) {
    bip::managed_shared_memory shm(bip::open_only, shm_name);
    return shm;
}

inline void shm_delete(std::string& shm_name) {
    printf("Freeing shared memory %s ...\n", shm_name.c_str());
    bip::shared_memory_object::remove(shm_name.c_str());
}

inline deque_int* new_deque_int(bip::managed_shared_memory* shm, std::string& name) {
    deque_int* ptr = shm->find_or_construct<deque_int>(name.c_str())(shm->get_segment_manager());
    return ptr;
}

inline void del_deque_int(bip::managed_shared_memory* shm, std::string& name) {
    if (shm->destroy<deque_int>(name.c_str()) == false) {
        printf("Failed to destroy %s from the shared memory\n", name.c_str());
    }
}

inline deque_str* new_deque_str(bip::managed_shared_memory* shm, std::string& name) {
    deque_str* ptr = shm->find_or_construct<deque_str>(name.c_str())(shm->get_segment_manager());
    return ptr;
}

inline void del_deque_str(bip::managed_shared_memory* shm, std::string& name) {
    if (shm->destroy<deque_str>(name.c_str()) == false) {
        printf("Failed to destroy %s from the shared memory\n", name.c_str());
    }
}

inline int* new_int(bip::managed_shared_memory* shm, std::string& name) {
    return shm->find_or_construct<int>(name.c_str())(0);
}

inline void del_int(bip::managed_shared_memory* shm, std::string& name) {
    if (shm->destroy<int>(name.c_str()) == false) {
        printf("Failed to destroy %s from the shared memory\n", name.c_str());
    }
}

inline double* new_double(bip::managed_shared_memory* shm, std::string& name) {
    return shm->find_or_construct<double>(name.c_str())(0.0);
}

inline void del_double(bip::managed_shared_memory* shm, std::string& name) {
    if (shm->destroy<double>(name.c_str()) == false) {
        printf("Failed to destroy %s from the shared memory\n", name.c_str());
    }
}

inline SequenceStage* new_SequenceStage(bip::managed_shared_memory* shm, std::string& name) {
    return shm->find_or_construct<SequenceStage>(name.c_str())(SequenceStage::UNKNOWN);
}

inline void del_SequenceStage(bip::managed_shared_memory* shm, std::string& name) {
    if (shm->destroy<SequenceStage>(name.c_str()) == false) {
        printf("Failed to destroy %s from the shared memory\n", name.c_str());
    }
}

inline SequenceStatus* new_SequenceStatus(bip::managed_shared_memory* shm, std::string& name) {
    return shm->find_or_construct<SequenceStatus>(name.c_str())(SequenceStatus::UNKNOWN);
}

inline void del_SequenceStatus(bip::managed_shared_memory* shm, std::string& name) {
    if (shm->destroy<SequenceStatus>(name.c_str()) == false) {
        printf("Failed to destroy %s from the shared memory\n", name.c_str());
    }
}

inline size_t time_diff(struct timeval& begin, struct timeval& end) {
    return (end.tv_sec * 1000000UL + end.tv_usec) - (begin.tv_sec * 1000000UL + begin.tv_usec);
}

inline double time_curr() {
    struct timeval now;
    gettimeofday(&now, NULL);
    return now.tv_sec + now.tv_usec/1000000.0;
}

#define _BATCH_SIZE_ALIGNMENT 8
inline int get_graph_batch_size(size_t batch_size) {
    if (batch_size <= 2) {
        return batch_size;
    } else if (batch_size <= 4) {
        return 4;
    } else {
        return ((batch_size + _BATCH_SIZE_ALIGNMENT - 1) /
                _BATCH_SIZE_ALIGNMENT * _BATCH_SIZE_ALIGNMENT);
    }
}
// inline double curr_time() {
    
// }

#endif


#endif
