#pragma once
#ifndef _ALBIREO_THREAD_POOL_
#define _ALBIREO_THREAD_POOL_

#include <unistd.h>

#include <list>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <thread>
#include <functional>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <future>
#include <filesystem>

#include "util.h"


/**
 * @brief Get the number of sockets
 * 
 * @return Total number of sockets
 */
int num_socket();

/**
 * @brief Get the CPU core list of the given socket. If socket == -1, get all cores
 * 
 */
std::vector<int> core_list(int socket=-1);

/**
 * @brief Get the number of logical cores
 * 
 * @return Total number of logical cores
 */
int num_cores();

/**
 * @brief Bind a thread to a given CPU core
 * 
 * @param core_id Logical CPU core id; will be ignored if core_id is negative or >= 
 * @return 0 on success
 *        -1 on failure 
 */
int bind_core(int core_id);

/** 
 * ThreadPool class for managing and executing tasks across multiple threads. 
 * 
 */ 
class ThreadPool {
public:
    /**
     * @brief Constructor to initialize the thread pool with a specific number of threads
     *        Optionally, a list of core IDs can be provided for CPU affinity
     * 
     * @param num_threads Number of threads in the pool
     * @param core_ids cores to bind 
     */
    ThreadPool(size_t num_threads, const std::vector<int>& core_ids = {});

    /**
     * @brief bind i-th thread to the core with the ID of core_start+i 
     */
    ThreadPool(size_t num_threads, int core_start, int socket_id=-1);

    ~ThreadPool();

    /**
     * @brief Enqueues a new task into the thread pool
     *        Takes a function with a void* pointer parameter and returns a future
     * 
     * @param task A function with a void* as the parameter and returns void
     * @param arg Argument to the task
     * @return std::future<void> 
     */
    std::future<void> enqueue(std::function<void(void*)> task, void* arg);

    /**
     * @brief Free some threads from the pool
     * 
     * @param reduced Number of threads to be freed
     * @return 0 on success
     *        -1 on faiure
     */
    int shrink(int reduced);

    /**
     * @brief Allocate some new threads and add them to the pool
     * 
     * @param expanded Number of threads to be allocated
     * @return 0 on success
     *        -1 on failure
     */
    int expand(int expanded, const std::vector<int>& core_ids = {});
    int expand(int expanded, int core_start);

private:
    // Daemon function that each thread executes to process tasks from the queue
    void daemon(int id, int core);

    // Vector to hold all worker threads in the pool
    std::vector<std::thread> workers_;

    // Queue to hold tasks, each with a function and a promise for task completion notification
    std::queue<std::pair<std::function<void(void*)>, std::promise<void>>> tasks_;

    // Arguments for tasks
    std::queue<void*> args_;

    // Mutex to synchronize access to the tasks queue
    std::mutex tasks_mutex_;

    // Condition variable to notify threads of new tasks or shutdown signals
    std::condition_variable condition_;

    // Atomic flag to indicate if the thread pool should stop processing tasks
    std::atomic<bool> stop_;
};

class Syncer {
public:
    Syncer() {
        quit_ = false;
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock);
    }

    void notify() {
        std::lock_guard<std::mutex> lock(mtx_);
        cv_.notify_one();
    }

    void stop() {
        notify();
        quit_ = true;
        usleep(1000);
    }

    bool quit() {
        return quit_;
    }

    
private:
    std::mutex mtx_;
    std::condition_variable cv_;
    volatile bool quit_;
};

/************************************************************************************************************/
/********************************************* GLOBAL VARIABLES *********************************************/
extern ThreadPool* managed_tp;
extern Syncer* managed_syncer;
/************************************************************************************************************/

#endif // _ALBIREO_THREAD_POOL_