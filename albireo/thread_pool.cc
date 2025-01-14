#include <stdio.h>
#include <iostream>

#include "thread_pool.h"

int num_socket() {
    int socket_count = 0;
    const std::string path = "/sys/devices/system/node/";

    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_directory() && entry.path().filename().string().find("node") == 0) {
            ++socket_count;
        }
    }

    return socket_count;
}

std::vector<int> core_list(int socket) {
    std::vector<int> core_ids;

    int sockets = num_socket();
    if (socket >= 0 && socket < sockets) {
        std::string path = "/sys/devices/system/node/node" + std::to_string(socket) + "/cpulist";
        std::ifstream file(path);

        if (!file.is_open()) {
            return core_ids;
        }

        std::string line;
        if (std::getline(file, line)) {
            std::istringstream ss(line);
            std::string token;

            while (std::getline(ss, token, ',')) {
                size_t dash_pos = token.find('-');
                if (dash_pos != std::string::npos) {
                    int start = std::stoi(token.substr(0, dash_pos));
                    int end = std::stoi(token.substr(dash_pos + 1));
                    for (int cpu = start; cpu <= end; ++cpu) {
                        core_ids.push_back(cpu);
                    }
                } else {
                    core_ids.push_back(std::stoi(token));
                }
            }
        }

        file.close();
    } else {
        int cores = num_cores();
        for (int i = 0; i < cores; i++) {
            core_ids.push_back(i);
        }
    }
    return core_ids;
}

int num_cores() {
    int ret = (int) sysconf(_SC_NPROCESSORS_ONLN);
    
    // Unable to determine the number of cores
    if (ret <= 1) {
        ret = 1;
    }

    return ret;
}

int bind_core(int core_id) {
    if (core_id < 0 || core_id >= num_cores()) {
        return -1;
    }

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);

    pthread_t current_thread = pthread_self();

    int result = pthread_setaffinity_np(current_thread, sizeof(cpu_set_t), &cpuset);
    return result;
}



ThreadPool::ThreadPool(size_t num_threads, const std::vector<int>& core_ids): stop_(false) {
    printf("Initializing ThreadPool ...\n");
    for (size_t i = 0; i < num_threads; i++) {
        int core_id = -1;
        if (i < core_ids.size()) {
            core_id = core_ids[i];
        }
        printf("    Bind thread %lu to core %d\n", i, core_id);
        this->workers_.emplace_back(&ThreadPool::daemon, this, (int) i, core_id);
    }
}

ThreadPool::ThreadPool(size_t num_threads, int core_start, int socket_id): stop_(false) {
    printf("Initializing ThreadPool ...\n");
    auto core_ids = core_list(socket_id);
    for (size_t i = 0; i < num_threads; i++) {
        int core_id = -1;
        int idx = core_start+i;
        if (idx >= 0 && idx < (int) core_ids.size()) {
            core_id = core_ids[idx];
        } 
        printf("    Bind thread %lu to core %d\n", i, core_id);
        this->workers_.emplace_back(&ThreadPool::daemon, this, (int) i, core_id);
    }
}

ThreadPool::~ThreadPool() {
    printf("Freeing ThreadPool ...\n");
    this->stop_.store(true);
    // Wake up all threads to allow them to finish
    this->condition_.notify_all();  
    for (auto& worker: this->workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

std::future<void> ThreadPool::enqueue(std::function<void(void*)> task, void* arg) {
    // Create a promise for task completion
    std::promise<void> promise;  
    std::future<void> future = promise.get_future(); 

    {
        std::lock_guard<std::mutex> lock(this->tasks_mutex_);
        this->tasks_.push({std::move(task), std::move(promise)});
        this->args_.push(arg);
    }
    this->condition_.notify_one();

    return future;
}

void ThreadPool::daemon(int id, int core) {
    int ret = bind_core(core);
    if (ret != 0) {
        printf("Failed to bind thread %d to core %d\n", id, core);
    }
    while (!this->stop_.load()) {
        std::pair<std::function<void(void*)>, std::promise<void>> task_pair;
        void* arg = nullptr;
        {
            std::unique_lock<std::mutex> lock(this->tasks_mutex_);
            this->condition_.wait(lock, [this] { 
                return !this->tasks_.empty() || this->stop_.load(); 
            });

            if (this->stop_.load() && this->tasks_.empty()) {
                return;
            }

            task_pair = std::move(this->tasks_.front());
            arg = this->args_.front();
            this->tasks_.pop();
            this->args_.pop();
        }

        task_pair.first(arg);
        // Mark the task as complete by setting the promise
        task_pair.second.set_value(); 
    }
}

int ThreadPool::shrink(int reduced) {
    // TODO
    return 0;
}

int ThreadPool::expand(int expanded, const std::vector<int>& core_ids) {
    // TODO
    return 0;
}

int ThreadPool::expand(int expanded, int core_start) {
    // TODO
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////

// struct Arg {
//     int* arr;
//     size_t num;
//     int val;
// };

// void set_value(void* arg) {
//     if (arg == nullptr) {
//         return;
//     }
//     Arg* ptr = (Arg*) arg;
//     for (size_t i = 0; i < ptr->num; i++) {
//         ptr->arr[i] = ptr->val;
//     }
// }

// void show_arg(Arg& arg) {
//     for (int i = 0; i < 10; i++) {
//         printf("%d ", arg.arr[i]);
//     }
//     printf("... ");
//     for (size_t i = arg.num-10; i < arg.num; i++) {
//         printf("%d ", arg.arr[i]);
//     }
//     printf("\n");
// }

// void print_vec(std::vector<int> vec) {
//     for (auto& e: vec) {
//         printf("%d ", e);
//     }
//     printf("\n");
// }

// int main(int argc, char** argv) {
//     int num_threads = 4;
//     int num_tasks = 10;
//     Arg* args = new Arg[num_tasks]; 

//     int total_socket = num_socket();
//     printf("total sockets: %d\n", total_socket);
//     print_vec(core_list());
//     print_vec(core_list(0));
//     print_vec(core_list(1));

//     ThreadPool pool(num_threads, 10, 1);
//     for (int i = 0; i < num_tasks; i++) {
//         args[i].num = 1000000;
//         args[i].arr = new int[args[i].num];
//         args[i].val = i;
//     }

//     std::list<std::future<void>> futures;
//     for (int i = 0; i < num_tasks; i++) {
//         futures.push_back(pool.enqueue(set_value, (void*) &args[i]));
//     }
//     for (auto& future: futures) {
//         future.wait();
//     }

//     for (int i = 0; i < num_tasks; i++) {
//         show_arg(args[i]);
//         delete[] args[i].arr;
//     }
//     delete[] args;
    
//     return 0;
// }