#ifndef _COMM_H_
#define _COMM_H_
#include <signal.h>
#include <stdlib.h>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <vector>
#include <cstdint>

#include "shm.h"
#include "plugin.h"
#include "thread_pool.h"


namespace comm{

class Communicator{
public:
    Communicator(int key, int length, int my_rank, int ws); // shared memory key and size, process rank
    ~Communicator();  
    void Gather(char* data, char* dst, uint64_t size, int dst_rank);
    void Regather(char* dst);
    // void Async_scatter(char* data, char* dst, uint64_t size, int src_rank, int round);
    int get_world_size();
private:
    int dataLength;
    int key;
    int rank;
    int world_size;
    int shmid;
    char *shm;
    uint64_t last_size; // for regather
};


}

int albireo_init(int id, int rank, int world_size);

std::vector<int> gather(std::vector<int>data, int dst);

void regather(void* dst);

int albireo_exit();

#endif /* _COMM_H*/