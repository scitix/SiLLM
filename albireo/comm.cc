#include <assert.h>
#include<arpa/inet.h>

#include <thread>
#include <cstdint>
#include <iostream>

#include "comm.h"

namespace comm{
Communicator::Communicator(int k, int length, int my_rank, int ws){
    key = k;
    dataLength = length;
    rank = my_rank;
    world_size = ws;
    last_size = 0;
    if(length > 0){
        shmid = createShareMem(key, dataLength);
        shm = (char*)shmat(shmid, NULL, 0);
        if (rank == 0){
            memset(shm, 0, dataLength);
        }
    }
    printf("Initializing Communicator [%d/%d] (key=%d len=%d) ...\n", my_rank, ws, k, length);
}

Communicator::~Communicator(){
    printf("Freeing Communicator [%d/%d] ...\n", rank, world_size);
    if(dataLength > 0){
        if(shmdt(shm) == -1)
        {
            fprintf(stderr, "shmdt failed\n");
            exit(EXIT_FAILURE);
        }
        // destroyShareMem(shmid);
    }
}

int Communicator::get_world_size(){
    return world_size;
}

void Communicator::Gather(char* data, char* dst, uint64_t size, int dst_rank){

    int flag = true;
    uint64_t len = sizeof(flag) + size;
    last_size = size;
    if (true){ // write data to the shared memory (we extrally write data of rank 0 for regather)
        char* start = shm + (rank * len);
        char* data_start = start + sizeof(flag);
        memcpy(data_start, data, size);
        int* start_int = (int*)start;
        start_int[0] = flag; // as a notification that data is ready
        // std::cout<<"current flag: "<<start_int[0]<<" "<<rank<<std::endl;
    } 
    if(dst_rank == rank) {
        memcpy(dst, data, size);
        int count = 1;
        while(count < world_size){
            for(int ii = 1; ii<world_size; ii++){
                char* start = shm + (ii * len);
                char* current_dst = dst + (ii * size);
                char* data_start = start + sizeof(flag);
                int* start_int = (int*)start;
                if (start_int[0] == flag){ // data is ready
                    memcpy(current_dst, data_start, size); // read the data to the dst
                    count += 1;
                    start_int[0] = 0; // clear the flag
                    // memset(data_start, 0, size); // clear data
                }
            }
            usleep(10);
        }
    }
    return;
}


void Communicator::Regather(char* dst){
    int flag = true;
    uint64_t size = last_size;
    uint64_t len = sizeof(flag) + size;
    for(int ii = 0; ii<world_size; ii++){
        char* start = shm + (ii * len);
        char* current_dst = dst + (ii * size);
        char* data_start = start + sizeof(flag);
        memcpy(current_dst, data_start, size); // read the data to the dst
    }
    return;
}

// void Communicator::Async_scatter(char* data, char* dst, uint64_t size, int src_rank, int round){
//     int flag = true;
//     uint64_t len = dataLength / world_size; // note that we cannot know data size in advance, so we leave as much space as possible for each data piece
//     if(src_rank != rank){
//         while(true){
//             char* start = shm + (rank * len);
//             char* size_start = start + sizeof(flag);
//             char* data_start = start + sizeof(flag) + sizeof(size);
//             int* start_int = (int*)start;
//             if (start_int[0] == flag){ // data is ready
//                 uint64_t* cur_size = (uint64_t*)size_start;
//                 size = cur_size[0]; // read the size
//                 memcpy(dst, data_start, size); // read the data to the dst
//                 start_int[0] = 0; // clear the flag
//                 cur_size[0] = 0; // clear the size
//                 memset(data_start, 0, size); // clear data
//                 break;
//             }
//             usleep(10);
//         }
//     }else {
//         char* start = shm + (round * len);
//         char* size_start = start + sizeof(flag);
//         char* data_start = start + sizeof(flag) + sizeof(size);
//         int* start_int = (int*)start;
//         uint64_t* cur_size = (uint64_t*)size_start;
//         memcpy(data_start, data, size); // write data to the shared memory
//         cur_size[0] = size; // record data size
//         start_int[0] = flag; // as a notification that data is ready
//     }
// }


}

comm::Communicator* com;

int albireo_init(int id, int rank, int world_size){
    com = new comm::Communicator(id, SHM_SIZE, rank, world_size);
    return 1;
}

std::vector<int> gather(std::vector<int>data, int dst){
    uint64_t size = data.size()*sizeof(int);
    std::vector<int> output_list(com->get_world_size()*size/sizeof(int), 0);
    com->Gather((char*)(&data[0]), (char*)(&output_list[0]), size, dst);
    if (managed_syncer != nullptr) {
        managed_syncer->notify();
    }
    return output_list;
}

void regather(void* dst){
    com->Regather((char*)dst);
    return;
}

int albireo_exit(){
    delete com;
    return 1;
}