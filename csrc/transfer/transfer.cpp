// g++ -std=c++11 -O3 -fPIC -shared -o transfer.so transfer.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnccl -lcudart -Wall -Wextra -Wshadow
// if need Python.h, add: $(python3-config --cflags --ldflags)
// if need pybind11, add: $(python3 -m pybind11 --includes)

#include <iostream>
#include <iomanip>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <vector>

#include <boost/interprocess/ipc/message_queue.hpp>
#include <boost/uuid/uuid.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>

#include <cuda_runtime.h>
#include <nccl.h>
#include <infiniband/verbs.h>

#include "utils.hpp"

using namespace boost::interprocess;
using std::string;
using std::vector;
using std::unique_ptr;
using std::unordered_map;

// #include <pybind11/pybind11.h>
// #include <Python.h>

#define CUDA_CHECK(call)                                               \
    do {                                                                 \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n",                 \
                    __FILE__, __LINE__, cudaGetErrorString(err), err);       \
            exit(EXIT_FAILURE);                                              \
        }                                                                  \
    } while (0)

#define NCCL_CHECK(call)                                               \
    do {                                                                 \
        ncclResult_t res = call;                                           \
        if (res != ncclSuccess) {                                            \
        fprintf(stderr, "NCCL error at %s:%d: %s\n",                       \
                __FILE__, __LINE__, ncclGetErrorString(res));            \
        exit(EXIT_FAILURE);                                              \
        }                                                                  \
    } while (0)

#define ASSERT(expr)                                                    \
do {                                                                  \
    if (!(expr)) {                                                      \
    std::fprintf(stderr,                                             \
        "Assertion failed: (%s)\n"                                     \
        "  Function: %s\n"                                             \
        "  File: %s:%d\n",                                             \
        #expr,                                                         \
        __func__,                                                      \
        __FILE__,                                                      \
        __LINE__);                                                     \
    std::abort();                                                    \
    }                                                                   \
} while (0)

#define STR2(x)  #x       
#define STR(x)   STR2(x)

#define TransmitMethodNCCL 0
#define TransmitMethodP2P 1
#define TransmitMethodGDR 2
#define TransmitMethodSLEEP 3
#define TransmitMethodNULL 4

#define P2P_INFLIGHT_BYTES_THRESHOLD (1<<20) // 1MB

// local context
size_t local_kv_size_bytes;
size_t block_size_bytes;
vector<void*>local_ptr;
cudaStream_t compute_stream;

// void print_str(string s) 
// {
//     fprintf(stderr, "%lu\n", s.size());
//     for (size_t i = 0; i < s.size(); ++i) {
//         fprintf(stderr, "%02X ", static_cast<unsigned char>(s[i]));
//     }
//     fprintf(stderr, "\n");
// }

struct nccl_context_t{
    int rank;
    ncclComm_t comm;
};

struct nccl_handle_t{
    int create_rank;
    ncclUniqueId uid;

    void create(int rank) {
        create_rank = rank;
        NCCL_CHECK(ncclGetUniqueId(&uid));
    }
    
    nccl_context_t open(int rank) {
        nccl_context_t context;
        context.rank = rank;
        NCCL_CHECK(ncclCommInitRank(&context.comm, 2, uid, rank));
        return context;
    }

    void dumps(std::ostream &os) {
        os.write((char*)&create_rank, sizeof(create_rank));
        os.write((char*)&uid, sizeof(uid));
    }

    void loads(std::istream &is) {
        is.read((char*)&create_rank, sizeof(create_rank));
        is.read((char*)&uid, sizeof(uid));
    }
};

struct p2p_context_t{
    vector<void*> remote_ptr;
    cudaEvent_t ipc_event;
    unique_ptr<message_queue> mq;
};

struct p2p_handle_t{
    int create_rank;
    int physical_device;
    cudaEvent_t ipc_event;
    cudaIpcEventHandle_t event_handle;
    string mq_name;
    vector<cudaIpcMemHandle_t> mem_handle;
    

    void create(int rank) {
        create_rank = rank;
        // device
        int logical_device;
        CUDA_CHECK(cudaGetDevice(&logical_device));
        physical_device = logical_to_physical_device(logical_device);
        if(physical_device == -1) {
            throw std::runtime_error("Invalid device");
        }
        // event
        CUDA_CHECK(cudaEventCreateWithFlags(&ipc_event, cudaEventDisableTiming|cudaEventInterprocess));
        CUDA_CHECK(cudaIpcGetEventHandle(&event_handle, ipc_event));
        // memory
        // size_t layer_size = kv_size_bytes * 2;
        for(void* ptr: local_ptr) {
            cudaIpcMemHandle_t handle;
            CUDA_CHECK(cudaIpcGetMemHandle(&handle, ptr));
            mem_handle.push_back(handle);
        }
        // mq
        boost::uuids::uuid u = boost::uuids::random_generator()();
        mq_name = "mq_" + boost::uuids::to_string(u);
        message_queue::remove(mq_name.data());
        message_queue mq(create_only, mq_name.data(),
                     /*max msgs*/  64,
                     /*max msg size*/ 1);
    }

    p2p_context_t open(int rank) {
        p2p_context_t context;
        if(rank == create_rank) {
            context.ipc_event = ipc_event;
            context.remote_ptr = {};
            context.mq.reset(new message_queue(open_only, mq_name.data()));
            return context;
        }
        // device
        int local_device;
        CUDA_CHECK(cudaGetDevice(&local_device));
        int remote_device = physical_to_logical_device(physical_device);
        int canAccessPeer;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&canAccessPeer, local_device, remote_device));
        fprintf(stderr, "can_access_peer %d -> %d = %d\n", local_device, remote_device, canAccessPeer);
        if (canAccessPeer) {
            cudaError_t ret = cudaDeviceEnablePeerAccess(remote_device, 0);
            if(ret != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(ret);
        }
        // event
        CUDA_CHECK(cudaIpcOpenEventHandle(&ipc_event, event_handle));
        context.ipc_event = ipc_event;
        // memory
        for(cudaIpcMemHandle_t handle: mem_handle) {
            void* ptr;
            CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess));
            context.remote_ptr.push_back(ptr);
        }
        // mq 
        context.mq.reset(new message_queue(open_only, mq_name.data()));
        return context;
    }

    void dumps(std::ostream &os) {
        os.write((char*)&create_rank, sizeof(create_rank));
        os.write((char*)&physical_device, sizeof(physical_device));
        os.write((char*)&ipc_event, sizeof(ipc_event)); // only used for local open
        os.write((char*)&event_handle, sizeof(event_handle));
        size_t size;
        size = mq_name.size();
        os.write((char*)&size, sizeof(size));
        os.write((char*)mq_name.data(), size);
        size = mem_handle.size();
        os.write((char*)&size, sizeof(size));
        os.write((char*)mem_handle.data(), size*sizeof(cudaIpcMemHandle_t));
    }

    void loads(std::istream &is) {
        is.read((char*)&create_rank, sizeof(create_rank));
        is.read((char*)&physical_device, sizeof(physical_device));
        is.read((char*)&ipc_event, sizeof(ipc_event)); // only used for local open
        is.read((char*)&event_handle, sizeof(event_handle));
        size_t size;
        is.read((char*)&size, sizeof(size));
        mq_name.resize(size);
        is.read((char*)mq_name.data(), size);
        is.read((char*)&size, sizeof(size));
        mem_handle.resize(size);
        is.read((char*)mem_handle.data(), size*sizeof(cudaIpcMemHandle_t));
    }
};

void connect_qp(ibv_qp *qp, uint8_t port_num, uint8_t sgid_index, ibv_gid dgid, uint16_t dlid, uint32_t dqpn) 
{
    int ret;
    // INIT -> RTR
    struct ibv_qp_attr attr = {};
	attr.qp_state		        = IBV_QPS_RTR;
	attr.path_mtu		        = IBV_MTU_1024;// 1024 is valid in most cases
	attr.dest_qp_num	        = dqpn;
	attr.rq_psn			        = 0;
	attr.max_dest_rd_atomic	    = 1;
	attr.min_rnr_timer		    = 12;
	attr.ah_attr.is_global	    = 0;
	attr.ah_attr.dlid		    = dlid;
    attr.ah_attr.sl		        = 0;
	attr.ah_attr.src_path_bits  = 0;
	attr.ah_attr.port_num	    = port_num;

    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;// SEND is allowd by default, and WRITE is optional

    if(dgid.global.interface_id) {
        attr.ah_attr.is_global = 1;
		attr.ah_attr.grh.hop_limit = 1;
		attr.ah_attr.grh.dgid = dgid;
		attr.ah_attr.grh.sgid_index = sgid_index;
    }
    int attr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | 
                    IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER | IBV_QP_ACCESS_FLAGS;
    // IBV_QP_ACCESS_FLAGS is optional! But it is required for WRITE/READ/ATOMIC
    ret = ibv_modify_qp(qp, &attr, attr_mask);
    ASSERT(ret != 0);

    // RTR -> RTS
    attr = {};
    attr.qp_state	    = IBV_QPS_RTS;
	attr.timeout	    = 14;
	attr.retry_cnt	    = 7;
	attr.rnr_retry	    = 7;
	attr.sq_psn	        = 0;
	attr.max_rd_atomic  = 1;
    attr_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
			    IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    ret = ibv_modify_qp(qp, &attr, attr_mask);
    ASSERT(ret != 0);
}

struct gdr_context_t{
};

struct gdr_handle_t{
    int create_rank;
    vector<ibv_mr>mem_region;
    void create(int rank) {
        // create_rank = rank;

        // // Select NIC
        // int logical_device;
        // CUDA_CHECK(cudaGetDevice(&logical_device));
        // int physical_device = logical_to_physical_device(logical_device);

        // int gpu_cnt;
        // CUDA_CHECK(cudaGetDeviceCount(&gpu_cnt));

        // int nic_cnt = 0;
        // ibv_device **device_list = ibv_get_device_list(&nic_cnt);
        // ASSERT(device_list != NULL);

        // int selected_nic_id = physical_device * nic_cnt / gpu_cnt; // a naive NIC-allocation method
        // ibv_device *selected_nic_device = device_list[selected_nic_id];
        // ibv_free_device_list(device_list);

        // // Open NIC
        // struct ibv_context *context = ibv_open_device(selected_nic_device);
        // ASSERT(context != NULL);

        // // Allocate PD
        // struct ibv_pd *pd = ibv_alloc_pd(context);
        // ASSERT(pd != NULL);

        // // Register MR
        // size_t layer_size = kv_size_bytes * 2;
        // for(void* ptr: local_ptr) {
        //     struct ibv_mr *mr = ibv_reg_mr(pd, ptr, layer_size, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
        //     ASSERT(mr != NULL);
        //     mem_region.push_back(mr);
        // }
        
        // // 

        // int qsize = 128;
        // struct ibv_cq *cq = ibv_create_cq(context, qsize, nullptr, nullptr, 0);

        // size_t layer_size = kv_size_bytes * 2;
        // for(void* ptr: local_ptr) {
        //     cudaIpcMemHandle_t handle;
        //     CUDA_CHECK(cudaIpcGetMemHandle(&handle, ptr));
        //     mem_handle.push_back(handle);
        // }
    }
    gdr_context_t open(int rank) {
        return {};
    }

    void dumps(std::ostream &os) {
    }

    void loads(std::istream &is) {
    }
};

struct ipc_context_t{
    int transmit_method;
    cudaStream_t transfer_stream;
    size_t remote_kv_size_bytes;
    nccl_context_t nccl;
    p2p_context_t p2p;
    gdr_context_t gdr;
};

struct ipc_handle_t{
    int create_rank;
    int transmit_method;
    size_t kv_size_bytes;
    nccl_handle_t nccl;
    p2p_handle_t p2p;
    gdr_handle_t gdr;
    void create(int rank, int _transmit_method) {
        create_rank = rank;
        transmit_method = _transmit_method;
        kv_size_bytes = local_kv_size_bytes;
        nccl = {};
        p2p = {};
        gdr = {};
        if (transmit_method == TransmitMethodNCCL) nccl.create(rank);
        else if (transmit_method == TransmitMethodP2P) p2p.create(rank);
        else if (transmit_method == TransmitMethodGDR) gdr.create(rank);
        else throw std::runtime_error("Unsupported transmit method");
    }

    ipc_context_t open(int rank) {// receiver side call create()/open(true), sender side call open(false)
        ipc_context_t context;
        context.transmit_method = transmit_method;
        CUDA_CHECK(cudaStreamCreateWithFlags(&context.transfer_stream, cudaStreamNonBlocking));
        // CUDA_CHECK(cudaStreamCreateWithPriority(&context.transfer_stream, cudaStreamNonBlocking, -1)); // a higher priority
        context.remote_kv_size_bytes = rank == create_rank ? -1 : kv_size_bytes;
        if (transmit_method == TransmitMethodNCCL) context.nccl = nccl.open(rank);
        else if (transmit_method == TransmitMethodP2P) context.p2p = p2p.open(rank);
        else if (transmit_method == TransmitMethodGDR) context.gdr = gdr.open(rank);
        return context;
    }

    void dumps(std::ostream &os) {
        os.write((char*)&create_rank, sizeof(create_rank));
        os.write((char*)&transmit_method, sizeof(transmit_method));
        os.write((char*)&kv_size_bytes, sizeof(kv_size_bytes));
        nccl.dumps(os);
        p2p.dumps(os);
        gdr.dumps(os);
    }

    void loads(std::istream &is) {
        is.read((char*)&create_rank, sizeof(create_rank));
        is.read((char*)&transmit_method, sizeof(transmit_method));
        is.read((char*)&kv_size_bytes, sizeof(kv_size_bytes));
        nccl.loads(is);
        p2p.loads(is);
        gdr.loads(is);
    }

    string dumps() {
        std::ostringstream oss(std::ios::binary);
        dumps(oss);
        // print_str(oss.str());
        return oss.str();
    }

    void loads(string s) {
        // print_str(s);
        std::istringstream iss(s, std::ios::binary);
        loads(iss);
    }
};

unordered_map<int, ipc_context_t> ipc_context_dict;

void nccl_transfer_impl(
    int engine_id,
    bool is_sender,
    int *local_block_id, int *remote_block_id, size_t num_blocks)
{
    int key = engine_id << 1 | (int)is_sender;
    if(ipc_context_dict.find(key) == ipc_context_dict.end()) {
        throw std::runtime_error("(engine_id, is_sender) not found");
    }
    auto &ipc_context = ipc_context_dict[key];
    int self = !is_sender;
    int peer = self ^ 1;
    ncclComm_t &comm = ipc_context.nccl.comm;
    cudaStream_t &transfer_stream = ipc_context.transfer_stream;
    size_t num_layers = local_ptr.size();

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(event, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(transfer_stream, event, 0));
    NCCL_CHECK(ncclGroupStart());
    for(size_t l = 0; l < num_layers; l++) {
        char *layer_ptr = (char*)local_ptr[l];
        for(size_t kv_id = 0; kv_id < 2; kv_id++) {
            char *k_or_v_ptr = layer_ptr + kv_id * local_kv_size_bytes;
            for(size_t b = 0; b < num_blocks; b++) {
                char *block_ptr = k_or_v_ptr + local_block_id[b] * block_size_bytes;
                // TODO: Add inflight bytes control also for NCCL transmission.
                if(is_sender) NCCL_CHECK(ncclSend(block_ptr, block_size_bytes, ncclChar, peer, comm, transfer_stream));
                else NCCL_CHECK(ncclRecv(block_ptr, block_size_bytes, ncclChar, peer, comm, transfer_stream));
            }
        }
    }
    NCCL_CHECK(ncclGroupEnd());
    CUDA_CHECK(cudaEventRecord(event, transfer_stream));
    CUDA_CHECK(cudaEventSynchronize(event));
    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, event, 0));
    CUDA_CHECK(cudaEventDestroy(event));
}

void no_transfer_impl( // for testing
    int engine_id,
    bool is_sender,
    int *local_block_id, int *remote_block_id, size_t num_blocks)
{
    int key = engine_id << 1 | (int)is_sender;
    if(ipc_context_dict.find(key) == ipc_context_dict.end()) {
        throw std::runtime_error("(engine_id, is_sender) not found");
    }
    auto &ipc_context = ipc_context_dict[key];
    cudaStream_t &transfer_stream = ipc_context.transfer_stream;

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(event, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(transfer_stream, event, 0));
    // nothing to transfer
    printf("[" __FILE__ ":" STR(__LINE__) "] WARNING: No transfer\n");
    CUDA_CHECK(cudaEventRecord(event, transfer_stream));
    CUDA_CHECK(cudaEventSynchronize(event));
    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, event, 0));
    CUDA_CHECK(cudaEventDestroy(event));
}

void sleep_transfer_impl( // for testing
    int engine_id,
    bool is_sender,
    int *local_block_id, int *remote_block_id, size_t num_blocks)
{
    int key = engine_id << 1 | (int)is_sender;
    if(ipc_context_dict.find(key) == ipc_context_dict.end()) {
        throw std::runtime_error("(engine_id, is_sender) not found");
    }
    auto &ipc_context = ipc_context_dict[key];
    cudaStream_t &transfer_stream = ipc_context.transfer_stream;

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(event, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(transfer_stream, event, 0));
    double t = num_blocks/1000.0;
    printf("[" __FILE__ ":" STR(__LINE__) "] WARNING: Sleep for %.2lf seconds (%lu blocks)\n", t, num_blocks);
    std::chrono::duration<double> d(t);
    std::this_thread::sleep_for(d);
    CUDA_CHECK(cudaEventRecord(event, transfer_stream));
    CUDA_CHECK(cudaEventSynchronize(event));
    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, event, 0));
    CUDA_CHECK(cudaEventDestroy(event));
}


void p2p_transfer_impl(
    int engine_id,
    bool is_sender,
    int *local_block_id, int *remote_block_id, size_t num_blocks)
{
    int key = engine_id << 1 | (int)is_sender;
    if(ipc_context_dict.find(key) == ipc_context_dict.end()) {
        throw std::runtime_error("(engine_id, is_sender) not found");
    }
    auto &ipc_context = ipc_context_dict[key];

    if(is_sender && remote_block_id == NULL) {
        throw std::runtime_error("remote_block_id should not be NULL for sender");
    }
    cudaStream_t &transfer_stream = ipc_context.transfer_stream;
    auto &remote_ptr = ipc_context.p2p.remote_ptr;
    auto &ipc_event = ipc_context.p2p.ipc_event;
    auto &mq = ipc_context.p2p.mq;
    size_t num_layers = local_ptr.size();
    size_t remote_kv_size_bytes = ipc_context.remote_kv_size_bytes;



    // auto t1 = std::chrono::high_resolution_clock::now();
    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(event, compute_stream));

    // cudaEventSynchronize(event);
    // auto t2 = std::chrono::high_resolution_clock::now();
    // std::chrono::high_resolution_clock::time_point t3;

    CUDA_CHECK(cudaStreamWaitEvent(transfer_stream, event, 0));
    CUDA_CHECK(cudaEventSynchronize(event));
    auto T0 = std::chrono::high_resolution_clock::now();
    size_t inflight_bytes = 0;// TODO: Add inflight bytes control also for RDMA transmission.
    // char *barrier_ptr = (char*)local_ptr[0] + local_block_id[0] * block_size_bytes;
    if(is_sender) {
        for(size_t b = 0; b < num_blocks; b++) {
            auto src_block_id = local_block_id[b];
            auto dst_block_id = remote_block_id[b];
            for(size_t l = 0; l < num_layers; l++) {
                char *src_layer_ptr = (char*)local_ptr[l];
                char *dst_layer_ptr = (char*)remote_ptr[l];
                for(size_t kv_id = 0; kv_id < 2; kv_id++) {
                    char *src_k_or_v_ptr = src_layer_ptr + kv_id * local_kv_size_bytes;
                    char *dst_k_or_v_ptr = dst_layer_ptr + kv_id * remote_kv_size_bytes;
                    
                    char *src_block_ptr = src_k_or_v_ptr + src_block_id * block_size_bytes;
                    char *dst_block_ptr = dst_k_or_v_ptr + dst_block_id * block_size_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst_block_ptr, src_block_ptr, block_size_bytes, cudaMemcpyDeviceToDevice, transfer_stream));
                    
                    inflight_bytes += block_size_bytes;
                    if(inflight_bytes >= P2P_INFLIGHT_BYTES_THRESHOLD/2) {
                        CUDA_CHECK(cudaEventSynchronize(event)); // wait for existing transmission to be flushed
                        CUDA_CHECK(cudaEventRecord(event, transfer_stream));
                        inflight_bytes = 0;
                    } 
                }
            }
        }
    }


    // cudaStreamSynchronize(transfer_stream);
    // t3 = std::chrono::high_resolution_clock::now();
    if(is_sender) {
        CUDA_CHECK(cudaEventRecord(event, transfer_stream));
        CUDA_CHECK(cudaEventSynchronize(event));// wait for all transfer finish
        auto T1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> E0 = T1 - T0;
        fprintf(stderr, "C++ time %.4lf\n", E0.count());

        CUDA_CHECK(cudaEventRecord(ipc_event, transfer_stream));
        char tmp = 0;
        mq->send(&tmp, sizeof(tmp), 0);
        // NCCL_CHECK(ncclSend(barrier_ptr, 1, ncclChar, peer, comm, transfer_stream)); // barrier
    }
    else {
        message_queue::size_type recvd_size;
        char tmp = 0;
        unsigned int prio = 0;
        mq->receive(&tmp, sizeof(tmp), recvd_size, prio);
        CUDA_CHECK(cudaStreamWaitEvent(transfer_stream, ipc_event, 0));
        // NCCL_CHECK(ncclRecv(barrier_ptr, 1, ncclChar, peer, comm, transfer_stream)); // barrier
        CUDA_CHECK(cudaEventRecord(event, transfer_stream));
        CUDA_CHECK(cudaEventSynchronize(event));
    }


    // CUDA_CHECK(cudaEventRecord(event, transfer_stream));
    // CUDA_CHECK(cudaEventSynchronize(event));

    // auto t4 = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, event, 0));
    CUDA_CHECK(cudaEventDestroy(event));

    // auto t5 = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<double> e1 = t2 - t1, e2 = t3 - t2, e3 = t4 - t3, e4 = t5 - t4;
    // fprintf(stderr, "%.2lf %.2lf %.2lf %.2lf\n", e1.count(), e2.count(), e3.count(), e4.count());
}



extern "C" {

void init(void **_local_ptr, size_t _num_layers, size_t _kv_size_bytes, size_t _block_size_bytes, cudaStream_t _compute_stream) {
    local_kv_size_bytes = _kv_size_bytes;
    block_size_bytes = _block_size_bytes;
    for(size_t i = 0; i < _num_layers; i++) local_ptr.push_back(_local_ptr[i]);
    compute_stream = _compute_stream;
}

char* create_handle(int rank, size_t* handle_size, int transmit_method) {
    ipc_handle_t handle;
    handle.create(rank, transmit_method);
    string s = handle.dumps();
    char *c_str = new char[s.size()+1]();
    memcpy(c_str, s.data(), s.size());
    *handle_size = s.size();
    return c_str;
}

void free_handle(char *handle_str) {
    delete [] handle_str;
}

void open_handle(char *handle_str, size_t handle_size, int engine_id, bool is_sender, int rank) {
    ipc_handle_t handle;
    string handle_string(handle_str, handle_size);
    handle.loads(handle_string);
    ipc_context_t context = handle.open(rank);
    int key = engine_id << 1 | (int)is_sender;
    ipc_context_dict[key] = std::move(context);
}

void transfer(
    int engine_id,
    bool is_sender,
    int *local_block_id, int *remote_block_id, size_t num_blocks)
{
    // PyThreadState* _save = PyEval_SaveThread(); // CDLL automatically release GIL, while PyDLL not.
    int key = engine_id << 1 | (int)is_sender;
    if(ipc_context_dict.find(key) == ipc_context_dict.end()) {
        throw std::runtime_error("(engine_id, is_sender) not found");
    }
    auto &ipc_context = ipc_context_dict[key];
    auto transmit_method = ipc_context.transmit_method;
    
    if(transmit_method == TransmitMethodNCCL) {
        nccl_transfer_impl(
            engine_id,
            is_sender, 
            local_block_id, remote_block_id, num_blocks
        );
    }
    else if(transmit_method == TransmitMethodP2P) {
        p2p_transfer_impl(
            engine_id,
            is_sender, 
            local_block_id, remote_block_id, num_blocks
        );
    }
    else if(transmit_method == TransmitMethodGDR) {
        throw std::runtime_error("Unimplemented TransmitMethod");
    }
    else if(transmit_method == TransmitMethodSLEEP) {
        sleep_transfer_impl(
            engine_id,
            is_sender, 
            local_block_id, remote_block_id, num_blocks
        );
    }
    else if(transmit_method == TransmitMethodNULL) {
        no_transfer_impl(
            engine_id,
            is_sender, 
            local_block_id, remote_block_id, num_blocks
        );
    }
    else {
        throw std::runtime_error("Invalid TransmitMethod");
    }
    
    // p2p_transfer_impl(
    //     is_sender, 
    //     local_ptr, remote_ptr, num_layers, kv_size_bytes, block_size_bytes, 
    //     local_block_id, remote_block_id, num_blocks, 
    //     peer, comm, transfer_stream, compute_stream
    // );
    // PyEval_RestoreThread(_save);
}

// void transfer_offload( 
//     int transmit_method,
//     bool is_sender,
//     void **local_ptr, void **remote_ptr, size_t num_layers, size_t kv_size_bytes, size_t block_size_bytes, 
//     int *local_block_id, int *remote_block_id, size_t num_blocks, 
//     int peer, ncclComm_t comm, cudaStream_t transfer_stream, cudaStream_t compute_stream)
// {
//     int device;
//     CUDA_CHECK(cudaGetDevice(&device));
//     auto t = std::thread([&](){
//         cudaSetDevice(device);
//         transfer(
//             transmit_method,
//             is_sender, 
//             local_ptr, remote_ptr, num_layers, kv_size_bytes, block_size_bytes, 
//             local_block_id, remote_block_id, num_blocks, 
//             peer, comm, transfer_stream, compute_stream
//         );
//     });
//     // PyThreadState* _save = PyEval_SaveThread();
//     t.join();
//     // PyEval_RestoreThread(_save);
// }

}