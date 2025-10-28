import os
import time
import torch
import shutil
import numpy as np
import torch.distributed as dist
from ctypes import c_int
from multiprocessing import Process
from multiprocessing import Manager
from multiprocessing import Value, Lock
import multiprocessing as mp
from sipipe_comm import BICOServer, BICOClient, BICI, BICL

def init_dist(rank, world_size, backend, port, group_name):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        group_name=group_name
    )
    
def run_server(ip, port, iteration, concurrency):
    server = BICOServer(ip, port, concurrency)
    for iter in range(iteration):
        for i in range(concurrency):
            obj         = server.pull(i)
            if iter % 200 == 0:
                print(f"[Server] Queue {i} received: {obj}")
    server.close()

def run_client(ip, port, iteration, conn_id):
    client = BICOClient(ip, port)
    time.sleep(0.5) 
    for iter in range(iteration):
        client.send(f"[{iter:4d}] hello from client {conn_id}")
        # Throttle the sending rate every 200 iterations to prevent overwhelming the server
        # this helps avoid message drops or deadlocks under high concurrency.
        if iter % 200 == 0:
            time.sleep(0.1)


def cleanup_shared_memory(ring_name, ring_lock, ring_size):
    try:
        from multiprocessing import shared_memory
        shared_memory.SharedMemory(name=ring_name).unlink()
        shared_memory.SharedMemory(name=ring_name + "_meta").unlink()
    except:
        pass

    # Clean up temp lock files
    for i in range(ring_size):
        path = f"/tmp/{ring_name}_{i}"
        if os.path.exists(path):
            os.remove(path)
    
    if os.path.exists(ring_lock):
        os.remove(ring_lock)

def producer_proc(ring_name, ring_size, slot_size, ring_lock):
    bici = BICI(ring_name, ring_size, slot_size, ring_lock, prod=True)
    for i in range(10):
        msg = f"message_{i}"
        print(f"[Producer] Sending: {msg}")
        bici.dump(msg)
        time.sleep(0.1)

def consumer_proc(ring_name, ring_size, slot_size, ring_lock):
    bici = BICI(ring_name, ring_size, slot_size, ring_lock, prod=False)
    for i in range(10):
        msg = bici.load()
        print(f"[Consumer] Received: {msg}")
        time.sleep(0.1)

def test_bico(N, iteration):
    server_ip = "127.0.0.1"
    server_port = 9099
    concurrency = N

    server_proc = Process(target=run_server, args=(server_ip, server_port, iteration, concurrency))
    server_proc.start()

    time.sleep(1)

    client_procs = []
    for i in range(concurrency):
        p = Process(target=run_client, args=(server_ip, server_port, iteration, i))
        p.start()
        client_procs.append(p)

    for p in client_procs:
        p.join()
    server_proc.join()
    
def test_bici(N, iteration):
    ring_name = "bici_test_ring"
    ring_lock = "/tmp/bici_test_ring_lock"
    ring_size = 4
    slot_size = 1024  # 1KB
    # Clean up before running
    cleanup_shared_memory(ring_name, ring_lock, ring_size)

    prod = mp.Process(target=producer_proc, args=(ring_name, ring_size, slot_size, ring_lock))
    time.sleep(2) # ensure producer starts first to create shared memory
    cons = []
    for i in range(N):
        p = mp.Process(target=consumer_proc, args=(ring_name, ring_size, slot_size, ring_lock))
        p.start()
        cons.append(p)
        
    for p in cons:
        p.join()
    prod.join()
    cleanup_shared_memory(ring_name, ring_lock, ring_size)

def producer_proc(
    rank, N, batch_size, vocab_size, ring_size, row_wise, 
    iteration, ring_lock, global_step, step_limit, step_lock
):
    torch.cuda.set_device(rank)  
    init_dist(rank, N, backend="nccl", port=44444, group_name="prod")
    bicl = BICL(
        ring_size=ring_size,
        batch=batch_size,
        vocab=vocab_size,
        ring_lock=ring_lock,
        prod=True,
        rank=rank,
        size=N,
        tp=N,
        sampler_per_runner=1,  
        row_wise=row_wise
    )
    print(f"[Producer-{rank}] {bicl}")

    for i in range(iteration):
        if rank == 0:
            while True:
                with step_lock:
                    if i - global_step.value < step_limit:
                        break
                time.sleep(0.01)
        if row_wise == True:
            logits = torch.full((batch_size, vocab_size), i * N + rank, dtype=torch.float32, device='cuda')
        else:
            logits = torch.full((vocab_size//N, batch_size), i * N + rank, dtype=torch.float32, device='cuda')
        bicl.dump(logits)
        
        dist.barrier()
        if rank == 0:
            print(f"[Producer] Dumped step {i}, shape={logits.shape}")

        time.sleep(0.01)

def consumer_proc(
    rank, M, N, batch_size, vocab_size, ring_size, row_wise, 
    iteration, ring_lock, global_step, step_lock
):
    init_dist(rank, M, backend="gloo", port=55555, group_name="cons")
    sampler_per_runner = M // N
    bicl = BICL(
        ring_size=ring_size,
        batch=batch_size,
        vocab=vocab_size,
        ring_lock=ring_lock,
        prod=False,
        rank=rank,
        size=M,
        tp=N,
        sampler_per_runner=sampler_per_runner,
        row_wise=row_wise
    )
    print(f"[Consumer-{rank}] {bicl}")

    for i in range(iteration):
        data, start, end = bicl.load()
        # print(f"[{rank}/{M}] start={start} end={end} shape={data.shape} data={data}")
        if rank == M-1:
            if data is not None:
                print(f"[Consumer-{rank}/{M}] Loaded shape={tuple(data.shape)} at step {i}, start={start}, end={end}")
            else:
                print(f"[Consumer-{rank}/{M}] No data at step {i}")
    
        if rank == 0:
            with step_lock:
                global_step.value = i

def clean_locks():
    for f in os.listdir("/tmp/"):
        if f.startswith("sipipe_hidden"):
            try:
                os.remove(os.path.join("/tmp/", f))
            except Exception as e:
                print(f"Failed to remove {f}: {e}")
                
def test_bicl(N, M, ring_size, batch_size, vocab_size, row_wise=True, iteration=5, step_limit=2):
    assert M % N == 0, "M must be divisible by N for sampler_per_runner"
    assert N <= 8, "This test assumes at most 8 GPUs for producer"
    assert ring_size >= 8, "ring_size should be great than 8"
    step_limit = max(step_limit, ring_size // 2)

    ring_lock = "/tmp/sipipe.lock"
    clean_locks()
    if os.path.exists(ring_lock):
        os.remove(ring_lock)

    mp.set_start_method("spawn", force=True)

    procs = []
    global_step = Value(c_int, 0)  # 用于控制step差值
    step_lock = Lock()

    # Start Producers
    for i in range(N):
        p = mp.Process(target=producer_proc, args=(
            i, N, batch_size, vocab_size, ring_size, row_wise,
            iteration, ring_lock, global_step, step_limit, step_lock
        ))
        procs.append(p)
        p.start()
    time.sleep(1)

    # Start Consumers
    for j in range(M):
        p = mp.Process(target=consumer_proc, args=(
            j, M, N, batch_size, vocab_size, ring_size, row_wise,
            iteration, ring_lock, global_step, step_lock
        ))
        procs.append(p)
        p.start()

    for p in procs:
        p.join()

    clean_locks()
    print("Test Finished and Cleaned Up.")

if __name__ == "__main__":
    # # test_bico(8, 2000)
    # test_bico(32, 10000)
    # # test_bici(8, 100000)
    
    # test_bicl(N=4, M=8, ring_size=8, batch_size=512, vocab_size=8192, row_wise=True, iteration=100)
    # test_bicl(N=4, M=8, ring_size=8, batch_size=512, vocab_size=8192, row_wise=False, iteration=100)
    # test_bicl(N=4, M=8, ring_size=8, batch_size=256, vocab_size=160000, row_wise=False, iteration=100)
    test_bicl(N=2, M=4, ring_size=8, batch_size=32, vocab_size=128, row_wise=False, iteration=2)
    
    # clean_locks()
    # bicl = BICL(
    #     ring_size=8,
    #     batch=64,
    #     vocab=160000,
    #     ring_lock="/tmp/sipipe.lock",
    #     prod=True,
    #     rank=0,
    #     size=1,
    #     tp=1,
    #     sampler_per_runner=1,
    #     row_wise=True
    # )
    # print(f"{bicl}")
    # bicl.bench_row()