import os
import zmq
import time
import queue
import torch
import fcntl
import socket
import pickle
import struct
import threading
import numpy as np 
from queue import Queue
from enum import Enum
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union)
from multiprocessing import shared_memory
from vllm.distributed.parallel_state import get_pp_group, get_tp_group, _split_tensor_dict, TensorMetadata
from vllm.logger import init_logger

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

'''
Ring buffer using shared memory.

name: name of the shared memory
ring_size: number of slots in the ring buffer
slot_size: size of each slot in the ring buffer
producer: True if this is the producer, False if this is the consumer
'''
class BICI:
    def __init__(self, ring_name, ring_size, slot_size, ring_lock, prod):
        self.ring_name = ring_name
        self.ring_meta = ring_name + "_meta"
        self.ring_size = ring_size
        self.slot_size = slot_size
        self.ring_lock = ring_lock
        # Whether this is the producer or the consumer
        self.ring_head = prod
        self.is_forwarder = False
        self.curr_slot = 0
        self.slot_lock = ["/tmp/" + self.ring_name + "_" + str(i) for i in range(ring_size)]
        self.shm, self.nel = self.create_shm()
        self.data_channel = np.ndarray((ring_size, slot_size), dtype=np.uint8, buffer=self.shm.buf)
        self.meta_channel = np.ndarray((ring_size,), dtype=np.uint64, buffer=self.nel.buf)
        self.data_channel.setflags(write=True)
        self.meta_channel.setflags(write=True)
        self.data_numel   = [0] * ring_size
        self.cpu_group = None
        self.size_tensor = torch.empty(1, dtype=torch.long, device="cpu")
        
        self.req_send = queue.Queue()
        self.req_recv = queue.Queue()
        self.tag = 123
        
    def set_group(self, group, predecessor_rank=-1, successor_rank=-1, rank=0):
        self.is_producer = False
        self.cpu_group = group
        self.pred_rank = predecessor_rank
        self.succ_rank = successor_rank
        
        if self.pred_rank >= 0 or self.succ_rank >= 0:
            self.is_forwarder = True
        self.rank = rank
        
    def check_shm(self):
        while True:
            # The ring lock file must be cleaned up manually before the program starts.
            if os.path.exists(self.slot_lock[-1]):
                time.sleep(0.5)
                break
            else:
                time.sleep(0.5)
        
    def create_shm(self):
        shm = None
        '''
        The lock file should be cleaned up manually before the program starts.
        '''
        if self.ring_head == False:
            self.check_shm()
        with open(self.ring_lock, "a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            # lock_file.seek(0)
            try:
                try:
                    shm = shared_memory.SharedMemory(name=self.ring_name, create=False)
                    # ref_str=lock_file.read()
                    # ref = int(ref_str if len(ref_str) > 0 else "0")
                    # This indicates the shared memory is not cleaned up.
                    # Then we should check if the size of the shared memory is correct.
                    # if ref == 0:
                    if shm.size != self.ring_size * self.slot_size:
                        shm.close()
                        shm.unlink()
                        shm = shared_memory.SharedMemory(create=True, size=self.ring_size * self.slot_size, name=self.ring_name)
                    # lock_file.seek(0)
                    # lock_file.write(str(ref + 1))
                except FileNotFoundError:
                    shm = shared_memory.SharedMemory(create=True, size=self.ring_size * self.slot_size, name=self.ring_name)
                    # lock_file.write("1")
                try:
                    nel = shared_memory.SharedMemory(name=self.ring_meta, create=False)
                    if nel.size != self.ring_size * 8:
                        nel.close()
                        nel.unlink()
                        nel = shared_memory.SharedMemory(create=True, size=self.ring_size * 8, name=self.ring_meta)
                except FileNotFoundError:
                    nel = shared_memory.SharedMemory(create=True, size=self.ring_size * 8, name=self.ring_meta)
            finally:
                if self.ring_head == True:
                    for sl in self.slot_lock:
                        open(sl, "w").close()
                self.slot_lock = [open(sl, 'r') for sl in self.slot_lock]
                if self.ring_head == True:
                    fcntl.flock(self.slot_lock[0], fcntl.LOCK_EX)
                fcntl.flock(lock_file, fcntl.LOCK_UN)
        
        return shm, nel
    
    def __del__(self):
        self.shm.close()
        with open(self.ring_lock, "a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            lock_file.seek(0)
            ref_str=lock_file.read()
            ref = int(ref_str if len(ref_str) > 0 else "0")
            if ref == 1:
                self.shm.unlink()
                return
            lock_file.seek(0)
            lock_file.write(str(ref - 1))
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            
        for sl in self.slot_lock:
            sl.close()
    
    # On the producer side, dump the object to the current slot and increment the current slot.
    def dump(self, obj):
        next_slot = (self.curr_slot + 1) % self.ring_size
        try:
            fcntl.flock(self.slot_lock[next_slot], fcntl.LOCK_EX)
        except Exception:
            pass
        
        serialized_obj = pickle.dumps(obj)
        if len(serialized_obj) > self.slot_size:
            raise Exception("Object too large to be dumped")
        self.data_channel[self.curr_slot][:len(serialized_obj)] = np.frombuffer(serialized_obj, dtype=np.uint8)
        # self.data_channel[self.curr_slot][len(serialized_obj):len(serialized_obj)+16] = 0
        self.meta_channel[self.curr_slot] = len(serialized_obj)
        
        fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
        self.data_numel[self.curr_slot] = len(serialized_obj)
        self.curr_slot = next_slot
    
    # On the consumer side, load the object
    def load(self):
        if self.is_forwarder == True:
            next_slot = -1
            if self.pred_rank >= 0:
                next_slot = (self.curr_slot + 1) % self.ring_size
                try:
                    fcntl.flock(self.slot_lock[next_slot], fcntl.LOCK_EX)
                except Exception:
                    pass
                self.irecv(self.curr_slot, self.pred_rank)
            if self.succ_rank >= 0:
                fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_SH)
                self.data_numel[self.curr_slot] = self.meta_channel[self.curr_slot]
                # self.send(self.curr_slot, self.succ_rank)
                self.isend(self.curr_slot, self.succ_rank)
            obj = pickle.loads(self.data_channel[self.curr_slot].tobytes())
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
        else:
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_SH)
            # We release the lock immediately after receiving the notification
            # to avoid blocking other consumers
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
            obj = pickle.loads(self.data_channel[self.curr_slot].tobytes())
        
        self.curr_slot = (self.curr_slot + 1) % self.ring_size
        return obj
    
    # def send(self, idx, dst):
    #     object_tensor = torch.frombuffer(self.data_channel[idx][:self.data_numel[idx]], dtype=torch.uint8)
    #     size_tensor = torch.tensor([self.data_numel[idx]], dtype=torch.long, device="cpu")
        
    #     torch.distributed.send(size_tensor, dst, group=self.cpu_group)
    #     torch.distributed.send(object_tensor, dst, group=self.cpu_group)
    
    # def recv(self, idx, src):
    #     torch.distributed.recv(self.size_tensor, src, group=self.cpu_group)
    #     self.data_numel[idx] = self.size_tensor.item()
    #     object_tensor = torch.frombuffer(self.data_channel[idx][:self.data_numel[idx]], dtype=torch.uint8)
    #     torch.distributed.recv(object_tensor, src, group=self.cpu_group)
        
    def isend(self, idx, dst):
        object_tensor = torch.frombuffer(self.data_channel[idx][:self.data_numel[idx]], dtype=torch.uint8)
        size_tensor = torch.tensor([self.data_numel[idx]], dtype=torch.long, device="cpu")
        
        if self.req_send.qsize() > 4:
            req1, req2 = self.req_send.get()
            req1.wait()
            req2.wait()
        
        req1 = torch.distributed.isend(size_tensor, dst, group=self.cpu_group, tag=self.tag)
        req2 = torch.distributed.isend(object_tensor, dst, group=self.cpu_group, tag=self.tag)
        self.req_send.put((req1, req2))
        
    def irecv(self, idx, src):
        if self.req_recv.qsize() > 0:
            req = self.req_recv.get()
            req.wait()
        else:
            torch.distributed.recv(self.size_tensor, src, group=self.cpu_group, tag=self.tag)
        self.data_numel[idx] = self.size_tensor.item()
        object_tensor = torch.frombuffer(self.data_channel[idx][:self.data_numel[idx]], dtype=torch.uint8)
        torch.distributed.recv(object_tensor, src, group=self.cpu_group, tag=self.tag)
        
        self.req_recv.put(torch.distributed.irecv(self.size_tensor, src, group=self.cpu_group, tag=self.tag))
        
class BICL:
    def __init__(self, ring_name, ring_size, batch, vocab, ring_lock, prod, rank, size, tp, sampler_per_runner, row_wise=True):
        # batch = max(1024, batch)
        slot_size = batch * vocab
        # self.ring_name = "sipipe_hidden"
        self.ring_name = ring_name
        self.ring_meta = self.ring_name + "_meta"
        self.ring_size = ring_size
        self.batch = batch
        self.vocab = vocab
        self.slot_size = slot_size
        self.ring_lock = ring_lock
        self.ring_head = prod
        self.elem_size = 4
        self.curr_slot = 0
        self.rank = rank
        self.size = size
        self.tp   = tp
        self.sampler_per_runner = sampler_per_runner
        self.min_batch_per_rank = 16
        self.row_wise = row_wise
        self.slot_locks = None

        if self.ring_head == True:
            self.stream = torch.cuda.Stream()
            self.pinned_tensor = torch.full((self.batch, self.vocab), 0.1, dtype=torch.float32, pin_memory=True)
            self.slot_lock = ["/tmp/" + self.ring_name + "_" + str(i) + "_" + str(rank)  for i in range(ring_size)]
        else:
            self.stream = None
            self.pinned_tensor = None
            self.slot_lock = ["/tmp/" + self.ring_name + "_" + str(i) + "_" + str(rank // sampler_per_runner) for i in range(ring_size)]
            if self.row_wise == False:
                self.slot_locks = [["/tmp/" + self.ring_name + "_" + str(i) + "_" + str(r) for i in range(ring_size)] for r in range(self.tp)]
        self.shm, self.nel = self.create_shm()
        if self.row_wise == True:
            self.data_channel = np.ndarray((ring_size, self.batch, vocab), dtype=np.float32, buffer=self.shm.buf)
        else:
            self.data_channel = np.ndarray((ring_size, vocab * self.batch), dtype=np.float32, buffer=self.shm.buf)
        self.meta_channel = np.ndarray((ring_size,), dtype=np.uint64, buffer=self.nel.buf)
        self.data_channel.setflags(write=True)
        self.meta_channel.setflags(write=True)
        self.data_numel   = [0] * ring_size
        self.tag = 456
        
        # if self.ring_head == True:
        #     self.bench()
    
    def __str__(self) -> str:
        if self.row_wise == True:
            msg = f"BICL: {self.ring_name}={self.ring_size}x{self.batch}x{self.vocab}x{self.elem_size} Producer={self.ring_head} [{self.rank}/{self.size}]"
        else:
            msg = f"BICL: {self.ring_name}={self.ring_size}x{self.vocab}x{self.batch}x{self.elem_size} Producer={self.ring_head} [{self.rank}/{self.size}]"
        return msg
    
    def bench_row(self):
        logits = torch.empty((1024, self.vocab), dtype=torch.float32, device='cuda')
        start = self.rank * self.batch
        end = self.rank * self.batch + self.batch
        t0 = time.perf_counter()
        iteration = 100
        for i in range(iteration):
            if i == 1:
                t1 = time.perf_counter()
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            temp = self.pinned_tensor[start:end]
            temp.copy_(logits[start:end], non_blocking=True)
            torch.cuda.synchronize()
            logits_shm.copy_(temp)
        t2 = time.perf_counter()
        print(f"{CO_GREEN}[{self.rank}] --------------------- Benchmark: {(t2 - t0)/iteration * 1000:.2f}ms {(t2 - t1)/iteration * 1000:.2f}ms ---------------------{CO_RESET}")

        t0 = time.perf_counter()
        for i in range(iteration):
            if i == 1:
                t1 = time.perf_counter()
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            with torch.cuda.stream(self.stream):
                logits_shm.copy_(logits[start:end], non_blocking=True)
            self.stream.synchronize()
        t2 = time.perf_counter()
        print(f"{CO_GREEN}[{self.rank}] --------------------- Benchmark: {(t2 - t0)/iteration * 1000:.2f}ms {(t2 - t1)/iteration * 1000:.2f}ms ---------------------{CO_RESET}")

    def check_shm(self):
        while True:
            # The ring lock file must be cleaned up manually before the program starts.
            if os.path.exists(self.slot_lock[-1]):
                time.sleep(0.1)
                break
            else:
                time.sleep(0.5)

    def create_shm(self):
        shm = None
        if self.ring_head == False:
            self.check_shm()
        with open(self.ring_lock, "a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                try:
                    shm = shared_memory.SharedMemory(name=self.ring_name, create=False)
                    if shm.size != self.ring_size * self.slot_size * self.elem_size:
                        shm.close()
                        shm.unlink()
                        shm = shared_memory.SharedMemory(create=True, size=self.ring_size * self.slot_size * self.elem_size, name=self.ring_name)
                except FileNotFoundError:
                    shm = shared_memory.SharedMemory(create=True, size=self.ring_size * self.slot_size * self.elem_size, name=self.ring_name)
                try:
                    nel = shared_memory.SharedMemory(name=self.ring_meta, create=False)
                    if nel.size != self.ring_size * 8:
                        nel.close()
                        nel.unlink()
                        nel = shared_memory.SharedMemory(create=True, size=self.ring_size * 8, name=self.ring_meta)
                except FileNotFoundError:
                    nel = shared_memory.SharedMemory(create=True, size=self.ring_size * 8, name=self.ring_meta)
            finally:
                if self.ring_head == True:
                    for sl in self.slot_lock:
                        open(sl, "w").close()
                if self.ring_head == True:
                    self.slot_lock = [open(sl, 'r') for sl in self.slot_lock]
                    fcntl.flock(self.slot_lock[0], fcntl.LOCK_EX)
                else:
                    if self.row_wise == True:
                        self.slot_lock = [open(sl, 'r') for sl in self.slot_lock]
                    else:
                        self.slot_locks = [[open(sl, 'r') for sl in ll] for ll in self.slot_locks]
                        self.slot_lock  = self.slot_locks[self.rank//self.sampler_per_runner]
                fcntl.flock(lock_file, fcntl.LOCK_UN)
        
        return shm, nel
    
    def dump(self, logits):
        next_slot = (self.curr_slot + 1) % self.ring_size
        try:
            fcntl.flock(self.slot_lock[next_slot], fcntl.LOCK_EX)
        except Exception:
            raise RuntimeError(f"Failed to reserve the next slot!")
        
        if logits is None:
            self.meta_channel[self.curr_slot] = 0
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
            self.curr_slot = next_slot
            return

        shape = logits.shape
        if self.row_wise == True:
            batch_per_rank = max((shape[0] + self.tp - 1) // self.tp, self.min_batch_per_rank)
            start = self.rank * batch_per_rank
            if start >= shape[0]:
                self.meta_channel[self.curr_slot] = shape[0]
                fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
                self.curr_slot = next_slot
                return

            end   = min(start + batch_per_rank, shape[0])
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
        
            # logits_shm.copy_(logits[start:end], non_blocking=True)
            # torch.cuda.synchronize()
            
            with torch.cuda.stream(self.stream):
                logits_shm.copy_(logits[start:end], non_blocking=True)
            self.stream.synchronize()
        
            # temp = self.pinned_tensor[start:end]
            # with torch.cuda.stream(self.stream):
            #     temp.copy_(logits[start:end], non_blocking=True)
            # self.stream.synchronize()
            # logits_shm.copy_(temp)
            
            self.meta_channel[self.curr_slot] = shape[0]
        else:
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot])
            offset = self.rank*logits.numel()
            view_shm = logits_shm[offset:offset+logits.numel()].reshape(shape[0], shape[1])
            # t_s = time.perf_counter()
            with torch.cuda.stream(self.stream):
                view_shm.copy_(logits, non_blocking=True)
            self.stream.synchronize()
            # t_e = time.perf_counter()
            # if self.rank == 0:
            #     print(f"shape={view_shm.shape} t={t_e-t_s}")
            self.meta_channel[self.curr_slot] = shape[0] + (shape[1] << 32)
        fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
        self.curr_slot = next_slot
    
    def load(self):
        if self.row_wise == True:
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_SH)
            shape_0 = self.meta_channel[self.curr_slot]
            ret = None
            start, end = 0, 0
            if shape_0 > 0:
                batch_per_rank = max(int((shape_0 + self.tp - 1) // self.tp), self.min_batch_per_rank)
                offset = int(batch_per_rank * (self.rank // self.sampler_per_runner))
                batch_per_sampler = int((batch_per_rank + self.sampler_per_runner - 1) // self.sampler_per_runner)
                start = int(offset + batch_per_sampler * (self.rank % self.sampler_per_runner))
                
                end_1 = int(min(offset + batch_per_rank, shape_0))
                end   = min(end_1, start + batch_per_sampler)
                
                if end > start:
                    ret = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
            self.curr_slot = (self.curr_slot + 1) % self.ring_size
        else:
            for r in range(self.tp):
                fcntl.flock(self.slot_locks[r][self.curr_slot], fcntl.LOCK_SH)
                
            shape_0 = self.meta_channel[self.curr_slot] & 0xffffffff
            shape_1 = (self.meta_channel[self.curr_slot] & 0xffffffff00000000) >> 32
            ret = None
            start, end = 0, 0
            if shape_1 > 0:
                batch_per_rank = max(int((shape_1 + self.tp - 1) // self.tp), self.min_batch_per_rank)
                offset = int(batch_per_rank * (self.rank // self.sampler_per_runner))
                batch_per_sampler = int((batch_per_rank + self.sampler_per_runner - 1) // self.sampler_per_runner)
                start = int(offset + batch_per_sampler * (self.rank % self.sampler_per_runner))
                
                end_1 = int(min(offset + batch_per_rank, shape_1))
                end   = min(end_1, start + batch_per_sampler)
                if end > start:
                    ret = torch.from_numpy(self.data_channel[self.curr_slot][0:shape_0*shape_1*self.tp]).reshape(self.vocab, -1)[:, start:end]
            for r in range(self.tp):
                fcntl.flock(self.slot_locks[r][self.curr_slot], fcntl.LOCK_UN)
            self.curr_slot = (self.curr_slot + 1) % self.ring_size
        return ret, start, end
    
    
class BICT:
    def __init__(self, ring_name, ring_size, batch, vocab, ring_lock, prod, rank, size, tp, sampler_per_runner, row_wise=True):
        # batch = max(1024, batch)
        slot_size = batch * vocab
        # self.ring_name = "sipipe_hidden"
        self.ring_name = ring_name
        self.ring_meta = self.ring_name + "_meta"
        self.ring_size = ring_size
        self.batch = batch
        self.vocab = vocab
        self.slot_size = slot_size
        self.ring_lock = ring_lock
        self.ring_head = prod
        self.elem_size = 4
        self.curr_slot = 0
        self.rank = rank
        self.size = size
        self.tp   = tp
        self.sampler_per_runner = sampler_per_runner
        self.min_batch_per_rank = 16
        self.row_wise = row_wise
        self.slot_locks = None

        if self.ring_head == True:
            self.stream = torch.cuda.Stream()
            self.pinned_tensor = torch.full((self.batch, self.vocab), 0.1, dtype=torch.float32, pin_memory=True)
            self.slot_lock = ["/tmp/" + self.ring_name + "_" + str(i) + "_" + str(rank)  for i in range(ring_size)]
        else:
            self.stream = None
            self.pinned_tensor = None
            self.slot_lock = ["/tmp/" + self.ring_name + "_" + str(i) + "_" + str(rank // sampler_per_runner) for i in range(ring_size)]
            if self.row_wise == False:
                self.slot_locks = [["/tmp/" + self.ring_name + "_" + str(i) + "_" + str(r) for i in range(ring_size)] for r in range(self.tp)]
        self.shm, self.nel = self.create_shm()
        if self.row_wise == True:
            self.data_channel = np.ndarray((ring_size, self.batch, vocab), dtype=np.float32, buffer=self.shm.buf)
        else:
            self.data_channel = np.ndarray((ring_size, vocab * self.batch), dtype=np.float32, buffer=self.shm.buf)
        self.meta_channel = np.ndarray((ring_size,), dtype=np.uint64, buffer=self.nel.buf)
        self.data_channel.setflags(write=True)
        self.meta_channel.setflags(write=True)
        self.data_numel   = [0] * ring_size
        self.tag = 456
        
        # if self.ring_head == True:
        #     self.bench()
    
    def __str__(self) -> str:
        if self.row_wise == True:
            msg = f"BICL: {self.ring_name}={self.ring_size}x{self.batch}x{self.vocab}x{self.elem_size} Producer={self.ring_head} [{self.rank}/{self.size}]"
        else:
            msg = f"BICL: {self.ring_name}={self.ring_size}x{self.vocab}x{self.batch}x{self.elem_size} Producer={self.ring_head} [{self.rank}/{self.size}]"
        return msg
    
    def bench_row(self):
        logits = torch.empty((1024, self.vocab), dtype=torch.float32, device='cuda')
        start = self.rank * self.batch
        end = self.rank * self.batch + self.batch
        t0 = time.perf_counter()
        iteration = 100
        for i in range(iteration):
            if i == 1:
                t1 = time.perf_counter()
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            temp = self.pinned_tensor[start:end]
            temp.copy_(logits[start:end], non_blocking=True)
            torch.cuda.synchronize()
            logits_shm.copy_(temp)
        t2 = time.perf_counter()
        print(f"{CO_GREEN}[{self.rank}] --------------------- Benchmark: {(t2 - t0)/iteration * 1000:.2f}ms {(t2 - t1)/iteration * 1000:.2f}ms ---------------------{CO_RESET}")

        t0 = time.perf_counter()
        for i in range(iteration):
            if i == 1:
                t1 = time.perf_counter()
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            with torch.cuda.stream(self.stream):
                logits_shm.copy_(logits[start:end], non_blocking=True)
            self.stream.synchronize()
        t2 = time.perf_counter()
        print(f"{CO_GREEN}[{self.rank}] --------------------- Benchmark: {(t2 - t0)/iteration * 1000:.2f}ms {(t2 - t1)/iteration * 1000:.2f}ms ---------------------{CO_RESET}")

    def check_shm(self):
        while True:
            # The ring lock file must be cleaned up manually before the program starts.
            if os.path.exists(self.slot_lock[-1]):
                time.sleep(0.1)
                break
            else:
                time.sleep(0.5)

    def create_shm(self):
        shm = None
        if self.ring_head == False:
            self.check_shm()
        with open(self.ring_lock, "a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                try:
                    shm = shared_memory.SharedMemory(name=self.ring_name, create=False)
                    if shm.size != self.ring_size * self.slot_size * self.elem_size:
                        shm.close()
                        shm.unlink()
                        shm = shared_memory.SharedMemory(create=True, size=self.ring_size * self.slot_size * self.elem_size, name=self.ring_name)
                except FileNotFoundError:
                    shm = shared_memory.SharedMemory(create=True, size=self.ring_size * self.slot_size * self.elem_size, name=self.ring_name)
                try:
                    nel = shared_memory.SharedMemory(name=self.ring_meta, create=False)
                    if nel.size != self.ring_size * 8:
                        nel.close()
                        nel.unlink()
                        nel = shared_memory.SharedMemory(create=True, size=self.ring_size * 8, name=self.ring_meta)
                except FileNotFoundError:
                    nel = shared_memory.SharedMemory(create=True, size=self.ring_size * 8, name=self.ring_meta)
            finally:
                if self.ring_head == True:
                    for sl in self.slot_lock:
                        open(sl, "w").close()
                if self.ring_head == True:
                    self.slot_lock = [open(sl, 'r') for sl in self.slot_lock]
                    fcntl.flock(self.slot_lock[0], fcntl.LOCK_EX)
                else:
                    if self.row_wise == True:
                        self.slot_lock = [open(sl, 'r') for sl in self.slot_lock]
                    else:
                        self.slot_locks = [[open(sl, 'r') for sl in ll] for ll in self.slot_locks]
                        self.slot_lock  = self.slot_locks[self.rank//self.sampler_per_runner]
                fcntl.flock(lock_file, fcntl.LOCK_UN)
        
        return shm, nel
    
    def dump(self, logits):
        next_slot = (self.curr_slot + 1) % self.ring_size
        try:
            fcntl.flock(self.slot_lock[next_slot], fcntl.LOCK_EX)
        except Exception:
            raise RuntimeError(f"Failed to reserve the next slot!")
        
        if logits is None:
            self.meta_channel[self.curr_slot] = 0
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
            self.curr_slot = next_slot
            return

        shape = logits.shape
        if self.row_wise == True:
            batch_per_rank = max((shape[0] + self.tp - 1) // self.tp, self.min_batch_per_rank)
            start = self.rank * batch_per_rank
            if start >= shape[0]:
                self.meta_channel[self.curr_slot] = shape[0]
                fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
                self.curr_slot = next_slot
                return

            end   = min(start + batch_per_rank, shape[0])
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            
            with torch.cuda.stream(self.stream):
                logits_shm.copy_(logits[start:end], non_blocking=True)
            self.stream.synchronize()
            
            self.meta_channel[self.curr_slot] = shape[0]
        else:
            logits_shm = torch.from_numpy(self.data_channel[self.curr_slot])
            offset = self.rank*logits.numel()
            view_shm = logits_shm[offset:offset+logits.numel()].reshape(shape[0], shape[1])
            # t_s = time.perf_counter()
            with torch.cuda.stream(self.stream):
                view_shm.copy_(logits, non_blocking=True)
            self.stream.synchronize()
            # t_e = time.perf_counter()
            # if self.rank == 0:
            #     print(f"shape={view_shm.shape} t={t_e-t_s}")
            self.meta_channel[self.curr_slot] = shape[0] + (shape[1] << 32)
        fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
        self.curr_slot = next_slot
    
    def load(self):
        if self.row_wise == True:
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_SH)
            shape_0 = self.meta_channel[self.curr_slot]
            ret = None
            start, end = 0, 0
            if shape_0 > 0:
                batch_per_rank = max(int((shape_0 + self.tp - 1) // self.tp), self.min_batch_per_rank)
                offset = int(batch_per_rank * (self.rank // self.sampler_per_runner))
                batch_per_sampler = int((batch_per_rank + self.sampler_per_runner - 1) // self.sampler_per_runner)
                start = int(offset + batch_per_sampler * (self.rank % self.sampler_per_runner))
                
                end_1 = int(min(offset + batch_per_rank, shape_0))
                end   = min(end_1, start + batch_per_sampler)
                
                if end > start:
                    ret = torch.from_numpy(self.data_channel[self.curr_slot][start:end])
            
            fcntl.flock(self.slot_lock[self.curr_slot], fcntl.LOCK_UN)
            self.curr_slot = (self.curr_slot + 1) % self.ring_size
        else:
            for r in range(self.tp):
                fcntl.flock(self.slot_locks[r][self.curr_slot], fcntl.LOCK_SH)
                
            shape_0 = self.meta_channel[self.curr_slot] & 0xffffffff
            shape_1 = (self.meta_channel[self.curr_slot] & 0xffffffff00000000) >> 32
            ret = None
            start, end = 0, 0
            if shape_0 > 0:
                batch_per_rank = max(int((shape_0 + self.tp - 1) // self.tp), self.min_batch_per_rank)
                offset = int(batch_per_rank * (self.rank // self.sampler_per_runner))
                batch_per_sampler = int((batch_per_rank + self.sampler_per_runner - 1) // self.sampler_per_runner)
                start = int(offset + batch_per_sampler * (self.rank % self.sampler_per_runner))
                
                end_1 = int(min(offset + batch_per_rank, shape_0))
                end   = min(end_1, start + batch_per_sampler)
                if end > start:
                    ret = torch.from_numpy(self.data_channel[self.curr_slot][0:shape_0*shape_1*self.tp]).reshape(shape_0, -1)[start:end,:]
            for r in range(self.tp):
                fcntl.flock(self.slot_locks[r][self.curr_slot], fcntl.LOCK_UN)
            self.curr_slot = (self.curr_slot + 1) % self.ring_size
        return ret, start, end

class BICOClientTCP:
    """
    BICOClient connects to a BICOServer over TCP and sends pickled Python objects.

    Attributes:
        server_ip (str): IP address of the server.
        server_port (int): Port number of the server.
        sock (socket.socket): TCP socket connected to the server.
    """
    def __init__(self, server_ip, server_port):
        self.server_ip = server_ip
        self.server_port = server_port
        self.sock = None
        self.connect()

    def connect(self):
        self.sock = socket.create_connection((self.server_ip, self.server_port))
        logger.info(f"{CO_GREEN}Connected to {self.server_ip}:{self.server_port}{CO_RESET}")

    def send(self, obj):
        """
        Sends a serialized Python object to the server.

        Args:
            obj (any): The Python object to send.
        """
        data = pickle.dumps(obj)
        length = len(data).to_bytes(4, byteorder='big')
        self.sock.sendall(length + data)
        
class BICOClientZMQ:
    def __init__(self, server_ip, server_port):
        self.server_ip = server_ip
        self.server_port = server_port
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.DEALER)
        self.socket.linger = 0 
        self.socket.connect(f"tcp://{self.server_ip}:{self.server_port}")
        logger.info(f"{CO_GREEN}[BICO Client] Connected to tcp://{self.server_ip}:{self.server_port}{CO_RESET}")

    def send(self, obj):
        data = pickle.dumps(obj)
        self.socket.send(data)

    def close(self):
        self.socket.close()
        
class BICOServerTCP:
    """
    BICOServer accepts connections from multiple BICOClients and dispatches received objects into internal queues.

    Attributes:
        server_ip (str): IP address to bind the server.
        server_port (int): Port number to listen on.
        concurrency (int): Number of client queues (worker threads).
        queues (List[Queue]): One queue per client connection slot.
    """
    def __init__(self, server_ip, server_port, concurrency):
        self.server_ip   = server_ip
        self.server_port = server_port
        self.concurrency = concurrency
        self.queues      = [queue.Queue(64) for _ in range(concurrency)]
        self.sock        = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.running     = True
        self.threads     = []
        self.dispatch_th = None
        self.connid_lock = threading.Lock()
        self.next_connid = 0
        self.sock.bind((self.server_ip, self.server_port))
        self.sock.listen(concurrency)
        self.dispatch()
        
        logger.info(f"{CO_GREEN}[BICO Server] Started on {self.server_ip}:{self.server_port} with {self.concurrency} concurrency{CO_RESET}")

    def dispatch(self):
        """Starts a background thread to accept and handle incoming client connections."""

        def handle_client(conn, conn_id):
            """Receives and deserializes data from a client, pushing it into the appropriate queue."""
            try:
                while self.running:
                    length_data = conn.recv(4)
                    if not length_data:
                        break
                    length = int.from_bytes(length_data, byteorder='big')
                    data = b''
                    while len(data) < length:
                        chunk = conn.recv(length - len(data))
                        if not chunk:
                            break
                        data += chunk
                    obj = pickle.loads(data)
                    self.queues[conn_id].put(obj)
            except Exception as e:
                logger.info(f"{CO_GREEN}[Server] Client handler error: {e}{CO_RESET}")
            finally:
                conn.close()

        def accept_loop():
            while self.running:
                try:
                    conn, addr = self.sock.accept()
                    with self.connid_lock:
                        conn_id = self.next_connid % self.concurrency
                        self.next_connid += 1
                    t = threading.Thread(target=handle_client, args=(conn, conn_id), daemon=True)
                    t.start()
                    self.threads.append(t)
                except Exception as e:
                    if self.running:
                        logger.info(f"{CO_GREEN}[Server] Accept error: {e}{CO_RESET}")

        self.dispatch_th = threading.Thread(target=accept_loop, daemon=True)
        self.dispatch_th.start()

    def pull(self, idx):
        """
        Blocks until a message is received on the specified queue.

        Args:
            idx (int): Queue index to pull from.
        Returns:
            The received object.
        """
        return self.queues[idx].get()

    def close(self):
        self.running = False
        self.sock.close()

class BICOServerZMQ:
    def __init__(self, server_ip, server_port, concurrency):
        self.server_ip = server_ip
        self.server_port = server_port
        self.concurrency = concurrency
        self.queues = [queue.Queue(1024) for _ in range(concurrency)]
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.ROUTER)
        self.socket.linger = 0  
        self.socket.bind(f"tcp://{self.server_ip}:{self.server_port}")
        self.running = True
        self.lock = threading.Lock()
        self.client_id_to_queue_idx = {}
        self.next_queue_idx = 0

        self.thread = threading.Thread(target=self._recv_loop, daemon=True)
        self.thread.start()
        logger.info(f"{CO_GREEN}[Server] Started on tcp://{self.server_ip}:{self.server_port} with concurrency {self.concurrency}{CO_RESET}")

    def _recv_loop(self):
        poller = zmq.Poller()
        poller.register(self.socket, zmq.POLLIN)

        while self.running:
            socks = dict(poller.poll(1000))
            if self.socket in socks and socks[self.socket] == zmq.POLLIN:
                try:
                    msg = self.socket.recv_multipart()
                    if len(msg) < 2:
                        logger.warning(f"{CO_GREEN}[Server] Invalid message{CO_RESET}")
                        continue
                    identity = msg[0]
                    data = msg[-1]

                    with self.lock:
                        if identity not in self.client_id_to_queue_idx:
                            idx = self.next_queue_idx
                            self.client_id_to_queue_idx[identity] = idx
                            self.next_queue_idx = (self.next_queue_idx + 1) % self.concurrency
                        else:
                            idx = self.client_id_to_queue_idx[identity]

                    obj = pickle.loads(data)
                    self.queues[idx].put(obj)

                except Exception as e:
                    logger.error(f"{CO_GREEN}[Server] recv_loop error: {e}{CO_RESET}")

    def pull(self, idx):
        return self.queues[idx].get()

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.socket.close()
        self.context.term()
        
BICOClient = BICOClientZMQ
BICOServer = BICOServerZMQ
        
class SAT:
    def __init__(self, dev_group, cpu_group, rank, hidden, aggressive, align=8):
        self.dev_group = dev_group
        self.cpu_group = cpu_group
        self.align = align
        self.hidden = hidden
        self.aggressive = aggressive
        self.num_recv = -1
        self.num_send = -1
        self.rank = rank
        
        self.dst = get_pp_group().ranks[(get_pp_group().rank_in_group + 1) % get_pp_group().world_size]
        self.src = get_pp_group().ranks[(get_pp_group().rank_in_group - 1) % get_pp_group().world_size]
        
        self.PP = get_pp_group()
        
        self.req_send = []
        self.req_recv = []
        self.asy_recv = Queue()
        
        self.keys = []
        self.dtype = None
        self.device = None
        
        self.tag = 10000000 
        self.send_round = 0
        self.recv_round = 0
    
    def align_batch(self, batch):
        if batch <= 0:
            raise RuntimeError(f"[{self.rank}] batch size cannot be {batch}")
        elif batch == 1:
            return 1
        elif batch == 2:
            return 2
        elif batch  <= 4:
            return 4
        elif batch <= 8:
            return 8
        else:
            ret = int((batch + self.align - 1) // self.align * self.align)
            assert ret >= 8
            return ret

    def send_object(self, obj, dst) -> None:
        """Send the input object list to the destination rank."""
        """NOTE: `dst` is the local rank of the destination rank."""

        assert dst < self.PP.world_size, f"Invalid dst rank ({dst})"

        assert dst != self.PP.rank_in_group, (
            "Invalid destination rank. Destination rank is the same "
            "as the current rank.")

        # Serialize object to tensor and get the size as well
        object_tensor = torch.frombuffer(pickle.dumps(obj), dtype=torch.uint8)

        size_tensor = torch.tensor([object_tensor.numel()],
                                   dtype=torch.long,
                                   device="cpu")

        # Send object size

        torch.distributed.send(size_tensor,
                               dst=self.PP.ranks[dst],
                               group=self.PP.cpu_group,
                               tag=self.tag)

        # Send object
        torch.distributed.send(object_tensor,
                               dst=self.PP.ranks[dst],
                               group=self.PP.cpu_group,
                               tag=self.tag)

        return None 

    def recv_object(self, src: int): 
        """Receive the input object list from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""

        assert src < self.PP.world_size, f"Invalid src rank ({src})"

        assert src != self.PP.rank_in_group, (
            "Invalid source rank. Source rank is the same as the current rank."
        )

        size_tensor = torch.empty(1, dtype=torch.long, device="cpu")

        # Receive object size
        rank_size = torch.distributed.recv(size_tensor,
                                           src=self.PP.ranks[src],
                                           group=self.PP.cpu_group,
                                           tag=self.tag)

        # Tensor to receive serialized objects into.
        object_tensor = torch.empty(  # type: ignore[call-overload]
            size_tensor.item(),  # type: ignore[arg-type]
            dtype=torch.uint8,
            device="cpu")

        rank_object = torch.distributed.recv(object_tensor,
                                             src=self.PP.ranks[src],
                                             group=self.PP.cpu_group,
                                             tag=self.tag)

        assert rank_object == rank_size, (
            "Received object sender rank does not match the size sender rank.")

        obj = pickle.loads(object_tensor.numpy().tobytes())

        return obj

    def send_tensor_dict(
        self,
        tensor_dict: Dict[str, Union[torch.Tensor, Any]],
        dst: Optional[int] = None,
        all_gather_group = None,
    ) -> Optional[Dict[str, Union[torch.Tensor, Any]]]:
        """Send the input tensor dictionary.
        NOTE: `dst` is the local rank of the source rank.
        """
        # Bypass the function if we are using only 1 GPU.
        if not torch.distributed.is_initialized() or self.PP.world_size == 1:
            return tensor_dict

        all_gather_size = (1 if all_gather_group is None else
                           all_gather_group.world_size)
        all_gather_rank = (0 if all_gather_group is None else
                           all_gather_group.rank_in_group)

        group = self.PP.device_group
        metadata_group = self.PP.cpu_group

        if dst is None:
            dst = (self.PP.rank_in_group + 1) % self.PP.world_size
        assert dst < self.PP.world_size, f"Invalid dst rank ({dst})"

        metadata_list: List[Tuple[Any, Any]] = []
        assert isinstance(
            tensor_dict,
            dict), f"Expecting a dictionary, got {type(tensor_dict)}"
        metadata_list, tensor_list = _split_tensor_dict(tensor_dict)
        # `metadata_list` lives in CPU memory.
        # `send_object_list` has serialization & deserialization,
        # all happening on CPU. Therefore, we can use the CPU group.
        self.send_object(metadata_list, dst=dst)
        for tensor in tensor_list:
            if tensor.numel() == 0:
                # Skip sending empty tensors.
                continue

            # send-allgather: send only a slice, then do allgather.
            if (all_gather_group is not None
                    and tensor.numel() % all_gather_size == 0):
                tensor = tensor.reshape(all_gather_size, -1)[all_gather_rank]

            if tensor.is_cpu:
                # use metadata_group for CPU tensors
                torch.distributed.send(tensor,
                                       dst=self.PP.ranks[dst],
                                       group=metadata_group,
                                       tag=self.tag)
            else:
                # use group for GPU tensors
                torch.distributed.send(tensor,
                                       dst=self.PP.ranks[dst],
                                       group=group,
                                       tag=self.tag)
        return None

    def recv_tensor_dict(
        self,
        src: Optional[int] = None,
        all_gather_group = None,
    ) -> Optional[Dict[str, Union[torch.Tensor, Any]]]:
        """Recv the input tensor dictionary.
        NOTE: `src` is the local rank of the source rank.
        """
        # Bypass the function if we are using only 1 GPU.
        if not torch.distributed.is_initialized() or self.PP.world_size == 1:
            return None

        all_gather_size = (1 if all_gather_group is None else
                           all_gather_group.world_size)
        all_gather_rank = (0 if all_gather_group is None else
                           all_gather_group.rank_in_group)

        group = self.PP.device_group
        metadata_group = self.PP.cpu_group

        if src is None:
            src = (self.PP.rank_in_group - 1) % self.PP.world_size
        assert src < self.PP.world_size, f"Invalid src rank ({src})"

        recv_metadata_list = self.recv_object(src=src)
        tensor_dict: Dict[str, Any] = {}
        for key, value in recv_metadata_list:
            if isinstance(value, TensorMetadata):
                tensor = torch.empty(value.size,
                                     dtype=value.dtype,
                                     device=value.device)
                if tensor.numel() == 0:
                    # Skip broadcasting empty tensors.
                    tensor_dict[key] = tensor
                    continue

                # send-allgather: send only a slice, then do allgather.
                use_all_gather = (all_gather_group is not None
                                  and tensor.numel() % all_gather_size == 0)

                if use_all_gather:
                    orig_shape = tensor.shape
                    tensor = tensor.reshape(all_gather_size,
                                            -1)[all_gather_rank]

                if tensor.is_cpu:
                    # use metadata_group for CPU tensors
                    torch.distributed.recv(tensor,
                                           src=self.PP.ranks[src],
                                           group=metadata_group,
                                           tag=self.tag)
                else:
                    # use group for GPU tensors
                    torch.distributed.recv(tensor,
                                           src=self.PP.ranks[src],
                                           group=group,
                                           tag=self.tag)
                if use_all_gather:
                    # do the allgather
                    tensor = all_gather_group.all_gather(  # type: ignore
                        tensor, dim=0)
                    tensor = tensor.reshape(orig_shape)

                tensor_dict[key] = tensor
            else:
                tensor_dict[key] = value
        return tensor_dict
    
    def send_tensors(self, tensors, batch):
        # Fallback to vLLM's send_tensor_dict
        if self.aggressive == False:
            return get_pp_group().send_tensor_dict(tensors)
        
        # shape = [t.shape for t in tensors.values()]
        # logger.info(f'[{get_pp_group().rank}] [{self.counter_send}] [{batch}] Send tensors: {shape}')
        # self.counter_send = self.counter_send + 1
        
        batch = self.align_batch(batch)
        if self.num_send > 0: # Fast path
            if len(self.req_send) > 0:
                for req in self.req_send:
                    req.wait()
            
            self.req_send = []
            if self.num_send != len(tensors):
                raise RuntimeError(f"[{self.rank}] {self.num_send} are expected, but {len(tensors)} will be sent!")
            for k, v in tensors.items():
                self.req_send.append(torch.distributed.isend(v, self.dst, self.dev_group, tag=self.tag+self.send_round))
                self.send_round += 1
        else: # Slow path
            self.num_send = len(tensors)
            self.send_tensor_dict(tensors)
            
            
    def recv_tensors(self, batch):
        # Fallback to vLLM's recv_tensor_dict
        if self.aggressive == False:
            return self.recv_tensor_dict()
        
        tensors = {}
        batch = self.align_batch(batch)
        if self.num_recv > 0: # Fast path
            self.req_recv = []
            for key in self.keys:
                tensor = torch.empty((batch, self.hidden),
                                     dtype=self.dtype,
                                     device=self.device)
                tensors[key] = tensor
                self.req_recv.append(torch.distributed.irecv(tensor, self.src, self.dev_group, tag=self.tag+self.recv_round))
                self.recv_round += 1
            for req in self.req_recv:
                req.wait()
        else: # Slow path
            tensors = self.recv_tensor_dict()
            self.num_recv = len(tensors)
            self.keys = list(tensors.keys())
            self.dtype = tensors[self.keys[0]].dtype
            self.device = tensors[self.keys[0]].device
        
        return tensors
    
    def recv_start(self, batch):
        if self.aggressive == False:
            return
        
        tensors = {}
        batch = self.align_batch(batch)
        if self.num_recv > 0: # Fast path
            req_recv = []
            for key in self.keys:
                tensor = torch.empty((batch, self.hidden), dtype=self.dtype, device=self.device)
                tensors[key] = tensor
                req_recv.append(torch.distributed.irecv(tensor, self.src, self.dev_group, tag=self.tag+self.recv_round))
                self.recv_round += 1
            self.asy_recv.put((req_recv, tensors))
            
        # shape = [t.shape for t in tensors.values()]
        # logger.info(f'ready: [{get_pp_group().rank}] [{self.counter_recv}] [{batch}] alloc tensors: {shape}')
            
    def recv_do(self, batch):
        # Fallback to vLLM's recv_tensor_dict
        if self.aggressive == False:
            return get_pp_group().recv_tensor_dict()
        
        tensors = {}
        batch = self.align_batch(batch)
        if self.num_recv > 0: # Fast path
            req_recv, tensors = self.asy_recv.get()
            
            if len(req_recv) != self.num_recv:
                raise RuntimeError(f"{self.num_recv} pending requests were expected, but {len(req_recv)} were found!")
                
            for req in req_recv:
                req.wait()
        else: # Slow path
            tensors = self.recv_tensor_dict()
            self.num_recv = len(tensors)
            self.keys = list(tensors.keys())
            self.dtype = tensors[self.keys[0]].dtype
            self.device = tensors[self.keys[0]].device
            
        # shape = [t.shape for t in tensors.values()]
        # logger.info(f'[{get_pp_group().rank}] [{self.counter_recv}] [{batch}] recv tensors: {shape}')
        # self.counter_recv = self.counter_recv + 1
        
        return tensors
