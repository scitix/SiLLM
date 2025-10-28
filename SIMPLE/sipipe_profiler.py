import os
import time

import vllm.sipipe_config as sipipe

class Profiler:
    """
    A lightweight file-based performance profiler for recording timing checkpoints.

    This class is designed to log elapsed time between checkpoints (laps) into a log file,
    making it useful for analyzing performance characteristics of code segments.
    It supports:
      - Resetting and starting a timing session
      - Recording intermediate laps and computing durations
      - Dumping timing data with or without messages
      - Zero-padding data for alignment
      - Logging debug messages with flush support
    The log file is written to a directory based on environment variables or fallback paths.
    """
    def __init__(self, name):
        # Initialize the profiler with a specified log file name
        self.homepath = os.getenv("HOMEPATH")
        self.username = sipipe.username
        if self.homepath is None:
            # Determine fallback home path if HOMEPATH is not set
            if os.path.exists("/scratch/" + self.username) is True:
                self.homepath = "/scratch/" + self.username
            else:
                self.homepath = "/volume/" + self.username
        elif os.path.exists(self.homepath) is False:
            raise RuntimeError(f"HOMEPATH={self.homepath} does not exist")
        self.log_path = self.homepath + "/" + name + ".txt"
        
        with open(self.log_path, "w") as f:
            f.write("")
        
        self.fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        
        self.tpc = [None for _ in range(32)]
        self.tpc_idx = 0
        
        self.base_time = 1744000000
        
    def __del__(self):
        if self.fd is not None:
            os.close(self.fd)
            
    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        
    def reset(self):
        # Record the starting timestamp relative to base_time
        self.tpc[0] = round(time.time() - self.base_time, 6)
        self.tpc_idx = 1
    
    def lap(self):
        # Record a new timestamp and compute elapsed time since previous checkpoint
        self.tpc[self.tpc_idx+1] = round(time.time() - self.base_time, 6)
        self.tpc[self.tpc_idx] = round((self.tpc[self.tpc_idx+1] - self.tpc[self.tpc_idx-1]) * 1000, 3)
        self.tpc_idx += 2
    
    def dump(self):
        # Dump current timing data to the log file
        os.write(self.fd, ("  ".join(map(str, self.tpc[:self.tpc_idx])) + "\n").encode())
        
    def dump_msg(self, msg):
        # Dump current timing data along with a custom message
        os.write(self.fd, ("  ".join(map(str, self.tpc[:self.tpc_idx])) + " " + str(msg) + "\n").encode())
        
    def dump_padded(self, boundary):
        # Pad timing data to the given boundary and dump to the log file
        for i in range(self.tpc_idx, 2*boundary, 2):
            self.tpc[i] = 0
            self.tpc[i+1] = self.tpc[self.tpc_idx-1]
        self.tpc_idx = 2*boundary-1
        os.write(self.fd, ("  ".join(map(str, self.tpc[:self.tpc_idx])) + "\n").encode())
    
    def debug(self, msg):
        # Write a debug message to the log file and flush the output
        os.write(self.fd, (str(msg) + "\n").encode())
        os.fdatasync(self.fd)


###############################################################################################
num_tokens, num_prompt_tokens = 0, 0
prev = None

def show_tput(outputs, logger):
    """
    Periodically logs token throughput during generation.

    This function accumulates the number of generated tokens and, if more than
    0.5 seconds have elapsed since the last log, calculates and logs the current
    throughput (tokens per second) using the provided logger. It resets counters
    after each log to enable periodic reporting.

    Parameters:
        outputs: An object containing the latest generation outputs with new_token_ids.
        logger:  A logging object used to record throughput information.
    """
    global num_tokens, num_prompt_tokens, prev
    if prev is None:
        prev = time.perf_counter()
        return

    for o in outputs.outputs:
        num_tokens += len(o.new_token_ids)
        # if o.new_prompt_logprobs_tensors is not None:
        #     num_prompt_tokens = o.new_prompt_logprobs_tensors.logprobs.numel()
        

    curr = time.perf_counter()
    if curr - prev > 0.5:
        logger.info(f"Throughput: {round((num_tokens+num_prompt_tokens)/(curr-prev), 2):8.2f} Tokens/sec")
        num_tokens = 0
        num_prompt_tokens = 0
        prev = curr
###############################################################################################
