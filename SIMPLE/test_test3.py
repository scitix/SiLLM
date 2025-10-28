import os, time, torch
# os.environ["OMP_NUM_THREADS"] = "32"
# os.environ["MKL_NUM_THREADS"] = "32"
# os.environ["OMP_PROC_BIND"]   = "close"
# os.environ["OMP_PLACES"]      = "cores"
# os.environ["OMP_DYNAMIC"]     = "FALSE"
# os.environ["MKL_DYNAMIC"]     = "FALSE"
# torch.set_num_threads(32)
# torch.set_num_interop_threads(1)

B, V = 24, 32768
x = torch.randn(B, V, dtype=torch.float32)          # [B,V]
dst = torch.empty(V, B, dtype=x.dtype)              # 预分配目标

def transpose_blocked(src, dst, br=256, bc=256):
    V, B = dst.shape
    for i in range(0, V, br):
        r = min(br, V - i)
        for j in range(0, B, bc):
            c = min(bc, B - j)
            dst[i:i+r, j:j+c].copy_(src[j:j+c, i:i+r].t())
    return dst

def transpose_blocked2(src):
    return src.transpose(0, 1)

# 预热 + 预触页
dst.zero_()
for _ in range(3): transpose_blocked(x, dst)

t0 = time.perf_counter()
for _ in range(30):
    # transpose_blocked(x, dst)
    transpose_blocked2(x)
t1 = time.perf_counter()
print("blocked transpose avg ms:", (t1 - t0)*1e3/30)
