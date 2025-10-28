# benchmark_hot_gather_cpu_gpu.py
import time
import argparse
import torch

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def bench(fn, iters=200, warmup=20, synchronize=False):
    # 预热
    for _ in range(warmup):
        fn()
    if synchronize:
        sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if synchronize:
        sync()
    t1 = time.perf_counter()
    return (t1 - t0) * 1e3 / iters  # ms per iter

def make_inputs(B, V, K, dtype, device, sort_hot=True):
    logits = torch.randn(B, V, device=device, dtype=dtype).contiguous()
    hot_ids = torch.randperm(V, device=device)[:K]
    if sort_hot:
        hot_ids = hot_ids.sort().values
    return logits, hot_ids

def gpu_cases(B, V, K, dtype, iters):
    device='cuda'
    logits, hot = make_inputs(B, V, K, dtype, device)

    def f_is():
        return torch.index_select(logits, 1, hot)

    def f_tr():
        lt = logits.transpose(0, 1).contiguous()     # [V,B]
        y  = torch.index_select(lt, 0, hot)          # [K,B]
        return y.transpose(0, 1).contiguous()        # [B,K]

    def f_ga():
        idx = hot.unsqueeze(0).expand(B, -1)         # [B,K]
        return torch.gather(logits, 1, idx)          # [B,K]

    t_is = bench(f_is, iters, synchronize=True)
    t_tr = bench(f_tr, iters, synchronize=True)
    t_ga = bench(f_ga, iters, synchronize=True)
    return t_is, t_tr, t_ga

def cpu_cases(B, V, K, dtype, iters):
    device='cpu'
    logits, hot = make_inputs(B, V, K, dtype, device)

    def f_is():
        return torch.index_select(logits, 1, hot)

    def f_tr():
        lt = logits.transpose(0, 1).contiguous()
        y  = torch.index_select(lt, 0, hot)
        return y.transpose(0, 1).contiguous()

    def f_ga():
        idx = hot.unsqueeze(0).expand(B, -1)
        return torch.gather(logits, 1, idx)

    # CPU 不需要显式同步
    t_is = bench(f_is, iters, synchronize=False)
    t_tr = bench(f_tr, iters, synchronize=False)
    t_ga = bench(f_ga, iters, synchronize=False)
    return t_is, t_tr, t_ga

def lm_head_submatrix_cases(B, V, K, d, dtype, iters, device):
    # 对比“直接算子表 logits”的方案： logits_hot = h @ W_out[hot]^T (+bias)
    torch.manual_seed(0)
    h = torch.randn(B, d, device=device, dtype=dtype).contiguous()
    W = torch.randn(V, d, device=device, dtype=dtype).contiguous()
    b = torch.randn(V, device=device, dtype=dtype).contiguous()
    hot = torch.randperm(V, device=device)[:K].sort().values

    # 传统：先 full 再抽列（仅用于对照；实际很重）
    def f_full_then_select():
        full = h @ W.t()
        full = full + b
        return torch.index_select(full, 1, hot)

    # 子表投影：只取 W[hot] 做一次较小 GEMM（推荐）
    W_hot = W.index_select(0, hot).contiguous()  # [K,d]
    b_hot = b.index_select(0, hot).contiguous()  # [K]

    def f_submatrix():
        out = h @ W_hot.t() + b_hot
        return out

    # 计时
    t_sub = bench(f_submatrix, iters, synchronize=(device=='cuda'))
    # 可选：为了公平也测 full->select（成本极高，默认关闭）
    # t_full = bench(f_full_then_select, iters, synchronize=(device=='cuda'))
    # return t_sub, t_full
    return t_sub

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=21)
    ap.add_argument("--V", type=int, default=152064)
    ap.add_argument("--K", type=int, default=32768)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--lm_head", action="store_true", help="额外对比子表投影方案")
    ap.add_argument("--d", type=int, default=4096, help="LM head hidden dim (only when --lm_head)")
    args = ap.parse_args()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    print(f"Settings: B={args.B}, V={args.V}, K={args.K}, dtype={args.dtype}, iters={args.iters}")
    print("-"*72)

    # GPU
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t_is_g, t_tr_g, t_ga_g = gpu_cases(args.B, args.V, args.K, dtype, args.iters)
        print("[GPU] index_select(dim=1)         : %.3f ms" % t_is_g)
        print("[GPU] transpose→row index_select  : %.3f ms" % t_tr_g)
        print("[GPU] gather                      : %.3f ms" % t_ga_g)
        if args.lm_head:
            t_sub_g = lm_head_submatrix_cases(args.B, args.V, args.K, args.d, dtype, args.iters, device='cuda')
            print("[GPU] LM head submatrix (B,d)×(K,d)^T : %.3f ms" % t_sub_g)
    else:
        print("CUDA not available; skip GPU tests.")

    print("-"*72)

    # CPU
    # CPU 上 float16 性能较差，若你要客观对比，可切换 dtype=float32。
    cpu_dtype = torch.float32 if dtype == torch.float16 else dtype
    t_is_c, t_tr_c, t_ga_c = cpu_cases(args.B, args.V, args.K, cpu_dtype, args.iters)
    print("[CPU] index_select(dim=1)          : %.3f ms" % t_is_c)
    print("[CPU] transpose→row index_select   : %.3f ms" % t_tr_c)
    print("[CPU] gather                       : %.3f ms" % t_ga_c)
    if args.lm_head:
        t_sub_c = lm_head_submatrix_cases(args.B, args.V, args.K, args.d, cpu_dtype, args.iters, device='cpu')
        print("[CPU] LM head submatrix (B,d)×(K,d)^T  : %.3f ms" % t_sub_c)

    print("-"*72)
    print("Tips:")
    print("  • 若 GPU 版 dim=1 的 index_select 比较慢，优先试 transpose→row 以及 gather。")
    print("  • 若可以改结构，LM head 子表投影通常比任何抽列方法都快很多。")
    print("  • 保持 logits/索引 contiguous，且 hot_ids 升序，会进一步提升带宽利用。")

if __name__ == "__main__":
    main()
