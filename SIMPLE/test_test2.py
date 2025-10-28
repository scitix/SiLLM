# benchmark_hot_from_transposed_KB.py
import time
import argparse
import torch

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def bench(fn, iters=200, warmup=20, sync_gpu=False):
    for _ in range(warmup):
        fn()
    if sync_gpu: sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if sync_gpu: sync()
    t1 = time.perf_counter()
    return (t1 - t0) * 1e3 / iters  # ms/iter

def make_inputs_transposed(V, B, K, dtype, device, sort_hot=True, seed=0):
    torch.manual_seed(seed)
    logits_t = torch.randn(V, B, device=device, dtype=dtype).contiguous()  # [V,B]
    hot = torch.randperm(V, device=device)[:K]
    if sort_hot:
        hot = hot.sort().values
    return logits_t, hot

def gpu_cases(V, B, K, dtype, iters, with_col_path=False):
    device='cuda'
    logits_t, hot = make_inputs_transposed(V, B, K, dtype, device)

    # 1) 行 index_select → [K,B]
    def f_row_index_select():
        return torch.index_select(logits_t, 0, hot)

    # 2) 行 gather(dim=0) → [K,B]
    def f_row_gather():
        idx = hot.unsqueeze(1).expand(-1, B)      # [K,B]
        return torch.gather(logits_t, 0, idx)

    # 3) 高级索引 → [K,B]
    def f_adv_index():
        return logits_t[hot, :]

    t1 = bench(f_row_index_select, iters, sync_gpu=True)
    t2 = bench(f_row_gather,       iters, sync_gpu=True)
    t3 = bench(f_adv_index,        iters, sync_gpu=True)

    t4 = None
    if with_col_path:
        # 对照：转成 [B,V] 做列选，再转回 [K,B]（观察额外开销）
        def f_transpose_col_then_back():
            l = logits_t.transpose(0, 1).contiguous()   # [B,V]
            y = torch.index_select(l, 1, hot)           # [B,K]
            return y.transpose(0, 1).contiguous()       # [K,B]
        t4 = bench(f_transpose_col_then_back, iters, sync_gpu=True)

    return t1, t2, t3, t4

def cpu_cases(V, B, K, dtype, iters, with_col_path=False):
    device='cpu'
    logits_t, hot = make_inputs_transposed(V, B, K, dtype, device)

    def f_row_index_select():
        return torch.index_select(logits_t, 0, hot)

    def f_row_gather():
        idx = hot.unsqueeze(1).expand(-1, B)
        return torch.gather(logits_t, 0, idx)

    def f_adv_index():
        return logits_t[hot, :]

    t1 = bench(f_row_index_select, iters)
    t2 = bench(f_row_gather,       iters)
    t3 = bench(f_adv_index,        iters)

    t4 = None
    if with_col_path:
        def f_transpose_col_then_back():
            l = logits_t.transpose(0, 1).contiguous()
            y = torch.index_select(l, 1, hot)
            return y.transpose(0, 1).contiguous()
        t4 = bench(f_transpose_col_then_back, iters)

    return t1, t2, t3, t4

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=24)
    ap.add_argument("--V", type=int, default=152064)
    ap.add_argument("--K", type=int, default=32768)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16","bfloat16","float32"])
    ap.add_argument("--no_sort_hot", action="store_true", help="不对 hot_ids 升序排序")
    ap.add_argument("--with_col_path", action="store_true", help="加入转回[B,V]列选取的对照路径")
    args = ap.parse_args()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    sort_hot = not args.no_sort_hot

    print(f"Settings: logits_t=[V,B] with V={args.V}, B={args.B}, K={args.K}, dtype={args.dtype}, iters={args.iters}")
    print("-"*72)

    # GPU
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        t_is, t_ga, t_ai, t_ctrl = gpu_cases(args.V, args.B, args.K, dtype, args.iters, with_col_path=args.with_col_path)
        print("[GPU] row index_select (dim=0)   -> [K,B] : %.3f ms" % t_is)
        print("[GPU] row gather (dim=0)         -> [K,B] : %.3f ms" % t_ga)
        print("[GPU] advanced indexing rows     -> [K,B] : %.3f ms" % t_ai)
        if t_ctrl is not None:
            print("[GPU] transpose→col select→back -> [K,B] : %.3f ms" % t_ctrl)
    else:
        print("CUDA not available; skip GPU tests.")

    print("-"*72)

    # CPU
    cpu_dtype = torch.float32 if dtype == torch.float16 else dtype
    t_is, t_ga, t_ai, t_ctrl = cpu_cases(args.V, args.B, args.K, cpu_dtype, args.iters, with_col_path=args.with_col_path)
    print("[CPU] row index_select (dim=0)    -> [K,B] : %.3f ms" % t_is)
    print("[CPU] row gather (dim=0)          -> [K,B] : %.3f ms" % t_ga)
    print("[CPU] advanced indexing rows      -> [K,B] : %.3f ms" % t_ai)
    if t_ctrl is not None:
        print("[CPU] transpose→col select→back  -> [K,B] : %.3f ms" % t_ctrl)

    print("-"*72)
    print("Notes:")
    print("  • logits 已是 [V,B]，优先直接按行抽取（index_select / 高级索引）。")
    print("  • 默认对 hot_ids 升序以提升访存局部性；用 --no_sort_hot 可观察影响。")
    print("  • 若最终下游也消费 [K,B]，就完全避免再转置。")

if __name__ == "__main__":
    main()
