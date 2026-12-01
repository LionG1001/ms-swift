"""Time Triton autotuning on the MUSA stream that submits the trial kernels."""


def use_musa_stream_autotune():
    import torch
    import torch_musa  # noqa: F401
    from triton import runtime, testing

    def do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None,
                 return_mode="mean", device_type=None):
        stream = torch.musa.current_stream()
        cache = runtime.driver.active.get_empty_cache_for_benchmark()
        fn()
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record(stream)
        for _ in range(5):
            cache.zero_()
            fn()
        end.record(stream)
        end.synchronize()
        estimate = max(start.elapsed_time(end) / 5, 0.001)

        for _ in range(max(1, int(warmup / estimate))):
            fn()
        starts = []
        ends = []
        for _ in range(max(1, int(rep / estimate))):
            for tensor in grad_to_none or ():
                tensor.grad = None
            cache.zero_()
            start = torch.musa.Event(enable_timing=True)
            end = torch.musa.Event(enable_timing=True)
            start.record(stream)
            fn()
            end.record(stream)
            starts.append(start)
            ends.append(end)
        ends[-1].synchronize()
        timings = torch.tensor([start.elapsed_time(end) for start, end in zip(starts, ends)])
        return testing._summarize_statistics(timings, quantiles, return_mode)

    testing.do_bench = do_bench
