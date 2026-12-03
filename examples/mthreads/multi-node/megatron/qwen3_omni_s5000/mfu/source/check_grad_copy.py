"""Import-time check for qwen_grad_copy inside the training image (no GPU needed)."""
import inspect
import os

os.environ["QWEN_GRAD_COPY"] = "1"
import megatron.core.distributed.distributed_data_parallel as d  # noqa: E402

src = inspect.getsource(d.DistributedDataParallel._make_backward_post_hook)
print("orig hook source lines:", len(src.splitlines()))
print("uses is_graph_capturing:", "is_graph_capturing" in src, "| calls register_grad_ready:", "register_grad_ready" in src)
import qwen_grad_copy  # noqa: E402

qwen_grad_copy.install()
print("patched module:", d.DistributedDataParallel._make_backward_post_hook.__module__)
src2 = inspect.getsource(d.DistributedDataParallel._make_backward_post_hook)
print("new hook uses copy_:", "copy_(" in src2, "| keeps add_:", "add_(" in src2)
