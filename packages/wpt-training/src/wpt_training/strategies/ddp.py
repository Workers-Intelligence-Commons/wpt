"""Several processes, one per GPU (or several on the CPU), on the gpu
worker's machine; each holds a full copy of the model and their gradients
are averaged (PyTorch's DistributedDataParallel). wpt train's --processes
starts them:

    wpt train ORDER DATASET_ID --strategy ddp --processes 2 ...

GPUs talk through NCCL (RCCL on AMD), the CPU through gloo. Windows has
gloo only.
"""

import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from wpt_training import PluginError, Strategy
from wpt_utils.device import gpu_count


class DDP(Strategy):
    def __init__(self):
        local_rank = int(os.environ["LOCAL_RANK"])
        if gpu_count():
            device = torch.device("cuda", local_rank % gpu_count())
            torch.cuda.set_device(device)
            backend = "nccl" if dist.is_nccl_available() else "gloo"
        else:
            device, backend = torch.device("cpu"), "gloo"
        dist.init_process_group(backend)
        super().__init__(device, dist.get_rank(), dist.get_world_size(), local_rank)

    def wrap(self, model):
        """The model in DistributedDataParallel; one that leaves some parameters without a gradient in some passes
        (latent feedback's, in an update of one pass) has them looked for at every pass, and those no process
        reached keep no gradient, as on one process."""
        return DistributedDataParallel(model, device_ids=[self.device.index] if self.device.type == "cuda" else None,
                                       find_unused_parameters=getattr(model, "feedback", None) is not None)

    def no_sync(self, wrapped):
        return wrapped.no_sync()

    def mean(self, value):
        total = torch.tensor([value], dtype=torch.float64, device=self.device)
        dist.all_reduce(total)
        return total.item() / self.world_size

    def reduce(self, tensor, op="sum"):
        dist.all_reduce(tensor, op={"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX}[op])
        return tensor

    def broadcast(self, value):
        box = [value]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def barrier(self):
        dist.barrier()

    def close(self):
        dist.destroy_process_group()


def start():
    if "LOCAL_RANK" not in os.environ:
        raise PluginError("ddp: start several processes, with --processes N")
    return DDP()
