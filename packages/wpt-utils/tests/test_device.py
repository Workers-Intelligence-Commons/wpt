import os
import platform
import subprocess
import sys

import torch

import wpt_utils.device
import wic_utils.programs
from wpt_utils.device import (cpuinfo_name, gpu_count, keep_to_gpu_memory, processor_name, select_device,
                              train_in_tf32)

X86 = """processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen AI 7 450 w/ Radeon 860M
flags\t\t: fpu vme

processor\t: 1
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen AI 7 450 w/ Radeon 860M
"""

# an NVIDIA DGX Spark's two kinds of cores, as its /proc/cpuinfo gives them
BIG_LITTLE = "".join(f"""processor\t: {index}
BogoMIPS\t: 2000.00
Features\t: fp asimd evtstrm
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x0
CPU part\t: {part}
CPU revision\t: 1

""" for index, part in enumerate(["0xd85", "0xd85", "0xd87", "0xd87", "0xd85"]))


def board(*cores):
    return "".join(f"processor\t: {index}\nCPU implementer\t: {implementer}\nCPU part\t: {part}\n\n"
                   for index, (implementer, part) in enumerate(cores))


def test_a_linux_processor_is_named_by_its_model_name_line():
    assert cpuinfo_name(X86) == "AMD Ryzen AI 7 450 w/ Radeon 860M"


def test_an_arm_processor_without_a_model_name_is_named_from_its_codes():
    # as lscpu does, from Arm's published implementer and part names, each
    # kind of core once in the order the cores give them
    assert cpuinfo_name(BIG_LITTLE) == "Arm Limited Cortex-X925 + Cortex-A725"
    assert cpuinfo_name(board(("0x41", "0xd0b"))) == "Arm Limited Cortex-A76"


def test_an_unknown_arm_part_or_implementer_is_named_by_its_codes():
    assert cpuinfo_name(board(("0x41", "0xd0d"))) == "Arm Limited part 0xd0d"
    assert cpuinfo_name(board(("0x51", "0x001"))) == "Qualcomm Inc. part 0x1"
    assert cpuinfo_name(board(("0x61", "0x022"), ("0x61", "0x023"))) == "implementer 0x61 part 0x22 + part 0x23"
    assert (cpuinfo_name(board(("0x41", "0xd03"), ("0x4e", "0x004")))
            == "Arm Limited Cortex-A53 + NVIDIA Corporation part 0x4")


def test_without_a_model_name_or_codes_the_name_is_left_to_the_architecture():
    assert cpuinfo_name("processor\t: 0\nBogoMIPS\t: 108.00\nCPU part\t: 0xd03\n") == ""
    assert cpuinfo_name("CPU implementer\t: unknown\nCPU part\t: 0xd03\n") == ""


def test_a_missing_sysctl_on_macos_names_the_architecture(monkeypatch):
    # a missing sysctl never stops a run
    def missing(name):
        raise wic_utils.programs.MissingTool(f"{name} is not installed (or not on the search path)")

    def never(*args, **kwargs):
        raise AssertionError("sysctl was started")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(wic_utils.programs, "program", missing)
    monkeypatch.setattr(subprocess, "run", never)
    assert processor_name() == platform.machine()


def test_the_setting_forces_the_cpu_on_a_machine_with_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(wpt_utils.device, "_largest", lambda backend, usable=None: 0)
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")  # no child process asks the build for its chips
    monkeypatch.delenv("WPT_CPU", raising=False)
    assert select_device().type == "cuda" and gpu_count() == 2
    monkeypatch.setenv("WPT_CPU", "1")
    assert select_device().type == "cpu" and gpu_count() == 0


def test_a_training_s_processes_get_an_amd_gpu_ready_as_one_device_does(monkeypatch):
    # a chip the build has no code for, gfx1152, beside a build that holds its family's gfx1151: counting the GPUs
    # sets the override ROCm reads at the GPU's first use, as choosing one device does
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(wpt_utils.device, "_installed_amd_chips", lambda: [(11, 5, 2)])
    monkeypatch.setattr(wpt_utils.device, "_supported_amd_chips", lambda: [(11, 5, 1)])
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "set, so that the test's end removes what gpu_count sets")
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION")
    monkeypatch.delenv("WPT_CPU", raising=False)
    assert gpu_count() == 1 and os.environ["HSA_OVERRIDE_GFX_VERSION"] == "11.5.1"


def test_a_machine_whose_only_gpu_the_build_cannot_run_trains_on_the_cpu(monkeypatch):
    # no chip of the family in the build: no override helps, so no process is given the GPU
    class Properties:
        gcnArchName = "gfx1152"

    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Properties)
    monkeypatch.setattr(wpt_utils.device, "_installed_amd_chips", lambda: [(11, 5, 2)])
    monkeypatch.setattr(wpt_utils.device, "_supported_amd_chips", lambda: [(9, 0, 10)])
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "set, so that the test's end leaves it as it was")
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION")
    monkeypatch.delenv("WPT_CPU", raising=False)
    assert gpu_count() == 0 and select_device().type == "cpu" and "HSA_OVERRIDE_GFX_VERSION" not in os.environ


def test_the_allocator_is_capped_at_what_the_gpu_has_free_and_the_cpu_is_left_alone(monkeypatch):
    # 10 GiB free of 16 and 1 GiB already held by PyTorch cap it at
    # 11 GiB; a device all free still gets a fraction below 1, which PyTorch reads as no cap; the CPU is
    # left as it is
    gib, capped = 2 ** 30, []
    left = [(10 * gib, 16 * gib)]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: left[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: gib)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda fraction, device: capped.append((fraction, device)))
    gpu = torch.device("cuda", 0)
    line = keep_to_gpu_memory(gpu)
    assert capped == [(11 / 16, gpu)]
    assert line.startswith("memory: PyTorch may hold at most 11.00 GiB of the 16.00 GiB of cuda:0")
    assert "raises an out-of-memory error instead of spilling into the machine's memory" in line
    left[0] = (15 * gib, 16 * gib)
    keep_to_gpu_memory(gpu)
    assert 0.999 < capped[-1][0] < 1
    assert keep_to_gpu_memory(torch.device("cpu")) is None and len(capped) == 2


def test_training_uses_tf32_on_a_cuda_device_and_leaves_the_cpu_exact():
    # bit-for-bit results on the CPU
    precision = torch.get_float32_matmul_precision()
    cuda, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    try:
        train_in_tf32(torch.device("cpu"))
        assert torch.get_float32_matmul_precision() == "highest"
        train_in_tf32(torch.device("cuda", 0))
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = cuda, cudnn
