"""The energy a step spends, measured on the device it trains on.

Each process opens the meter of its own device (meter) before its step's
first update, and the runner reads it at each checkpoint and at the
step's end (spent), summed over every process: the updates, evaluations,
checkpoints and points, not what the step prepares before its first
update. A meter reads what the hardware
itself reports, never an estimate:

    NVIDIA GPU   NVML's energy counter of the GPU (Volta and later),
                 through the driver's own library, on Linux and Windows
    AMD GPU      the amdgpu driver's power sensor on Linux (power1_input,
                 else power1_average, in /sys/bus/pci/devices/.../hwmon),
                 sampled every SAMPLE seconds and integrated over time; on
                 an integrated GPU that sensor is the whole processor's
                 (CPU cores and GPU), which `covers` says
    Intel GPU    the i915 or xe driver's energy counter on Linux
                 (energy1_input), on a discrete GPU
    CPU          RAPL's package counters on Linux (/sys/class/powercap),
                 which most systems let only root read

Anything else (Apple GPUs, AMD and Intel GPUs on Windows, a counter the
process may not read) measures nothing, and says why. A meter covers the
device, not the whole machine: the host's CPU, memory and disks while a
GPU trains are not in it, nor is the time between a stop and its resume. A
GPU's meter counts every process that uses the GPU, not the training's alone.

A meter that covers more than one process's work (an integrated GPU's
package, the CPU packages) is read by one process per machine, so that it
counts once. Measuring costs a read of a counter at each checkpoint, plus
for a sampled sensor a thread that reads one file every SAMPLE seconds
(about 15 microseconds each): nothing training can notice.
"""

import ctypes
import sys
import threading
import time
from pathlib import Path

import torch

SAMPLE = 0.1  # seconds between two readings of a power sensor
WRAP_CHECK = 10.0  # seconds between two readings of a counter that wraps
PCI = Path("/sys/bus/pci/devices")
DRM = Path("/sys/class/drm")
RAPL = Path("/sys/class/powercap")


class Meter:
    """The joules a device spent since the meter opened (joules), how it
    measures them (`how`) and what they cover (`covers`); `why` instead
    when it measures nothing, its joules then None."""

    how = covers = why = None

    def joules(self) -> float | None:
        return None

    def close(self):
        pass

    def about(self) -> dict:
        return {"how": self.how, "covers": self.covers} if self.why is None else {"why": self.why}


class Missing(Meter):
    def __init__(self, why):
        self.why = why


class Counted(Meter):
    """Some other process of this machine reads the shared meter: this one
    adds nothing."""

    def joules(self):
        return 0.0


class Counter(Meter):
    """A counter the hardware keeps, read(): its value in joules, which
    wraps at `wraps` joules when it is given; a thread reads it every
    WRAP_CHECK seconds then, so that no wrap goes unseen."""

    def __init__(self, read, how, covers, wraps=None):
        self.read, self.how, self.covers, self.wraps = read, how, covers, wraps
        self.lock = threading.Lock()
        self.last, self.total = read(), 0.0
        self.stop = threading.Event()
        if wraps:
            threading.Thread(target=self._watch, name="wpt-energy", daemon=True).start()

    def _watch(self):
        while not self.stop.wait(WRAP_CHECK):
            self.joules()

    def joules(self):
        with self.lock:
            now = self.read()
            step = now - self.last
            self.total += step + self.wraps if step < 0 and self.wraps else step
            self.last = now
            return self.total

    def close(self):
        self.stop.set()


class Sampled(Meter):
    """A power sensor read(), in watts, read every SAMPLE seconds by a
    thread and integrated over time (the trapezoid rule)."""

    def __init__(self, read, how, covers):
        self.read, self.how, self.covers = read, how, covers
        self.lock = threading.Lock()
        self.at, self.power, self.total = time.monotonic(), read(), 0.0
        self.stop = threading.Event()
        threading.Thread(target=self._watch, name="wpt-energy", daemon=True).start()

    def _watch(self):
        while not self.stop.wait(SAMPLE):
            self.joules()

    def joules(self):
        with self.lock:
            try:
                power = self.read()
            except OSError:  # a missed reading: the next one covers its time
                return self.total
            at = time.monotonic()
            self.total += (self.power + power) / 2 * (at - self.at)
            self.at, self.power = at, power
            return self.total

    def close(self):
        self.stop.set()


def meter(device, local_main: bool = True) -> Meter:
    """The meter of device (a torch.device) for this process; local_main:
    whether it is the one process of its machine that reads a meter shared
    by every process there."""
    device = torch.device(device)
    try:
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(index)
            if torch.version.hip is None:
                return _nvml(properties)
            return _amd(properties, local_main)
        if device.type == "xpu":
            return _intel()
        if device.type == "cpu":
            return _rapl() if local_main else Counted()
        if device.type == "mps":
            return Missing("macOS reports a GPU's power only to root (powermetrics)")
        return Missing(f"no meter for a {device.type} device")
    except OSError as error:
        return Missing(f"the meter could not be read: {error}")


def _watts(path: Path):
    return lambda: int(path.read_text()) / 1e6  # microwatts


def _joules(path: Path):
    return lambda: int(path.read_text()) / 1e6  # microjoules


def _nvml(properties) -> Meter:
    library = _nvml_library()
    if library is None:
        return Missing("the NVIDIA driver's NVML library was not found")
    if library.nvmlInit_v2():
        return Missing("NVML did not start")
    handle = ctypes.c_void_p()
    if library.nvmlDeviceGetHandleByUUID(f"GPU-{properties.uuid}".encode(), ctypes.byref(handle)):
        return Missing(f"NVML does not know the GPU {properties.name} by its UUID")
    value = ctypes.c_ulonglong()

    def read():
        found = library.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(value))
        if found:
            raise OSError(f"NVML error {found}")
        return value.value / 1e3  # millijoules

    try:
        read()
    except OSError:
        return Missing(f"{properties.name} gives no energy counter through NVML (one from Volta on)")
    return Counter(read, "NVML total energy counter (nvmlDeviceGetTotalEnergyConsumption)",
                   f"the GPU {properties.name}")


def _nvml_library():
    names = (["nvml.dll", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"] if sys.platform == "win32"
             else ["libnvidia-ml.so.1"])
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _amd(properties, local_main) -> Meter:
    if not sys.platform.startswith("linux"):
        return Missing(f"no power sensor of {properties.name} is readable here: amdgpu reports one on Linux only")
    integrated = bool(getattr(properties, "is_integrated", False))
    if integrated and not local_main:
        return Counted()
    address = f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"
    for folder in sorted((PCI / address).glob("hwmon/hwmon*")):
        for name in ("power1_input", "power1_average"):
            sensor = folder / name
            if sensor.exists():
                label = folder / "power1_label"
                labelled = f", label {label.read_text().strip()}" if label.exists() else ""
                covers = (f"the whole processor of {properties.name}, CPU cores and integrated GPU, which share "
                          "the sensor" if integrated else f"the GPU {properties.name}")
                return Sampled(_watts(sensor), f"amdgpu {name}{labelled}, sampled every {SAMPLE} s and integrated",
                               covers)
    return Missing(f"the amdgpu driver gives {properties.name} (PCI {address}) no power sensor")


def _intel() -> Meter:
    found = [folder / "energy1_input" for card in sorted(DRM.glob("card[0-9]*"))
             for folder in sorted(card.glob("device/hwmon/hwmon*"))
             if (folder / "name").exists() and (folder / "name").read_text().strip() in ("i915", "xe")
             and (folder / "energy1_input").exists()]
    if len(found) != 1:
        return Missing("no single Intel GPU energy counter (energy1_input of i915 or xe, discrete GPUs on Linux)")
    return Counter(_joules(found[0]), "i915/xe energy1_input counter", "the Intel GPU")


def _rapl() -> Meter:
    zones = [zone for zone in sorted(RAPL.glob("intel-rapl:*"))
             if zone.name.count(":") == 1 and (zone / "name").read_text().startswith("package")]
    if not zones:
        return Missing("no RAPL package counter (/sys/class/powercap)")
    try:
        for zone in zones:
            (zone / "energy_uj").read_text()
    except PermissionError:
        return Missing("RAPL's package counters (/sys/class/powercap/intel-rapl:*/energy_uj) are readable by root "
                       "only here")
    # each zone wraps on its own: a counter for each, added up
    return _Summed([Counter(_joules(zone / "energy_uj"), "", "", int((zone / "max_energy_range_uj").read_text()) / 1e6)
                    for zone in zones])


class _Summed(Meter):
    how, covers = "RAPL package energy counters (powercap)", "the CPU packages"

    def __init__(self, meters):
        self.meters = meters

    def joules(self):
        return sum(one.joules() for one in self.meters)

    def close(self):
        for one in self.meters:
            one.close()


def spent(meter: Meter, before: dict | None, strategy) -> dict:
    """The energy a step spent, in every process (every one calls it at the
    same point): before, what it had spent before it resumed ({"joules": 0}
    for a step that starts), plus what every process's meter measured
    since it opened. {"joules", "how", "covers"}, or {"joules": None,
    "why"} when a part of it was not measured."""
    if before is None:
        before = {"joules": None, "why": "the step resumed from a checkpoint that measured no energy"}
    found = meter.joules()
    values = [0.0 if found is None else found, float(found is None)]
    if strategy.world_size > 1:
        values = strategy.reduce(torch.tensor(values, dtype=torch.float64, device=strategy.device)).tolist()
    joules, missing = values
    if before["joules"] is None:
        return before
    if missing:
        why = meter.why or f"{round(missing)} of the {strategy.world_size} processes measured nothing"
        return {"joules": None, "why": why}
    how, covers = meter.how, meter.covers
    if before.get("how") not in (None, how):  # resumed on another machine
        how, covers = f"{before['how']}, then {how}", f"{before['covers']}, then {covers}"
    return {"joules": before["joules"] + joules, "how": how, "covers": covers}
