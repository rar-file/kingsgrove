"""The PC budget: low priority, at most about 6 GB of the card, and short breaks. Call calm() first in every long job."""
import ctypes, os, time, torch


def calm(gb=6.0):
    if os.name == "nt":
        k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    total = torch.cuda.mem_get_info()[1] / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, (gb - 0.5) / total))       # half a GB goes to CUDA itself, outside PyTorch's count


def idle():
    """Seconds since anyone touched the mouse or keyboard."""
    class Last(ctypes.Structure): _fields_ = [("size", ctypes.c_uint), ("tick", ctypes.c_uint)]
    a = Last(8, 0); ctypes.windll.user32.GetLastInputInfo(ctypes.byref(a)); k = ctypes.windll.kernel32; k.GetTickCount.restype = ctypes.c_uint
    return ((k.GetTickCount() - a.tick) & 0xffffffff) / 1000


def breathe(busy, share=0.3, away=300):
    """After `busy` seconds of work, leave the card free for a moment. Skipped when nobody has used the PC for five minutes."""
    if idle() < away: time.sleep(busy * share / (1 - share))


def soften(search, share=0.3):
    """For untimed jobs: a short break after every round of a Search (tens of milliseconds) instead of a long one now and then."""
    inner, last = search.step, [0.0, False]

    def step():
        if time.time() - last[0] > 2: last[:] = [time.time(), idle() < 300]
        if not last[1]: return inner()
        t = time.perf_counter(); inner(); torch.cuda.synchronize(); time.sleep((time.perf_counter() - t) * share / (1 - share))
    search.step = step; return search
