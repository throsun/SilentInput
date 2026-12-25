import ctypes, time
from ctypes import wintypes
user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
INPUT_KEYBOARD = 1; KEYEVENTF_KEYUP = 0x0002; KEYEVENTF_UNICODE = 0x0004
VK_CONTROL = 0x11; VK_V = 0x56; CF_UNICODETEXT = 13; GMEM_MOVEABLE = 0x0002


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


def _send(*inputs):
    arr = (INPUT * len(inputs))(*inputs)
    if user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)) != len(inputs): raise ctypes.WinError(ctypes.get_last_error())


def _key(scan, flags):
    return INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=None)))


def foreground(): return user32.GetForegroundWindow()


def focus(hwnd):
    if hwnd: user32.SetForegroundWindow(hwnd); time.sleep(0.05)


def type_text(text, hwnd=None):
    if hwnd: focus(hwnd)
    units = text.encode("utf-16-le"); inputs = []
    for i in range(0, len(units), 2):
        scan = units[i] | (units[i+1] << 8)
        inputs.append(_key(scan, KEYEVENTF_UNICODE)); inputs.append(_key(scan, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
    for i in range(0, len(inputs), 20): _send(*inputs[i:i+20])


def paste_text(text, hwnd=None):
    if not user32.OpenClipboard(None): raise ctypes.WinError(ctypes.get_last_error())
    try:
        user32.EmptyClipboard(); data = text.encode("utf-16-le") + b"\x00\x00"
        h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data)); ptr = kernel32.GlobalLock(h)
        ctypes.memmove(ptr, data, len(data)); kernel32.GlobalUnlock(h); user32.SetClipboardData(CF_UNICODETEXT, h)
    finally: user32.CloseClipboard()
    if hwnd: focus(hwnd)
    _send(_key(VK_CONTROL, 0), _key(VK_V, 0), _key(VK_V, KEYEVENTF_KEYUP), _key(VK_CONTROL, KEYEVENTF_KEYUP))


if __name__ == "__main__":
    assert ctypes.sizeof(INPUT) == 40
    print("INPUT struct OK (40 bytes)")
