"""Find a Windows app window (Google Play Games, an emulator, scrcpy) so live_play.py can read it.

    python window_tools.py            list the open windows and their titles
"""
import sys


def _user32():
    import ctypes
    from ctypes import wintypes as w
    if sys.platform != "win32":
        sys.exit("window:TITLE only works on Windows; use screen:x,y,w,h here")
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)      # real pixels, so captures and clicks line up
    except OSError:
        pass                                                # already set
    u = ctypes.WinDLL("user32", use_last_error=True)
    u.GetWindowTextLengthW.argtypes = u.IsWindowVisible.argtypes = u.IsIconic.argtypes = [w.HWND]
    u.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
    u.GetClientRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
    u.ClientToScreen.argtypes = [w.HWND, ctypes.POINTER(w.POINT)]
    return u, ctypes, w


def windows():
    """[(title, (left, top, width, height), minimized)] of the visible windows, without their title bars."""
    u, ctypes, w = _user32()
    out = []
    proto = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)

    def visit(hwnd, _):
        n = u.GetWindowTextLengthW(hwnd)
        if n and u.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            r, p = w.RECT(), w.POINT(0, 0)
            u.GetClientRect(hwnd, ctypes.byref(r))
            u.ClientToScreen(hwnd, ctypes.byref(p))
            out.append((buf.value, (p.x, p.y, r.right, r.bottom), bool(u.IsIconic(hwnd))))
        return True

    u.EnumWindows.argtypes = [proto, w.LPARAM]
    u.EnumWindows(proto(visit), 0)
    return out


def pick(wins, title):
    """The window called TITLE, else the only one containing it."""
    big = [x for x in wins if x[1][2] > 200 and x[1][3] > 200 and not x[2]]
    hits = [x for x in big if x[0].lower() == title.lower()] or [x for x in big if title.lower() in x[0].lower()]
    if len(hits) != 1:
        names = "\n".join(f"  {t!r} {r}" for t, r, _ in (hits or big))
        sys.exit(f"{len(hits)} open windows match {title!r}. Use the exact title of one of these:\n{names}")
    return hits[0][1]


def resolve(source):
    """window:TITLE -> screen:left,top,width,height. Anything else is returned unchanged."""
    if not source.startswith("window:"):
        return source
    return "screen:" + ",".join(map(str, pick(windows(), source[7:])))


if __name__ == "__main__":
    for t, r, mini in windows():
        print(f"{t!r:60} {r}{'  (minimized)' if mini else ''}")
