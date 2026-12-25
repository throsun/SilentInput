"""Windows 桌面客户端：摄像头 → 断句 → 识别 → 候选窗 → 注入原焦点窗口。

全局热键：Ctrl+Alt+S 开始/停止聆听，Ctrl+Alt+X 取消。候选窗数字键 1-9 选词。
CLI 探针：--video clip.mp4 --text 参考汉字  对比 visual / qwen3 / prior。
"""
import argparse, ctypes, queue, sys, time
from ctypes import wintypes
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA, REPO
import cv2
import numpy as np
import torch

import inject
import optimize
import preprocess
import reader
from dictation import Segmenter
from prior import NGramPrior
from vision import MouthTracker

PRIOR_PATH = DATA / "prior" / "zh.ngram.json.gz"
WM_HOTKEY = 0x0312
MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
HOTKEY_LISTEN, HOTKEY_CANCEL = 1, 2


def cer(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return (dp[m] / n) if n else 0.0


def probe(video, text, device="cpu"):
    model, lm = reader.load(device)
    prior = NGramPrior.load(PRIOR_PATH) if PRIOR_PATH.is_file() else None
    mouth = preprocess.video_mouth(video)
    print(f"frames={len(mouth)} ref={text}")
    for name, fn in (
        ("visual", lambda: reader.read(model, mouth, None)),
        ("qwen3", lambda: reader.read(model, mouth, lm) if lm is not None else None),
        ("prior", lambda: optimize.read(model, mouth, None, prior=prior, prior_weight=0.5) if prior else None),
    ):
        start = time.perf_counter()
        out = fn()
        ms = (time.perf_counter() - start) * 1000
        if out is None or not out[0]:
            print(f"{name:8s} (unavailable)" if out is None else f"{name:8s} (empty)")
            continue
        hyp = out[0][0]
        print(f"{name:8s} CER {cer(text, hyp) * 100:5.1f}%  {ms:7.1f}ms  {hyp}")


def run_gui():
    from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Qt, QThread, Signal
    from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    class Recognizer(QThread):
        result = Signal(list, list, float)
        error = Signal(str)

        def __init__(self):
            super().__init__()
            self.mouths = queue.Queue()
            self.running = True
            self.prior = NGramPrior.load(PRIOR_PATH) if PRIOR_PATH.is_file() else None

        def submit(self, mouth):
            self.mouths.put(mouth)

        def stop(self):
            self.running = False

        def run(self):
            model, _ = reader.load("cpu")
            while self.running:
                try:
                    mouth = self.mouths.get(timeout=0.2)
                except queue.Empty:
                    continue
                if mouth is None:
                    break
                try:
                    start = time.perf_counter()
                    choices, pool, _ = optimize.read(model, mouth, None, prior=self.prior, prior_weight=0.5)
                    self.result.emit(choices, pool, (time.perf_counter() - start) * 1000)
                except Exception as exc:  # noqa: BLE001 - worker boundary
                    self.error.emit(str(exc))

    class Webcam(QThread):
        sentence = Signal(object, str)
        status = Signal(str)

        def __init__(self):
            super().__init__()
            self.running = True

        def stop(self):
            self.running = False

        def run(self):
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            cap = cv2.VideoCapture(0, backend)
            if not cap.isOpened():
                self.status.emit("无法打开摄像头（检查权限或占用）")
                return
            tracker = MouthTracker()
            stream = Segmenter(self._emit, auto=True)
            start = time.monotonic()
            try:
                while self.running:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    stream.feed(time.monotonic() - start, tracker.track(frame))
                    self.msleep(4)
            finally:
                stream.flush("stop")
                cap.release()

        def _emit(self, take, reason):
            try:
                self.sentence.emit(take.finish(), reason)
            except Exception as exc:  # noqa: BLE001
                self.status.emit(str(exc))

    class HotkeyFilter(QAbstractNativeEventFilter):
        def __init__(self, on_listen, on_cancel):
            super().__init__()
            self.on_listen, self.on_cancel = on_listen, on_cancel

        def nativeEventFilter(self, event_type, message):
            if event_type in (b"windows_generic_MSG", "windows_generic_MSG"):
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY:
                    if msg.wParam == HOTKEY_LISTEN:
                        self.on_listen()
                    elif msg.wParam == HOTKEY_CANCEL:
                        self.on_cancel()
            return False, 0

    class CandidateWindow(QWidget):
        picked = Signal(str)

        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
            self.setWindowTitle("SilentInput 候选")
            self.setFixedWidth(460)
            self.setStyleSheet("background:#f8fafc;border:1px solid #2563eb;border-radius:10px;")
            self.layout_ = QVBoxLayout(self)
            self.title = QLabel("识别中…")
            self.title.setStyleSheet("color:#64748b;font-size:12px;padding:4px 8px;")
            self.layout_.addWidget(self.title)
            self.items = []
            self.choices = []
            self.target_hwnd = None

        def show_choices(self, choices, pool, ms, hwnd):
            self.target_hwnd = hwnd
            self.choices = choices
            while self.layout_.count() > 1:
                w = self.layout_.takeAt(1).widget()
                if w:
                    w.deleteLater()
            self.title.setText(f"识别 {ms:.0f} ms · 池 {len(pool)} 条 · 按 1-9 上屏，Esc 关闭")
            for i, text in enumerate(choices[:9]):
                label = QLabel(f"{i + 1}.  {text}")
                label.setStyleSheet("font-size:18px;padding:6px 10px;color:#0f172a;")
                self.layout_.addWidget(label)
            self.adjustSize()
            screen = QApplication.primaryScreen().availableGeometry()
            self.move(screen.center().x() - self.width() // 2, screen.center().y() + 120)
            self.show()
            self.raise_()
            self.activateWindow()
            self.setFocus()

        def keyPressEvent(self, event):
            key = event.key()
            if key == Qt.Key_Escape:
                self.hide()
                return
            if Qt.Key_1 <= key <= Qt.Key_9:
                idx = key - Qt.Key_1
                if idx < len(self.choices):
                    text = self.choices[idx]
                    hwnd = self.target_hwnd
                    self.hide()
                    QApplication.processEvents()
                    try:
                        inject.type_text(text, hwnd)
                    except Exception as exc:  # noqa: BLE001
                        print(f"注入失败: {exc}（已复制到剪贴板：{text}）", file=sys.stderr, flush=True)
                        try:
                            inject.paste_text(text, hwnd)
                        except Exception as exc2:  # noqa: BLE001
                            print(f"剪贴板粘贴也失败: {exc2}", file=sys.stderr, flush=True)
                        return
                    return
            super().keyPressEvent(event)

    class StatusWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("SilentInput 桌面端")
            self.setFixedWidth(340)
            self.label = QLabel("Ctrl+Alt+S 开始 / 停止聆听 · Ctrl+Alt+X 取消")
            self.label.setStyleSheet("padding:14px;color:#1e293b;")
            layout = QVBoxLayout(self)
            layout.addWidget(self.label)

        def say(self, text):
            self.label.setText(text)

    app = QApplication(sys.argv)
    status = StatusWindow()
    cands = CandidateWindow()
    recognizer = Recognizer()
    recognizer.start()
    cam = {"thread": None}

    def on_result(choices, pool, ms):
        if not choices:
            status.say("未识别出候选（口播时间太短或口型不清）")
            return
        hwnd = user32.GetForegroundWindow()
        cands.show_choices(choices, pool, ms, hwnd)
        status.say(f"候选已就绪：{choices[0]}")

    def on_error(msg):
        status.say(f"识别失败：{msg}")

    def on_status(msg):
        status.say(msg)

    def toggle_listen():
        if cam["thread"] is not None and cam["thread"].isRunning():
            cam["thread"].stop()
            cam["thread"].wait(1500)
            cam["thread"] = None
            status.say("已停止聆听")
            return
        thread = Webcam()
        thread.sentence.connect(lambda mouth, reason: recognizer.submit(mouth))
        thread.status.connect(on_status)
        cam["thread"] = thread
        thread.start()
        status.say("聆听中…对着摄像头无声说话，停顿即断句；Ctrl+Alt+X 取消")

    def cancel():
        cands.hide()
        status.say("已取消")

    app.installNativeEventFilter(HotkeyFilter(toggle_listen, cancel))
    HOTKEY = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
    for hid, vk in ((HOTKEY_LISTEN, ord("S")), (HOTKEY_CANCEL, ord("X"))):
        if not user32.RegisterHotKey(None, hid, HOTKEY, vk):
            print(f"热键注册失败 id={hid}（可能已被占用）", file=sys.stderr, flush=True)

    recognizer.result.connect(on_result)
    recognizer.error.connect(on_error)
    status.show()
    code = app.exec()
    recognizer.stop()
    recognizer.submit(None)
    recognizer.wait(1500)
    if cam["thread"] is not None:
        cam["thread"].stop()
        cam["thread"].wait(1000)
    for hid in (HOTKEY_LISTEN, HOTKEY_CANCEL):
        user32.UnregisterHotKey(None, hid)
    return code


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--video")
    cli.add_argument("--text", default="")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    if args.video:
        if not args.text:
            raise SystemExit("--video 需要同时给出 --text 参考汉字")
        probe(Path(args.video), args.text, args.device)
        return
    raise SystemExit(run_gui())


if __name__ == "__main__":
    main()
