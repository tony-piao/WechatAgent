from __future__ import annotations

import io
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pyautogui
from PIL import Image

from wechat_agent.config import Settings, get_settings
from wechat_agent.guard import GuardOptions, wait_user_idle

if TYPE_CHECKING:
    from wechat_agent.events import EventEmitter

logger = logging.getLogger(__name__)

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


@dataclass
class WindowRect:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_region(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.width, self.height)

    def to_screen_point(self, x: int, y: int) -> tuple[int, int]:
        return (self.left + x, self.top + y)

    def chat_region(self, split_ratio: float = 0.3) -> "WindowRect":
        """裁剪右侧聊天区（左侧为会话列表）。"""
        split_x = int(self.width * split_ratio)
        return WindowRect(
            left=self.left + split_x,
            top=self.top,
            width=max(self.width - split_x, 1),
            height=self.height,
        )

    def sidebar_region(self, split_ratio: float = 0.3) -> "WindowRect":
        """裁剪左侧会话列表/搜索区。"""
        split_x = int(self.width * split_ratio)
        return WindowRect(
            left=self.left,
            top=self.top,
            width=max(split_x, 1),
            height=self.height,
        )


class DesktopAutomation:
    """封装 pyautogui 截图、点击、热键与剪贴板操作。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._window_rect: WindowRect | None = None
        self._hwnd: int | None = None
        self._guard = GuardOptions.from_settings(self.settings)

    def _wait_idle(self) -> None:
        wait_user_idle(self._guard)

    @property
    def window_rect(self) -> WindowRect | None:
        return self._window_rect

    def wait_ui_stable(self, extra_delay: float | None = None) -> None:
        delay = extra_delay if extra_delay is not None else self.settings.post_action_delay
        time.sleep(self.settings.action_delay + delay)

    def _process_exe_name(self, pid: int) -> str:
        try:
            import win32api
            import win32con
            import win32process

            access = win32con.PROCESS_QUERY_INFORMATION | win32con.PROCESS_VM_READ
            handle = win32api.OpenProcess(access, False, pid)
            try:
                exe_path = win32process.GetModuleFileNameEx(handle, 0)
            finally:
                win32api.CloseHandle(handle)
            return Path(exe_path).name.lower()
        except Exception:
            return ""

    def _title_matches(self, title: str) -> bool:
        if not title:
            return False
        lowered = title.lower()
        for token in self.settings.wechat_window_titles():
            if token.lower() in lowered or token in title:
                return True
        return False

    def _enum_wechat_candidates(
        self, *, include_hidden: bool = False
    ) -> list[tuple[int, WindowRect, str, str]]:
        try:
            import win32gui
            import win32process
        except ImportError:
            return []

        process_names = set(self.settings.wechat_process_names_list())
        found: list[tuple[int, WindowRect, str, str]] = []

        def callback(hwnd, _extra):
            visible = win32gui.IsWindowVisible(hwnd)
            if not visible and not include_hidden:
                return True
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            width = max(right - left, 0)
            height = max(bottom - top, 0)
            if visible and (width < 400 or height < 300):
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                exe_name = self._process_exe_name(pid)
            except Exception:
                exe_name = ""
            if not visible and exe_name not in process_names:
                return True
            if exe_name in process_names or self._title_matches(title):
                rect = WindowRect(left=max(left, 0), top=max(top, 0), width=width, height=height)
                found.append((hwnd, rect, title, exe_name))
            return True

        win32gui.EnumWindows(callback, None)
        return found

    def _bring_window_to_front(self, hwnd: int, timeout: float = 2.0) -> bool:
        try:
            import win32con
            import win32gui
        except ImportError:
            return False

        deadline = time.time() + timeout
        while time.time() < deadline:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
            try:
                win32gui.SetForegroundWindow(hwnd)
                self.wait_ui_stable(0.2)
                return True
            except Exception:
                pass
            time.sleep(0.3)
        return False

    def _restore_hidden_wechat(self) -> bool:
        """微信主窗口被 Esc/关闭按钮隐藏到托盘后，尝试重新显示。"""
        hidden = self._enum_wechat_candidates(include_hidden=True)
        if not hidden:
            return False
        try:
            import win32con
            import win32gui
        except ImportError:
            return False

        blocked_tokens = ("trayicon", "ime", "msctf")
        restored = False
        for hwnd, rect, title, exe_name in hidden:
            if win32gui.IsWindowVisible(hwnd):
                continue
            if rect.width < 400 or rect.height < 300:
                continue
            lowered_title = (title or "").lower()
            if not title or any(token in lowered_title for token in blocked_tokens):
                continue
            logger.info("尝试恢复隐藏的微信窗口: title=%r exe=%s", title, exe_name)
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
            restored = True
        if restored:
            self.wait_ui_stable(0.5)
        return restored

    def find_wechat_window(self) -> WindowRect | None:
        candidates = self._enum_wechat_candidates()
        if not candidates and self._restore_hidden_wechat():
            candidates = self._enum_wechat_candidates()
        if candidates:
            process_names = set(self.settings.wechat_process_names_list())

            def score(item: tuple[int, WindowRect, str, str]) -> tuple[int, int]:
                _hwnd, rect, title, exe_name = item
                process_hit = 1 if exe_name in process_names else 0
                title_hit = 1 if self._title_matches(title) else 0
                return (process_hit, title_hit, rect.area)

            hwnd, rect, title, exe_name = max(candidates, key=score)
            self._hwnd = hwnd
            self._window_rect = rect
            logger.info("找到微信窗口: title=%r exe=%s rect=%s", title, exe_name, rect)
            return rect

        try:
            import pygetwindow as gw

            titles = self.settings.wechat_window_titles()
            py_candidates = []
            for window in gw.getAllWindows():
                title = window.title or ""
                if any(token.lower() in title.lower() for token in titles):
                    py_candidates.append(window)
            if py_candidates:
                window = max(py_candidates, key=lambda w: max(w.width, 1) * max(w.height, 1))
                if window.isMinimized:
                    window.restore()
                    self.wait_ui_stable(0.3)
                rect = WindowRect(
                    left=max(window.left, 0),
                    top=max(window.top, 0),
                    width=max(window.width, 1),
                    height=max(window.height, 1),
                )
                self._window_rect = rect
                return rect
        except Exception as exc:
            logger.warning("pygetwindow 回退失败: %s", exc)

        logger.warning(
            "未找到微信窗口 (process=%s, titles=%s)",
            self.settings.wechat_process_names_list(),
            self.settings.wechat_window_titles(),
        )
        return None

    def focus_wechat(self) -> WindowRect:
        rect = self.find_wechat_window()
        if rect is None and self.settings.wechat_exe_path:
            logger.info("微信窗口不存在，尝试通过 %s 拉起", self.settings.wechat_exe_path)
            subprocess.Popen([self.settings.wechat_exe_path], shell=False)
            deadline = time.time() + self.settings.wechat_startup_wait
            while time.time() < deadline:
                time.sleep(0.5)
                rect = self.find_wechat_window()
                if rect is not None:
                    break
        if rect is None:
            raise RuntimeError("无法找到微信窗口，请确保微信已打开且未被完全遮挡")

        if self._hwnd is not None and self._bring_window_to_front(self._hwnd):
            return rect

        try:
            import win32con
            import win32gui

            if self._hwnd is not None:
                if win32gui.IsIconic(self._hwnd):
                    win32gui.ShowWindow(self._hwnd, win32con.SW_RESTORE)
                    self.wait_ui_stable(0.3)
                win32gui.SetForegroundWindow(self._hwnd)
                self.wait_ui_stable(0.2)
                return rect
        except Exception as exc:
            logger.warning("win32 激活窗口失败，尝试 pygetwindow: %s", exc)

        try:
            import pygetwindow as gw

            titles = self.settings.wechat_window_titles()
            py_candidates = [
                w for w in gw.getAllWindows() if any(t.lower() in (w.title or "").lower() for t in titles)
            ]
            if py_candidates:
                window = max(py_candidates, key=lambda w: max(w.width, 1) * max(w.height, 1))
                window.activate()
                self.wait_ui_stable(0.2)
        except Exception as exc:
            logger.warning("激活微信窗口失败，继续尝试: %s", exc)
        return rect

    def launch_wechat(self) -> None:
        exe_path = self.settings.wechat_exe_path
        if not exe_path:
            raise RuntimeError("未配置 WECHAT_EXE_PATH 且未检测到微信窗口")
        subprocess.Popen([exe_path], shell=False)
        time.sleep(2.0)
        self.focus_wechat()

    def capture_screen(self, region: WindowRect | None = None) -> Image.Image:
        rect = region or self._window_rect or self.focus_wechat()
        return pyautogui.screenshot(region=rect.to_region())

    def capture_wechat(self) -> Image.Image:
        rect = self.focus_wechat()
        return self.capture_screen(rect)

    def capture_chat_region(self) -> Image.Image:
        rect = self.focus_wechat()
        chat_rect = rect.chat_region()
        self._window_rect = rect
        return pyautogui.screenshot(region=chat_rect.to_region())

    def capture_sidebar_region(self, split_ratio: float = 0.3) -> Image.Image:
        rect = self.focus_wechat()
        sidebar = rect.sidebar_region(split_ratio)
        self._window_rect = rect
        return pyautogui.screenshot(region=sidebar.to_region())

    def image_to_bytes(self, image: Image.Image, fmt: str | None = None) -> bytes:
        fmt = (fmt or self.settings.screenshot_format).upper()
        if fmt == "JPG":
            fmt = "JPEG"
        buffer = io.BytesIO()
        image.save(buffer, format=fmt)
        return buffer.getvalue()

    def click(self, x: int, y: int, *, relative: bool = True, region: WindowRect | None = None) -> None:
        if relative:
            base = region or self._window_rect
            if base is None:
                self.focus_wechat()
                base = self._window_rect
            assert base is not None
            x, y = base.to_screen_point(x, y)
        pyautogui.click(x, y)
        self.wait_ui_stable()

    def hotkey(self, *keys: str) -> None:
        self._wait_idle()
        pyautogui.hotkey(*keys)
        time.sleep(self.settings.action_delay)

    def press(self, key: str) -> None:
        self._wait_idle()
        pyautogui.press(key)
        time.sleep(self.settings.action_delay)

    def dismiss_overlays(self, times: int = 1) -> None:
        """确保微信窗口在前台并等待 UI 稳定。

        注意：Weixin 4.x 按 Esc 会把主窗口隐藏到托盘，绝不能用 Esc 关浮层。
        搜索下拉等浮层会在点击结果或输入区后自动收起，这里只做聚焦与等待。
        """
        del times
        self.focus_wechat()
        self.wait_ui_stable(0.2)

    def clear_search_field(self) -> None:
        """清空已聚焦的搜索框内容（需先点击全局搜索框）。"""
        self.hotkey("ctrl", "a")
        self.press("delete")
        self.press("backspace")

    def set_clipboard_text(self, text: str) -> None:
        try:
            import win32clipboard

            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
            finally:
                win32clipboard.CloseClipboard()
        except ImportError as exc:
            raise RuntimeError("Windows 剪贴板操作需要 pywin32") from exc

    def paste_text(self, text: str) -> None:
        self._wait_idle()
        self.set_clipboard_text(text)
        self.hotkey("ctrl", "v")

    def open_contact_by_search(self, contact_name: str) -> None:
        """Ctrl+F 搜索联系人并 Enter 打开聊天。"""
        self.focus_wechat()
        self.hotkey("ctrl", "f")
        time.sleep(0.5)
        self.paste_text(contact_name)
        time.sleep(1.0)
        self.press("enter")
        time.sleep(0.8)

    def send_via_clipboard(self, message: str) -> None:
        """粘贴消息并 Enter 发送。"""
        self.paste_text(message)
        self.press("enter")

    def copy_files_to_clipboard(self, file_paths: list[str]) -> None:
        import struct

        try:
            import win32clipboard
            import win32con
        except ImportError as exc:
            raise RuntimeError("Windows 文件剪贴板需要 pywin32") from exc

        normalized = [str(p).replace("/", "\\") for p in file_paths]
        file_list = ("\0".join(normalized) + "\0").encode("utf-16le")
        dropfiles = struct.pack("IiiII", 20, 0, 0, 0, 1) + file_list
        win32clipboard.OpenClipboard()
        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(win32con.CF_HDROP, dropfiles)
        finally:
            win32clipboard.CloseClipboard()

    def paste_files(self, file_paths: list[str]) -> None:
        self._wait_idle()
        self.copy_files_to_clipboard(file_paths)
        self.hotkey("ctrl", "v")

    def emit_status(self, emitter: EventEmitter | None, phase: str, detail: str = "") -> None:
        if emitter is not None:
            emitter.status(phase, detail)
