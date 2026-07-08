from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wechat_agent.config import Settings, get_settings
from wechat_agent.desktop import DesktopAutomation, WindowRect
from wechat_agent.validators import (
    assert_contact_match,
    assert_reply_valid,
    assert_search_candidate,
    assert_send_success,
)
from wechat_agent.vision import VisionClient

if TYPE_CHECKING:
    from wechat_agent.events import EventEmitter

logger = logging.getLogger(__name__)


class WeChatRPA:
    """微信桌面业务动作：打开、搜索、发送、检查回复。"""

    def __init__(
        self,
        settings: Settings | None = None,
        desktop: DesktopAutomation | None = None,
        vision: VisionClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.desktop = desktop or DesktopAutomation(self.settings)
        self.vision = vision or VisionClient(self.settings)
        self._current_contact: str | None = None
        self._last_sent_message: str | None = None
        self._reply_baseline: dict[str, Any] | None = None

    @property
    def _min_confidence(self) -> float:
        return self.settings.vision_min_confidence

    def _retry_loop(self, action_name: str, emitter: EventEmitter | None, fn):
        last_error: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                if emitter:
                    phase = "retry" if attempt > 1 else "running"
                    emitter.status(phase, f"{action_name} 第 {attempt} 次")
                self._current_contact = None
                return fn(attempt)
            except Exception as exc:
                last_error = exc
                logger.warning("%s 失败 (attempt=%s): %s", action_name, attempt, exc)
                if emitter:
                    emitter.error(str(exc), retryable=attempt < self.settings.max_retries)
                if attempt < self.settings.max_retries:
                    self.desktop.focus_wechat()
                    self.desktop.dismiss_overlays()
                    time.sleep(self.settings.action_delay)
        raise RuntimeError(f"{action_name} 在 {self.settings.max_retries} 次重试后仍失败: {last_error}")

    def _capture_for_chat(self):
        return self.desktop.capture_chat_region()

    def _verify_active_contact(self, contact_name: str, emitter: EventEmitter | None) -> None:
        if emitter:
            emitter.status("verifying", f"门禁: 确认当前聊天对象为 {contact_name}")
        image = self._capture_for_chat()
        result = self.vision.analyze(
            image,
            "chat_header_verify",
            extra_context=f"目标联系人: {contact_name}，请判断 active_contact 是否与目标匹配",
            emitter=emitter,
        )
        assert_contact_match(result, contact_name, self._min_confidence)

    def _ensure_contact(self, contact_name: str, emitter: EventEmitter | None) -> None:
        if self.settings.force_reverify_contact or self._current_contact != contact_name:
            try:
                self._verify_active_contact(contact_name, emitter)
                self._current_contact = contact_name
                return
            except ValueError:
                logger.info("联系人校验失败，重新搜索: %s", contact_name)
        if self._current_contact != contact_name:
            self.find_contact(contact_name, emitter)

    def _locate_input_box(self, emitter: EventEmitter | None) -> tuple[int, int]:
        image = self._capture_for_chat()
        result = self.vision.analyze(
            image,
            "chat_input_locate",
            extra_context="定位聊天输入框中心坐标",
            emitter=emitter,
        )
        input_box = result.get("input_box") or {}
        ix, iy = input_box.get("x"), input_box.get("y")
        if ix is None or iy is None:
            raise RuntimeError("未能定位聊天输入框")
        return int(ix), int(iy)

    def _click_in_chat(self, x: int, y: int) -> None:
        rect = self.desktop.window_rect
        if rect is None:
            rect = self.desktop.focus_wechat()
        chat = rect.chat_region()
        self.desktop.click(x, y, region=chat)

    def _snapshot_baseline(self, contact_name: str, emitter: EventEmitter | None) -> dict[str, Any]:
        image = self._capture_for_chat()
        result = self.vision.analyze(
            image,
            "reply_check",
            extra_context=f"联系人: {contact_name}，记录当前 latest_messages 作为基线",
            emitter=emitter,
        )
        self._reply_baseline = {
            "latest_messages": result.get("latest_messages") or [],
            "contact": contact_name,
        }
        return self._reply_baseline

    def open_wechat(self, emitter: EventEmitter | None = None) -> str:
        if emitter:
            emitter.status("starting", "正在打开或聚焦微信")

        rect = self.desktop.find_wechat_window()
        if rect is None:
            self.desktop.launch_wechat()
            return "已通过可执行文件启动微信"
        self.desktop.focus_wechat()
        return "已聚焦现有微信窗口"

    def _open_global_search(self, emitter: EventEmitter | None) -> None:
        """Weixin 4.x：点击左侧顶部全局搜索框，不使用 Ctrl+F。"""
        if emitter:
            emitter.status("searching", "点击左侧全局搜索框")
        image = self.desktop.capture_sidebar_region()
        try:
            result = self.vision.analyze(
                image,
                "global_search_locate",
                extra_context="定位左侧会话列表顶部的搜索输入框",
                emitter=emitter,
            )
            box = result.get("search_box") or {}
            sx, sy = box.get("x"), box.get("y")
            if sx is not None and sy is not None:
                self.desktop.click_in_sidebar(int(sx), int(sy))
                return
        except Exception as exc:
            logger.warning("视觉定位搜索框失败，使用 fallback: %s", exc)
        self.desktop.click_global_search_fallback()

    def find_contact(self, contact_name: str, emitter: EventEmitter | None = None) -> str:
        if not contact_name.strip():
            raise ValueError("联系人名称不能为空")

        def _run(_attempt: int) -> str:
            if emitter:
                emitter.status("searching", f"搜索联系人: {contact_name}")

            self.desktop.focus_wechat()
            self.desktop.dismiss_overlays(times=1)
            self._open_global_search(emitter)
            self.desktop.clear_search_field()
            self.desktop.paste_text(contact_name)
            self.desktop.wait_ui_stable()

            image = self.desktop.capture_sidebar_region()
            result = self.vision.analyze(
                image,
                "contact_search",
                extra_context=(
                    f"目标联系人: {contact_name}；"
                    "这是全局搜索下拉结果，仅点击 contact/group 类型，不要点文件夹或聊天记录"
                ),
                emitter=emitter,
            )
            try:
                x, y = assert_search_candidate(result, contact_name, self._min_confidence)
                self.desktop.click_in_sidebar(x, y)
            except ValueError:
                logger.info("视觉点击失败，尝试 Enter 打开首个搜索结果")
                self.desktop.press("enter")

            self.desktop.wait_ui_stable()
            self.desktop.dismiss_overlays(times=1)

            self._verify_active_contact(contact_name, emitter)
            self._current_contact = contact_name
            return f"已打开与 {contact_name} 的聊天窗口（已通过门禁校验）"

        return self._retry_loop("find_contact", emitter, _run)

    def send_text(
        self,
        contact_name: str,
        message: str,
        emitter: EventEmitter | None = None,
    ) -> str:
        if not message.strip():
            raise ValueError("消息内容不能为空")

        def _run(_attempt: int) -> str:
            if emitter:
                emitter.status("sending", f"向 {contact_name} 发送文本")

            self._ensure_contact(contact_name, emitter)
            baseline = self._snapshot_baseline(contact_name, emitter)

            self.desktop.dismiss_overlays()
            try:
                ix, iy = self._locate_input_box(emitter)
                self._click_in_chat(ix, iy)
            except RuntimeError:
                self.desktop.focus_chat_input_fallback()

            self.desktop.paste_text(message)
            self.desktop.press("enter")
            self.desktop.wait_ui_stable()

            verify_image = self._capture_for_chat()
            verify = self.vision.analyze(
                verify_image,
                "message_verify",
                extra_context=f"目标联系人: {contact_name}；期望发送文本: {message[:80]}",
                emitter=emitter,
            )
            assert_send_success(verify, contact_name, message, self._min_confidence)

            self._last_sent_message = message
            self._reply_baseline = baseline
            self._current_contact = contact_name
            return f"已向 {contact_name} 发送文本并双重校验通过"

        return self._retry_loop("send_text", emitter, _run)

    def send_files(
        self,
        contact_name: str,
        file_paths: list[str],
        emitter: EventEmitter | None = None,
    ) -> str:
        if not file_paths:
            raise ValueError("文件路径列表不能为空")

        validated = [str(self.settings.validate_file_path(p)) for p in file_paths]
        file_names = ", ".join(Path(p).name for p in validated)

        def _run(_attempt: int) -> str:
            if emitter:
                emitter.status("sending", f"向 {contact_name} 发送 {len(validated)} 个文件")

            self._ensure_contact(contact_name, emitter)
            baseline = self._snapshot_baseline(contact_name, emitter)

            self.desktop.dismiss_overlays()
            try:
                ix, iy = self._locate_input_box(emitter)
                self._click_in_chat(ix, iy)
            except RuntimeError:
                self.desktop.focus_chat_input_fallback()

            self.desktop.paste_files(validated)
            self.desktop.press("enter")
            self.desktop.wait_ui_stable(self.settings.post_action_delay * 2)

            verify_image = self._capture_for_chat()
            verify = self.vision.analyze(
                verify_image,
                "message_verify",
                extra_context=(
                    f"目标联系人: {contact_name}；期望发送文件: {file_names}；"
                    "文件消息 has_file 应为 true"
                ),
                emitter=emitter,
            )
            assert_send_success(verify, contact_name, file_names, self._min_confidence)

            self._reply_baseline = baseline
            self._current_contact = contact_name
            return f"已向 {contact_name} 发送文件: {file_names}（已通过双重校验）"

        return self._retry_loop("send_files", emitter, _run)

    def check_reply(
        self,
        contact_name: str,
        timeout_seconds: float = 30.0,
        emitter: EventEmitter | None = None,
    ) -> str:
        if emitter:
            emitter.status("waiting_reply", f"等待 {contact_name} 回复，超时 {timeout_seconds}s")

        self._ensure_contact(contact_name, emitter)
        baseline = self._reply_baseline or self._snapshot_baseline(contact_name, emitter)
        baseline_json = json.dumps(baseline.get("latest_messages") or [], ensure_ascii=False)

        deadline = time.time() + timeout_seconds
        poll_interval = max(2.0, self.settings.action_delay * 2)
        last_error = "未检测到新回复"

        while time.time() < deadline:
            image = self._capture_for_chat()
            result = self.vision.analyze(
                image,
                "reply_check",
                extra_context=(
                    f"联系人: {contact_name}；"
                    f"发送前基线消息: {baseline_json[:500]}；"
                    "仅当对方最新消息不同于基线时 reply_is_new=true"
                ),
                emitter=emitter,
            )
            try:
                reply_text = assert_reply_valid(result, contact_name, self._min_confidence)
                return f"{contact_name} 已回复: {reply_text}"
            except ValueError as exc:
                last_error = str(exc)
                logger.debug("等待回复: %s", last_error)
            time.sleep(poll_interval)

        raise RuntimeError(f"在 {timeout_seconds} 秒内未检测到 {contact_name} 的新回复: {last_error}")

    def send_until_success(
        self,
        contact_name: str,
        message: str,
        file_paths: list[str] | None = None,
        emitter: EventEmitter | None = None,
    ) -> str:
        parts: list[str] = []
        if message.strip():
            parts.append(self.send_text(contact_name, message, emitter))
        if file_paths:
            parts.append(self.send_files(contact_name, file_paths, emitter))
        if not parts:
            raise ValueError("message 与 file_paths 不能同时为空")
        return "；".join(parts)
