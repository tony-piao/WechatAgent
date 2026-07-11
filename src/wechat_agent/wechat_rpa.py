from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wechat_agent.config import Settings, get_settings
from wechat_agent.desktop import DesktopAutomation
from wechat_agent.guard import GuardOptions, show_guard_prompt
from wechat_agent.validators import (
    assert_contact_match,
    assert_reply_valid,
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
        self._guard = GuardOptions.from_settings(self.settings)
        self._current_contact: str | None = None
        self._last_sent_message: str | None = None
        self._reply_baseline: dict[str, Any] | None = None
        self._guard_prompt_shown = False

    @property
    def _min_confidence(self) -> float:
        return self.settings.vision_min_confidence

    def _maybe_show_guard_prompt(self, action: str) -> None:
        if self._guard_prompt_shown:
            return
        show_guard_prompt(action, self._guard)
        self._guard_prompt_shown = True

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

    def _snapshot_baseline(self, contact_name: str, emitter: EventEmitter | None) -> dict[str, Any]:
        image = self._capture_for_chat()
        result = self.vision.analyze(
            image,
            "reply_check",
            extra_context=(
                f"联系人: {contact_name}，记录当前 latest_messages 作为基线；"
                "此时尚未发送新消息，reply_is_new 应为 false"
            ),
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

        self._maybe_show_guard_prompt("打开微信")
        rect = self.desktop.find_wechat_window()
        if rect is None:
            self.desktop.launch_wechat()
            return "已通过可执行文件启动微信"
        self.desktop.focus_wechat()
        return "已聚焦现有微信窗口"

    def find_contact(self, contact_name: str, emitter: EventEmitter | None = None) -> str:
        if not contact_name.strip():
            raise ValueError("联系人名称不能为空")

        def _run(_attempt: int) -> str:
            if emitter:
                emitter.status("searching", f"搜索联系人: {contact_name}")

            self._maybe_show_guard_prompt(f"搜索联系人 {contact_name}")
            self.desktop.focus_wechat()
            self.desktop.dismiss_overlays(times=1)
            self.desktop.open_contact_by_search(contact_name)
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

            self._maybe_show_guard_prompt(f"向 {contact_name} 发送消息")
            self._ensure_contact(contact_name, emitter)
            baseline = self._snapshot_baseline(contact_name, emitter)

            self.desktop.dismiss_overlays()
            self.desktop.send_via_clipboard(message)
            self.desktop.wait_ui_stable()

            verify_image = self._capture_for_chat()
            verify = self.vision.analyze(
                verify_image,
                "message_verify",
                extra_context=(
                    f"目标联系人: {contact_name}；"
                    f"期望发送文本: {message[:80]}；"
                    f"发送前基线消息: {json.dumps(baseline.get('latest_messages') or [], ensure_ascii=False)[:500]}"
                ),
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

            self._maybe_show_guard_prompt(f"向 {contact_name} 发送文件")
            self._ensure_contact(contact_name, emitter)
            baseline = self._snapshot_baseline(contact_name, emitter)

            self.desktop.dismiss_overlays()
            self.desktop.paste_files(validated)
            self.desktop.press("enter")
            self.desktop.wait_ui_stable(self.settings.post_action_delay * 2)

            verify_image = self._capture_for_chat()
            verify = self.vision.analyze(
                verify_image,
                "message_verify",
                extra_context=(
                    f"目标联系人: {contact_name}；"
                    f"期望发送文件: {file_names}；"
                    f"文件消息 has_file 应为 true；"
                    f"发送前基线消息: {json.dumps(baseline.get('latest_messages') or [], ensure_ascii=False)[:500]}"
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
        anchor = self._last_sent_message or ""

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
                    f"锚点消息（我方最近发送）: {anchor[:200]}；"
                    "仅当对方最新消息不同于基线且出现在锚点之后时 reply_is_new=true"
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
