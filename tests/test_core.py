from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from wechat_agent.config import Settings
from wechat_agent.desktop import DesktopAutomation, WindowRect
from wechat_agent.guard import GuardOptions, seconds_since_last_input, wait_user_idle
from wechat_agent.validators import (
    assert_contact_match,
    assert_reply_valid,
    assert_search_candidate,
    assert_send_success,
)
from wechat_agent.vision import VisionClient
from wechat_agent.wechat_rpa import WeChatRPA


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    return Settings(
        KIMI_API_KEY="test-key",
        ALLOWED_FILE_DIRS=str(allowed),
        MAX_RETRIES=2,
        ACTION_DELAY=0.01,
        POST_ACTION_DELAY=0.01,
        VISION_MIN_CONFIDENCE=0.85,
        FORCE_REVERIFY_CONTACT=True,
        WECHAT_WINDOW_TITLE="微信;Weixin",
        GUARD_ENABLED=False,
        GUARD_PROMPT_ENABLED=False,
    )


@pytest.fixture
def sample_image() -> Image.Image:
    return Image.new("RGB", (800, 600), color=(240, 240, 240))


def _header_ok(name: str) -> dict:
    return {
        "page": "chat",
        "active_contact": name,
        "is_exact_match": True,
        "confidence": 0.95,
    }


def _send_ok(name: str, message: str) -> dict:
    return {
        "page": "chat",
        "active_contact": name,
        "send_success": True,
        "contact_matches_target": True,
        "message_in_latest_self": True,
        "latest_messages": [{"sender": "self", "text": message, "has_file": False}],
        "confidence": 0.95,
    }


def _baseline_ok(name: str) -> dict:
    return {
        "page": "chat",
        "active_contact": name,
        "latest_messages": [{"sender": "self", "text": "旧消息", "has_file": False}],
        "has_reply_from_other": False,
        "reply_is_new": False,
        "confidence": 0.9,
    }


class TestConfig:
    def test_validate_file_path_success(self, settings: Settings, tmp_path: Path) -> None:
        allowed = settings.allowed_file_dirs[0]
        file_path = allowed / "doc.txt"
        file_path.write_text("hello", encoding="utf-8")
        resolved = settings.validate_file_path(file_path)
        assert resolved == file_path.resolve()

    def test_wechat_window_titles(self, settings: Settings) -> None:
        assert settings.wechat_window_titles() == ["微信", "Weixin"]

    def test_wechat_process_names_from_exe(self, settings: Settings) -> None:
        s = Settings(
            KIMI_API_KEY="k",
            ALLOWED_FILE_DIRS="C:\\temp",
            WECHAT_EXE_PATH=r"D:\softwares\weixin\Weixin\Weixin.exe",
        )
        assert "weixin.exe" in s.wechat_process_names_list()

    def test_guard_options_from_settings(self, settings: Settings) -> None:
        opts = GuardOptions.from_settings(settings)
        assert opts.enabled is False
        assert opts.prompt_enabled is False


class TestGuard:
    def test_wait_user_idle_skips_when_disabled(self, settings: Settings) -> None:
        opts = GuardOptions(enabled=False, user_idle_seconds=5.0)
        wait_user_idle(opts)

    def test_seconds_since_last_input_non_negative(self) -> None:
        assert seconds_since_last_input() >= 0.0


class TestValidators:
    def test_assert_search_candidate_rejects_low_confidence(self) -> None:
        with pytest.raises(ValueError, match="高置信度"):
            assert_search_candidate(
                {"best_match": {"name": "张三", "confidence": 0.5, "matched": False, "x": 1, "y": 2}},
                "张三",
                0.85,
            )

    def test_assert_contact_match_rejects_mismatch(self) -> None:
        with pytest.raises(ValueError, match="不匹配"):
            assert_contact_match(
                {"active_contact": "李四", "is_exact_match": False, "confidence": 0.95},
                "张三",
                0.85,
            )

    def test_assert_send_success_requires_contact_match(self) -> None:
        with pytest.raises(ValueError, match="聊天对象不匹配"):
            assert_send_success(
                {
                    "send_success": True,
                    "contact_matches_target": False,
                    "active_contact": "李四",
                    "confidence": 0.95,
                },
                "张三",
                "你好",
                0.85,
            )

    def test_assert_reply_valid_rejects_old_reply(self) -> None:
        with pytest.raises(ValueError, match="历史消息"):
            assert_reply_valid(
                {
                    "active_contact": "张三",
                    "has_reply_from_other": True,
                    "reply_is_new": False,
                    "reply_text": "旧回复",
                    "confidence": 0.95,
                },
                "张三",
                0.85,
            )


class TestVision:
    def test_extract_json_strips_markdown(self) -> None:
        client = VisionClient(Settings(KIMI_API_KEY="k", ALLOWED_FILE_DIRS="C:\\"))
        raw = '```json\n{"page": "chat", "confidence": 0.9}\n```'
        parsed = client._extract_json(raw)
        assert parsed["page"] == "chat"

    def test_analyze_retries_on_bad_json(self, settings: Settings, sample_image: Image.Image) -> None:
        client = VisionClient(settings)
        good = {"page": "chat", "send_success": True, "confidence": 0.95}
        with patch.object(client, "_call_model", side_effect=["not-json", json.dumps(good)]):
            result = client.analyze(sample_image, "message_verify")
        assert result["send_success"] is True

    def test_is_available(self, settings: Settings) -> None:
        client = VisionClient(settings)
        assert client.is_available is True


class TestDesktop:
    def test_window_rect_chat_region(self) -> None:
        rect = WindowRect(left=0, top=0, width=1000, height=800)
        chat = rect.chat_region(0.3)
        assert chat.left == 300
        assert chat.width == 700

    def test_window_rect_sidebar_region(self) -> None:
        rect = WindowRect(left=0, top=0, width=1000, height=800)
        sidebar = rect.sidebar_region(0.3)
        assert sidebar.left == 0
        assert sidebar.width == 300


class TestWeChatRPA:
    def _make_rpa(self, settings: Settings) -> tuple[WeChatRPA, MagicMock, MagicMock]:
        desktop = MagicMock()
        desktop.window_rect = WindowRect(0, 0, 800, 600)
        img = Image.new("RGB", (800, 600))
        desktop.capture_wechat.return_value = img
        desktop.capture_chat_region.return_value = img
        desktop.capture_sidebar_region.return_value = img
        vision = MagicMock()
        rpa = WeChatRPA(settings=settings, desktop=desktop, vision=vision)
        return rpa, desktop, vision

    def test_find_contact_requires_header_gate(self, settings: Settings) -> None:
        rpa, desktop, vision = self._make_rpa(settings)
        vision.analyze.return_value = _header_ok("李四")
        with pytest.raises(RuntimeError, match="重试后仍失败"):
            rpa.find_contact("张三")
        desktop.open_contact_by_search.assert_called_with("张三")

    def test_find_contact_passes_with_gate(self, settings: Settings) -> None:
        rpa, desktop, vision = self._make_rpa(settings)
        vision.analyze.return_value = _header_ok("张三")
        result = rpa.find_contact("张三")
        assert "门禁校验" in result
        desktop.open_contact_by_search.assert_called_with("张三")
        vision.analyze.assert_called_once()

    def test_search_rejects_folder_type(self) -> None:
        with pytest.raises(ValueError, match="不允许的类型"):
            assert_search_candidate(
                {
                    "best_match": {
                        "name": "张三",
                        "type": "folder",
                        "x": 1,
                        "y": 2,
                        "confidence": 0.95,
                        "matched": True,
                    }
                },
                "张三",
                0.85,
            )

    def test_send_text_rejects_wrong_contact(self, settings: Settings) -> None:
        rpa, desktop, vision = self._make_rpa(settings)
        vision.analyze.side_effect = [
            _header_ok("李四"),
            _header_ok("张三"),
            _baseline_ok("张三"),
            _send_ok("李四", "你好"),
        ]
        with pytest.raises(RuntimeError, match="重试后仍失败"):
            rpa.send_text("张三", "你好")
        desktop.send_via_clipboard.assert_called_with("你好")

    def test_send_text_success_with_gates(self, settings: Settings) -> None:
        rpa, desktop, vision = self._make_rpa(settings)
        rpa._current_contact = "张三"
        vision.analyze.side_effect = [
            _header_ok("张三"),
            _baseline_ok("张三"),
            _send_ok("张三", "你好"),
        ]
        result = rpa.send_text("张三", "你好")
        assert "双重校验" in result
        desktop.send_via_clipboard.assert_called_with("你好")

    def test_check_reply_timeout_raises(self, settings: Settings) -> None:
        rpa, _, vision = self._make_rpa(settings)
        rpa._current_contact = "张三"
        vision.analyze.side_effect = [
            _header_ok("张三"),
            _baseline_ok("张三"),
            _baseline_ok("张三"),
        ]
        with pytest.raises(RuntimeError, match="未检测到"):
            rpa.check_reply("张三", timeout_seconds=0.1)

    def test_check_reply_detects_new_message(self, settings: Settings) -> None:
        rpa, _, vision = self._make_rpa(settings)
        rpa._current_contact = "张三"
        rpa._reply_baseline = {"latest_messages": [], "contact": "张三"}
        rpa._last_sent_message = "请回复收到"
        vision.analyze.side_effect = [
            _header_ok("张三"),
            {
                "active_contact": "张三",
                "has_reply_from_other": True,
                "reply_is_new": True,
                "reply_text": "收到了",
                "confidence": 0.95,
            },
        ]
        result = rpa.check_reply("张三", timeout_seconds=1.0)
        assert "收到了" in result


class TestAgentTools:
    def test_open_wechat_accepts_langchain_kwargs_wrapper(self, settings: Settings) -> None:
        from wechat_agent.agent import WeChatAgent
        from wechat_agent.events import EventEmitter

        rpa = MagicMock()
        rpa.open_wechat.return_value = "已聚焦现有微信窗口"
        agent = WeChatAgent(settings=settings, rpa=rpa)
        tools = agent.build_tools()
        open_tool = next(t for t in tools if t.name == "open_wechat")

        emitter = EventEmitter("test-run")
        agent._bind_emitter(tools, emitter)

        result = open_tool.invoke({"kwargs": {}})
        assert result == "已聚焦现有微信窗口"
