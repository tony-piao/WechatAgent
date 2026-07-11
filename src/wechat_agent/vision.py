from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any, Literal

from openai import OpenAI
from PIL import Image

from wechat_agent.config import Settings, get_settings
from wechat_agent.events import EventEmitter

logger = logging.getLogger(__name__)

VisionTask = Literal[
    "chat_header_verify",
    "message_verify",
    "reply_check",
]


SYSTEM_PROMPT = """你是微信/Weixin PC 客户端界面分析助手。
根据截图返回严格 JSON，不要输出 markdown 代码块或额外说明。
你的职责是**确认**自动化操作结果（聊天对象、消息是否发送、对方是否回复），不需要返回点击坐标。
规则：
- 看不清、不确定时必须返回 confidence <= 0.5，且相关布尔值为 false
- 联系人名称匹配：目标名与显示名完全一致，或显示名以目标名开头（备注/群名可接受包含关系）
- 区分「自己发送的消息」与「对方发送的消息」
- 判断新回复时，必须结合基线消息和锚点消息，排除历史消息误判
"""


TASK_PROMPTS: dict[VisionTask, str] = {
    "chat_header_verify": """分析聊天窗口右侧顶部的当前会话标题，返回 JSON：
{
  "page": "chat|unknown",
  "active_contact": "当前聊天对象显示名",
  "is_exact_match": false,
  "confidence": 0.0,
  "summary": "简短描述"
}
要求：判断 active_contact 是否与目标联系人匹配。""",
    "message_verify": """分析聊天窗口截图，确认消息是否已成功发送到当前会话，返回 JSON：
{
  "page": "chat|unknown",
  "active_contact": "当前聊天顶部显示名",
  "latest_messages": [
    {"sender": "self|other|system", "text": "消息内容", "has_file": false}
  ],
  "send_success": false,
  "contact_matches_target": false,
  "message_in_latest_self": false,
  "confidence": 0.0
}
要求：
- send_success 仅当期望内容出现在最新 self 消息且输入框已清空时为 true
- 若提供了锚点消息，期望内容必须出现在锚点消息之后
- 文件消息 has_file 应为 true""",
    "reply_check": """分析聊天窗口截图，判断对方是否在基线消息之后回复，返回 JSON：
{
  "page": "chat|unknown",
  "active_contact": "当前聊天顶部显示名",
  "latest_messages": [
    {"sender": "self|other|system", "text": "消息内容", "has_file": false}
  ],
  "has_reply_from_other": false,
  "reply_is_new": false,
  "reply_text": "对方最新回复文本或 null",
  "confidence": 0.0
}
要求：
- reply_is_new 仅当对方最新消息不同于基线中最后一条 other 消息时为 true
- 若提供了锚点消息，对方回复必须出现在锚点消息之后
- 不要把历史消息或自己发送的消息误判为对方新回复""",
}


class VisionClient:
    """封装 Kimi 图像识别，将微信截图解析为结构化 JSON。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.kimi_api_key:
            raise ValueError("KIMI_API_KEY 未配置")
        self._client = OpenAI(
            api_key=self.settings.kimi_api_key,
            base_url=self.settings.kimi_base_url,
        )

    @property
    def is_available(self) -> bool:
        return bool(self.settings.kimi_api_key)

    @property
    def min_confidence(self) -> float:
        return self.settings.vision_min_confidence

    def _encode_image(self, image: Image.Image) -> str:
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def _extract_json(self, text: str) -> dict[str, Any]:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        return json.loads(text)

    def _call_model(
        self,
        image: Image.Image,
        task: VisionTask,
        extra_context: str = "",
    ) -> str:
        prompt = TASK_PROMPTS[task]
        if extra_context:
            prompt = f"{prompt}\n\n补充上下文：{extra_context}"

        response = self._client.chat.completions.create(
            model=self.settings.kimi_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": self._encode_image(image)},
                        },
                    ],
                },
            ],
            temperature=0.1,
        )
        content = response.choices[0].message.content or ""
        return content.strip()

    def analyze(
        self,
        image: Image.Image,
        task: VisionTask,
        *,
        extra_context: str = "",
        emitter: EventEmitter | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                if emitter:
                    emitter.vision(
                        stage="request",
                        target=task,
                        summary=f"第 {attempt + 1} 次识别请求",
                    )
                raw_text = self._call_model(image, task, extra_context)
                parsed = self._extract_json(raw_text)
                if emitter:
                    emitter.vision(
                        stage="result",
                        target=task,
                        confidence=float(parsed.get("confidence") or 0),
                        summary=str(
                            parsed.get("summary")
                            or parsed.get("active_contact")
                            or parsed.get("page")
                            or "识别完成"
                        ),
                        raw=parsed,
                    )
                return parsed
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning("Kimi 视觉 JSON 解析失败 (attempt=%s): %s", attempt + 1, exc)
                if emitter:
                    emitter.vision(stage="parse_error", target=task, summary=str(exc))
            except Exception as exc:
                last_error = exc
                logger.exception("Kimi 视觉请求失败: %s", exc)
                if emitter:
                    emitter.error(f"Kimi 视觉请求失败: {exc}", retryable=True)
                raise

        message = f"Kimi 视觉返回无法解析为 JSON: {last_error}"
        if emitter:
            emitter.error(message, retryable=False)
        raise ValueError(message)
