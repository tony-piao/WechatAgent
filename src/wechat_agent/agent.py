from __future__ import annotations

import logging
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from wechat_agent.config import Settings, get_settings
from wechat_agent.events import EventEmitter
from wechat_agent.wechat_rpa import WeChatRPA

logger = logging.getLogger(__name__)

AGENT_SYSTEM = """你是微信桌面自动化助手，通过工具操控 Windows 微信/Weixin PC 客户端。
执行顺序建议：open_wechat -> send_until_success（含搜索、发送、截图校验）-> check_reply（仅在发送成功后）。
规则：
- 优先使用 send_until_success 一次性完成「找联系人+发送+校验」，不要单独调用 send_text 除非必要
- 若工具返回联系人校验失败，必须先 find_contact 再 send_until_success
- check_reply 仅在确认消息已发送成功后调用
- 工具失败时说明原因；向用户汇报时使用简洁中文"""


class FindContactInput(BaseModel):
    contact_name: str = Field(description="要搜索并打开的联系人或群聊名称")


class SendTextInput(BaseModel):
    contact_name: str = Field(description="联系人或群聊名称")
    message: str = Field(description="要发送的文本消息")


class SendFilesInput(BaseModel):
    contact_name: str = Field(description="联系人或群聊名称")
    file_paths: list[str] = Field(description="要发送的文件绝对路径列表")


class CheckReplyInput(BaseModel):
    contact_name: str = Field(description="联系人或群聊名称")
    timeout_seconds: float = Field(default=30.0, description="等待回复超时秒数")


class SendUntilSuccessInput(BaseModel):
    contact_name: str = Field(description="联系人或群聊名称")
    message: str = Field(default="", description="要发送的文本，可为空")
    file_paths: list[str] | None = Field(default=None, description="要发送的文件路径列表，可为空")


class OpenWechatInput(BaseModel):
    """open_wechat 无参数，提供空 schema 避免 LangChain 传入 kwargs 包装。"""


def _normalize_tool_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    cleaned = {
        key: value
        for key, value in kwargs.items()
        if key not in {"emitter", "run_manager", "callbacks", "config"}
    }
    if len(cleaned) == 1 and "kwargs" in cleaned and isinstance(cleaned["kwargs"], dict):
        return cleaned["kwargs"]
    return cleaned


class WeChatAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        rpa: WeChatRPA | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.rpa = rpa or WeChatRPA(self.settings)
        self._llm = ChatOpenAI(
            model=self.settings.kimi_model,
            api_key=self.settings.kimi_api_key,
            base_url=self.settings.kimi_base_url,
            temperature=0.2,
        )

    def _wrap_tool(
        self,
        name: str,
        fn,
        args_schema: type[BaseModel] | None = None,
        description: str = "",
    ) -> StructuredTool:
        emitter_holder: dict[str, EventEmitter | None] = {"emitter": None}

        def _call(**kwargs: Any) -> str:
            emitter = emitter_holder["emitter"]
            tool_kwargs = _normalize_tool_kwargs(kwargs)
            if emitter:
                emitter.tool_call(name, tool_kwargs)
                emitter.thinking(f"准备执行工具 {name}")
            try:
                if "emitter" in fn.__code__.co_varnames:
                    result = fn(emitter=emitter, **tool_kwargs)
                else:
                    result = fn(**tool_kwargs)
                if emitter:
                    emitter.tool_result(name, str(result), success=True)
                return str(result)
            except Exception as exc:
                if emitter:
                    emitter.tool_result(name, str(exc), success=False)
                    emitter.error(str(exc), retryable=True)
                raise

        tool = StructuredTool.from_function(
            func=_call,
            name=name,
            description=description,
            args_schema=args_schema,
        )
        tool._emitter_holder = emitter_holder  # type: ignore[attr-defined]
        return tool

    def build_tools(self) -> list[StructuredTool]:
        rpa = self.rpa

        def open_wechat(emitter: EventEmitter | None = None) -> str:
            return rpa.open_wechat(emitter)

        def find_contact(contact_name: str, emitter: EventEmitter | None = None) -> str:
            return rpa.find_contact(contact_name, emitter)

        def send_text(contact_name: str, message: str, emitter: EventEmitter | None = None) -> str:
            return rpa.send_text(contact_name, message, emitter)

        def send_files(contact_name: str, file_paths: list[str], emitter: EventEmitter | None = None) -> str:
            return rpa.send_files(contact_name, file_paths, emitter)

        def check_reply(
            contact_name: str,
            timeout_seconds: float = 30.0,
            emitter: EventEmitter | None = None,
        ) -> str:
            return rpa.check_reply(contact_name, timeout_seconds, emitter)

        def send_until_success(
            contact_name: str,
            message: str = "",
            file_paths: list[str] | None = None,
            emitter: EventEmitter | None = None,
        ) -> str:
            return rpa.send_until_success(contact_name, message, file_paths, emitter)

        return [
            self._wrap_tool(
                "open_wechat",
                open_wechat,
                args_schema=OpenWechatInput,
                description="打开或聚焦微信 PC 客户端",
            ),
            self._wrap_tool(
                "find_contact",
                find_contact,
                args_schema=FindContactInput,
                description="搜索并打开指定联系人或群聊",
            ),
            self._wrap_tool(
                "send_text",
                send_text,
                args_schema=SendTextInput,
                description="向联系人发送文本消息并截图验证",
            ),
            self._wrap_tool(
                "send_files",
                send_files,
                args_schema=SendFilesInput,
                description="向联系人发送文件并截图验证",
            ),
            self._wrap_tool(
                "check_reply",
                check_reply,
                args_schema=CheckReplyInput,
                description="等待并识别联系人回复",
            ),
            self._wrap_tool(
                "send_until_success",
                send_until_success,
                args_schema=SendUntilSuccessInput,
                description="发送文本和/或文件，失败自动重试直至成功",
            ),
        ]

    def _bind_emitter(self, tools: list[StructuredTool], emitter: EventEmitter) -> None:
        for tool in tools:
            holder = getattr(tool, "_emitter_holder", None)
            if holder is not None:
                holder["emitter"] = emitter

    def run(self, user_message: str, emitter: EventEmitter) -> str:
        tools = self.build_tools()
        self._bind_emitter(tools, emitter)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", AGENT_SYSTEM),
                ("human", "{input}"),
                MessagesPlaceholder("agent_scratchpad"),
            ]
        )

        agent = create_tool_calling_agent(self._llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=12)

        emitter.thinking("Agent 开始分析用户请求")
        emitter.status("running", "LangChain Agent 执行中")

        try:
            result = executor.invoke({"input": user_message})
            output = str(result.get("output", ""))
            emitter.message(output)
            emitter.status("completed", "任务完成")
            return output
        except Exception as exc:
            logger.exception("Agent 执行失败: %s", exc)
            emitter.error(str(exc), retryable=False)
            emitter.status("failed", str(exc))
            raise


def build_agent(settings: Settings | None = None) -> WeChatAgent:
    return WeChatAgent(settings=settings)
