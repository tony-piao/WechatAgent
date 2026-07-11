from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    kimi_api_key: str = Field(default="", alias="KIMI_API_KEY")
    kimi_base_url: str = Field(
        default="https://api.moonshot.cn/v1",
        alias="KIMI_BASE_URL",
    )
    kimi_model: str = Field(
        default="moonshot-v1-8k-vision-preview",
        alias="KIMI_MODEL",
    )

    wechat_exe_path: str | None = Field(default=None, alias="WECHAT_EXE_PATH")
    allowed_file_dirs: Annotated[list[Path], NoDecode] = Field(
        default_factory=list,
        alias="ALLOWED_FILE_DIRS",
    )
    max_retries: int = Field(default=3, alias="MAX_RETRIES")
    action_delay: float = Field(default=0.5, alias="ACTION_DELAY")
    post_action_delay: float = Field(default=0.8, alias="POST_ACTION_DELAY")
    vision_min_confidence: float = Field(default=0.85, alias="VISION_MIN_CONFIDENCE")
    force_reverify_contact: bool = Field(default=True, alias="FORCE_REVERIFY_CONTACT")

    search_mode: Literal["hotkey"] = Field(default="hotkey", alias="SEARCH_MODE")
    guard_enabled: bool = Field(default=True, alias="GUARD_ENABLED")
    user_idle_seconds: float = Field(default=0.0, alias="USER_IDLE_SECONDS")
    user_idle_timeout: float = Field(default=30.0, alias="USER_IDLE_TIMEOUT")
    step_retries: int = Field(default=2, alias="STEP_RETRIES")
    guard_prompt_enabled: bool = Field(default=True, alias="GUARD_PROMPT_ENABLED")
    guard_prompt_timeout: float = Field(default=10.0, alias="GUARD_PROMPT_TIMEOUT")
    wechat_startup_wait: float = Field(default=20.0, alias="WECHAT_STARTUP_WAIT")

    screenshot_format: Literal["png", "jpeg"] = "png"
    wechat_window_title: str = Field(default="微信;Weixin", alias="WECHAT_WINDOW_TITLE")
    wechat_process_names: str = Field(default="Weixin.exe;WeChat.exe", alias="WECHAT_PROCESS_NAMES")

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8765, alias="API_PORT")

    @field_validator("allowed_file_dirs", mode="before")
    @classmethod
    def parse_allowed_dirs(cls, value: object) -> list[Path]:
        if value is None or value == "":
            return []
        if isinstance(value, list):
            return [Path(str(item)).resolve() for item in value]
        if isinstance(value, str):
            parts = [part.strip() for part in value.replace(";", os.pathsep).split(os.pathsep)]
            return [Path(part).resolve() for part in parts if part]
        return [Path(str(value)).resolve()]

    @field_validator("wechat_exe_path", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: object) -> str | None:
        if value is None or str(value).strip() == "":
            return None
        return str(value)

    def wechat_window_titles(self) -> list[str]:
        return [part.strip() for part in self.wechat_window_title.split(";") if part.strip()]

    def wechat_process_names_list(self) -> list[str]:
        names = [part.strip() for part in self.wechat_process_names.split(";") if part.strip()]
        if self.wechat_exe_path:
            exe_name = Path(self.wechat_exe_path).name
            if exe_name and exe_name not in names:
                names.append(exe_name)
        return [name.lower() for name in names]

    def validate_file_path(self, file_path: str | Path) -> Path:
        resolved = Path(file_path).resolve()
        if not resolved.exists():
            raise ValueError(f"文件不存在: {resolved}")
        if not resolved.is_file():
            raise ValueError(f"路径不是文件: {resolved}")
        if not self.allowed_file_dirs:
            raise ValueError("未配置 ALLOWED_FILE_DIRS，拒绝发送文件")
        for allowed in self.allowed_file_dirs:
            try:
                resolved.relative_to(allowed)
                return resolved
            except ValueError:
                continue
        raise ValueError(f"文件路径不在允许目录内: {resolved}")


@lru_cache
def get_settings() -> Settings:
    return Settings()
