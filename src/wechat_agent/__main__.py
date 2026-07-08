import uvicorn

from wechat_agent.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "wechat_agent.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
