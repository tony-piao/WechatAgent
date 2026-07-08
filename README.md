# WeChat Desktop Agent

LangChain + Kimi Vision + pyautogui 驱动的微信 PC 客户端桌面自动化 Agent。

## 环境要求

- Windows 10/11 + 微信 PC 客户端（窗口需可见）
- Python 3.10+
- Moonshot Kimi API Key（支持 Vision 的模型）

## 快速开始

```bash
pip install -e ".[dev]"
copy .env.example .env
# 编辑 .env 填入 KIMI_API_KEY、ALLOWED_FILE_DIRS 等

python -m wechat_agent
# 或: uvicorn wechat_agent.api:app --host 0.0.0.0 --port 8765
```

启动后打开浏览器访问 `http://localhost:8765/`，可在 Web 控制台提交任务并实时查看 SSE 事件流。

## API

### 创建任务

```http
POST /api/agent/runs
Content-Type: application/json

{
  "message": "给张三发送消息：你好",
  "contact": "张三",
  "file_paths": ["D:\\files\\report.pdf"]
}
```

### SSE 事件流

```http
GET /api/agent/runs/{run_id}/events
```

事件类型：`thinking` | `vision` | `tool_call` | `tool_result` | `message` | `status` | `error`

## 项目结构

```
src/wechat_agent/
  config.py      # 配置
  desktop.py     # pyautogui 桌面自动化
  vision.py      # Kimi 图像识别
  wechat_rpa.py  # 微信业务动作
  agent.py       # LangChain Agent
  api.py         # FastAPI + SSE
```

## 测试

```bash
pytest
```
