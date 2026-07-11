# WeChat Desktop Agent

LangChain + Kimi Vision + pyautogui 驱动的微信 PC 客户端桌面自动化 Agent。

采用 **确定性自动化执行 + Kimi Vision 截图确认** 架构：搜索、发送等操作用热键和剪贴板完成，发送结果与回复检测仍由大模型视觉识别确认。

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

自动化执行期间请尽量不要操作键盘和鼠标，以提高成功率。

## 执行流程

1. **搜索联系人**：`Ctrl+F` → 粘贴联系人名 → `Enter`
2. **Vision 确认**：截图确认当前聊天对象是否正确
3. **发送消息**：剪贴板粘贴 → `Enter`
4. **Vision 确认**：截图确认消息是否出现在聊天区
5. **检查回复**：轮询截图，由 Vision 判断对方是否有新回复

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
  guard.py       # 用户空闲守护与重试
  desktop.py     # pyautogui 桌面自动化
  vision.py      # Kimi 图像识别（仅确认）
  wechat_rpa.py  # 微信业务动作
  agent.py       # LangChain Agent
  api.py         # FastAPI + SSE
```

## 测试

```bash
pytest
```
