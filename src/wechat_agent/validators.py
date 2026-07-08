from __future__ import annotations

from typing import Any

_ALLOWED_SEARCH_TYPES = {"contact", "group"}


def _is_allowed_search_type(item_type: str | None) -> bool:
    if not item_type:
        return True
    normalized = str(item_type).lower()
    return normalized in _ALLOWED_SEARCH_TYPES


def _confidence(result: dict[str, Any]) -> float:
    try:
        return float(result.get("confidence") or 0)
    except (TypeError, ValueError):
        return 0.0


def _names_match(active: str, target: str) -> bool:
    active = active.strip()
    target = target.strip()
    if not active or not target:
        return False
    if active == target:
        return True
    return target in active or active in target


def assert_confidence(result: dict[str, Any], min_confidence: float, context: str) -> None:
    confidence = _confidence(result)
    if confidence < min_confidence:
        raise ValueError(f"{context} 置信度过低: {confidence:.2f} < {min_confidence}")


def assert_contact_match(result: dict[str, Any], target: str, min_confidence: float) -> None:
    assert_confidence(result, min_confidence, "联系人校验")
    active = str(result.get("active_contact") or result.get("best_match", {}).get("name") or "")
    is_exact = result.get("is_exact_match")
    if is_exact is False:
        raise ValueError(f"当前聊天对象不匹配: 期望 {target}, 实际 {active or '未知'}")
    if not _names_match(active, target):
        raise ValueError(f"当前聊天对象不匹配: 期望 {target}, 实际 {active or '未知'}")


def assert_search_candidate(result: dict[str, Any], target: str, min_confidence: float) -> tuple[int, int]:
    best = result.get("best_match") or {}
    name = str(best.get("name") or "")
    confidence = float(best.get("confidence") or 0)
    matched = best.get("matched")
    item_type = best.get("type")
    x, y = best.get("x"), best.get("y")

    if not _is_allowed_search_type(item_type):
        raise ValueError(f"搜索命中不允许的类型: {item_type}，请选联系人或群聊")

    if matched is False or confidence < min_confidence:
        raise ValueError(f"搜索未找到高置信度匹配: {target} (confidence={confidence:.2f})")

    if x is None or y is None:
        contacts = result.get("contacts") or []
        for item in contacts:
            if not _is_allowed_search_type(item.get("type")):
                continue
            item_name = str(item.get("name") or "")
            item_conf = float(item.get("confidence") or 0)
            if item.get("matched") and item_conf >= min_confidence and _names_match(item_name, target):
                x, y = item.get("x"), item.get("y")
                name = item_name
                confidence = item_conf
                break

    if x is None or y is None:
        raise ValueError(f"未在截图中定位到联系人坐标: {target}")

    if not _names_match(name, target):
        raise ValueError(f"搜索最佳匹配名称不符: 期望 {target}, 候选 {name}")

    return int(x), int(y)


def assert_send_success(
    result: dict[str, Any],
    target: str,
    message: str,
    min_confidence: float,
) -> None:
    assert_confidence(result, min_confidence, "发送校验")

    if not result.get("send_success"):
        raise ValueError("截图验证未确认消息发送成功")

    if result.get("contact_matches_target") is False:
        active = result.get("active_contact") or "未知"
        raise ValueError(f"发送后聊天对象不匹配: 期望 {target}, 实际 {active}")

    if message.strip() and result.get("message_in_latest_self") is False:
        raise ValueError(f"最新消息中未找到发送内容: {message[:80]}")

    active = str(result.get("active_contact") or "")
    if active and not _names_match(active, target):
        raise ValueError(f"发送后聊天对象不匹配: 期望 {target}, 实际 {active}")


def assert_reply_valid(result: dict[str, Any], target: str, min_confidence: float) -> str:
    assert_confidence(result, min_confidence, "回复校验")

    active = str(result.get("active_contact") or "")
    if active and not _names_match(active, target):
        raise ValueError(f"回复检测时聊天对象不匹配: 期望 {target}, 实际 {active}")

    if not result.get("has_reply_from_other"):
        raise ValueError("未检测到对方回复")

    if result.get("reply_is_new") is False:
        raise ValueError("检测到的回复可能是历史消息，非新回复")

    reply_text = str(result.get("reply_text") or "").strip()
    if not reply_text:
        raise ValueError("对方回复文本为空")

    return reply_text
