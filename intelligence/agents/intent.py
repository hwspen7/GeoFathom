"""Safe deterministic fallback when no language model is available."""

import re


def fallback_intent(message: str) -> dict[str, str]:
    text = message.strip()
    filters = re.search(
        r"(?:\u8d85\u8fc7|\u81f3\u5c11|\u4ee5\u5185|\u8303\u56f4\u5185|\u5927\u4e8e|\u5c0f\u4e8e|between|within|larger than|smaller than|square meters|\u5e73\u65b9[\u7c73\u516c\u91cc]|\u516c\u9877)",
        text,
        re.IGNORECASE,
    )
    if filters and re.search(
        r"(?:\u627e|\u5bfb|search|find|\u7b5b\u9009|\u54ea\u4e9b|\u6240\u6709)",
        text,
        re.IGNORECASE,
    ):
        return {
            "action": "discover",
            "query": text,
            "explanation": "Spatial feature discovery requires an indexed dataset.",
        }
    text = re.sub(
        r"^(?:\u8bf7|\u9ebb\u70e6|\u53ef\u4ee5)?(?:\u5e2e\u6211|\u7ed9\u6211)?(?:\u67e5\u627e|\u67e5\u8be2|\u5bfb\u627e|\u641c\u7d22|\u5b9a\u4f4d|\u6d4b\u91cf|\u8ba1\u7b97|\u770b\u770b|\u627e\u51fa|\u627e|\u67e5|show me|find|locate|measure|search for)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" ，,。.?!？")
    text = re.sub(
        r"(?:\u7684)?(?:\u5b8c\u6574)?(?:\u5360\u5730)?(?:\u9762\u79ef|\u8fb9\u754c|\u8f6e\u5ed3|\u5468\u957f|\u6709\u591a\u5927|\u5728\u54ea\u91cc|\u4f4d\u7f6e)(?:\u662f\u591a\u5c11|\u6709\u591a\u5c11)?$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" ，,。.?!？")
    return {
        "action": "locate",
        "query": text or message.strip(),
        "explanation": "Direct place search.",
    }
