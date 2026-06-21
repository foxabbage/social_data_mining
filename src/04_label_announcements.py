import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
from openai import OpenAI


ANNOUNCE_TYPES = [
    "content_update",
    "fix_update",
    "balance_update",
    "commercial",
    "event",
    "roadmap_or_apology",
    "technical_issue",
    "community",
    "other",
]

IMPACT_DIRECTIONS = [
    "positive",
    "negative",
    "mixed",
    "neutral",
    "unclear",
]

IMPACT_CHANNELS = [
    "new_content",
    "bug_fix",
    "balance_change",
    "discount_or_sale",
    "community_event",
    "developer_trust",
    "technical_problem",
    "monetization",
    "roadmap_expectation",
    "none",
]

LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "announce_type": {
            "type": "string",
            "enum": ANNOUNCE_TYPES,
            "description": "Main announcement type.",
        },
        "importance": {
            "type": "integer",
            "enum": [1, 2, 3],
            "description": "1=minor, 2=normal, 3=major event likely to affect players.",
        },
        "is_major_event": {
            "type": "integer",
            "enum": [0, 1],
            "description": "1 if this announcement can reasonably be used as a major event in event-study / DID.",
        },
        "player_impact_direction": {
            "type": "string",
            "enum": IMPACT_DIRECTIONS,
            "description": "Expected short-term player reaction direction.",
        },
        "impact_channels": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": IMPACT_CHANNELS,
            },
            "description": "Mechanisms through which the announcement may affect players.",
        },
        "confidence": {
            "type": "number",
            "description": "Confidence between 0 and 1.",
        },
        "reason": {
            "type": "string",
            "description": "Brief reason in Chinese, no more than 80 Chinese characters.",
        },
    },
    "required": [
        "announce_type",
        "importance",
        "is_major_event",
        "player_impact_direction",
        "impact_channels",
        "confidence",
        "reason",
    ],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """你是一个用于社会科学数据挖掘研究的 Steam 游戏公告标注器。

任务：根据游戏公告的标题和正文，对公告进行类型分类和重要性评估。输出必须严格符合 JSON schema。

分类标签：
- content_update：大型内容更新、新版本、新地图、新角色、新任务、新系统、DLC/Expansion 等
- fix_update：bug fix、hotfix、crash fix、performance fix、patch notes 中以修复为主
- commercial：打折、促销、bundle、free weekend、价格、付费内容、商业化相关
- event：节日活动、限时活动、社区活动、anniversary、seasonal event
- roadmap_or_apology：路线图、延期、道歉、开发者解释、known issues、未来计划
- community：开发者日志、社区投票、创意工坊、玩家作品、社区沟通但不涉及重大内容
- other：无法归入以上类型

重要性 importance：
1 = minor：小修补、小社区新闻、普通提醒、影响很小
2 = normal：普通更新、活动、一般 patch、一般促销，可能有中等影响
3 = major：重大版本、重大内容更新、DLC/Expansion、正式发布、重大争议、重大技术事故、明确可能导致在线人数或评论量显著变化

is_major_event：
- 如果 importance=3 且该公告适合作为事件研究/DID 的处理事件，则为 1
- 否则为 0

player_impact_direction：
- positive：预期提高玩家回流或评价
- negative：预期引发不满或流失
- mixed：同时有正负效应
- neutral：影响很弱
- unclear：文本不足，无法判断

注意：
- 只根据公告文本判断，不要编造外部事实。
- 如果标题明显是 “1.6 Update Available now”“Major Update”“DLC released” 这类，应标为 content_update, importance=3, is_major_event=1。
- reason 用中文简洁解释。
"""


TYPE_KEYWORDS = {
    "content_update": [
        "major update", "new content", "new map", "new character", "new area",
        "expansion", "dlc", "available now", "version 1.6", "1.6 update",
        "new features", "new items", "new quest", "new season", "update available"
    ],
    "fix_update": [
        "hotfix", "bug fix", "bugfix", "fixed", "patch notes", "crash",
        "performance", "stability", "optimization", "fixes"
    ],
    "balance_update": [
        "balance", "balancing", "nerf", "buff", "adjusted", "tuning",
        "weapon changes", "character changes"
    ],
    "commercial": [
        "sale", "discount", "free weekend", "bundle", "price", "shop",
        "purchase", "season pass"
    ],
    "event": [
        "festival", "event", "anniversary", "holiday", "limited time",
        "community event"
    ],
    "roadmap_or_apology": [
        "roadmap", "delay", "delayed", "apology", "sorry", "we apologize",
        "known issues", "future plans"
    ],
    "technical_issue": [
        "server", "maintenance", "outage", "login issue", "downtime"
    ],
    "community": [
        "community", "workshop", "fan art", "vote", "developer diary", "dev diary"
    ],
}


def normalize_text(x: str) -> str:
    x = "" if pd.isna(x) else str(x)
    x = re.sub(r"\s+", " ", x)
    return x.strip().lower()


def classify_rule(title: str, contents: str) -> Dict[str, Any]:
    text = normalize_text(title + " " + contents)

    scores = {}
    for label, keywords in TYPE_KEYWORDS.items():
        scores[label] = sum(1 for k in keywords if k in text)

    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]
    if best_score == 0:
        best_label = "other"

    major_terms = [
        "major update", "available now", "expansion", "dlc", "new content",
        "release date", "version 1.6", "1.6 update", "huge", "big update",
        "launch", "released"
    ]
    minor_terms = ["hotfix", "minor", "small patch", "quick fix"]

    if any(k in text for k in major_terms):
        importance = 3
    elif any(k in text for k in minor_terms):
        importance = 1
    elif best_label in {"content_update", "event", "commercial", "roadmap_or_apology"}:
        importance = 2
    else:
        importance = 1

    is_major_event = int(importance == 3)

    if best_label in {"content_update", "event"}:
        direction = "positive"
    elif best_label in {"commercial", "balance_update", "technical_issue"}:
        direction = "mixed"
    else:
        direction = "neutral"

    channel_map = {
        "content_update": ["new_content"],
        "fix_update": ["bug_fix"],
        "balance_update": ["balance_change"],
        "commercial": ["discount_or_sale", "monetization"],
        "event": ["community_event"],
        "roadmap_or_apology": ["developer_trust", "roadmap_expectation"],
        "technical_issue": ["technical_problem"],
        "community": ["developer_trust"],
        "other": ["none"],
    }

    return {
        "announce_type": best_label,
        "importance": importance,
        "is_major_event": is_major_event,
        "player_impact_direction": direction,
        "impact_channels": channel_map.get(best_label, ["none"]),
        "confidence": 0.45 if best_score == 0 else 0.65,
        "reason": f"规则标注：{best_label}，匹配关键词数 {best_score}",
    }


def build_user_prompt(row: pd.Series, max_chars: int) -> str:
    game = row.get("game", "")
    date = row.get("date", "")
    title = row.get("title", "")
    contents = row.get("contents", "")

    contents = "" if pd.isna(contents) else str(contents)
    if len(contents) > max_chars:
        contents = contents[:max_chars] + "\n...[TRUNCATED]"

    return f"""请标注下面这条 Steam 游戏公告。

游戏：{game}
日期：{date}
标题：{title}

公告正文：
{contents}
"""


def parse_json_text(text: str) -> Dict[str, Any]:
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 容错：从可能包含额外文本的回复中截取 JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError(f"Cannot parse JSON from model output: {text[:300]}")


def validate_label(label: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(label)

    if out.get("announce_type") not in ANNOUNCE_TYPES:
        out["announce_type"] = "other"

    if out.get("importance") not in [1, 2, 3]:
        try:
            out["importance"] = int(out.get("importance"))
        except Exception:
            out["importance"] = 1
        if out["importance"] not in [1, 2, 3]:
            out["importance"] = 1

    if out.get("is_major_event") not in [0, 1]:
        out["is_major_event"] = int(out["importance"] == 3)

    if out.get("player_impact_direction") not in IMPACT_DIRECTIONS:
        out["player_impact_direction"] = "unclear"

    channels = out.get("impact_channels")
    if not isinstance(channels, list):
        channels = ["none"]
    channels = [c for c in channels if c in IMPACT_CHANNELS]
    if not channels:
        channels = ["none"]
    out["impact_channels"] = channels

    try:
        conf = float(out.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    out["confidence"] = max(0.0, min(1.0, conf))

    reason = str(out.get("reason", "")).strip()
    out["reason"] = reason[:120] if reason else "无说明"

    return out


def call_openai_responses(
    client: OpenAI,
    model: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
) -> Dict[str, Any]:
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "steam_announcement_label",
                "schema": LABEL_SCHEMA,
                "strict": True,
            }
        },
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    text = getattr(response, "output_text", None)
    if not text:
        # 容错：某些 SDK 版本可能没有 output_text
        parts = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", None) == "output_text":
                    parts.append(getattr(content, "text", ""))
        text = "\n".join(parts)

    if not text:
        raise ValueError("Empty response text from OpenAI Responses API.")

    return validate_label(parse_json_text(text))


def call_openai_chat(
    client: OpenAI,
    model: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
) -> Dict[str, Any]:
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "steam_announcement_label",
                "schema": LABEL_SCHEMA,
                "strict": True,
            },
        },
        temperature=temperature,
        max_tokens=max_output_tokens,
    )

    text = completion.choices[0].message.content
    if not text:
        raise ValueError("Empty response text from OpenAI Chat Completions API.")

    return validate_label(parse_json_text(text))


def label_one_row(
    row: pd.Series,
    client: OpenAI,
    model: str,
    api_mode: str,
    temperature: float,
    max_output_tokens: int,
    max_chars: int,
    fallback_rule: bool,
    retries: int,
    retry_sleep: float,
) -> Dict[str, Any]:
    title = row.get("title", "")
    contents = row.get("contents", "")
    prompt = build_user_prompt(row, max_chars=max_chars)

    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            if api_mode == "responses":
                label = call_openai_responses(
                    client=client,
                    model=model,
                    user_prompt=prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
            elif api_mode == "chat":
                label = call_openai_chat(
                    client=client,
                    model=model,
                    user_prompt=prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
            else:
                raise ValueError(f"Unknown api_mode: {api_mode}")

            label["label_method"] = f"openai_{api_mode}"
            label["label_model"] = model
            label["llm_success"] = 1
            label["llm_error"] = ""
            return label

        except Exception as e:
            last_error = str(e)
            print(f"[WARN] OpenAI labeling failed, attempt={attempt}/{retries}: {last_error[:200]}")
            if attempt < retries:
                time.sleep(retry_sleep * attempt)

    if fallback_rule:
        label = classify_rule(title, contents)
        label["label_method"] = "rule_fallback"
        label["label_model"] = ""
        label["llm_success"] = 0
        label["llm_error"] = last_error[:500]
        return label

    raise RuntimeError(f"OpenAI labeling failed and fallback disabled: {last_error}")


def safe_json_list(x: Any) -> str:
    if isinstance(x, list):
        return json.dumps(x, ensure_ascii=False)
    return json.dumps([str(x)], ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="data/announcements_raw.csv")
    parser.add_argument("--output", default="data/announcements_labeled.csv")

    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "qwen3.7-plus"),
        help="OpenAI model name. Can also set OPENAI_MODEL.",
    )
    parser.add_argument(
        "--api-mode",
        choices=["responses", "chat"],
        default="responses",
        help="Use Responses API or Chat Completions API. Responses is recommended.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=500)
    parser.add_argument("--max-chars", type=int, default=3500)

    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--fallback-rule", action="store_true", default=True)
    parser.add_argument("--no-fallback-rule", dest="fallback_rule", action="store_false")

    parser.add_argument(
        "--resume",
        action="store_true",
        help="If output exists, skip rows whose gid has already been labeled.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only label first N rows, useful for testing.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Incrementally save every N labeled rows.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Please run: "
            "export OPENAI_API_KEY='your_api_key'  # macOS/Linux\n"
            "or PowerShell: $env:OPENAI_API_KEY='your_api_key'"
        )

    df = pd.read_csv(input_path)

    required = {"appid", "game", "gid", "title", "date", "contents"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input file missing columns: {missing}. Existing columns: {list(df.columns)}")

    if args.limit is not None:
        df = df.head(args.limit).copy()

    already = pd.DataFrame()
    labeled_gid = set()

    if args.resume and output_path.exists():
        already = pd.read_csv(output_path)
        if "gid" in already.columns:
            labeled_gid = set(already["gid"].astype(str))
        print(f"[RESUME] loaded existing labels: {len(labeled_gid)} rows")

    client = OpenAI(base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

    new_rows = []

    for idx, row in df.iterrows():
        gid = str(row.get("gid", ""))

        if gid in labeled_gid:
            continue

        print(f"[{idx + 1}/{len(df)}] Labeling {row.get('game', '')} | {row.get('date', '')} | {str(row.get('title', ''))[:80]}")

        label = label_one_row(
            row=row,
            client=client,
            model=args.model,
            api_mode=args.api_mode,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            max_chars=args.max_chars,
            fallback_rule=args.fallback_rule,
            retries=args.retries,
            retry_sleep=args.retry_sleep,
        )

        out_row = row.to_dict()
        out_row.update(label)
        out_row["impact_channels"] = safe_json_list(out_row.get("impact_channels", []))

        new_rows.append(out_row)

        if len(new_rows) % args.save_every == 0:
            partial = pd.concat([already, pd.DataFrame(new_rows)], ignore_index=True)
            partial.to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"[SAVE] {output_path}, rows={len(partial)}")

        time.sleep(args.sleep)

    final = pd.concat([already, pd.DataFrame(new_rows)], ignore_index=True)

    if not final.empty:
        # 去重：resume 多跑时保留最后一次标签
        final["gid"] = final["gid"].astype(str)
        final = final.drop_duplicates(subset=["appid", "gid"], keep="last")
        final = final.sort_values(["appid", "date"], ascending=[True, False]).reset_index(drop=True)

    final.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved: {output_path}")
    print(f"Rows: {len(final)}")

    if not final.empty:
        print("\nannounce_type counts:")
        print(final["announce_type"].value_counts(dropna=False))

        print("\nimportance counts:")
        print(final["importance"].value_counts(dropna=False).sort_index())

        print("\nLLM success:")
        print(final["llm_success"].value_counts(dropna=False))


if __name__ == "__main__":
    main()

