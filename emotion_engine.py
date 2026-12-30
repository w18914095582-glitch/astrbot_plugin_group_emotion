"""2D Valence-Arousal emotion engine, hysteresis mapping, affinity leverage, and tag parser."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .storage import GroupEmotionRecord, MemberAffinityRecord, clamp

# Bounding regions (v_min, v_max, a_min, a_max) in [-100, 100] x [-100, 100].
# Used both for direct mapping and for hysteresis (±margin) checks.
EMOTION_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "平静": (-12.0, 12.0, -12.0, 12.0),
    "狂喜": (55.0, 100.0, 65.0, 100.0),
    "开心": (12.0, 100.0, 18.0, 65.0),
    "愉悦": (12.0, 100.0, -20.0, 18.0),
    "惬意": (12.0, 100.0, -100.0, -20.0),
    "炸毛": (-100.0, -35.0, 50.0, 100.0),
    "警觉": (-100.0, -12.0, 12.0, 50.0),
    "委屈": (-100.0, -12.0, -20.0, 12.0),
    "冷漠": (-100.0, 12.0, -45.0, -12.0),
    "抑郁": (-100.0, -12.0, -100.0, -45.0),
}

EMOTION_TONE_RULES: dict[str, str] = {
    "平静": "语气自然平稳，正常配合度，按常规长度回复",
    "狂喜": "语气雀跃兴奋有活力，高度配合，可以热情互动或接梗",
    "开心": "语气轻松明快、藏不住笑意，允许轻松接梗，回复自然舒展",
    "愉悦": "语气温和友善、心情不错，配合度高，保持舒适节奏",
    "惬意": "语气慵懒松弛、很放松，简短随和，不急不躁",
    "炸毛": "语气带刺、明显烦躁或不耐烦，配合度降低，回复简短克制",
    "警觉": "语气略微绷着有防备心，减少主动热情，点到为止",
    "委屈": "语气略带别扭、委屈或轻微阴阳小情绪，配合度一般，回复偏短",
    "冷漠": "语气冷淡敷衍、提不起劲，低配合度，尽量简短回复",
    "抑郁": "语气低沉消沉、提不起精神，透着疲惫和无力感，回复偏短偏轻，不太主动延展话题",
}

EMOTION_SELF_REPORT_HINTS: dict[str, str] = {
    "平静": "心情挺平静、没什么特别波动",
    "狂喜": "特别开心、超级兴奋雀跃",
    "开心": "心情很好、挺开心的",
    "愉悦": "心情不错、挺舒心温和",
    "惬意": "挺惬意放松、有点慵懒舒服",
    "炸毛": "有点炸毛、烦躁生气",
    "警觉": "心里绷着、有点防备不太放松",
    "委屈": "有点委屈、心里别扭不太痛快",
    "冷漠": "兴致不高、有点冷淡提不起劲",
    "抑郁": "情绪很低落抑郁、没什么精气神，有点提不起劲",
}

AFFINITY_BEHAVIOR_RULES: dict[str, str] = {
    "敌视": "态度明显冷淡疏离、带有抵触感，回复简短敷衍，不主动搭话或延展话题",
    "冷淡": "态度客气偏冷、保持距离感，点到为止，减少主动延展与热情互动",
    "路人": "态度礼貌自然、保持普通社交距离，正常配合回答",
    "熟人": "态度轻松熟络，愿意多聊几句并顺手接梗，积极性较高",
    "好友": "态度热情积极，主动关心和互动，语气亲近放松、乐于展开聊",
    "挚友": "态度高度热情偏爱、积极主动，亲密自然，乐于分享、哄人或深度互动",
}

# Match [[va:+6,+4]], [[va:+8,+6,+5]], or [[+1,+2,+0]] (when models omit "va:"
# inside double brackets; supports Chinese/English brackets and separators).
VA_TAG_RE = re.compile(
    r"(?:"
    r"[\[\【]{1,2}\s*va\s*[:：]\s*"
    r"([+-]?\d+(?:\.\d+)?)\s*[,，/]\s*"
    r"([+-]?\d+(?:\.\d+)?)"
    r"(?:\s*[,，/]\s*([+-]?\d+(?:\.\d+)?))?"
    r"\s*[\]\】]{1,2}"
    r"|"
    r"[\[\【]{2}\s*"
    r"([+-]\d+(?:\.\d+)?)\s*[,，/]\s*"
    r"([+-]\d+(?:\.\d+)?)"
    r"(?:\s*[,，/]\s*([+-]\d+(?:\.\d+)?))?"
    r"\s*[\]\】]{2}"
    r")",
    re.IGNORECASE,
)

# Dialogue-content cues for intimate interaction, warm care, and negative/hostile speech.
INTIMATE_CUES = (
    "抱抱",
    "拥抱",
    "亲亲",
    "亲一口",
    "么么",
    "贴贴",
    "摸摸头",
    "摸头",
    "蹭蹭",
    "牵手",
    "晚安吻",
    "早安吻",
    "喜欢你",
    "好喜欢",
    "爱你",
    "好爱你",
    "想你",
    "好想你",
    "心动",
    "表白",
    "撒娇",
    "宠你",
    "哄哄",
    "乖乖",
    "依赖",
    "陪着你",
    "好甜",
    "比心",
    "宝贝",
    "亲爱的",
    "mua",
    "kiss",
    "hug",
    "love you",
    "miss you",
)

POSITIVE_CUES = (
    "谢谢",
    "感谢",
    "厉害",
    "牛",
    "强",
    "喜欢",
    "棒",
    "哈哈",
    "笑死",
    "可爱",
    "赞",
    "辛苦",
    "好耶",
    "暖心",
    "安慰",
    "没关系",
    "我陪你",
    "注意休息",
    "照顾好自己",
    "开心",
    "真好",
    "nice",
    "good",
    "thanks",
    "thx",
)

NEGATIVE_CUES = (
    "滚",
    "蠢",
    "傻",
    "闭嘴",
    "烦死",
    "好烦",
    "真烦",
    "烦人",
    "垃圾",
    "废物",
    "讨厌",
    "无语",
    "有病",
    "智障",
    "煞笔",
    "弱智",
    "差劲",
    "恶心",
    "敷衍",
    "难用",
    "好烂",
    "真菜",
    "好菜",
    "吵死了",
    "别吵",
    "关你屁事",
    "不想理",
    "无聊",
    "没劲",
    "扫兴",
    "fuck",
    "shit",
    "stupid",
)

SARCASM_CUES = (
    "呵呵",
    "就这",
    "笑死我了真行",
    "真厉害呢",
    "行吧行吧",
    "随便你",
    "懒得理",
    "服了",
    "得了吧",
    "少来",
)

SAD_CUES = (
    "难过",
    "伤心",
    "失望",
    "心寒",
    "好累",
    "没意思",
    "不想说话",
    "抑郁",
    "emo",
    "孤独",
    "没人理",
    "被忽略",
    "算了吧",
    "随便吧",
    "无所谓",
    "累了",
)


@dataclass(slots=True)
class DialogueContentSignal:
    """Extra mood & affinity signal extracted from dialogue content."""

    bonus_dv: float = 0.0
    bonus_da: float = 0.0
    bonus_daff: float = 0.0
    is_intimate: bool = False
    is_hostile: bool = False


@dataclass(slots=True)
class SettlementResult:
    """Outcome of settling one interaction turn."""

    raw_dv: float
    raw_da: float
    applied_dv: float
    applied_da: float
    delta_affinity: float
    new_valence: float
    new_arousal: float
    new_label: str
    new_affinity: float
    used_fallback: bool
    cooldown_blocked: bool
    backstab_triggered: bool
    intimate_boosted: bool = False


def get_affinity_tier(affinity: float) -> str:
    """Map numeric affinity [-100, 100] to a human-readable relationship tier."""
    if affinity <= -50:
        return "敌视"
    if affinity <= -15:
        return "冷淡"
    if affinity < 20:
        return "路人"
    if affinity < 55:
        return "熟人"
    if affinity < 85:
        return "好友"
    return "挚友"


def _raw_emotion_label(valence: float, arousal: float) -> str:
    """Map (valence, arousal) to an emotion label without hysteresis."""
    if abs(valence) <= 12.0 and abs(arousal) <= 12.0:
        return "平静"

    if valence >= 0:
        if valence <= 12.0:
            return "警觉" if arousal > 12.0 else "冷漠"
        if valence >= 55.0 and arousal >= 65.0:
            return "狂喜"
        if arousal >= 18.0:
            return "开心"
        if arousal > -20.0:
            return "愉悦"
        return "惬意"

    if valence <= -35.0 and arousal >= 50.0:
        return "炸毛"
    if arousal >= 12.0:
        return "警觉"
    if arousal > -20.0:
        return "委屈"
    if arousal > -45.0:
        return "冷漠"
    return "抑郁"


def map_emotion_label(
    valence: float,
    arousal: float,
    previous_label: str | None = None,
    hysteresis_margin: float = 8.0,
) -> str:
    """Map (valence, arousal) to a label with hysteresis debouncing."""
    candidate = _raw_emotion_label(valence, arousal)
    if not previous_label or previous_label == candidate:
        return candidate

    region = EMOTION_REGIONS.get(previous_label)
    if region is None:
        return candidate

    margin = max(0.0, hysteresis_margin)
    v_min, v_max, a_min, a_max = region
    if (
        (v_min - margin) <= valence <= (v_max + margin)
        and (a_min - margin) <= arousal <= (a_max + margin)
    ):
        return previous_label

    return candidate


def decay_group_emotion(
    record: GroupEmotionRecord,
    now: float,
    decay_rate_per_hour: float = 0.15,
    hysteresis_margin: float = 8.0,
) -> GroupEmotionRecord:
    """Pull (valence, arousal) smoothly toward (0, 0) based on elapsed time."""
    if record.updated_at <= 0.0 or now <= record.updated_at:
        return GroupEmotionRecord(
            platform=record.platform,
            group_id=record.group_id,
            valence=record.valence,
            arousal=record.arousal,
            label=record.label,
            updated_at=now if record.updated_at <= 0.0 else record.updated_at,
        )

    elapsed_hours = max(0.0, (now - record.updated_at) / 3600.0)
    rate = max(0.0, decay_rate_per_hour)
    # Good mood fades slightly faster than bad mood; Arousal cools down fastest.
    v_rate = rate * (1.3 if record.valence > 0 else 0.8)
    v_factor = math.exp(-v_rate * elapsed_hours)
    a_factor = math.exp(-rate * 2.5 * elapsed_hours)

    new_v = record.valence * v_factor
    new_a = record.arousal * a_factor
    if abs(new_v) < 0.5:
        new_v = 0.0
    if abs(new_a) < 0.5:
        new_a = 0.0

    new_label = map_emotion_label(
        new_v,
        new_a,
        previous_label=record.label,
        hysteresis_margin=hysteresis_margin,
    )
    return GroupEmotionRecord(
        platform=record.platform,
        group_id=record.group_id,
        valence=round(new_v, 2),
        arousal=round(new_a, 2),
        label=new_label,
        updated_at=now,
    )


def build_system_protocol_prompt() -> str:
    """Compact system-level protocol explaining <emotion_state> and [[va:dV,dA,dAff]]."""
    return (
        "[情绪与好感度协议] 每轮附带的 <emotion_state> 代表你此刻真实的实时情绪和对当前说话人的好感度。"
        "请在不破坏核心人设的前提下，让语气、亲密感、配合度与回复长度自然体现该状态；"
        "当对方口语询问你现在什么心情、状态如何或对ta的看法时，必须与 <emotion_state> 保持一致"
        "（用自然口语表达，不要直接念出数值或英文协议名）。"
        "每次回复最末尾请附带尾标 [[va:±dV,±dA,±dAff]]（整数：dV/dA∈[-15,+15] 表示本次对话对情绪的变动，"
        "dAff∈[-10,+10] 表示对说话人好感度的变动；请敏锐评估负面情绪，不要过度乐观；"
        "参考：普通闲聊 dV 0~+1、dA -2~0、dAff 0~+1，平淡舒缓/安抚降温时 dA 取负值 -2~-6，"
        "夸奖关心 +3~6/+1~3/+2~4，亲密互动/贴贴/抱抱/表白/哄开心 +6~10/+4~7/+5~10，"
        "敷衍/冷淡/吐槽/抱怨/扫兴/泼冷水/质疑 dV -3~-8、dA -3~+3、dAff -1~-3，"
        "失望/冷落/难过/无力时 dV 与 dA 同为负值（-5~-12/-5~-10），"
        "冒犯/阴阳/背刺 -8~-15/+4~+10/-3~-10），严禁在正文中解释该尾标。"
    )


def build_live_state_reminder(
    member: MemberAffinityRecord,
    emotion: GroupEmotionRecord,
) -> str:
    """Build per-turn <emotion_state> reminder injected near the user message."""
    tier = get_affinity_tier(member.affinity)
    tone_rule = EMOTION_TONE_RULES.get(emotion.label, EMOTION_TONE_RULES["平静"])
    self_hint = EMOTION_SELF_REPORT_HINTS.get(
        emotion.label, EMOTION_SELF_REPORT_HINTS["平静"]
    )
    aff_rule = AFFINITY_BEHAVIOR_RULES.get(tier, AFFINITY_BEHAVIOR_RULES["路人"])
    aff_i = int(round(member.affinity))
    v_i = int(round(emotion.valence))
    a_i = int(round(emotion.arousal))
    return (
        "<system_reminder>\n"
        "<emotion_state>\n"
        f"当前实时情绪：{emotion.label}（效价 V:{v_i:+d}，激动度 A:{a_i:+d}）\n"
        f"当前说话人好感度：{aff_i:+d}（关系档位：{tier}）\n"
        f"情绪指引：{tone_rule}；若对方问起你现在的心情，请自然体现为「{self_hint}」。\n"
        f"态度与积极性指引：{aff_rule}。\n"
        "请在回复最末尾输出 [[va:±dV,±dA,±dAff]]。\n"
        "</emotion_state>\n"
        "</system_reminder>"
    )


def build_context_prompt_line(
    member: MemberAffinityRecord,
    emotion: GroupEmotionRecord,
) -> str:
    """Compact 1-line fallback summary (kept for backwards compatibility)."""
    tier = get_affinity_tier(member.affinity)
    tone_rule = EMOTION_TONE_RULES.get(emotion.label, EMOTION_TONE_RULES["平静"])
    aff_i = int(round(member.affinity))
    v_i = int(round(emotion.valence))
    a_i = int(round(emotion.arousal))
    return (
        f"[CTX|aff:{aff_i:+d}({tier})|V:{v_i:+d},A:{a_i:+d}({emotion.label})|"
        f"rule:在不破坏核心人设的前提下,{tone_rule};回复末尾附[[va:±dV,±dA,±dAff]]]"
    )


def extract_and_strip_va_tag(
    text: str,
) -> tuple[str, tuple[float, float, float | None] | None]:
    """Extract [[va:dV,dA]] or [[va:dV,dA,dAff]] and strip all occurrences cleanly."""
    if not text:
        return text, None

    matches = list(VA_TAG_RE.finditer(text))
    if not matches:
        return text, None

    last = matches[-1]
    parsed: tuple[float, float, float | None] | None = None
    try:
        g1 = last.group(1) if last.group(1) is not None else last.group(4)
        g2 = last.group(2) if last.group(2) is not None else last.group(5)
        g3 = last.group(3) if last.group(3) is not None else last.group(6)
        dv = float(g1)
        da = float(g2)
        daff = float(g3) if g3 is not None else None
        parsed = (dv, da, daff)
    except (TypeError, ValueError):
        parsed = None

    cleaned = VA_TAG_RE.sub("", text).rstrip()
    return cleaned, parsed


def analyze_dialogue_content(
    user_text: str, reply_text: str = ""
) -> DialogueContentSignal:
    """Detect intimate, warm, or hostile dialogue content to enrich mood & affinity deltas."""
    u_lower = (user_text or "").lower()
    r_lower = (reply_text or "").lower()
    combined = f"{u_lower} {r_lower}".strip()
    if not combined:
        return DialogueContentSignal()

    intimate_u = sum(1 for kw in INTIMATE_CUES if kw in u_lower)
    intimate_r = sum(1 for kw in INTIMATE_CUES if kw in r_lower)
    pos_u = sum(1 for kw in POSITIVE_CUES if kw in u_lower)
    neg_u = sum(1 for kw in NEGATIVE_CUES if kw in u_lower)
    sar_u = sum(1 for kw in SARCASM_CUES if kw in u_lower)
    sad_u = sum(1 for kw in SAD_CUES if kw in u_lower)

    bonus_dv = 0.0
    bonus_da = 0.0
    bonus_daff = 0.0
    is_intimate = False
    is_hostile = (neg_u + sar_u) > 0

    if not is_hostile and sad_u == 0 and (intimate_u > 0 or (intimate_r >= 2 and pos_u > 0)):
        is_intimate = True
        intensity = min(3, intimate_u + (1 if intimate_r > 0 else 0))
        bonus_dv += 4.5 + 2.0 * intensity  # +6.5 ~ +10.5
        bonus_da += 3.0 + 1.5 * intensity  # +4.5 ~ +7.5
        bonus_daff += 3.0 + 1.5 * intensity  # +4.5 ~ +7.5
    elif not is_hostile and sad_u == 0 and pos_u > 0:
        bonus_dv += min(6.0, 2.5 * pos_u)
        bonus_da += min(4.0, 1.5 * pos_u)
        bonus_daff += min(3.5, 1.2 * pos_u)

    if sad_u > 0 and not is_hostile:
        bonus_dv -= min(10.0, 4.5 * sad_u)
        bonus_da -= min(10.0, 4.5 * sad_u)

    if neg_u > 0:
        bonus_dv -= min(12.0, 5.0 * neg_u)
        bonus_da += min(8.0, 3.0 * neg_u)
        bonus_daff -= min(6.0, 2.5 * neg_u)
    if sar_u > 0:
        bonus_dv -= min(9.0, 4.5 * sar_u)
        bonus_da += min(5.0, 2.5 * sar_u)
        bonus_daff -= min(4.0, 2.0 * sar_u)

    return DialogueContentSignal(
        bonus_dv=round(bonus_dv, 2),
        bonus_da=round(bonus_da, 2),
        bonus_daff=round(bonus_daff, 2),
        is_intimate=is_intimate,
        is_hostile=is_hostile,
    )


def estimate_fallback_delta(
    user_text: str, reply_text: str = ""
) -> tuple[float, float, float]:
    """Lightweight local fallback when LLM omits [[va:...]]."""
    signal = analyze_dialogue_content(user_text, reply_text)
    dv = signal.bonus_dv
    da = signal.bonus_da
    daff = signal.bonus_daff

    combined = (user_text or "").strip()
    if "!" in combined or "！" in combined:
        da += 1.5
    if "?" in combined or "？" in combined:
        da += 0.5

    # Neutral chat stays neutral on V/A instead of inflating positivity
    if dv == 0.0 and not signal.is_hostile and len(combined) >= 2:
        dv = 0.0
        da = 0.0
        daff = 0.3

    return dv, da, daff


def settle_interaction(
    member: MemberAffinityRecord,
    emotion: GroupEmotionRecord,
    raw_dv: float,
    raw_da: float,
    now: float,
    *,
    raw_daff: float | None = None,
    content_signal: DialogueContentSignal | None = None,
    max_delta_per_turn: float = 15.0,
    cooldown_seconds: float = 60.0,
    hysteresis_margin: float = 8.0,
    used_fallback: bool = False,
) -> tuple[MemberAffinityRecord, GroupEmotionRecord, SettlementResult]:
    """Apply dialogue-content bonuses, affinity leverage, backstabbing backlash, and cooldown."""
    limit = max(1.0, float(max_delta_per_turn))
    eff_dv = float(raw_dv)
    eff_da = float(raw_da)
    eff_daff = float(raw_daff) if raw_daff is not None else None
    intimate_boosted = False

    # Merge dialogue-content signal when LLM didn't already use fallback
    if content_signal is not None and not used_fallback:
        if content_signal.is_intimate and eff_dv >= 0:
            intimate_boosted = True
            # Ensure intimate interaction genuinely lifts mood & affinity even if LLM was conservative
            eff_dv = max(eff_dv, content_signal.bonus_dv) + min(3.0, eff_dv * 0.25)
            eff_da = max(eff_da, content_signal.bonus_da)
            if eff_daff is None:
                eff_daff = content_signal.bonus_daff
            else:
                eff_daff = max(eff_daff, content_signal.bonus_daff)
        elif content_signal.is_hostile and eff_dv < 3.0:
            eff_dv = min(eff_dv, content_signal.bonus_dv)
            eff_da = max(eff_da, content_signal.bonus_da)
            if eff_daff is not None:
                eff_daff = min(eff_daff, content_signal.bonus_daff)
        elif content_signal.bonus_dv < 0 and eff_dv < 3.0:
            # Sad/low-energy negative dialogue pulls both V and A down even if LLM was overly polite
            eff_dv = min(eff_dv, content_signal.bonus_dv)
            eff_da = min(eff_da, content_signal.bonus_da)
    elif content_signal is not None and content_signal.is_intimate:
        intimate_boosted = True

    clamped_dv = clamp(eff_dv, -limit, limit)
    clamped_da = clamp(eff_da, -limit, limit)

    aff = member.affinity
    backstab_triggered = False

    # 1. Affinity leverage on (dV, dA) with negativity bias (V drops faster than it rises)
    if clamped_dv > 0:
        if aff >= 20.0:
            mult = 0.85 + 0.35 * (aff / 100.0)
        elif aff < 0.0:
            mult = max(0.35, 0.85 + 0.5 * (aff / 100.0))
        else:
            mult = 0.85
        applied_dv = clamped_dv * mult
        applied_da = clamped_da * (0.85 if aff < 0 else 1.0)
    elif clamped_dv < 0:
        if aff >= 30.0:
            backstab_triggered = True
            v_mult = 1.5 + 1.0 * (aff / 100.0)
            applied_dv = clamped_dv * v_mult
            if clamped_da >= 0:
                spike = abs(clamped_dv) * 0.4 * (aff / 100.0)
                applied_da = clamped_da * (1.0 + 0.8 * (aff / 100.0)) + spike
            else:
                # Heartbreak/disappointment from a close friend deepens low-arousal sadness
                applied_da = clamped_da * (1.0 + 0.5 * (aff / 100.0))
        elif aff < 0.0:
            applied_dv = clamped_dv * 1.25
            applied_da = clamped_da * 1.0
        else:
            applied_dv = clamped_dv * 1.35
            applied_da = clamped_da
    else:
        applied_dv = 0.0
        applied_da = clamped_da

    hard_cap = limit * 1.8
    applied_dv = clamp(applied_dv, -hard_cap, hard_cap)
    applied_da = clamp(applied_da, -hard_cap, hard_cap)

    # High-level saturation damping: strong damping on positive V, lighter damping on negative V
    if emotion.valence > 0 and applied_dv > 0:
        v_damping = max(0.15, 1.0 - (emotion.valence / 100.0) ** 1.1)
        applied_dv *= v_damping
    elif emotion.valence < 0 and applied_dv < 0:
        v_damping = max(0.45, 1.0 - (abs(emotion.valence) / 100.0) ** 1.4)
        applied_dv *= v_damping
    if emotion.arousal * applied_da > 0:
        a_damping = max(0.12, 1.0 - (abs(emotion.arousal) / 100.0) ** 1.1)
        applied_da *= a_damping

    # Conversational arousal cooling: calm/low-arousal turns gently cool down high excitement.
    if emotion.arousal > 25.0 and applied_da <= 2.0 and not backstab_triggered:
        applied_da -= min(4.0, (emotion.arousal - 20.0) * 0.12)

    new_v = clamp(emotion.valence + applied_dv, -100.0, 100.0)
    new_a = clamp(emotion.arousal + applied_da, -100.0, 100.0)
    new_label = map_emotion_label(
        new_v,
        new_a,
        previous_label=emotion.label,
        hysteresis_margin=hysteresis_margin,
    )

    updated_emotion = GroupEmotionRecord(
        platform=emotion.platform,
        group_id=emotion.group_id,
        valence=round(new_v, 2),
        arousal=round(new_a, 2),
        label=new_label,
        updated_at=now,
    )

    # 2. Affinity update with smart anti-spam cooldown
    cooldown_blocked = False
    new_cooldown_until = member.cooldown_until
    delta_aff = 0.0

    if eff_daff is not None:
        candidate_aff = clamp(eff_daff, -12.0, 12.0)
    elif clamped_dv > 0.5:
        candidate_aff = clamp(clamped_dv * 0.3, 0.3, 4.5)
    elif clamped_dv < -0.5:
        penalty_mult = 0.55 if backstab_triggered else 0.35
        candidate_aff = clamp(clamped_dv * penalty_mult, -10.0, -0.5)
    else:
        candidate_aff = 0.0

    if candidate_aff > 0:
        # Intimate / high-impact positive events get a shorter cooldown window
        # so affectionate back-and-forth isn't frozen at +0 for 60s.
        in_cooldown = now < member.cooldown_until
        if in_cooldown and not intimate_boosted and candidate_aff < 4.5:
            cooldown_blocked = True
        else:
            if in_cooldown and (intimate_boosted or candidate_aff >= 4.5):
                # Still dampen repeated rapid intimate spam slightly (50%)
                delta_aff = round(candidate_aff * 0.5, 2)
            else:
                delta_aff = round(candidate_aff, 2)
            if cooldown_seconds > 0:
                cd = min(cooldown_seconds, 20.0) if intimate_boosted else cooldown_seconds
                new_cooldown_until = now + cd
    elif candidate_aff < 0:
        if backstab_triggered and eff_daff is not None:
            candidate_aff = clamp(candidate_aff * 1.35, -12.0, -0.5)
        delta_aff = round(candidate_aff, 2)

    new_aff = clamp(member.affinity + delta_aff, -100.0, 100.0)
    updated_member = MemberAffinityRecord(
        platform=member.platform,
        group_id=member.group_id,
        user_id=member.user_id,
        affinity=round(new_aff, 2),
        last_interact_at=now,
        cooldown_until=new_cooldown_until,
    )

    result = SettlementResult(
        raw_dv=round(clamped_dv, 2),
        raw_da=round(clamped_da, 2),
        applied_dv=round(applied_dv, 2),
        applied_da=round(applied_da, 2),
        delta_affinity=round(delta_aff, 2),
        new_valence=updated_emotion.valence,
        new_arousal=updated_emotion.arousal,
        new_label=updated_emotion.label,
        new_affinity=updated_member.affinity,
        used_fallback=used_fallback,
        cooldown_blocked=cooldown_blocked,
        backstab_triggered=backstab_triggered,
        intimate_boosted=intimate_boosted,
    )
    return updated_member, updated_emotion, result
