"""Model-agnostic group affinity & 2D Valence-Arousal emotion plugin for AstrBot."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Plain
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, StarTools, register

try:
    from astrbot.core.agent.message import TextPart
except Exception:
    TextPart = None

from .emotion_engine import (
    analyze_dialogue_content,
    build_live_state_reminder,
    build_system_protocol_prompt,
    decay_group_emotion,
    estimate_fallback_delta,
    extract_and_strip_va_tag,
    get_affinity_tier,
    map_emotion_label,
    settle_interaction,
)
from .storage import EmotionStorage, GroupEmotionRecord, MemberAffinityRecord, clamp

PLUGIN_NAME = "astrbot_plugin_group_emotion"


@register(
    PLUGIN_NAME,
    "shion",
    "模型无关的群成员独立好感度 + 二维连续情绪（Valence & Arousal）动态情绪系统，适用于 DeepSeek、Gemini 等所有已接入 AstrBot 的 Chat 模型。",
    "1.0.0",
)
class GroupEmotionPlugin(Star):
    """AstrBot plugin managing per-member affinity and 2D group emotion."""

    def __init__(self, context: Context, config: Any = None) -> None:
        super().__init__(context, config)
        self._enabled = self._read_bool(config, "enable", True)
        self._enable_private = self._read_bool(config, "enable_private", True)
        self._group_mode = self._read_str(config, "group_mode", "all").lower()
        if self._group_mode not in {"all", "whitelist", "blacklist"}:
            self._group_mode = "all"
        self._group_list = self._read_str_set(config, "group_list")
        self._cooldown_seconds = max(0, self._read_int(config, "cooldown_seconds", 60))
        self._decay_rate_per_hour = max(
            0.0, self._read_float(config, "decay_rate_per_hour", 0.15)
        )
        self._hysteresis_margin = max(
            0.0, self._read_float(config, "hysteresis_margin", 8.0)
        )
        self._max_delta_per_turn = max(
            1, self._read_int(config, "max_delta_per_turn", 15)
        )
        self._allow_public_query = self._read_bool(
            config, "allow_public_query", True
        )

        db_path = self._resolve_db_path()
        self._storage = EmotionStorage(db_path)

    async def terminate(self) -> None:
        """Close SQLite connection cleanly when plugin unloads."""
        try:
            self._storage.close()
        except Exception as exc:
            logger.warning(f"[{PLUGIN_NAME}] failed to close storage: {exc}")

    # ------------------------------------------------------------------
    # Config & environment helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_db_path() -> Path:
        try:
            data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        except Exception:
            data_dir = Path("data") / "plugin_data" / PLUGIN_NAME
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir / "emotion.db"

    @staticmethod
    def _read_bool(config: Any, key: str, default: bool) -> bool:
        val = config.get(key) if hasattr(config, "get") else None
        return default if val is None else bool(val)

    @staticmethod
    def _read_int(config: Any, key: str, default: int) -> int:
        val = config.get(key) if hasattr(config, "get") else None
        try:
            return int(val) if val is not None else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _read_float(config: Any, key: str, default: float) -> float:
        val = config.get(key) if hasattr(config, "get") else None
        try:
            return float(val) if val is not None else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _read_str(config: Any, key: str, default: str) -> str:
        val = config.get(key) if hasattr(config, "get") else None
        return str(val).strip() if val is not None else default

    @staticmethod
    def _read_str_set(config: Any, key: str) -> set[str]:
        raw = config.get(key) if hasattr(config, "get") else None
        if isinstance(raw, str):
            raw = [x.strip() for x in raw.split(",")]
        if not isinstance(raw, (list, tuple, set)):
            return set()
        return {str(item).strip() for item in raw if str(item).strip()}

    def _is_group_allowed(self, group_id: str) -> bool:
        if self._group_mode == "whitelist":
            return group_id in self._group_list
        if self._group_mode == "blacklist":
            return group_id not in self._group_list
        return True

    def _resolve_scope_keys(self, event: AstrMessageEvent) -> tuple[str, str, str] | None:
        """Return (platform, scope_id, user_id) for allowed group/private chats, else None."""
        platform = str(
            event.get_platform_name() or event.get_platform_id() or "unknown"
        ).strip()
        user_id = str(event.get_sender_id() or "").strip()
        if not user_id:
            return None

        group_id = str(event.get_group_id() or "").strip()
        if group_id:
            if not self._is_group_allowed(group_id):
                return None
            return platform, group_id, user_id

        if not self._enable_private:
            return None
        return platform, f"private:{user_id}", user_id

    @staticmethod
    def _extract_target_user_id(event: AstrMessageEvent, arg_text: str) -> str:
        """Extract target user_id from @mention or command argument."""
        try:
            for comp in event.get_messages():
                if isinstance(comp, At) and getattr(comp, "qq", None):
                    qq = str(comp.qq).strip()
                    if qq and qq != str(event.get_self_id() or ""):
                        return qq
        except Exception:
            pass
        return arg_text.strip().lstrip("@")

    # ------------------------------------------------------------------
    # LLM Pre-hook & Post-hooks (Model-agnostic single-settlement)
    # ------------------------------------------------------------------

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """Inject compact 1-line emotion/affinity context before LLM invocation."""
        if not self._enabled:
            return

        try:
            keys = self._resolve_scope_keys(event)
            if keys is None:
                return
            platform, group_id, user_id = keys
            now = time.time()

            async with self._storage.lock:
                raw_emotion = self._storage.get_group_emotion_sync(
                    platform, group_id, now=now
                )
                decayed_emotion = decay_group_emotion(
                    raw_emotion,
                    now=now,
                    decay_rate_per_hour=self._decay_rate_per_hour,
                    hysteresis_margin=self._hysteresis_margin,
                )
                self._storage.upsert_group_emotion_sync(decayed_emotion)
                member = self._storage.get_member_affinity_sync(
                    platform, group_id, user_id
                )

            protocol = build_system_protocol_prompt()
            if "[情绪与好感度协议]" not in (req.system_prompt or ""):
                if req.system_prompt:
                    req.system_prompt = f"{req.system_prompt.rstrip()}\n\n{protocol}"
                else:
                    req.system_prompt = protocol

            reminder = build_live_state_reminder(member, decayed_emotion)
            extra_parts = getattr(req, "extra_user_content_parts", None)
            if isinstance(extra_parts, list):
                already_injected = any(
                    "<emotion_state>"
                    in (
                        getattr(p, "text", "")
                        if not isinstance(p, dict)
                        else str(p.get("text", ""))
                    )
                    for p in extra_parts
                )
                if not already_injected:
                    part = (
                        TextPart(text=reminder)
                        if TextPart is not None
                        else {"type": "text", "text": reminder}
                    )
                    extra_parts.append(part)
            else:
                req.system_prompt = f"{req.system_prompt.rstrip()}\n\n{reminder}"

            event.set_extra("_emo_active", True)
            event.set_extra("_emo_settled", False)
            event.set_extra("_emo_keys", keys)
        except Exception as exc:
            logger.warning(f"[{PLUGIN_NAME}] on_llm_request error (non-blocking): {exc}")

    @filter.on_llm_response()
    async def on_llm_response(
        self, event: AstrMessageEvent, response: LLMResponse
    ) -> None:
        """Parse and strip [[va:±dV,±dA]] right after LLM responds."""
        if not self._enabled:
            return

        try:
            if response is None or getattr(response, "is_chunk", False):
                return
            if getattr(response, "tools_call_name", None):
                return
            if not event.get_extra("_emo_active", False):
                return
            if event.get_extra("_emo_settled", False):
                return

            keys = event.get_extra("_emo_keys", None)
            if not keys:
                return

            parsed_delta: tuple[float, float, float | None] | None = None
            reply_parts: list[str] = []

            # 1. Inspect result_chain Plain components (preferred)
            chain = getattr(response, "result_chain", None)
            if chain and getattr(chain, "chain", None):
                for comp in chain.chain:
                    if isinstance(comp, Plain) and comp.text:
                        cleaned, delta = extract_and_strip_va_tag(comp.text)
                        if cleaned != comp.text:
                            comp.text = cleaned
                        if delta is not None:
                            parsed_delta = delta
                        if comp.text:
                            reply_parts.append(comp.text)

            # 2. Fallback to completion_text attribute if present
            comp_text = getattr(response, "_completion_text", "") or ""
            if comp_text:
                cleaned_ct, delta_ct = extract_and_strip_va_tag(comp_text)
                if cleaned_ct != comp_text:
                    response._completion_text = cleaned_ct
                if parsed_delta is None and delta_ct is not None:
                    parsed_delta = delta_ct
                if not reply_parts and cleaned_ct:
                    reply_parts.append(cleaned_ct)

            if parsed_delta is not None:
                user_text = ""
                try:
                    user_text = event.get_message_str() or ""
                except Exception:
                    user_text = ""
                await self._commit_settlement(
                    keys=keys,
                    raw_dv=parsed_delta[0],
                    raw_da=parsed_delta[1],
                    raw_daff=parsed_delta[2],
                    user_text=user_text,
                    reply_text=" ".join(reply_parts),
                    used_fallback=False,
                )
                event.set_extra("_emo_settled", True)
        except Exception as exc:
            logger.warning(f"[{PLUGIN_NAME}] on_llm_response error (non-blocking): {exc}")

    @filter.on_decorating_result()
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        """Ensure [[va:...]] is stripped before delivery and run local fallback if needed."""
        if not self._enabled:
            return

        try:
            result = event.get_result()
            if result is None or not getattr(result, "chain", None):
                return

            parsed_delta: tuple[float, float, float | None] | None = None
            reply_parts: list[str] = []

            for comp in result.chain:
                if not isinstance(comp, Plain) or not comp.text:
                    continue
                cleaned, delta = extract_and_strip_va_tag(comp.text)
                if cleaned != comp.text:
                    comp.text = cleaned
                if delta is not None:
                    parsed_delta = delta
                if comp.text:
                    reply_parts.append(comp.text)

            if not event.get_extra("_emo_active", False):
                return
            if event.get_extra("_emo_settled", False):
                return

            keys = event.get_extra("_emo_keys", None)
            if not keys:
                return

            user_text = ""
            try:
                user_text = event.get_message_str() or ""
            except Exception:
                user_text = ""
            reply_text = " ".join(reply_parts)

            if parsed_delta is not None:
                raw_dv, raw_da, raw_daff = parsed_delta
                used_fallback = False
            else:
                raw_dv, raw_da, raw_daff = estimate_fallback_delta(
                    user_text, reply_text
                )
                used_fallback = True

            await self._commit_settlement(
                keys=keys,
                raw_dv=raw_dv,
                raw_da=raw_da,
                raw_daff=raw_daff,
                user_text=user_text,
                reply_text=reply_text,
                used_fallback=used_fallback,
            )
            event.set_extra("_emo_settled", True)
        except Exception as exc:
            logger.warning(
                f"[{PLUGIN_NAME}] on_decorating_result error (non-blocking): {exc}"
            )

    async def _commit_settlement(
        self,
        keys: tuple[str, str, str],
        raw_dv: float,
        raw_da: float,
        used_fallback: bool,
        raw_daff: float | None = None,
        user_text: str = "",
        reply_text: str = "",
    ) -> None:
        platform, group_id, user_id = keys
        now = time.time()
        content_signal = analyze_dialogue_content(user_text, reply_text)
        async with self._storage.lock:
            raw_emotion = self._storage.get_group_emotion_sync(
                platform, group_id, now=now
            )
            decayed_emotion = decay_group_emotion(
                raw_emotion,
                now=now,
                decay_rate_per_hour=self._decay_rate_per_hour,
                hysteresis_margin=self._hysteresis_margin,
            )
            member = self._storage.get_member_affinity_sync(
                platform, group_id, user_id
            )
            updated_member, updated_emotion, settlement = settle_interaction(
                member=member,
                emotion=decayed_emotion,
                raw_dv=raw_dv,
                raw_da=raw_da,
                now=now,
                raw_daff=raw_daff,
                content_signal=content_signal,
                max_delta_per_turn=self._max_delta_per_turn,
                cooldown_seconds=self._cooldown_seconds,
                hysteresis_margin=self._hysteresis_margin,
                used_fallback=used_fallback,
            )
            self._storage.upsert_member_affinity_sync(updated_member)
            self._storage.upsert_group_emotion_sync(updated_emotion)

        logger.debug(
            f"[{PLUGIN_NAME}] settled ({platform}/{group_id}/{user_id}): "
            f"raw=({settlement.raw_dv:+.1f},{settlement.raw_da:+.1f}) "
            f"applied=({settlement.applied_dv:+.1f},{settlement.applied_da:+.1f}) "
            f"V={settlement.new_valence:.1f} A={settlement.new_arousal:.1f} "
            f"label={settlement.new_label} aff={settlement.new_affinity:.1f} "
            f"fallback={settlement.used_fallback} intimate={settlement.intimate_boosted} "
            f"backstab={settlement.backstab_triggered}"
        )

    # ------------------------------------------------------------------
    # User & Admin Commands
    # ------------------------------------------------------------------

    async def _format_status_reply(self, event: AstrMessageEvent) -> str:
        keys = self._resolve_scope_keys(event)
        if keys is None:
            return "当前会话未启用动态情绪系统。"
        platform, scope_id, user_id = keys
        now = time.time()
        async with self._storage.lock:
            raw_emotion = self._storage.get_group_emotion_sync(
                platform, scope_id, now=now
            )
            emotion = decay_group_emotion(
                raw_emotion,
                now=now,
                decay_rate_per_hour=self._decay_rate_per_hour,
                hysteresis_margin=self._hysteresis_margin,
            )
            self._storage.upsert_group_emotion_sync(emotion)
            member = self._storage.get_member_affinity_sync(
                platform, scope_id, user_id
            )

        tier = get_affinity_tier(member.affinity)
        title = "【当前私聊情绪状态】" if scope_id.startswith("private:") else "【当前群情绪状态】"
        return (
            f"{title}\n"
            f"情绪标签：{emotion.label}\n"
            f"效价 Valence：{emotion.valence:+.1f} / 100\n"
            f"激动度 Arousal：{emotion.arousal:+.1f} / 100\n"
            f"你的好感度：{member.affinity:+.1f}（{tier}）"
        )

    async def _format_affinity_reply(
        self, event: AstrMessageEvent, target: str = ""
    ) -> str:
        keys = self._resolve_scope_keys(event)
        if keys is None:
            return "当前会话未启用动态情绪系统。"
        platform, scope_id, sender_id = keys

        target_id = self._extract_target_user_id(event, target)
        query_id = target_id or sender_id

        if query_id != sender_id and not self._allow_public_query and not event.is_admin():
            return "当前配置已关闭公开查询他人好感度，仅可查询自己的好感度。"

        member = await self._storage.get_member_affinity(platform, scope_id, query_id)
        tier = get_affinity_tier(member.affinity)
        who = "你" if query_id == sender_id else f"成员 {query_id}"
        scope_label = "当前私聊" if scope_id.startswith("private:") else "当前群"
        return f"{who}在{scope_label}的好感度：{member.affinity:+.1f} / 100（{tier}）"

    @filter.command("情绪")
    async def cmd_emotion_shortcut(self, event: AstrMessageEvent):
        """查看当前群 Bot 情绪状态与自己的好感度"""
        msg = await self._format_status_reply(event)
        yield event.plain_result(msg)

    @filter.command("好感度")
    async def cmd_affinity_shortcut(self, event: AstrMessageEvent, target: str = ""):
        """查看自己或指定成员的好感度"""
        msg = await self._format_affinity_reply(event, target)
        yield event.plain_result(msg)

    @filter.command_group("emo")
    def emo_group(self):
        """群聊动态情绪与好感度管理指令组"""

    @emo_group.command("status")
    async def cmd_emo_status(self, event: AstrMessageEvent):
        """查看当前群情绪状态与个人好感度"""
        msg = await self._format_status_reply(event)
        yield event.plain_result(msg)

    @emo_group.command("aff")
    async def cmd_emo_aff(self, event: AstrMessageEvent, target: str = ""):
        """查看个人或指定群成员好感度"""
        msg = await self._format_affinity_reply(event, target)
        yield event.plain_result(msg)

    @filter.permission_type(filter.PermissionType.ADMIN)
    @emo_group.command("set_aff")
    async def cmd_set_aff(
        self, event: AstrMessageEvent, target: str = "", value: str = ""
    ):
        """管理员设置指定群成员好感度：/emo set_aff <user_id/@> <数值>"""
        keys = self._resolve_scope_keys(event)
        if keys is None:
            yield event.plain_result("当前会话未启用动态情绪系统。")
            return
        platform, group_id, _ = keys

        target_id = self._extract_target_user_id(event, target)
        if not target_id or not value:
            yield event.plain_result("用法：/emo set_aff <user_id或@成员> <数值(-100~100)>")
            return

        try:
            new_val = clamp(float(value), -100.0, 100.0)
        except ValueError:
            yield event.plain_result("好感度数值无效，请输入 -100 到 100 之间的数字。")
            return

        now = time.time()
        async with self._storage.lock:
            record = self._storage.get_member_affinity_sync(
                platform, group_id, target_id
            )
            record.affinity = round(new_val, 2)
            record.last_interact_at = now
            self._storage.upsert_member_affinity_sync(record)

        tier = get_affinity_tier(new_val)
        yield event.plain_result(
            f"已将成员 {target_id} 的好感度调整为 {new_val:+.1f}（{tier}）。"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @emo_group.command("reset_aff")
    async def cmd_reset_aff(self, event: AstrMessageEvent, target: str = ""):
        """管理员重置指定成员或全群好感度：/emo reset_aff [user_id/@|all]"""
        keys = self._resolve_scope_keys(event)
        if keys is None:
            yield event.plain_result("当前会话未启用动态情绪系统。")
            return
        platform, group_id, _ = keys

        target_id = self._extract_target_user_id(event, target)
        if not target_id or target_id.lower() == "all":
            count = await self._storage.reset_member_affinity(platform, group_id, None)
            yield event.plain_result(f"已重置本群全部成员好感度（共清理 {count} 条记录）。")
            return

        await self._storage.reset_member_affinity(platform, group_id, target_id)
        yield event.plain_result(f"已重置成员 {target_id} 的好感度为 0.0（路人）。")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @emo_group.command("set_mood")
    async def cmd_set_mood(
        self, event: AstrMessageEvent, valence: str = "", arousal: str = ""
    ):
        """管理员手动设置当前群情绪：/emo set_mood <Valence> <Arousal>"""
        keys = self._resolve_scope_keys(event)
        if keys is None:
            yield event.plain_result("当前会话未启用动态情绪系统。")
            return
        platform, group_id, _ = keys

        if not valence or not arousal:
            yield event.plain_result("用法：/emo set_mood <Valence(-100~100)> <Arousal(-100~100)>")
            return

        try:
            v = clamp(float(valence), -100.0, 100.0)
            a = clamp(float(arousal), -100.0, 100.0)
        except ValueError:
            yield event.plain_result("情绪数值无效，请输入 -100 到 100 之间的数字。")
            return

        now = time.time()
        label = map_emotion_label(v, a, previous_label=None, hysteresis_margin=0.0)
        record = GroupEmotionRecord(
            platform=platform,
            group_id=group_id,
            valence=round(v, 2),
            arousal=round(a, 2),
            label=label,
            updated_at=now,
        )
        await self._storage.upsert_group_emotion(record)
        yield event.plain_result(
            f"已设置当前群情绪：Valence={v:+.1f}, Arousal={a:+.1f}（{label}）。"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @emo_group.command("reset_mood")
    async def cmd_reset_mood(self, event: AstrMessageEvent):
        """管理员重置当前群情绪为平静 (0, 0)"""
        keys = self._resolve_scope_keys(event)
        if keys is None:
            yield event.plain_result("当前会话未启用动态情绪系统。")
            return
        platform, group_id, _ = keys

        await self._storage.reset_group_emotion(platform, group_id, now=time.time())
        yield event.plain_result("已重置当前群情绪为：平静（V:0.0, A:0.0）。")
