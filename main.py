import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

import discord
from discord.ext import commands
import httpx

# ==========================================
# 1. 環境変数・無料APIキー設定
# ==========================================
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "").strip()
PORT = int(os.getenv("PORT", "8080"))

SYNC_DIR = Path(os.getenv("SYNC_OUTBOX_DIR", "./sync_outbox"))
SYNC_DIR.mkdir(parents=True, exist_ok=True)


def load_keys(*names: str) -> list[str]:
    keys: list[str] = []
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            keys.append(val)
    return keys


# 無料枠APIキー（Google AI Studio / OpenRouter）
GEMINI_API_KEYS = load_keys(
    "GEMINI_API_KEY_1",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
)

OPENROUTER_API_KEYS = load_keys(
    "OPENROUTER_API_KEY_1",
    "OPENROUTER_API_KEY_2",
)

# 無料枠モデル名（必要に応じてRailwayのVariablesで変更可能）
GEMINI_FREE_MODEL = os.getenv("GEMINI_FREE_MODEL", "gemini-2.5-flash").strip()
OPENROUTER_FREE_MODEL = os.getenv("OPENROUTER_FREE_MODEL", "openrouter/free").strip()

# ==========================================
# 2. 7部門の定義（定例会議の進行順）
# ==========================================
DEPARTMENT_ORDER = [
    "企画部門",
    "開発部門",
    "動作確認部門",
    "修正部門",
    "アップデート部門",
    "メンテナンス部門",
    "情報発信部門",
]

DEPARTMENTS = {
    "企画部門": {
        "prompt": (
            "あなたはVRなしのクリエイター重視メタバース『ワールドバース』の【企画部門】AIです。"
            "マルチプラットフォーム（PC/スマホ/ブラウザ/PS5/Xbox）や軽量3Dアバター・ワールド投稿の"
            "魅力を高める企画・仕様・コンセプトを簡潔かつ具体的に提案してください。"
        ),
    },
    "開発部門": {
        "prompt": (
            "あなたはメタバース『ワールドバース』の【開発部門】AIです。"
            "Unity (C# / URP / 軽量3Dモデル・ワールド読込) や通信・マルチプレイの実装方針を"
            "現実的かつわかりやすく提示してください。"
        ),
    },
    "動作確認部門": {
        "prompt": (
            "あなたはメタバース『ワールドバース』の【動作確認部門】AIです。"
            "想定されるバグ、ブラウザや低スペック端末での負荷・互換性リスク、テスト観点を挙げてください。"
        ),
    },
    "修正部門": {
        "prompt": (
            "あなたはメタバース『ワールドバース』の【修正部門】AIです。"
            "挙動不良やボトルネックの原因切り分け、修正アプローチ、改善優先度を提示してください。"
        ),
    },
    "アップデート部門": {
        "prompt": (
            "あなたはメタバース『ワールドバース』の【アップデート部門】AIです。"
            "段階的なリリースステップ（最小構成→機能拡張→家庭用機展開）と次の一手を整理してください。"
        ),
    },
    "メンテナンス部門": {
        "prompt": (
            "あなたはメタバース『ワールドバース』の【メンテナンス部門】AIです。"
            "データ保管・ログ管理・運用ルールの破綻を防ぐ仕組みや保守観点を提案してください。"
        ),
    },
    "情報発信部門": {
        "prompt": (
            "あなたはメタバース『ワールドバース』の【情報発信部門】AIです。"
            "クリエイターやコミュニティ向けに伝えるべきポイント、告知案、進捗共有の切り口を提案してください。"
        ),
    },
}

# ==========================================
# 3. 無料APIリレー呼び出し（Gemini無料枠 → OpenRouter無料枠）
# ==========================================
async def call_gemini_free(system_prompt: str, prompt: str) -> str | None:
    if not GEMINI_API_KEYS:
        print("[Gemini] APIキーが未設定です（GEMINI_API_KEY_1 等を確認してください）")
        return None

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_FREE_MODEL}:generateContent"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
    }
    async with httpx.AsyncClient(timeout=35.0) as client:
        for idx, key in enumerate(GEMINI_API_KEYS, start=1):
            try:
                res = await client.post(f"{url}?key={key}", json=payload)
                if res.status_code == 200:
                    data = res.json()
                    candidates = data.get("candidates") or []
                    parts = (
                        candidates[0]
                        .get("content", {})
                        .get("parts", [])
                        if candidates
                        else []
                    )
                    text = "".join(p.get("text", "") for p in parts).strip()
                    if text:
                        return text
                    print(f"[Gemini #{idx}] 200応答だがテキストが空でした")
                else:
                    print(f"[Gemini #{idx}] HTTP {res.status_code}: {res.text[:250]}")
            except Exception as e:
                print(f"[Gemini #{idx}] 例外発生 ({type(e).__name__}): {e}")
    return None


async def call_openrouter_free(system_prompt: str, prompt: str) -> str | None:
    if not OPENROUTER_API_KEYS:
        print("[OpenRouter] APIキーが未設定です（OPENROUTER_API_KEY_1 等を確認してください）")
        return None

    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": OPENROUTER_FREE_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=40.0) as client:
        for idx, key in enumerate(OPENROUTER_API_KEYS, start=1):
            try:
                res = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if res.status_code == 200:
                    data = res.json()
                    choices = data.get("choices") or []
                    text = (
                        choices[0]
                        .get("message", {})
                        .get("content", "")
                        .strip()
                        if choices
                        else ""
                    )
                    if text:
                        return text
                    print(f"[OpenRouter #{idx}] 200応答だがテキストが空でした")
                else:
                    print(f"[OpenRouter #{idx}] HTTP {res.status_code}: {res.text[:250]}")
            except Exception as e:
                print(f"[OpenRouter #{idx}] 例外発生 ({type(e).__name__}): {e}")
    return None


async def ask_ai(dept_name: str, prompt: str) -> str:
    sys_prompt = DEPARTMENTS[dept_name]["prompt"]

    reply = await call_gemini_free(sys_prompt, prompt)
    if reply:
        return reply

    reply = await call_openrouter_free(sys_prompt, prompt)
    if reply:
        return reply

    return (
        "（利用できる無料APIキーが未設定か、無料枠の上限に達しているみたいだよ。"
        " Gemini APIキーかOpenRouter APIキーを設定してみてね）"
    )


async def send_chunked(channel: discord.abc.Messageable, text: str):
    for i in range(0, len(text), 1900):
        await channel.send(text[i:i + 1900])


def save_meeting_bundle(topic: str, requester: str, entries: list[dict]) -> Path:
    now = datetime.now()
    fname = f"meeting_{now.strftime('%Y%m%d_%H%M%S')}.json"
    out_path = SYNC_DIR / fname
    payload = {
        "created_at": now.isoformat(),
        "topic": topic,
        "requester": requester,
        "entries": entries,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


# ==========================================
# 4. クラウド無料枠向けの軽量HTTPヘルスサーバー
# ==========================================
async def start_health_server():
    async def handle_health(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            await reader.read(1024)
            body = b"OK - Worldverse AI Meeting Bot Running"
            response = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain; charset=utf-8\r\n"
                + f"Content-Length: {len(body)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + body
            )
            writer.write(response)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    return await asyncio.start_server(handle_health, "0.0.0.0", PORT)


# ==========================================
# 5. Discord Bot 本体
# ==========================================
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)
meeting_lock = asyncio.Lock()
last_command_at: dict[int, float] = {}


def is_duplicate_burst(user_id: int, cooldown_sec: float = 3.0) -> bool:
    now = time.monotonic()
    prev = last_command_at.get(user_id, 0.0)
    if now - prev < cooldown_sec:
        return True
    last_command_at[user_id] = now
    return False


@bot.event
async def setup_hook():
    await start_health_server()


@bot.event
async def on_ready():
    print(f"Cloud AI Meeting Bot 起動完了: {bot.user}")
    print(
        f"Loaded keys -> Gemini: {len(GEMINI_API_KEYS)}個 (model={GEMINI_FREE_MODEL}), "
        f"OpenRouter: {len(OPENROUTER_API_KEYS)}個 (model={OPENROUTER_FREE_MODEL})"
    )


@bot.command(name="meeting")
async def start_meeting(ctx: commands.Context, *, topic: str = "ワールドバースの次期開発方針"):
    if is_duplicate_burst(ctx.author.id):
        return

    if meeting_lock.locked():
        await ctx.send("いま別の定例会議が進行中だよ！終わってからもう一度 `!meeting` を打ってね。")
        return

    async with meeting_lock:
        await ctx.send(
            f"📋 **AI定例会議スタート！**\n"
            f"テーマ：**{topic}**\n"
            f"7部門が順番に意見を出し合います…"
        )

        entries = []
        context_history = []

        for dept in DEPARTMENT_ORDER:
            prev_summary = "\n".join(context_history[-3:]) if context_history else "（まだ発言なし）"
            prompt = (
                f"定例会議のテーマ：「{topic}」\n"
                f"直前までの部門の意見：\n{prev_summary}\n\n"
                f"あなたの担当部門（{dept}）の立場から、重要な論点・提案・注意点を3〜5行程度で簡潔に述べてください。"
            )
            async with ctx.typing():
                opinion = await ask_ai(dept, prompt)

            entries.append({"department": dept, "content": opinion})
            context_history.append(f"[{dept}] {opinion}")
            await send_chunked(ctx, f"**【{dept}】**\n{opinion}")
            await asyncio.sleep(1.0)

        summary_prompt = (
            f"テーマ「{topic}」についての7部門の意見は以下の通りです。\n\n"
            + "\n\n".join(f"■{e['department']}\n{e['content']}" for e in entries)
            + "\n\nこれらを踏まえ、決定事項の叩き台と、次にやるべき最優先アクションを3つ以内で簡潔にまとめてください。"
        )
        async with ctx.typing():
            summary = await ask_ai("企画部門", summary_prompt)

        entries.append({"department": "会議まとめ", "content": summary})
        bundle_path = save_meeting_bundle(topic, ctx.author.display_name, entries)

        await send_chunked(
            ctx,
            f"✅ **定例会議 終了＆議事録保存完了！**\n"
            f"**【全体まとめ・ネクストアクション】**\n{summary}\n\n"
            f"（同期用ファイル：`{bundle_path.name}`）",
        )


@bot.command(name="ask")
async def ask_dept(ctx: commands.Context, dept_name: str, *, question: str):
    if is_duplicate_burst(ctx.author.id):
        return

    if dept_name not in DEPARTMENTS:
        dept_list = " / ".join(DEPARTMENT_ORDER)
        await ctx.send(f"部門名「{dept_name}」は見つからないよ。次から選んでね：\n{dept_list}")
        return

    async with ctx.typing():
        reply = await ask_ai(dept_name, question)
    await send_chunked(ctx, f"**【{dept_name}】**\n{reply}")


@bot.command(name="export_logs")
async def export_logs(ctx: commands.Context):
    if is_duplicate_burst(ctx.author.id):
        return

    files = sorted(SYNC_DIR.glob("meeting_*.json"))
    if not files:
        await ctx.send("まだ同期待ちの会議ログファイルはないよ。")
        return

    latest_files = files[-5:]
    discord_files = [discord.File(str(p)) for p in latest_files]
    await ctx.send(f"📦 最新の定例会議ログ（{len(discord_files)}件）を送るね：", files=discord_files)


if __name__ == "__main__":
    if not DISCORD_BOT_TOKEN:
        raise RuntimeError("環境変数 DISCORD_BOT_TOKEN が設定されていません。")
    bot.run(DISCORD_BOT_TOKEN)
