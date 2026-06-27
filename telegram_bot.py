import os
import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, ContextTypes, filters

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
API_URL = os.getenv("FACT_CHECK_API_URL", "http://localhost:8000/check")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    claim = update.message.text.strip()
    await update.message.reply_text("Checking your claim, please wait...")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(API_URL, json={"claim": claim})
            response.raise_for_status()
            data = response.json()

        verdict = data["verdict"].upper()
        confidence = round(data["confidence"] * 100)
        reasoning = data["reasoning"]
        iterations = data["iterations"]

        reply = (
            f"*Verdict:* {verdict}\n"
            f"*Confidence:* {confidence}%\n"
            f"*Reasoning:* {reasoning}\n"
            f"_Iterations: {iterations}_"
        )
    except httpx.HTTPStatusError as e:
        reply = f"API error: {e.response.status_code} — {e.response.text}"
    except httpx.RequestError:
        reply = "Could not reach the fact-check API. Make sure the server is running."

    await update.message.reply_text(reply, parse_mode="Markdown")


if __name__ == "__main__":
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot is running...")
    app.run_polling()
