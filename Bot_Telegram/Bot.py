from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
import asyncio
import sys

# 📌 Ajouter le dossier "Agent" au chemin Python
sys.path.append("C:\\Users\\iboug\\OneDrive\\Documentos\\GitHub\\test\\Agent")
from Lerlou_AI import agent

# Commande start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Bonjour ! Je suis votre agent IA anti-fake news. "
        "Envoyez-moi du texte, une image ou une vidéo pour analyse."
    )

# Fonction principale pour traiter tous les messages
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    content = None

    # -----------------------------
    # 1️⃣ Texte
    # -----------------------------
    if message.text:
        content = message.text

    # -----------------------------
    # 2️⃣ Image ou Photo
    # -----------------------------
    elif message.photo:
        photo_file = await message.photo[-1].get_file()
        content = photo_file.file_path

    # -----------------------------
    # 3️⃣ Vidéo
    # -----------------------------
    elif message.video or (message.document and message.document.mime_type.startswith("video/")):
        video_file = message.video or message.document
        file_obj = await video_file.get_file()
        content = file_obj.file_path

    else:
        await update.message.reply_text("Désolé, je ne peux pas traiter ce type de contenu.")
        return

    # -----------------------------
    # Passer le contenu directement à l'agent
    # -----------------------------
    result = agent.run(content)
    await update.message.reply_text(result)

# -----------------------------
# Lancer le bot
# -----------------------------
if __name__ == "__main__":
    TELEGRAM_TOKEN = "8088204683:AAEtsqgY5TgiqDSfqOj3bc70RmdTBThxDAQ" 

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.ALL, handle_message))

    print("Bot Telegram démarré...")
    app.run_polling()