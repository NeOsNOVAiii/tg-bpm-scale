import os
import subprocess
import tempfile
import numpy as np
import librosa
import soundfile as sf
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# === ВСТАВЬ свой токен ниже ===
BOT_TOKEN = "8343110662:AAEBDfKkoy9d-FNVpHS9tu8DVw-i1RMk5EE"
MAX_AUDIO_SECONDS = 180

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def ffmpeg_to_wav(input_path, output_path):
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", "44100",
        "-ac", "1",
        "-vn",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def detect_bpm(y, sr):
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, trim=True)
    return float(tempo)

def key_from_chroma(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_mean /= np.linalg.norm(chroma_mean) + 1e-9

    major_template = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
    minor_template = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
    major_template /= np.linalg.norm(major_template)
    minor_template /= np.linalg.norm(minor_template)

    best = {"score": -10, "root": None, "mode": None}
    for root in range(12):
        maj = np.roll(major_template, root)
        min_ = np.roll(minor_template, root)
        smaj = np.dot(chroma_mean, maj)
        smin = np.dot(chroma_mean, min_)
        if smaj > best["score"]:
            best = {"score": smaj, "root": root, "mode": "Major"}
        if smin > best["score"]:
            best = {"score": smin, "root": root, "mode": "Minor"}
    return f"{NOTE_NAMES[best['root']]} {best['mode']}", best['score']

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Привет! Отправь мне аудио или voice — я определю BPM и тональность 🎶")

async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    await msg.reply_text("Обрабатываю аудио... 🔄")

    file = None
    ext = ".ogg"

    if msg.voice:
        file = await context.bot.get_file(msg.voice.file_id)
    elif msg.audio:
        file = await context.bot.get_file(msg.audio.file_id)
        ext = os.path.splitext(msg.audio.file_name or "")[1] or ".mp3"
    elif msg.document:
        file = await context.bot.get_file(msg.document.file_id)
        ext = os.path.splitext(msg.document.file_name or "")[1] or ".mp3"
    else:
        await msg.reply_text("Не вижу аудио в сообщении 😅")
        return

    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "input" + ext)
        wav_path = os.path.join(td, "out.wav")
        await file.download_to_drive(in_path)

        try:
            ffmpeg_to_wav(in_path, wav_path)
            y, sr = librosa.load(wav_path, sr=44100, mono=True, duration=MAX_AUDIO_SECONDS)
        except Exception as e:
            await msg.reply_text(f"Ошибка при обработке аудио: {e}")
            return

        if len(y) < 22050:
            await msg.reply_text("Аудио слишком короткое для анализа 😕")
            return

        try:
            bpm = detect_bpm(y, sr)
            key, conf = key_from_chroma(y, sr)
            await msg.reply_text(f"✅ BPM ≈ {bpm:.1f}\n🎵 Тональность: {key}\n(уверенность {conf:.2f})")
        except Exception as e:
            await msg.reply_text(f"Ошибка анализа: {e}")

def main():
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    
    # Хендлер команды /start
    app.add_handler(CommandHandler("start", start))
    
    # Хендлер для аудио, голосовых и документов
    app.add_handler(MessageHandler(
        filters.AUDIO | filters.VOICE | filters.Document.ALL, 
        handle_audio
    ))

    print("✅ Бот запущен. Ждёт сообщения...")
    
    # Запуск бота в режиме polling
    app.run_polling()

if __name__ == "__main__":
    main()
