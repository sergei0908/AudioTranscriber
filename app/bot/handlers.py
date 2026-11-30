import asyncio
import logging
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from app.config import Settings
from app.summarizer import summarize
from app.transcriber import transcribe

log = logging.getLogger(__name__)
router = Router()

HELP_TEXT = (
    "Пришлите голосовое, аудиофайл, видео или видеосообщение (кружок).\n"
    "Короткие сообщения я просто расшифрую, а для длинных сделаю краткое резюме "
    "и дам выбрать формат: тезисы, конспект или полную расшифровку.\n\n"
    "Ограничение Telegram: боты принимают файлы не больше 20 МБ."
)

MAX_CACHE_ITEMS = 200
MAX_TG_LEN = 4000
# ~500 символов занимают примерно 10–14 строк (~2/3 экрана Telegram)
MIN_SUMMARIZE_CHARS = 500
# Если полная расшифровка длиннее порога — отправляем её файлом .txt
TXT_FILE_THRESHOLD = 3500

_transcripts: OrderedDict[str, str] = OrderedDict()

MODE_LABELS = {
    "bullets": "Тезисы",
    "notes": "Конспект",
    "full": "Полная расшифровка",
}


@dataclass(frozen=True)
class MediaInfo:
    file_id: str
    size: int | None
    suffix: str


def _save_transcript(key: str, text: str) -> None:
    _transcripts[key] = text
    _transcripts.move_to_end(key)
    while len(_transcripts) > MAX_CACHE_ITEMS:
        _transcripts.popitem(last=False)


def _build_keyboard(key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📝 Тезисы", callback_data=f"sum:bullets:{key}"
                ),
                InlineKeyboardButton(
                    text="📚 Конспект", callback_data=f"sum:notes:{key}"
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📄 Полный текст", callback_data=f"sum:full:{key}"
                ),
            ],
        ]
    )


async def _send_long(
    message: Message,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    parts = [text[i : i + MAX_TG_LEN] for i in range(0, len(text), MAX_TG_LEN)]
    for idx, part in enumerate(parts):
        markup = reply_markup if idx == len(parts) - 1 else None
        await message.answer(part, reply_markup=markup)


def extract_media(message: Message) -> MediaInfo | None:
    if message.voice:
        voice = message.voice
        return MediaInfo(voice.file_id, voice.file_size, ".ogg")
    if message.audio:
        audio = message.audio
        suffix = Path(audio.file_name or "").suffix or ".mp3"
        return MediaInfo(audio.file_id, audio.file_size, suffix)
    if message.video:
        video = message.video
        suffix = Path(video.file_name or "").suffix or ".mp4"
        return MediaInfo(video.file_id, video.file_size, suffix)
    if message.video_note:
        note = message.video_note
        return MediaInfo(note.file_id, note.file_size, ".mp4")
    doc = message.document
    if doc and (doc.mime_type or "").startswith(("audio/", "video/")):
        suffix = Path(doc.file_name or "").suffix or ".bin"
        return MediaInfo(doc.file_id, doc.file_size, suffix)
    return None


def has_media(message: Message) -> bool:
    return extract_media(message) is not None


@router.message(Command("start", "help"))
async def cmd_start(message: Message) -> None:
    await message.answer(HELP_TEXT)


@router.message(has_media)
async def on_media(message: Message, bot: Bot, settings: Settings) -> None:
    media = extract_media(message)
    if media is None:
        return

    if media.size and media.size > settings.max_file_bytes:
        await message.answer(
            f"Файл слишком большой: боты могут скачивать не больше {settings.max_file_mb} МБ. "
            "Пришлите файл поменьше или только звук."
        )
        return

    status = await message.answer("Скачиваю файл…")
    try:
        Path(settings.tmp_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=settings.tmp_dir) as workdir:
            src = Path(workdir) / f"input{media.suffix}"
            await bot.download(media.file_id, destination=src)

            await status.edit_text("Расшифровываю…")
            text = await asyncio.to_thread(transcribe, str(src))

        if not text:
            await status.edit_text("Речь в файле не найдена.")
            return

        if len(text) <= MIN_SUMMARIZE_CHARS:
            await status.edit_text(f"📄 Расшифровка:\n\n{text}")
            return

        key = f"{message.chat.id}:{status.message_id}"
        _save_transcript(key, text)

        await status.edit_text("Делаю краткое резюме…")
        summary = await asyncio.to_thread(summarize, text, "short")

        kb = _build_keyboard(key)
        full_reply = f"📌 Краткое резюме:\n\n{summary}"
        if len(full_reply) <= MAX_TG_LEN:
            await status.edit_text(full_reply, reply_markup=kb)
        else:
            await status.delete()
            await _send_long(message, full_reply, reply_markup=kb)
    except TelegramBadRequest as exc:
        log.warning("Telegram отклонил запрос: %s", exc)
        await status.edit_text("Не удалось скачать файл. Возможно, он больше 20 МБ.")


@router.callback_query(F.data.startswith("sum:"))
async def on_summary_mode(callback: CallbackQuery) -> None:
    if not callback.data or not isinstance(callback.message, Message):
        await callback.answer()
        return

    parts = callback.data.split(":", 2)
    if len(parts) != 3:
        await callback.answer("Некорректный запрос.")
        return

    _, mode, key = parts
    text = _transcripts.get(key)
    if not text:
        await callback.answer(
            "Расшифровка устарела. Пришлите файл ещё раз.", show_alert=True
        )
        return

    await callback.answer()

    if mode == "full":
        if len(text) > TXT_FILE_THRESHOLD:
            doc = BufferedInputFile(
                text.encode("utf-8"),
                filename="transcript.txt",
            )
            await callback.message.answer_document(
                doc,
                caption="📄 Полная расшифровка (текст большой, поэтому отправил файлом).",
            )
        else:
            await _send_long(callback.message, f"📄 Полная расшифровка:\n\n{text}")
        return

    label = MODE_LABELS.get(mode, mode)
    wait_msg = await callback.message.answer(f"Готовлю «{label}»…")
    result = await asyncio.to_thread(summarize, text, mode)
    reply = f"📌 {label}:\n\n{result}"

    if len(reply) <= MAX_TG_LEN:
        await wait_msg.edit_text(reply)
    else:
        await wait_msg.delete()
        await _send_long(callback.message, reply)


@router.message()
async def fallback(message: Message) -> None:
    await message.answer("Пришлите голосовое, аудио или видео. Подсказка: /help")
