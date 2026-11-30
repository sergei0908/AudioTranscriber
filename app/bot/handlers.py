import asyncio
import logging
import os
import tempfile
import time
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
from app.summarizer import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    get_model_label,
    summarize,
)
from app.transcriber import transcribe

log = logging.getLogger(__name__)
router = Router()

HELP_TEXT = (
    "Пришлите голосовое, аудиофайл, видео, кружок, длинный текст или .txt-файл.\n"
    "Короткие сообщения я просто расшифрую, а для длинных сделаю краткое резюме "
    "и дам выбрать формат: тезисы, конспект, задачи или полную расшифровку.\n\n"
    "Команда /model — выбрать модель ИИ.\n"
    "Ограничение Telegram: боты принимают файлы не больше 20 МБ."
)

MAX_CACHE_ITEMS = 200
MAX_RESULT_CACHE_ITEMS = 600
MAX_TG_LEN = 4000
# ~500 символов занимают примерно 10–14 строк (~2/3 экрана Telegram)
MIN_SUMMARIZE_CHARS = 500
# Если полная расшифровка длиннее порога — отправляем её файлом .txt
TXT_FILE_THRESHOLD = 3500

_transcripts: OrderedDict[str, str] = OrderedDict()
# Кэш готовых ответов: (key, mode, model_id) -> (result_text, elapsed_sec)
_results_cache: OrderedDict[tuple[str, str, str], tuple[str, float]] = OrderedDict()
# Выбранная пользователем модель: user_id -> model_id
_user_models: dict[int, str] = {}

MODE_LABELS = {
    "bullets": "Тезисы",
    "notes": "Конспект",
    "tasks": "Задачи и договорённости",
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


def _save_result(key: str, mode: str, model_id: str, text: str, elapsed: float) -> None:
    cache_key = (key, mode, model_id)
    _results_cache[cache_key] = (text, elapsed)
    _results_cache.move_to_end(cache_key)
    while len(_results_cache) > MAX_RESULT_CACHE_ITEMS:
        _results_cache.popitem(last=False)


def _get_user_model(user_id: int | None) -> str:
    if user_id is not None and user_id in _user_models:
        return _user_models[user_id]
    return os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)


def _format_stats(
    chars: int, model_id: str, elapsed: float, cached: bool = False
) -> str:
    chars_str = f"{chars:,}".replace(",", " ")
    label = get_model_label(model_id)
    timing = "⚡ из кэша" if cached else f"⏱ {elapsed:.1f} сек"
    return f"\n\n📊 {chars_str} симв. • {label} • {timing}"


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
                    text="✅ Задачи", callback_data=f"sum:tasks:{key}"
                ),
                InlineKeyboardButton(
                    text="📄 Полный текст", callback_data=f"sum:full:{key}"
                ),
            ],
        ]
    )


def _build_model_keyboard(current_model: str) -> InlineKeyboardMarkup:
    rows = []
    for model_key, (model_id, label) in AVAILABLE_MODELS.items():
        prefix = "✅ " if model_id == current_model else ""
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{prefix}{label}",
                    callback_data=f"model:{model_key}",
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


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


def is_txt_document(message: Message) -> bool:
    doc = message.document
    if not doc:
        return False
    name = (doc.file_name or "").lower()
    mime = (doc.mime_type or "").lower()
    return name.endswith(".txt") or mime == "text/plain"


async def _handle_text_pipeline(
    message: Message,
    status: Message,
    text: str,
    user_id: int | None,
    *,
    is_media: bool,
) -> None:
    if len(text) <= MIN_SUMMARIZE_CHARS:
        if is_media:
            await status.edit_text(f"📄 Расшифровка:\n\n{text}")
        else:
            await status.edit_text(
                f"📄 Текст короткий (меньше {MIN_SUMMARIZE_CHARS} симв.), "
                f"сжимать его нет смысла:\n\n{text}"
            )
        return

    key = f"{message.chat.id}:{status.message_id}"
    _save_transcript(key, text)
    model_id = _get_user_model(user_id)

    await status.edit_text("Делаю краткое резюме…")
    started = time.perf_counter()
    summary = await asyncio.to_thread(summarize, text, "short", model_id)
    elapsed = time.perf_counter() - started
    _save_result(key, "short", model_id, summary, elapsed)

    kb = _build_keyboard(key)
    stats = _format_stats(len(text), model_id, elapsed)
    full_reply = f"📌 Краткое резюме:\n\n{summary}{stats}"
    if len(full_reply) <= MAX_TG_LEN:
        await status.edit_text(full_reply, reply_markup=kb)
    else:
        await status.delete()
        await _send_long(message, full_reply, reply_markup=kb)


@router.message(Command("start", "help"))
async def cmd_start(message: Message) -> None:
    await message.answer(HELP_TEXT)


@router.message(Command("model"))
async def cmd_model(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else None
    current_model = _get_user_model(user_id)
    await message.answer(
        f"⚙️ Текущая модель: {get_model_label(current_model)}\n"
        "Выберите модель для суммаризации:",
        reply_markup=_build_model_keyboard(current_model),
    )


@router.callback_query(F.data.startswith("model:"))
async def on_model_select(callback: CallbackQuery) -> None:
    if not callback.data or not isinstance(callback.message, Message):
        await callback.answer()
        return

    model_key = callback.data.split(":", 1)[1]
    entry = AVAILABLE_MODELS.get(model_key)
    if not entry:
        await callback.answer("Неизвестная модель.")
        return

    model_id, label = entry
    user_id = callback.from_user.id if callback.from_user else None
    if user_id is not None:
        _user_models[user_id] = model_id

    try:
        await callback.message.edit_text(
            f"⚙️ Текущая модель: {label}\nВыберите модель для суммаризации:",
            reply_markup=_build_model_keyboard(model_id),
        )
    except TelegramBadRequest:
        pass

    await callback.answer(f"Выбрана модель: {label}")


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

        user_id = message.from_user.id if message.from_user else None
        await _handle_text_pipeline(message, status, text, user_id, is_media=True)
    except TelegramBadRequest as exc:
        log.warning("Telegram отклонил запрос: %s", exc)
        await status.edit_text("Не удалось скачать файл. Возможно, он больше 20 МБ.")


@router.message(is_txt_document)
async def on_txt_document(message: Message, bot: Bot, settings: Settings) -> None:
    doc = message.document
    if doc is None:
        return

    if doc.file_size and doc.file_size > settings.max_file_bytes:
        await message.answer(
            f"Файл слишком большой: боты могут скачивать не больше {settings.max_file_mb} МБ."
        )
        return

    status = await message.answer("Читаю текстовый файл…")
    try:
        Path(settings.tmp_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=settings.tmp_dir) as workdir:
            src = Path(workdir) / "input.txt"
            await bot.download(doc.file_id, destination=src)
            raw = src.read_bytes()

        try:
            text = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            text = raw.decode("cp1251", errors="replace").strip()

        if not text:
            await status.edit_text("Текстовый файл пуст.")
            return

        user_id = message.from_user.id if message.from_user else None
        await _handle_text_pipeline(message, status, text, user_id, is_media=False)
    except TelegramBadRequest as exc:
        log.warning("Telegram отклонил запрос: %s", exc)
        await status.edit_text("Не удалось скачать файл.")


@router.message(F.text & ~F.text.startswith("/"))
async def on_long_text(message: Message) -> None:
    text = (message.text or "").strip()
    if len(text) <= MIN_SUMMARIZE_CHARS:
        await message.answer(
            "Пришлите голосовое, аудио, видео, .txt-файл или длинный текст "
            f"(больше {MIN_SUMMARIZE_CHARS} символов). Подсказка: /help"
        )
        return

    status = await message.answer("Обрабатываю текст…")
    user_id = message.from_user.id if message.from_user else None
    await _handle_text_pipeline(message, status, text, user_id, is_media=False)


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
    user_id = callback.from_user.id if callback.from_user else None
    model_id = _get_user_model(user_id)
    cached_entry = _results_cache.get((key, mode, model_id))

    if cached_entry is not None:
        result, elapsed = cached_entry
        stats = _format_stats(len(text), model_id, elapsed, cached=True)
        reply = f"📌 {label}:\n\n{result}{stats}"
        await _send_long(callback.message, reply)
        return

    wait_msg = await callback.message.answer(f"Готовлю «{label}»…")
    started = time.perf_counter()
    result = await asyncio.to_thread(summarize, text, mode, model_id)
    elapsed = time.perf_counter() - started
    _save_result(key, mode, model_id, result, elapsed)

    stats = _format_stats(len(text), model_id, elapsed)
    reply = f"📌 {label}:\n\n{result}{stats}"

    if len(reply) <= MAX_TG_LEN:
        await wait_msg.edit_text(reply)
    else:
        await wait_msg.delete()
        await _send_long(callback.message, reply)


@router.message()
async def fallback(message: Message) -> None:
    await message.answer(
        "Пришлите голосовое, аудио, видео, .txt-файл или длинный текст. Подсказка: /help"
    )
