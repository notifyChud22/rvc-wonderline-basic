import gradio as gr
import edge_tts
import asyncio
import os
import shutil
import subprocess
import zipfile
import urllib.request
import torch
import soundfile as sf
from rvc_python.infer import RVCInference

device = "cuda:0" if torch.cuda.is_available() else "cpu:0"
print(f"🚀 Запуск rvc-wonderline-basic v1.4 на: {device}")

MODELS_DIR = "models"
OUTPUT_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

import rvc_python.infer as _rvc_inf
with open(_rvc_inf.__file__, "r") as f:
    _code = f.read()
if "wavfile.write" in _code:
    with open(_rvc_inf.__file__, "w") as f:
        f.write(_code.replace("from scipy.io import wavfile", "import soundfile as sf").replace("wavfile.write(output_path, self.tgt_sr,", "sf.write(output_path,"))
import importlib
importlib.reload(_rvc_inf)
rvc = _rvc_inf.RVCInference(device=device)


def get_models():
    return sorted([f for f in os.listdir(MODELS_DIR) if f.endswith(".pth")])

def extract_zip_models(zip_path):
    temp_dir = os.path.join(OUTPUT_DIR, "temp_extract")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(temp_dir)

    found_pth = None
    for root, _, files in os.walk(temp_dir):
        for file in files:
            if file.endswith(".pth") and not file.startswith("G_") and not file.startswith("D_"):
                shutil.copy(os.path.join(root, file), os.path.join(MODELS_DIR, file))
                found_pth = file
            elif file.endswith(".index"):
                shutil.copy(os.path.join(root, file), os.path.join(MODELS_DIR, file))

    shutil.rmtree(temp_dir)
    return found_pth

def upload_model(archive_or_pth, index_file, model_url):
    last_pth = None
    logs = []

    if model_url and model_url.strip():
        try:
            url = model_url.strip()
            filename = url.split("/")[-1].split("?")[0] or "downloaded_model.zip"
            save_path = os.path.join(OUTPUT_DIR, filename)
            urllib.request.urlretrieve(url, save_path)

            if filename.endswith(".zip"):
                last_pth = extract_zip_models(save_path)
                logs.append(f"✅ Скачан и распакован архив: {filename}")
            elif filename.endswith(".pth"):
                shutil.move(save_path, os.path.join(MODELS_DIR, filename))
                last_pth = filename
                logs.append(f"✅ Скачана модель: {filename}")
        except Exception as e:
            return f"❌ Ошибка скачивания по ссылке: {e}", gr.update()

    if archive_or_pth is not None:
        fname = os.path.basename(archive_or_pth.name)
        if fname.endswith(".zip"):
            last_pth = extract_zip_models(archive_or_pth.name)
            logs.append(f"✅ Распакован ZIP: {fname}")
        elif fname.endswith(".pth"):
            shutil.copy(archive_or_pth.name, os.path.join(MODELS_DIR, fname))
            last_pth = fname
            logs.append(f"✅ Загружена модель: {fname}")

    if index_file is not None:
        idx_name = os.path.basename(index_file.name)
        shutil.copy(index_file.name, os.path.join(MODELS_DIR, idx_name))
        logs.append(f"✅ Добавлен индекс: {idx_name}")

    if not logs:
        return "⚠️ Выбери файл (.zip / .pth) или вставь ссылку!", gr.update()

    models = get_models()
    selected = last_pth if last_pth in models else (models[0] if models else None)
    return "\n".join(logs), gr.update(choices=models, value=selected)

def find_index_for_model(pth_name):
    base_name = os.path.splitext(pth_name)[0]
    for f in os.listdir(MODELS_DIR):
        if f.endswith(".index") and (base_name in f or f.startswith("added_")):
            return os.path.join(MODELS_DIR, f)
    return ""

def run_rvc(input_audio, model_name, pitch, index_rate, f0_method, protect, filter_radius):
    if not input_audio:
        gr.Warning("Сначала нажми '1️⃣ Озвучить диктором'!")
        return None
    if not model_name:
        gr.Warning("Сначала загрузи и выбери RVC модель во вкладке Импорт!")
        return None

    clean_wav = os.path.join(OUTPUT_DIR, "clean_input.wav")
    subprocess.run(["ffmpeg", "-y", "-i", input_audio, "-ar", "40000", "-ac", "1", clean_wav], check=True)

    model_path = os.path.join(MODELS_DIR, model_name)
    index_path = find_index_for_model(model_name)

    rvc.load_model(model_path, index_path=index_path if index_path else None)
    rvc.set_params(
        f0up_key=int(pitch),
        index_rate=float(index_rate),
        f0method=f0_method,
        protect=float(protect),
        filter_radius=int(filter_radius)
    )

    out_path = os.path.join(OUTPUT_DIR, "rvc_result.wav")
    rvc.infer_file(clean_wav, out_path)
    return out_path

async def generate_tts_async(text, voice):
    tts_path = os.path.join(OUTPUT_DIR, "tts_raw.mp3")
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(tts_path)
    return tts_path

def step1_tts_only(text, voice):
    if not text or not text.strip():
        gr.Warning("Введи текст в поле перед озвучкой!")
        return None
    return asyncio.run(generate_tts_async(text, voice))

def process_media(media_file, model_name, pitch, index_rate, f0_method, protect, filter_radius):
    if media_file is None:
        gr.Warning("Загрузи аудио или видео файл!")
        return None, None

    file_path = media_file.name
    ext = os.path.splitext(file_path)[1].lower()

    if ext in [".mp4", ".mov", ".mkv"]:
        extracted_audio = os.path.join(OUTPUT_DIR, "extracted.wav")
        subprocess.run(["ffmpeg", "-y", "-i", file_path, "-vn", "-acodec", "pcm_s16le", extracted_audio], check=True)
        converted_audio = run_rvc(extracted_audio, model_name, pitch, index_rate, f0_method, protect, filter_radius)
        if not converted_audio:
            return None, None

        final_video = os.path.join(OUTPUT_DIR, "result_video.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-i", file_path, "-i", converted_audio,
            "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", final_video
        ], check=True)
        return None, final_video
    else:
        converted_audio = run_rvc(file_path, model_name, pitch, index_rate, f0_method, protect, filter_radius)
        return converted_audio, None

def separate_vocals(song_file):
    if song_file is None:
        gr.Warning("Загрузи песню!")
        return None, None

    subprocess.run([
        "python3", "-m", "demucs", "--two-stems=vocals",
        "-o", OUTPUT_DIR, song_file.name
    ], check=True)

    song_name = os.path.splitext(os.path.basename(song_file.name))[0]
    vocals_path = os.path.join(OUTPUT_DIR, "htdemucs", song_name, "vocals.wav")
    no_vocals_path = os.path.join(OUTPUT_DIR, "htdemucs", song_name, "no_vocals.wav")
    return vocals_path, no_vocals_path

with gr.Blocks(title="rvc-wonderline-basic", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 💗 rvc-wonderline-basic")

    with gr.Row():
        model_dropdown = gr.Dropdown(label="Выбери модель (.pth)", choices=get_models(), interactive=True)
        refresh_btn = gr.Button("🔄 Обновить")

    with gr.Row():
        pitch_slider = gr.Slider(-12, 12, value=0, step=1, label="Высота тона (Pitch)")
        index_slider = gr.Slider(0.0, 1.0, value=0.75, step=0.05, label="Сила индекса (Index Rate)")

    with gr.Accordion("🎛️ Тонкие настройки звука (Pro)", open=False):
        with gr.Row():
            f0_dropdown = gr.Dropdown(
                label="Метод определения тона (F0)",
                choices=["rmvpe", "pm", "crepe", "harvest"],
                value="rmvpe"
            )
            protect_slider = gr.Slider(0.0, 0.5, value=0.33, step=0.01, label="Защита согласных (Protect)")
            filter_slider = gr.Slider(0, 7, value=3, step=1, label="Фильтр шумов (Filter Radius)")

    refresh_btn.click(fn=lambda: gr.update(choices=get_models()), outputs=model_dropdown)

    with gr.Tabs():
        with gr.Tab("🗣️ TTS (Текст в голос)"):
            tts_text = gr.Textbox(label="Текст", placeholder="Напиши текст для озвучки...", lines=3)
            tts_voice = gr.Dropdown(
                label="Голос диктора",
                choices=[
                    "ru-RU-DmitryNeural",
                    "ru-RU-SvetlanaNeural",
                    "uk-UA-OstapNeural",
                    "uk-UA-PolinaNeural",
                    "en-US-GuyNeural",
                    "en-US-JennyNeural"
                ],
                value="ru-RU-SvetlanaNeural"
            )
            tts_step1_btn = gr.Button("1️⃣ Озвучить диктором")
            tts_raw_out = gr.Audio(label="Голос диктора (шаг 1)", type="filepath")
            tts_step2_btn = gr.Button("2️⃣ Преобразовать в голос RVC", variant="primary")
            tts_final_out = gr.Audio(label="Готовый голос RVC (шаг 2)")

            tts_step1_btn.click(step1_tts_only, inputs=[tts_text, tts_voice], outputs=tts_raw_out)
            tts_step2_btn.click(
                run_rvc,
                inputs=[tts_raw_out, model_dropdown, pitch_slider, index_slider, f0_dropdown, protect_slider, filter_slider],
                outputs=tts_final_out
            )

        with gr.Tab("🎬 Медиа (WAV, MP3, MP4)"):
            media_in = gr.File(label="Загрузи WAV, MP3 или MP4")
            media_btn = gr.Button("Заменить голос", variant="primary")
            media_audio_out = gr.Audio(label="Готовое аудио")
            media_video_out = gr.Video(label="Готовое видео")
            media_btn.click(
                process_media,
                inputs=[media_in, model_dropdown, pitch_slider, index_slider, f0_dropdown, protect_slider, filter_slider],
                outputs=[media_audio_out, media_video_out]
            )

        with gr.Tab("🎵 Вокал из песни"):
            song_in = gr.Audio(label="Загрузи песню", type="filepath")
            sep_btn = gr.Button("Вырезать вокал", variant="primary")
            vocals_out = gr.Audio(label="Чистый вокал (WAV)")
            inst_out = gr.Audio(label="Минус (WAV)")
            sep_btn.click(separate_vocals, inputs=song_in, outputs=[vocals_out, inst_out])

        with gr.Tab("📥 Импорт моделей"):
            url_in = gr.Textbox(label="Прямая ссылка на .zip или .pth (Hugging Face и др.)", placeholder="Вставь ссылку...")
    archive_in = gr.File(label="Или загрузи .zip архив / .pth файл", file_types=[".zip", ".pth"])
    index_in = gr.File(label="Отдельный .index (если грузишь не ZIP)", file_types=[".index"])
    upload_btn = gr.Button("Загрузить в студию", variant="primary")
    upload_status = gr.Textbox(label="Статус")
    upload_btn.click(upload_model, inputs=[archive_in, index_in, url_in], outputs=[upload_status, model_dropdown])
demo.launch(share=True)
