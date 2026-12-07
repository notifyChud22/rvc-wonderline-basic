import gradio as gr
import edge_tts
import asyncio
import os
import shutil
import subprocess
import torch
from rvc_python.infer import RVCInference

device = "cuda:0" if torch.cuda.is_available() else "cpu:0"
print(f"🚀 Запуск rvc-wonderline-basic на: {device}")

MODELS_DIR = "models"
OUTPUT_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

rvc = RVCInference(device=device)

def get_models():
    return [f for f in os.listdir(MODELS_DIR) if f.endswith(".pth")]

def upload_model(pth_file, index_file):
    if pth_file is None:
        return "Ошибка: выбери файл модели (.pth)!", gr.update()
    
    pth_name = os.path.basename(pth_file.name)
    shutil.copy(pth_file.name, os.path.join(MODELS_DIR, pth_name))
    
    msg = f"✅ Модель {pth_name} загружена!"
    if index_file is not None:
        idx_name = os.path.basename(index_file.name)
        shutil.copy(index_file.name, os.path.join(MODELS_DIR, idx_name))
        msg += f" Индекс {idx_name} тоже добавлен."
        
    return msg, gr.update(choices=get_models(), value=pth_name)

def find_index_for_model(pth_name):
    base_name = os.path.splitext(pth_name)[0]
    for f in os.listdir(MODELS_DIR):
        if f.endswith(".index") and (base_name in f or f.startswith("added_")):
            return os.path.join(MODELS_DIR, f)
    return ""

def run_rvc(input_audio, model_name, pitch, index_rate):
    if not model_name:
        raise gr.Error("Сначала загрузи и выбери RVC модель во вкладке Импорт!")
    
    model_path = os.path.join(MODELS_DIR, model_name)
    index_path = find_index_for_model(model_name)
    
    rvc.load_model(model_path, index_path=index_path if index_path else None)
    rvc.set_params(f0up_key=int(pitch), index_rate=float(index_rate))
    
    out_path = os.path.join(OUTPUT_DIR, "rvc_result.wav")
    rvc.infer_file(input_audio, out_path)
    return out_path

async def generate_tts_async(text, voice):
    tts_path = os.path.join(OUTPUT_DIR, "tts_raw.mp3")
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(tts_path)
    return tts_path

def process_tts(text, voice, model_name, pitch, index_rate):
    if not text.strip():
        raise gr.Error("Введи текст для озвучки!")
    raw_audio = asyncio.run(generate_tts_async(text, voice))
    return run_rvc(raw_audio, model_name, pitch, index_rate)

def process_media(media_file, model_name, pitch, index_rate):
    if media_file is None:
        raise gr.Error("Загрузи аудио или видео файл!")
    
    file_path = media_file.name
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext in [".mp4", ".mov", ".mkv"]:
        extracted_audio = os.path.join(OUTPUT_DIR, "extracted.wav")
        subprocess.run(["ffmpeg", "-y", "-i", file_path, "-vn", "-acodec", "pcm_s16le", extracted_audio], check=True)
        converted_audio = run_rvc(extracted_audio, model_name, pitch, index_rate)
        
        final_video = os.path.join(OUTPUT_DIR, "result_video.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-i", file_path, "-i", converted_audio,
            "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", final_video
        ], check=True)
        return None, final_video
    else:
        converted_audio = run_rvc(file_path, model_name, pitch, index_rate)
        return converted_audio, None

def separate_vocals(song_file):
    if song_file is None:
        raise gr.Error("Загрузи песню!")
    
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
        pitch_slider = gr.Slider(-12, 12, value=0, step=1, label="Высота тона (Pitch)")
        index_slider = gr.Slider(0.0, 1.0, value=0.75, step=0.05, label="Сила индекса (Index Rate)")

    refresh_btn.click(fn=lambda: gr.update(choices=get_models()), outputs=model_dropdown)

    with gr.Tabs():
        with gr.Tab("🗣️ TTS (Текст в голос)"):
            tts_text = gr.Textbox(label="Текст", placeholder="Напиши что-нибудь...", lines=3)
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
            tts_btn = gr.Button("Озвучить и заменить голос", variant="primary")
            tts_out = gr.Audio(label="Результат")
            tts_btn.click(process_tts, inputs=[tts_text, tts_voice, model_dropdown, pitch_slider, index_slider], outputs=tts_out)

        with gr.Tab("🎬 Медиа (WAV, MP3, MP4)"):
            media_in = gr.File(label="Загрузи WAV, MP3 или MP4")
            media_btn = gr.Button("Заменить голос", variant="primary")
            media_audio_out = gr.Audio(label="Готовое аудио")
            media_video_out = gr.Video(label="Готовое видео")
            media_btn.click(process_media, inputs=[media_in, model_dropdown, pitch_slider, index_slider], outputs=[media_audio_out, media_video_out])

        with gr.Tab("🎵 Вокал из песни"):
            song_in = gr.Audio(label="Загрузи песню", type="filepath")
            sep_btn = gr.Button("Вырезать вокал", variant="primary")
            vocals_out = gr.Audio(label="Чистый вокал (WAV)")
            inst_out = gr.Audio(label="Минус (WAV)")
            sep_btn.click(separate_vocals, inputs=song_in, outputs=[vocals_out, inst_out])

        with gr.Tab("📥 Импорт RVC моделей"):
            pth_in = gr.File(label="Файл модели (.pth)", file_types=[".pth"])
            index_in = gr.File(label="Файл индекса (.index)", file_types=[".index"])
            upload_btn = gr.Button("Загрузить в студию", variant="primary")
            upload_status = gr.Textbox(label="Статус")
            upload_btn.click(upload_model, inputs=[pth_in, index_in], outputs=[upload_status, model_dropdown])

demo.launch(share=True)
  
