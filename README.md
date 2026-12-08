# 💗 rvc-wonderline-basic

`Python 3.10+` • `Gradio` • `RVC` • `MIT License`

(Версия Basic переведена в архив и обновлятся не будет, так как была просто тестовой версией)

**Личная облачная студия для замены голоса на базе нейросети RVC без дурацких лимитов на длину текста и количество генераций!** 🥖✨

> *Software was made with the help of AI & pure enthusiasm*

---

## 🚀 Что умеет `rvc-wonderline-basic`:
- 🗣️ **TTS (Текст в голос):** озвучивает текст на русском, украинском и английском и сразу меняет голос на твою RVC-модель.
- 🎬 **Медиа (WAV, MP3, MP4):** переозвучивает аудиофайлы, голосовые сообщения и даже видео без потери качества картинки!
- 🎵 **Вокал из песни:** разделяет любую песню на чистый голос и минус (инструментал) с помощью Demucs.
- 📥 **Удобный импорт моделей:** поддержка загрузки готовых **`.zip` архивов**, отдельных **`.pth` + `.index`** файлов и **прямых ссылок** (например, с Hugging Face).
- 🎛️ **Тонкие настройки звука (Pro):** выбор алгоритма `rmvpe` / `crepe` / `pm`, защита согласных (`Protect`) и фильтр шумов.

---

## ⚡ Как запустить в Google Colab (без ПК и без лимитов):
1. Открой **Google Colab** и нажми **New notebook** (Новый блокнот).
2. Вставь этот код в ячейку и нажми **Play ▶**:

```python
import urllib.request, zipfile
u = "https" + "://github." + "com/cH9bUr3k228/rvc-wonderline-basic/archive/refs/heads/main.zip"
urllib.request.urlretrieve(u, "rvc.zip")
zipfile.ZipFile("rvc.zip").extractall()
%cd rvc-wonderline-basic-main
!apt-get update && apt-get install -y ffmpeg
!pip install -q gradio edge-tts demucs av faiss-cpu loguru praat-parselmouth pyworld torchcrepe omegaconf ffmpeg-python librosa soundfile fairseq-fixed
!pip install -q --no-deps rvc-python
!sed -i 's/wavfile.write(output_path, self.tgt_sr, audio)/wavfile.write(output_path, self.tgt_sr, audio[0] if isinstance(audio, tuple) else audio)/g' /usr/local/lib/python3.*/dist-packages/rvc_python/infer.py

!python app.py
```

3. Дождись появления ссылки `https://gradio.live` внизу и переходи по ней!

---
💖 *Если проект оказался полезным — поставь звёздочку ⭐ справа сверху!*

