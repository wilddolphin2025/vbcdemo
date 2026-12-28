# Chatty speech — решение (wilddolphin)

Всё работает локально и офлайн на CPU. Облачные API не используются. Измерения сделаны на Apple M4 Max (16 ядер, macOS). На Raspberry Pi 5 решение **не** запускалось.

## Что проверяется

Решение — потоковый конвейер для говорящего робота, который слушает людей через массив микрофонов и сам говорит через динамик. Проверяются:
- подавление голоса робота в 6-канальной записи (GEV-луч по 4 микрофонам и AEC с опорой на loopback ch5);
- распознавание русской и английской речи, в том числе детской, акцентной и на фоне эха и шума моторов;
- перебивание стоп-словами («стоп», «стой», «хватит», «stop») и обращение по имени «Chatty»;
- конец реплики, «обращено ко мне», язык;
- расшифровка речи людей в живых сессиях;
- локальный синтез русской и английской речи (Piper) и его разборчивость;
- скорость и память одного процесса с 2 потоками ASR.

## Установка
```bash
cd chatty-speech-test
python3.12 -m venv .venv
.venv/bin/pip install sherpa-onnx onnxruntime numpy scipy soundfile scikit-learn psutil ai-edge-litert mlx-whisper
brew install espeak-ng          # фонемизатор для TTS (вызывается как внешний процесс)
# models/ : GigaAM-v4 RU+EN transducer int8 (sherpa-onnx), silero_vad.onnx, голоса Piper ru_RU-denis / en_US-kristin
# разовая калибровка на robot_dev (уже выполнена, результаты лежат в models/):
.venv/bin/python solution/design_beam.py models/beam_gev.npz
.venv/bin/python solution/calibrate_aec.py models/aec_calib_gev.npz models/beam_gev.npz
```

Данные задания (`data/`, `live/`, `robot_dev/`, `tts/`) и веса моделей в репозиторий не входят: их нужно положить в корень проекта `chatty-speech-test`. Небольшие файлы калибровки (`models/beam_gev.npz`, `models/aec_calib_gev.npz`, `models/aec_calib.npz`, `models/stop_hotwords.txt`) есть в репозитории.

## Конвейер (solution/pipeline.py)
Блок из 6 каналов (шаг 8 мс) → **frontend.py**: GEV-луч по 4 микрофонам с подавлением эха (`beam_gev.npz`) + субполосный AEC с опорным сигналом ch5 (`aec_calib_gev.npz`) + подавление остаточного эха
→ Silero VAD (порог по адаптивному шумовому полу) → echo gate (по энергии, а не по тексту) → трансдьюсер GigaAM-v4 RU/EN (жадное декодирование; фрагменты длиной ≤ 2 с повторно декодируются модифицированным лучевым поиском с hotwords стоп-слов, score 1.0)
→ обнаружение стоп-слов и «Chatty», определение языка, «обращено ко мне», конец реплики.

Звук подаётся кусками по 32 мс. Все моменты решений берутся по моделируемым часам реального времени: время прихода куска плюс измеренное время вычислений.

Файлы решения:
- `pipeline.py` — сам конвейер и решения диалога;
- `frontend.py` — луч, AEC и подавление остаточного эха;
- `asr_models.py` — загрузка распознавателей sherpa-onnx;
- `run_dataset.py` — прогон конвейера по `data/<split>/mic/*.wav` (часть А);
- `run_live.py` — прогон по живой 6-канальной сессии (часть Б), с оценкой задержки ch5 → микрофоны по самому звуку;
- `analyze_live.py` — анализ каналов живых сессий;
- `tts.py`, `tts_text.py` — синтез Piper и нормализация текста;
- `tts_whisper_check.py` — обратное распознавание синтеза локальным Whisper large-v3 (MLX);
- `design_beam.py`, `calibrate_aec.py` — калибровка луча и AEC на robot_dev;
- `dtln_aec.py` — проверенный, но не вошедший в итоговую цепочку нейросетевой AEC.

## Часть А — data/test
```bash
work/eval.sh test t1 '{}' 6            # 6 шардов параллельно -> work/pred_t1.csv
cp work/pred_t1.csv predictions_pi.csv
python3 metrics.py data/test/labels.csv predictions_pi.csv
# один процесс / измерение ресурсов:
/usr/bin/time -l .venv/bin/python solution/run_dataset.py data/test work/p_res.csv --limit 30 --stats work/st_res.json
```
`work/eval.sh` — вспомогательный скрипт из рабочей папки `work/`, которой нет в репозитории. Без него тот же результат даёт один процесс:
```bash
.venv/bin/python solution/run_dataset.py data/test predictions_pi.csv
```

## Часть Б — живые сессии
```bash
.venv/bin/python solution/run_live.py live/session_1/mic6.flac my_session_1.csv
.venv/bin/python solution/run_live.py live/session_2/mic6.flac my_session_2.csv
python3 live_metrics.py my_session_1.csv my_session_2.csv
```
(Итоговая конфигурация для живых сессий — конфигурация по умолчанию (`'{}'`, vad_gain=4). `run_live.py` оценивает задержку ch5 → микрофоны по самому звуку и не читает никакой разметки.) `run_live.py` дополнительно пишет файл `*_stats.json` рядом с выходным CSV и печатает его содержимое.

## Модуль 1 — TTS (Piper VITS ONNX + espeak-ng, 2 потока)
```bash
.venv/bin/python solution/tts.py tts tts_out --threads 2              # 50 wav + tts_out/tts_timing.json
.venv/bin/python solution/tts_whisper_check.py tts_out tts_asr.csv     # локальный Whisper large-v3 (MLX)
python3 metrics.py --tts tts tts_asr.csv
```

## Модуль 4 — ERLE front-end и WER в условии echo80
```bash
.venv/bin/python work/module4.py       # -> work/module4.json
```
(`work/module4.py` — вспомогательный скрипт, в репозиторий не входит.)

## Живая демонстрация (офлайн-воспроизведение)
Захвата с живого микрофона нет. «Живой» запуск воспроизводит записанный 6-канальный поток через тот же потоковый код, кусок за куском:
```bash
.venv/bin/python solution/run_live.py live/session_2/mic6.flac /tmp/demo.csv && cat /tmp/demo.csv
.venv/bin/python solution/tts.py --say ru "Привет! Я Чатти, давай играть в города."
```

## Простые примеры запуска в консоли

Команды выполнялись из корня проекта `chatty-speech-test` через `.venv/bin/python` на Apple M4 Max; все завершились с кодом 0. Выводы ниже — настоящие. Временные значения (время синтеза, `keyword_s`, `text_s`) могут отличаться на несколько миллисекунд между запусками; распознанный текст не менялся.

### 1. Синтез русской фразы
```bash
.venv/bin/python solution/tts.py --say ru "Привет! Я Чатти, давай играть в города."
```
```
say.wav: first audio 0.037 s, total 0.133 s, 3.52 s of audio
```
**Что проверяется:** локальный синтез русской речи голосом Piper `ru_RU-denis-medium` после нормализации текста и фонемизации espeak-ng.
**Что ожидать:** в текущей папке появляется `say.wav` (моно, 22 050 Гц, здесь 3.52 с). В строке вывода `first audio` — задержка до первого звука, `total` — время синтеза, `of audio` — длительность звука. Хорошо: `total` много меньше длительности звука и речь разборчива. Плохо: ошибка поиска espeak-ng или голоса, пустой файл.

### 2. Синтез английской фразы
```bash
.venv/bin/python solution/tts.py --say en "Hello! I am Chatty, let's play a game."
```
```
say.wav: first audio 0.036 s, total 0.125 s, 3.36 s of audio
```
**Что проверяется:** то же для английского, голос Piper `en_US-kristin-medium`.
**Что ожидать:** `say.wav` перезаписывается (здесь 3.36 с, моно, 22 050 Гц). Первый звук через 0.036 с, синтез за 0.125 с. Слово «Chatty» синтезируется неразборчиво — известное слабое место.

### 3. Конвейер на одном клипе data/test
```bash
mkdir -p work/demo_console
echo a_0148 > work/demo_console/ids.txt
.venv/bin/python solution/run_dataset.py data/test work/demo_console/one.csv --ids work/demo_console/ids.txt --stats work/demo_console/one_stats.json
cat work/demo_console/one.csv
```
```
id,text,keywords,keyword_s,addressed,lang,age_group,eos_s,text_s
a_0148,Я подошёл и сел опять за стол.,,,yes,ru,,3.072,2.83
```
**Что проверяется:** весь конвейер (луч + AEC, VAD, echo gate, GigaAM-v4, диалоговые решения) на клипе `a_0148`: 3.92 с, «тихо», взрослый, эталон «Я подошел и сел опять за стол.».
**Что ожидать:** `run_dataset.py` сам ничего не печатает. В CSV одна строка: `text` совпадает с эталоном (добавлена «ё»), `keywords` пуст, `addressed` = `yes`, `lang` = `ru`, `age_group` пуст (модуль возраста не сделан), `eos_s` = 3.072 — решение о конце реплики, `text_s` = 2.83 — готовность текста (секунды от начала файла). `one_stats.json` содержит `audio_s` 3.92, `fe_s` ≈ 0.029, `vad_s` ≈ 0.016, `asr_s` ≈ 0.046, `lat_ms` 38.0 и список сегментов (один сегмент, 0.634–2.714 с). Плохо: пустой текст при наличии речи или неверный язык.

### 4. Стоп-слово поверх речи робота
```bash
printf 'a_0006\na_0018\n' > work/demo_console/ids2.txt
.venv/bin/python solution/run_dataset.py data/test work/demo_console/two.csv --ids work/demo_console/ids2.txt
cat work/demo_console/two.csv
```
```
id,text,keywords,keyword_s,addressed,lang,age_group,eos_s,text_s
a_0006,Париж.,,,yes,ru,,1.536,1.315
a_0018,И стоп.,стоп,1.165,yes,ru,,1.376,1.165
```
**Что проверяется:** `a_0006` — команда «париж» в тишине; `a_0018` — «и стоп» поверх речи робота при громкости 80 % (echo80), то есть перебивание.
**Что ожидать:** у `a_0018` в `keywords` стоит `стоп`, `keyword_s` = 1.165 — момент обнаружения. Плохо: нет `стоп` у `a_0018` или `стоп` там, где его не говорили.

### 5. Метрики
```bash
python3 metrics.py data/test/labels.csv predictions_pi.csv
python3 live_metrics.py my_session_1.csv my_session_2.csv
python3 metrics.py --tts tts tts_asr.csv
```
**Что проверяется:** оценка готовых файлов предсказаний по разметке: часть А, живые сессии и разборчивость TTS.
**Что ожидать:** таблицы с отметками `PASS` / `FAIL` / `n/a` у каждого порога. Полные выводы приведены в [`../results.md`](../results.md). Для TTS вывод такой:
```
sentences with a transcript: 50 of 50
TTS intelligibility WER <= 5%              0.194  FAIL
```

## Воспроизведение результатов

1. Установить окружение и модели, как в разделе «Установка».
2. Часть А: получить `predictions_pi.csv` и запустить `metrics.py`.
3. Часть Б: запустить `run_live.py` для обеих сессий и `live_metrics.py`.
4. TTS: синтезировать 50 фраз, распознать их Whisper и запустить `metrics.py --tts`.

Числа в отчёте получены на Apple M4 Max; на Raspberry Pi 5 скорость будет заметно хуже и не измерялась.
