# Семь примеров R8 Morse AI

[English](README.md) · [Главная](../README.ru.md) · [Архитектура](../docs/ARCHITECTURE.ru.md)

Откройте терминал в корне проекта. Для работы с файлами достаточно основных зависимостей. Для микрофона, звуковой карты и графиков установите полный набор в отдельном окружении Python 3.13.

```sh
python -m pip install -r examples/requirements.txt
```

## 1. Прочитать WAV

```sh
python examples/01_decode_wav.py
python examples/01_decode_wav.py samples/messages.wav --af 650 --offline
```

[Первый пример](01_decode_wav.py) выдаёт `CQ TEST`. Во втором случае получится `CQ DE R8QAU`. Для своей записи подставьте имя файла и высоту слышимого тона в герцах.

```python
from r8morse import MorseDecoder

decoder = MorseDecoder(frequency=650)
print(decoder.decode_file("samples/clean.wav"))
print(decoder.decode_file("samples/messages.wav", mode="offline"))
```

Подходит моно WAV 8 или 48 кГц, PCM16 или float32. По умолчанию файл обрабатывается блоками по 200 мс. Метод возвращает строку и начинает следующий файл с чистого состояния. Режим `offline` уточняет пробелы по паузам и принимает записи до 30 секунд.

## 2. Послушать микрофон

```sh
python examples/02_microphone.py --demo
python examples/02_microphone.py --list
python examples/02_microphone.py --af 650 --seconds 15
```

Первая команда читает пример без микрофона. Вторая показывает устройства. Третья включает системный вход на 15 секунд и выводит текст. Если по умолчанию выбран другой вход, добавьте `--device` и номер микрофона из списка. [Программа](02_microphone.py) не сохраняет звук. При необходимости разрешите доступ к микрофону в системе. В Linux для sounddevice может потребоваться системная библиотека PortAudio.

## 3. Получать знаки по мере приёма

```sh
python examples/03_streaming.py
```

[Скрипт](03_streaming.py) подаёт звук порциями по 20 мс. Первая строка после заголовка — `0.880  0.960  'C'`. Буква относится к отметке 0,880 с, а появилась после получения 0,960 с звука.

![Моменты выдачи знаков](../docs/figures/receive-ru.png)

Замените генератор `blocks` блоками моно float32 от приёмника. Дочитайте итератор до конца, чтобы получить последние знаки. При перестройке начните новый сеанс.

```python
from r8morse import MorseDecoder, read_wav

rate, audio = read_wav("samples/clean.wav")
blocks = (audio[i:i + 960] for i in range(0, len(audio), 960))
for symbol, frame_s, available_s in MorseDecoder(650).events(blocks, sample_rate=rate):
    print(f"{frame_s:.3f} {available_s:.3f} {symbol!r}")
```

## 4. Выбрать звуковую карту трансивера

```sh
python examples/04_audio_device.py --demo
python examples/04_audio_device.py --list
python examples/04_audio_device.py --device 2 --channel 1 --rate 48000 --af 650 --seconds 30
```

Вместо 2 выберите номер своего устройства. Нумерация каналов начинается с 1. Используйте демодулированный звук. При потере данных [обработчик](_capture.py) остановит приём. Запустите [скрипт](04_audio_device.py) заново. Если строка пустая, проверьте канал, частоту тона и наличие сигнала.

## 5. Построить график приёма

```sh
python examples/05_visualization.py --output cw-demo.png
python examples/05_visualization.py samples/callsign.wav --af 650
```

Первая команда сохранит PNG, вторая откроет окно. В [этом примере](05_visualization.py) вертикальные линии отмечают выдачу знаков, затенение показывает интервал от кадра до выдачи. Для читаемости выбирайте короткие записи.

## 6. Встроить в Android

[Пример Kotlin](android/README.md) показывает, как положить модель в ресурсы приложения, прочитать звук и получить строку. Код декодера также можно проверить на JVM.

## 7. Запустить на C++

[Пример C++17](cpp/README.md) включает проект CMake, вычисление признаков и запуск ONNX Runtime.

Оба нативных примера принимают короткую запись до 10 секунд, 8 кГц, моно float32. Для подготовки файла из WAV служит [prepare_pcm.py](prepare_pcm.py). Модель обрабатывает запись целиком, затем используется простой выбор символов CTC без уточнения пробелов. Для непрерывного приёма нужен [потоковый вариант](../docs/INTEGRATION.md) с сохранением состояния.

## Проверка

```sh
python examples/test_api.py
python verify.py
```

Первая команда проверяет интерфейс, выбор канала и реакцию на потерю звука без подключения микрофона. Вторая сравнивает вычисления с эталонами на 12 записях. Проверка скомпилированных примеров описана в соответствующих папках.
