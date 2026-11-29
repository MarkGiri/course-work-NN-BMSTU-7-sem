# Обнаружение повторного JPEG-сжатия

Курсовая работа по дисциплине «Основы искусственных нейронных сетей», МГТУ им. Н. Э. Баумана. Автор — Гиричев Марк Сергеевич, группа ИУ7-76Б. Руководитель — Кудрявцев Максим Александрович.

Можно ли по последней JPEG-копии определить, что фотографию пересохраняли? В работе сопоставлены метод опорных векторов по гистограммам ДКП, CNN Вана и Чжана и CNN Пака. Для исследования выбрана сеть Пака. Она использует таблицу квантования из самого JPEG, поэтому один набор весов подходит для снимков с разными настройками сохранения. На общей выборке DJPEG проверено, как функция активации, размер ядер и число фильтров влияют на качество и время обработки.

- [Расчётно-пояснительная записка](tex/report.pdf) · [Презентация](tex/presentation.pptx) · [Печатная версия слайдов](tex/presentation.pdf) · [Текст выступления](docs/defense-speech.md)
- [Обучение и проверка в Jupyter](train.ipynb) · [Условия эксперимента](docs/experiment-plan.md) · [Результаты и выводы](docs/results.md)
- [Таблицы, пофайловые предсказания и графики](research/park/) · [Выбранные веса](weights/park/)
- [Предыдущий опыт с MLP и одномерной CNN](archive/histogram_models/) · [Архив опыта с пределом в 20 эпох](archive/20-epochs/)

Исходная сеть дала 85,66 % верных ответов на 5 000 тестовых JPEG. После сокращения числа фильтров вдвое медианное время обработки на одном потоке Apple M4 Pro снизилось с 6,03 до 4,12 мс (на 31,6 %). Сеть обнаружила на 95 пересохранений больше и дала ещё 93 ложных срабатывания. Доля верных ответов составила 85,70 %. Парный 95%-й интервал разности с исходной сетью — от −0,80 до +0,88 процентного пункта. На независимых фотографиях UCID сдвиг сетки снизил сбалансированную долю верных ответов исходной сети с 66,72 до 51,21 %. [Сравнение конфигураций и разбор ошибок](docs/results.md)

## Как применить сохранённые веса

Из корня проекта, Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5 Pillow==13.0.0 scipy==1.18.1 torch==2.15.0
python detector.py "/путь/к/снимку.jpg"
python detector.py "/путь/к/каталогу" --csv predictions.csv
```

Для применения достаточно файлов программы и весов. Класс 0 означает однократное сжатие, 1 — двукратное. Порог равен 0,5. Отчёт CSV содержит путь, класс, оценку и сообщение об ошибке. Каталоги обходятся рекурсивно. Веса по умолчанию указаны в `weights/choice.json`. Ключ `--weights` позволяет загрузить другую контрольную точку.

Поддерживаются полутоновые JPEG и цветные JPEG с яркостной составляющей и шагами квантования до 255. Из изображения берётся центральный фрагмент 256 × 256 пикселей с привязкой к сетке JPEG. Класс относится к этому фрагменту. Если разные части снимка обрабатывались по-разному, одна оценка не описывает весь файл.

## Воспроизведение опыта

Данные DJPEG содержат готовые размеченные пары. На независимых фотографиях UCID программа создаёт варианты с известными качеством, сдвигом сетки и субдискретизацией. В исследовании использованы четыре конфигурации CNN Пака и две инициализации каждой конфигурации. Базовые признаки сверены с авторским кодом. [Модель](https://github.com/plok5308/DJPEG-torch/tree/9cacb9671c7df85a2d0e006faff3c7d8cb656f26) · [Набор DJPEG](https://huggingface.co/datasets/plok5308/djpeg_dataset) · [Фотографии UCID](https://github.com/girfa/ColorImageDatasets/tree/cea0b27af75c2e9d4f966153bc6d7544c1a8df25/UCID-1338)

Для полного опыта нужны GPU Apple с поддержкой MPS и около 35 ГБ диска. Команды выполняются из корня репозитория.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL --retry 5 --retry-all-errors -C - 'https://huggingface.co/datasets/plok5308/djpeg_dataset/resolve/f07ee49be7c1072a1e0615852379d8fa5b05a09e/jpeg_data.tar.gz' -o data/jpeg_data.tar.gz
curl -fL --retry 5 'https://raw.githubusercontent.com/plok5308/DJPEG-torch/9cacb9671c7df85a2d0e006faff3c7d8cb656f26/qtables/q_table_list.mat' -o data/q_table_list.mat
curl -fL --retry 5 'https://codeload.github.com/girfa/ColorImageDatasets/tar.gz/cea0b27af75c2e9d4f966153bc6d7544c1a8df25' -o data/ucid-source.tar.gz
python prepare_data.py djpeg
python prepare_data.py ucid
python -m ipykernel install --prefix .venv --name jpeg-course --display-name "Python (JPEG)"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=jpeg-course --ExecutePreprocessor.timeout=-1 train.ipynb
```

Если JPEG уже извлечены и есть `data/manifest.csv`, команда `python prepare_data.py djpeg --use-manifest` пересчитывает только признаки. В ноутбуке можно выбрать ядро **Python (JPEG)** и выполнить все ячейки. Варианты используют одни и те же 8 000 изображений для обучения, 2 000 для валидации и 5 000 для теста. Тест и UCID обрабатываются после выбора весов. Восемь контрольных точек хранятся локально в `checkpoints/park/`, выбранная по валидации копируется в `weights/park/`.

Для сверки с авторской реализацией доступна команда `python research/park/check_reference.py /путь/к/DJPEG-torch`. Она сравнивает гистограммы и выходы двух версий сети на 12 JPEG при одинаковых весах.

## Сборка записки

```sh
./build.sh
```

Нужны Tectonic и совместимый Biber либо XeLaTeX и latexmk. В приложении А каждый слайд помещён на отдельный горизонтальный лист А4. Исходник листа задания сохранён в Word. [Лист задания](tex/assignment.docx) · [Лицензия MIT](LICENSE)
