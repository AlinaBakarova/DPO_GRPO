# ДЗ 4. DPO и GRPO на Qwen3.5-0.8B

Бакарова Алина Асхатовна, группа Б05-320

[Условие и исходный score.py](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo)

## Сохранённые результаты

[Отчёт](report.md) · [Метрики](experiments.csv) · [Релиз адаптера DPO](https://github.com/AlinaBakarova/DPO_GRPO/releases/tag/hw04-dpo)

На dev получено 131/300 у базовой модели и 134/300 у DPO. Приложены полные ответы на dev и 1 319 тестовых ответов базовой модели. Файл `test_answers_dpo.jsonl` содержит **735 из 1 319** ответов. После исчерпания лимита GPU генерация прервалась. GRPO и дополнительный прогон с β = 0,3 не выполнены. В отчёте приведена абляция длины на сохранённых текстах.

## Проверка результатов без GPU

Из корня репозитория в Python 3.10+ выполните команды ниже. Они загружают входные файлы курса и проверяют точность, парные изменения и формат. Пакеты для обучения не требуются.

```bash
mkdir -p data
for split in dev test_inputs; do
  curl -fsSL "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/mipt_26f/homeworks/hw04_dpo_grpo/data/$split.jsonl" -o "data/$split.jsonl"
done
python analyze.py
python score.py --pred dev_answers_dpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
```

Для воспроизведения абляции на CPU после загрузки данных выполните команды ниже. Понадобится только словарь Qwen3.5 без весов модели. Скрипт сверяет SHA-256 архива перед чтением.

```bash
python -m pip install tokenizers==0.23.3 Brotli==1.2.0
curl -fsSL https://registry.npmjs.org/@cyberlangke/tokkit-qwen/-/tokkit-qwen-1.11.0.tgz -o tokkit-qwen-1.11.0.tgz
python analyze.py --tokenizer tokkit-qwen-1.11.0.tgz
```

## Загрузка готового адаптера DPO

В архиве релиза находятся только веса LoRA и конфигурация. Для генерации установите зависимости из requirements.txt и выполните следующую команду в чистой копии проекта. Для сохранения имеющихся ответов результат записывается в отдельный файл.

```bash
curl -fsSL https://github.com/AlinaBakarova/DPO_GRPO/archive/refs/tags/hw04-dpo.zip -o dpo.zip
unzip -j dpo.zip '*.json' '*.safetensors' -d dpo
python predict.py --adapter dpo --input data/test_inputs.jsonl --output reproduced_dpo.jsonl
```

## Полный запуск с обучением

Команды ниже предназначены для нового эксперимента и перезаписывают файлы ответов. Для сохранения исходных результатов используйте отдельный каталог.

[Открыть в Google Colab](https://colab.research.google.com/github/AlinaBakarova/DPO_GRPO/blob/hw04-dpo-grpo/hw04.ipynb). Выберите T4 GPU, нажмите «Выполнить все» и подключите Google Диск. При смене сеанса повторите запуск. Завершённые этапы сохраняются в `Мой диск/DPO_GRPO_hw04/fc8b900`. В конце там появится `results.zip` с результатами и двумя адаптерами. Ниже приведены команды для ручного запуска.

Выполнять из корня репозитория в Colab с одной T4. После установки перезапустить сеанс Python, если в нём уже импортировались библиотеки. Нужен доступ к Hugging Face для загрузки Qwen/Qwen3.5-0.8B.

```bash
python -m pip install -r requirements.txt
mkdir -p data
for split in train dev test_inputs; do
  curl -fsSL "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/mipt_26f/homeworks/hw04_dpo_grpo/data/$split.jsonl" -o "data/$split.jsonl"
done
```

Базовая модель, сбор пар, DPO и абляция по β на тех же парах:

```bash
python evaluate.py base
python train.py pairs
python train.py dpo
python evaluate.py dpo
python train.py dpo_beta
python evaluate.py dpo_beta
```

GRPO и сравнение на dev:

```bash
python train.py grpo
python evaluate.py grpo
for name in dpo dpo_beta grpo; do
  python score.py --pred "dev_answers_$name.jsonl" --ref data/dev.jsonl --base dev_answers_base.jsonl
done
```

Тестовые ответы:

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

Вместо локальных папок адаптеров можно указать идентификатор на Hugging Face Hub. При смене сеанса сохраняйте пары `pairs.jsonl`, каталоги `dpo/`, `dpo_beta/`, `grpo/`, файлы статистики этапов `*.json`, ответы, `experiments.csv` и `reward_curve.png`. Для повторной оценки восстановите их в корне проекта. Данные и веса модели в Git не добавляйте.


При выполнении работы использовался Codex для помощи в реализации кода и оформлении отчёта. Эксперименты с базовой моделью и DPO проводились в Google Colab на GPU Tesla T4
