# ЛР2 — базовый RAG для SciFact

Проект реализует пайплайн лабораторной работы 2 по приложенному ТЗ: фиксированное разбиение SciFact, плотный поиск по 5183 аннотациям, контекст в бюджете 2048 входных токенов, structured JSON response, режимы LLM-only / RAG / Oracle, метрики поиска и ответов, диагностику четырёх этапов потери свидетельства, MLflow и генерацию отчёта.

**Эксперименты с LLM не запускались.** Архив содержит код и проверки; вызовы модели (240 + 180) выполняются тобой на сервере из ЛР1. Подготовка данных и индекса также выполняется локально командами ниже.

## Профиль, согласованный с предыдущей работой

- LLM endpoint: `http://127.0.0.1:8000/v1` (сервер vLLM из ЛР1).
- LLM: `Qwen/Qwen3-4B-Instruct-2507`, temperature=0, max output=128.
- В LR1 у тебя выбран `max_model_len=27500`; для ЛР2 запросы значительно короче: контекст промпта ограничен 2048 токенами, генерация — до 128.
- Dense encoder: `BAAI/bge-small-en-v1.5`, sentence-transformers, CPU, normalized embeddings, 384 dimensions, max sequence length 512.
- SciFact corpus: 5183 abstracts. Векторы занимают около 7.6 MB (float32); поиск — умножение матрицы на вектор запроса.

Для `bge-small-en-v1.5` в запрос добавляется инструкция `Represent this sentence for searching relevant passages: `; документы кодируются без префикса. Карточка модели описывает размерность 384, предел 512 и настройку query instruction: https://huggingface.co/BAAI/bge-small-en-v1.5.

## Совместимость с твоей средой Arch Linux / Python 3.14

Отдельное окружение не требуется. Работай из общего активного ML-окружения (`.lvenv` в твоём случае). В проектном `requirements.txt` намеренно нет отдельной установки PyTorch/CUDA — не заменяй свою рабочую CUDA-сборку PyTorch ради sentence-transformers.

Проверь среду:

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Установи недостающие зависимости в то же окружение:

```bash
python -m pip install -r requirements.txt
# После установки зафиксируй фактические версии всего окружения:
python -m pip freeze > requirements-lock.txt
```

`sentence-transformers` в LR2 явно работает на CPU (`retrieval.device: cpu`), чтобы не конкурировать с vLLM за VRAM. Установленный PyTorch используется, но GPU для энкодера не выбирается.

## Быстрый старт

### 1. Данные и фиксированное разбиение

```bash
python prepare_data.py
```

Скрипт скачивает официальный архив SciFact из URL приложения к ТЗ, проверяет SHA-256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`, извлекает только `corpus.jsonl`, `claims_train.jsonl`, `claims_dev.jsonl` и пропускает macOS `._*` файлы.

Создаются:

- `data/manifest.json` — источник, хеш архива, хеши извлечённых файлов, количество записей, сами списки `dev_ids` и `holdout_ids` и распределения классов;
- `data/splits.json` — dev и holdout ID;
- `data/claims_dev_labeled.jsonl` — оценочная копия claims с `gold_label`.

Разметка: пустой evidence → NOINFO; единственная метка evidence → SUPPORT/CONTRADICT; смешанные метки → исключение с причиной. ID внутри каждого класса сортируются по SHA-256 строки `scifact:<id>`, первые 30 идут в dev. Проверяются точные размеры: dev=90 (30/class), holdout=210 (82 NOINFO, 94 SUPPORT, 34 CONTRADICT). Holdout не используется в ЛР2 — он зарезервирован для ЛР3.

Архив зафиксирован хешем, указанным в ТЗ. Если upstream `latest` изменился и контрольная сумма не совпадает, загрузка останавливается. Не обходи это молча; `--allow-hash-mismatch` существует только для осознанной диагностики и требует записать отклонение.

### 2. Построение dense index на CPU

```bash
python build_index.py
```

Создаётся:

- `index/vectors.npy` — матрица embeddings;
- `index/doc_map.jsonl` — row → doc_id;
- `index/documents.jsonl` — doc_id, title, исходные предложения abstract;
- `index/rankings.jsonl` — top-5 только для 90 dev claims с cosine scores (210 holdout claims не запрашиваются и остаются для ЛР3);
- `index/passport.json` и `index/manifest.json` — revision, размерность, max length, нормализация, query prefix, доля обрезанных аннотаций и SHA-256 файлов.

В `data/manifest.json` автоматически дописываются паспорт индекса и его хеши. Длинные аннотации обрезаются только при расчёте embedding; исходные предложения остаются полными для передачи LLM.

### 3. Проверки реализации и endpoint

```bash
pytest -q
python check_pipeline.py
python check_encoder.py
python check_endpoint.py
```

`check_endpoint.py` проверяет `/v1/models`, не вызывает генерацию. Первый реальный warm-up выполняется runner-ом на одном claim из `claims_train.jsonl`; warm-up сохраняется в `runs/<run_id>/warmup.json` и не входит в число экспериментальных вызовов.

### 4. Git

Официальные запуски требуют чистого Git working tree. `--allow-dirty` оставлен только для отладки и такие запуски нельзя включать в итоговый отчёт.

### 5. Эксперимент 1 — LLM-only, RAG k=3 и Oracle

```bash
python run_experiment.py --experiment exp1
```

Выполняются 240 оценочных вызовов:

- LLM-only — все 90 dev claims;
- RAG с k=3 — те же 90 claims;
- Oracle — 60 claims SUPPORT/CONTRADICT, только одно эталонное обоснование вместо поиска.

Oracle — диагностический верхний ориентир, не самостоятельная система. Сравнение Oracle с двумя режимами делается на тех же положительных 60 claims, а не с общей accuracy на 90.

### 6. Эксперимент 2 — сколько документов передавать

Запускай после завершения эксперимента 1:

```bash
python run_experiment.py --experiment exp2
```

Ещё 180 вызовов: RAG k=1 и RAG k=5 на тех же 90 claims. Скрипт сопоставляет их попарно с RAG k=3 из эксперимента 1. Для Q+ (60 SUPPORT/CONTRADICT) считает Hit@k, Recall@k, MRR@k, долю полностью переданного rationale, среднее число фактически переданных документов и prompt tokens.

### Возобновление после прерывания

Каждый результат дописывается и fsync-ится в `runs/<run_id>/results.jsonl` сразу после ответа/ошибки.

```bash
python run_experiment.py --experiment exp1 --resume <run_id>
# либо
python run_experiment.py --experiment exp2 --resume <run_id>
```

Выполненные запросы не повторяются; API failures можно повторить. Каждая попытка остаётся в JSONL, при расчёте метрик используется последняя попытка соответствующего (claim_id, mode, k).


## Как устроен бюджет контекста

Счётчик загружает tokenizer модели из `llm.tokenizer` и считает полный список `messages` через её chat template (`apply_chat_template`, включая generation prompt). Лимит 2048 применяется уже к системе-инструкции, claim, заголовкам документов и предложениям вместе.

Документы рассматриваются в порядке rank. Полный документ добавляется, если помещается. Если следующий документ целиком не помещается, добавляется столько его предложений, сколько помещается, затем сборка останавливается. `results.jsonl` сохраняет отдельно найденные документы, реально переданные документы/номера предложений и prompt. Эти три списка нужны для диагностики, где потерялось свидетельство.

Если chat template отсутствует, используется локальный tokenizer по сериализованным сообщениям и бюджет уменьшается на 10%. Если tokenizer вообще недоступен, используется консервативная оценка по символам с тем же запасом; фактический `usage.prompt_tokens` от сервера сохраняется для контроля расхождения. Режим счётчика и ошибки загрузки сохраняются в metadata. Если usage отличается от локального счётчика, в результате выставляется `prompt_token_mismatch`; если сервер сообщает больше 2048 токенов — `prompt_token_budget_violation`.

## JSON Schema и проверка ссылок

В `response_schema.json` находится схема из приложения к ТЗ: только `label`, `doc_id`, `sentences`; метки SUPPORT/CONTRADICT/NOINFO; `additionalProperties=false`. Runner передаёт `response_format` с `json_schema` в OpenAI-compatible Chat Completions. Текущий vLLM описывает structured outputs через `response_format` для Chat API: https://docs.vllm.ai/en/latest/features/structured_outputs/.

Схема проверяет форму и enum, но дополнительная проверка проекта валидирует:

- NOINFO → `doc_id=null`, `sentences=[]`;
- в LLM-only положительный ответ не должен выдумывать источник;
- SUPPORT/CONTRADICT в RAG/Oracle должны ссылаться на переданный doc_id;
- все номера предложений должны быть неотрицательными и реально переданными.

Неправильный JSON/ответ или API error остаётся в знаменателе Accuracy как неверный ответ. Доля правильных ссылок считается отдельно для 60 SUPPORT/CONTRADICT claims.

## Артефакты и отчёт

```bash
python make_report.py
```

Создаёт `reports/generated/`:

- `classification_summary.csv`;
- `paired_transitions.json`;
- `oracle_positive_60.json`;
- `retrieval_context_by_k.csv` и `retrieval_by_k.png`;
- `error_cases.md` — четыре диагностические категории;
- `report.md` — сводный черновик.

```bash
python budget_sensitivity.py --budget 1024 --k 3
```

Скрипт пересобирает RAG-контекст на тех же 60 Q+ утверждениях и считает долю полностью переданного rationale.

Собрать воспроизводимый пакет артефактов (матрица embeddings, соответствие doc_id, rankings, манифесты, runs и MLflow) можно так:

```bash
python package_artifacts.py
```

Архив `lr2_artifacts.zip` создаётся только из реально существующих артефактов и не включает исходные веса LLM/encoder или весь исходный SciFact архив.

## Ключевые формулы

Для Q+ claims, то есть SUPPORT и CONTRADICT:

- Hit@k = 1, если хотя бы один релевантный doc_id находится в первых k;
- Recall@k = число найденных релевантных doc_id / число всех релевантных doc_id;
- RR@k = обратный ранг первого релевантного документа (0, если его нет в первых k); среднее RR — MRR@k;
- rationale передано, если хотя бы один полный gold rationale sentence-index list для соответствующего документа целиком входит в переданные индексы.

Для всех 90 claims Accuracy — доля корректных меток; recall приводится отдельно по трём классам. Для положительных claims правильная ссылка требует одновременно верной метки, того же gold doc_id и полного gold rationale для него.

## Дерево проекта

```text
configs/lr2.yaml
endpoint.yaml
response_schema.json
prompts/{system,llm_only_user,rag_user,oracle_user}.txt
prepare_data.py
build_index.py
run_experiment.py
make_report.py
budget_sensitivity.py
package_artifacts.py
src/lr2/{data,index,prompts,metrics,runner,config,utils}.py
data/                 # готовится из официального SciFact release
index/                 # dense embeddings, doc mapping, top-5 rankings
runs/<run_id>/         # append-only результаты вызовов
reports/               # прогноз, шаблон и автоматически созданная сводка
```
