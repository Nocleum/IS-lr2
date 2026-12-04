# ЛР2. Базовый RAG: поиск свидетельств для проверки научных утверждений

## 1. Вопрос и прогноз
Главный вопрос: помогает ли поиск по SciFact проверять утверждения и на каком этапе теряется информация?
Прогноз до опытов: см. `forecast.md`; commit прогноза: ...

## 2. Данные и индекс
SciFact official release SHA-256: ...
Размеры: corpus=5183; claims_dev=300; dev=90 (30/class); holdout=210 (не использовался, зарезервирован для ЛР3).
Исключено claims с mixed labels: ...
Encoder/revision: ...; dimension: ...; max length: ...; normalization: ...; query prefix: ...
Обрезано аннотаций: ... из 5183 (...%). Вектора: ...; SHA-256: ...

## 3. Эксперимент 1 — без поиска, с поиском и Oracle
| Mode | N | Accuracy | Recall SUPPORT | Recall CONTRADICT | Recall NOINFO | Correct citation / 60 |
|---|---:|---:|---:|---:|---:|---:|
| LLM-only | 90 | | | | | — |
| RAG k=3 | 90 | | | | | |
| Oracle | 60 | | | — | — | |

LLM-only → RAG k=3: исправлено ...; испорчено ...; оба верны ...; оба неверны ...
Oracle сравнивается только с LLM-only/RAG k=3 на одних и тех же 60 SUPPORT/CONTRADICT утверждениях.

## 4. Эксперимент 2 — влияние k
| k | Hit@k | Recall@k | MRR@k | rationale передано | avg transmitted docs | avg prompt tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | | | | | | |
| 3 | | | | | | |
| 5 | | | | | | |

RAG k=3 → k=1: исправлено ...; испорчено ...
RAG k=3 → k=5: исправлено ...; испорчено ...
Объяснение разницы между найденным и переданным: ...

## 5. Четыре диагностических случая
См. `reports/generated/error_cases.md`. Для каждого указаны claim и gold label, выдача с score, переданные предложения, сырой ответ и этап потери информации. Если случая не встретилось, это прямо отмечено.

## 6. Вывод
Что изменил retrieval, где основное узкое место, насколько Oracle превосходит RAG и почему. Accuracy не обязана вырасти — вывод должен соответствовать сохранённым JSONL/CSV.

## 7. Кодогенерация и проверки
Какие части подготовлены с помощью ChatGPT: ...
Как проверены: unit-тесты Hit/Recall/RR, полноты rationale, отказа на неправильной ссылке/extra field/unknown label, split integrity, hashes, tokenizer-budget.
