# Programmable Memory — Roadmap v36

## Статус: v35k proof-of-concept РАБОТАЕТ (15/16 tests, distant 5/6)

### Доказано на GPT-2 Medium (345M):
- Zeropad expansion (1024→1280 dims)
- Head 7 @ L15 = natural entity tracker (53% attention even very distant)
- c_proj zero-fill: head writes concept tags to new dims analytically
- Output relay MLP converts tags to predictions
- No training, no hooks, pure weight modification

### Открытые проблемы:
- PPL(entity)=137 (erase_scale=-0.5 костыль)
- Только 1 entity-tracking head (h7) — вся нагрузка на ней
- 4 entities — не масштабировано
- GPT-2 Medium может быть слишком маленькой для реального использования

---

## Phase 1: Выбор модели (СЛЕДУЮЩИЙ ШАГ)

### Требования:
- Достаточно умная для нормального общения (не шаблонные ответы)
- Помещается в 16GB RAM (Parrot N100)
- Поддержка zeropad (стандартная transformer архитектура)
- Желательно: больше entity-tracking голов чем GPT-2 Medium

### Кандидаты:
| Модель | Размер | Головы | Слои | Dims | RAM (fp32) | RAM (fp16) |
|--------|--------|--------|------|------|------------|------------|
| GPT-2 Medium | 345M | 16 | 24 | 1024 | 1.4GB | 0.7GB |
| GPT-2 Large | 774M | 20 | 36 | 1280 | 3.1GB | 1.5GB |
| GPT-2 XL | 1.5B | 25 | 48 | 1600 | 6.0GB | 3.0GB |
| Pythia-1.4B | 1.4B | 16 | 24 | 2048 | 5.6GB | 2.8GB |
| TinyLlama-1.1B | 1.1B | 32 | 22 | 2048 | 4.4GB | 2.2GB |
| Llama-3.2-1B | 1.2B | 32 | 16 | 2048 | 4.8GB | 2.4GB |
| Gemma-2-2B | 2.6B | 8 | 26 | 2304 | 10.4GB | 5.2GB |

### План:
- [ ] Attention diagnostic на 3-4 моделях (entity-tracking heads)
- [ ] Выбрать модель с максимумом entity trackers
- [ ] Проверить: zeropad expansion работает (MLN, head_dim сохранён)
- [ ] Базовый тест: v35k pipeline на новой модели

---

## Phase 2: Убрать костыли

### PPL fix (erase_scale):
- [ ] Исследовать ПОЧЕМУ тег в new dims ломает PPL
  - Гипотеза A: output relay стреляет на КАЖДОЙ позиции после entity
  - Гипотеза B: MLN mean leak усиливается с большим тегом
  - Гипотеза C: c_attn новые строки = 0, attention не учитывает тег
- [ ] Сделать output relay позиционно-зависимым (стреляет только на "has"/"can"/"is")
- [ ] Альтернатива: заполнить c_attn new rows → attention ВИДИТ тег → корректирует себя

### Заполнить ВСЕ нулевые блоки:
- [ ] c_attn rows 1024+ (new dims → Q,K,V) — attention начнёт видеть теги
- [ ] c_proj cols 1024+ на НЕСКОЛЬКИХ слоях (не только L15)
- [ ] MLP c_fc rows 1024+ — MLP начнёт обрабатывать теги
- [ ] MLP c_proj cols 1024+ — MLP будет писать в new dims
- [ ] Pipeline: от результата назад, слой за слоём, аналитически

---

## Phase 3: Масштабирование

### Автоматическая загрузка знаний:
- [ ] NER pipeline: текст → entities + relationships (ollama/qwen)
- [ ] Batch entity profiling: 100+ entities за один прогон  
- [ ] Автоматический LDA key computation
- [ ] Автоматический c_proj fill
- [ ] Тестирование + rollback при конфликтах

### Ёмкость:
- [ ] Измерить: сколько entities влезает в 1 head × 1 layer
- [ ] Измерить: при каком количестве начинается деградация
- [ ] Оценить: сколько concept_dims нужно для N categories

### MoE-Defrag (helgard's idea):
- [ ] Организовать new dims по доменам (physics, grammar, biology)
- [ ] Router: определить домен промпта → активировать нужный блок
- [ ] Перенос знаний из old dims → организованные new dims

---

## Phase 4: Wiki Integration

### Цель: записать wiki (~107 страниц) в веса модели
- [ ] NER extraction из всех вики-страниц
- [ ] Knowledge graph: entities → categories → properties
- [ ] Batch injection pipeline
- [ ] Verification: тестовые вопросы по каждой странице
- [ ] A/B сравнение: RAG vs zeropad на одних и тех же вопросах

---

## Phase 5: Self-Learning Loop

### Цель: модель учится сама
```
Новый текст → Extract entities → Compute keys → Fill weights → Test → Keep/Rollback
```
- [ ] teacher.py v2: полный автоматический pipeline
- [ ] Incremental learning: добавлять знания без пересчёта всех
- [ ] Conflict detection: новое знание vs существующее
- [ ] Forgetting curve: редко используемые знания ослабевают

---

## Ключевые числа (reference)

| Метрика | v35 baseline | v35k best | Target |
|---------|-------------|-----------|--------|
| Adjacent | 4/4 | 4/4 | 4/4 |
| Distant | 0/6 | 5/6 | 6/6 |
| Pronoun | 1/3 | 3/3 | 3/3 |
| Control neg | 2/2 | 3/3 | 3/3 |
| PPL(entity) | 85 | 137 | <100 |
| PPL(neutral) | 21 | 24 | <25 |
| Entities | 4 | 4 | 100+ |
| Костыли | 0 | 1 (erase) | 0 |

---

## DeepSeek Engram параллели

| Engram | Наш подход |
|--------|-----------|
| Hash table (2M slots) | New dims (256 dims) |
| Bigram/trigram hash | Fisher LDA entity detection |
| Learned gate | erase_scale (костыль → убрать) |
| Inject at layer 2 | c_proj at L15 (head 7) |
| 75% experts + 25% memory | TBD: optimal ratio |
| RAM offload (100B params, 3% overhead) | All in weights (0% overhead) |
