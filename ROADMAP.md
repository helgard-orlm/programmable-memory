# Programmable Memory — Roadmap

## Что это
База данных внутри весов языковой модели.
Записываем факты напрямую в матрицы — без обучения, без данных, без GPU часов.

---

## Уровень 1: Lookup Table (ГОТОВО ✓)

**Что умеем:** промпт → один токен ответа.

```
"How many cups?" → "3"     (95.8% точность)
"cup color?" → "red"        (93.7%)
8/8 контролей чистые, PPL +7%
```

**Метод:** v11 bypass — Fisher LDA ключ в old dims, FFN нейроны в последнем слое.
**Скрипты:** rome_v11_bypass_attention.py

**Ограничения:**
- Один промпт = один факт (вариации ограничены общими токенами)
- Один токен ответа
- ~240 фактов макс (5 слоёв × 48 нейронов)

---

## Уровень 2: Generalization через Attention (ГОТОВО ✓)

**Что умеем:** факт работает на вариациях формулировок.

```
"France's capital is" → Paris 77.7% (unseen prompt!)
"What color is grass?" → green 89.9%
"A cat is classified as a" → mammal 75.5%
```

**Метод:** v13 analytical attention — rare token tagging + Q/K/V new dims.
**Скрипты:** rome_v13_analytical.py

**Честные ограничения:**
- Обобщение работает ТОЛЬКО через общие редкие токены
- PPL растёт (+711% на distilgpt2, +1.4% на Medium)
- Bypass FFN = 70-90% сигнала, attention = 2-27%

---

## Уровень 3: Multi-Fact + Cross-Reference (ГОТОВО ✓)

**Что умеем:** несколько связанных фактов, предвычисленные ответы.

```
cups=3, plates=2, total=5 (precomputed), color=red
5/5 exact, 6/6 controls, PPL +1.4%
```

**Метод:** v14-v15 unified insertion (bypass + attention), head shuffling.
**Скрипты:** rome_v14_kitchen.py, rome_v15_medium_kitchen.py

**Что НЕ является reasoning:**
- "3+2=5" — предвычислено и записано как отдельный факт
- "all red → one red" — совпадение тегов, не логический вывод
- Cross-refs = pattern matching через shared tokens

---

## Уровень 3.5: Spring Analysis (ГОТОВО ✓)

**Что умеем:** анализ структуры вставленных знаний.

```
15 фактов в 3 доменах → cosine clustering ratio 2.33x
cat↔dog sim=1.0, France↔Germany sim=1.0
PCA: 78% variance в 2 компонентах
```

**Честное ограничение:**
- Кластеризация = артефакт sequential fact_idx, НЕ emergent self-organization

**Метод:** v17 spring analysis, deep analysis v17b.
**Скрипты:** rome_v17_associative_springs.py, rome_v17_deep_analysis.py

---

## Уровень 4: Настоящее Reasoning (ГОТОВО ✓) 🟢

**Достигнуто:**
- v26: 13/13 two-hop + 11/11 isolation (Old→New→Old relay, entity-specific controls)
- v27: 6/6 novel entity inheritance (zorb→mammal→warm/fur, abstract categories WORK)
- v28: 3-hop proven (cat→mammal→vertebrate→blood 50%), needs priority tuning
- Conflict: direct bypass facts get overridden by strong relay — need priority hierarchy

**Архитектура (v26):**
  L17 FFN: entity→category (Old→New, Fisher LDA)
  L19 FFN: category→superclass (New→New) OR category→property (New→New)
  L21-22 FFN: concept→output (New→Old, target word direction)
  L23 FFN: bypass facts (Old→Old, proven)
  Head shuffling: 12/256 new dims per head with rotation across all 20 heads

**Открытые вопросы:**

```
ФАКТЫ: cups=3, plates=2
ВОПРОС: "How many items total?" → модель СЧИТАЕТ 3+2=5
НЕ ПОДХОДИТ: записать total=5 как ещё один факт
```

### Что нужно:
1. **Найти arithmetic circuit** внутри GPT-2 Medium
   - Какие нейроны/головы активируются при "3 + 2 ="?
   - Модель уже даёт "5" с 8.8% — значит схема ЕСТЬ, но слабая
   - Задача: локализовать и усилить

2. **Записать факты как ВХОДЫ для схемы, не как выходы**
   - Сейчас: записываем ответ "5" напрямую
   - Нужно: записать "cups=3" и "plates=2" так чтобы arithmetic circuit сама сложила
   - Это принципиально другая задача

3. **Тест на unseen combinations**
   - Записать: cups=3, plates=2, spoons=4
   - Спросить: "cups + spoons = ?" → модель должна дать 7 (НЕ записано!)
   - Если работает = настоящее reasoning

### Подходы к экспериментам:

**A. Circuit Discovery (mechanistic interpretability)**
- Прогнать "3 + 2 =" через модель, записать активации каждого нейрона
- Сравнить с "3 + 3 =" — найти нейроны которые реагируют на СУММУ
- Литература: Neel Nanda "A Mathematical Framework for Transformer Circuits"

**B. Fact-as-Input injection**
- Вместо bypass в последнем FFN → записать в EMBEDDING
- "cups" embedding += direction("3") * strength
- Когда модель видит "cups + plates", оба несут числа в embedding
- Arithmetic circuit (если существует) складывает их

**C. Activation patching**
- Запустить "3 + 2 =" → поймать hidden state где модель "знает" что ответ 5
- Запустить "cups + plates =" → подменить hidden state в том же слое
- Если ответ меняется на 5 = circuit найден, можно усилить

**D. Probe training**
- Маленький classifier на hidden states: предсказывает "сумму" из контекста
- Если probe работает = информация УЖЕ есть, нужно только усилить readout

### Метрики успеха:
- Unseen arithmetic: "cups + spoons = ?" → 7 (НИКОГДА не видела эту комбинацию)
- Generalized: "If I add 3 and 4, I get" → 7
- NOT counted: любой предвычисленный ответ

---

## Уровень 5: Self-Updating Memory (МЕЧТА)

**Цель:** модель сама обновляет свою базу.

```
USER: "I bought 2 more cups yesterday"
MODEL: *обновляет cups.count: 3→5*
MODEL: "Got it, you now have 5 cups total"
```

**Зависимости:** Уровень 4 (reasoning) + парсер UPDATE команд.

---

## Продуктовые направления (параллельно)

### A. Programmable Memory как инструмент
- CLI: `insert_fact "The CEO is John" --model gpt2-medium`
- API: REST endpoint для вставки/удаления фактов
- Уже работает на Уровне 1-3, не требует reasoning

### B. Spring-guided insertion
- Использовать spring analysis для выбора ОПТИМАЛЬНОГО слоя/нейронов
- Сейчас: фиксированный bypass_layer=23, attn_layer=22
- Идея: spring покажет где факт "ляжет" естественнее

### C. Масштабирование
- 50-100 фактов → найти предел интерференции
- 1000 фактов → нужна другая архитектура (MoE?)
- Bigger models (GPT-2 Large 774M, Llama 1B)

---

## Технический стек

```
Текущий:
  GPT-2 Medium (345M) → 1024→1280 dims, 20 heads × 64 dim/head
  PyTorch + transformers на Parrot (N100 CPU)
  ~47 секунд на 5 фактов, ~68с на 10 фактов

Кеши (~/projects/spring-embed/zeropad/):
  expanded_gpt2medium.pt (2.4GB) — чистая expanded модель
  medium_kitchen_5facts.pt (2.1GB) — 5 кухонных фактов
  medium_reasoning.pt (2.1GB) — 10 фактов (kitchen + arithmetic)
  medium_3domains_15facts.pt (2.1GB) — 3 домена, 15 фактов
  expanded_distilgpt2.pt (655MB) — distilgpt2 expanded

Скрипты (v11-v17):
  rome_v11_bypass_attention.py — bypass FFN (distilgpt2)
  rome_v13_analytical.py — analytical attention (distilgpt2)
  rome_v14_kitchen.py — multi-fact kitchen (distilgpt2)
  rome_v15_medium_kitchen.py — kitchen на Medium + head shuffling
  rome_v16_reasoning.py — arithmetic + kitchen chaining
  rome_v17_associative_springs.py — 3 domains + spring analysis
  rome_v17_deep_analysis.py — 6-section deep analysis
  build_medium_cache.py — создание кеша Medium
```

---

## Ключевые уроки

1. **Аналитический подход > gradient descent** для surgical edits
2. **Dead gradient:** zero-init dims = no signal. Проверять путь ПЕРЕД обучением
3. **head_dim preservation:** при расширении n_embd менять n_head чтобы head_dim остался
4. **Rare token tagging:** тегировать только уникальные токены, не common words
5. **Bypass FFN = главный механизм** (70-90%), attention = бонус для обобщения
6. **Честность:** "reasoning" через shared tags ≠ настоящее reasoning
