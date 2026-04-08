# Cross-Dim Attention Roadmap

## Статус: v35f reverse-engineered attention — FIRST distant entity results (2/6)

### Breakthrough: v35f
- K=LDA key (entity detector from old dims), Q=LDA key, V=entity sig, O→tag
- o_scale=1.0: adj 3/4, distant 2/6, pronoun 2/3, PPL(ent)=109
- Head 7 @ L15 = natural "entity tracker" (53% attention to cat even very distant)
- New heads 16-19 were dead (uniform 1/N) — reverse engineering fills Q,K,V,O analytically

## ══════ Level 1: Multi-Position Tests ══════
Проверить что cross-dim реально переносит теги между позициями.

- [ ] Тест: "The cat chased a ball. The animal has" (entity далеко от ответа)
- [ ] Тест: "A cat and a dog both have" (два тега, разные позиции)
- [ ] Тест: "Cats are mammals. Dogs are mammals. Both have" (контекст из двух предложений)
- [ ] Сравнить crossdim vs shuffle vs none на этих тестах
- [ ] Если crossdim выигрывает → подтверждение что механизм нужен

## ══════ Level 2: Tuning ══════
Оптимизация параметров cross-dim attention.

- [ ] alpha sweep: 1.0, 3.0, 5.0, 10.0 (сила K/V identity)
- [ ] gamma sweep: 0.5, 1.5, 3.0 (сила Q)
- [ ] proj_scale sweep: 0.01, 0.05, 0.1, 0.25 (dampening)
- [ ] Layers sweep: только [19,20] vs [18,19,20,21] vs [20,21]
- [ ] Найти sweet spot: максимум two-hop при PPL < 30

## ══════ Level 3: Neighbor Sharing (helgard's idea) ══════
Каждая голова берёт 16-20% dims соседней.

- [ ] Реализовать: голова N видит dims головы N-1 и N+1 (circular)
- [ ] Сравнить с round-robin shuffle и cross-dim
- [ ] Гибрид: neighbor sharing + cross-dim на новых головах

## ══════ Level 4: Dim Shuffle (helgard's idea) ══════
Случайная перестановка dims перед каждым слоем.

- [ ] Фиксированная permutation per layer (детерминистичная)
- [ ] Сравнить с cross-dim: что лучше распространяет теги?
- [ ] Анализ: shuffle может помочь OLD головам видеть new dims

## ══════ Level 5: Integration ══════
Интеграция в teacher.py и paper.

- [ ] Добавить cross-dim attention как Phase 4b в teacher.py
- [ ] Multi-position тесты в teacher exam
- [ ] Обновить paper секцию Architecture
- [ ] Benchmark: 20 entities + multi-position prompts

## ══════ Ключевые числа ══════

| Config | Direct | Two-hop | Isolation | PPL(ent) | PPL(neut) |
|--------|--------|---------|-----------|----------|-----------|
| none | 9/10 | 8/8 | 16/16 | 28.6 | 16.9 |
| shuffle | 9/10 | 8/8 | 16/16 | 29.1 | 16.9 |
| crossdim selective | 9/10 | 8/8 | 16/16 | 28.7 | 16.9 |

## ══════ Архитектура v35 ══════

```
Heads 0-15:  original GPT-2 Medium attention (untouched)
Heads 16-19: cross-dim attention
  Q: W_Q[new_dims → head] = gamma (selective: only tagged positions query)
  K: W_K[new_dims → head] = alpha * I (tagged → non-zero K)
  V: W_V[new_dims → head] = alpha * I (copy tags)
  O: W_O[head → new_dims] = proj_scale * I (dampened, 0.0125)

Layers: 18, 19, 20, 21
Parameters: alpha=3.0, gamma=1.5, proj_scale=0.05/num_layers
```

## ══════ Level 6: MoE via Zeropad (helgard's idea) ══════
"Дефрагментация" — перенос знаний из old dims в new dims, организованных по экспертам.

- [ ] Найти знания в old dims (Fisher LDA / probing)
- [ ] Организовать new dims по доменам: [1024-1087]=physics, [1088-1151]=grammar, etc.
- [ ] Router: детектировать домен промпта → активировать нужного эксперта
- [ ] Перенос: копировать/проецировать relevant weights из old→new
- [ ] Benchmark: MoE-zeropad vs monolithic zeropad

## ══════ Открытые вопросы ══════

1. Нужен ли cross-dim если Fisher LDA relay уже работает на last position?
   → Level 1 тесты покажут
2. Feedback loop: proj_scale=0.0125 достаточно мал? Или нужен explicit gate?
3. Можно ли комбинировать все три подхода (crossdim + neighbor + shuffle)?
4. MLN valve (обратный клапан) — пригодится ли для других задач?
