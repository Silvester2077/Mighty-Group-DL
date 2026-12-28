# Part 2 · Подготовка к индивидуальной защите

## Короткий рассказ на английском

I classified HDFS blocks using the order of their log events. Each block was assigned to exactly one split. I kept repeated sequences because different blocks often follow the same workflow. To check generalization, I reported separate metrics on the 850 test blocks whose full event sequence never appeared in training.

My baseline counted event occurrences. The packed GRU also learned their order. I selected both thresholds by maximum validation F1 and froze them before testing. Both models detected all 659 anomalies on this split. The GRU reduced false alarms from 31 to 13, but 11 of those 13 came from previously unseen sequences. Shuffling events preserved counts and reduced GRU average precision from 0.985 to 0.068. That is strong evidence that the order matters.

## Что показать в ноутбуке

1. **A10.** Один пример — один блок. Из 575 061 блоков взяты 150 000 с сохранением доли аномалий. Сначала разделили блоки, потом построили словарь. В test 21 650 последовательностей встречались на train. Совпадение означает равенство всей цепочки в том же порядке, включая повторы.
2. **2.2.** Для E5 E22 E5 и E22 E5 E5 будут одинаковые счётчики. Это объясняет ограничение логистической регрессии. Значение BlockId не подаётся модели.
3. **A11.** Батч имеет форму [B, 277], после embedding — [B, 277, 16]. Упаковка использует истинную длину. У последнего hidden state форма [1, B, 64]. После выбора слоя и Linear получаем B логитов. Sigmoid даёт score. Порог выбран на validation. Взвешенная функция потерь не гарантирует калибровку score как вероятности инцидента.
4. **A12.** 101 926 нормальных блоков и 3 074 аномалии в train. Вес положительного примера около 33,16. Лучшая эпоха 8. Эпохи 9 и 10 не улучшили validation AP. После них восстановлены веса восьмой.
5. **A13.** FPR = FP / (TN + FP). У GRU это 13 / 21 841 для всех и 11 / 656 для unseen. Recall = 1 на конкретном тесте не гарантирует отсутствия будущих пропусков.
6. **A14.** PR-AUC здесь считается через average precision по непрерывным оценкам. F1 зависит от порога. В эксперименте перемешан порядок событий внутри каждого блока с seed 42. Счётчики до и после проверены на равенство.
7. **A15.** Сначала назови выборку и решение, затем событие и осторожную гипотезу. E20 — ошибка удаления, E7 — ошибка записи. В третьем блоке были три E4, но в конце обычная последовательность удаления. Это реальный пропуск на validation. На test FN = 0.

## Three likely questions

**Why keep repeated sequences?** Different blocks can legitimately produce identical traces. Removing them would change the workload distribution. Separate unseen metrics reveal how well the models handle unfamiliar traces.

**Does the GRU use order?** Yes. The same multiset of events produced a 0.9163 drop in average precision after shuffling. Random order can also create unrealistic traces, so this is a sensitivity test.

**What happens without packing?** Recurrent biases and state transitions can change the hidden state even with zero padding. The final state could depend on the number of padding steps.

## Live changes

Для демонстрации изменения L создай отдельную ячейку. Сравни количество обрезанных train-последовательностей при L = 28 и L = 277 с помощью `(tr.seq.map(len) > L).sum()`. Объясни, что короткий лимит экономит память, но может скрыть ошибку в конце. Не меняй сохранённые веса, пороги и test-кэш. При изменении hidden size потребуется новая модель и новое обучение, потому что размерности матриц изменятся.

Для демонстрации inference используй `score_events` и последовательность из validation. Поясни, что PAD = 0, UNK = 1, порог GRU хранится в thresholds_3.json. Для трёх случайных блоков на защите нужен полный локальный test и согласованный командный CLI.
