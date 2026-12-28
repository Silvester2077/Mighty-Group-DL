# Part 3 · Подготовка Алихана к защите

## Короткий ответ на английском

I integrated two frozen detectors through the existing CSV tool. The URL CNN reads characters and the GRU reads ordered event IDs. I checked the checkpoints and validation thresholds against the original runs. I compared every output with the saved reference for ten URL controls and twenty randomly sampled test blocks. All thirty decisions matched. These small files test the software. My forecasts come from the full held-out populations.

At the original class mix I expect about 4,228 alerts per 10,000 URLs and 299 alerts per 10,000 HDFS blocks. The URL estimate depends heavily on phishing prevalence. At one percent prevalence, assuming stable recall and false-positive rate, I expect about 103 alerts including about three false alarms. The GRU also raises more false alarms on unfamiliar traces. I recommend a monitored pilot before automated intervention.

## Порядок демонстрации

1. Распакуй приватный комплект. Установи окружение по PART3.md заранее. Открой ноутбук и проверь A16 и A17. Подготовь три CSV HDFS локально, если преподаватель попросит выбрать блоки из полного test.
2. Для пяти URL преподавателя используй файл с колонкой url. Не открывай ссылки. Для трёх случайных блоков запусти live_blocks.py или возьми файл преподавателя. Команды приведены в PART3.md. Для демонстрации нельзя ограничиваться двадцатью ранее выбранными блоками.
3. Объясняй каждую строку отдельно. Покажи исходный текст, score, нужный порог и результат сравнения. Для CNN порог 0.17199677228927612, для GRU 0.9079739451408386. Для блоков объясняй последовательность событий с помощью HDFS.log_templates.csv. Срабатывание означает решение модели, а не доказанную атаку.
4. Для изменения одного элемента контрольной строки сначала сформулируй гипотезу, затем сравни два score и два alert. Если изменённый символ за пределами первых 75 символов, модель его не видит. Не подбирай новый порог.
5. Сопоставь наблюдения с прогнозом. Для пяти URL и трёх блоков без меток нельзя оценить PR-AUC. Даже с метками такая выборка не характеризует весь поток.

## What might the instructor ask?

**Why is score different from alert?** The sigmoid maps a logit to a score between zero and one. A score at or above the model’s validation threshold produces an alert. Weighted training does not guarantee calibrated probabilities.

**Why did the URL controls produce ten alerts?** These are deliberately chosen synthetic controls. All five assigned negatives triggered alerts, and none of the five assigned positives escaped detection. They do not establish true error rates or successful evasions.

**Why no alerts on the 20 blocks?** The fixed draw happened to contain only normal, previously seen traces. We retained the sample. The full test included 659 anomalies and 13 false alarms, giving 672 alerts in 22,500 blocks.

**How do you obtain each forecast?** AP comes from ranked continuous test scores. At the same class mix, multiply (TP + FP) / N by 10,000. For false alarms multiply FP / N by 10,000. FPR divides only by normal inputs. One URL per email is an explicit assumption.

**Why might deployment differ?** Domain separation does not prevent formatting or class-prior changes. Repeated HDFS traces dominate test, but a new software version may introduce many unfamiliar sequences. Eleven of the GRU’s thirteen false alerts were on only 850 unseen traces.

**How can you change the analysis live?** In a new notebook cell use project from src.forecast and change the assumed phishing fraction, keeping recall and FPR fixed. Explain why the alert volume changes and why the old AP cannot simply be carried over. Keep the original forecasts intact.

## Что относится к Part 3

Исходный predict.py появился до этой части. Вклад этапа состоит в интеграции и проверке моделей, выборе воспроизводимой выборки, проверке CSV, автоматических тестах, расчёте сценариев, графике, записке CISO и доказательствах. Указывай фактическое авторство исходных модулей и выполненных проверок.
