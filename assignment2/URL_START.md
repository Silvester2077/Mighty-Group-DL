# Assignment 2 • URL data handoff

**Работаете над CNN?** Перейдите в папку `assignment2` из ветки `dlc-assignment-2`. Для ссылок уже есть единое разбиение. Владелец HDFS может начинать независимо от него.

## Запуск из assignment2

В отдельном окружении Python 3.13 выполните команды. Если среда уже настроена, начните со второй команды.

```bash
python -m pip install -r requirements-url.txt
python -m src.url_data --download --verify
```

Скрипт скачивает только [официальный ZIP UCI 967](https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip) и проверяет SHA-256 CSV. Если UCI недоступен из Python, распакуйте файл `PhiUSIIL_Phishing_URL_Dataset.csv` в `data/phiusiil/` вручную и запустите команду без `--download`. Не пересохраняйте CSV в Excel. Ссылки из таблицы обрабатываются только как строки.

| Split | Rows | Domains | Phishing (1) | Legitimate (0) |
| --- | ---: | ---: | ---: | ---: |
| train | 165452 | 154060 | 71026 | 94426 |
| val | 35380 | 33013 | 15094 | 20286 |
| test | 34963 | 33013 | 14825 | 20138 |

Все три пересечения доменов равны нулю. Пропорции относятся к доменам. [Манифест](artifacts/url_split.json) содержит код разбиения каждой из 235795 строк в исходном порядке и контрольные суммы. Модуль сначала сверяет CSV, затем применяет зафиксированные индексы. Флаг `--verify` независимо повторяет GroupShuffleSplit с seed 42.

## В ноутбуке CNN

```python
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "artifacts/url_split.json").is_file())
sys.path.insert(0, str(ROOT))
from src.url_data import load_url_splits
splits = load_url_splits(ROOT / "data" / "phiusiil")
train, val, test = (splits[k] for k in ("train", "val", "test"))
print(train.shape, val.shape, test.shape)
```

Колонки — `row_id, URL, Domain, y`. Метка уже инвертирована. Словарь и L выбирайте по train. Финальная оценка обеих URL-моделей на test выполняется один раз участником 2 после выбора обоих порогов на val. Не публикуйте реальные URL, сырые данные, содержимое case pack и модели в Git.

**Источник** — [A. Prasad & S. Chandra, UCI 967 (2024)](https://archive.ics.uci.edu/dataset/967/phiusil%2Bphishing%2Burl%2Bdataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Выбраны три столбца, изменено кодирование класса, добавлены индексы и группы разбиения. Код подготовки и описание созданы с помощью ChatGPT/Codex. Укажите это в Appendix B.

**Role 1 completed analysis:** [executed notebook, class comparison, proof screenshots and report](ROLE1_COMPLETE.md).
