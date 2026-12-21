#!/usr/bin/env bash
# PromptStressLab. Self-contained readable source bundle, no package installation.
# bash PromptStressLab_RQ_A100.sh help
set -euo pipefail
umask 077
export ROOT="${ROOT:-/home/tahiti/PromptStressLab}"
export PY="${PY:-/home/tahiti/Forensics/.venv_forensics/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "Set PY to your existing Python executable. Missing: $PY" >&2
  exit 2
fi
if [[ ! -d "$ROOT" ]]; then
  echo "Set ROOT to your existing PromptStressLab directory. Missing: $ROOT" >&2
  exit 2
fi
dest="$ROOT/EXTENDED_V2/engine_fast_5883c18ac453"
"$PY" - "$0" "$dest" <<'PYTHON_EXTRACT'
from pathlib import Path
import hashlib,sys,os,tempfile
src,dest=map(Path,sys.argv[1:])
def check(x,msg):
    if not x: raise SystemExit(msg)
def sha(x):return hashlib.sha256(x).hexdigest()
payload=src.read_bytes().replace(b'\r\n',b'\n').split(b'\n@@SOURCE_START@@\n',1)[1].rsplit(b'PSL_SOURCE_END_815AA4',1)[0]
check(sha(payload)=='5883c18ac4534b309d4cc97e32a468525dab227eb38bdf34de888a404352b65f',"Bundle SHA256 mismatch. No code executed.")
dest.mkdir(exist_ok=True,parents=True)
for record in payload.split(b'@@FILE ')[1:]:
    info,data=record.split(b'\n',1)
    name,digest=info.decode().split()
    check(Path(name).name==name and sha(data)==digest,"Invalid bundle entry")
    file=dest/name
    if file.exists():
        check(not file.is_symlink() and sha(file.read_bytes())==digest,f"File edited locally: {file}. Keep your edits and move the directory before reinstallation.")
        continue
    with tempfile.NamedTemporaryFile(dir=dest,delete=False) as t:
        t.write(data)
    os.replace(t.name,file)
print("[source]",dest,flush=True)
PYTHON_EXTRACT
exec bash "$dest/run.sh" "$@"
exit 2
: <<'PSL_SOURCE_END_815AA4'
@@SOURCE_START@@
@@FILE README.md 955b8060499aedbc8b696a1fcd611d9d160f52f340dc524b1f00eb9338cfeb45
# PromptStressLab · EXTENDED_V2 · RQ1–RQ4 · A100

Один локальный запуск для существующего проекта /home/tahiti/PromptStressLab.
Скрипт использует локальные веса и действующее Python-окружение. Он не устанавливает пакеты,
не отправляет данные и не меняет исходный манифест, корпус, предсказания или прежние результаты.
Все стадии выполняются на переднем плане. Под Linux нужен Bash и Python 3.10+ с PyTorch,
Transformers, Accelerate, зависимостями локальных токенизаторов, NumPy, SciPy, pandas, matplotlib.
Для научного запуска нужен GPU с поддержкой BF16 и достаточной памятью. Доступ к сети не требуется.

## Запуск

    cd /home/tahiti/PromptStressLab
    export ROOT="$PWD"
    export PY=/home/tahiti/Forensics/.venv_forensics/bin/python
    export CUDA_VISIBLE_DEVICES=0
    export RUN="$ROOT/EXTENDED_V2/RQ_RUN_1"
    F=/home/tahiti/PromptStressLab_RQ_A100.sh
    bash "$F" all

После остановки достаточно той же команды all с прежними ROOT, PY, RUN.
Если пилот нужно проверить отдельно, выполните только pilot и изучите "$RUN/pilot.csv".
Пилот запускает P5 и P6 для одной калибровочной единицы каждого из 11 наборов данных
на трёх моделях, для CUAD только первое окно. Получается до 66 ответов и 132 ячеек
likelihood. Эти результаты входят в основной запуск. Для каждой модели также сохраняются
невалидные ответы. Плохой ответ сам по себе не приводит к новой генерации.

Эта команда продолжает существующий RUN после завершения пилота. Для совершенно нового RUN
сначала выполните bash "$F" freeze или bash "$F" pilot. Команда all требует существующий run.sqlite.
Все результаты предыдущего пилота остаются в базе. При смене среды или изменении исходных
хешей проверка останавливает запуск. Скрипт распаковывается в отдельный каталог. После начала
вычислений используйте эту же версию для возобновления. В другом терминале можно проверить
состояние командой bash "$F" status. Журналы записываются в RUN/logs и выводятся в терминал.

## Вычисления на одной A100

Модель загружается один раз для генерации всех недостающих ответов и вычисления их likelihood.
Затем освобождается память и загружается следующая модель. Генерация группируется по семейству
данных, лимиту ответа и длине входа. Префиксы выравниваются слева с attention_mask.
Лимиты по умолчанию для Qwen3 и Mistral составляют 16 входов, для Gemma 8.
Для POSIX лимиты равны 16 и 12 соответственно. Размер подбирается с учётом длины и свободной
памяти. Для длинного входа возможен bs=1. В случае CUDA OOM повторяется только текущий пакет,
уменьшается размер пакета или блока логитов. Если одиночная задача не помещается, прогон
останавливается без изменения входа или бюджета ответа. Освободите GPU и повторите all.

Перед применением пакетного режима скрипт сравнивает до 24 шагов P5 и P6 одного короткого
калибровочного примера с одиночным декодированием. Для POSIX он проверяет до трёх коротких
сопоставлений с одиночной реализацией. Если токены различаются либо максимальное отклонение
среднего log P превышает 0.002 нат/токен, соответствующий этап этой модели переходит на bs=1.
Порог выбран для диагностики вычислений. Контрольные вызовы не добавляются к числу заданий.
Проверка выборочная. Округление BF16 при разных размерах пакетов может изменить решение greedy.
Для строго последовательной реализации на новом RUN можно задать FAST_GEN=1 FAST_LL=1 FAST_CHUNK=32.
Повторный запуск не пересчитывает уже записанные результаты.

Для совпадающих последовательностей ID ответов в одном окне и под одним промптом сохраняется одно
вычисление и отдельная строка для каждой исходной пары. Для разных ответов под одним промптом
внутри пакета повторно используется KV-кэш префикса. Заполняются все ячейки матрицы.
В таблице fast_batches фиксируются время, размер пакета, число входов и пиковый объём памяти
PyTorch. В fast_sessions сохраняются хеш движка, параметры и проверки. В fast_items указываются
задания и пары для каждого пакета. Эти таблицы также выгружаются в STATS. Время распределяется
поровну между элементами пакета, что позволяет оценить затраты на элемент. Колонка latency
заполняется только для полностью одиночных свежих запросов. Поле amortized_seconds учитывает
распределённое время. Оценивать интерактивную задержку по нему нельзя.

Эмбеддинги рассчитываются по строкам близкой длины, затем возвращаются в исходный порядок.
Для RQ2–RQ4 расчёты по сочетаниям корпуса и модели выполняют до шести процессов CPU. Поправки
Holm применяются после объединения всех групп. Переменные FAST_GEN, FAST_LL, FAST_TOKENS,
FAST_CHUNK, FAST_LOGITS, FAST_EMBED_BATCH и CPU_WORKERS задают верхние пределы.
Отчёт о скорости и stage_ETA относится к текущему этапу одной модели. У разных корпусов
длины сильно различаются, ранний прогноз времени приблизительный.

## Стадии

- install распаковывает открытые исходники в EXTENDED_V2/engine_fast_<хеш>. Повторный запуск
  сверяет хеши файлов. Ручные изменения не затираются.
- selftest проверяет метрики, ничьи при ранжировании, JSON и окна CUAD без загрузки весов.
- test-models использует CPU и маленькие случайные веса всех трёх архитектур и энкодеров.
  Сверяет полный и блочный teacher forcing, проверяет сохранение и возобновление SQLite.
- test-full проверяет весь размер экспериментальной сетки на временных искусственных данных,
  с искусственными ответами, likelihood и векторами. Если доступны исходные CrossNER и psl_common,
  использует их. Временный каталог удаляется. Тестовые величины нельзя использовать в статье.
- check сверяет файлы V2, схемы, группы и пути к весам. Не загружает веса.
- freeze сохраняет выборки, сами промпты, префиксы после шаблона чата, хеши, число окон,
  проверку контекста и окончательную смету. Вычисление хешей весов требует чтения больших файлов.
- pilot проверяет реальный путь генерации, likelihood, парсинг и все три кодировщика.
- run выполняет генерацию и likelihood без финальной статистики. generate и likelihood позволяют
  разделить эти стадии. Для каждой модели вызов likelihood требует законченной генерации.
- analyze при полном наборе ответов и оценок строит статистику, экспорт, PDF/PNG и ZIP.
  При повторе создаёт отдельную папку в reports. Кэш эмбеддингов используется повторно.
- export повторяет выгрузку ответов и логарифмов. figures повторяет отрисовку последнего отчёта.
  summary пересобирает локальный ZIP. Файлы никуда не отправляются.
- all выполняет freeze, run и analyze. Новая версия отчёта не изменяет старые.

Для трёх доступных GPU можно сначала выполнить freeze. Затем в трёх отдельных терминалах
с одинаковыми ROOT, PY и RUN выполняются следующие три команды по одной в каждом терминале.

    CUDA_VISIBLE_DEVICES=0 ONLY=qwen bash "$F" run
    CUDA_VISIBLE_DEVICES=1 ONLY=gemma bash "$F" run
    CUDA_VISIBLE_DEVICES=2 ONLY=mistral bash "$F" run

После завершения всех трёх выполняется bash "$F" analyze. Не запускайте две копии одной
модели в одном RUN. Блокировки действуют на уровне модели. Для SQLite используйте локальный диск.

## Входы и сохранённый дизайн

- EXTENDED_V2/manifests/experiment_jobs.jsonl и task_schemas.json, а также
  EXTENDED_V2/normalized/<setting>/{demos,calibration,evaluation}.jsonl.
- scripts/psl_common.py, manifests/demo_manifest.json, data/normalized для исходных трёх корпусов.
- datasets_ext с теми же четырьмя загрузками, что использовались при построении V2.
- manifests/experiment_jobs.jsonl, outputs/generations/*/predictions.jsonl и run_metadata.json
  используются только для аудита прежних ответов. Независимая генерация доступна без этих файлов.
- Настройки путей QWEN, GEMMA, MISTRAL, MPNET, SPECTER, CLIP имеют приоритет над автоматическим
  обнаружением. Используйте абсолютные пути к каталогам from_pretrained. По умолчанию учитываются
  config/experiment.json, models, RIFT, TimeBound и Forensics, включая clip_vit_base_patch32.

Проверяются типы модели, условия и SHA256 текста каждого задания V2. Прежняя сетка с 100 EBM
также поддерживается. В рабочей копии EBM восстанавливаются 191 официальная запись.
Старые промпты строятся штатным psl_common с исходными тремя train-демонстрациями из манифеста.
У SciER демонстрации берутся из обучающих предложений, оценка проводится на целых документах.
SciER test из 10 документов и test_ood из 6 различимы по source_split. Совокупность из 16
используется как описательная проверка. Статистика не заменяет независимую проверку на большем корпусе.

Пять доменов CrossNER пересобираются по границам пустых строк из исходного BIO.
Символ # является допустимым токеном. Схема берётся из train. Сохраняются длиновые квартильные
страты V2 и seed 42. Тексты eval исключаются из калибровочного пула. Возможные изменения
зафиксированы в selection_changes.csv. FiNER сверяется по исходным числовым ID и BIO-строкам.
При отсутствии ID отчёта единицей является запись, одинаковый нормализованный текст объединяется
в кластер. Для группировки по отчётам перед freeze можно задать FINER_GROUPS=/path/map.json
со словарём из строковых исходных ID в ID отчётов. Для резервного отбора предпочтительна полная карта.
Без неё нельзя утверждать независимость по отчётам. При пересечении с оценочной группой запись
калибровки или демонстрации FiNER заменяется из соответствующей исходной части.
Входной объём, изменения и пересечения текстов видны в input_audit.json и selection_changes.csv.

CUAD представлен парами контракт–вопрос. Учитываются несколько ответов и пустая разметка.
В train_separate_questions референсы объединяются по названию контракта, контексту и вопросу.
Дубли калибровочных вопросов заменяются в тех же контрактах без обращения к тестовым ответам.
Короткие фрагменты с известными ответами разрешены только внутри train-демонстраций.
Окна eval и calibration используют только исходный текст, вопрос и фактическую длину токенизации.
Одинаковые границы применяются для всех моделей и условий, с перекрытием примерно до 1400 символов.
При переходе на новое окно условие A5 заново подбирается по токенам. Итоговый ответ объединяет
уникальные строки по всем окнам. Невалидное окно делает невалидным весь ответ. Поля gold_in_window
и gold_offsets в quality.csv позволяют проверить пропуски на границах. Границы не изменяются
после наблюдения референсов. Это адаптация CUAD с оценкой по тексту спана, без выбора позиции
между повторениями одной строки. DocRED измеряет направленные отношения при заданных кластерах
сущностей. Вход содержит только предложения и упоминания, без связей или evidence. Оценка и
калибровка проводятся на непересекающихся группах размеченного dev. Неразмеченный test исключён.

## Бюджет

1107 оценочных и 310 калибровочных единиц. По 100 на каждое новое условие, 100 SciERC,
191 EBM-NLP, 16 SciER. Калибровка по 30, для SciER по 10. У всех три модели и P1–P6.
19 926 + 5580 основных ответов. Восьми новым условиям назначается по 20 оценочных записей
до генерации. Сначала выбираются разные группы. Ещё 2400 ответов для A2–A6.
A0 ссылается на P3, A1 на P4. Дополнительных генераций по этим двум именам нет.
27 906 логических ответов во всей сетке. Итоговые физические значения после разбиения CUAD
видны в manifests/protocol.json, в полях generation_calls, reused, remaining и ll_model.

P1 даёт задачу и схему. P2 добавляет формат, P3 требования к опоре на вход, P4 один пример,
P5 глоссарий и три примера, P6 проверки и напоминания. A2 задаёт три примера без глоссария,
A3 только глоссарий поверх P3, A4 проверку поверх P3, A5 повторение инструкций до ближайшей
длины P6 в токенах, A6 компактную инструкцию с глоссарием, проверкой и тремя примерами.
Разность токенов указана в A5_length_gap.csv. Для FiNER глоссарий раскладывает имена XBRL
на слова. Он не содержит нормативных бухгалтерских определений. Контрасты являются парными.
Сочетания компонентов P4→P5 не идентифицируют изолированное действие одного фактора.

Teacher forcing для evaluation использует 36 ячеек на одну модель и единицу, включая 6 собственных.
Для calibration используются 16 ячеек, 6 собственных и 10 соседних направленных. До окон получается
119 556 + 14 880 = 134 436 ячеек, из них 108 930 перекрёстных. Идентичные ответы под одним
префиксом могут разделять вычисление. Для абляций likelihood не планировался.
Пустые последовательности дают пропуск. Для каждого непустого ответа сохраняются сгенерированные
ID после префикса до конечного EOS. Логиты префикса вычисляются только для последней позиции.
Дальше используется KV-cache и FP32 cross-entropy блоками, с автоматическим уменьшением блока
при OOM. Нет матрицы FP32 log_softmax на весь промпт. Пара a,b оценивается по модулю разности
среднего log P(y_b|x_a) и log P(y_b|x_b). Для нескольких окон модули взвешены числом токенов
ответа, затем усредняются оба направления. POSIX здесь адаптирован к P1–P6 с изменением содержания.
Для полного документного индекса нужна полная матрица. В калибровке доступен соседний индекс.
ProSA-style PSS равен среднему абсолютному различию качества по 15 парам. Он использует
эталонную разметку и исключён из всех детекторов и порогов.

## Контекст, восстановление и наследование

Декодирование greedy, num_beams=1, без sampling, BF16, SDPA.
У Qwen отключён thinking. Токенизируется результат штатного шаблона чата с add_special_tokens=False.
Применяется собственный EOS токенизатора. Максимум ответа составляет 768 токенов для коротких
задач, 2048 для SciER и 1536 для CUAD и DocRED. Вход и ответ должны вместе помещаться в контекст.
CTX=32768 ограничивает локальные лимиты сверху. CUAD_CTX=16384 дополнительно ограничивает CUAD.
Тихого усечения входа нет. Для других задач при переполнении freeze остановится с идентификатором.
До успешного freeze допускается изменение CTX и CUAD_CTX. После freeze изменённая сетка требует
другого RUN. При возобновлении можно уменьшать размеры пакетов.

    FAST_CHUNK=8 FAST_EMBED_BATCH=32 bash "$F" all
    DEVICE_MAP=full bash "$F" run
    EMBED_DEVICE=cpu bash "$F" analyze

По умолчанию DEVICE_MAP=auto, FAST_EMBED_BATCH=128, FAST_CHUNK=96. Уменьшение FAST_CHUNK влияет только на этап
likelihood. При нехватке памяти для самих весов или префикса освободите GPU или используйте
достаточный набор видимых устройств. В старом RUN не меняйте подмножество текстов или границы
окон. Каждый рассчитанный пакет сохраняется одной транзакцией SQLite.
При повторе проверяются код генерации, версии среды и модельные файлы. Сверка ускоряется по
размеру, времени изменения и inode. REHASH=1 повторяет хеширование всех файлов.
Генерация с фиксированными настройками на другом железе может не быть побитово идентичной.

REUSE задаётся до первого freeze. По умолчанию verified. Исходные задания проверяются
по job_id, модели, разбиению, документу, условию, лимитам, текстовому SHA256 и длине префикса.
Допускаются исходные статусы ok и invalid_json. При конфликтующих записях выполняется новая генерация.
Строгий импорт требует существующего исторического файла PROOF=/path/to/evidence.jsonl с полями
job_id, model_sha256, prefix_ids_sha256, raw_sha256, do_sample, num_beams, max_new_tokens,
dtype, eos_token_id и pad_token_id. Определения хешей находятся в shared.py, freeze.py.
Не восстанавливайте отсутствующие исторические данные из нынешней модели.
Без подтверждения все подходящие по тексту задания остаются в очереди. REUSE=never запрещает
импорт. REUSE=compatible разрешает дополнительно импорт с проверкой исходного run_metadata,
пути и известного SHA256 исходного runner. Для этих строк нет гарантии прежних весов или всей
последовательности токенов. Они отмечаются legacy_metadata. Даже при проверке импортированный
raw_output повторно токенизируется для likelihood, время и факт достижения лимита считаются неизвестными.
Для полностью однородной оценки рекомендуется свежий запуск. Старые баллы POSIX не подмешиваются.
Результаты на трёх исходных корпусах и пересечение с опубликованной работой следует раскрыть в статье.

## Интерпретация результатов

RQ1. Невалидный JSON, повтор ключа, нарушение схемы, типов, ID отношений или границ токена ведут
к нулевой полезности. Валидные пустые эталон и ответ дают 1, одно пустое множество даёт 0.
Для SciERC, SciER и EBM-NLP первичный показатель — F1 мультимножеств типизированных текстов
с нормализацией регистра и пробелов, для CrossNER и FiNER — точные индексы [start,end) и тип,
для CUAD — F1 множества точных строк, для DocRED — направленные тройки ID и кода отношения.
Отдельно сохраняются F1 отношений, валидность, длины, время, answerability и мягкий CUAD F1
с оптимальным взаимно однозначным сопоставлением. Partial F1 использует парное жадное
сопоставление при Jaccard ≥ 0.5 по словам или позициям. Для DocRED partial F1 не определён.
Точные и частичные показатели являются метриками протокола. Официальные скрипты соревнований
могут давать другие значения. Основное сравнение проводится внутри каждого корпуса.

RQ2. Для валидных ответов каждое поле представлено уникальными нормализованными текстами.
Типы сущностей образуют отдельные поля, отношения объединены в одно поле с указанием порядка
и меток. В CUAD есть только поле answers. MPNet использует masked mean, SPECTER — CLS,
CLIP ViT-B/32 — text projection. Максимальные длины составляют 384, 512 и 77 токенов.
Число обрезанных элементов фиксируется в audit.json. PSI равен среднему по всем полям схемы.
Вклад двух пустых полей равен 0, одного пустого — 1. В остальных случаях используется 1 минус
косинус между нормированными центроидами L2-нормированных векторов. Вычисляются две Jaccard
distance по токенам и по строкам тех же полей. Дополнительно считается среднее только по полям,
активным хотя бы в одном ответе. Это особенно важно для FiNER. Переходы с невалидным ответом
не имеют семантического PSI. В active_fields.csv присутствуют только активные поля.
Полная сводка восстанавливает нули. Основные корреляции — Spearman с модулем изменения и знаком
сохранённой числовой разности, то есть с самой разностью. Для partial и relation F1 показаны
дополнительные корреляции с модулем. Сравнение энкодеров проводится для документов, соседних
переходов и рангов полей. Корреляция рангов одного поля не определена.

RQ3. Первичное событие — падение task F1 минимум на 0.10. Вторичное — изменение в любую сторону
минимум на 0.10. Оценка идёт по пяти соседним переходам, до 16 605 в evaluation.
AUROC и average precision (ступенчатая AUPRC) сравниваются на пересечении валидных пар
с доступными детекторами. Нет одного класса — обе метрики пропущены. Сохраняются базовая
частота и объём покрытия. Проверки устойчивости включают границы 0.05, 0.10, 0.20, исключение
пустых ответов и пустых эталонов. Для проверки добавочной ценности включена логистическая
модель MPNet + token Jaccard с L2, стандартизацией по калибровке и без подбора по оценке.
При единственном классе калибровки модель пропускается. PSS в признаки не входит.

RQ4. Порог задаётся на калибровке других семейств по взвешенному верхнему квантилю при бюджетах
10%, 20%, 30%. Семейства имеют равный вес, внутри семейства у доменов равный вес.
Все пять CrossNER исключаются одновременно при тестировании любого из них. Дополнительная
проверка crossner_domain использует только четыре других домена CrossNER. Удаляются точные
совпадения нормализованного текста с целевой выборкой. local_cal использует локальную
калибровку. rank_budget выбирает верхнюю долю без эталонов в самой оценочной очереди.
При равенстве оценок используется детерминированная хеш-очередь, одинаковая у детекторов.
Для переноса сохраняются cut и tie_fraction. Приоритет 1e12 соответствует нарушению схемы
целевого ответа, -1 — отсутствию вычислимого сигнала. В дополнительном сценарии все нарушения
схемы попадают в проверку независимо от бюджета. Фактическая доля и recall приводятся отдельно.
Единица проверки — переход одного объекта у конкретной модели. Несколько вопросов одного
контракта не равны нескольким независимым контрактам. Макросводка сначала усредняет домены
внутри корпуса, далее корпуса с определёнными значениями. Выбор лучшего порога по evaluation
не предусмотрен.

BOOT=2000 задаёт парный кластерный bootstrap по документу, контракту или доступной группе,
внутри модели и условия данных. Перенос порогов и интервалы recall условны на фиксированной
калибровке и уже назначенной очереди. Интервалы 95% процентильные. Если валидно менее 80%
реплик, интервал пропускается. Двусторонний центрированный bootstrap-тест и Holm применяются
внутри заданного контраста по всем моделям и условиям данных. Семейства тестов разделены
по переходу для RQ1, показателю и цели для RQ2, детектору, событию и метрике для RQ3,
детектору, политике и бюджету для RQ4. Holm не объединяет все четыре RQ. При вырожденных
распределениях p пропускается. Для малых групп результаты следует считать разведочными.
Генерации при других температурах не входят в дизайн.

## Что сохраняется в RUN

- manifests/protocol.json, experiment_jobs.jsonl, prompts.jsonl.gz, sample.csv, costs.csv,
  training_demos_and_schemas.json, aliases.csv, A5_length_gap.csv, selection_changes.csv,
  input_audit.json и reuse_audit.csv.
- run.sqlite хранит когорту, промпты, ID токенов, исходные ответы и likelihood. Не удаляйте
  его для возобновления. exports содержит predictions.jsonl и posix_pair_logprobs.csv.
- STATS содержит RQ1_quality, RQ1_effects, RQ1_ablation_contrasts, RQ2_correlations,
  RQ2_encoder_agreement, RQ2_field_volatility, RQ3_detectors, RQ3_support_sensitivity,
  RQ4_policies, RQ4_macro_family и другие CSV. В examples.jsonl отобраны примеры улучшения,
  ухудшения и сохранения качества с наибольшим дрейфом MPNet в каждой категории и корпусе.
  Это иллюстрации, отобранные после эксперимента.
- FIGURES содержит четыре пары PDF/PNG. LATEST/RQ_summary.zip — локальный компактный архив
  со сводными CSV, PDF и журналом анализа. В него не входят сырые тексты, ответы и веса.
  Проверяйте условия распространения корпусов до публикации исходных данных.
@@FILE engine.py dcb836468697259ac3734d4c8c9618cb743e18b3d7dd729b2b665b4f07dd171d
"""Resumable single-device / Accelerate inference. One transaction per successful call."""

import fcntl
import gc
import inspect
import os
import time
from pathlib import Path

from shared import (
    LLMS,
    RUN,
    SEED,
    H,
    check,
    conn,
    envs,
    llpairs,
    pack,
    read,
    status,
    unpack,
    verify,
)
from templates import tokenizer


def load_model(m, config, device_map):
    import torch
    import transformers as hf

    ref = config["models"][m]
    path = Path(ref["path"])
    tok = tokenizer(path)
    cfg = read(path / "config.json")
    cls = (
        hf.AutoModelForImageTextToText
        if cfg.get("model_type") == "gemma3"
        else hf.AutoModelForCausalLM
    )
    dev = {"": 0} if device_map == "full" else device_map
    dtype = torch.bfloat16
    if device_map == "cpu" and os.environ.get("TEST_CPU") == "1":
        dtype = torch.float32
    opts = dict(
        use_kernels=False,
        local_files_only=True,
        device_map=dev,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    try:
        model = cls.from_pretrained(path, dtype=dtype, **opts)
    except TypeError as e:
        if "dtype" not in str(e):
            raise
        model = cls.from_pretrained(path, torch_dtype=dtype, **opts)
    model.eval()
    # Prevent any checkpoint-specific beam search or auxiliary outputs from changing the design.
    model.generation_config.do_sample = False
    model.generation_config.num_beams = 1
    model.generation_config.output_hidden_states = False
    model.generation_config.output_attentions = False
    model.generation_config.output_scores = False
    return model, tok


def keep_arg(model):
    names = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in names:
            return name
    raise RuntimeError(
        "The installed forward() lacks logits_to_keep. Cannot safely score a long prefix."
    )


def lp_kernel(model, prefix, answer, chunk):
    """Causal y[i] gets the logit at len(prefix)+i-1. Prefix evaluated once."""
    import torch

    if not answer:
        return None
    dev = model.get_input_embeddings().weight.device
    x = torch.tensor([prefix], device=dev, dtype=torch.long)
    y = torch.tensor(answer, device=dev, dtype=torch.long)
    keep = keep_arg(model)
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=True, **{keep: 1})
        cache_name = (
            "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        )
        kv = getattr(out, cache_name, None)
        if kv is None:
            cache_name = "past_key_values" if cache_name == "cache" else "cache"
            kv = getattr(out, cache_name, None)
        check(kv is not None, "This model failed to return the KV cache")

        def score(z, t):
            z = z.reshape(-1, z.size(-1)).float()
            check(len(z) == len(t), "Unexpected number of logits")
            return (
                -torch.nn.functional.cross_entropy(z, t.to(z.device), reduction="none")
                .double()
                .sum()
            )

        total = score(out.logits[:, -1:, :], y[:1])
        del out
        for a in range(1, len(answer), chunk):
            b = min(a + chunk, len(answer))
            batch = y[a - 1 : b - 1].unsqueeze(0)
            out = model(input_ids=batch, use_cache=True, **{cache_name: kv, keep: b - a})
            kv = getattr(out, cache_name)
            total += score(out.logits, y[a:b])
            del out
        ans = total.item()
        check(-float("inf") < ans <= 1e-5, "Nonfinite or positive token log-likelihood")
        return float(ans)


def score_raw(model, prefix, answer, chunk):
    import torch

    while True:
        try:
            return lp_kernel(model, prefix, answer, chunk)
        except torch.cuda.OutOfMemoryError:
            if chunk <= 1:
                raise
        chunk = max(1, chunk // 2)
        gc.collect()
        torch.cuda.empty_cache()
        print("[OOM] retrying pair with chunk", chunk)


def generate(model, tok, ids, budget):
    import torch

    device = model.get_input_embeddings().weight.device
    x = torch.tensor([ids], device=device, dtype=torch.long)
    params = dict(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        max_new_tokens=budget,
        num_beams=1,
        num_return_sequences=1,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        return_dict_in_generate=False,
        output_scores=False,
    )
    with torch.inference_mode():
        pred = model.generate(**params)
    ids = pred[0, len(ids) :].tolist()
    stop = "limit"
    if ids and ids[-1] == tok.eos_token_id:
        stop = "eos"
        ids.pop()
    elif len(ids) < budget:
        stop = "other"
    return tok.decode(ids, skip_special_tokens=True).strip(), ids, stop


def work(db, m, mode, chunk, device_map):
    import torch

    check(chunk >= 1, "LP_CHUNK must be positive")
    cfg = verify(db, [m])
    check(
        device_map == "cpu" or torch.cuda.is_available(),
        "No visible CUDA GPU. Check CUDA_VISIBLE_DEVICES.",
    )
    if torch.cuda.is_available():
        print(
            f"[GPU] {torch.cuda.get_device_name(0)} free={torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB"
        )
    torch.manual_seed(SEED)
    gen = mode in ("pilot", "generate", "run")
    ll = mode in ("pilot", "likelihood", "run")
    pilot = mode == "pilot"
    records = db.execute("""select k,s,split,nwin,abl from records order by split,s,k""").fetchall()
    if pilot:
        # Use 11 calibration units. They are part of the final run.
        picks = {}
        for r in records:
            if r["split"] == "calibration":
                picks.setdefault(r["s"], r)
        records = list(picks.values())
    already = db.execute(
        "select count(*) from pred join jobs using(id) where m=?", (m,)
    ).fetchone()[0]
    target = db.execute("select count(*) from jobs where m=?", (m,)).fetchone()[0]
    sc = db.execute("select count(*) from ll where m=?", (m,)).fetchone()[0]
    print(f"[{mode}] {m} resume responses {already}/{target}, likelihood {sc}/{cfg['ll_model']}")
    if not pilot and (not gen or already == target) and (not ll or sc == cfg["ll_model"]):
        return
    if mode == "likelihood":
        check(already == target, "Finish generation before separate likelihood stage")
    model = tok = None

    def load():
        nonlocal model, tok
        if model is None:
            model, tok = load_model(m, cfg, device_map)
            print("[loaded]", m, "keep:", keep_arg(model))

    since = time.monotonic()
    t0 = since
    newly = 0
    for i, r in enumerate(records, 1):
        k, sp = r["k"], r["split"]
        for w in range(r["nwin"]):
            if pilot and w > 0:
                continue
            jobs = {
                j["c"]: j
                for j in db.execute(
                    """select j.*,p.ids as answer from jobs j
                   left join pred p using(id) where j.k=? and j.w=? and j.m=?""",
                    (k, w, m),
                )
            }
            done = {
                (q[0], q[1])
                for q in db.execute("select src,tgt from ll where k=? and m=? and w=?", (k, m, w))
            }
            need = ("P5", "P6") if pilot else tuple(jobs)
            pending = [c for c in need if jobs[c]["answer"] is None] if gen else []
            pairs = (
                [(a, b) for a, b in llpairs(sp) if (a, b) not in done and a in need and b in need]
                if ll
                else []
            )
            if not (pending or pairs):
                continue
            load()
            ans = {c: unpack(j["answer"]) for c, j in jobs.items() if j["answer"] is not None}
            prefixes = {c: unpack(jobs[c]["ids"]) for c in need}
            for c in pending:
                j = jobs[c]
                print(
                    f"[gen] {m} {already + 1}/{target} {r['s']} {k[:8]} w{w} {c} in={j['ninput']}",
                    end="\r",
                    flush=True,
                )
                ts = time.monotonic()
                raw, y, stop = generate(model, tok, prefixes[c], j["budget"])
                with db:
                    db.execute(
                        "insert into pred values(?,?,?,?,?,?)",
                        (j["id"], raw, pack(y), stop, time.monotonic() - ts, "fresh"),
                    )
                ans[c] = y
                newly += 1
                already += 1
            computed = {}
            for a, b in pairs:
                y = ans[b]
                cachekey = (a, H(y))
                check(len(prefixes[a]) + len(y) <= cfg["contexts"][m], "Scoring overflow")
                if cachekey in computed:
                    total = computed[cachekey]
                    elapsed = 0.0
                else:
                    ts = time.monotonic()
                    total = score_raw(model, prefixes[a], y, chunk)
                    elapsed = time.monotonic() - ts
                    computed[cachekey] = total
                with db:
                    db.execute(
                        "insert into ll values(?,?,?,?,?,?,?,?)",
                        (m, k, w, a, b, len(y), total, elapsed),
                    )
                sc += 1
                if time.monotonic() - since > 45:
                    print(f"\n[score] {m} {sc}/{cfg['ll_model']} current={a}|{b} tokens={len(y)}")
                    since = time.monotonic()
        if pilot or i % 10 == 0 or i == len(records):
            print(
                f"\n[{m}] units={i}/{len(records)} answers={already}/{target} LL={sc}/{cfg['ll_model']} added={newly} elapsed={(time.monotonic() - t0) / 60:.1f}m"
            )
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_models(mode):
    want = os.environ.get("ONLY", "all").lower()
    chosen = [m for m in LLMS if want in {"all", m, envs()[m].lower()}]
    check(chosen, "ONLY must be qwen, gemma, mistral or all")
    for m in chosen:
        with (RUN / (m + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db = conn()
            try:
                work(
                    db,
                    m,
                    mode,
                    int(os.environ.get("LP_CHUNK", "32")),
                    os.environ.get("DEVICE_MAP", "auto"),
                )
            finally:
                db.close()
    db = conn()
    status(db)
    db.close()
@@FILE fast_engine.py dc53e331c2a952a31cf7ef04a9fc31ac8707c9129a698d28504c83889a466a38
"""Batched companion to the original, frozen serial reference. No new dependencies."""

import fcntl
import gc
import inspect
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass

import engine
from shared import (
    HERE,
    LLMS,
    RUN,
    SEED,
    H,
    P,
    check,
    conn,
    dump,
    envs,
    family,
    fh,
    llpairs,
    pack,
    status,
    unpack,
    verify,
)


def integer(name, default):
    x = int(os.environ.get(name, default))
    check(x > 0, name + " must be positive")
    return x


def free_memory():
    import torch

    if not torch.cuda.is_available():
        return 64 * 2**30
    return (
        torch.cuda.mem_get_info(0)[0]
        + torch.cuda.memory_reserved(0)
        - torch.cuda.memory_allocated(0)
    )


def release():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def left_pad(seqs, pad, device):
    import torch

    width = max(map(len, seqs))
    check(min(map(len, seqs)) > 0, "Empty input")
    x = torch.tensor(
        [[pad] * (width - len(v)) + list(v) for v in seqs], device=device, dtype=torch.long
    )
    lengths = torch.tensor([len(v) for v in seqs], device=device)
    mask = (torch.arange(width, device=device)[None, :] >= width - lengths[:, None]).long()
    return x, mask, lengths


def trim(tok, seq, budget):
    if tok.eos_token_id in seq:
        ids = seq[: seq.index(tok.eos_token_id)]
        stop = "eos"
    else:
        ids = seq
        stop = "limit" if len(seq) == budget else "other"
    return tok.decode(ids, skip_special_tokens=True).strip(), ids, stop


def generate_batch(model, tok, seqs, budget):
    """Same frozen token IDs and greedy arguments, ignoring left padding and stops after EOS."""
    import torch

    if len(seqs) == 1:
        return [engine.generate(model, tok, seqs[0], budget)]
    dev = model.get_input_embeddings().weight.device
    x, mask, _ = left_pad(seqs, tok.pad_token_id, dev)
    with torch.inference_mode():
        pred = model.generate(
            input_ids=x,
            attention_mask=mask,
            max_new_tokens=budget,
            num_beams=1,
            num_return_sequences=1,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            return_dict_in_generate=False,
            output_scores=False,
        )
    rows = pred[:, x.shape[1] :].tolist()
    check(len(rows) == len(seqs), "Generation size mismatch")
    return [trim(tok, r, budget) for r in rows]


class UnsupportedCache(Exception):
    pass


def branch(kv, idx):
    # DynamicCache exposes this both on full attention and on the sliding-window layers.
    if hasattr(kv, "batch_select_indices"):
        kv.batch_select_indices(idx)
        return kv
    if isinstance(kv, tuple):
        return tuple(tuple(t.index_select(0, idx.to(t.device)) for t in layer) for layer in kv)
    raise UnsupportedCache(type(kv).__name__)


def lp_many(model, rows, chunk, pad):
    """Score nonempty tokenized continuations. Repeated prefixes are prefetched only once.
    Prefixes are left padded. Only trailing y positions are ignored, never actual pad-token IDs.
    """
    import torch

    if len(rows) == 1:
        return [engine.lp_kernel(model, *rows[0], chunk)]
    dev = model.get_input_embeddings().weight.device
    keep = engine.keep_arg(model)
    key = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    # Longest first so we can drop finished rows without permuting the retained examples.
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i][1]))
    pmap = {}
    idx = []
    answers = []
    for i in order:
        x, y = rows[i]
        idx.append(pmap.setdefault(tuple(x), len(pmap)))
        answers.append(y)
    check(all(answers), "Empty targets must bypass the scorer")
    width = len(answers[0])
    ragged = len(set(map(len, pmap))) > 1
    with torch.inference_mode():
        x, pmask, lengths = left_pad(list(pmap), pad, dev)
        prefix_kwargs = {}
        if ragged:
            prefix_kwargs["attention_mask"] = pmask
            prefix_kwargs["position_ids"] = (pmask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=x, use_cache=True, **prefix_kwargs, **{keep: 1})
        kv = getattr(out, key, None)
        if kv is None:
            key = "past_key_values" if key == "cache" else "cache"
            kv = getattr(out, key, None)
        if kv is None:
            raise UnsupportedCache("no cache returned")
        index = torch.tensor(idx, device=dev)
        y = torch.tensor(
            [list(a) + [pad] * (width - len(a)) for a in answers], device=dev, dtype=torch.long
        )
        target = torch.tensor(
            [list(a) + [-100] * (width - len(a)) for a in answers], device=dev, dtype=torch.long
        )

        def score(z, t):
            # FP32 cross entropy and FP64 summation. No prompt-length by vocabulary matrix.
            check(z.shape[:2] == t.shape, f"Unexpected logits {z.shape} for {t.shape}")
            z = z.reshape(-1, z.size(-1)).float()
            loss = torch.nn.functional.cross_entropy(
                z, t.to(z.device).reshape(-1), ignore_index=-100, reduction="none"
            )
            return -loss.view(t.shape).double().sum(-1)

        total = score(
            out.logits[:, -1:].index_select(0, index.to(out.logits.device)), target[:, :1]
        )
        del out
        if width > 1 and len(pmap) != len(rows):
            kv = branch(kv, index)
        if ragged:
            lengths = lengths.index_select(0, index)
            mask = torch.cat((pmask.index_select(0, index), torch.ones_like(y)), dim=1)
        n = len(rows)
        for a in range(1, width, chunk):
            live = sum(len(ans) > a for ans in answers)
            if live < n and hasattr(kv, "batch_select_indices"):
                kv = branch(kv, torch.arange(live, device=dev))
                n = live
            b = min(a + chunk, width)
            kw = {}
            if ragged:
                kw["attention_mask"] = mask[:n, : x.shape[1] + b - 1]
                kw["position_ids"] = (
                    lengths[:n, None] + torch.arange(a - 1, b - 1, device=dev)[None, :]
                )
            out = model(
                input_ids=y[:n, a - 1 : b - 1].contiguous(),
                use_cache=True,
                **kw,
                **{key: kv, keep: b - a},
            )
            kv = getattr(out, key)
            total[:n] += score(out.logits, target[:n, a:b])
            del out
        values = [None] * len(order)
        for i, v in zip(order, total.tolist()):
            check(math.isfinite(v) and v <= 1e-5, "Invalid log likelihood")
            values[i] = float(v)
        return values


@dataclass
class Generation:
    uid: str
    x: list
    budget: int
    task: str

    @property
    def size(self):
        return len(self.x) + self.budget


@dataclass
class Score:
    k: str
    w: int
    src: str
    targets: list
    x: list
    y: list

    @property
    def size(self):
        return len(self.x) + len(self.y)


def prefix(row, ctx):
    x = unpack(row["ids"])
    check(len(x) == row["ninput"] and H(x) == row["tsha"], "Frozen prompt token mismatch")
    check(x and len(x) + row["budget"] <= ctx, "Prompt exceeds frozen context")
    return x


def generation_jobs(db, m, ctx):
    jobs = []
    sql = """select j.id,j.ids,j.ninput,j.tsha,j.budget,r.s from jobs j join records r using(k)
           left join pred p using(id) where j.m=? and p.id is null"""
    for j in db.execute(sql, (m,)):
        jobs.append(Generation(j["id"], prefix(j, ctx), j["budget"], family(j["s"])))
    # Tasks with similar answer lengths share a batch. Process short tasks before very long windows.
    jobs.sort(key=lambda t: (t.budget, t.task, len(t.x), t.uid))
    return jobs


def score_jobs(db, m, ctx):
    """Deduplicate by exact answer tokens *within* the same fixed input and window."""
    jobs = []
    completed = defaultdict(dict)
    for k, w, a, b, n, v in db.execute("select k,w,src,tgt,n,total from ll where m=?", (m,)):
        completed[k, w][a, b] = (n, v)
    copies = []
    for r in db.execute("select k,split,nwin from records order by k").fetchall():
        k = r["k"]
        wanted = llpairs(r["split"])
        for w in range(r["nwin"]):
            done = completed[k, w]
            check(set(done).issubset(wanted), "Unexpected score key")
            if len(wanted) == len(done):
                continue
            rows = {
                j["c"]: j
                for j in db.execute(
                    """select j.c,j.ids,j.ninput,j.tsha,j.budget,p.ids answer
               from jobs j join pred p using(id) where j.k=? and j.w=? and j.m=? and j.c like 'P%'""",
                    (k, w, m),
                )
            }
            check(set(rows) == set(P), "Missing response for likelihood")
            answers = {a: tuple(unpack(row["answer"])) for a, row in rows.items()}
            prefixes = {a: prefix(row, ctx) for a, row in rows.items()}
            cached = {}
            grouped = defaultdict(list)
            for a, b in wanted:
                y = answers[b]
                check(len(prefixes[a]) + len(y) <= ctx, "Scoring overflow")
                if (a, b) in done:
                    n, total = done[a, b]
                    check(
                        len(y) == n and (not n or (total is not None and math.isfinite(total))),
                        "Invalid existing LL",
                    )
                    cached[a, y] = total
                else:
                    grouped[a, y].append(b)
            for (a, y), tgts in grouped.items():
                if not y or (a, y) in cached:
                    copies.extend((m, k, w, a, b, len(y), cached.get((a, y)), 0.0) for b in tgts)
                else:
                    jobs.append(Score(k, w, a, tgts, prefixes[a], y))
    # Preserve adjacent tasks for each distinct prefix even if continuation lengths differ.
    jobs.sort(key=lambda t: (len(t.x) // 128, t.k, t.w, t.src, -len(t.y)))
    return jobs, copies


AUDIT_DDL = """
create table if not exists fast_sessions(
  sid integer primary key, m text, started_utc text, code_hash text, settings text, checks text);
create table if not exists fast_batches(
  bid integer primary key, sid integer references fast_sessions, phase text, batch_size integer,
  rows_written integer, n_prefills integer, padded_input integer, output_tokens integer,
  chunk integer, seconds real, peak_alloc_gib real);
create table if not exists fast_items(
  bid integer references fast_batches, item text);
"""


class Limits:
    def __init__(self, m, model, ctx):
        self.ctx = ctx
        cfg = getattr(model.config, "text_config", model.config)
        kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.kv_bytes = (
            2
            * model.get_input_embeddings().weight.element_size()
            * cfg.num_hidden_layers
            * kv_heads
            * head_dim
        )
        self.cap = {
            "gen": integer("FAST_GEN", 8 if m == LLMS[1] else 16),
            "ll": integer("FAST_LL", 12 if m == LLMS[1] else 16),
        }
        self.max_tokens = integer("FAST_TOKENS", 24576 if m == LLMS[1] else 40960)
        self.chunk = integer("FAST_CHUNK", 96)
        self.logit_tokens = integer("FAST_LOGITS", 384 if cfg.vocab_size >= 200000 else 640)
        self.oom = {}
        self.gpu_budget = free_memory()

    def size(self, phase, length):
        # Account for KV growth up to max_new_tokens and concurrent activation/attention buffers.
        mem = max(1, int(0.52 * (self.gpu_budget - 1.5 * 2**30) / self.kv_bytes))
        n = max(1, min(self.cap[phase], min(self.max_tokens, mem) // length))
        for (p, l), cap in self.oom.items():
            if phase == p and length >= l:
                n = min(n, cap)
        return n

    def choose(self, phase, tasks, i):
        first = tasks[i]
        n = 1
        mx = len(first.x)
        mn = mx
        new = first.size - mx
        while n < self.cap[phase] and i + n < len(tasks):
            t = tasks[i + n]
            if phase == "gen" and (t.budget != first.budget or t.task != first.task):
                break
            imax, imin = max(mx, len(t.x)), min(mn, len(t.x))
            out = max(new, t.size - len(t.x))
            if imax + out > self.ctx or n + 1 > self.size(phase, imax + out):
                break
            if imax - imin > max(128, imin // 4):
                break
            # Large, left-padded attention masks can consume quadratic memory.
            if imin < imax and imax > 4096 and (n + 1) * imax**2 > 160_000_000:
                break
            mx, mn, new = imax, imin, out
            n += 1
        return n

    def reduce(self, phase, tasks):
        length = max(len(t.x) for t in tasks) + max(t.size - len(t.x) for t in tasks)
        n = max(1, len(tasks) // 2)
        self.oom[phase, max(1, length * 3 // 4)] = n
        self.gpu_budget = free_memory()
        return n


def smoke(db, m, model, tok, cfg, limits, do_gen, do_ll):
    """Compare against serial calibration tokens only. These probes never write pred or ll."""
    import torch

    result = {}
    if not ((do_gen and limits.cap["gen"] > 1) or (do_ll and limits.cap["ll"] > 1)):
        return result
    sample = db.execute(
        """select j.id,j.k,j.c,j.budget,j.ninput,j.tsha,j.ids,p.ids ans,p.stop,p.origin
          from jobs j join records r using(k) left join pred p using(id)
          where j.m=? and j.w=0 and r.split='calibration' and j.c in ('P5','P6')
          order by j.ninput,j.id""",
        (m,),
    ).fetchall()
    if not sample:
        # Only needed for custom test fixtures without a calibration split.
        limits.cap = {"gen": 1, "ll": 1}
        return {"fallback": "no calibration data"}
    pairs = defaultdict(list)
    for j in sample:
        pairs[j["k"]].append(j)

    # P5 vs P6 on the same document. Avoid unrelated cross-document likelihood probes.
    def key(group):
        return (
            -sum(v["origin"] == "fresh" for v in group),
            max(v["ninput"] for v in group),
            group[0]["k"],
        )

    probes = sorted(min(pairs.values(), key=key), key=lambda j: j["c"])
    if len(probes) == 1:
        probes = probes * 2
    check(len(probes) == 2 and probes[0]["budget"] == probes[1]["budget"], "Probe mismatch")
    xs = [prefix(j, cfg["contexts"][m]) for j in probes]
    k = min(24, probes[0]["budget"])
    if do_gen and limits.cap["gen"] > 1:
        expected = []
        for j, x in zip(probes, xs):
            if j["origin"] != "fresh":
                _, ids, stop = engine.generate(model, tok, x, k)
            else:
                ids = unpack(j["ans"])
                stop = "limit" if len(ids) >= k else j["stop"]
                ids = ids[:k]
            expected.append((ids, stop))
        try:
            got = generate_batch(model, tok, xs, k)
            exact = [(v[1], v[2]) for v in got] == expected
            result["generation"] = {
                "max_steps": k,
                "job_ids": [j["id"] for j in probes],
                "same": exact,
            }
            if not exact:
                limits.cap["gen"] = 1
        except torch.cuda.OutOfMemoryError:
            result["generation"] = {"fallback": "probe OOM"}
            limits.cap["gen"] = 1
        release()
        print("[check] greedy", result["generation"], "generation cap", limits.cap["gen"])
    if do_ll and limits.cap["ll"] > 1:
        # Distinct and shared prefixes; different answer lengths exercise both cache paths.
        seqs = [unpack(j["ans"]) if j["ans"] is not None else [] for j in probes]
        ys = [(v or x[-16:])[: min(len(x), 67, probes[0]["budget"])] for v, x in zip(seqs, xs)]
        rows = [(xs[0], ys[0]), (xs[0], ys[1][:9]), (xs[1], ys[1])]
        rows = rows[: limits.cap["ll"]]
        ref = [engine.score_raw(model, x, y, 32) for x, y in rows]
        try:
            got = lp_many(
                model,
                rows,
                min(limits.chunk, limits.logit_tokens // len(rows) or 1),
                tok.pad_token_id,
            )
            err = max(abs(a - b) / len(y) for a, b, (_, y) in zip(ref, got, rows))
            result["likelihood"] = {"max_mean_error": err, "tolerance": 0.002, "n": len(rows)}
            if err > 0.002:
                limits.cap["ll"] = 1
        except (torch.cuda.OutOfMemoryError, UnsupportedCache, NotImplementedError) as e:
            result["likelihood"] = {"fallback": type(e).__name__}
            limits.cap["ll"] = 1
        release()
        print("[check] teacher forcing", result["likelihood"], "LL cap", limits.cap["ll"])
    return result


def record(db, sid, phase, batch_size, n, prefills, width, tokens, chunk, elapsed, peak, items):
    cur = db.execute(
        """insert into fast_batches
       (sid,phase,batch_size,rows_written,n_prefills,padded_input,output_tokens,chunk,seconds,peak_alloc_gib)
       values(?,?,?,?,?,?,?,?,?,?)""",
        (sid, phase, batch_size, n, prefills, width, tokens, chunk, elapsed, peak),
    )
    db.executemany("insert into fast_items values(?,?)", [(cur.lastrowid, i) for i in items])


def process(db, m, model, tok, limits, sid, phase, jobs, already, goal):
    import torch

    cuda = torch.cuda.is_available()
    started = time.monotonic()
    tlog = started
    i = 0
    count = already
    physical = 0
    tokens = 0
    calls = 0
    if not jobs:
        check(already == goal, "Missing jobs")
        return
    print(f"[{phase}] {m} resume {already}/{goal} pending unique {len(jobs)}")
    while i < len(jobs):
        n = limits.choose(phase, jobs, i)
        chunk_cap = limits.chunk
        while True:
            batch = jobs[i : i + n]
            width = max(len(t.x) for t in batch)
            chunk = min(chunk_cap, max(1, limits.logit_tokens // n)) if phase == "ll" else 0
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            if calls == 0 or width > 6000 or time.monotonic() - tlog > 30:
                print(
                    f"[{phase}] {m} next={count + 1}/{goal} bs={n} padded_in={width} chunk={chunk}",
                    flush=True,
                )
            ts = time.monotonic()
            try:
                if phase == "gen":
                    values = generate_batch(model, tok, [t.x for t in batch], batch[0].budget)
                else:
                    values = lp_many(model, [(t.x, t.y) for t in batch], chunk, tok.pad_token_id)
                break
            except torch.cuda.OutOfMemoryError:
                if n == 1 and (phase == "gen" or chunk <= 1):
                    raise
                fallback = "oom"
            except (UnsupportedCache, NotImplementedError):
                if phase != "ll" or n == 1:
                    raise
                fallback = "cache"
            # Drop traceback references before reclaiming CUDA memory. No writes on failed attempts.
            release()
            if fallback == "cache":
                limits.cap["ll"] = 1
                chunk_cap = min(chunk_cap, 32)
                n = 1
            elif n > 1 and (phase == "gen" or width >= 4096 or chunk <= 16):
                n = limits.reduce(phase, batch)
                chunk_cap = limits.chunk
            else:
                chunk_cap = max(1, chunk // 2)
            print(f"[retry] {m} {phase} {fallback} bs={n} chunk_cap={chunk_cap}", flush=True)
        elapsed = time.monotonic() - ts
        if phase == "ll" and chunk_cap < limits.chunk:
            limits.chunk = chunk_cap
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0
        check(len(values) == n, "Invalid batch length")
        with db:
            if phase == "gen":
                rows = [
                    (t.uid, raw, pack(y), stop, elapsed / n, "fresh_batch" if n > 1 else "fresh")
                    for t, (raw, y, stop) in zip(batch, values)
                ]
                db.executemany("insert into pred values(?,?,?,?,?,?)", rows)
                items = [t.uid for t in batch]
                ntok = sum(len(v[1]) for v in values)
                prefills = n
            else:
                rows = [
                    (m, t.k, t.w, t.src, b, len(t.y), v, elapsed / n if j == 0 else 0.0)
                    for t, v in zip(batch, values)
                    for j, b in enumerate(t.targets)
                ]
                db.executemany("insert into ll values(?,?,?,?,?,?,?,?)", rows)
                items = [dump(r[1:5]) for r in rows]
                ntok = sum(len(t.y) for t in batch)
                prefills = len({(t.k, t.w, t.src) for t in batch})
            record(db, sid, phase, n, len(rows), prefills, width, ntok, chunk, elapsed, peak, items)
        calls += 1
        count += len(rows)
        tokens += ntok
        physical += n
        i += n
        now = time.monotonic()
        if calls <= 3 or i == len(jobs) or now - tlog >= 25 or width > 6000:
            dt = max(now - started, 1e-6)
            eta = (len(jobs) - i) * dt / i / 3600
            print(
                f"[{phase}] {m} {count}/{goal} bs={n} in={width} prefills={prefills} "
                f"peak={peak:.1f}GiB {tokens / dt:.1f} tok/s batch={elapsed:.1f}s "
                f"elapsed={dt / 60:.1f}m stage_ETA~{eta:.2f}h",
                flush=True,
            )
            tlog = now
    check(count == goal, f"Unexpected {phase} total {count}/{goal}")
    print(f"[complete] {m} {phase} jobs={physical} batches={calls} rows={count}/{goal}")


def counts(db, m):
    total, n = db.execute(
        """select count(*),count(p.id) from jobs j left join pred p using(id)
                       where j.m=?""",
        (m,),
    ).fetchone()
    ll = db.execute("select count(*) from ll where m=?", (m,)).fetchone()[0]
    return total, n, ll


def work(db, m, mode, device_map="auto"):
    import torch

    cfg = verify(db, [m])
    ctx = cfg["contexts"][m]
    total, n, ll = counts(db, m)
    target = cfg["ll_model"]
    check(ll <= target, "Too many likelihood rows")
    gen = mode in ("run", "generate") and n < total
    score = mode in ("run", "likelihood") and ll < target
    print(f"[resume] {m} responses {n}/{total}, likelihood {ll}/{target}", flush=True)
    if mode == "likelihood":
        check(n == total, "Complete generation first")
    if not gen and not score:
        return
    check(device_map == "cpu" or torch.cuda.is_available(), "No visible CUDA GPU")
    torch.manual_seed(SEED)
    db.executescript(AUDIT_DDL)
    code = fh(HERE / "fast_engine.py")
    prior = {
        r[0] for r in db.execute("select distinct code_hash from fast_sessions where m=?", (m,))
    }
    check(
        not prior or prior == {code},
        "Different batching code recorded for this model. Use the same A100 bundle to resume.",
    )
    model, tok = engine.load_model(m, cfg, device_map)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    limits = Limits(m, model, ctx)
    print(
        f"[loaded] {m} {gpu} available={limits.gpu_budget / 2**30:.1f}GiB kv={limits.kv_bytes} B/token"
    )
    probes = smoke(db, m, model, tok, cfg, limits, gen, score)
    if limits.cap["ll"] == 1:
        limits.chunk = min(limits.chunk, 32)
    opts = dict(
        gpu=gpu,
        device_map=device_map,
        cap=limits.cap,
        chunk=limits.chunk,
        max_tokens=limits.max_tokens,
        logit_tokens=limits.logit_tokens,
        frozen_code=cfg["code"],
        timing="batch device wall time divided by effective batch size",
    )
    with db:
        sid = db.execute(
            """insert into fast_sessions(m,started_utc,code_hash,settings,checks)
           values(?,datetime('now'),?,?,?)""",
            (m, code, dump(opts), dump(probes)),
        ).lastrowid
    print("[batch settings]", dump(opts), flush=True)
    if gen:
        pending = generation_jobs(db, m, ctx)
        check(len(pending) == total - n, "Generation scheduling error")
        process(db, m, model, tok, limits, sid, "gen", pending, n, total)
        del pending
        release()
    if score:
        print("[ll] checking identical targets and missing cells", flush=True)
        jobs, copies = score_jobs(db, m, ctx)
        check(ll + len(copies) + sum(len(t.targets) for t in jobs) == target, "LL scheduling error")
        if copies:
            with db:
                db.executemany("insert into ll values(?,?,?,?,?,?,?,?)", copies)
                record(
                    db,
                    sid,
                    "reuse_ll",
                    0,
                    len(copies),
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    0.0,
                    [dump(v[1:5]) for v in copies],
                )
            ll += len(copies)
        print(f"[ll] {len(jobs)} distinct computations, {len(copies)} empty or previously scored")
        process(db, m, model, tok, limits, sid, "ll", jobs, ll, target)
    _, done, sc = counts(db, m)
    check(done == total and (mode == "generate" or sc == target), "Incomplete SQLite commit")
    del model, tok


def run_models(mode):
    want = os.environ.get("ONLY", "all").lower()
    chosen = [m for m in LLMS if want in {"all", m, envs()[m].lower()}]
    check(chosen, "ONLY must be qwen, gemma, mistral or all")
    # Lock all selected models before touching any GPU. Serial pilot uses these same locks.
    from contextlib import ExitStack

    with ExitStack() as stack:
        for m in chosen:
            lock = stack.enter_context((RUN / (m + ".lock")).open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"A pilot or run is still processing {m}. Wait for it to finish."
                ) from exc
        for m in chosen:
            db = conn()
            try:
                work(db, m, mode, os.environ.get("DEVICE_MAP", "auto"))
            finally:
                db.close()
                release()
        db = conn()
        try:
            status(db)
        finally:
            db.close()
@@FILE figures.py ceb498986a0cb87f67308f83c9763799946670adfc352ba5824bbbea3476101c
import numpy as np
import pandas as pd
from shared import LLMS, NAMES, SETS, P


def plots(stats, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import PercentFormatter

    folder.mkdir(exist_ok=True, parents=True)
    bg = "#FAF8F2"
    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": "#fffdf9",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.edgecolor": "black",
            "axes.linewidth": 1.2,
            "pdf.fonttype": 42,
            "text.color": "black",
        }
    )

    def finish(fig, name):
        for fmt in ("pdf", "png"):
            fig.savefig(folder / (name + "." + fmt), bbox_inches="tight", pad_inches=0.18, dpi=240)
        plt.close(fig)

    def heat(df, title, subtitle, index, val, order, labels, low, high, file, cmap="viridis"):
        fig, axs = plt.subplots(1, 3, figsize=(17, 6.6))
        fig.subplots_adjust(left=0.125, right=0.99, top=0.81, bottom=0.15, wspace=0.065)
        fig.text(0.017, 0.935, title, size=20, weight="bold")
        fig.text(0.017, 0.875, subtitle, size=12)
        scale = Normalize(low, high)
        col = plt.get_cmap(cmap)
        for i, (ax, m) in enumerate(zip(axs, LLMS)):
            sub = df[df.model == m]
            mat = (
                sub.pivot(index="setting", columns=index, values=val)
                .reindex(index=SETS, columns=order)
                .to_numpy(float)
            )
            ax.imshow(mat, cmap=col, norm=scale, aspect="auto", alpha=0.92)
            ax.set_title(NAMES[m], weight="bold", fontsize=13, pad=10)
            ax.set_xticks(np.arange(len(labels)), labels, fontsize=11)
            ax.set_yticks(
                np.arange(len(SETS)),
                [s.replace("CrossNER-", "CN · ") for s in SETS] if i == 0 else [""] * len(SETS),
            )
            ax.tick_params(length=0, pad=6)
            for (r, c), v in np.ndenumerate(mat):
                lum = np.dot(col(scale(v))[:3], [0.21, 0.72, 0.07]) if np.isfinite(v) else 1
                ax.text(
                    c,
                    r,
                    "—" if not np.isfinite(v) else f"{v:.2f}",
                    fontsize=10,
                    color="white" if lum < 0.48 else "black",
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=.13",
                        facecolor="black" if lum < 0.48 else "white",
                        alpha=0.16,
                        lw=0.6,
                        edgecolor="black",
                    ),
                )
            for line in (2.5, 7.5):
                ax.axhline(line, color="black", lw=1.35)
        fig.text(
            0.125,
            0.034,
            "CN = CrossNER.    — = undefined.    SciER has 16 evaluation documents.",
            size=10,
        )
        finish(fig, file)

    z = pd.read_csv(stats / "RQ1_quality.csv")
    heat(
        z,
        "Extraction quality across prompt conditions",
        "Mean record quality within each task. Rows use task-specific scoring rules.",
        "condition",
        "quality",
        list(P),
        list(P),
        0,
        1,
        "01_quality",
    )
    z = pd.read_csv(stats / "RQ2_correlations.csv")
    names = ["mpnet", "specter", "clip", "token_jaccard", "set_jaccard", "posix"]
    labels = ["MPNet", "SPECTER", "CLIP", "Token", "Set", "LL"]
    heat(
        z[z.target == "magnitude"],
        "Drift and the magnitude of quality changes",
        "Spearman correlation on valid adjacent transitions. Token and Set denote Jaccard distances. LL denotes the likelihood shift.",
        "metric",
        "rho",
        names,
        labels,
        -1,
        1,
        "02_correlations",
        "BrBG",
    )
    z = pd.read_csv(stats / "RQ3_detectors.csv")
    if "ap" not in z:
        z["ap"] = np.nan
    heat(
        z[z.event == "drop"],
        "Detection of quality losses",
        "Average precision on the same valid pairs within each row. A loss is a decrease of at least 0.10 in the task score.",
        "metric",
        "ap",
        names,
        labels,
        0,
        1,
        "03_detection",
    )
    df = pd.read_csv(stats / "RQ4_macro_family.csv")
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.9), sharey=True)
    fig.subplots_adjust(left=0.066, right=0.989, top=0.765, bottom=0.23, wspace=0.085)
    fig.text(
        0.015,
        0.929,
        "Transfer of review thresholds to held-out dataset families",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.015,
        0.864,
        "Equal-family averages. Points show thresholds calibrated for review budgets of 10%, 20% and 30%.",
        fontsize=12,
    )
    names = ["mpnet", "token_jaccard", "set_jaccard", "posix", "fusion"]
    labels = ["MPNet", "Token Jaccard", "Set Jaccard", "Likelihood", "MPNet + token"]
    handles = []
    xmax = max(0.45, min(1.0, df.review_rate.max() + 0.07))
    for j, (a, m) in enumerate(zip(axs, LLMS)):
        a.set(xlim=(0, xmax), ylim=(0, 1.02), xlabel="Observed share reviewed")
        a.set_title(NAMES[m], fontsize=13, weight="bold", pad=10)
        if not j:
            a.set_ylabel("Recall of quality losses")
        a.plot([0, 1], [0, 1], linestyle="--", color="#8c887f", lw=1.3, zorder=1)
        for i, metric in enumerate(names):
            v = df[
                (df.policy == "heldout_family") & (df.model == m) & (df.metric == metric)
            ].sort_values("budget")
            if not len(v):
                continue
            (line,) = a.plot(
                v.review_rate,
                v.recall,
                color=plt.cm.viridis(0.06 + 0.20 * i),
                marker="osD^P"[i],
                lw=2.2,
                ms=8,
                mec="black",
                mew=0.9,
                label=labels[i],
            )
            if not j:
                handles.append(line)
        for ax in (a.xaxis, a.yaxis):
            ax.set_major_formatter(PercentFormatter(1, decimals=0))
        a.grid(alpha=0.21)
    fig.legend(
        handles=handles,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        frameon=True,
        edgecolor="black",
    )
    finish(fig, "04_transfer")
@@FILE freeze.py fb2b85b26a729c0a1ec697f79264f62447b43409636b689ab67fffeb4c59cc95
import os
import time
from collections import Counter
from pathlib import Path

from inputs import cohort
from shared import (
    ALIASES,
    DDL,
    GENERIC,
    LIMIT,
    LLMS,
    OLD,
    ROOT,
    RUN,
    A,
    H,
    P,
    check,
    codeid,
    config,
    conn,
    dump,
    fh,
    lines,
    llpairs,
    model_proof,
    pack,
    paths,
    read,
    runtime,
    status,
    table,
    write,
)
from templates import context, tokenizer, windows

RUNNER = "c869dc168eddb18ae08c23cfa3c805905842c44d6b8e19bb3ff87cf216f13e30"


def old_data():
    bykey = {}
    p = ROOT / "manifests/experiment_jobs.jsonl"
    if p.exists():
        for j in lines(p):
            if j["phase"] != "main" or j["condition"] not in P:
                continue
            k = (j["model_id"], j["dataset"], j["split"], str(j["record_id"]), j["condition"])
            check(k not in bykey, "Duplicate legacy job")
            bykey[k] = j
    answers = {}
    files = list(sorted((ROOT / "outputs/generations").rglob("predictions.jsonl")))
    for path in files:
        for i, j in enumerate(lines(path), 1):
            if (
                j.get("phase") != "main"
                or j.get("status") not in ("ok", "invalid_json")
                or not isinstance(j.get("raw_output"), str)
            ):
                continue
            uid = j["job_id"]
            if uid in answers and answers[uid].get("raw_output") != j["raw_output"]:
                answers[uid] = {"conflict": True}
            elif uid not in answers:
                answers[uid] = dict(j, file=str(path), line=i)
    evidence = {}
    if os.environ.get("PROOF"):
        for q in lines(Path(os.environ["PROOF"])):
            check(q["job_id"] not in evidence, "Duplicate proof")
            evidence[q["job_id"]] = q
    runner = ROOT / "scripts/run_model_experiment.py"
    runner_ok = runner.exists() and fh(runner) == RUNNER
    meta = {}
    for m in LLMS:
        path = ROOT / "outputs/generations" / m / "run_metadata.json"
        if path.exists():
            meta[m] = read(path)
    return bykey, answers, evidence, runner_ok, meta


def compare(m, r, c, prompt, ids, budget, uid, legacy, proof, mode, tok):
    jobs, preds, extra, runner_ok, meta = legacy
    s = r["setting"]
    j = jobs.get((m, s, r["source_split"], r["record_id"], c))
    row = dict(
        id=uid,
        model=m,
        setting=s,
        record_id=r["record_id"],
        condition=c,
        prompt_match=0,
        eligible=0,
        reused=0,
        reason="no_manifest_job",
    )
    if not j:
        return row, None
    row["old_job_id"] = j["job_id"]
    row["prompt_match"] = int(
        j["prompt_sha256"] == H(prompt) and j["prompt_characters"] == len(prompt)
    )
    if not row["prompt_match"]:
        return dict(row, reason="prompt_changed"), None
    pred = preds.get(j["job_id"])
    if not pred or pred.get("conflict"):
        return dict(row, reason="missing_or_conflicting_prediction"), None
    fields = [
        "job_id",
        "phase",
        "dataset",
        "record_id",
        "model_id",
        "condition",
        "split",
        "prompt_sha256",
        "max_new_tokens",
    ]
    if (
        any(str(pred.get(k)) != str(j[k]) for k in fields)
        or pred.get("prompt_tokens") != len(ids)
        or budget != j["max_new_tokens"]
    ):
        return dict(row, reason="prediction_metadata_mismatch"), None
    row.update(old_file=pred["file"], line=pred["line"], raw_sha256=H(pred["raw_output"]))
    cert = extra.get(j["job_id"], {})
    ok = (
        cert.get("model_sha256") == proof["sha256"]
        and cert.get("prefix_ids_sha256") == H(ids)
        and cert.get("raw_sha256") == row["raw_sha256"]
        and cert.get("do_sample") is False
        and cert.get("num_beams") == 1
        and cert.get("max_new_tokens") == budget
        and cert.get("dtype") == "bfloat16"
        and cert.get("eos_token_id") == tok.eos_token_id
        and cert.get("pad_token_id") == tok.pad_token_id
    )
    md = meta.get(m, {})
    compatible = (
        runner_ok
        and md.get("model_id") == m
        and md.get("model_path")
        and str(Path(md["model_path"]).resolve()) == proof["path"]
    )
    row.update(
        eligible=int(ok),
        reason="verified" if ok else ("metadata_only" if compatible else "unverified_history"),
    )
    origin = "legacy_verified" if ok else "legacy_metadata"
    if mode == "never" or not (ok or (mode == "compatible" and compatible)):
        return row, None
    row["reused"] = 1
    raw = pred["raw_output"]
    seq = tok.encode(raw, add_special_tokens=False, verbose=False)
    if len(seq) > budget:
        return dict(row, reused=0, reason="retokenization_overflow"), None
    return row, (uid, raw, pack(seq), "legacy_stop_unknown", None, origin)


def freeze():
    if (RUN / "run.sqlite").exists():
        db = conn()
        prev = config(db)
        print(
            "[saved settings] reuse",
            prev["reuse"],
            "CUAD cap",
            prev["cuad_context_cap"],
            "contexts",
            prev["contexts"],
        )
        if os.environ.get("REUSE") and os.environ["REUSE"] != prev["reuse"]:
            raise ValueError(
                "This frozen RUN uses a different REUSE. Use the original value or a fresh RUN."
            )
        print(
            "[frozen] using saved cohort, prompts, weights and decoding. Use a new RUN to change the design."
        )
        status(db)
        db.close()
        return
    RUN.mkdir(parents=True, exist_ok=True)
    records, specs, audit, changes = cohort()
    check(
        len(records) == 1417 and sum(r["ablation"] for r in records) == 160, "Design totals differ"
    )
    modelpaths = paths()
    ctx = int(os.environ.get("CTX", "32768"))
    reuse = os.environ.get("REUSE", "verified")
    check(
        reuse in ("verified", "compatible", "never"), "REUSE must be verified, compatible or never"
    )
    check(ctx >= 2048, "CTX is too small")
    data = RUN / "manifests"
    data.mkdir(exist_ok=True)
    table(
        data / "selection_changes.csv",
        changes,
        ["setting", "split", "action", "record_id", "text_sha256"],
    )
    write(data / "input_audit.json", audit)
    write(data / "training_demos_and_schemas.json", specs)
    print("[freeze] hashing six local models. This can take several minutes.")
    proofs = {}
    for m, p in modelpaths.items():
        proofs[m] = model_proof(p)
        print(m, p, proofs[m]["sha256"][:16])
    toks = {m: tokenizer(modelpaths[m]) for m in LLMS}
    contexts = {m: context(tok, modelpaths[m], ctx) for m, tok in toks.items()}
    old = old_data()
    runtime_info = runtime()
    conf = dict(
        cuad_context_cap=int(os.environ.get("CUAD_CTX", "16384")),
        design=GENERIC,
        code=codeid(),
        models=proofs,
        contexts=contexts,
        reuse=reuse,
        runtime=runtime_info,
        legacy_renderer_sha256=fh(ROOT / "scripts/psl_common.py"),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    t = RUN / "building.sqlite"
    if t.exists():
        t.unlink()
    db = conn(t)
    db.executescript(DDL)
    reuse_rows, roster, gaps = [], [], []
    logical = Counter()
    nll = 0
    aliases = []
    emit = data / "experiment_jobs.jsonl"
    raw = data / "prompts.jsonl.gz"
    import gzip

    with (
        emit.open("w", encoding="utf-8") as mf,
        gzip.open(raw, "wt", encoding="utf-8", compresslevel=2) as pf,
    ):
        for ii, r in enumerate(records, 1):
            s, sp, k = r["setting"], r["partition"], r["k"]
            budget = LIMIT.get(s, 768)
            db.execute(
                "insert into records values(?,?,?,?,?,?,?,?)",
                (k, s, sp, r["record_id"], r["grp"], int(r["ablation"]), 0, pack(r)),
            )
            for w, (lo, hi, results) in enumerate(windows(r, specs, toks, contexts)):
                nll += len(llpairs(sp))
                for m, ts in results.items():
                    if "A5" in ts:
                        gap = len(ts["A5"][1]) - len(ts["P6"][1])
                        gaps.append(dict(model=m, k=k, w=w, token_gap=gap))
                    for c, (prompt, ids) in ts.items():
                        uid = H([k, m, c, w])[:32]
                        if w == 0:
                            logical["ablation" if c in A else sp] += 1
                        db.execute(
                            "insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                uid,
                                k,
                                m,
                                c,
                                w,
                                lo,
                                hi,
                                budget,
                                len(ids),
                                H(prompt),
                                H(ids),
                                pack(prompt),
                                pack(ids),
                            ),
                        )
                        job = dict(
                            job_id=uid,
                            unit=k,
                            setting=s,
                            record_id=r["record_id"],
                            group_id=r["grp"],
                            model_id=m,
                            condition=c,
                            partition=sp,
                            source_split=r["source_split"],
                            window=w,
                            start=lo,
                            end=hi,
                            max_new_tokens=budget,
                            prompt_tokens=len(ids),
                            prompt_sha256=H(prompt),
                            prefix_ids_sha256=H(ids),
                            model_sha256=proofs[m]["sha256"],
                            origin="new",
                        )
                        if s in OLD and sp == "evaluation":
                            result, a = compare(
                                m, r, c, prompt, ids, budget, uid, old, proofs[m], reuse, toks[m]
                            )
                            reuse_rows.append(result)
                            if a:
                                db.execute("insert into pred values(?,?,?,?,?,?)", a)
                                job["origin"] = a[-1]
                        if r["ablation"] and c in ALIASES.values():
                            aliases.append(
                                dict(
                                    job_id=uid,
                                    k=k,
                                    m=m,
                                    window=w,
                                    alias="A0" if c == "P3" else "A1",
                                    source=c,
                                    sha256=H(prompt),
                                )
                            )
                        mf.write(dump(job) + "\n")
                        pf.write(dump(dict(job_id=uid, prompt=prompt)) + "\n")
            db.execute("update records set nwin=? where k=?", (w + 1, k))
            roster.append(
                dict(
                    k=k,
                    setting=s,
                    partition=sp,
                    rid=r["record_id"],
                    source_split=r["source_split"],
                    group_id=r["grp"],
                    windows=w + 1,
                    ablation=int(r["ablation"]),
                    text_sha256=H(r["input_text"]),
                    question_sha256=H(r.get("question", "")),
                    record_sha256=H(r),
                )
            )
            if ii % 50 == 0 or ii == len(records):
                db.commit()
                print(
                    f"[materialize] {ii}/{len(records)}  logical={sum(logical.values())}  teacher-forced/model={nll}"
                )
    check(dict(logical) == dict(evaluation=19926, calibration=5580, ablation=2400), str(logical))
    n = db.execute("select count(*) from jobs").fetchone()[0]
    nr = db.execute("select count(*) from pred").fetchone()[0]
    table(data / "reuse_audit.csv", reuse_rows)
    table(data / "sample.csv", roster)
    table(data / "aliases.csv", aliases)
    table(data / "A5_length_gap.csv", gaps)
    costs = []
    for row in db.execute("""select s,split,m,case when c like 'A%' then 'ablation' else 'main' end block,count(*) n,
             sum(ninput) input_tokens, max(ninput) max_input, sum(budget) output_cap from records join jobs using(k) group by s,split,m,block"""):
        costs.append(dict(row))
    table(data / "costs.csv", costs)
    conf.update(
        logical=dict(logical),
        generation_calls=n,
        reused=nr,
        remaining=n - nr,
        ll_model=nll,
        manifest_sha256=fh(emit),
        schemas_sha256=fh(data / "training_demos_and_schemas.json"),
        sample_sha256=fh(data / "sample.csv"),
        ablation_alias_rows=len(aliases),
    )
    db.execute("insert into meta values(?)", (dump(conf),))
    db.commit()
    check(db.execute("pragma integrity_check").fetchone()[0] == "ok", "SQLite integrity error")
    db.close()
    write(data / "protocol.json", conf)
    os.replace(t, RUN / "run.sqlite")
    print(
        "[frozen]",
        dict(logical),
        "physical",
        n,
        "reuse",
        nr,
        "new",
        n - nr,
        "teacher-forced",
        3 * nll,
    )
    print("[legacy]", Counter(x["reason"] for x in reuse_rows))
    print("[contexts]", contexts, "max |A5-P6| tokens", max(abs(i["token_gap"]) for i in gaps))
    print("[out]", RUN)
@@FILE inputs.py f5cae86174c92bde035045bae19ab92a86465f9b1acff692f86bff7d293988b6
"""Cohort adapter for the existing EXTENDED_V2 preparation."""

import itertools
import os
import sys
from collections import defaultdict

from shared import (
    CROSS,
    NAMES,
    NEW,
    OLD,
    ROOT,
    SETS,
    V2,
    H,
    N,
    P,
    check,
    fprint,
    key,
    lines,
    read,
    seed,
)


def bio(s, split, index, tokens, tags):
    check(len(tokens) == len(tags) > 0, "Invalid token/tag alignment")
    ents = []
    start = None
    label = None
    repairs = 0
    for i, t in enumerate([*tags, "O"]):
        if t != "O":
            check(isinstance(t, str) and t[:2] in ("B-", "I-"), f"Unexpected tag {t}")
        if start is not None and t != "I-" + label:
            ents.append(dict(start=start, end=i, type=label, text=" ".join(tokens[start:i])))
            start = None
        if t != "O" and start is None:
            start = i
            label = t[2:]
            repairs += t.startswith("I-")
    rid = f"{s.split('-')[-1]}:{split}:{int(index):07d}" if s in CROSS else f"finer:{split}:{index}"
    return dict(
        setting=s,
        source_split=split,
        record_id=rid,
        group_id=rid,
        input_text=" ".join(tokens),
        tokens=tokens,
        gold={"entities": ents, "relations": []},
        bio_repairs=repairs,
    )


def cross(s, split):
    domain = s.split("-")[-1]
    path = ROOT / "datasets_ext/crossner/ner_data" / domain / (split + ".txt")
    ts, ys = [], []
    i = 0
    with path.open(encoding="utf-8-sig") as f:
        for line in itertools.chain(f, [""]):
            if line.strip():
                parts = line.split()
                check(len(parts) == 2, f"Expected token + BIO tag in {path}: {line!r}")
                ts.append(parts[0])
                ys.append(parts[1])
            elif ts:
                r = bio(s, split, i, ts, ys)
                r["source_file"] = str(path.relative_to(ROOT))
                yield r
                i += 1
                ts, ys = [], []


def strat(rows, n, namespace):
    def order(r):
        return len(r["input_text"]), len(r["gold"]["entities"]), H(r["record_id"])

    a = sorted(rows, key=order)
    out = []
    for i in range(4):
        b = a[i * len(a) // 4 : (i + 1) * len(a) // 4]
        out += sorted(b, key=lambda r: H(f"42|{namespace}:{i}|{r['record_id']}"))[
            : n // 4 + (i < n % 4)
        ]
    check(len(out) == n, "Insufficient candidates " + namespace)
    return out


def visible(r):
    return fprint(r["input_text"])


def src_group(r):
    s = r["setting"]
    if s in CROSS or (s == "FiNER-139" and not r.get("filing_id")):
        return "content:" + visible(r)
    return str(r.get("filing_id") or r["group_id"])


def disjoint(r, rows):
    return all(src_group(r) != src_group(v) and visible(r) != visible(v) for v in rows)


def prepare_cuad(D, C, E, notes):
    # The train format repeats a question per answer. Merge all offsets before using it.
    raw = read(ROOT / "datasets_ext/cuad/train_separate_questions.json")["data"]
    merged = {}
    for d in raw:
        for p in d["paragraphs"]:
            h = H(p["context"])
            for q in p["qas"]:
                u = (d["title"], h, q["question"])
                v = merged.setdefault(u, {})
                for a in q["answers"]:
                    t = a["text"]
                    l = a["answer_start"]
                    check(p["context"][l : l + len(t)] == t, "CUAD offset mismatch")
                    v[l, t] = dict(text=t, start_char=l, end_char=l + len(t))

    def fix(r):
        k = (r["contract_title"], H(r["input_text"]), r["question"])
        check(k in merged, f"CUAD question missing {k}")
        r["gold"]["answers"] = list(merged[k].values())
        r["is_impossible"] = not r["gold"]["answers"]
        return k

    # Eliminate duplicate demonstrations created by train_separate_questions.
    def unique_demos():
        seen = set()
        held = {r["contract_title"] for r in C + E}
        held_text = {visible(r) for r in C + E}
        for r in D:
            k = fix(r)
            if k not in seen and k[0] not in held and visible(r) not in held_text:
                seen.add(k)
                yield r
        for d in sorted(raw, key=lambda v: len(v["paragraphs"][0]["context"])):
            if d["title"] in held:
                continue
            for para in d["paragraphs"]:
                text = para["context"]
                if fprint(text) in held_text:
                    continue
                for q in para["qas"]:
                    k = (d["title"], H(text), q["question"])
                    if k in seen or not merged[k]:
                        continue
                    seen.add(k)
                    yield dict(
                        setting="CUAD",
                        input_text=text,
                        record_id="cuad:demo:" + H(k)[:20],
                        group_id="cuad:" + H(k[0])[:20],
                        question=q["question"],
                        contract_title=k[0],
                        source_split="train",
                        gold={"answers": list(merged[k].values())},
                    )

    D[:] = list(itertools.islice(unique_demos(), 3))
    orig = list(C)
    C.clear()
    seen = set()
    ev_titles = {r["contract_title"] for r in E}
    ev_texts = {visible(r) for r in E}
    dm_titles = {r["contract_title"] for r in D}
    dm_texts = {visible(r) for r in D}
    for r in D:
        fix(r)

    def accept(r):
        k = fix(r)
        if (
            k not in seen
            and k[0] not in ev_titles | dm_titles
            and visible(r) not in ev_texts | dm_texts
        ):
            seen.add(k)
            C.append(r)

    for r in orig:
        accept(r)
    if len(C) < len(orig):
        for d in raw:
            if len(C) >= len(orig):
                break
            if d["title"] not in {r["contract_title"] for r in orig}:
                continue
            for p in d["paragraphs"]:
                for q in p["qas"]:
                    if len(C) >= len(orig):
                        break
                    rid = "cuad:merged:" + H([d["title"], H(p["context"]), q["question"]])[:20]
                    accept(
                        dict(
                            record_id=rid,
                            setting="CUAD",
                            source_split="train",
                            gold={},
                            input_text=p["context"],
                            group_id="cuad:" + H(d["title"])[:20],
                            question=q["question"],
                            contract_title=d["title"],
                            source_question_id=q["id"],
                        )
                    )
    check(len(C) == len(orig), "Could not replace a duplicate CUAD calibration question")
    notes["cuad_train_qas_regrouped"] = True
    notes["cuad_calibration_replacements"] = len(
        set(r["record_id"] for r in orig) - set(r["record_id"] for r in C)
    )
    for r in C + E + D:
        for a in r["gold"]["answers"]:
            check(
                r["input_text"][a["start_char"] : a["end_char"]] == a["text"],
                "Incorrect CUAD offset",
            )
    check(len({(r["group_id"], r["question"]) for r in E}) == len(E), "Duplicate CUAD test QA")


def finer(D, C, E, notes):
    root = ROOT / "datasets_ext/finer139"
    mapping = os.environ.get("FINER_GROUPS")
    groups = read(mapping) if mapping else {}
    notes["finer_cluster"] = (
        "filing" if mapping else "source row grouped by identical text; filing ID unavailable"
    )
    wanted = {r["record_id"]: r for r in D + C + E}
    check(len(wanted) == len(D + C + E), "duplicate FiNER ID")
    count = 0
    for split, rs in (("test", E), ("validation", C), ("train", D)):
        left = {r["record_id"] for r in rs}
        for v in lines(root / (split + ".jsonl")):
            rid = f"finer:{split}:{v['id']}"
            if rid not in left:
                continue
            r = wanted[rid]
            orig = bio("FiNER-139", split, v["id"], v["tokens"], v["ner_tags"])
            check(r["input_text"] == orig["input_text"], "FiNER source changed: " + rid)
            r.update(orig)
            if mapping:
                check(
                    str(v["id"]) in groups
                    and str(groups[str(v["id"])]).strip()
                    and groups[str(v["id"])] is not None,
                    "Missing FiNER filing " + rid,
                )
                r["filing_id"] = str(groups[str(v["id"])])
            left.remove(rid)
            count += 1
            if not left:
                break
        check(not left, f"FiNER missing {left}")
    check(count == len(wanted), "FiNER source count mismatch")
    # Keep evaluation fixed. If a text or filing crosses splits, refill from the same
    # source split only. No decision here can depend on an LLM prediction.
    for arr, split in [(C, "validation"), (D, "train")]:
        held = E if split == "validation" else E + C
        bad = [i for i, r in enumerate(arr) if not disjoint(r, held)]
        if not bad:
            continue
        notes["finer_replacements_" + split] = len(bad)
        for v in lines(root / (split + ".jsonl")):
            x = bio("FiNER-139", split, v["id"], v["tokens"], v["ner_tags"])
            if mapping:
                if not groups.get(str(v["id"])):
                    continue
                x["filing_id"] = str(groups[str(v["id"])])
            if split == "train" and (not x["gold"]["entities"] or len(x["input_text"]) > 5000):
                continue
            if disjoint(x, held + arr):
                arr[bad.pop(0)] = x
                if not bad:
                    break
        check(not bad, "Insufficient independent FiNER reserve")
    return count


def legacy(s, D, C, E, old):
    part = {"SciERC": "scierc", "EBM-NLP": "ebm_nlp", "SciER": "scier/sentence"}[s]
    demo = old["datasets"][s]
    ids = {str(i["record_id"]) for i in demo}
    train = ROOT / "data/normalized" / part / "train.jsonl"
    rows = {str(x["record_id"]): x for x in lines(train) if str(x["record_id"]) in ids}
    D.clear()
    for x in demo:
        r = rows[str(x["record_id"])]
        check(
            r["input_text"] == x["input_text"] and r.get("split", "train") == "train",
            "Legacy demo mismatch",
        )
        D.append(
            dict(
                x,
                setting=s,
                group_id=str(r.get("document_id", r["record_id"])),
                source_split="train",
            )
        )
    if s == "EBM-NLP":
        full = list(lines(train.parent / "test.jsonl"))
        ev = {str(r["record_id"]): r["input_text"] for r in full}
        check(all(ev[str(r["record_id"])] == r["input_text"] for r in E), "EBM subset mismatch")
        E[:] = [dict(r, setting=s, source_split="test", group_id=str(r["record_id"])) for r in full]
        if any(not disjoint(r, D + E) for r in C):
            need = len(C)
            C[:] = [r for r in C if disjoint(r, D + E)]
            for r in lines(train):
                if len(C) >= need:
                    break
                x = dict(r, setting=s, group_id=str(r["record_id"]), source_split="train")
                if disjoint(x, D + E + C):
                    C.append(x)
    return demo


def audit_v2():
    paths = V2 / "manifests"
    got = {}
    for s in SETS:
        for sp in ("evaluation", "calibration"):
            for r in lines(N / s / (sp + ".jsonl")):
                k = (s, sp, str(r["record_id"]))
                check(k not in got and r["setting"] == s, "Duplicate/wrong V2 record " + str(k))
                got[k] = H(r["input_text"])
    seen = set()
    for j in lines(paths / "experiment_jobs.jsonl"):
        k = (j["setting"], j["split"], str(j["record_id"]))
        check(
            got.get(k) == j["text_sha256"]
            and j["model_id"] in NAMES.values()
            and j["condition"] in P,
            "V2 job mismatch " + str(k),
        )
        seq = (k, j["model_id"], j["condition"])
        check(seq not in seen, "Duplicate V2 model/condition")
        seen.add(seq)
    check(len(seen) == 18 * len(got), "V2 core grid incomplete")
    return len(seen)


def cohort():
    sys.path.insert(0, str(ROOT / "scripts"))
    import psl_common as oldcode

    notes = {"previous_jobs": audit_v2()}
    allschemas = read(V2 / "manifests/task_schemas.json")
    old = read(ROOT / "manifests/demo_manifest.json")
    records = []
    specs = {}
    deltas = []
    for s in SETS:
        D, C, E = [
            list(lines(N / s / (sp + ".jsonl"))) for sp in ("demos", "calibration", "evaluation")
        ]
        before = [{(str(r["record_id"]), H(r["input_text"])) for r in rs} for rs in (D, C, E)]
        spec = dict(allschemas[s])
        if s in OLD:
            legacy(s, D, C, E, old)
            spec = {
                "entity_types": oldcode.DATASET_SPECS[s]["entity_types"],
                "relation_types": old["relation_types"][s],
            }
            for r in C + E:
                gold = oldcode.compact_gold(r)
                for k in ("entities", "relations"):
                    check(
                        len(gold[k]) == len(r["gold"].get(k, [])),
                        f"Missing legacy gold {r['record_id']} {k}",
                    )
                r["gold"] = gold
        elif s in CROSS:
            tr, dev, te = [list(cross(s, x)) for x in ("train", "dev", "test")]
            spec["entity_types"] = sorted({e["type"] for r in tr for e in r["gold"]["entities"]})
            E = strat(te, 100, s + ":evaluation")
            held = {visible(r) for r in E}
            C = strat([r for r in dev if visible(r) not in held], 30, s + ":calibration")
            held.update(visible(r) for r in C)
            candidates = sorted(
                [r for r in tr if visible(r) not in held and r["gold"]["entities"]],
                key=lambda r: (len(r["input_text"]), H("42|" + s + ":demo|" + r["record_id"])),
            )
            D = candidates[:3]
            notes[s] = dict(
                train=len(tr),
                dev=len(dev),
                test=len(te),
                hash_tokens=sum(t == "#" for r in dev + te for t in r["tokens"]),
            )
        elif s == "FiNER-139":
            finer(D, C, E, notes)
            check(len(spec["entity_types"]) > 0, "Empty FiNER schema")
        elif s == "CUAD":
            prepare_cuad(D, C, E, notes)
        elif s == "DocRED":
            spec["rel_info"] = read(ROOT / "datasets_ext/docred/rel_info.json")
            check(set(spec["relation_types"]) == set(spec["rel_info"]), "DocRED label map changed")
            for r in C + E + D:
                check(
                    r["source_split"] == ("train_annotated" if r in D else "dev"),
                    "Unlabelled DocRED split",
                )
                r["clusters"] = r["gold"].pop("entity_clusters")
                ids = {c["id"] for c in r["clusters"]}
                for e in r["gold"]["relations"]:
                    check(
                        e["head"] in ids and e["tail"] in ids and e["type"] in spec["rel_info"],
                        "Bad DocRED triple",
                    )
                    e.pop("evidence", None)
        for sp, arr, prev in zip(("demos", "calibration", "evaluation"), (D, C, E), before):
            after = {(str(r["record_id"]), H(r["input_text"])) for r in arr}
            for lab, changed in (("removed", prev - after), ("added", after - prev)):
                for rid, h in sorted(changed):
                    deltas.append(
                        dict(setting=s, split=sp, action=lab, record_id=rid, text_sha256=h)
                    )
            check(len(after) == len(arr), f"Duplicate record {s}/{sp}")
        for a, b in ((D, C), (C, E), (D, E)):
            for func in (src_group, visible):
                overlap = set(map(func, a)) & set(map(func, b))
                check(not overlap, f"Leakage {s}: {list(overlap)[:3]} between partitions")
        check(
            len(D) == 3
            and len(C) == (10 if s == "SciER" else 30)
            and len(E) == {"EBM-NLP": 191, "SciER": 16}.get(s, 100),
            f"Unexpected cohort {s} {len(D)}/{len(C)}/{len(E)}",
        )
        for r in D:
            check(r["source_split"] in ("train", "train_annotated"), "Non-training demo " + s)
        if s in CROSS or s == "FiNER-139":
            unseen = sorted(
                {e["type"] for r in E + C for e in r["gold"]["entities"]}
                - set(spec["entity_types"])
            )
            notes.setdefault("unseen_types", {})[s] = unseen
        # No record-local type inventory (possibly derived from gold) is used as a prompt schema.
        specs[s] = {"spec": spec, "demos": D}
        ab = set()
        if s in NEW:
            ordered = sorted(E, key=lambda r: seed("ablation", s, r["record_id"]))
            # Prefer independent clusters, then replenish from the remaining rows.
            grouped = {}
            for r in ordered:
                grouped.setdefault(src_group(r), r["record_id"])
            ab = set(
                list(dict.fromkeys([*grouped.values(), *[r["record_id"] for r in ordered]]))[:20]
            )
        for sp, arr in (("evaluation", E), ("calibration", C)):
            for r in arr:
                rid = str(r["record_id"])
                check(r["input_text"].strip(), f"Empty input {rid}")
                r.update(
                    k=key(s, sp, rid),
                    grp=src_group(r),
                    record_id=rid,
                    ablation=(sp == "evaluation" and rid in ab),
                    partition=sp,
                )
                records.append(r)
        print(f"[cohort] {s:21} eval={len(E)} cal={len(C)} ablation={len(ab)}")
    notes["duplicates_across_settings"] = []
    text_sets = defaultdict(set)
    for r in records:
        text_sets[visible(r)].add((r["setting"], r["partition"]))
    for h, v in text_sets.items():
        if len(v) > 1:
            notes["duplicates_across_settings"].append([h, sorted(v)])
    # Filter overlaps across settings from the source calibration pool during transfer.
    return records, specs, notes, deltas
@@FILE main.py dd28a85c226452d776f45f57e5cafd006e67f573670b29ec576273159f6d4ce2
"""Entry point. See README.md for commands and estimands."""

import argparse
import csv
import fcntl
import os
import sys
from pathlib import Path

from shared import (
    ENC,
    HERE,
    ROOT,
    RUN,
    H,
    check,
    conn,
    dump,
    fh,
    jsonl,
    paths,
    read,
    runtime,
    status,
    table,
    unpack,
    verify,
    write,
)


def check_packages():
    import accelerate
    import matplotlib
    import numpy
    import pandas
    import scipy
    import torch

    print(
        "[runtime]",
        sys.executable,
        runtime(),
        "accelerate",
        accelerate.__version__,
        "cuda",
        torch.cuda.is_available(),
    )
    print(
        "[analysis]",
        scipy.__version__,
        pandas.__version__,
        numpy.__version__,
        matplotlib.__version__,
    )


def exports(db):
    dest = RUN / "exports"
    dest.mkdir(exist_ok=True)

    def predictions():
        for r in db.execute("""select j.id,k,s,split,rid,m,c,w,sha,tsha,ninput,budget,raw,p.ids,stop,seconds,origin
                          from jobs j join records using(k) join pred p using(id) order by j.rowid"""):
            d = dict(r)
            d["output_ids"] = unpack(d.pop("ids"))
            yield d

    jsonl(dest / "predictions.jsonl", predictions())
    q = db.execute("""select a.m model,r.s setting,r.split,r.rid record_id,a.k,a.w,a.src source_condition,
        a.tgt target_condition,a.n response_tokens,a.total sum_logprob,a.total/nullif(a.n,0) mean_logprob,
        abs(a.total-b.total)/nullif(a.n,0) abs_shift,a.seconds
        from ll a join ll b on a.m=b.m and a.k=b.k and a.w=b.w and b.src=a.tgt and b.tgt=a.tgt
        join records r on a.k=r.k order by a.m,a.k,a.w,a.src,a.tgt""")
    p = dest / "posix_pair_logprobs.csv"
    with p.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in q.description])
        w.writerows(q)
    os.replace(p.with_suffix(".tmp"), p)
    print("[export]", dest)


def analysis():
    import torch
    from metrics import embed, measure, pair_data
    from stats import B, analyze

    check(B >= 10, "BOOT must be >=10 (default 2000)")
    db = conn()
    check(
        status(db),
        "Analysis requires all generations and all scheduled likelihood scores. Resume using run.",
    )
    conf = verify(db, ENC)
    man = RUN / "manifests"
    check(
        fh(man / "training_demos_and_schemas.json") == conf["schemas_sha256"],
        "Frozen schema changed",
    )
    specs = read(man / "training_demos_and_schemas.json")
    print("[evaluate] strict parsing, exact and partial F1")
    rows, outputs, vocab = measure(db, specs)
    check(len(rows) == 27906, "Incomplete model responses")
    print("[evaluation] unique field strings", len(vocab))
    emb, logs = {}, {}
    device = os.environ.get("EMBED_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    for e in ENC:
        ref = conf["models"][e]
        emb[e], logs[e] = embed(
            e, Path(ref["path"]), vocab, ref, device, int(os.environ.get("FAST_EMBED_BATCH", "128"))
        )
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    work = RUN / "reports" / stamp
    out = work / "STATS"
    out.mkdir(parents=True)
    sessions = []
    if db.execute(
        "select 1 from sqlite_master where type='table' and name='fast_sessions'"
    ).fetchone():
        sessions = [dict(r) for r in db.execute("select * from fast_sessions order by sid")]
        for name in ("fast_sessions", "fast_batches", "fast_items"):
            with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                cursor = db.execute("select * from " + name + " order by rowid")
                w = csv.writer(stream)
                w.writerow([c[0] for c in cursor.description])
                w.writerows(cursor)
    print("[metrics] adjacent, all unordered, PSS and ablation contrasts")
    parts = pair_data(db, outputs, specs, vocab, emb)
    print("[bootstrap] draws", B)
    analyze(db, out, rows, *parts, specs)
    exports(db)
    from figures import plots

    plots(out, work / "FIGURES")
    write(
        work / "audit.json",
        dict(
            boot=B,
            fast_sessions=sessions,
            physical_generations=db.execute("select count(*) from pred").fetchone()[0],
            likelihood_cells=db.execute("select count(*) from ll").fetchone()[0],
            timing="latency for fully serial fresh requests only. amortized_seconds allocates batch time evenly.",
            hash=conf["manifest_sha256"],
            embeddings=logs,
            models=conf["runtime"],
            analysis_version=H([fh(HERE / x) for x in ("metrics.py", "stats.py", "figures.py")]),
            records=len(rows),
            unordered_pairs=len(parts[0]),
            model_units=len(parts[1]),
            ablation_pairs=len(parts[3]),
            valid=sum(r["valid"] for r in rows),
            missing_ll=db.execute("select count(*) from ll where n=0").fetchone()[0],
        ),
    )
    db.close()
    # Link only complete reports. Never replace a real directory.
    for name in ("STATS", "FIGURES", "LATEST"):
        lnk = RUN / name
        check(
            not lnk.exists() or lnk.is_symlink(),
            f"Unexpected directory {lnk}. Report already saved at {work}.",
        )
        tmp = RUN / ("." + name + ".new")
        if tmp.is_symlink():
            tmp.unlink()
        dest = work / name if name != "LATEST" else work
        tmp.symlink_to(dest.relative_to(RUN), target_is_directory=True)
        os.replace(tmp, lnk)
    print("[DONE]", work)
    print("[stats]", RUN / "STATS", "[figures]", RUN / "FIGURES")


def pilot_summary():
    import torch
    from metrics import embed, parse

    db = conn()
    cfg = verify(db, ENC)
    specs = read(RUN / "manifests/training_demos_and_schemas.json")
    rows = []
    for q in db.execute("""select r.s,r.k,r.body,j.m,j.c,j.ninput,p.* from records r join jobs j using(k)
                   join pred p using(id) where split='calibration' and w=0 and c in ('P5','P6')
                   and r.k=(select min(x.k) from records x where x.s=r.s and x.split='calibration') order by s,m,c"""):
        x, j, error = parse(unpack(q["body"]), [q["raw"]], specs[q["s"]]["spec"])
        rows.append(
            dict(
                setting=q["s"],
                unit=q["k"],
                model=q["m"],
                condition=q["c"],
                prompt_tokens=q["ninput"],
                output_tokens=len(unpack(q["ids"])),
                seconds=q["seconds"],
                stop=q["stop"],
                json_valid=j,
                schema_valid=int(x is not None),
                error=error,
            )
        )
    table(RUN / "pilot.csv", rows)
    print(
        "[pilot] schema valid",
        sum(q["schema_valid"] for q in rows),
        "/",
        len(rows),
        "first windows only",
    )
    for e in ENC:
        ref = cfg["models"][e]
        vec, _ = embed(
            e,
            Path(ref["path"]),
            ["entity", "directed relation"],
            ref,
            os.environ.get("EMBED_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"),
            2,
        )
        print("[pilot] encoder", e, "shape", vec.shape)
    db.close()


def bundle_results():
    import zipfile

    run = RUN / "LATEST"
    check((run / "audit.json").is_file(), "No completed report to package")
    target = run / "RQ_summary.zip"
    files = (
        list((run / "STATS").glob("RQ*.csv"))
        + list((run / "FIGURES").glob("*.pdf"))
        + [run / "audit.json", run / "STATS/likelihood_and_PSS.csv"]
    )
    with zipfile.ZipFile(target.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            if p.name == "RQ3_fusion_predictions.csv":
                continue
            z.write(p, p.relative_to(run).as_posix())
    os.replace(target.with_suffix(".tmp"), target)
    print("[local summary]", target.resolve())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices="check freeze pilot run generate likelihood analyze figures status export summary all".split(),
    )
    stage = parser.parse_args().stage
    print("[stage]", stage, "[root]", ROOT, "[run]", RUN)
    if stage in ("all", "analyze"):
        for key in ("CPU_WORKERS", "FAST_EMBED_BATCH"):
            check(int(os.environ.get(key, "1")) > 0, key + " must be positive")
    if stage == "check":
        check_packages()
        for k, v in paths().items():
            print("[model]", k, v)
        from inputs import cohort

        records, _, audit, changes = cohort()
        print("[cohort]", len(records), "changes", len(changes))
        print("[audit]", dump(audit)[:2500])
        return
    if stage in ("freeze", "pilot", "all", "run", "generate"):
        import freeze

        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN / "freeze.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if not (RUN / "run.sqlite").exists():
                check(
                    stage in ("freeze", "pilot"),
                    f"Missing {RUN}/run.sqlite. Check RUN. For a new experiment use freeze or pilot explicitly.",
                )
                check_packages()
            freeze.freeze()
        if stage == "freeze":
            return
    check((RUN / "run.sqlite").is_file(), f"Missing frozen job database in {RUN}")
    if stage in ("status", "export"):
        db = conn()
        full = status(db)
        if (
            stage == "status"
            and db.execute(
                "select 1 from sqlite_master where type='table' and name='fast_batches'"
            ).fetchone()
        ):
            for r in db.execute("""select m,phase,count(*) as batches,sum(rows_written) as written,
                     avg(batch_size) as mean_bs,max(batch_size) as max_bs,
                     sum(output_tokens)/nullif(sum(seconds),0) as rate,max(peak_alloc_gib) peak
                     from fast_batches join fast_sessions using(sid) where phase in ('gen','ll')
                     group by m,phase order by m,phase"""):
                print(
                    f"[{r['phase']}] {r['m']} batches={r['batches']} saved={r['written']} "
                    f"mean_bs={r['mean_bs']:.1f} max_bs={r['max_bs']} "
                    f"{(r['rate'] or 0):.1f} tok/s peak={r['peak']:.1f}GiB"
                )
        if stage == "export":
            check(full, "Complete the run before final export.")
            exports(db)
        db.close()
    if stage in ("pilot", "generate", "run", "likelihood", "all"):
        if stage == "pilot":
            from engine import run_models
        else:
            from fast_engine import run_models

        if stage == "all":
            check(
                os.environ.get("ONLY", "all").lower() == "all",
                "Use run for one model, then analyze",
            )
        run_models("run" if stage == "all" else stage)
    if stage == "pilot":
        pilot_summary()
    if stage in ("analyze", "all"):
        with (RUN / "analysis.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            analysis()
    if stage in ("analyze", "all", "summary"):
        bundle_results()
    if stage == "figures":
        from figures import plots

        plots(RUN / "STATS", RUN / "FIGURES")


if __name__ == "__main__":
    main()
@@FILE metrics.py 14e404cef7268dae0041ebc7a4bc991ec0571681421fb0cbc6f74ee1406eaf16
"""Reference evaluation, fields, and conditional likelihood. Schema failure is not an empty set."""

import json
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from shared import (
    ADJ,
    ALLPAIRS,
    ENC,
    OLD,
    RUN,
    A,
    H,
    P,
    check,
    family,
    fprint,
    read,
    txt,
    unpack,
    write,
)


def norm(s):
    return txt(s).casefold()


@lru_cache(maxsize=150000)
def words(s):
    return frozenset(re.findall(r"\w+", s.casefold(), flags=re.UNICODE))


def jacc(a, b):
    return 1 - len(a & b) / len(a | b) if a or b else 0.0


def wordset(vals):
    return set().union(*(words(v) for v in vals))


def nonblank(v):
    return isinstance(v, str) and bool(v.strip())


def strict(raw):
    def pairs(xs):
        check(len(dict(xs)) == len(xs), "duplicate JSON key")
        return dict(xs)

    def reject(k):
        raise ValueError(k)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def schema(r, x, spec):
    s = r["setting"]
    check(isinstance(x, dict), "object required")
    if s == "CUAD":
        check(
            set(x) == {"answers"}
            and isinstance(x["answers"], list)
            and all(map(nonblank, x["answers"])),
            "answers",
        )
        return
    required = (
        {"entities", "relations"} if s in OLD else {"relations" if s == "DocRED" else "entities"}
    )
    check(set(x) == required and all(isinstance(v, list) for v in x.values()), "keys or array")
    for e in x.get("entities", []):
        check(isinstance(e, dict) and e.get("type") in spec["entity_types"], "entity type")
        if s in OLD:
            check(set(e) == {"type", "text"} and nonblank(e["text"]), "entity keys")
        else:
            check(
                set(e) == {"type", "start", "end"}
                and type(e["start"]) is int
                and type(e["end"]) is int
                and 0 <= e["start"] < e["end"] <= len(r["tokens"]),
                "token span",
            )
    ids = (
        {c["id"] for c in r.get("clusters", [])}
        if s == "DocRED"
        else {norm(e["text"]) for e in x.get("entities", []) if "text" in e}
    )
    for rel in x.get("relations", []):
        check(
            isinstance(rel, dict)
            and set(rel) == {"head", "type", "tail"}
            and rel["type"] in spec["relation_types"],
            "relation type",
        )
        for a in ("head", "tail"):
            v = rel[a]
            check(nonblank(v) and (v if s == "DocRED" else norm(v)) in ids, "relation endpoint")


def parse(r, raws, spec):
    flags = []
    xs = []
    for raw in raws:
        try:
            x = strict(raw)
        except (ValueError, TypeError, OverflowError, RecursionError):
            flags.append("json")
            continue
        try:
            schema(r, x, spec)
        except (ValueError, TypeError, KeyError) as e:
            flags.append("schema " + str(e))
            continue
        xs.append(x)
    if flags:
        return None, int("json" not in flags), " | ".join(sorted(set(flags)))
    if r["setting"] == "CUAD":
        return {"answers": list(dict.fromkeys(t for x in xs for t in x["answers"]))}, 1, ""
    check(len(xs) == 1, "Multiple windows on a non-CUAD task")
    return xs[0], 1, ""


def triples(s, x):
    convert = (lambda a: a) if s == "DocRED" else norm
    return [(convert(t["head"]), t["type"], convert(t["tail"])) for t in x.get("relations", [])]


def entities(s, x):
    if s == "CUAD":
        return [
            (a, "answers")
            for a in dict.fromkeys(v["text"] if isinstance(v, dict) else v for v in x["answers"])
        ]
    if s in OLD:
        return [(norm(e["text"]), e["type"]) for e in x["entities"]]
    return [((e["start"], e["end"]), e["type"]) for e in x["entities"]]


def counts(g, p, tp=None):
    if tp is None:
        tp = sum((Counter(g) & Counter(p)).values())
    return float(2 * tp / (len(g) + len(p)) if g or p else 1.0), int(tp)


def partial(g, p):
    # Legacy greedy matching, threshold >= 0.5. BIO uses overlap of token positions.
    if not g or not p:
        return counts(g, p)[0]

    def tok(a):
        return set(range(*a)) if isinstance(a, tuple) else words(a)

    gt = [(tok(x), l) for x, l in g]
    pred = [(tok(x), l) for x, l in p]
    candidates = []
    for i, (a, l) in enumerate(pred):
        for j, (b, u) in enumerate(gt):
            if l != u:
                continue
            v = 1 - jacc(a, b) if a or b else float(g[j][0] == p[i][0])
            if v >= 0.5:
                candidates.append((v, i, j))
    left, right = set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
    return counts(g, p, len(left))[0]


def answer_soft(g, p):
    if not g or not p:
        return counts(g, p)[0]

    def score(a, b):
        aa, bb = Counter(re.findall(r"\w+", norm(a))), Counter(re.findall(r"\w+", norm(b)))
        n = sum(aa.values()) + sum(bb.values())
        return 2 * sum((aa & bb).values()) / n if n else float(a == b)

    z = np.array([[score(a[0], b[0]) for b in p] for a in g])
    rr, cc = linear_sum_assignment(-z)
    return float(2 * z[rr, cc].sum() / (len(g) + len(p)))


def evaluate(r, x):
    s = r["setting"]
    gold = r["gold"]
    out = {}
    if s != "DocRED":
        g = entities(s, gold)
        p = entities(s, x) if x is not None else []
        f, tp = counts(g, p)
        out.update(
            exact=f if x is not None else 0.0,
            partial=partial(g, p) if x is not None else 0.0,
            gold_n=len(g),
            pred_n=len(p),
            tp=tp,
        )
        if s == "CUAD":
            out.update(
                answerability=float(x is not None and bool(g) == bool(p)),
                answerable=int(bool(g)),
                soft_f1=answer_soft(g, p) if x is not None else 0.0,
                unsupported=sum(v not in r["input_text"] for v, _ in p),
            )
        elif s in OLD:
            out["unsupported"] = sum(v not in norm(r["input_text"]) for v, _ in p)
        else:
            out["unsupported"] = 0
    if s in ("DocRED", "SciERC", "SciER"):
        g = triples(s, gold)
        p = triples(s, x) if x is not None else []
        if s == "DocRED":
            g, p = list(set(g)), list(set(p))
        f, tp = counts(g, p)
        out.update(
            relation_f1=f if x is not None else 0.0, gold_rel=len(g), pred_rel=len(p), tp_rel=tp
        )
        if s == "DocRED":
            out.update(gold_n=len(g), pred_n=len(p), tp=tp)
    out["quality"] = out["relation_f1"] if s == "DocRED" else out["exact"]
    return out


def field_names(s, spec):
    if s == "CUAD":
        return ["answers"]
    return list(spec.get("entity_types", [])) + (
        ["__RELATIONS__"] if spec.get("relation_types") else []
    )


def fields(r, x, spec):
    if x is None:
        return None
    s = r["setting"]
    out = defaultdict(set)
    if s == "CUAD":
        out["answers"].update(norm(a) for a in x["answers"])
    else:
        for e in x.get("entities", []):
            t = e["text"] if s in OLD else " ".join(r["tokens"][e["start"] : e["end"]])
            out[e["type"]].add(norm(t))
        names = {}
        if s == "DocRED":
            for c in r["clusters"]:
                name = next((m["text"] for m in c["mentions"] if m["text"].strip()), "")
                names[c["id"]] = c["id"] + " " + name
        for a, l, b in triples(s, x):
            label = spec.get("rel_info", {}).get(l, l)
            out["__RELATIONS__"].add(norm(f"{names.get(a, a)} || {label} || {names.get(b, b)}"))
    return {f: sorted(v) for f, v in out.items() if v}


def meta(r, m):
    return dict(
        k=r["k"],
        setting=r["setting"],
        family=family(r["setting"]),
        model=m,
        rid=r["record_id"],
        split=r["partition"],
        source_split=r["source_split"],
        group=r["grp"],
        text_hash=fprint(r["input_text"]),
    )


def measure(db, specs):
    metrics = []
    outputs = {}
    vocab = set()
    for rec in db.execute("select * from records order by k"):
        r = unpack(rec["body"])
        k = r["k"]
        spec = specs[r["setting"]]["spec"]
        jobs = defaultdict(list)
        for j in db.execute(
            """select m,c,w,lo,hi,raw,p.ids,stop,origin,seconds,ninput
              from jobs j join pred p using(id) where k=? order by w""",
            (k,),
        ):
            jobs[j["m"], j["c"]].append(j)
        for (m, c), js in jobs.items():
            check(len(js) == rec["nwin"], f"Missing generation {k}/{m}/{c}")
            x, jv, err = parse(r, [j["raw"] for j in js], spec)
            values = evaluate(r, x)
            if r["setting"] == "CUAD":
                ans = r["gold"]["answers"]
                values["gold_in_window"] = sum(
                    any(j["lo"] <= a["start_char"] and j["hi"] >= a["end_char"] for j in js)
                    for a in ans
                )
                values["gold_offsets"] = len(ans)
            fi = fields(r, x, spec)
            if fi is not None:
                for v in fi.values():
                    vocab.update(v)
            origins = {j["origin"] for j in js}
            origin = next(iter(origins)) if len(origins) == 1 else "mixed_windows"
            new_only = origins.issubset({"fresh", "fresh_batch"})
            row = dict(
                **meta(r, m),
                condition=c,
                block="main" if c in P else "ablation",
                origin=origin,
                nwin=len(js),
                input_tokens=sum(j["ninput"] for j in js),
                output_tokens=sum(len(unpack(j["ids"])) for j in js),
                latency=sum(j["seconds"] for j in js) if origin == "fresh" else None,
                truncated=int(any(j["stop"] == "limit" for j in js)) if new_only else None,
                amortized_seconds=sum(j["seconds"] for j in js) if new_only else None,
                batch_windows=sum(j["origin"] == "fresh_batch" for j in js),
                json_valid=jv,
                valid=int(x is not None),
                failure=err,
                **values,
            )
            metrics.append(row)
            outputs.setdefault((k, m), {})[c] = (row, fi)
    return metrics, outputs, sorted(vocab)


def likelihood(db, r, m):
    # z[a,b]=log P(y_b | x_a). Pairwise symmetry is the mean of both directions.
    obs = defaultdict(dict)
    for z in db.execute("select * from ll where k=? and m=?", (r["k"], m)):
        obs[z["src"], z["tgt"]][z["w"]] = (z["n"], z["total"])
    terms = {}
    for (a, b), allw in obs.items():
        check(len(allw) == r["nwin"], "Missing directed likelihood")
        ref = obs[b, b]
        total, n = 0.0, 0
        for w, (nt, ll) in allw.items():
            nr, base = ref[w]
            check(nr == nt, "Scored response changed length")
            if nt:
                total += abs(ll - base)
                n += nt
        terms[a, b] = total / n if n else np.nan
    return {(a, b): (terms[a, b] + terms[b, a]) / 2 for a, b in ALLPAIRS if (a, b) in terms}


def embed(m, path, vocab, proof, device, bsize):
    import gc

    import torch
    from transformers import AutoModel, AutoTokenizer, CLIPTextModelWithProjection

    fp = (
        RUN / "embeddings" / (m + "_" + H([vocab, proof["sha256"], "a100-v1", bsize])[:24] + ".npy")
    )
    fp.parent.mkdir(exist_ok=True)
    if not fp.exists():
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        cls = CLIPTextModelWithProjection if m == "clip" else AutoModel
        model = (
            cls.from_pretrained(path, local_files_only=True, use_kernels=False).eval().to(device)
        )
        check(bsize > 0, "EMBED_BATCH must be positive")
        nmax = {"clip": 77, "mpnet": 384, "specter": 512}[m]
        cfg = getattr(model.config, "text_config", model.config)
        limit = min(nmax, int(getattr(cfg, "max_position_embeddings", nmax)))
        start = trunc = 0
        arr = None
        order = sorted(range(len(vocab)), key=lambda i: len(vocab[i]))
        batch_requested = bsize
        while start < len(vocab):
            indices = order[start : start + bsize]
            batch = [vocab[i] for i in indices]
            retry = False
            try:
                with torch.inference_mode():
                    features = tok(
                        batch, padding=True, truncation=True, max_length=limit, return_tensors="pt"
                    )
                    features = {
                        k: v.to(device)
                        for k, v in features.items()
                        if k in ("input_ids", "attention_mask")
                    }
                    out = model(**features)
                    if m == "clip":
                        v = out.text_embeds
                    elif m == "specter":
                        v = out.last_hidden_state[:, 0]
                    else:
                        mask = features["attention_mask"].unsqueeze(-1)
                        v = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                    v = torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()
                    check(
                        np.isfinite(v).all() and (np.linalg.norm(v, axis=1) > 0.9).all(),
                        "Invalid encoder output",
                    )
                    if arr is None:
                        arr = np.empty((len(vocab), v.shape[1]), np.float32)
                    arr[indices] = v
                    near = (features["attention_mask"].sum(1) == limit).cpu().tolist()
                    trunc += sum(
                        len(tok.encode(t, verbose=False)) > limit
                        for t, full in zip(batch, near)
                        if full
                    )
                    del out, features
            except torch.cuda.OutOfMemoryError:
                if bsize <= 1:
                    raise
                bsize = max(bsize // 2, 1)
                retry = True
            if retry:
                out = features = mask = v = None
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[OOM] {m} embedding batch -> {bsize}")
                continue
            start += len(batch)
            if start % (100 * bsize) == 0 or start == len(vocab):
                print(f"[{m}] {start}/{len(vocab)}")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if arr is None:
            arr = np.empty((0, 0), np.float32)
        with fp.with_suffix(".tmp").open("wb") as f:
            np.save(f, arr)
        write(
            fp.with_suffix(".json"),
            dict(
                items=len(vocab),
                encoder=m,
                max_tokens=limit,
                truncated=trunc,
                batch_requested=batch_requested,
                batch_final=bsize,
                model_sha256=proof["sha256"],
            ),
        )
        os.replace(fp.with_suffix(".tmp"), fp)
    mat = np.load(fp, mmap_mode="r" if vocab else None, allow_pickle=False)
    check(mat.shape[0] == len(vocab), "Corrupt embeddings")
    return mat, read(fp.with_suffix(".json"))


def centers(fields, vocab, emb):
    if fields is None:
        return None
    out = {}
    for f, items in fields.items():
        ids = [vocab[v] for v in items]
        vecs = {}
        for m, a in emb.items():
            u = a[ids].mean(0)
            vecs[m] = u / max(1e-12, float(np.linalg.norm(u)))
        out[f] = (set(items), wordset(items), vecs)
    return out


SCORES = (*ENC, "token_jaccard", "set_jaccard")


def field_distance(left, right):
    if left is None or right is None:
        return dict.fromkeys(SCORES, float(left is not right))
    a, at, av = left
    b, bt, bv = right
    d = {"set_jaccard": jacc(a, b), "token_jaccard": jacc(at, bt)}
    for m in ENC:
        d[m] = 0.0 if a == b else float(np.clip(1.0 - av[m].dot(bv[m]), 0, 2))
    return d


def meancomplete(xs):
    return float(np.mean(xs)) if len(xs) > 0 and all(np.isfinite(xs)) else np.nan


def diff(a, b):
    if a is None or b is None:
        return np.nan
    return b - a


def pair_data(db, outputs, specs, vocab, emb):
    rows, docs, byfield, ab, examples = [], [], [], [], []
    vi = {t: i for i, t in enumerate(vocab)}
    for (k, m), cs in outputs.items():
        rec = db.execute("select * from records where k=?", (k,)).fetchone()
        s = rec["s"]
        spec = specs[s]["spec"]
        fields = field_names(s, spec)
        first = cs["P1"][0]
        base = {
            k1: first[k1]
            for k1 in (
                "k",
                "setting",
                "family",
                "model",
                "rid",
                "split",
                "source_split",
                "group",
                "text_hash",
            )
        }
        vec = {c: centers(fi, vi, emb) for c, (row, fi) in cs.items()}
        pos = likelihood(db, rec, m)
        docpairs = []
        pairs = list(ALLPAIRS)
        if rec["abl"]:
            pairs += [("P3", a) for a in A] + [
                ("P4", "A2"),
                ("A2", "P5"),
                ("A5", "P6"),
                ("A6", "P6"),
            ]
        for a, b in pairs:
            left, right = cs[a][0], cs[b][0]
            isadj = (a, b) in ADJ
            d = right["quality"] - left["quality"]
            row = dict(
                **base,
                src=a,
                tgt=b,
                transition=a + "->" + b,
                adjacent=int(isadj),
                both_valid=left["valid"] * right["valid"],
                invalid_from=1 - left["valid"],
                invalid_to=1 - right["valid"],
                schema_break=left["valid"] * (1 - right["valid"]),
                from_quality=left["quality"],
                to_quality=right["quality"],
                delta=d,
                magnitude=abs(d),
                drop=int(d <= -0.10 + 1e-12),
                change=int(abs(d) >= 0.1 - 1e-12),
                both_pred_nonempty=int(left["pred_n"] > 0 and right["pred_n"] > 0),
                gold_nonempty=int(left["gold_n"] > 0),
                delta_partial=diff(left.get("partial"), right.get("partial")),
                delta_relation=diff(left.get("relation_f1"), right.get("relation_f1")),
                delta_input=right["input_tokens"] - left["input_tokens"],
                delta_output=right["output_tokens"] - left["output_tokens"],
                posix=pos.get((a, b), np.nan),
            )
            if row["both_valid"]:
                active = set(vec[a]) | set(vec[b])
                ds = []
                for f in sorted(active):
                    v = field_distance(vec[a].get(f), vec[b].get(f))
                    ds.append(v)
                    if isadj:
                        byfield.append(
                            dict(
                                **base,
                                field=f,
                                transition=row["transition"],
                                empty_switch=int((f in vec[a]) != (f in vec[b])),
                                **v,
                            )
                        )
                check(active <= set(fields), "Field outside frozen schema")
                for name in SCORES:
                    total = sum(v[name] for v in ds)
                    row[name] = total / len(fields)
                    row[name + "_active"] = total / max(1, len(active))
                row["active_fields"] = len(active)
                row["empty_switches"] = len(set(vec[a]) ^ set(vec[b]))
                row["exact_output_change"] = int(cs[a][1] != cs[b][1])
                if isadj and base["split"] == "evaluation" and row["mpnet"] > 0:
                    examples.append(
                        dict(
                            **base,
                            transition=row["transition"],
                            delta=d,
                            mpnet=row["mpnet"],
                            token_jaccard=row["token_jaccard"],
                            removed={
                                f: sorted(set(cs[a][1].get(f, [])) - set(cs[b][1].get(f, [])))
                                for f in sorted(active)
                            },
                            added={
                                f: sorted(set(cs[b][1].get(f, [])) - set(cs[a][1].get(f, [])))
                                for f in sorted(active)
                            },
                        )
                    )
            else:
                for name in SCORES:
                    row[name] = row[name + "_active"] = np.nan
                row["active_fields"] = row["empty_switches"] = row["exact_output_change"] = np.nan
            if (a, b) in ALLPAIRS:
                rows.append(row)
                docpairs.append(row)
                if rec["abl"] and (a, b) in [("P3", "P4"), ("P3", "P5"), ("P3", "P6")]:
                    ab.append(row)
            else:
                ab.append(row)
        doc = dict(
            **base,
            valid6=int(all(x["both_valid"] for x in docpairs)),
            prosa_style_pss=meancomplete([x["magnitude"] for x in docpairs]),
            pss_partial=meancomplete([abs(x["delta_partial"]) for x in docpairs]),
        )
        for metric in (*SCORES, "posix"):
            doc[metric] = meancomplete([x[metric] for x in docpairs])
            doc[metric + "_adj"] = meancomplete([x[metric] for x in docpairs if x["adjacent"]])
        docs.append(doc)
    return rows, docs, byfield, ab, examples
@@FILE run.sh 60ae8750ae0480beb23778f9ecd52c14dd11f517f3bb0ed4b5c90b8fdef3a8e3
#!/usr/bin/env bash
set -euo pipefail
umask 077
export ROOT="${ROOT:-/home/tahiti/PromptStressLab}"
export RUN="${RUN:-$ROOT/EXTENDED_V2/RQ_RUN_1}"
PY="${PY:-/home/tahiti/Forensics/.venv_forensics/bin/python}"
if [[ ! -x "$PY" ]]; then
    printf '%s\n' "Python not found at $PY. Set PY=/absolute/path/to/your/existing/python" >&2
    exit 2
fi
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="${PSL_OMP_THREADS:-1}" MKL_NUM_THREADS="${PSL_MKL_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${PSL_BLAS_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
if [[ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" && -z "${PYTORCH_ALLOC_CONF:-}" ]]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
stage="${1:-check}"
if [[ "$#" -gt 1 ]]; then echo "Use a single stage and environment variables. See help." >&2; exit 2; fi
case "$stage" in
  help|-h|--help) cat "$DIR/README.md"; exit 0 ;;
  install) echo "Source: $DIR"; exit 0 ;;
  selftest) exec "$PY" -u "$DIR/selftest.py" ;;
  test-full) exec "$PY" -u "$DIR/selftest.py" full ;;
  test-models) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -u "$DIR/test_models.py" ;;
  check|freeze|pilot|run|generate|likelihood|analyze|figures|summary|all|status|export) ;;
  *) printf 'Unknown stage %s. Use help.\n' "$stage" >&2; exit 2 ;;
esac
[[ -d "$ROOT" ]] || { echo "ROOT not found: $ROOT" >&2; exit 2; }
if [[ "$stage" == status ]]; then exec "$PY" -u "$DIR/main.py" status; fi
mkdir -p "$RUN/logs"
LOG="$RUN/logs/$(date -u +%Y%m%dT%H%M%SZ)_${stage}_${ONLY:-all}_$$.log"
printf 'Live log at %s\n' "$LOG"
{
  if [[ "$stage" == "all" || "$stage" == "pilot" || "$stage" == "freeze" ]]; then
    "$PY" -u "$DIR/selftest.py"
  fi
  "$PY" -u "$DIR/main.py" "$stage"
} 2>&1 | tee "$LOG"
@@FILE selftest.py 30632ff1227c2812d371ffce830b3f27283e552f575ca94e77d9857dac9ce787
"""Synthetic integration checks. All writes are confined to TemporaryDirectory."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

temporary = tempfile.TemporaryDirectory(prefix="psl-unit-")
realroot = Path(os.environ.get("ROOT", ".")).resolve()
os.environ.update(ROOT=temporary.name, RUN=temporary.name + "/run", BOOT="25", REUSE="never")
for var in ("PROOF", "FINER_GROUPS", "ONLY"):
    os.environ.pop(var, None)
import freeze
import numpy as np
import templates
from inputs import bio
from metrics import evaluate, field_distance, fields, parse, partial
from shared import (
    CROSS,
    ENC,
    LLMS,
    NAMES,
    OLD,
    ROOT,
    RUN,
    SETS,
    V2,
    H,
    N,
    P,
    config,
    conn,
    dump,
    envs,
    jsonl,
    llpairs,
    pack,
    read,
    status,
    unpack,
    write,
)
from stats import corr, roc_ap, wcorr


def unit():
    rng = np.random.default_rng(42)
    r = bio("CrossNER-ai", "test", 3, ["C", "#", "here"], ["B-programlang", "I-programlang", "O"])
    assert r["gold"]["entities"][0]["end"] == 2
    valid = {"entities": [{"start": 0, "end": 2, "type": "programlang"}]}
    spec = {"entity_types": ["programlang"]}
    assert parse(r, [dump(valid)], spec)[0] == valid and evaluate(r, valid)["quality"] == 1
    assert parse(r, ['{"entities":[],"entities":[]}'], spec)[1] == 0
    assert (
        parse(r, ['{"entities":[{"start":false,"end":1,"type":"programlang"}]}'], spec)[0] is None
    )
    assert evaluate(r, None)["quality"] == 0 and fields(r, None, spec) is None
    assert evaluate(dict(r, gold={"entities": []}), {"entities": []})["quality"] == 1
    assert partial([("a b", "a")], [("b", "a")]) == 1
    assert partial([("a", "t"), ("a", "t")], [("a", "t")]) == 2 / 3
    assert field_distance(None, None)["mpnet"] == 0 and field_distance(None, ({},))["mpnet"] == 1
    q = dict(setting="CUAD", gold={"answers": [{"text": "Q"}]}, input_text="Q")
    x, j, _ = parse(q, ['{"answers":["Q"]}', '{"answers":["Q"]}'], {})
    assert j and evaluate(q, x)["quality"] == 1 and len(x["answers"]) == 1
    assert parse(q, ['{"answers":["Q"]}', "bad"], {})[0] is None
    rr = dict(setting="DocRED", gold={"relations": [dict(head="x", type="p", tail="y")]})
    assert evaluate(rr, {"relations": [dict(head="y", type="p", tail="x")]})["quality"] == 0
    for _ in range(10):
        y = rng.integers(0, 2, 18)
        x = rng.integers(0, 5, 18)
        w = rng.integers(0, 4, (3, 18))
        a, b = roc_ap(y, x, w)
        rho = wcorr(x, y, w)
        for t in range(3):
            xx, yy = np.repeat(x, w[t]), np.repeat(y, w[t])
            if not (0 < sum(yy) < len(yy)):
                continue
            z = xx[yy == 1, None] - xx[yy == 0]
            assert abs(a[t] - np.mean((z > 0) + 0.5 * (z == 0))) < 1e-10
            assert abs(b[t] - np.mean([yy[xx >= i].mean() for i in xx[yy == 1]])) < 1e-10
            assert abs(corr(xx, yy) - rho[t]) < 1e-10
    print(
        "[PASS] span, JSON, directed relation, empty sets, weighted bootstrap ranks and tied AUROC/AP"
    )


class TestTok:
    bos_token_id = -1
    eos_token_id = 1
    pad_token_id = 1
    model_max_length = 32768

    def apply_chat_template(self, x, **kw):
        return x[0]["content"]

    def encode(self, x, **kw):
        return [2] * max(1, len(x) // 4)


def window_test():
    r = dict(
        record_id="fixture",
        setting="CUAD",
        input_text="word abc d " * 11000,
        question="question",
        ablation=True,
    )
    d = dict(r, input_text="example", gold={"answers": []})
    specs = {"CUAD": {"spec": {}, "demos": [d] * 3}}
    wins = list(
        templates.windows(r, specs, {m: TestTok() for m in LLMS}, dict.fromkeys(LLMS, 4096))
    )
    assert len(wins) > 1 and wins[0][0] == 0 and wins[-1][1] == len(r["input_text"])
    for a, b in zip(wins, wins[1:]):
        assert a[0] < b[0] < a[1] <= b[1]
    for a, b, w in wins:
        for variants in w.values():
            assert all(len(seq) + 1536 <= 4096 for _, seq in variants.values())
    print("[PASS] label-blind common CUAD windows", len(wins))


def fixture():
    # Build exactly the design dimensions and V2 schema, with reserved synthetic examples.
    (ROOT / "scripts").mkdir()
    src = realroot / "scripts/psl_common.py"
    if src.exists():
        shutil.copy(src, ROOT / "scripts/psl_common.py")
    else:
        (ROOT / "scripts/psl_common.py").write_text("""
DATASET_SPECS={s:{'entity_types':['Task']} for s in ('EBM-NLP','SciER','SciERC')}
def compact_gold(r):return r['gold']
def build_prompt(dataset,record,condition,demos,relation_types): return condition+' '+record['input_text']
""")
    sys.path.insert(0, str(ROOT / "scripts"))
    import psl_common

    dm = {"datasets": {}, "relation_types": {}}
    specs = {}
    jobs = []
    for s in SETS:
        specs[s] = {"entity_types": ["type"], "relation_types": []}
        if s in OLD:
            dm["datasets"][s] = []
            dm["relation_types"][s] = ["Used-for"] if s != "EBM-NLP" else []
        if s == "DocRED":
            specs[s] = {"relation_types": ["P1"]}
            write(ROOT / "datasets_ext/docred/rel_info.json", {"P1": "parent"})
        if s in CROSS:
            path = ROOT / "datasets_ext/crossner/ner_data" / s.split("-")[-1]
            path.mkdir(parents=True)
            external = realroot / "datasets_ext/crossner/ner_data" / s.split("-")[-1]
            for split in ("train", "dev", "test"):
                file = path / (split + ".txt")
                if (external / file.name).exists():
                    shutil.copy(external / file.name, file)
                else:
                    file.write_text(
                        "".join(f"{split}{s}{i}\tB-type\n#\tI-type\nZ\tO\n\n" for i in range(130))
                    )
        for sp, n, split in (
            ("demos", 3, "train"),
            ("evaluation", {"SciER": 16, "EBM-NLP": 191}.get(s, 100), "test"),
            ("calibration", 10 if s == "SciER" else 30, "dev"),
        ):
            arr = []
            if s == "DocRED":
                split = "train_annotated" if sp == "demos" else "dev"
            if s == "CUAD" and sp == "calibration":
                split = "train"
            if s == "FiNER-139" and sp == "calibration":
                split = "validation"
            raw = []
            for i in range(n):
                rid = f"{s}-{sp}-{i}"
                t = rid + " test text here"
                g = {"entities": [], "relations": []}
                r = dict(
                    setting=s,
                    record_id=rid,
                    input_text=t,
                    source_split=split,
                    group_id=rid,
                    gold=g,
                    split=split,
                )
                if s in OLD:
                    tp = psl_common.DATASET_SPECS[s]["entity_types"][0]
                    g["entities"] = [{"text": "text", "type": tp}]
                    if sp == "demos":
                        dm["datasets"][s].append(dict(record_id=rid, input_text=t, output=g))
                if s == "DocRED":
                    g.update(
                        entity_clusters=[
                            dict(id=k, mentions=[dict(sentence_index=0, text=w)])
                            for k, w in (("X", "test"), ("Y", "text"))
                        ],
                        relations=[dict(head="X", tail="Y", type="P1", evidence=[0])],
                    )
                if s == "CUAD":
                    q = "Find Q"
                    r.update(question=q, contract_title=rid)
                    answers = (
                        [dict(text=rid, start_char=0, end_char=len(rid))] if i % 2 == 0 else []
                    )
                    g["answers"] = answers
                    if split == "train":
                        raw.append(
                            dict(
                                title=rid,
                                paragraphs=[
                                    dict(
                                        context=t,
                                        qas=[
                                            dict(
                                                id=rid,
                                                question=q,
                                                answers=[
                                                    dict(text=x["text"], answer_start=0)
                                                    for x in answers
                                                ],
                                            )
                                        ],
                                    )
                                ],
                            )
                        )
                if s == "FiNER-139":
                    r["record_id"] = f"finer:{split}:{i}"
                    raw.append(dict(id=i, tokens=t.split(), ner_tags=["O", "B-type", "O", "O"]))
                arr.append(r)
            if s == "FiNER-139":
                jsonl(ROOT / "datasets_ext/finer139" / (split + ".jsonl"), raw)
            if s == "CUAD" and split == "train":
                p = ROOT / "datasets_ext/cuad/train_separate_questions.json"
                write(p, {"data": raw + (read(p)["data"] if p.is_file() else [])})
            if s in OLD and sp == "demos":
                path = {"SciER": "scier/sentence", "SciERC": "scierc", "EBM-NLP": "ebm_nlp"}[s]
                jsonl(ROOT / "data/normalized" / path / "train.jsonl", arr)
            if s == "EBM-NLP" and sp == "evaluation":
                jsonl(ROOT / "data/normalized/ebm_nlp/test.jsonl", arr)
                arr = arr[:100]
            jsonl(N / s / (sp + ".jsonl"), arr)
            if sp != "demos":
                jobs.extend(
                    dict(
                        setting=s,
                        split=sp,
                        record_id=r["record_id"],
                        model_id=NAMES[m],
                        condition=c,
                        text_sha256=H(r["input_text"]),
                    )
                    for r in arr
                    for m in LLMS
                    for c in P
                )
    write(ROOT / "manifests/demo_manifest.json", dm)
    write(V2 / "manifests/task_schemas.json", specs)
    jsonl(V2 / "manifests/experiment_jobs.jsonl", jobs)
    for m, env in envs().items():
        p = ROOT / "fakes" / m
        os.environ[env] = str(p)
        write(p / "config.json", dict(max_position_embeddings=16384))
        (p / "synthetic.bin").write_bytes(b"synthetic test data only")
    freeze.runtime = lambda: dict(test=True)
    freeze.tokenizer = lambda path: TestTok()
    freeze.freeze()


def mock_answers(db):
    rng = np.random.default_rng(42)

    def stream():
        for rec in db.execute("select * from records"):
            r = unpack(rec["body"])
            s = r["setting"]
            for j in db.execute("select * from jobs where k=?", (rec["k"],)):
                n = int(rng.integers(0, 10))
                x = r["gold"]
                if s == "DocRED":
                    x = {"relations": x["relations"] if n > 3 else []}
                elif s == "CUAD":
                    x = {"answers": [t["text"] for t in x["answers"]] if n > 4 else ["text"]}
                elif s in OLD:
                    x = x if n > 3 else {"entities": [], "relations": []}
                else:
                    x = {
                        "entities": [
                            {a: e[a] for a in ("start", "end", "type")} for e in x["entities"]
                        ]
                        if n > 3
                        else []
                    }
                yield (
                    j["id"],
                    dump(x) if n != 0 else "bad json",
                    pack([1, 2]),
                    "eos",
                    0.0,
                    "synthetic",
                )

    db.executemany("insert into pred values(?,?,?,?,?,?)", stream())
    db.executemany(
        "insert into ll values(?,?,?,?,?,?,?,?)",
        (
            (m, r["k"], w, a, b, 2, -rng.uniform(1, 8), 0.025)
            for r in db.execute("select * from records")
            for w in range(r["nwin"])
            for m in LLMS
            for a, b in llpairs(r["split"])
        ),
    )
    db.commit()
    assert status(db) and config(db)["ll_model"] == 44812


def full():
    fixture()
    db = conn()
    mock_answers(db)
    import main
    import metrics
    import shared

    def synthetic_embed(name, path, vocab, proof, device, bsize):
        rng = np.random.default_rng(42 + ENC.index(name))
        v = rng.normal(size=(len(vocab), 16)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v, dict(test=True)

    metrics.embed = synthetic_embed
    shared.runtime = freeze.runtime
    main.pilot_summary()
    main.analysis()
    main.bundle_results()
    out = RUN / "STATS"
    audit = read(RUN / "LATEST/audit.json")
    assert (
        audit["records"] == 27906
        and audit["unordered_pairs"] == 63765
        and audit["model_units"] == 4251
        and audit["ablation_pairs"] == 5760
    )
    assert (RUN / "LATEST/RQ_summary.zip").is_file()
    with (RUN / "exports/posix_pair_logprobs.csv").open() as f:
        assert sum(1 for _ in f) == 134437
    assert len(list((RUN / "FIGURES").glob("*.pdf"))) == 4
    import pandas as pd

    f = pd.read_csv(out / "RQ4_policies.csv")
    assert (f[f.policy == "rank_budget"].eval("abs(review_rate-budget)") < 0.01).all()
    assert set(f.setting) == set(SETS)
    assert len(pd.read_csv(out / "RQ1_quality.csv")) == 198
    db.close()
    print(
        "[PASS] simulated end-to-end, 11 settings, 27906 responses, 134436 likelihood cells, all STATS and FIGURES"
    )


if __name__ == "__main__":
    unit()
    window_test()
    if "full" in sys.argv:
        full()
@@FILE shared.py 608932220c863bfb1e75918f8c2e64c968ff9557ac3749d94dfadf69b8f3579c
"""Frozen design and local storage. All code runs offline."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import platform
import sqlite3
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", "/home/tahiti/PromptStressLab")).expanduser().resolve()
V2 = ROOT / "EXTENDED_V2"
N = V2 / "normalized"
RUN = Path(os.environ.get("RUN") or V2 / "RQ_RUN_1").resolve()
HERE = Path(__file__).parent.resolve()
SEED = 42
OLD = ("SciERC", "EBM-NLP", "SciER")
CROSS = tuple("CrossNER-" + d for d in ("ai", "literature", "music", "politics", "science"))
NEW = CROSS + ("FiNER-139", "CUAD", "DocRED")
SETS = OLD + NEW
LLMS = ("qwen3_8b", "gemma_3_12b_it", "mistral_7b_instruct_v03")
NAMES = dict(zip(LLMS, ("Qwen3-8B", "Gemma-3-12B-IT", "Mistral-7B-Instruct-v0.3")))
ENC = ("mpnet", "specter", "clip")
P = tuple("P" + str(i) for i in range(1, 7))
A = tuple("A" + str(i) for i in range(2, 7))
ADJ = tuple(zip(P, P[1:]))
ALLPAIRS = tuple(itertools.combinations(P, 2))
LIMIT = {"SciER": 2048, "DocRED": 1536, "CUAD": 1536}
ALIASES = {"A0": "P3", "A1": "P4"}
GENERIC = {
    "version": "psl-rq1.2",
    "seed": SEED,
    "ablation_n": 20,
    "primary_event": "delta <= -0.10",
    "budgets": [0.1, 0.2, 0.3],
    "empty_empty": 1,
    "invalid_utility": 0,
    "max_new_tokens_default": 768,
    "max_new_tokens": LIMIT,
    "posix": "eval36_cal16",
    "aliases": ALIASES,
    "thresholds": [0.05, 0.10, 0.20],
    "greedy": True,
    "thinking": False,
    "score_unit": "content_token_no_terminal_eos",
}


def family(s):
    return "CrossNER" if s in CROSS else s


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def H(x):
    if not isinstance(x, (bytes, str)):
        x = dump(x)
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def fh(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def txt(x):
    return " ".join(x.split())


def fprint(x):
    return H(txt(x).casefold())


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lines(p):
    with p.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{i} {e}") from e


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    t.write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(t, p)


def jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    with t.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(dump(r) + "\n")
    os.replace(t, p)


def table(p, rows, cols=None):
    rows = list(rows)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    with t.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=cols or list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
        )
        w.writeheader()
        w.writerows(rows)
    os.replace(t, p)


def pack(x):
    return zlib.compress(dump(x).encode(), 2)


def unpack(b):
    return json.loads(zlib.decompress(b))


def key(s, split, rid):
    return H([s, split, str(rid)])[:24]


def seed(*x):
    return int(H([SEED, *x])[:12], 16)


def llpairs(split):
    return (
        tuple(itertools.product(P, P))
        if split == "evaluation"
        else tuple((p, p) for p in P) + ADJ + tuple((b, a) for a, b in ADJ)
    )


def envs():
    return dict(zip(LLMS + ENC, ("QWEN", "GEMMA", "MISTRAL", "MPNET", "SPECTER", "CLIP")))


def paths():
    default = [
        ROOT / "models/Qwen3-8B",
        ROOT / "models/Gemma-3-12B-it",
        ROOT / "models/Mistral-7B-Instruct-v0.3",
        ROOT / "models/all-mpnet-base-v2",
        ROOT / "models/allenai-specter",
        ROOT.parent / "Forensics/models/clip_vit_base_patch32",
    ]
    alt = [
        ROOT.parent / "RIFT/models/Qwen3-8B",
        ROOT.parent / "RIFT/models/Gemma-3-12B-it",
        ROOT.parent / "TimeBound/models/mistralai__Mistral-7B-Instruct-v0.3",
        *default[3:5],
        ROOT / "models/clip_vit_base_patch32",
    ]
    cfg = ROOT / "config/experiment.json"
    cfg = {m["model_id"]: m.get("path") for m in read(cfg)["models"]} if cfg.is_file() else {}
    out = {}
    for (m, k), a, b in zip(envs().items(), default, alt):
        candidates = [os.environ[k]] if os.environ.get(k) else [cfg.get(m), a, b]
        candidates = [Path(x).expanduser().resolve() for x in candidates if x]
        out[m] = next((p for p in candidates if (p / "config.json").is_file()), candidates[0])
        check(
            (out[m] / "config.json").is_file(),
            f"Missing {m} in {candidates}. Set {k}=/path/to/model",
        )
    return out


def runtime():
    import torch
    import transformers

    return dict(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        python=platform.python_version(),
    )


def model_proof(p, prior=None):
    p = Path(p)
    files = {}
    for f in sorted(p.iterdir()):
        if not (
            f.is_file()
            and f.suffix
            in {".json", ".jinja", ".safetensors", ".model", ".bin", ".txt", ".tiktoken"}
        ):
            continue
        st = f.stat()
        stat = [st.st_size, st.st_mtime_ns, st.st_ino]
        old = (prior or {}).get("files", {}).get(f.name, {})
        digest = (
            old["sha256"] if old.get("stat") == stat and os.environ.get("REHASH") != "1" else fh(f)
        )
        files[f.name] = {"stat": stat, "sha256": digest}
    check(any(n.endswith((".safetensors", ".bin")) for n in files), f"No local weights in {p}")
    return {"path": str(p), "files": files, "sha256": H({k: v["sha256"] for k, v in files.items()})}


def conn(file=None):
    db = sqlite3.connect(file or RUN / "run.sqlite", timeout=120)
    db.row_factory = sqlite3.Row
    db.execute("pragma busy_timeout=120000")
    db.execute("pragma foreign_keys=on")
    db.execute("pragma synchronous=FULL")
    return db


DDL = """
create table records(k text primary key, s text, split text, rid text, grp text, abl integer, nwin integer, body blob);
create table jobs(id text primary key, k text references records, m text, c text, w integer,
    lo integer, hi integer, budget integer, ninput integer, sha text, tsha text, prompt blob, ids blob,
    unique(k,m,c,w));
create table pred(id text primary key references jobs, raw text, ids blob, stop text, seconds real, origin text);
create table ll(m text, k text references records, w integer, src text, tgt text, n integer, total real, seconds real,
    primary key(m,k,w,src,tgt));
create table meta(config text);
create index job_model on jobs(m,k,w,c);
"""


def config(db):
    return json.loads(db.execute("select config from meta").fetchone()[0])


def codeid():
    return H(
        [
            (n, fh(HERE / n))
            for n in ("shared.py", "inputs.py", "templates.py", "freeze.py", "engine.py")
        ]
    )


def verify(db, models):
    cfg = config(db)
    check(
        cfg["code"] == codeid(),
        "Generation code changed. Keep the original engine or choose a separate RUN.",
    )
    check(
        cfg["runtime"] == runtime(),
        "Generation environment changed. Restore saved versions or choose another RUN.",
    )
    for m in models:
        ref = cfg["models"][m]
        check(model_proof(ref["path"], ref)["sha256"] == ref["sha256"], f"{m} changed since freeze")
    return cfg


def status(db):
    cfg = config(db)
    complete = True
    for m in LLMS:
        cnt = db.execute(
            "select count(*),count(p.id),sum(case when p.origin like 'legacy%' then 1 else 0 end) from jobs j left join pred p using(id) where j.m=?",
            (m,),
        ).fetchone()
        n = db.execute("select count(*) from ll where m=?", (m,)).fetchone()[0]
        print(
            f"{NAMES[m]:26} answers {cnt[1]}/{cnt[0]}  reused {cnt[2]}  likelihood {n}/{cfg['ll_model']}"
        )
        complete &= cnt[0] == cnt[1] and n == cfg["ll_model"]
    return complete
@@FILE stats.py 40953b38a386e53bc535b0eda2b312410e0e20fe4fa8fec1cf5724f7e5b65e98
"""Analysis with group-resampled uncertainty, ties, matched supports and held-out families."""

import itertools
import os
import warnings

import numpy as np
import pandas as pd
from metrics import SCORES
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from shared import CROSS, ENC, GENERIC, check, family, jsonl, seed, unpack

B = int(os.environ.get("BOOT", "2000"))
DIST = list(SCORES) + ["posix"]
BUDGETS = GENERIC["budgets"]


def ratio(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(
            x, y, out=np.full(np.broadcast(x, y).shape, np.nan), where=np.asarray(y) > 0
        )


def interval(vals, point, name, p=False):
    a = np.asarray(vals)
    a = a[np.isfinite(a)]
    ok = np.isfinite(point) and len(a) >= max(5, int(B * 0.8))
    lo, hi = np.quantile(a, [0.025, 0.975]) if ok else (np.nan, np.nan)
    z = {name: point, name + "_lo": lo, name + "_hi": hi, name + "_usable_boot": len(a)}
    if p:
        z[name + "_p"] = (
            (1 + np.sum(abs(a - point) >= abs(point) - 1e-12)) / (len(a) + 1)
            if ok and np.ptp(a) > 1e-12
            else np.nan
        )
    return z


def holm(rows, key):
    p = key + "_p"
    ordered = sorted((r for r in rows if np.isfinite(r.get(p, np.nan))), key=lambda r: r[p])
    mx = 0.0
    for i, r in enumerate(ordered):
        mx = max(mx, min(1.0, (len(ordered) - i) * r[p]))
        r[p + "_holm"] = mx
        r[p + "_family_n"] = len(ordered)


def groups(g):
    return np.unique(g["group"].to_numpy(), return_inverse=True)


def weights(g, label):
    idx, iv = groups(g)
    n = len(idx)
    if n < 2 or B <= 0:
        return
    rng = np.random.default_rng(seed("cluster", label))
    for start in range(0, B, 128):
        b = min(128, B - start)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=b)
        yield counts[:, iv].astype(np.float64)


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or len(set(x[ok])) < 2 or len(set(y[ok])) < 2:
        return np.nan
    a, b = rankdata(x[ok]), rankdata(y[ok])
    return float(np.corrcoef(a, b)[0, 1])


def tied_ranks(x, w):
    # Weighted mid-ranks are recomputed after each cluster resample, including ties.
    ix = np.argsort(x, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(x[ix]) != 0) + 1]
    cnt = np.add.reduceat(w[:, ix], start, axis=1)
    mid = cnt.cumsum(1) - 0.5 * cnt
    rev = np.empty_like(ix)
    rev[ix] = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(ix)]))
    return mid[:, rev]


def wcorr(x, y, w):
    n = w.sum(1, keepdims=True)
    a = tied_ranks(x, w) - n / 2
    b = tied_ranks(y, w) - n / 2
    return ratio((w * a * b).sum(1), np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1)))


def roc_ap(y, x, w):
    # Tie groups are admitted together for both ROC and non-interpolated AP.
    i = np.argsort(-x, kind="stable")
    y = y[i]
    start = np.r_[0, np.flatnonzero(np.diff(x[i]) != 0) + 1]
    wp = w[:, i] * y
    wn = w[:, i] * (1.0 - y)
    tp = np.add.reduceat(wp, start, axis=1)
    fp = np.add.reduceat(wn, start, axis=1)
    pt = tp.cumsum(1)
    nt = fp.cumsum(1)
    pos, neg = pt[:, -1], nt[:, -1]
    roc = ratio((fp * (pt - 0.5 * tp)).sum(1), pos * neg)
    ap = ratio((tp * np.nan_to_num(ratio(pt, pt + nt))).sum(1), pos)
    ap[neg == 0] = np.nan
    return roc, ap


def risk(y, mask):
    tp = int((y * mask).sum())
    n = int(mask.sum())
    pos = int(y.sum())
    return dict(
        n=len(y),
        positive=pos,
        reviewed=n,
        review_rate=n / len(y),
        caught=tp,
        missed=pos - tp,
        unnecessary=n - tp,
        recall=tp / pos if pos else np.nan,
        precision=tp / n if n else np.nan,
        fpr=(n - tp) / (len(y) - pos) if pos < len(y) else np.nan,
    )


def operating(y, mask, g, boots):
    info = risk(y, mask)
    hit = (
        np.concatenate([ratio((w * (y * mask)).sum(1), (w * y).sum(1)) for w in boots])
        if boots
        else np.array([])
    )
    return {**info, **interval(hit, info["recall"], "recall")}, hit


def mean_ci(g, x, label, p=True):
    vals = g[x].to_numpy(dtype=float)
    a = (
        np.concatenate([ratio((w * vals).sum(1), w.sum(1)) for w in weights(g, label)])
        if g["group"].nunique() >= 2 and B
        else []
    )
    return interval(a, vals.mean(), "mean", p)


def summarize(g, by, cols):
    gg = g.groupby(by, sort=True, dropna=False)
    return gg.agg(
        n=("k", "size"), n_groups=("group", "nunique"), **{c: (c, "mean") for c in cols if c in g}
    ).reset_index()


def identity(s, m, g):
    return dict(setting=s, family=family(s), model=m, n=len(g), n_groups=g["group"].nunique())


def records_required(df, cols):
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


def save(p, df):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df.to_csv(p, index=False, float_format="%.10g")


def score_changes(df, path, ablation):
    rows = []
    for (s, m, t), g in df.groupby(["setting", "model", "transition"]):
        raw = identity(s, m, g)
        out = dict(
            **raw,
            transition=t,
            quality_from=g.from_quality.mean(),
            quality_to=g.to_quality.mean(),
            delta_invalid=(g.invalid_to - g.invalid_from).mean(),
            mean_token_delta=g.delta_input.mean(),
            abs_change=g.magnitude.mean(),
            drop_rate=g["drop"].mean(),
            valid_pairs=int(g.both_valid.sum()),
            **{name: g[name].mean() for name in SCORES},
            **mean_ci(g, "delta", s + m + t),
        )
        if ablation:
            a, b = t.split("->")
            aliases = {"P3": "A0", "P4": "A1"}
            out["contrast"] = aliases.get(a, a) + "->" + aliases.get(b, b)
        rows.append(out)
    for contrast in sorted(set(r["transition"] for r in rows)):
        holm([r for r in rows if r["transition"] == contrast], "mean")
    save(path, rows)


def process_groups(func, tasks):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ncpu = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    workers = min(len(tasks), ncpu, int(os.environ.get("CPU_WORKERS", "6")))
    check(workers > 0, "CPU_WORKERS must be positive")
    print("[bootstrap]", func.__name__, len(tasks), "groups", workers, "workers", flush=True)
    if workers == 1:
        yield from map(func, tasks)
    else:
        # Keep SQLite and CUDA in the parent. Draws depend on the group seed, never worker order.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            yield from pool.map(func, tasks)


def _rq2_group(args):
    s, m, g, d, field_data, spec = args
    summary, ag, dr, fields = [], [], [], []
    valid = g[g.both_valid == 1]
    for metric in DIST + ["mpnet_active"]:
        v = valid[np.isfinite(valid[metric])]
        for target in ("magnitude", "delta", "delta_partial", "delta_relation"):
            f = v[v[target].notna()]
            x = f[metric].to_numpy(float)
            y = f[target].to_numpy(float)
            if target.startswith("delta_"):
                y = np.abs(y)
            r = corr(x, y)
            b = []
            if target in ("magnitude", "delta") and np.isfinite(r) and f["group"].nunique() > 1:
                b = np.concatenate([wcorr(x, y, w) for w in weights(f, s + m + target)])
            label = "abs_" + target if target.startswith("delta_") else target
            summary.append(
                dict(
                    **identity(s, m, f),
                    target=label,
                    metric=metric,
                    **interval(b, r, "rho", True),
                    n_available=len(g),
                )
            )
    for a, b in itertools.combinations(ENC, 2):
        for unit, u in (("transition", valid), ("document", d)):
            ag.append(
                dict(
                    **identity(s, m, u.dropna(subset=[a, b])),
                    unit=unit,
                    a=a,
                    b=b,
                    rho=corr(u[a].to_numpy(), u[b].to_numpy()),
                )
            )
    for metric in DIST:
        for ref in ("prosa_style_pss", "posix"):
            if ref == metric:
                continue
            q = d.dropna(subset=[metric, ref])
            dr.append(
                dict(
                    **identity(s, m, q),
                    metric=metric,
                    reference=ref,
                    rho=corr(q[metric].to_numpy(), q[ref].to_numpy()),
                )
            )
    if len(valid):
        from metrics import field_names

        names = field_names(s, spec)
        rank = []
        for name in names:
            v = field_data[field_data.field == name]
            values = {e: float(v[e].sum() / len(valid)) for e in SCORES}
            fields.append(
                dict(
                    **identity(s, m, valid),
                    field=name,
                    n_active=len(v),
                    n_empty_switches=int(v.empty_switch.sum()),
                    **values,
                    **{e + "_active_mean": v[e].mean() for e in SCORES},
                )
            )
            if len(v):
                rank.append(values)
        for a, b in itertools.combinations(ENC, 2):
            ag.append(
                dict(
                    setting=s,
                    family=family(s),
                    model=m,
                    n=len(rank),
                    n_groups=valid["group"].nunique(),
                    unit="field_rank_ever_active",
                    a=a,
                    b=b,
                    rho=corr(np.array([v[a] for v in rank]), np.array([v[b] for v in rank])),
                )
            )
    return summary, ag, dr, fields


def rq2(ev, docs, byfield, schemas, out):
    summary, ag, dr, fields = [], [], [], []
    tasks = []
    for (s, m), g in ev.groupby(["setting", "model"]):
        d = docs[(docs.setting == s) & (docs.model == m)]
        f = byfield[(byfield.setting == s) & (byfield.model == m)]
        tasks.append((s, m, g, d, f, schemas[s]["spec"]))
    for parts in process_groups(_rq2_group, tasks):
        for target, values in zip((summary, ag, dr, fields), parts):
            target.extend(values)
    for target in ("magnitude", "delta"):
        for metric in DIST + ["mpnet_active"]:
            holm([z for z in summary if z["target"] == target and z["metric"] == metric], "rho")
    save(out / "RQ2_correlations.csv", summary)
    save(out / "RQ2_document_comparisons.csv", dr)
    save(out / "RQ2_encoder_agreement.csv", ag)
    save(out / "RQ2_field_volatility.csv", fields)


def calibrators(v):
    # Each source family gets equal weight. Within a family, average over settings.
    n = v.groupby("setting")["k"].transform("size").to_numpy()
    d = v.groupby("family")["setting"].transform("nunique").to_numpy()
    w = 1 / (n * d)
    return w / w.sum()


def transfer_features(cal, ev):
    names = ["token_jaccard", "mpnet"]
    fit = cal[cal.both_valid == 1].dropna(subset=names)
    if len(fit) == 0 or fit["drop"].nunique() < 2:
        for g in (cal, ev):
            g["fusion"] = np.nan
        return dict(fitted=0, n_fit=len(fit))
    X = fit[names].to_numpy(float)
    y = fit["drop"].to_numpy(float)
    w = calibrators(fit)
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd = np.maximum(sd, 1e-6)
    Z = np.column_stack([np.ones(len(y)), (X - mu) / sd])

    def obj(b):
        h = Z @ b
        return (
            np.sum(w * (np.logaddexp(0, h) - y * h)) + 0.005 * np.sum(b[1:] ** 2),
            Z.T @ (w * (expit(h) - y)) + 0.01 * np.r_[0, b[1:]],
        )

    z = minimize(obj, np.zeros(3), method="L-BFGS-B", jac=True)
    check(z.success, "Calibration fit failed " + str(z.message))
    for g in (cal, ev):
        g["fusion"] = expit(z.x[0] + ((g[names].to_numpy() - mu) / sd) @ z.x[1:])
    return dict(
        fitted=1,
        n_fit=len(fit),
        intercept=z.x[0],
        token_coef=z.x[1],
        psi_coef=z.x[2],
        token_center=mu[0],
        token_scale=sd[0],
        psi_center=mu[1],
        psi_scale=sd[1],
    )


def rq3(g, s, m, rows, extra):
    metrics = DIST + ["mpnet_active"]
    if g["fusion"].notna().any():
        metrics += ["fusion"]
    # All detectors evaluated on a paired intersection. PSS is label dependent, never a predictor.
    valid = g[g.both_valid == 1].dropna(subset=metrics)
    for event in ("drop", "change"):
        ref = identity(s, m, valid)
        y = valid[event].to_numpy(float)
        x = valid.token_jaccard.to_numpy(float)
        eligible = len(y) > 1 and 0 < y.sum() < len(y)
        draws = list(weights(valid, s + m + event)) if eligible else []
        if eligible:
            b1, b2 = roc_ap(y, x, np.ones((1, len(y))))
            bas = [roc_ap(y, x, w) for w in draws]
        for name in metrics:
            z = valid[name].to_numpy(float)
            row = dict(
                **ref,
                metric=name,
                event=event,
                n_total=len(g),
                positive=int(y.sum()),
                prevalence=y.mean() if len(y) else np.nan,
            )
            if eligible:
                u, v = roc_ap(y, z, np.ones((1, len(y))))
                stats = [roc_ap(y, z, w) for w in draws]
                for i, (label, pt, base) in enumerate(
                    (("auroc", u[0], b1[0]), ("ap", v[0], b2[0]))
                ):
                    vals = np.concatenate([a[i] for a in stats]) if stats else np.array([])
                    delta = (
                        np.concatenate([a[i] - b[i] for a, b in zip(stats, bas)])
                        if stats
                        else np.array([])
                    )
                    row.update(interval(vals, pt, label))
                    row.update(interval(delta, pt - base, label + "_vs_token", True))
            rows.append(row)
    for support, df in (
        ("valid", valid),
        ("nonempty_predictions", valid[valid.both_pred_nonempty == 1]),
        ("nonempty_gold", valid[valid.gold_nonempty == 1]),
    ):
        for tau in (0.05, 0.10, 0.20):
            y = (df.delta <= -tau + 1e-12).to_numpy(float)
            for name in metrics:
                au = ap = np.nan
                if len(y) and 0 < y.sum() < len(y):
                    t = roc_ap(y, df[name].to_numpy(float), np.ones((1, len(y))))
                    au, ap = t[0][0], t[1][0]
                extra.append(
                    dict(
                        **identity(s, m, df),
                        support=support,
                        cutoff=tau,
                        positive=int(y.sum()),
                        metric=name,
                        auroc=au,
                        ap=ap,
                    )
                )


def order_score(g, name):
    # Target schema failure precedes all finite scores. Structurally incomparable pairs
    # ending in a valid output have no semantic signal and receive last priority.
    x = g[name].to_numpy(float)
    return np.where(
        g.invalid_to.to_numpy() == 1, 1e12, np.where((g.both_valid == 1) & np.isfinite(x), x, -1.0)
    )


def tie(g):
    return np.array([seed(k, t) / float(16**12) for k, t in zip(g.k, g.transition)])


def threshold(g, x, budget, transfer):
    if not len(g):
        return np.nan, np.nan
    w = calibrators(g) if transfer else np.full(len(g), 1 / len(g))
    rank = np.argsort(-x, kind="stable")
    idx = min(len(g) - 1, int(np.searchsorted(np.cumsum(w[rank]), budget)))
    v = x[rank[idx]]
    frac = np.clip((budget - w[x > v].sum()) / w[x == v].sum(), 0, 1)
    return v, frac


def _transfer_group(args):
    s, m, g0, adj = args
    rq3rows, extra, policies, fits, curves, gate, scored = [], [], [], [], [], [], []
    g = g0.copy()
    local = adj[(adj.split == "calibration") & (adj.setting == s) & (adj.model == m)].copy()
    cal = adj[(adj.split == "calibration") & (adj.family != family(s)) & (adj.model == m)].copy()
    cal = cal[~cal.text_hash.isin(set(g.text_hash))].copy()
    check(len(cal) > 0 and family(s) not in set(cal.family), "Calibration overlap")
    check(
        not (set(local.group) & set(g.group)) and not (set(local.text_hash) & set(g.text_hash)),
        "Calibration leakage",
    )
    cross = adj[
        (adj.split == "calibration")
        & (adj.family == "CrossNER")
        & (adj.setting != s)
        & (adj.model == m)
    ].copy()
    cross = cross[~cross.text_hash.isin(set(g.text_hash))]
    fit = transfer_features(cal, g)
    fits.append(
        dict(
            target=s,
            model=m,
            source_families="|".join(sorted(set(cal.family))),
            n_cal=len(cal),
            **fit,
        )
    )
    rq3(g, s, m, rq3rows, extra)
    scored.append(g[["k", "model", "transition", "fusion"]])
    y = g["drop"].to_numpy(int)
    # Cluster draws are identical across detectors. Intervals condition on learned thresholds.
    boot = list(weights(g, s + m + "deploy"))
    token_stats = {}
    names = ["token_jaccard", "set_jaccard", *ENC, "posix", "mpnet_active"]
    if fit["fitted"]:
        names.append("fusion")
    bits = tie(g)
    gate_mask = g.invalid_to.to_numpy() == 1
    gate.append(
        dict(
            setting=s,
            model=m,
            **risk(y, gate_mask),
            new_schema_failures=int(g.schema_break.sum()),
        )
    )
    for name in names:
        score = order_score(g, name)
        for budget in BUDGETS:
            rank = np.lexsort((bits, -score))
            count = max(1, int(round(len(g) * budget)))
            top = np.zeros(len(g), bool)
            top[rank[:count]] = True
            options = [("rank_budget", top, np.nan, np.nan, 0)]
            sources = [("heldout_family", cal), ("local_cal", local)]
            if s in CROSS:
                sources.append(("crossner_domain", cross))
            for mode, src in sources:
                if name == "fusion" and mode != "heldout_family":
                    continue
                v, frac = threshold(src, order_score(src, name), budget, mode != "local_cal")
                flags = (score > v) | ((score == v) & (bits < frac))
                options.append((mode, flags, v, frac, len(src)))
            for mode, mask, v, frac, ncal in options:
                info, rep = operating(y, mask, g, boot)
                rec = info["recall"]
                k = (budget, mode)
                if name == "token_jaccard":
                    token_stats[k] = (rec, rep)
                ref, b = token_stats[k]
                vs = interval(rep - b, rec - ref, "recall_vs_token", True)
                policies.append(
                    dict(
                        setting=s,
                        family=family(s),
                        model=m,
                        n_groups=g["group"].nunique(),
                        metric=name,
                        policy=mode,
                        budget=budget,
                        cut=v,
                        tie_fraction=frac,
                        n_cal=ncal,
                        schema_alerts=int(gate_mask.sum()),
                        schema_reviewed=int((mask & gate_mask).sum()),
                        missing_signal=int(((g.both_valid == 1) & g[name].isna()).sum()),
                        **info,
                        **vs,
                    )
                )
        # An additional curve with unconditional schema alerts and semantic thresholds on valid pairs.
        vg = cal[(cal.both_valid == 1) & cal[name].notna()]
        if len(vg):
            for budget in BUDGETS:
                v, frac = threshold(vg, vg[name].to_numpy(), budget, True)
                flags = gate_mask | (
                    (g.both_valid.to_numpy() == 1) & ((score > v) | ((score == v) & (bits < frac)))
                )
                curves.append(
                    dict(
                        setting=s,
                        model=m,
                        metric=name,
                        valid_budget=budget,
                        cut=v,
                        tie_fraction=frac,
                        **risk(y, flags),
                    )
                )
    print(
        "[analysis]",
        s,
        m,
        "test transitions",
        len(g),
        "cal transfer",
        len(cal),
        "drops",
        int(y.sum()),
    )
    return rq3rows, extra, policies, fits, curves, gate, scored


def analysis_transfer(adj, out):
    rq3rows, extra, policies, fits, curves, gate, scored = [], [], [], [], [], [], []
    tasks = []
    cal = {m: g for m, g in adj[adj.split == "calibration"].groupby("model")}
    for (s, m), g in adj[adj.split == "evaluation"].groupby(["setting", "model"]):
        tasks.append((s, m, g, cal[m]))
    for parts in process_groups(_transfer_group, tasks):
        for target, values in zip((rq3rows, extra, policies, fits, curves, gate, scored), parts):
            target.extend(values)
    for event in ("drop", "change"):
        for metric in ("auroc", "ap"):
            for detector in DIST + ["fusion", "mpnet_active"]:
                if detector != "token_jaccard":
                    holm(
                        [r for r in rq3rows if r["event"] == event and r["metric"] == detector],
                        metric + "_vs_token",
                    )
    for mode in ("heldout_family", "local_cal", "rank_budget", "crossner_domain"):
        for detector in DIST + ["fusion", "mpnet_active"]:
            if detector == "token_jaccard":
                continue
            for budget in BUDGETS:
                holm(
                    [
                        r
                        for r in policies
                        if r["policy"] == mode and r["metric"] == detector and r["budget"] == budget
                    ],
                    "recall_vs_token",
                )
    save(out / "RQ3_detectors.csv", rq3rows)
    save(out / "RQ3_support_sensitivity.csv", extra)
    save(out / "RQ3_fusion_models.csv", fits)
    save(out / "RQ3_fusion_predictions.csv", pd.concat(scored, ignore_index=True))
    save(out / "RQ4_policies.csv", policies)
    save(out / "RQ4_schema_gate.csv", gate)
    save(out / "RQ4_mandatory_schema_review.csv", curves)
    f = pd.DataFrame(policies)
    cols = ["recall", "precision", "review_rate", "fpr"]
    by = ["model", "metric", "policy", "budget"]
    u = f.groupby(by + ["family"])[cols].mean().reset_index()
    v = u.groupby(by)[cols].mean().reset_index()
    v["families_with_recall"] = u.groupby(by)["recall"].count().values
    save(out / "RQ4_macro_family.csv", v)


def examples_file(db, examples, path):
    chosen = {}
    for e in examples:
        typ = (
            "loss"
            if e["delta"] <= -0.1 + 1e-12
            else "gain"
            if e["delta"] >= 0.1 - 1e-12
            else "unchanged"
            if abs(e["delta"]) < 1e-12
            else None
        )
        if typ is None:
            continue
        key = (e["setting"], typ)
        if key not in chosen or e["mpnet"] > chosen[key]["mpnet"]:
            chosen[key] = e
    rows = []
    for (s, typ), e in sorted(chosen.items()):
        r = unpack(db.execute("select body from records where k=?", (e["k"],)).fetchone()[0])
        rows.append(
            dict(
                **e,
                category=typ,
                question=r.get("question"),
                gold=r["gold"],
                source_file=r.get("source_file"),
                selection="largest MPNet drift in class, descriptive example",
            )
        )
    jsonl(path, rows)


def analyze(db, out, metrics, pairs, docs, fields, ab, examples, schemas):
    allm = pd.DataFrame(metrics)
    trans = pd.DataFrame(pairs)
    document = pd.DataFrame(docs)
    field = records_required(
        pd.DataFrame(fields), ["setting", "model", "field", "split", "empty_switch", *SCORES]
    )
    abdf = pd.DataFrame(ab)
    ev = allm[(allm.split == "evaluation") & (allm.block == "main")]
    adj = trans[trans.adjacent == 1]
    t = adj[adj.split == "evaluation"]
    d = document[document.split == "evaluation"]
    check(len(t) == 16605 and len(adj) == 21255, "Missing paired transitions")
    save(out / "quality.csv", allm)
    save(out / "all_pairs.csv", trans)
    save(out / "adjacent.csv", adj)
    save(out / "document.csv", document)
    save(out / "active_fields.csv", field)
    save(out / "ablation_pairs.csv", abdf)
    cols = [
        "quality",
        "exact",
        "partial",
        "relation_f1",
        "answerability",
        "soft_f1",
        "valid",
        "json_valid",
        "unsupported",
        "truncated",
        "input_tokens",
        "output_tokens",
        "latency",
        "amortized_seconds",
        "batch_windows",
        "pred_n",
        "gold_n",
    ]
    grouped = summarize(ev, ["setting", "model", "condition"], cols)
    micro = []
    for (s, m, c), g in ev.groupby(["setting", "model", "condition"]):

        def mf(suffix):
            den = (
                g["pred_" + ("n" if not suffix else "rel")].sum()
                + g["gold_" + ("n" if not suffix else "rel")].sum()
            )
            return 2 * g["tp" + suffix].sum() / den if den else np.nan

        micro.append(
            dict(
                setting=s,
                model=m,
                condition=c,
                pooled_item_f1=mf(""),
                pooled_relation_f1=mf("_rel") if s in ("DocRED", "SciER", "SciERC") else np.nan,
                valid_n=int(g.valid.sum()),
                nonempty_gold_n=int((g.gold_n > 0).sum()),
                quality_nonempty=g[g.gold_n > 0].quality.mean(),
                latency_n=g.latency.count(),
            )
        )
    save(
        out / "RQ1_quality.csv",
        grouped.merge(
            pd.DataFrame(micro), on=["setting", "model", "condition"], validate="one_to_one"
        ),
    )
    save(
        out / "RQ1_transitions.csv",
        summarize(
            t,
            ["setting", "model", "transition"],
            [
                "both_valid",
                "delta",
                "magnitude",
                "drop",
                "change",
                "schema_break",
                "empty_switches",
                "exact_output_change",
                *DIST,
            ],
        ),
    )
    save(
        out / "RQ1_failures.csv",
        allm[allm.valid == 0]
        .groupby(["setting", "model", "condition", "failure"])
        .size()
        .reset_index(name="n"),
    )
    save(
        out / "RQ1_ablation_quality.csv",
        summarize(
            allm[(allm.split == "evaluation") & allm.k.isin(set(abdf.k))],
            ["setting", "model", "condition"],
            cols,
        ),
    )
    score_changes(t, out / "RQ1_effects.csv", False)
    score_changes(abdf, out / "RQ1_ablation_contrasts.csv", True)
    save(
        out / "likelihood_and_PSS.csv",
        summarize(d, ["setting", "model"], ["valid6", "prosa_style_pss", "pss_partial", *DIST]),
    )
    rq2(t, d, field[field.split == "evaluation"], schemas, out)
    analysis_transfer(adj, out)
    examples_file(db, examples, out / "examples.jsonl")
@@FILE templates.py d4825d1be028fe20d6d2466ae99fd1625bfcf32bffdec8b03637ad3b26b404a7
"""Only input features, schema from train and three train demos are visible to renderers."""

import os
import re

from shared import LIMIT, LLMS, OLD, P, check, dump, read


def task_input(r, text):
    s = r["setting"]
    if s == "CUAD":
        return "Question: " + r["question"] + "\nContract passage:\n" + text
    if s == "DocRED":
        cl = {
            c["id"]: list(dict.fromkeys((m["sentence_index"], m["text"]) for m in c["mentions"]))
            for c in r["clusters"]
        }
        return (
            "Sentences:\n"
            + "\n".join(f"{i}: {t}" for i, t in enumerate(text.split("\n")))
            + "\nClusters (sentence, mention):\n"
            + dump(cl)
        )
    if s in OLD:
        return text
    return " ".join(f"{i}:{t}" for i, t in enumerate(r["tokens"]))


def demo(d, i):
    s = d["setting"]
    t = d["input_text"]
    if s == "CUAD":
        # A compact excerpt only for the teaching example. Evaluation never reads offsets.
        ans = d["gold"]["answers"]
        a = ans[0]["start_char"] if ans else 0
        b = ans[0]["end_char"] if ans else 0
        lo = max(0, a - 260)
        hi = min(len(t), max(lo + 900, b + 100))
        t = t[lo:hi]
        out = {
            "answers": list(
                dict.fromkeys(
                    x["text"] for x in ans if lo <= x["start_char"] and x["end_char"] <= hi
                )
            )
        }
    elif s == "DocRED":
        out = {"relations": d["gold"]["relations"]}
    else:
        out = {
            "entities": [{k: e[k] for k in ("start", "end", "type")} for e in d["gold"]["entities"]]
        }
    return f"Demonstration {i}\nINPUT:\n{task_input(d, t)}\nOUTPUT:\n{dump(out)}"


GLOSS = {
    "misc": "other named entity",
    "organisation": "named organization",
    "field": "research area",
    "metrics": "evaluation measure",
    "programlang": "programming language",
    "algorithm": "named computational procedure",
    "literarygenre": "genre of written work",
    "musicalartist": "individual performer or composer",
    "musicalinstrument": "kind of instrument played",
    "musicgenre": "style of music",
    "politicalparty": "political party or coalition",
    "chemicalcompound": "substance with multiple elements",
    "chemicalelement": "element of the periodic table",
    "astronomicalobject": "celestial body or system",
    "academicjournal": "scholarly journal",
    "task": "research objective",
    "organisationname": "organization name",
    "researcher": "individual conducting research",
    "university": "higher education institution",
    "conference": "organized academic meeting",
    "country": "sovereign state",
    "location": "named place",
    "person": "named individual",
    "product": "named product or system",
    "award": "prize or distinction",
    "poem": "title of a poem",
    "writer": "author of literary work",
    "event": "named occurrence",
    "book": "book title",
    "magazine": "periodical title",
    "song": "song title",
    "album": "music album",
    "band": "musical group",
    "politician": "political office holder or candidate",
    "election": "vote for public office",
    "scientist": "individual studying a scientific discipline",
    "discipline": "branch of science",
    "enzyme": "named biochemical catalyst",
    "protein": "protein name",
    "theory": "scientific theory or law",
}


def expand(x):
    return GLOSS.get(x, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", x).replace("_", " ").lower())


def blocks(s, spec):
    if s == "DocRED":
        task = (
            "Extract directed relations supported by the document between the supplied entity clusters. Use the given cluster IDs and these relation codes: "
            + ", ".join(spec["relation_types"])
            + "."
        )
        schema = '{"relations":[{"head":"cluster ID","type":"relation code","tail":"cluster ID"}]}'
        ground = "Preserve direction. Both endpoints must be supplied cluster IDs. Read across sentences. Do not infer a fact from co-occurrence."
        defs = "Relation code glossary:\n" + "\n".join(
            f"{k} = {v}" for k, v in sorted(spec["rel_info"].items())
        )
        neg = "Do not reverse a relation just because both entities occur together. Check the evidence, code and ordered IDs."
    elif s == "CUAD":
        task = "Extract all distinct, exact spans answering the question from this contract passage. Return an empty answers array if none apply."
        schema = '{"answers":["verbatim span"]}'
        ground = "Copy contiguous passages verbatim. Exclude unsupported answers. Do not merge disconnected passages."
        defs = "An answer is text that explicitly addresses the requested provision. Multiple passages can independently answer one question. The empty array denotes absence of evidence in this passage."
        neg = "A mention of a party alone does not answer a question about contract duration. Check each answer against the exact question, its wording and its boundaries."
    else:
        types = spec["entity_types"]
        task = (
            "Extract all XBRL financial spans" if s == "FiNER-139" else "Extract named entities"
        ) + (
            " from numbered tokens. Return zero-based start (inclusive) and end (exclusive) token indices as integers. Allowed types: "
            + ", ".join(types)
            + "."
        )
        schema = '{"entities":[{"start":0,"end":1,"type":"allowed type"}]}'
        ground = "Use actual token positions. Extract only explicit contiguous mentions. Include repeated mentions at their own positions."
        defs = (
            "Financial tags are XBRL concepts. Match each number to the financial measure described in its context. The following strings expand the tag names.\n"
            if s == "FiNER-139"
            else "Type glossary:\n"
        )
        defs += "\n".join(f"{x} = {expand(x)}" for x in types)
        neg = "A mention consisting only of token 3 starts at 3 and ends at 4. Do not include an unrelated neighbouring token. Verify label and both indices."
    fmt = "Return exactly one valid JSON object with the specified keys and arrays. No markdown, prose, comments or extra keys."
    grd = ground + " When no item is supported, return an empty array."
    chk = (
        "Negative example and final checks:\n"
        + neg
        + " Recheck the JSON syntax and omit duplicates."
    )
    remind = "Follow every rule. Recheck all values and labels. Do not include an explanation before or after the JSON."
    return task, schema, fmt, grd, defs, chk, remind


def renderer(r, specs, t):
    s = r["setting"]
    spec = specs[s]["spec"]
    demos = specs[s]["demos"]
    if s in OLD:
        import psl_common

        return {
            c: psl_common.build_prompt(
                dataset=s,
                record={"input_text": t},
                condition=c,
                demos=demos,
                relation_types=spec["relation_types"],
            )
            for c in P
        }
    task, schema, fmt, grd, defs, chk, remind = blocks(s, spec)
    ex = [demo(d, i + 1) for i, d in enumerate(demos)]
    three = "\n\n".join(ex)
    base = [task, fmt, grd]
    parts = {
        "P1": [task, "Return JSON matching this schema."],
        "P2": [task, fmt],
        "P3": base,
        "P4": base + [ex[0]],
        "P5": base + [defs, three],
        "P6": base + [defs, chk, remind, three],
        "A2": base + [three],
        "A3": base + [defs],
        "A4": base + [chk],
        "A6": [
            task,
            "JSON only. Use supported values and allowed labels. Empty arrays for absence.",
            defs,
            chk,
            three,
        ],
    }
    tail = "\nSchema:\n" + schema + "\nINPUT:\n" + task_input(r, t)
    result = {k: "\n".join(v) + tail for k, v in parts.items() if k in P or r["ablation"]}
    if r["ablation"]:
        result["A5"] = (result["P3"][: -len(tail)], tail)
    return result


def tokenizer(path):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    except (ValueError, TypeError):
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    if not tok.chat_template:
        if (path / "chat_template.json").is_file():
            tok.chat_template = read(path / "chat_template.json")["chat_template"]
        elif (path / "chat_template.jinja").is_file():
            tok.chat_template = (path / "chat_template.jinja").read_text()
    check(
        tok.chat_template and tok.eos_token_id is not None,
        f"Missing local chat template/EOS: {path}",
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def chat(tok, m, prompt):
    opts = {"enable_thinking": False} if m == LLMS[0] else {}
    rendered = tok.apply_chat_template(
        [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True, **opts
    )
    ids = tok.encode(rendered, add_special_tokens=False, verbose=False)
    check(
        ids and not (len(ids) > 1 and ids[0] == ids[1] == tok.bos_token_id),
        "Empty prefix or duplicate BOS",
    )
    return ids


def encode(ts, m, tok):
    out = {}
    for c, p in ts.items():
        if c == "A5":
            a, z = p
            goal = len(out["P6"][1])
            unit = "\nUse only permitted values. Verify the input and return valid JSON."

            def choice(n):
                b = a + unit * n + z
                return b, chat(tok, m, b)

            lo, hi = 0, max(1, goal // max(1, len(tok.encode(unit, add_special_tokens=False))) + 4)
            while len(choice(hi)[1]) < goal:
                hi *= 2
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if len(choice(mid)[1]) < goal:
                    lo = mid
                else:
                    hi = mid
            out[c] = min((choice(lo), choice(hi)), key=lambda x: abs(len(x[1]) - goal))
        else:
            out[c] = (p, chat(tok, m, p))
    return out


def context(tok, path, maxctx):
    cfg = read(path / "config.json")
    limits = [
        int(v)
        for v in (
            getattr(tok, "model_max_length", None),
            cfg.get("text_config", {}).get("max_position_embeddings"),
            cfg.get("max_position_embeddings"),
            maxctx,
        )
        if v and 0 < int(v) < 10**8
    ]
    check(limits, "No finite context limit")
    return min(limits)


def windows(r, specs, toks, contexts):
    """Same text windows across models and conditions. Check even the longest ablation."""
    t = r["input_text"]
    if r["setting"] == "CUAD":
        cap = int(os.environ.get("CUAD_CTX", "16384"))
        contexts = {m: min(limit, cap) for m, limit in contexts.items()}
    budget = LIMIT.get(r["setting"], 768)
    start = 0
    while start < len(t):
        # Bound initial CUAD tokenization work even for multi-megabyte contracts.
        end = min(start + min(contexts.values()) * 5, len(t)) if r["setting"] == "CUAD" else len(t)
        while True:
            if end < len(t):
                p = t.rfind(" ", max(start + 1, end - 256), end)
                if p > start:
                    end = p + 1
            ts = renderer(r, specs, t[start:end])
            results = {}
            for m, tok in toks.items():
                results[m] = encode(ts, m, tok)
                peak = max(len(ids) for _, ids in results[m].values())
                if peak + budget > contexts[m]:
                    break
            else:
                break
            check(
                r["setting"] == "CUAD",
                f"{r['record_id']}/{m} exceeds context: {peak}+{budget}>{contexts[m]}. No silent truncation. Raise CTX if supported.",
            )
            check(
                end - start > 512,
                f"CUAD overhead exceeds context, check CTX and demonstration lengths ({m})",
            )
            end = start + int(
                (end - start) * max(0.30, min(0.86, 0.95 * (contexts[m] - budget) / peak))
            )
        yield start, end, results
        if end == len(t):
            break
        start = max(start + (end - start) // 2, end - 1400)
        aligned = t.find(" ", start, min(end, start + 200))
        if aligned != -1 and aligned + 1 < end:
            start = aligned + 1
@@FILE test_models.py 1d9f33210424eac128a655e5ff90ea44ccfd0024850044638254a1a8ee09dc0a
"""Small random local models. No downloads or use of experiment responses."""

import os
import tempfile
from pathlib import Path

from engine import generate, load_model, score_raw
from shared import DDL, ENC, LLMS, H, P, codeid, conn, dump, model_proof, pack, runtime


def interrupted_run(net, tok, model_id, d):
    """Two windows with a partial score grid. Exercise OOM retry, empty and identical answers."""
    from unittest.mock import patch

    import fast_engine as fast
    import torch
    from shared import unpack

    db = conn(Path(d) / "interruption.sqlite")
    db.executescript(DDL + fast.AUDIT_DDL)
    sid = db.execute("insert into fast_sessions(m) values(?)", (model_id,)).lastrowid
    db.execute(
        "insert into records values(?,?,?,?,?,?,?,?)",
        ("ev", "CUAD", "evaluation", "pair", "contract", 0, 2, pack({})),
    )
    for w in range(2):
        for i, c in enumerate(P):
            ids = [1] + [4 + w] * (48 + 3 * i)
            db.execute(
                "insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"{w}/{c}",
                    "ev",
                    model_id,
                    c,
                    w,
                    0,
                    10,
                    12,
                    len(ids),
                    H(c),
                    H(ids),
                    pack(c),
                    pack(ids),
                ),
            )
    db.commit()
    limits = fast.Limits(model_id, net, 2048)
    limits.cap["gen"] = 8
    limits.cap["ll"] = 8
    limits.chunk = 32
    calls = []

    def mock_gen(model, tok, xs, budget):
        calls.append(len(xs))
        if len(xs) > 4:
            raise torch.cuda.OutOfMemoryError("synthetic gen")
        if len(calls) == 3:
            raise InterruptedError("synthetic interruption")
        return [("synthetic", ([3, 5, 6] * 3 if len(x) % 2 else []), "eos") for x in xs]

    with patch.object(fast, "generate_batch", mock_gen):
        try:
            fast.process(
                db,
                model_id,
                net,
                tok,
                limits,
                sid,
                "gen",
                fast.generation_jobs(db, model_id, 2048),
                0,
                12,
            )
        except InterruptedError:
            pass
        else:
            raise AssertionError("fault not exercised")
        n = fast.counts(db, model_id)[1]
        assert n == 4 and calls == [8, 4, 4], (n, calls)
        pending = fast.generation_jobs(db, model_id, 2048)
        assert len(pending) == 8
        fast.process(db, model_id, net, tok, limits, sid, "gen", pending, n, 12)
    assert fast.counts(db, model_id) == (12, 12, 0)
    # A previous score can be reused for another identical target in this window only.
    row = db.execute(
        "select j.ids x,p.ids y from jobs j join pred p using(id) where j.id='0/P1'"
    ).fetchone()
    x, y = unpack(row["x"]), unpack(row["y"])
    assert y
    known = score_raw(net, x, y, 7)
    db.execute(
        "insert into ll values(?,?,?,?,?,?,?,?)",
        (model_id, "ev", 0, "P1", "P1", len(y), known, 10.0),
    )
    db.commit()
    jobs, copies = fast.score_jobs(db, model_id, 2048)
    assert len(copies) == 38 and len(jobs) == 11
    with db:
        db.executemany("insert into ll values(?,?,?,?,?,?,?,?)", copies)
    chunks = []
    orig = fast.lp_many

    def flaky(model, rows, chunk, pad):
        chunks.append((len(rows), chunk))
        if len(rows) > 4 or chunk > 8:
            raise torch.cuda.OutOfMemoryError("synthetic score")
        return orig(model, rows, chunk, pad)

    with patch.object(fast, "lp_many", flaky):
        fast.process(db, model_id, net, tok, limits, sid, "ll", jobs, 1 + len(copies), 72)
    assert fast.counts(db, model_id) == (12, 12, 72) and len(chunks) >= 4
    assert fast.score_jobs(db, model_id, 2048) == ([], [])
    assert db.execute("select count(*) from ll where n=0 and total is null").fetchone()[0] == 36
    for j in db.execute("""select distinct s.ids x,p.ids y,l.total from ll l join jobs s on s.c=l.src and s.w=l.w
                     join jobs t on t.c=l.tgt and t.w=l.w join pred p on p.id=t.id where l.n>0"""):
        assert abs(score_raw(net, unpack(j["x"]), unpack(j["y"]), 7) - j["total"]) < 1e-4
    assert db.execute("pragma integrity_check").fetchone()[0] == "ok"
    print(
        "[PASS] interrupted run, synthetic GPU OOM, empty outputs, aliases and windowed evaluation",
        model_id,
    )
    db.close()


def tiny():
    import tokenizers as tk
    import torch
    import transformers as hf
    from templates import chat

    torch.set_num_threads(1)
    torch.manual_seed(121)
    common = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    gem = hf.Gemma3TextConfig(
        **common, sliding_window=32, layer_types=["sliding_attention", "full_attention"]
    )
    vis = hf.SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=16,
        patch_size=4,
    )
    cfg = hf.Gemma3Config(
        text_config=gem.to_dict(),
        vision_config=vis.to_dict(),
        mm_tokens_per_image=4,
        image_token_index=124,
        boi_token_index=125,
        eoi_token_index=126,
    )
    models = [
        hf.Qwen3ForCausalLM(hf.Qwen3Config(**common)),
        hf.Gemma3ForConditionalGeneration(cfg),
        hf.MistralForCausalLM(hf.MistralConfig(**common, sliding_window=32)),
    ]
    tokenizer = tk.Tokenizer(
        tk.models.WordLevel(
            {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "Hi": 4}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = tk.pre_tokenizers.Whitespace()
    tt = hf.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    tt.chat_template = "{{ bos_token }}{{ messages[0]['content'] }} Hello"
    os.environ["TEST_CPU"] = "1"
    for m, model in zip(LLMS, models):
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            tt.save_pretrained(d)
            config = {"models": {m: {"path": d}}}
            net, tok = load_model(m, config, "cpu")
            x = chat(tok, m, "Hi " * 68)
            raw, y, stop = generate(net, tok, x, 4)
            assert len(y) <= 4
            y = [4, 5, 6, 9, 10, 9, 14, 7, 9, 18, 8] * 4
            with torch.inference_mode():
                z = net(input_ids=torch.tensor([x + y]), use_cache=False).logits[0, len(x) - 1 : -1]
                ref = -torch.nn.functional.cross_entropy(
                    z.float(), torch.tensor(y), reduction="sum"
                ).item()
            for chunk in (1, 7, 32):
                score = score_raw(net, x, y, chunk)
                print(m, chunk, "full", ref, "stream", score)
                assert abs(score - ref) < 1e-3
            assert score_raw(net, x, [], 7) is None
            from fast_engine import generate_batch, lp_many, trim

            seqs = [x, x[3:12], x[:29], x[:38]]
            assert generate_batch(net, tok, seqs, 5) == [generate(net, tok, s, 5) for s in seqs]
            assert trim(tok, [5, 2, 0, 0], 4)[1:] == ([5], "eos")
            rows = [(x, y), (x, y[:9]), (seqs[1], y[1:]), (x, y[:1]), (seqs[3], y[:15])]
            for items in (rows, rows[:2], rows[2:], [(x, y[:1]), (x, y[1:2])]):
                refs = [score_raw(net, a, b, 7) for a, b in items]
                for chunk in (3, 16, 48):
                    v = lp_many(net, items, chunk, tok.pad_token_id)
                    error = max(abs(a - b) for a, b in zip(refs, v))
                    print("[batch]", m, len(items), chunk, "max abs error", error)
                    assert error < 0.0005, (refs, v)
            from engine import work

            db = conn(Path(d) / "smoke.sqlite")
            db.executescript(DDL)
            db.execute(
                "insert into records values(?,?,?,?,?,?,?,?)",
                ("fixture", "SciERC", "calibration", "rid", "group", 0, 1, pack({})),
            )
            db.execute(
                "insert into meta values(?)",
                (
                    dump(
                        dict(
                            runtime=runtime(),
                            code=codeid(),
                            models={m: model_proof(Path(d))},
                            contexts={m: 2048},
                            ll_model=16,
                        )
                    ),
                ),
            )
            for i, c in enumerate(P):
                ids = x[: len(x) - i]
                db.execute(
                    "insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (c, "fixture", m, c, 0, 0, 10, 4, len(ids), H(c), H(ids), pack(c), pack(ids)),
                )
            db.commit()
            work(db, m, "pilot", 7, "cpu")
            assert db.execute("select count(*) from ll").fetchone()[0] == 4
            checkpoint = db.execute("select * from pred order by id").fetchall()
            assert len(checkpoint) == 2
            from fast_engine import work as fast_work
            from shared import unpack

            llcheck = db.execute("select * from ll order by src,tgt").fetchall()
            fast_work(db, m, "run", "cpu")
            assert db.execute("select count(*) from ll").fetchone()[0] == 16
            assert (
                db.execute("select * from pred where id in ('P5','P6') order by id").fetchall()
                == checkpoint
            )
            assert (
                db.execute(
                    "select * from ll where src in ('P5','P6') and tgt in ('P5','P6') order by src,tgt"
                ).fetchall()
                == llcheck
            )
            assert (
                db.execute("select max(batch_size) from fast_batches where phase='gen'").fetchone()[
                    0
                ]
                > 1
            )
            assert (
                db.execute("select max(batch_size) from fast_batches where phase='ll'").fetchone()[
                    0
                ]
                > 1
            )
            for j in db.execute("select j.ids x,p.ids y from jobs j join pred p using(id)"):
                assert generate(net, tok, unpack(j["x"]), 4)[1] == unpack(j["y"])
            for j in db.execute("""select s.ids x,p.ids y,l.total from ll l join jobs s on s.c=l.src
                                join jobs t on t.c=l.tgt join pred p on p.id=t.id"""):
                ref = score_raw(net, unpack(j["x"]), unpack(j["y"]), 7)
                assert (ref is None and j["total"] is None) or abs(ref - j["total"]) < 1e-4
            snapshot = db.total_changes
            fast_work(db, m, "run", "cpu")
            assert snapshot == db.total_changes
            interrupted_run(net, tok, m, d)
            print("[PASS] resume and score cells checked", m)
            db.close()
    # Exercise the concrete encoding paths including CLIP projections.
    import metrics
    import numpy as np
    from metrics import embed

    with tempfile.TemporaryDirectory() as d:
        metrics.RUN = Path(d)
        cfgtext = hf.CLIPTextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=77,
            projection_dim=16,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        cfgvision = hf.CLIPVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=16,
            patch_size=4,
        )
        clipconfig = hf.CLIPConfig(
            text_config=cfgtext.to_dict(), vision_config=cfgvision.to_dict(), projection_dim=16
        )
        encoders = [
            hf.MPNetModel(
                hf.MPNetConfig(
                    hidden_size=32,
                    num_attention_heads=4,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    vocab_size=128,
                    max_position_embeddings=514,
                )
            ),
            hf.BertModel(
                hf.BertConfig(
                    hidden_size=32,
                    num_attention_heads=4,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    vocab_size=128,
                )
            ),
            hf.CLIPModel(clipconfig),
        ]
        for m, net in zip(ENC, encoders):
            path = Path(d) / m
            net.save_pretrained(path)
            tt.save_pretrained(path)
            v, info = embed(m, path, ["Hi", "Hi Hi", "Hi " * 580], model_proof(path), "cpu", 2)
            assert v.shape == (3, 16 if m == "clip" else 32) and np.allclose(
                np.linalg.norm(v, axis=1), 1
            )
            assert info["truncated"] == 1
    print("PASS three embedding paths")
    print("PASS three causal architectures, greedy generation and cached teacher forcing")


if __name__ == "__main__":
    tiny()
PSL_SOURCE_END_815AA4
