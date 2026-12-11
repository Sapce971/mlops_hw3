# Шаг 01. Подготовка окружения NimbusDesk

В Docker Compose запущены четыре контейнера. Оба сервиса FastAPI, PostgreSQL с pgvector и Phoenix прошли проверку до и после перезапуска. Из сети Compose доступны обе модели хостовой Ollama. [Чек-лист шага](../plan/01-environment.md)

## Что сделано

Два HTTP-сервиса используют один образ Python 3.12.11 с FastAPI 0.116.1 и Uvicorn 0.35.0. У каждого своя точка входа и маршрут `/health`. PostgreSQL и Phoenix хранят данные в отдельных именованных томах проекта `nimbusdesk`. Расширение `vector` подключается при создании базы. [Compose](../compose.yaml) · [Dockerfile](../Dockerfile) · [Инициализация pgvector](../docker/init/01-vector.sql)

Пароль базы и четыре токена тестовых пользователей генерируются при первом запуске. Файл `.env` доступен только владельцу и исключён из Git и контекста сборки Docker. Повторный `make init` в отдельном каталоге сохранил все секреты и вручную изменённый порт. [Генератор настроек](../tools/init_env.py) · [Пример окружения](../.env.example)

## Результаты проверки

Проверка выполнена с Docker Compose v5.8.1.

| Проверка | Первый запуск | После `make down` и `make up` |
|---|---|---|
| [Агент](http://localhost:8000/health) | HTTP 200, `agent` | HTTP 200, `agent` |
| [Предметный API](http://localhost:8100/health) | HTTP 200, `domain` | HTTP 200, `domain` |
| PostgreSQL 17.8, сохранность кластера | Получен исходный идентификатор | Идентификатор совпал |
| pgvector 0.8.1, расстояние между `[1,0]` и `[0,0]` | 1 | 1 |
| [Phoenix 11.35.0](http://localhost:6006), маршрут `/healthz` | HTTP 200 | HTTP 200 |
| Ollama, `qwen3:8b` | Есть в `GET /v1/models` | Есть в списке |
| Ollama, `qwen3-embedding:0.6b` | Есть в `GET /v1/models` | Есть в списке |

Проверка моделей ограничена запросом списка. Генерация, поток и вызовы инструментов относятся к [шагу 02](../plan/02-model-api.md).

## Как воспроизвести

Понадобятся Git, Make, Python 3.10+, Docker с Compose v2.20+ и запущенная Ollama. На хосте для файлов двух моделей потребуется около 6 ГБ сверх образов Docker. Из корня проекта выполните

```sh
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
make up
make health
cluster_id() {
    docker compose exec -T db psql -U nimbusdesk -d nimbusdesk -Atc "SELECT system_identifier FROM pg_control_system()"
}
before=$(cluster_id)
make down
make up
make health
after=$(cluster_id)
test -n "$before" && test "$before" = "$after" && echo "Кластер PostgreSQL сохранён"
```

`make up` создаёт `.env`, собирает образ и ждёт готовности сервисов. Для изменения портов и адресов до первого запуска выполните `make init` и отредактируйте `.env`. Сохраните пароль при повторном использовании тома PostgreSQL. [Команды Make](../Makefile)

`make health` возвращает ненулевой код при ошибке одного из обязательных сервисов. Если API модели недоступен или ограничивает просмотр списка, в соответствующей строке выводится `WARN`. [Реализация проверок](../app/health.py)

Сборка использует [зафиксированные версии пакетов](../requirements.txt). После изменения [прямых зависимостей](../requirements.in) обновить их можно командой `uv pip compile requirements.in --python-version 3.12 --universal -o requirements.txt`.

## Варианты подключения моделей

**Ollama на хосте.** При проверке оба API были доступны по адресу `http://host.docker.internal:11434/v1`. Для двух следующих вариантов проверен синтаксис Compose.

**Ollama в контейнере.** Укажите в `.env` профиль и адреса внутри сети Compose

```dotenv
COMPOSE_PROFILES=ollama
LLM_BASE_URL=http://ollama:11434/v1
EMBED_BASE_URL=http://ollama:11434/v1
```

Веса хранятся в отдельном томе. При первом запуске загрузите их внутри контейнера

```sh
make up
docker compose exec ollama ollama pull qwen3:8b
docker compose exec ollama ollama pull qwen3-embedding:0.6b
make health
```

**Облачный API.** Адрес, имя модели и ключ генерации задаются через `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`. Укажите базовый URL с версией API, например `https://provider.example/v1`. Для эмбеддингов предусмотрены независимые `EMBED_BASE_URL`, `EMBED_MODEL` и `EMBED_API_KEY`. При переходе с контейнерной Ollama на внешний сервер выполните `make down`, очистите `COMPOSE_PROFILES`, обновите параметры в `.env` и повторите `make up` и `make health`.

## Остановка и очистка

`make down` сохраняет тома. **`make clean` удаляет данные PostgreSQL, историю Phoenix и веса контейнерной Ollama** в томах проекта. Локальный `.env` и модели хостовой Ollama хранятся отдельно.

При проверке через `docker compose --dry-run --profile ollama down --volumes` Docker показал два тома, подлежащих удалению, — `nimbusdesk_postgres_data` и `nimbusdesk_phoenix_data`. В этом запуске Ollama работала на хосте.
