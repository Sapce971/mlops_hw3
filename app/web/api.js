export class ApiError extends Error {
  constructor(status) {
    super({
      401: "Проверьте токен доступа.",
      404: "Запись недоступна. Обновите список.",
      409: "Данные изменились или диалог занят. Обновите диалог и повторите запрос.",
      422: "Проверьте заполненные поля.",
      429: "Все обработчики заняты. Повторите запрос позже.",
      502: "Сервис временно недоступен.",
      503: "Сервис временно недоступен.",
      504: "Время ожидания истекло. Попробуйте ещё раз.",
      limit_reached: "Достигнут лимит запроса. Попробуйте упростить вопрос.",
    }[status] || "Не удалось выполнить запрос.");
    this.status = status;
  }
}

export async function request(token, path, method = "GET", data, headers = {}, signal) {
  const response = await fetch(path, {
    method, signal, cache: "no-store",
    headers: {Authorization: "Bearer " + token, "Content-Type": "application/json", ...headers},
    body: JSON.stringify(data),
  });
  if (!response.ok) throw new ApiError(response.status);
  return response;
}

// The server sends a single JSON data line per numbered event. Reads may end
// anywhere in a frame, including between bytes of the same UTF-8 character.
export async function readStream(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let sequence = 0;
  let requestId;
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) throw new Error("Incomplete stream");
      buffer += value;
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) {
        const fields = {};
        for (const line of frame.split(/\r?\n/)) {
          const pos = line.indexOf(":");
          if (pos > 0) fields[line.slice(0, pos)] = line.slice(pos + 1).trimStart();
        }
        const data = JSON.parse(fields.data);
        if (sequence === 0 && fields.event === "start") requestId = data.request_id;
        if (!requestId || data.request_id !== requestId || Number(fields.id) !== ++sequence) {
          throw new Error("Unexpected event");
        }
        if (fields.event === "error") {
          const status = {context_changed: 409, deadline: 504, limit_reached: "limit_reached"};
          throw new ApiError(status[data.code] || 502);
        }
        if (fields.event === "done" && data.state === "completed") return data;
        onEvent(fields.event, data);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}
