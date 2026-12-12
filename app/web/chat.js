import {request, readStream, ApiError} from "./api.js";
import {openMemory} from "./memory.js";

const $ = selector => document.querySelector(selector);
const query = $("#query");
const conversation = $("#conversation");
const login = $("#login");
const mobile = matchMedia("(max-width: 760px)");
const stages = {
  planning: "Подбираю способ ответа…", generating: "Готовлю ответ…",
  search_knowledge: "Ищу в документации…", get_account: "Проверяю тариф…",
  get_ticket: "Проверяю обращение…", get_service_status: "Уточняю состояние сервиса…",
  create_ticket: "Готовлю черновик…",
};
let token = "";
let afterLogin;
let dialogs = [];
let active;

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(label, className, action) {
  const node = element("button", className, label);
  node.onclick = action;
  return node;
}

async function api(...args) {
  return (await request(token, ...args)).json();
}

function errorText(error) {
  return error instanceof ApiError ? error.message : "Связь прервана. Попробуйте ещё раз.";
}

function thread({dialog_id, title} = {}) {
  return {
    id: dialog_id, title, view: element("div", "thread"), input: "", notice: "",
    get path() { return "/dialogs/" + this.id; },
  };
}

function sidebar() {
  const nav = $("#history");
  nav.replaceChildren();
  if (!dialogs.length) {
    const hint = token ? "Здесь появятся ваши диалоги." : "Войдите, чтобы увидеть свои диалоги.";
    nav.append(element("p", "", hint));
  }
  for (const item of dialogs) {
    const row = button("", item.run ? "busy" : "", () => select(item));
    row.title = item.title || "Новый диалог";
    row.setAttribute("aria-current", String(item === active));
    const icon = $("#toggle svg").cloneNode(true);
    icon.querySelector("use").setAttribute("href", "#chat");
    row.append(icon, element("span", "", row.title));
    nav.append(row);
  }
  $("#profile").textContent = token ? "Выйти" : "Войти";
  $("#account > svg use").setAttribute("href", token ? "#exit" : "#arrow");
}

function controls() {
  const sending = !!active.run;
  $("#send use").setAttribute("href", sending ? "#stop" : "#up");
  $("#send").title = sending ? "Остановить" : "Отправить";
  $("#send").setAttribute("aria-label", $("#send").title);
  $("#send").disabled = !sending && (active.busy || !query.value.trim());
  query.disabled = !!active.busy;
  query.readOnly = sending;
  query.style.height = "auto";
  query.style.height = query.scrollHeight + "px";
}

function render(item) {
  if (item !== active) return;
  $("#title").textContent = item.title || "Помощник поддержки";
  $("#notice").textContent = item.notice;
  $("#workspace").classList.toggle("empty", !item.view.childElementCount);
  if (conversation.firstChild !== item.view) conversation.replaceChildren(item.view);
  query.value = item.input;
  sidebar();
  controls();
  conversation.scrollTop = conversation.scrollHeight;
}

function message(item, role, content) {
  const row = element("article", role);
  item.view.append(row);
  if (role === "user") {
    row.textContent = content;
  } else {
    const body = element("div", "");
    body.append(element("p", "", content));
    row.append(body);
    return body;
  }
}

function citations(body, sources) {
  if (!sources?.length) return;
  const details = element("details", "");
  details.append(element("summary", "", "Источники (" + sources.length + ")"));
  for (const source of sources) {
    details.append(element("strong", "", source.document_id + " · v" + source.version),
                   element("blockquote", "", source.quote));
  }
  body.append(details);
}

function showDraft(item, draft) {
  const card = element("section", "draft");
  const buttons = element("div", "buttons");
  const confirm = button("Подтвердить и отправить", "primary", async () => {
    if (item.busy || item.run) return;
    item.busy = true;
    confirm.disabled = edit.disabled = true;
    item.notice = "";
    render(item);
    try {
      const {ticket} = await api(item.path + "/confirm", "POST", {proposal_id: draft.proposal_id},
                                 {"Idempotency-Key": "confirm-" + draft.proposal_id});
      item.receipt = "Обращение " + ticket.ticket_id + " создано.";
      card.replaceWith(element("div", "receipt", item.receipt));
    } catch (error) {
      item.notice = errorText(error);
      if (error.status === 409) card.remove();
    } finally {
      item.busy = false;
      confirm.disabled = edit.disabled = false;
      render(item);
    }
  });
  const edit = button("Изменить", "secondary", () => {
    if (!item.input) item.input = "Измени черновик обращения: ";
    render(item);
    query.focus();
  });
  buttons.append(edit, confirm);
  card.append(element("small", "", "Черновик обращения · " + draft.service_id + " · " + draft.priority),
              element("h2", "", draft.subject), element("p", "", draft.description), buttons);
  item.view.append(card);
}

async function select(item) {
  document.body.classList.remove("opened");
  active = item;
  if (!item.id || item.busy || item.run) return render(item);
  item.busy = true;
  item.notice = "Загружаю диалог…";
  render(item);
  try {
    const [history, proposal] = await Promise.all([api(item.path + "/messages"), api(item.path + "/proposal")]);
    item.view.replaceChildren();
    for (const entry of history) {
      const body = message(item, entry.role, entry.content);
      if (body) citations(body, entry.sources);
    }
    item.title = history[0]?.content.slice(0, 90);
    if (item.receipt) item.view.append(element("div", "receipt", item.receipt));
    if (proposal) showDraft(item, proposal);
    item.notice = "";
  } catch (error) {
    item.notice = errorText(error);
  } finally {
    item.busy = false;
    render(item);
  }
}

function requireLogin(action) {
  if (token) return action();
  afterLogin = action;
  document.body.classList.remove("opened");
  $("#login [role=alert]").textContent = "";
  login.showModal();
}

$("#signIn").onsubmit = async event => {
  event.preventDefault();
  const candidate = $("#token").value.trim();
  const submit = $("#signIn button");
  submit.disabled = true;
  try {
    const response = await request(candidate, "/dialogs");
    const data = await response.json();
    if (!login.open) return;
    token = candidate;
    dialogs = data.map(thread);
    login.close();
    sidebar();
    afterLogin();
  } catch (error) {
    $("#login [role=alert]").textContent = errorText(error);
  } finally {
    submit.disabled = false;
  }
};
login.onclose = () => $("#signIn").reset();
$("#account").onclick = () => {
  if (!token) return requireLogin(() => query.focus());
  active.run?.abort();
  for (const item of dialogs) item.run?.abort();
  token = "";
  dialogs = [];
  select(thread());
};
$("#memory").onclick = () => requireLogin(() => openMemory(api, errorText));

async function send(item) {
  const text = item.input.trim();
  if (item.busy || item.run || !text) return;
  const run = new AbortController();
  let replay = false;
  const key = item.retry?.text === text ? item.retry.key : crypto.randomUUID();
  item.retry = null;
  item.run = run;
  item.input = item.notice = "";
  const draft = item.view.querySelector(".draft");
  draft?.remove();
  message(item, "user", text);
  const user = item.view.lastChild;
  const body = message(item, "assistant", "");
  const stage = element("div", "stage", "Отправляю вопрос…");
  stage.setAttribute("role", "status");
  body.prepend(stage);
  const answer = body.querySelector("p");
  render(item);
  try {
    if (!item.id) {
      const response = await request(token, "/dialogs", "POST", undefined, {}, run.signal);
      item.id = (await response.json()).dialog_id;
      run.signal.throwIfAborted();
      dialogs.unshift(item);
    }
    if (!item.title) item.title = text.slice(0, 90);
    sidebar();
    const response = await request(token, item.path + "/messages/stream", "POST", {query: text},
                                   {"Idempotency-Key": key, Accept: "text/event-stream"}, run.signal);
    const result = await readStream(response, (event, data) => {
      if (event === "start") replay = data.replay;
      if (event === "status") stage.textContent = stages[data.name || data.stage] || "Проверяю данные…";
      if (event === "delta") {
        const follow = conversation.scrollHeight - conversation.clientHeight - conversation.scrollTop < 70;
        stage.remove();
        answer.append(data.text);
        if (active === item && follow) conversation.scrollTop = conversation.scrollHeight;
      }
    });
    stage.remove();
    citations(body, result.sources);
    if (result.proposal && !replay) showDraft(item, result.proposal);
    else if (draft) item.view.append(draft);
  } catch (error) {
    replay = false;
    user.remove();
    body.parentNode.remove();
    if (draft) item.view.append(draft);
    item.input = text;
    if (!item.view.childElementCount) item.title = "";
    item.notice = run.signal.aborted ? "Ответ остановлен." : errorText(error);
    if (item.id && !run.signal.aborted && !(error instanceof ApiError)) item.retry = {text, key};
  } finally {
    item.run = null;
    if (replay && active === item) await select(item);
    else render(item);
    if (active !== item) sidebar();
  }
}

$("#composer").onsubmit = event => {
  event.preventDefault();
  if (active.run) active.run.abort();
  else requireLogin(() => send(active));
};
query.oninput = () => {
  active.input = query.value;
  controls();
};
query.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!active.run && !$("#send").disabled) $("#composer").requestSubmit();
  }
};
for (const example of document.querySelectorAll("#examples button")) {
  example.onclick = () => {
    if (active.busy) return;
    active.input = example.dataset.query;
    render(active);
    query.focus();
  };
}
for (const close of document.querySelectorAll(".close")) close.onclick = () => close.closest("dialog").close();
$("#new").onclick = () => { select(thread()); query.focus(); };
$("#toggle").onclick = () => document.body.classList.toggle(mobile.matches ? "opened" : "collapsed");
$("#shade").onclick = () => document.body.classList.remove("opened");
document.addEventListener("keydown", event => {
  if (event.key === "Escape") document.body.classList.remove("opened");
});
window.addEventListener("resize", controls);
select(thread());
