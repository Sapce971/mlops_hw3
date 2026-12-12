const modal = document.querySelector("#facts");
const list = modal.querySelector("#entries");
const key = modal.querySelector("#key");
const value = modal.querySelector("#value");
const form = modal.querySelector("form");
const alert = modal.querySelector("[role=alert]");
const reset = modal.querySelector("#reset");
const save = modal.querySelector("#save");

export function openMemory(api, errorText) {
  let editing;
  let busy = false;
  let closed = false;

  function editor(fact) {
    editing = fact;
    key.disabled = !!fact;
    key.value = fact?.memory_key || "";
    value.value = fact?.value || "";
    save.textContent = fact ? "Сохранить" : "Добавить факт";
    reset.hidden = !fact;
    alert.textContent = "";
    if (fact) value.focus();
  }

  function entry(fact) {
    const row = document.createElement("div");
    row.className = "entry";
    const name = document.createElement("strong");
    name.textContent = fact.memory_key;
    const version = document.createElement("small");
    version.textContent = " · v" + fact.version + (fact.indexed ? "" : " · ожидает индексации");
    const text = document.createElement("p");
    text.textContent = fact.value;
    const edit = document.createElement("button");
    edit.textContent = "Изменить";
    edit.className = "link";
    edit.onclick = () => editor(fact);
    const remove = document.createElement("button");
    remove.textContent = "Удалить";
    remove.className = "link danger";
    remove.onclick = () => {
      if (window.confirm("Удалить факт «" + fact.memory_key + "»?")) update("DELETE", fact);
    };
    row.append(name, version, text, edit, remove);
    return row;
  }

  async function update(method, fact) {
    if (busy) return;
    busy = true;
    list.inert = form.inert = true;
    alert.textContent = "";
    try {
      if (method === "POST") {
        await api("/memory", method, {memory_key: key.value.trim(), value: value.value.trim()});
      } else if (fact) {
        const data = method === "PUT" ? {value: value.value.trim()} : undefined;
        await api("/memory/" + fact.fact_id, method, data, {"X-Fact-Version": fact.version});
      }
      if (closed) return;
      editor();
      const entries = await api("/memory");
      if (!closed) list.replaceChildren(...entries.map(entry));
    } catch (error) {
      if (closed) return;
      alert.textContent = error.status === 409
        ? method === "POST" ? "Такой ключ уже есть." : "Факт изменился. Откройте память заново."
        : errorText(error);
    } finally {
      if (!closed) busy = list.inert = form.inert = false;
    }
  }

  form.onsubmit = event => {
    event.preventDefault();
    update(editing ? "PUT" : "POST", editing);
  };
  reset.onclick = () => editor();
  modal.onclose = () => {
    closed = true;
    list.replaceChildren();
    editor();
  };
  modal.showModal();
  update();
}
