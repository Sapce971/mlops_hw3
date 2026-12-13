"""Bounded Chat Completions tool selection for a single authenticated turn."""

from dataclasses import dataclass, field
from uuid import UUID

import httpx
from pydantic import ValidationError

from . import rag, runtime, tools
from .model_api import ModelAPI
from .streaming import Events
from .tools import CONFIG, FUNCTIONS, LIMITS, ToolError

ERRORS = {
    "not_found_or_forbidden": "Обращение не найдено или у вас нет доступа к нему.",
    "access_denied": "Недостаточно прав для этого действия.",
    "invalid_arguments": "Параметры инструмента не прошли проверку. Уточните запрос.",
    "unknown_tool": "Такой инструмент недоступен.",
    "invalid_result": "Ответ сервиса не прошёл проверку.",
    "domain_unavailable": "Сервис временно недоступен. Не удалось проверить данные.",
    "repeat_limit": "Остановлено повторение одного и того же вызова.",
    "step_limit": "Достигнут лимит шагов агента.",
    "call_limit": "Достигнут лимит вызовов инструментов.",
    "conflict": "Черновик уже изменён или подтверждён.",
}


async def choose(chat: ModelAPI, messages: list[dict]) -> dict:
    available = FUNCTIONS if len(messages) == 2 else [
        spec for spec in FUNCTIONS if spec["function"]["name"] not in {"create_ticket", "get_account"}
    ]
    return await chat.chat(messages, tools=available, max_tokens=LIMITS["max_tokens"],
                           temperature=LIMITS["temperature"])


@dataclass
class Agent:
    user_id: str
    scenario: UUID | None
    client: httpx.AsyncClient
    chat: ModelAPI
    embeddings: ModelAPI
    vector: list[float] | None
    pending: dict | None
    payload: dict
    trace: dict
    events_out: Events | None = None
    account: dict | None = None
    proposal: dict | None = None
    replies: list[str] = field(default_factory=list)
    seen: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def reserve(self, name, args):
        if len(self.events) >= LIMITS["calls"]:
            raise ToolError("call_limit")
        # A planning hint never changes the HTTP resource or circumvents repeat limits.
        key = (name, "" if name == "get_account" else rag.encode(args.model_dump()))
        if self.seen.get(key, 0) >= LIMITS["identical_calls"]:
            raise ToolError("repeat_limit")
        self.seen[key] = self.seen.get(key, 0) + 1
        event = {"name": name, "step": self.trace["steps"], "status": "started"}
        self.events.append(event)
        return event

    async def execute(self, name, args):
        if name == "get_service_status" and self.account is None:
            await self.execute("get_account", tools.AccountLookup())
        event = self.reserve(name, args)
        if self.events_out:
            await self.events_out.emit("status", stage="tool", name=name)
        with runtime.span("tool." + name, "TOOL", step=self.trace["steps"]) as info:
            feedback = await self.invoke(name, args, event)
            if name == "get_account" and self.account["plan"] in {"Starter", "Team", "Business"}:
                info["plan"] = self.account["plan"]
            elif name == "get_service_status":
                info["service"] = args.service_id
            elif name == "create_ticket":
                info["phase"] = event["phase"]
            return feedback

    async def invoke(self, name, args, event):
        if name == "search_knowledge":
            query = args.query
            context, details = await rag.search_knowledge(
                query, self.user_id, self.embeddings, self.scenario,
                vector=self.vector if query == self.payload["question"] else None,
            )
            try:
                result = tools.SearchResult(passages=context)
            except ValidationError:
                raise ToolError("invalid_result") from None
            self.payload["passages"] = result.model_dump()["passages"]
            self.trace.update(details)
            event["included"] = len(context)
            # Raw documents never participate in choosing subsequent tools.
            feedback = {"found": len(context)}
        elif name == "create_ticket":
            draft = await tools.propose(self.client, args, self.pending)
            self.proposal = draft.model_dump(mode="json")
            event["phase"] = "replace" if self.pending else "prepare"
            feedback = {"prepared": True}
        else:
            data = await tools.read(self.client, name, args)
            if name == "get_account":
                self.account = data.model_dump()
                self.payload["account"] = self.account
                feedback = {"plan": data.plan, "region": data.region}
                event["result"] = feedback
            elif name == "get_service_status":
                if data.region != self.account["region"] or data.service_id != args.service_id:
                    raise ToolError("invalid_result", 502)
                event["service_id"] = data.service_id
                incident = f" ({data.incident_id})" if data.incident_id else ""
                self.replies.append(f"{data.service_id}, регион {data.region} — {data.status}{incident}. "
                                    f"{data.description}")
                feedback = {"status": data.status, "region": data.region}
                event["result"] = feedback
            else:
                self.replies.append(f"Обращение {data.ticket_id} — {data.status}, {data.priority}. "
                                    f"{data.subject}. {data.description}")
                feedback = {"status": data.status}
        event["status"] = "ok"
        return feedback

    async def plan(self, check_memory):
        prompt = CONFIG["planner"]["prompt"]
        pending = {k: v for k, v in (self.pending or {}).items() if k != "proposal_id"}
        payload = {**self.payload, "pending": pending}
        if payload["history"]:
            # Keep the active question adjacent to the planner's decision, after the history.
            prompt += CONFIG["planner"]["history_hint"]
            payload["question"] = payload.pop("question")
        prompt += rag.ANSWER["model_suffix"].get(self.chat.endpoint.model, "")
        runtime.snapshot(has_pending=bool(pending))
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": rag.encode(payload)}]
        self.trace.update(tools=self.events, steps=0, limits={
            k: LIMITS[k] for k in ("steps", "calls", "identical_calls")
        })
        for step in range(1, LIMITS["steps"] + 1):
            self.trace["steps"] = step
            await check_memory()
            response = await choose(self.chat, list(messages))
            raw = response.get("tool_calls")
            if raw is None or raw == []:
                content = response.get("content") or ""
                if not isinstance(content, str):
                    raise ToolError("invalid_result")
                return content.strip().upper()
            if not isinstance(raw, list):
                raise ToolError("invalid_arguments")
            if len(raw) + len(self.events) > LIMITS["calls"]:
                raise ToolError("call_limit")
            calls = [tools.parse_call(item) for item in raw]
            if len({call.id for call, _ in calls}) != len(calls):
                raise ToolError("invalid_arguments")
            if (self.events or len(calls) > 1) and any(c.function.name == "create_ticket" for c, _ in calls):
                raise ToolError("invalid_arguments")
            if sum(c.function.name == "search_knowledge" for c, _ in calls) > 1:
                raise ToolError("repeat_limit")
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": [call.model_dump() for call, _ in calls]})
            # Resolve the region once even if parallel calls arrive in the opposite order.
            for call, args in sorted(calls, key=lambda item: item[0].function.name != "get_account"):
                result = await self.execute(call.function.name, args)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": rag.encode(result)})
            # Only an account lookup can require a follow-up decision based on the plan.
            # Never let a completed read turn into a proposal by continuing the loop.
            if any(call.function.name != "get_account" for call, _ in calls):
                return "DONE"
            if calls[0][1].account_only:
                return "DONE"
        raise ToolError("step_limit")

    async def run(self, verify, check_memory):
        try:
            decision = await self.plan(check_memory)
        except ToolError as exc:
            if self.events and self.events[-1]["status"] == "started":
                self.events[-1]["status"] = exc.code
            self.trace["stop_reason"] = exc.code
            outcome = "limit_reached" if exc.code.endswith("_limit") else "tool_error"
            return ERRORS.get(exc.code, "Действие недоступно."), [], outcome
        if self.proposal:
            return "Черновик подготовлен. Проверьте его и подтвердите отправку отдельно.", [], "proposed"
        if not self.events:
            if decision == "GREETING":
                return "Здравствуйте! Чем помочь с NimbusDesk?", [], "greeting"
            if decision == "CONFIRM" or self.pending and decision != "MEMORY":
                return "Для отправки подтвердите конкретный черновик отдельно.", [], "confirmation_required"
        if self.payload["passages"] or not self.events and decision == "MEMORY":
            await check_memory()
            hint = CONFIG["planner"]["account_hint"] if self.account else ""
            answer, sources, outcome = await verify(self.payload, self.trace, hint)
            if sources or outcome == "recalled" or not self.events:
                return " ".join([*self.replies, answer]), sources, outcome
            return answer, sources, outcome
        if self.replies:
            return " ".join(self.replies), [], "answered"
        if self.account:
            a = self.account
            return (f"Текущий тариф — {a['plan']}. Занято {a['storage_used_gib']} ГиБ "
                    f"из {a['storage_limit_gib']} ГиБ. Регион — {a['region']}.", [], "answered")
        return rag.UNKNOWN, [], "insufficient_evidence"
