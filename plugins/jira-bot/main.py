"""Jira Bot v0.3 - Octop tool plugin (kind=tool).

v0.3: EVERY write now re-reads Jira and returns `verified` (true / false / null = could not check).
set_parent no longer reports a false "verified" when the re-read fails. Extra tools (history, worklogs,
watchers, components, versions, clone, bulk, custom fields, permissions, sprint report, velocity) are
registered unless JIRA_EXTRAS=false, so you can keep the tool list (and token use) small.


Octop's agent already does planning, tool calling, retry-by-reasoning, checkpoints and the
approve/reject card (HITL). This file only provides the Jira tools.

What v0.2 adds over v0.1:
  * DISCOVERY   jira_list_issue_types, jira_get_create_metadata, jira_get_edit_metadata,
                jira_list_transitions, jira_list_fields, jira_list_link_types
  * RICHER READS issues now carry type, priority, assignee, labels, due date and parent;
                jira_get_issue_details, jira_get_comments, jira_jql_search, jira_get_board_issues
  * VERIFICATION jira_verify_issue, jira_verify_sprint_membership; create / transition /
                move-to-sprint / change-type re-read Jira and report `verified`
  * NEW WRITES  jira_create_subtask, jira_change_issue_type, jira_set_due_date, jira_set_parent,
                jira_link_issues, jira_unlink_issues, jira_unassign, jira_update_sprint, jira_delete_sprint
  * jira_create now takes the issue type NAME ("Task") or id, resolves it inside the project, and
    checks the type Jira really created. This is the fix for "asked for a Task, got an Epic".

Kept as plain code: project allowlist, writes switch, board/sprint ownership proof, sprint state
checks, agent.operation stamp, writes are never retried, token only goes to *.atlassian.net.

Credentials (per setting, first match wins):
  1. the tool's config form in Dashboard -> Tool management
  2. environment variables: JIRA_BASE_URL JIRA_EMAIL JIRA_API_TOKEN JIRA_PROJECTS
                            JIRA_WRITES_ENABLED JIRA_STORY_POINTS_FIELD
Approval: Settings -> Security -> Human-in-the-loop -> tick every tool in WRITE_TOOLS.
"""

import functools
import json
import os
import re
import uuid
from contextvars import ContextVar
from datetime import datetime
from urllib.parse import urlsplit

import httpx
from octop_harness.plugins import PluginContext, get_tool_config

# ============================================================
# 1. CONFIG
# ============================================================

CONFIG_FIELDS = [
    {"name": "base_url", "type": "text", "required": False},
    {"name": "email", "type": "text", "required": False},
    {"name": "api_token", "type": "password", "required": False},
    {"name": "projects", "type": "text", "required": False},
    {"name": "writes_enabled", "type": "text", "required": False},
    {"name": "story_points_field", "type": "text", "required": False},
]
ENV = {
    "base_url": "JIRA_BASE_URL",
    "email": "JIRA_EMAIL",
    "api_token": "JIRA_API_TOKEN",
    "projects": "JIRA_PROJECTS",
    "writes_enabled": "JIRA_WRITES_ENABLED",
    "story_points_field": "JIRA_STORY_POINTS_FIELD",
}


def load_config(tool_name: str) -> dict:
    try:
        saved = get_tool_config(tool_name) or {}
    except RuntimeError:  # called outside an agent run
        saved = {}
    cfg = {}
    for name, env_name in ENV.items():
        cfg[name] = str(saved.get(name) or "").strip() or os.environ.get(env_name, "").strip()
    cfg["base_url"] = cfg["base_url"].rstrip("/")
    cfg["projects"] = {p.strip().upper() for p in cfg["projects"].split(",") if p.strip()}
    cfg["writes_enabled"] = cfg["writes_enabled"].lower() in {"1", "true", "yes"}
    cfg["story_points_field"] = cfg["story_points_field"] or "customfield_10016"
    return cfg


# ============================================================
# 2. ERRORS AND HINTS  (the agent reads these and decides what to do)
# ============================================================

class JiraError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail


HINTS = {
    "not_configured": "Set base_url, email, api_token and projects (tool config or JIRA_* environment variables).",
    "bad_base_url": "base_url must look like https://your-company.atlassian.net",
    "writes_disabled": "Writes are switched off. An admin must set writes_enabled to true.",
    "project_forbidden": "Not allowed: the project is not in the allowlist (projects setting), or the board/sprint/issue belongs to a different project.",
    "invalid_arguments": "An argument is not valid. Fix it and call again.",
    "credentials_rejected": "Jira rejected the email/token.",
    "permission_denied": "This Jira account may not do that.",
    "not_found": "No such issue, board, sprint or epic (or it is not visible).",
    "invalid_fields": "Jira rejected a field. Call jira_get_create_metadata or jira_get_edit_metadata to see which fields and values are allowed.",
    "issue_type_not_found": "That issue type does not exist in this project. Pick one from the list in detail, or call jira_list_issue_types.",
    "already_that_type": "The issue already has that type. Nothing was changed.",
    "type_change_rejected": "Jira refused the type change through the API (different workflow, fields or hierarchy level, for example Epic to Task). "
    "Tell the user: either use Move in the Jira UI, or create a new issue of the right type and delete the wrong one.",
    "rate_limited": "Jira is rate limiting. Wait a moment, then retry once.",
    "sprint_wrong_state": "Wrong sprint state: only FUTURE can start or be deleted, only ACTIVE can close, "
    "only FUTURE or ACTIVE accepts issues, and a CLOSED sprint cannot be edited.",
    "already_in_status": "The issue is already in that status. Nothing was changed.",
    "transition_not_available": "The workflow does not allow that move from the current status. Call jira_list_transitions.",
    "assignee_not_found": "No assignable person matches that name or email.",
    "assignee_ambiguous": "More than one person matches. Use a full email address.",
    "outcome_unknown": "A write MAY OR MAY NOT have happened. Search Jira before doing it again. "
    "NEVER repeat the write automatically.",
    "bad_response": "Jira returned something unexpected.",
    "field_not_editable": "That field is not editable on this issue. Call jira_get_edit_metadata to see editable fields.",
    "unreachable": "Could not reach Jira.",
}

# ============================================================
# 3. THE JIRA CLIENT
# ============================================================

class Jira:
    """One instance per tool call. Holds the config and makes the HTTP calls."""

    def __init__(self, tool_name: str, write: bool):
        self.cfg = load_config(tool_name)
        self.write = write
        c = self.cfg
        missing = [name for name in ("base_url", "email", "api_token", "projects") if not c[name]]
        if missing:
            raise JiraError("not_configured", "missing: " + ", ".join(missing))
        site = urlsplit(c["base_url"])
        # The token is sent to this host, so only a real Atlassian Cloud site is accepted.
        if site.scheme != "https" or not (site.hostname or "").endswith(".atlassian.net") or site.path not in {"", "/"}:
            raise JiraError("bad_base_url")
        if write and not c["writes_enabled"]:
            raise JiraError("writes_disabled")

    def allow(self, project: str) -> None:
        if project not in self.cfg["projects"]:
            raise JiraError("project_forbidden", project)

    async def call(self, method, path, expected, *, mutation=False, agile=False, **kwargs):
        """One HTTP call. Reads are retried on 429/5xx; writes are NEVER retried."""
        api = "agile/1.0" if agile else "api/3"
        url = f"{self.cfg['base_url']}/rest/{api}/{path}"
        auth = (self.cfg["email"], self.cfg["api_token"])
        attempts = 1 if mutation else 3
        for attempt in range(1, attempts + 1):
            try:
                async with httpx.AsyncClient(timeout=20, follow_redirects=False, trust_env=False) as http:
                    res = await http.request(method, url, auth=auth, headers={"Accept": "application/json"}, **kwargs)
            except httpx.RequestError:
                if mutation:
                    raise JiraError("outcome_unknown") from None  # we cannot know if Jira got it
                if attempt == attempts:
                    raise JiraError("unreachable") from None
                continue
            if res.status_code == expected:
                if expected == 204 or not res.content:  # some 201s (issue links) have no body
                    return {}
                try:
                    return res.json()
                except ValueError:
                    raise JiraError("outcome_unknown" if mutation else "bad_response") from None
            codes = {400: "invalid_fields", 401: "credentials_rejected", 403: "permission_denied",
                     404: "not_found", 422: "invalid_fields", 429: "rate_limited"}
            code = res.status_code
            if mutation:
                raise JiraError(codes.get(code, "outcome_unknown"))
            if (code in {408, 425, 429} or code >= 500) and attempt < attempts:
                continue
            raise JiraError(codes.get(code, "bad_response"), f"HTTP {code}")


_J: ContextVar = ContextVar("jira")


def jira() -> Jira:
    return _J.get()


ALL_TOOLS: dict = {}
WRITE_TOOLS: set = set()
EXTRA_TOOLS: set = set()


def jira_tool(fn=None, *, write: bool = False, extra: bool = False):
    """Decorator for every tool: loads config, blocks disabled writes, converts errors to a short JSON reply."""

    def deco(func):
        name = func.__name__

        @functools.wraps(func)  # keeps the signature, so Octop can build the agent's input schema from it
        async def wrapper(*args, **kwargs):
            token = None
            try:
                token = _J.set(Jira(name, write))
                return await func(*args, **kwargs)
            except JiraError as exc:
                return json.dumps({"error": exc.code, "detail": exc.detail, "hint": HINTS.get(exc.code, "")})
            finally:
                if token is not None:
                    _J.reset(token)

        ALL_TOOLS[name] = wrapper
        if write:
            WRITE_TOOLS.add(name)
        if extra:
            EXTRA_TOOLS.add(name)
        return wrapper

    return deco(fn) if fn else deco


# ============================================================
# 4. VALIDATION HELPERS
# ============================================================

KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,19}-[1-9][0-9]{0,11}$")
PROJECT_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,19}$")
STATUS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,63}$")
PHRASE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,99}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,50}$")
ID_RE = re.compile(r"^[1-9][0-9]{0,19}$")
PERSON_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._@+-]{0,99}$")
MOMENT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?(Z|[+-]\d{2}:\d{2})$")
ORDER_RE = re.compile(r"^[A-Za-z0-9_. ,\"]{1,100}$")
PRIORITIES = {"Highest", "High", "Medium", "Low", "Lowest"}
SPRINT_STATES = {"future", "active", "closed"}
TIME_RE = re.compile(r"^(\d{1,3}[wdhm]\s?){1,4}$")
CF_RE = re.compile(r"^customfield_\d{4,7}$")
PERM_RE = re.compile(r"^[A-Z_]{3,60}(,[A-Z_]{3,60}){0,15}$")
FIELDS = "project,summary,status,issuetype,priority,labels,assignee,duedate,parent"
DETAIL_FIELDS = FIELDS + ",description,subtasks,issuelinks,reporter,created,updated"


def bad(detail: str):
    raise JiraError("invalid_arguments", detail)


def clean_project(value: str) -> str:
    value = str(value).strip().upper()
    if not PROJECT_RE.match(value):
        bad("project")
    jira().allow(value)
    return value


def clean_key(value: str, project: str | None = None) -> str:
    value = str(value).strip().upper()
    if not KEY_RE.match(value):
        bad(f"issue key {value!r}")
    prefix = value.partition("-")[0]
    jira().allow(prefix)
    if project is not None and prefix != project:
        bad(f"{value} is not in project {project}")
    return value


def clean_keys(values: list[str], project: str) -> list[str]:
    if not values or len(values) > 25:
        bad("issue_keys needs 1 to 25 keys")
    return [clean_key(v, project) for v in values]


def clean_limit(limit: int) -> int:
    return max(1, min(int(limit), 25))


def clean_text(value: str, name: str, max_len: int, *, required: bool = False) -> str:
    value = str(value or "").strip()
    if (required and not value) or len(value) > max_len:
        bad(name)
    return value


def clean_moment(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not MOMENT_RE.match(value):
        bad(f"{name} must be ISO 8601 with a time zone, e.g. 2026-12-01T09:00:00.000+05:30")
    return value


def clean_date(value: str, name: str) -> str:
    try:
        datetime.strptime(str(value), "%Y-%m-%d")
    except ValueError:
        bad(f"{name} must be YYYY-MM-DD")
    return str(value)


def clean_labels(labels: list[str] | None) -> list[str]:
    for label in labels or []:
        if not LABEL_RE.match(label):
            bad(f"label {label!r}")
    return list(labels or [])


def check_order(begin: str | None, end: str | None) -> None:
    if begin and end:
        try:
            if datetime.fromisoformat(end) <= datetime.fromisoformat(begin):
                bad("end_date must be after start_date")
        except ValueError:
            bad("dates")


def balanced(text: str) -> bool:
    """True when parentheses balance, ignoring anything inside quotes."""
    depth, quote = 0, None
    for ch in text:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and quote is None


def adf(text: str) -> dict:
    """Jira's rich-text format for a plain-text string."""
    paragraphs = []
    for line in text.split("\n"):
        p = {"type": "paragraph"}
        if line:
            p["content"] = [{"type": "text", "text": line}]
        paragraphs.append(p)
    return {"version": 1, "type": "doc", "content": paragraphs}


def adf_text(node) -> str:
    """Flatten Jira's rich text back to plain text so the agent can read it."""
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    kind = node.get("type")
    if kind == "text":
        return node.get("text", "")
    if kind == "hardBreak":
        return "\n"
    inner = "".join(adf_text(c) for c in node.get("content") or [])
    if kind in {"paragraph", "heading", "listItem", "codeBlock", "blockquote"}:
        inner += "\n"
    return inner


def out(**data) -> str:
    return json.dumps(data, ensure_ascii=False)


# ============================================================
# 5. SHAPING JIRA ANSWERS  (small, predictable output for the agent)
# ============================================================

def brief(data: dict) -> dict:
    try:
        f = data["fields"]
        project = f["project"]["key"]
        jira().allow(project)
        itype = f.get("issuetype") or {}
        return {
            "key": data["key"], "id": data["id"], "project": project,
            "summary": f["summary"], "status": f["status"]["name"],
            "type": {"id": str(itype.get("id", "")), "name": itype.get("name")},
            "priority": (f.get("priority") or {}).get("name"),
            "assignee": (f.get("assignee") or {}).get("displayName"),
            "labels": f.get("labels") or [],
            "due_date": f.get("duedate"),
            "parent": (f.get("parent") or {}).get("key"),
        }
    except (KeyError, TypeError):
        raise JiraError("bad_response") from None


async def lookup(key: str) -> dict:
    return brief(await jira().call("GET", f"issue/{key}", 200, params={"fields": FIELDS}))


def issue_list(data: dict) -> str:
    try:
        return out(issues=[brief(row) for row in data["issues"]])
    except (KeyError, TypeError):
        raise JiraError("bad_response") from None


def sprint_view(row: dict) -> dict:
    try:
        return {"id": row["id"], "name": row["name"], "state": row["state"], "goal": row.get("goal"),
                "start_date": row.get("startDate"), "end_date": row.get("endDate")}
    except (KeyError, TypeError):
        raise JiraError("bad_response") from None


async def board_of(project: str, board_id: int) -> dict:
    """Prove a board belongs to `project` (a board id carries no project key). Fails closed."""
    data = await jira().call("GET", f"board/{int(board_id)}", 200, agile=True)
    location = data.get("location")
    if not isinstance(location, dict) or location.get("projectKey") != project:
        raise JiraError("project_forbidden", f"board {board_id} is not a board of {project}")
    return data


async def sprint_of(project: str, sprint_id: int) -> dict:
    """Prove a sprint belongs to `project` through its board."""
    data = await jira().call("GET", f"sprint/{int(sprint_id)}", 200, agile=True)
    origin = data.get("originBoardId")
    if not isinstance(origin, int) or isinstance(origin, bool):
        raise JiraError("project_forbidden", f"sprint {sprint_id} has no board")
    await board_of(project, origin)
    return sprint_view(data)


async def project_types(project: str) -> list[dict]:
    """Every issue type of the project, straight from Jira (never guessed)."""
    data = await jira().call("GET", f"project/{project}", 200)
    rows = data.get("issueTypes")
    if not isinstance(rows, list):
        raise JiraError("bad_response")
    return [{"id": str(r["id"]), "name": r["name"], "subtask": bool(r.get("subtask")),
             "hierarchy_level": r.get("hierarchyLevel")} for r in rows if "id" in r and "name" in r]


async def resolve_type(project: str, wanted: str) -> dict:
    """Turn a type NAME ("Task") or numeric id into the project's real type. Fails with the valid list."""
    wanted = str(wanted or "").strip()
    if not wanted or len(wanted) > 60:
        bad("issue_type")
    types = await project_types(project)
    if ID_RE.match(wanted):
        hits = [t for t in types if t["id"] == wanted]
    else:
        hits = [t for t in types if t["name"].lower() == wanted.lower()]
    if not hits:
        raise JiraError("issue_type_not_found", "available: " + ", ".join(f"{t['name']} (id {t['id']})" for t in types))
    return hits[0]


async def sprint_members(sprint_id: int, keys: list[str]) -> list[str]:
    """Which of `keys` Jira really lists inside the sprint (asked again, not assumed)."""
    data = await jira().call("GET", f"sprint/{int(sprint_id)}/issue", 200, agile=True,
                             params={"jql": "key in (" + ",".join(keys) + ")", "fields": "summary", "maxResults": 50})
    found = {str(row.get("key")) for row in data.get("issues", [])}
    return [k for k in keys if k in found]


async def reread(key: str) -> dict | None:
    """Read the issue again. None when the re-read itself failed (so the caller reports 'unknown', not 'ok')."""
    try:
        return await lookup(key)
    except JiraError:
        return None


async def read_fields(key: str, fields: str) -> dict | None:
    try:
        data = await jira().call("GET", f"issue/{key}", 200, params={"fields": fields})
        return data.get("fields") or {}
    except JiraError:
        return None


async def count_matching(jql: str) -> int | None:
    """How many issues Jira says match this JQL. None when the check itself failed."""
    try:
        data = await jira().call("POST", "search/jql", 200, json={"jql": jql, "fields": ["summary"], "maxResults": 50})
        return len(data.get("issues", []))
    except JiraError:
        return None


def pick_person(people, wanted: str) -> dict:
    if not isinstance(people, list):
        raise JiraError("bad_response")
    w = wanted.lower()
    exact = [p for p in people if w in {str(p.get("emailAddress", "")).lower(), str(p.get("displayName", "")).lower()}]
    matches = exact or people
    if not matches:
        raise JiraError("assignee_not_found")
    if len(matches) > 1:
        raise JiraError("assignee_ambiguous")
    if not matches[0].get("accountId"):
        raise JiraError("bad_response")
    return matches[0]


async def transition_issue(item: dict, status: str) -> dict:
    if item["status"].lower() == status.lower():
        raise JiraError("already_in_status")
    options = await jira().call("GET", f"issue/{item['id']}/transitions", 200)
    chosen = None
    for option in options.get("transitions", []):
        reached = str((option.get("to") or {}).get("name", "")).lower()
        if status.lower() in {reached, str(option.get("name", "")).lower()}:
            chosen = str(option.get("id", ""))
            break
    if not chosen:
        raise JiraError("transition_not_available")
    await jira().call("POST", f"issue/{item['id']}/transitions", 204, mutation=True, json={"transition": {"id": chosen}})
    got = await reread(item["key"])
    actual = got["status"] if got else None
    return {"key": item["key"], "requested": status, "actual_status": actual,
            "verified": None if actual is None else actual.lower() == status.lower()}


async def sprint_stats(project: str, sprint_id: int) -> dict:
    """Count issues and story points of a sprint (done = Jira status category 'done' right now)."""
    sprint = await sprint_of(project, sprint_id)
    sp = jira().cfg["story_points_field"]
    total_n = done_n = 0
    total_p = done_p = 0.0
    by_status: dict = {}
    start = 0
    for _ in range(8):  # at most 400 issues
        data = await jira().call("GET", f"sprint/{int(sprint_id)}/issue", 200, agile=True,
                                 params={"fields": f"status,{sp}", "startAt": start, "maxResults": 50})
        rows = data.get("issues", [])
        for row in rows:
            f = row.get("fields") or {}
            st = f.get("status") or {}
            points = f.get(sp)
            points = float(points) if isinstance(points, (int, float)) and not isinstance(points, bool) else 0.0
            finished = (st.get("statusCategory") or {}).get("key") == "done"
            total_n += 1
            total_p += points
            by_status[st.get("name")] = by_status.get(st.get("name"), 0) + 1
            if finished:
                done_n += 1
                done_p += points
        start += len(rows)
        if not rows or start >= int(data.get("total", 0) or 0):
            break
    return {"sprint": sprint, "issues_total": total_n, "issues_done": done_n, "points_total": total_p,
            "points_done": done_p, "by_status": by_status}


def link_view(link: dict) -> dict:
    kind = link.get("type") or {}
    if "outwardIssue" in link:
        other, text = link["outwardIssue"], kind.get("outward")
    else:
        other, text = link.get("inwardIssue") or {}, kind.get("inward")
    return {"id": link.get("id"), "relation": text, "issue": other.get("key"), "type": kind.get("name")}


def new_operation() -> str:
    return f"agent-{uuid.uuid4().hex}"


# ============================================================
# 6. READ TOOLS  (run freely; no approval needed)
# ============================================================

@jira_tool
async def jira_search(project: str, status: str | None = None, summary_contains: str | None = None,
                      limit: int = 10, page_token: str | None = None) -> str:
    """Search issues of one project by status or words in the summary. Pass page_token to get the next page."""
    project = clean_project(project)
    clauses = ["project = " + json.dumps(project)]
    if status:
        if not STATUS_RE.match(status):
            bad("status")
        clauses.append("status = " + json.dumps(status))
    if summary_contains:
        if not PHRASE_RE.match(summary_contains):
            bad("summary_contains")
        clauses.append("summary ~ " + json.dumps('"' + summary_contains + '"'))
    body = {"jql": " AND ".join(clauses) + " ORDER BY updated DESC", "fields": FIELDS.split(","),
            "maxResults": clean_limit(limit)}
    if page_token:
        body["nextPageToken"] = page_token
    data = await jira().call("POST", "search/jql", 200, json=body)
    try:
        items = [brief(row) for row in data["issues"]]
    except (KeyError, TypeError):
        raise JiraError("bad_response") from None
    if any(i["project"] != project for i in items):
        raise JiraError("project_forbidden")
    return out(issues=items, next_page_token=data.get("nextPageToken"))


@jira_tool
async def jira_jql_search(project: str, jql: str, limit: int = 10, page_token: str | None = None) -> str:
    """Advanced search: your own JQL conditions, always restricted to one allowed project. Example: assignee is EMPTY AND priority = High."""
    project = clean_project(project)
    text = clean_text(jql, "jql", 1000, required=True)
    if ";" in text or not balanced(text):
        bad("jql has unbalanced parentheses or a semicolon")
    parts = re.split(r"\border\s+by\b", text, maxsplit=1, flags=re.I)
    cond = parts[0].strip()
    order = parts[1].strip() if len(parts) > 1 else "updated DESC"
    if not ORDER_RE.match(order):
        bad("ORDER BY part")
    full = "project = " + json.dumps(project) + (f" AND ({cond})" if cond else "") + " ORDER BY " + order
    body = {"jql": full, "fields": FIELDS.split(","), "maxResults": clean_limit(limit)}
    if page_token:
        body["nextPageToken"] = page_token
    data = await jira().call("POST", "search/jql", 200, json=body)
    try:
        items = [brief(row) for row in data["issues"]]
    except (KeyError, TypeError):
        raise JiraError("bad_response") from None
    if any(i["project"] != project for i in items):  # fail closed if the JQL escaped the project
        raise JiraError("project_forbidden")
    return out(issues=items, next_page_token=data.get("nextPageToken"))


@jira_tool
async def jira_get(key: str) -> str:
    """Get one issue by key (type, status, priority, assignee, labels, due date, parent)."""
    return out(**await lookup(clean_key(key)))


@jira_tool
async def jira_get_issue_details(key: str) -> str:
    """Get everything about one issue: description, subtasks, links, reporter and dates."""
    key = clean_key(key)
    data = await jira().call("GET", f"issue/{key}", 200, params={"fields": DETAIL_FIELDS})
    item = brief(data)
    f = data["fields"]
    item["description"] = adf_text(f.get("description"))[:3000].strip()
    item["reporter"] = (f.get("reporter") or {}).get("displayName")
    item["created"], item["updated"] = f.get("created"), f.get("updated")
    item["subtasks"] = [{"key": s.get("key"), "summary": (s.get("fields") or {}).get("summary"),
                         "status": ((s.get("fields") or {}).get("status") or {}).get("name")}
                        for s in f.get("subtasks") or []]
    item["links"] = [link_view(link) for link in f.get("issuelinks") or []]
    return out(**item)


@jira_tool
async def jira_get_comments(key: str, limit: int = 10) -> str:
    """Read the latest comments of one issue (newest first)."""
    item = await lookup(clean_key(key))
    data = await jira().call("GET", f"issue/{item['id']}/comment", 200,
                             params={"maxResults": clean_limit(limit), "orderBy": "-created"})
    return out(key=item["key"], comments=[
        {"id": c.get("id"), "author": (c.get("author") or {}).get("displayName"), "created": c.get("created"),
         "text": adf_text(c.get("body"))[:1500].strip()} for c in data.get("comments", [])])


@jira_tool
async def jira_list_issue_types(project: str) -> str:
    """List the issue types of a project (Task, Story, Bug, Epic, Subtask...) with their ids. Call this BEFORE creating an issue."""
    project = clean_project(project)
    return out(project=project, issue_types=await project_types(project))


@jira_tool
async def jira_get_create_metadata(project: str, issue_type: str) -> str:
    """Show which fields an issue type needs when created (required fields and allowed values). issue_type is a name or id."""
    project = clean_project(project)
    t = await resolve_type(project, issue_type)
    data = await jira().call("GET", f"issue/createmeta/{project}/issuetypes/{t['id']}", 200,
                             params={"maxResults": 100})
    rows = data.get("fields") or data.get("values") or []
    fields = [{"id": r.get("fieldId") or r.get("key"), "name": r.get("name"), "required": bool(r.get("required")),
               "allowed": [v.get("name") or v.get("value") for v in (r.get("allowedValues") or [])[:15]] or None}
              for r in rows if isinstance(r, dict)]
    return out(project=project, issue_type=t["name"], fields=fields)


@jira_tool
async def jira_get_edit_metadata(key: str) -> str:
    """Show which fields of an existing issue can be edited, and their allowed values."""
    item = await lookup(clean_key(key))
    data = await jira().call("GET", f"issue/{item['id']}/editmeta", 200)
    fields = [{"id": fid, "name": meta.get("name"), "operations": meta.get("operations"),
               "allowed": [v.get("name") or v.get("value") for v in (meta.get("allowedValues") or [])[:15]] or None}
              for fid, meta in (data.get("fields") or {}).items() if isinstance(meta, dict)]
    return out(key=item["key"], editable_fields=fields)


@jira_tool
async def jira_list_transitions(key: str) -> str:
    """List the workflow moves available for one issue right now."""
    item = await lookup(clean_key(key))
    data = await jira().call("GET", f"issue/{item['id']}/transitions", 200)
    return out(key=item["key"], current_status=item["status"], transitions=[
        {"id": t.get("id"), "name": t.get("name"), "to": (t.get("to") or {}).get("name")}
        for t in data.get("transitions", [])])


@jira_tool
async def jira_list_fields(name_contains: str | None = None, limit: int = 25) -> str:
    """List Jira fields (including custom fields) with their ids, optionally filtered by name."""
    data = await jira().call("GET", "field", 200)
    if not isinstance(data, list):
        raise JiraError("bad_response")
    needle = (name_contains or "").strip().lower()
    rows = [{"id": f.get("id"), "name": f.get("name"), "custom": bool(f.get("custom"))}
            for f in data if needle in str(f.get("name", "")).lower()]
    return out(fields=rows[: clean_limit(limit)], total_matching=len(rows))


@jira_tool
async def jira_list_link_types() -> str:
    """List the issue link types (Blocks, Relates, Duplicate...) with their wording."""
    data = await jira().call("GET", "issueLinkType", 200)
    return out(link_types=[{"name": t.get("name"), "inward": t.get("inward"), "outward": t.get("outward")}
                           for t in data.get("issueLinkTypes", [])])


@jira_tool
async def jira_list_boards(project: str, limit: int = 10) -> str:
    """List the Scrum/Kanban boards of one project, with their ids."""
    project = clean_project(project)
    data = await jira().call("GET", "board", 200, agile=True,
                             params={"projectKeyOrId": project, "maxResults": clean_limit(limit)})
    boards = []
    for row in data.get("values", []):
        if (row.get("location") or {}).get("projectKey") == project:  # keep only clearly-this-project boards
            boards.append({"id": row["id"], "name": row["name"], "type": row["type"]})
    return out(boards=boards)


@jira_tool
async def jira_get_board_issues(project: str, board_id: int, limit: int = 10) -> str:
    """List the issues a board shows (what you see on the board, which can differ from a plain search)."""
    project = clean_project(project)
    await board_of(project, board_id)
    data = await jira().call("GET", f"board/{int(board_id)}/issue", 200, agile=True,
                             params={"fields": FIELDS, "maxResults": clean_limit(limit)})
    return issue_list(data)


@jira_tool
async def jira_list_sprints(project: str, board_id: int, state: str | None = None, limit: int = 10) -> str:
    """List the sprints of a Scrum board. state may be future, active or closed."""
    project = clean_project(project)
    await board_of(project, board_id)
    params = {"maxResults": clean_limit(limit)}
    if state:
        if state not in SPRINT_STATES:
            bad("state must be future, active or closed")
        params["state"] = state
    data = await jira().call("GET", f"board/{int(board_id)}/sprint", 200, agile=True, params=params)
    return out(sprints=[sprint_view(r) for r in data.get("values", [])])


@jira_tool
async def jira_sprint_issues(project: str, sprint_id: int, limit: int = 10) -> str:
    """List the issues in one sprint."""
    project = clean_project(project)
    await sprint_of(project, sprint_id)
    data = await jira().call("GET", f"sprint/{int(sprint_id)}/issue", 200, agile=True,
                             params={"fields": FIELDS, "maxResults": clean_limit(limit)})
    return issue_list(data)


@jira_tool
async def jira_backlog(project: str, board_id: int, limit: int = 10) -> str:
    """List the backlog of a board (issues not in any sprint), in rank order."""
    project = clean_project(project)
    await board_of(project, board_id)
    data = await jira().call("GET", f"board/{int(board_id)}/backlog", 200, agile=True,
                             params={"fields": FIELDS, "maxResults": clean_limit(limit)})
    return issue_list(data)


@jira_tool
async def jira_list_epics(project: str, board_id: int, limit: int = 10) -> str:
    """List the epics of a board."""
    project = clean_project(project)
    await board_of(project, board_id)
    data = await jira().call("GET", f"board/{int(board_id)}/epic", 200, agile=True,
                             params={"maxResults": clean_limit(limit)})
    epics = []
    for row in data.get("values", []):
        if str(row.get("key", "")).partition("-")[0] != project:
            raise JiraError("project_forbidden")
        epics.append({"id": row["id"], "key": row["key"], "name": row["name"], "done": bool(row.get("done"))})
    return out(epics=epics)


@jira_tool
async def jira_verify_issue(key: str, issue_type: str | None = None, status: str | None = None,
                            summary: str | None = None, parent_key: str | None = None,
                            due_date: str | None = None) -> str:
    """Re-read an issue from Jira and compare it with what you expect (type, status, summary, parent, due date). Use after every write."""
    item = await lookup(clean_key(key))
    checks = {}
    if issue_type is not None:
        want = str(issue_type).strip().lower()
        checks["issue_type"] = want in {item["type"]["id"], str(item["type"]["name"]).lower()}
    if status is not None:
        checks["status"] = status.strip().lower() == item["status"].lower()
    if summary is not None:
        checks["summary"] = summary.strip() == item["summary"]
    if parent_key is not None:
        checks["parent"] = parent_key.strip().upper() == (item["parent"] or "")
    if due_date is not None:
        checks["due_date"] = due_date.strip() == (item["due_date"] or "")
    return out(actual=item, checks=checks, all_match=all(checks.values()) if checks else None)


@jira_tool
async def jira_verify_sprint_membership(project: str, sprint_id: int, issue_keys: list[str]) -> str:
    """Ask Jira which of these issues are really inside the sprint."""
    project = clean_project(project)
    keys = clean_keys(issue_keys, project)
    sprint = await sprint_of(project, sprint_id)
    present = await sprint_members(sprint_id, keys)
    return out(sprint=sprint["name"], in_sprint=present, missing=[k for k in keys if k not in present],
               all_present=len(present) == len(keys))


# ============================================================
# 7. WRITE TOOLS  (add these names to Settings -> Security -> Human-in-the-loop)
# ============================================================
# Octop pauses BEFORE the tool runs and shows approve / reject. Inside, the code still enforces its own
# rules, because the approval card is a person, not a guarantee.

@jira_tool(write=True)
async def jira_create(project: str, issue_type: str, summary: str, description: str = "",
                      parent_key: str | None = None, priority: str | None = None,
                      labels: list[str] | None = None, due_date: str | None = None) -> str:
    """Create an issue. issue_type is the type NAME (Task, Story, Bug, Epic) or its id, checked against the project. Verifies the type afterwards."""
    project = clean_project(project)
    t = await resolve_type(project, issue_type)
    summary = clean_text(summary, "summary", 255, required=True)
    description = clean_text(description, "description", 5000)
    fields = {"project": {"key": project}, "issuetype": {"id": t["id"]}, "summary": summary}
    if description:
        fields["description"] = adf(description)
    if t["subtask"] and not parent_key:
        bad(f"{t['name']} is a subtask type and needs parent_key")
    if parent_key:
        fields["parent"] = {"key": clean_key(parent_key, project)}
    if priority is not None:
        if priority not in PRIORITIES:
            bad("priority must be one of " + ", ".join(sorted(PRIORITIES)))
        fields["priority"] = {"name": priority}
    if labels:
        fields["labels"] = clean_labels(labels)
    if due_date:
        fields["duedate"] = clean_date(due_date, "due_date")
    op = new_operation()
    raw = await jira().call("POST", "issue", 201, mutation=True,
                            json={"fields": fields, "properties": [{"key": "agent.operation", "value": {"id": op}}]})
    key = str(raw.get("key", ""))
    if key.partition("-")[0] != project:
        raise JiraError("outcome_unknown")
    actual, verified = None, False
    try:  # business check: did Jira create the type that was asked for?
        actual = (await lookup(key))["type"]
        verified = actual["id"] == t["id"]
    except JiraError:
        pass
    result = {"key": key, "id": raw.get("id"), "operation_id": op, "requested_type": t["name"],
              "actual_type": actual, "type_verified": verified}
    if actual is not None and not verified:
        result["warning"] = "Jira created a different type than requested. Tell the user."
    return out(**result)


@jira_tool(write=True)
async def jira_create_subtask(parent_key: str, summary: str, description: str = "",
                              issue_type: str | None = None) -> str:
    """Create a subtask under an issue. issue_type is optional (defaults to the project's first subtask type). Verified afterwards."""
    parent = await lookup(clean_key(parent_key))
    project = parent["project"]
    types = await project_types(project)
    subtypes = [t for t in types if t["subtask"]]
    if issue_type:
        t = await resolve_type(project, issue_type)
        if not t["subtask"]:
            bad(f"{t['name']} is not a subtask type")
    elif subtypes:
        t = subtypes[0]
    else:
        raise JiraError("issue_type_not_found", "this project has no subtask type")
    summary = clean_text(summary, "summary", 255, required=True)
    description = clean_text(description, "description", 5000)
    fields = {"project": {"key": project}, "issuetype": {"id": t["id"]}, "summary": summary,
              "parent": {"key": parent["key"]}}
    if description:
        fields["description"] = adf(description)
    op = new_operation()
    raw = await jira().call("POST", "issue", 201, mutation=True,
                            json={"fields": fields, "properties": [{"key": "agent.operation", "value": {"id": op}}]})
    key = str(raw.get("key", ""))
    if key.partition("-")[0] != project:
        raise JiraError("outcome_unknown")
    got = await reread(key)
    verified = None if got is None else (got["type"]["id"] == t["id"] and got["parent"] == parent["key"])
    return out(key=key, parent=parent["key"], type=t["name"], operation_id=op,
               actual_type=got["type"] if got else None, actual_parent=got["parent"] if got else None,
               verified=verified)


@jira_tool(write=True)
async def jira_update(key: str, summary: str | None = None, description: str | None = None) -> str:
    """Change the summary and/or description of one issue. Verified afterwards."""
    if summary is None and description is None:
        bad("give a summary or a description")
    item = await lookup(clean_key(key))
    fields = {}
    new_summary = new_desc = None
    if summary is not None:
        new_summary = clean_text(summary, "summary", 255, required=True)
        fields["summary"] = new_summary
    if description is not None:
        new_desc = clean_text(description, "description", 5000)
        fields["description"] = adf(new_desc)
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True, json={"fields": fields})
    f = await read_fields(item["key"], "summary,description")
    verified = None
    if f is not None:
        checks = []
        if new_summary is not None:
            checks.append(f.get("summary") == new_summary)
        if new_desc is not None:
            checks.append(adf_text(f.get("description")).strip() == new_desc)
        verified = all(checks)
    return out(key=item["key"], done=True, verified=verified)


@jira_tool(write=True)
async def jira_change_issue_type(key: str, issue_type: str) -> str:
    """Change an existing issue to another type (name or id), for example Epic to Task. Jira may refuse; the result is verified."""
    item = await lookup(clean_key(key))
    t = await resolve_type(item["project"], issue_type)
    if item["type"]["id"] == t["id"]:
        raise JiraError("already_that_type")
    try:
        await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True,
                          json={"fields": {"issuetype": {"id": t["id"]}}})
    except JiraError as exc:
        if exc.code == "invalid_fields":
            raise JiraError("type_change_rejected", f"{item['type']['name']} -> {t['name']}") from None
        raise
    verified = False
    try:
        verified = (await lookup(item["key"]))["type"]["id"] == t["id"]
    except JiraError:
        pass
    return out(key=item["key"], from_type=item["type"]["name"], to_type=t["name"], verified=verified)


@jira_tool(write=True)
async def jira_delete(key: str) -> str:
    """Delete one issue permanently. Asks Jira afterwards whether it is really gone."""
    item = await lookup(clean_key(key))
    await jira().call("DELETE", f"issue/{item['id']}", 204, mutation=True)
    gone = None
    try:
        await jira().call("GET", f"issue/{item['id']}", 200, params={"fields": "summary"})
        gone = False  # still readable
    except JiraError as exc:
        gone = True if exc.code == "not_found" else None
    return out(key=item["key"], deleted=True, verified=gone)


@jira_tool(write=True)
async def jira_comment(key: str, text: str) -> str:
    """Add a plain-text comment to one issue. Returns the new comment id."""
    item = await lookup(clean_key(key))
    text = clean_text(text, "text", 5000, required=True)
    raw = await jira().call("POST", f"issue/{item['id']}/comment", 201, mutation=True, json={"body": adf(text)})
    return out(key=item["key"], done=True, comment_id=raw.get("id"), verified=bool(raw.get("id")))


@jira_tool(write=True)
async def jira_transition(key: str, status: str) -> str:
    """Move one issue to another status (for example In Progress or Done) if its workflow allows it. Verified afterwards."""
    if not STATUS_RE.match(status or ""):
        bad("status")
    item = await lookup(clean_key(key))
    return out(**await transition_issue(item, status))


@jira_tool(write=True)
async def jira_assign(key: str, assignee: str) -> str:
    """Assign one issue to a person, by display name or email address. Verified afterwards."""
    if not PERSON_RE.match(assignee or ""):
        bad("assignee")
    item = await lookup(clean_key(key))
    people = await jira().call("GET", "user/assignable/search", 200,
                               params={"issueKey": item["key"], "query": assignee})
    person = pick_person(people, assignee)
    await jira().call("PUT", f"issue/{item['id']}/assignee", 204, mutation=True, json={"accountId": person["accountId"]})
    f = await read_fields(item["key"], "assignee")
    verified = None if f is None else (f.get("assignee") or {}).get("accountId") == person["accountId"]
    return out(key=item["key"], assignee=person.get("displayName"), verified=verified)


@jira_tool(write=True)
async def jira_unassign(key: str) -> str:
    """Remove the assignee from one issue. Verified afterwards."""
    item = await lookup(clean_key(key))
    await jira().call("PUT", f"issue/{item['id']}/assignee", 204, mutation=True, json={"accountId": None})
    f = await read_fields(item["key"], "assignee")
    return out(key=item["key"], assignee=None, verified=None if f is None else f.get("assignee") is None)


@jira_tool(write=True)
async def jira_set_fields(key: str, priority: str | None = None, add_labels: list[str] | None = None,
                          remove_labels: list[str] | None = None) -> str:
    """Set the priority (Highest, High, Medium, Low, Lowest) and/or add or remove labels. Other labels are kept. Verified afterwards."""
    if priority is None and not add_labels and not remove_labels:
        bad("give a priority or labels")
    if priority is not None and priority not in PRIORITIES:
        bad("priority must be one of " + ", ".join(sorted(PRIORITIES)))
    add, remove = clean_labels(add_labels), clean_labels(remove_labels)
    item = await lookup(clean_key(key))
    body = {}
    if priority is not None:
        body["fields"] = {"priority": {"name": priority}}
    if add or remove:
        body["update"] = {"labels": [{"add": x} for x in add] + [{"remove": x} for x in remove]}
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True, json=body)
    f = await read_fields(item["key"], "priority,labels")
    verified = None
    if f is not None:
        labels = set(f.get("labels") or [])
        verified = ((priority is None or (f.get("priority") or {}).get("name") == priority)
                    and set(add) <= labels and not (set(remove) & labels))
    return out(key=item["key"], done=True, verified=verified)


@jira_tool(write=True)
async def jira_set_due_date(key: str, due_date: str | None = None) -> str:
    """Set the due date of an issue (YYYY-MM-DD). Leave due_date empty to remove it. Verified afterwards."""
    value = clean_date(due_date, "due_date") if due_date else None
    item = await lookup(clean_key(key))
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True, json={"fields": {"duedate": value}})
    f = await read_fields(item["key"], "duedate")
    return out(key=item["key"], due_date=value, verified=None if f is None else f.get("duedate") == value)


@jira_tool(write=True)
async def jira_set_story_points(key: str, points: float) -> str:
    """Set the story point estimate of one issue (0 to 1000). Verified afterwards."""
    if not 0 <= float(points) <= 1000:
        bad("points must be 0 to 1000")
    item = await lookup(clean_key(key))
    field = jira().cfg["story_points_field"]
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True, json={"fields": {field: float(points)}})
    f = await read_fields(item["key"], field)
    got = None if f is None else f.get(field)
    return out(key=item["key"], points=float(points), actual_points=got,
               verified=None if f is None else got == float(points))


@jira_tool(write=True)
async def jira_set_parent(key: str, parent_key: str | None = None) -> str:
    """Put an issue under a parent (an epic, or the parent of a subtask). Leave parent_key empty to remove the parent. Verified afterwards."""
    item = await lookup(clean_key(key))
    wanted = clean_key(parent_key, item["project"]) if parent_key else None
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True,
                      json={"fields": {"parent": {"key": wanted} if wanted else None}})
    f = await read_fields(item["key"], "parent")
    if f is None:  # the re-read failed: say "unknown", never "ok"
        return out(key=item["key"], requested_parent=wanted, actual_parent=None, verified=None)
    actual = (f.get("parent") or {}).get("key")
    return out(key=item["key"], requested_parent=wanted, actual_parent=actual, verified=actual == wanted)


@jira_tool(write=True)
async def jira_link_issues(inward_key: str, outward_key: str, link_type: str) -> str:
    """Link two issues. link_type is a name from jira_list_link_types (Blocks, Relates...). Check the direction in the result."""
    a, b = clean_key(inward_key), clean_key(outward_key)
    if a == b:
        bad("cannot link an issue to itself")
    if not PHRASE_RE.match(link_type or ""):
        bad("link_type")
    await lookup(a)
    await lookup(b)
    await jira().call("POST", "issueLink", 201, mutation=True,
                      json={"type": {"name": link_type}, "inwardIssue": {"key": a}, "outwardIssue": {"key": b}})
    f = await read_fields(a, "issuelinks")
    links = [link_view(x) for x in (f or {}).get("issuelinks") or []]
    return out(linked=True, links_of=a, links=links,
               verified=None if f is None else any(x["issue"] == b for x in links))


@jira_tool(write=True)
async def jira_unlink_issues(link_id: str) -> str:
    """Remove a link between two issues. Get the link id from jira_get_issue_details. Verified afterwards."""
    if not ID_RE.match(str(link_id)):
        bad("link_id must be numeric")
    data = await jira().call("GET", f"issueLink/{link_id}", 200)
    for side in ("inwardIssue", "outwardIssue"):
        clean_key((data.get(side) or {}).get("key", ""))  # both ends must be in allowed projects
    await jira().call("DELETE", f"issueLink/{link_id}", 204, mutation=True)
    gone = None
    try:
        await jira().call("GET", f"issueLink/{link_id}", 200)
        gone = False
    except JiraError as exc:
        gone = True if exc.code == "not_found" else None
    return out(link_id=str(link_id), removed=True, verified=gone)


@jira_tool(write=True)
async def jira_create_sprint(project: str, board_id: int, sprint_name: str, goal: str = "",
                             start_date: str | None = None, end_date: str | None = None) -> str:
    """Create a new FUTURE sprint on a Scrum board. Dates are optional ISO 8601 with a time zone."""
    project = clean_project(project)
    await board_of(project, board_id)
    name = clean_text(sprint_name, "sprint_name", 100, required=True)
    begin, end = clean_moment(start_date, "start_date"), clean_moment(end_date, "end_date")
    check_order(begin, end)
    body = {"name": name, "originBoardId": int(board_id)}
    if goal:
        body["goal"] = clean_text(goal, "goal", 500)
    if begin:
        body["startDate"] = begin
    if end:
        body["endDate"] = end
    raw = await jira().call("POST", "sprint", 201, mutation=True, agile=True, json=body)
    return out(sprint=sprint_view(raw))


@jira_tool(write=True)
async def jira_update_sprint(project: str, sprint_id: int, sprint_name: str | None = None, goal: str | None = None,
                             start_date: str | None = None, end_date: str | None = None) -> str:
    """Change the name, goal or dates of a FUTURE or ACTIVE sprint."""
    project = clean_project(project)
    sprint = await sprint_of(project, sprint_id)
    if sprint["state"] == "closed":
        raise JiraError("sprint_wrong_state")
    body = {}
    if sprint_name is not None:
        body["name"] = clean_text(sprint_name, "sprint_name", 100, required=True)
    if goal is not None:
        body["goal"] = clean_text(goal, "goal", 500)
    begin, end = clean_moment(start_date, "start_date"), clean_moment(end_date, "end_date")
    check_order(begin, end)
    if begin:
        body["startDate"] = begin
    if end:
        body["endDate"] = end
    if not body:
        bad("give at least one thing to change")
    raw = await jira().call("POST", f"sprint/{int(sprint_id)}", 200, mutation=True, agile=True, json=body)
    return out(sprint=sprint_view(raw))


@jira_tool(write=True)
async def jira_start_sprint(project: str, sprint_id: int, start_date: str, end_date: str) -> str:
    """Start a FUTURE sprint (it becomes active). Needs a start and an end date. Verified afterwards."""
    project = clean_project(project)
    sprint = await sprint_of(project, sprint_id)
    if sprint["state"] != "future":
        raise JiraError("sprint_wrong_state")
    begin, end = clean_moment(start_date, "start_date"), clean_moment(end_date, "end_date")
    check_order(begin, end)
    await jira().call("POST", f"sprint/{int(sprint_id)}", 200, mutation=True, agile=True,
                      json={"state": "active", "startDate": begin, "endDate": end})
    state = None
    try:
        state = (await sprint_of(project, sprint_id))["state"]
    except JiraError:
        pass
    return out(id=sprint["id"], name=sprint["name"], actual_state=state, verified=None if state is None else state == "active")


@jira_tool(write=True)
async def jira_close_sprint(project: str, sprint_id: int) -> str:
    """Close (complete) an ACTIVE sprint. Verified afterwards."""
    project = clean_project(project)
    sprint = await sprint_of(project, sprint_id)
    if sprint["state"] != "active":
        raise JiraError("sprint_wrong_state")
    await jira().call("POST", f"sprint/{int(sprint_id)}", 200, mutation=True, agile=True, json={"state": "closed"})
    state = None
    try:
        state = (await sprint_of(project, sprint_id))["state"]
    except JiraError:
        pass
    return out(id=sprint["id"], name=sprint["name"], actual_state=state, verified=None if state is None else state == "closed")


@jira_tool(write=True)
async def jira_delete_sprint(project: str, sprint_id: int) -> str:
    """Delete a FUTURE sprint. Its issues go back to the backlog. Verified afterwards."""
    project = clean_project(project)
    sprint = await sprint_of(project, sprint_id)
    if sprint["state"] != "future":
        raise JiraError("sprint_wrong_state")
    await jira().call("DELETE", f"sprint/{int(sprint_id)}", 204, mutation=True, agile=True)
    gone = None
    try:
        await jira().call("GET", f"sprint/{int(sprint_id)}", 200, agile=True)
        gone = False
    except JiraError as exc:
        gone = True if exc.code == "not_found" else None
    return out(id=sprint["id"], name=sprint["name"], deleted=True, verified=gone)


@jira_tool(write=True)
async def jira_move_to_sprint(project: str, sprint_id: int, issue_keys: list[str]) -> str:
    """Move issues of one project into a FUTURE or ACTIVE sprint. Asks Jira afterwards which issues are really in the sprint."""
    project = clean_project(project)
    keys = clean_keys(issue_keys, project)
    sprint = await sprint_of(project, sprint_id)
    if sprint["state"] not in {"future", "active"}:
        raise JiraError("sprint_wrong_state")
    await jira().call("POST", f"sprint/{int(sprint_id)}/issue", 204, mutation=True, agile=True, json={"issues": keys})
    present = None
    try:
        present = await sprint_members(sprint_id, keys)
    except JiraError:
        pass
    return out(requested=len(keys), sprint=sprint["name"], in_sprint=present,
               verified=present is not None and len(present) == len(keys))


@jira_tool(write=True)
async def jira_move_to_backlog(project: str, issue_keys: list[str]) -> str:
    """Take issues of one project out of their sprint and put them back in the backlog. Verified afterwards."""
    project = clean_project(project)
    keys = clean_keys(issue_keys, project)
    await jira().call("POST", "backlog/issue", 204, mutation=True, agile=True, json={"issues": keys})
    n = await count_matching("key in (" + ",".join(keys) + ") AND sprint not in openSprints()")
    return out(moved=len(keys), confirmed_in_backlog=n, verified=None if n is None else n == len(keys))


@jira_tool(write=True)
async def jira_rank_issue(key: str, before_key: str | None = None, after_key: str | None = None) -> str:
    """Change the rank of one issue: put it just before OR just after another issue. Give exactly one."""
    if (before_key is None) == (after_key is None):
        bad("give exactly one of before_key and after_key")
    item = await lookup(clean_key(key))
    project = item["project"]
    body = {"issues": [item["key"]]}
    if before_key is not None:
        body["rankBeforeIssue"] = clean_key(before_key, project)
    else:
        body["rankAfterIssue"] = clean_key(after_key, project)
    await jira().call("PUT", "issue/rank", 204, mutation=True, agile=True, json=body)
    return out(key=item["key"], done=True)


@jira_tool(write=True)
async def jira_move_to_epic(project: str, epic_key: str, issue_keys: list[str]) -> str:
    """Put issues of one project under an epic. Verified afterwards."""
    project = clean_project(project)
    epic = clean_key(epic_key, project)
    keys = clean_keys(issue_keys, project)
    await jira().call("POST", f"epic/{epic}/issue", 204, mutation=True, agile=True, json={"issues": keys})
    n = await count_matching("key in (" + ",".join(keys) + ") AND parent = " + epic)
    return out(moved=len(keys), epic=epic, confirmed_under_epic=n, verified=None if n is None else n == len(keys))


# ============================================================
# 7b. EXTRA TOOLS  (registered unless JIRA_EXTRAS=false; the write ones also go on the approval list)
# ============================================================

@jira_tool(extra=True)
async def jira_get_changelog(key: str, limit: int = 10) -> str:
    """Show the change history of one issue: who changed which field, from what to what (latest entries)."""
    item = await lookup(clean_key(key))
    first = await jira().call("GET", f"issue/{item['id']}/changelog", 200, params={"maxResults": 1})
    start = max(0, int(first.get("total", 0) or 0) - clean_limit(limit))
    data = await jira().call("GET", f"issue/{item['id']}/changelog", 200, params={"startAt": start, "maxResults": clean_limit(limit)})
    return out(key=item["key"], history=[
        {"when": r.get("created"), "who": (r.get("author") or {}).get("displayName"),
         "changes": [{"field": i.get("field"), "from": i.get("fromString"), "to": i.get("toString")} for i in r.get("items", [])]}
        for r in data.get("values", [])])


@jira_tool(extra=True)
async def jira_get_worklogs(key: str, limit: int = 10) -> str:
    """List the time logged on one issue."""
    item = await lookup(clean_key(key))
    data = await jira().call("GET", f"issue/{item['id']}/worklog", 200, params={"maxResults": clean_limit(limit)})
    return out(key=item["key"], total=data.get("total"), worklogs=[
        {"id": w.get("id"), "author": (w.get("author") or {}).get("displayName"), "time_spent": w.get("timeSpent"),
         "started": w.get("started"), "comment": adf_text(w.get("comment"))[:500].strip()} for w in data.get("worklogs", [])])


@jira_tool(write=True, extra=True)
async def jira_add_worklog(key: str, time_spent: str, comment: str = "") -> str:
    """Log time on an issue. time_spent looks like 2h, 30m, 1d 4h or 1w."""
    if not TIME_RE.match(time_spent or ""):
        bad("time_spent must look like 2h, 30m or 1d 4h")
    item = await lookup(clean_key(key))
    body = {"timeSpent": time_spent.strip()}
    if comment:
        body["comment"] = adf(clean_text(comment, "comment", 2000))
    raw = await jira().call("POST", f"issue/{item['id']}/worklog", 201, mutation=True, json=body)
    return out(key=item["key"], worklog_id=raw.get("id"), time_spent=raw.get("timeSpent"), verified=bool(raw.get("id")))


@jira_tool(write=True, extra=True)
async def jira_edit_comment(key: str, comment_id: str, text: str) -> str:
    """Replace the text of one existing comment. Verified afterwards."""
    if not ID_RE.match(str(comment_id)):
        bad("comment_id must be numeric")
    item = await lookup(clean_key(key))
    text = clean_text(text, "text", 5000, required=True)
    await jira().call("PUT", f"issue/{item['id']}/comment/{comment_id}", 200, mutation=True, json={"body": adf(text)})
    got = None
    try:
        data = await jira().call("GET", f"issue/{item['id']}/comment/{comment_id}", 200)
        got = adf_text(data.get("body")).strip()
    except JiraError:
        pass
    return out(key=item["key"], comment_id=str(comment_id), verified=None if got is None else got == text)


@jira_tool(write=True, extra=True)
async def jira_delete_comment(key: str, comment_id: str) -> str:
    """Delete one comment from an issue. Verified afterwards."""
    if not ID_RE.match(str(comment_id)):
        bad("comment_id must be numeric")
    item = await lookup(clean_key(key))
    await jira().call("DELETE", f"issue/{item['id']}/comment/{comment_id}", 204, mutation=True)
    gone = None
    try:
        await jira().call("GET", f"issue/{item['id']}/comment/{comment_id}", 200)
        gone = False
    except JiraError as exc:
        gone = True if exc.code == "not_found" else None
    return out(key=item["key"], comment_id=str(comment_id), deleted=True, verified=gone)


@jira_tool(extra=True)
async def jira_list_watchers(key: str) -> str:
    """List who is watching one issue."""
    item = await lookup(clean_key(key))
    data = await jira().call("GET", f"issue/{item['id']}/watchers", 200)
    return out(key=item["key"], count=data.get("watchCount"),
               watchers=[w.get("displayName") for w in data.get("watchers", [])])


@jira_tool(write=True, extra=True)
async def jira_set_watcher(key: str, user: str, watch: bool = True) -> str:
    """Add (watch=true) or remove (watch=false) a watcher on an issue, by display name or email. Verified afterwards."""
    if not PERSON_RE.match(user or ""):
        bad("user")
    item = await lookup(clean_key(key))
    people = await jira().call("GET", "user/search", 200, params={"query": user, "maxResults": 10})
    person = pick_person(people, user)
    if watch:
        await jira().call("POST", f"issue/{item['id']}/watchers", 204, mutation=True, json=person["accountId"])
    else:
        await jira().call("DELETE", f"issue/{item['id']}/watchers", 204, mutation=True, params={"accountId": person["accountId"]})
    verified = None
    try:
        data = await jira().call("GET", f"issue/{item['id']}/watchers", 200)
        present = any(w.get("accountId") == person["accountId"] for w in data.get("watchers", []))
        verified = present == bool(watch)
    except JiraError:
        pass
    return out(key=item["key"], user=person.get("displayName"), watching=bool(watch), verified=verified)


@jira_tool(extra=True)
async def jira_list_components(project: str) -> str:
    """List the components of a project."""
    project = clean_project(project)
    data = await jira().call("GET", f"project/{project}/components", 200)
    return out(components=[{"id": c.get("id"), "name": c.get("name"), "description": c.get("description")} for c in data])


@jira_tool(write=True, extra=True)
async def jira_create_component(project: str, name: str, description: str = "") -> str:
    """Create a component in a project."""
    project = clean_project(project)
    name = clean_text(name, "name", 100, required=True)
    raw = await jira().call("POST", "component", 201, mutation=True,
                            json={"project": project, "name": name, "description": clean_text(description, "description", 500)})
    return out(id=raw.get("id"), name=raw.get("name"), verified=raw.get("name") == name)


@jira_tool(write=True, extra=True)
async def jira_set_components(key: str, components: list[str]) -> str:
    """Set the components of an issue (replaces the old list; names must already exist). Verified afterwards."""
    if len(components) > 20:
        bad("at most 20 components")
    names = [clean_text(c, "component", 100, required=True) for c in components]
    item = await lookup(clean_key(key))
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True,
                      json={"fields": {"components": [{"name": n} for n in names]}})
    f = await read_fields(item["key"], "components")
    got = None if f is None else sorted(c.get("name") for c in f.get("components") or [])
    return out(key=item["key"], components=got, verified=None if got is None else got == sorted(names))


@jira_tool(extra=True)
async def jira_list_versions(project: str) -> str:
    """List the release versions of a project."""
    project = clean_project(project)
    data = await jira().call("GET", f"project/{project}/versions", 200)
    return out(versions=[{"id": v.get("id"), "name": v.get("name"), "released": bool(v.get("released")),
                          "release_date": v.get("releaseDate"), "archived": bool(v.get("archived"))} for v in data])


@jira_tool(write=True, extra=True)
async def jira_create_version(project: str, name: str, release_date: str | None = None, description: str = "") -> str:
    """Create a release version in a project. release_date is optional (YYYY-MM-DD)."""
    project = clean_project(project)
    body = {"project": project, "name": clean_text(name, "name", 100, required=True),
            "description": clean_text(description, "description", 500)}
    if release_date:
        body["releaseDate"] = clean_date(release_date, "release_date")
    raw = await jira().call("POST", "version", 201, mutation=True, json=body)
    return out(id=raw.get("id"), name=raw.get("name"), verified=raw.get("name") == body["name"])


@jira_tool(write=True, extra=True)
async def jira_release_version(project: str, version_name: str) -> str:
    """Mark a release version as released. Verified from Jira's reply."""
    project = clean_project(project)
    data = await jira().call("GET", f"project/{project}/versions", 200)
    hits = [v for v in data if str(v.get("name", "")).lower() == str(version_name).strip().lower()]
    if len(hits) != 1:
        raise JiraError("not_found", f"{len(hits)} versions named {version_name!r}")
    raw = await jira().call("PUT", f"version/{hits[0]['id']}", 200, mutation=True, json={"released": True})
    return out(name=raw.get("name"), released=bool(raw.get("released")), verified=bool(raw.get("released")))


@jira_tool(write=True, extra=True)
async def jira_set_fix_versions(key: str, versions: list[str]) -> str:
    """Set the Fix Versions of an issue (replaces the old list; versions must already exist). Verified afterwards."""
    if len(versions) > 10:
        bad("at most 10 versions")
    names = [clean_text(v, "version", 100, required=True) for v in versions]
    item = await lookup(clean_key(key))
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True,
                      json={"fields": {"fixVersions": [{"name": n} for n in names]}})
    f = await read_fields(item["key"], "fixVersions")
    got = None if f is None else sorted(v.get("name") for v in f.get("fixVersions") or [])
    return out(key=item["key"], fix_versions=got, verified=None if got is None else got == sorted(names))


@jira_tool(write=True, extra=True)
async def jira_clone_issue(key: str, summary_prefix: str = "CLONE - ") -> str:
    """Clone one issue in the same project (type, summary, description, priority, labels, due date, parent). Subtasks and comments are not copied."""
    prefix = clean_text(summary_prefix, "summary_prefix", 30)
    key = clean_key(key)
    data = await jira().call("GET", f"issue/{key}", 200, params={"fields": FIELDS + ",description"})
    item = brief(data)
    f = data["fields"]
    fields = {"project": {"key": item["project"]}, "issuetype": {"id": item["type"]["id"]},
              "summary": (prefix + item["summary"])[:255]}
    if f.get("description"):
        fields["description"] = f["description"]
    if item["priority"]:
        fields["priority"] = {"name": item["priority"]}
    if item["labels"]:
        fields["labels"] = item["labels"]
    if item["due_date"]:
        fields["duedate"] = item["due_date"]
    if item["parent"]:
        fields["parent"] = {"key": item["parent"]}
    op = new_operation()
    raw = await jira().call("POST", "issue", 201, mutation=True,
                            json={"fields": fields, "properties": [{"key": "agent.operation", "value": {"id": op}}]})
    new_key = str(raw.get("key", ""))
    if new_key.partition("-")[0] != item["project"]:
        raise JiraError("outcome_unknown")
    got = await reread(new_key)
    return out(cloned_from=item["key"], key=new_key, operation_id=op, actual_type=got["type"] if got else None,
               verified=None if got is None else got["type"]["id"] == item["type"]["id"])


@jira_tool(write=True, extra=True)
async def jira_bulk_create(project: str, issue_type: str, summaries: list[str], description: str = "") -> str:
    """Create up to 20 issues of ONE type in one call (different summaries, same description). Verified afterwards."""
    project = clean_project(project)
    if not summaries or len(summaries) > 20:
        bad("summaries needs 1 to 20 items")
    t = await resolve_type(project, issue_type)
    if t["subtask"]:
        bad("subtask types need a parent; use jira_create_subtask")
    description = clean_text(description, "description", 5000)
    updates = []
    for s in summaries:
        fields = {"project": {"key": project}, "issuetype": {"id": t["id"]},
                  "summary": clean_text(s, "summary", 255, required=True)}
        if description:
            fields["description"] = adf(description)
        updates.append({"fields": fields, "properties": [{"key": "agent.operation", "value": {"id": new_operation()}}]})
    raw = await jira().call("POST", "issue/bulk", 201, mutation=True, json={"issueUpdates": updates})
    made = [str(i.get("key", "")) for i in raw.get("issues", [])]
    if any(k.partition("-")[0] != project for k in made):
        raise JiraError("outcome_unknown")
    types = {}
    if made:
        try:
            data = await jira().call("POST", "search/jql", 200, json={"jql": "key in (" + ",".join(made) + ")",
                                                                        "fields": ["issuetype"], "maxResults": 50})
            types = {r["key"]: str((r["fields"].get("issuetype") or {}).get("id")) for r in data.get("issues", [])}
        except (JiraError, KeyError, TypeError):
            types = {}
    ok = None if not types else all(types.get(k) == t["id"] for k in made)
    return out(requested=len(summaries), created=made, errors=raw.get("errors", []), type=t["name"],
               verified=ok if not raw.get("errors") else False)


@jira_tool(write=True, extra=True)
async def jira_bulk_set_fields(project: str, issue_keys: list[str], priority: str | None = None,
                               add_labels: list[str] | None = None, remove_labels: list[str] | None = None) -> str:
    """Set the same priority and/or labels on up to 25 issues. Each issue is verified separately; one failure does not stop the rest."""
    project = clean_project(project)
    keys = clean_keys(issue_keys, project)
    if priority is None and not add_labels and not remove_labels:
        bad("give a priority or labels")
    if priority is not None and priority not in PRIORITIES:
        bad("priority must be one of " + ", ".join(sorted(PRIORITIES)))
    add, remove = clean_labels(add_labels), clean_labels(remove_labels)
    body = {}
    if priority is not None:
        body["fields"] = {"priority": {"name": priority}}
    if add or remove:
        body["update"] = {"labels": [{"add": x} for x in add] + [{"remove": x} for x in remove]}
    results = []
    for k in keys:
        try:
            await jira().call("PUT", f"issue/{k}", 204, mutation=True, json=body)
        except JiraError as exc:
            results.append({"key": k, "error": exc.code})
            if exc.code == "outcome_unknown":
                break  # never keep writing after an unknown outcome
            continue
        f = await read_fields(k, "priority,labels")
        ok = None
        if f is not None:
            labels = set(f.get("labels") or [])
            ok = ((priority is None or (f.get("priority") or {}).get("name") == priority)
                  and set(add) <= labels and not (set(remove) & labels))
        results.append({"key": k, "verified": ok})
    return out(results=results, all_verified=all(r.get("verified") is True for r in results) and len(results) == len(keys))


@jira_tool(write=True, extra=True)
async def jira_bulk_transition(project: str, issue_keys: list[str], status: str) -> str:
    """Move up to 25 issues to the same status. Each is verified separately; one failure does not stop the rest."""
    project = clean_project(project)
    keys = clean_keys(issue_keys, project)
    if not STATUS_RE.match(status or ""):
        bad("status")
    results = []
    for k in keys:
        try:
            results.append(await transition_issue(await lookup(k), status))
        except JiraError as exc:
            results.append({"key": k, "error": exc.code})
            if exc.code == "outcome_unknown":
                break
    return out(results=results, all_verified=all(r.get("verified") is True for r in results) and len(results) == len(keys))


@jira_tool(write=True, extra=True)
async def jira_set_custom_field(key: str, field_id: str, value: str, value_type: str = "text") -> str:
    """Set one custom field (field_id like customfield_10020; find ids with jira_list_fields). value_type: text, number, option or options (comma-separated). Verified afterwards."""
    if not CF_RE.match(field_id or ""):
        bad("field_id must look like customfield_10020")
    value = clean_text(value, "value", 1000, required=True)
    item = await lookup(clean_key(key))
    meta = await jira().call("GET", f"issue/{item['id']}/editmeta", 200)
    if field_id not in (meta.get("fields") or {}):
        raise JiraError("field_not_editable", field_id)
    if value_type == "text":
        payload = value
    elif value_type == "number":
        try:
            payload = float(value)
        except ValueError:
            bad("value must be a number")
    elif value_type == "option":
        payload = {"value": value}
    elif value_type == "options":
        payload = [{"value": v.strip()} for v in value.split(",") if v.strip()]
    else:
        bad("value_type must be text, number, option or options")
    await jira().call("PUT", f"issue/{item['id']}", 204, mutation=True, json={"fields": {field_id: payload}})
    f = await read_fields(item["key"], field_id)
    verified = None
    if f is not None:
        got = f.get(field_id)
        if value_type == "text":
            verified = (adf_text(got).strip() if isinstance(got, dict) else got) == value
        elif value_type == "number":
            verified = got == payload
        elif value_type == "option":
            verified = isinstance(got, dict) and got.get("value") == value
        else:
            verified = sorted(o.get("value") for o in got or []) == sorted(p["value"] for p in payload)
    return out(key=item["key"], field_id=field_id, verified=verified)


@jira_tool(extra=True)
async def jira_my_permissions(project: str, permissions: str = "BROWSE_PROJECTS,CREATE_ISSUES,EDIT_ISSUES,DELETE_ISSUES,TRANSITION_ISSUES,ASSIGN_ISSUES,ADD_COMMENTS,MANAGE_SPRINTS_PERMISSION") -> str:
    """Check what this Jira account may do in a project (comma-separated permission keys)."""
    project = clean_project(project)
    if not PERM_RE.match(permissions or ""):
        bad("permissions must be comma-separated keys like CREATE_ISSUES")
    data = await jira().call("GET", "mypermissions", 200, params={"projectKey": project, "permissions": permissions})
    return out(project=project, permissions={k: bool(v.get("havePermission")) for k, v in (data.get("permissions") or {}).items()})


@jira_tool(extra=True)
async def jira_list_attachments(key: str) -> str:
    """List the attachments of one issue (names, sizes, ids). Files are not downloaded."""
    item = await lookup(clean_key(key))
    f = await read_fields(item["key"], "attachment")
    if f is None:
        raise JiraError("bad_response")
    return out(key=item["key"], attachments=[
        {"id": a.get("id"), "filename": a.get("filename"), "size": a.get("size"), "mime_type": a.get("mimeType"),
         "created": a.get("created"), "author": (a.get("author") or {}).get("displayName")} for a in f.get("attachment") or []])


@jira_tool(extra=True)
async def jira_sprint_report(project: str, sprint_id: int) -> str:
    """Summarise one sprint: issues and story points total vs done, and issues per status. Counts 'done' as of now."""
    project = clean_project(project)
    return out(**await sprint_stats(project, sprint_id))


@jira_tool(extra=True)
async def jira_velocity(project: str, board_id: int, sprints: int = 5) -> str:
    """Story points completed in the last closed sprints of a board (up to 10). Counts 'done' as of now, so it is an approximation."""
    project = clean_project(project)
    await board_of(project, board_id)
    n = max(1, min(int(sprints), 10))
    data = await jira().call("GET", f"board/{int(board_id)}/sprint", 200, agile=True,
                             params={"state": "closed", "maxResults": 50})
    rows = []
    for s in data.get("values", [])[-n:]:
        stats = await sprint_stats(project, s["id"])
        rows.append({"sprint": s["name"], "points_done": stats["points_done"], "points_total": stats["points_total"],
                     "issues_done": stats["issues_done"], "issues_total": stats["issues_total"]})
    avg = round(sum(r["points_done"] for r in rows) / len(rows), 1) if rows else None
    return out(sprints=rows, average_points_done=avg)


# ============================================================
# 8. REGISTER THE TOOLS  (Octop calls setup() once when the plugin loads)
# ============================================================

def setup(ctx: PluginContext) -> None:
    extras_on = os.environ.get("JIRA_EXTRAS", "true").strip().lower() not in {"0", "false", "no"}
    for name, fn in ALL_TOOLS.items():
        if name in EXTRA_TOOLS and not extras_on:
            continue
        text = (fn.__doc__ or name).strip().splitlines()[0]
        if name in WRITE_TOOLS:
            text += " (WRITES to Jira)"
        ctx.tool(name, fn, description=text, config_fields=CONFIG_FIELDS)