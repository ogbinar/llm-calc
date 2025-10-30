import os
import time
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple

from fastapi import FastAPI, Depends, HTTPException, Header, status, Request, Response, Form, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse, RedirectResponse
from pydantic import BaseModel, Field, validator

from tortoise import Tortoise, fields
from tortoise.models import Model
from tortoise.expressions import Q

# =============================
# Config
# =============================
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite://llm_usage.db")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me")  # set in env for real use
APP_NAME = os.getenv("APP_NAME", "LLM Add API")

# =============================
# Models
# =============================
class RequestLog(Model):
    id = fields.IntField(pk=True)
    ts = fields.DatetimeField(default=lambda: datetime.now(timezone.utc))

    route = fields.CharField(max_length=100)
    method = fields.CharField(max_length=10)

    user_id = fields.CharField(max_length=100, null=True)
    client_ip = fields.CharField(max_length=100, null=True)
    user_agent = fields.CharField(max_length=300, null=True)

    x = fields.FloatField(null=True)
    y = fields.FloatField(null=True)
    result = fields.FloatField(null=True)

    duration_ms = fields.IntField()
    status_code = fields.IntField()

    tokens_prompt = fields.IntField(default=0)
    tokens_completion = fields.IntField(default=0)

    error = fields.TextField(null=True)

    class Meta:
        table = "request_log"

# =============================
# Schemas
# =============================
class AddRequest(BaseModel):
    x: float = Field(..., description="First addend")
    y: float = Field(..., description="Second addend")
    user_id: Optional[str] = Field(None, description="Optional caller id for metering/analytics")

    @validator("user_id")
    def clean_user_id(cls, v):
        if v:
            v = v.strip()
        return v or None

class AddResponse(BaseModel):
    result: float
    usage: Dict[str, Any]

# =============================
# LLM Stub
# =============================
from ollama import AsyncClient
from pydantic import BaseModel as PydBaseModel, Field as PydField

class AddResult(PydBaseModel):
    result: float = PydField(..., description="The sum of x and y")

async def llm_add(x: float, y: float) -> dict:
    #client = AsyncClient(host="http://172.24.112.1:11434")
    client = AsyncClient(host="http://127.0.0.1:11434")
    schema = AddResult.model_json_schema()
    prompt = (f"Add the two numbers {x} and {y}. "
              "Return the result as JSON conforming to the schema.")
    response = await client.chat(
        model="gemma3:1b",#"llama3.2:1b",
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        options={"temperature": 0},
    )
    raw_content = response.message.content.strip()
    try:
        data = json.loads(raw_content)
        validated = AddResult(**data)
        return {
            "result": validated.result,
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(raw_content) // 4,
        }
    except Exception as e:
        raise RuntimeError(f"Ollama output parse error: {e}\nRaw output: {raw_content}")

# =============================
# App
# =============================
app = FastAPI(title=APP_NAME, version="0.2.0")

@app.on_event("startup")
async def startup():
    await Tortoise.init(
        db_url=DATABASE_URL,
        modules={"models": [__name__]},
    )
    await Tortoise.generate_schemas()

@app.on_event("shutdown")
async def shutdown():
    await Tortoise.close_connections()

# =============================
# Helpers / Admin Auth
# =============================
def fmt_ms(ms: float) -> int:
    try:
        return int(round(ms))
    except Exception:
        return 0

def is_admin_authed(request: Request, header_token: str) -> bool:
    cookie_token = request.cookies.get("admin_token")
    token = header_token or cookie_token or ""
    return (ADMIN_TOKEN and token == ADMIN_TOKEN)

async def require_admin(request: Request, x_admin_token: str = Header(default="")):
    if not is_admin_authed(request, x_admin_token):
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")

def parse_date(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    # Accept ISO date or datetime
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        try:
            return datetime.strptime(s, "%Y-%m-%d")
        except Exception:
            return None

# =============================
# Public API
# =============================
@app.post("/add", response_model=AddResponse)
async def add_numbers(
    payload: AddRequest,
    request: Request,
    user_agent: Optional[str] = Header(default=None),
    x_forwarded_for: Optional[str] = Header(default=None),
):
    t0 = time.perf_counter()
    error_msg: Optional[str] = None
    status_code = 200
    result_val: Optional[float] = None
    prompt_tokens = 0
    completion_tokens = 0

    try:
        out = await llm_add(payload.x, payload.y)
        result_val = float(out["result"])
        prompt_tokens = int(out.get("prompt_tokens", 0))
        completion_tokens = int(out.get("completion_tokens", 0))
        return AddResponse(
            result=result_val,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )
    except Exception as e:
        status_code = 500
        error_msg = str(e)
        raise
    finally:
        t1 = time.perf_counter()
        try:
            await RequestLog.create(
                route="/add",
                method="POST",
                user_id=payload.user_id,
                client_ip=(x_forwarded_for or "").split(",")[0].strip() if x_forwarded_for else request.client.host if request.client else None,
                user_agent=user_agent,
                x=payload.x,
                y=payload.y,
                result=result_val,
                duration_ms=fmt_ms((t1 - t0) * 1000.0),
                status_code=status_code,
                tokens_prompt=prompt_tokens,
                tokens_completion=completion_tokens,
                error=error_msg,
            )
        except Exception:
            pass

# =============================
# Admin: Auth pages
# =============================
@app.get("/admin/login", response_class=HTMLResponse)
async def admin_login_page():
    return """
    <!doctype html>
    <html><head>
      <meta charset="utf-8"/>
      <meta name="viewport" content="width=device-width, initial-scale=1"/>
      <title>Admin Login</title>
      <style>
        body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;display:grid;place-items:center;height:100vh;background:#f8fafc;margin:0}
        form{background:#fff;padding:24px;border-radius:16px;box-shadow:0 10px 30px rgba(0,0,0,.06);min-width:320px}
        h1{margin:0 0 12px}
        label{display:block;margin:12px 0 6px;color:#374151}
        input[type=password]{width:100%;padding:10px 12px;border:1px solid #e5e7eb;border-radius:10px;font-size:14px}
        button{margin-top:16px;width:100%;border:0;padding:10px 12px;border-radius:10px;background:#111827;color:#fff;font-weight:600;cursor:pointer}
        .muted{color:#6b7280;font-size:12px;margin-top:10px;text-align:center}
      </style>
    </head><body>
      <form method="post" action="/admin/login">
        <h1>Admin Login</h1>
        <label>Token</label>
        <input type="password" name="token" placeholder="Enter admin token" required />
        <button type="submit">Sign in</button>
        <div class="muted">Tip: set ADMIN_TOKEN in your environment.</div>
      </form>
    </body></html>
    """

@app.post("/admin/login")
async def admin_login(token: str = Form(...)):
    if token != ADMIN_TOKEN:
        # Same response shape as require_admin so the UX is consistent
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")
    resp = RedirectResponse(url="/admin", status_code=302)
    # 2 hr cookie, HttpOnly for safety
    resp.set_cookie("admin_token", token, max_age=7200, httponly=True, samesite="lax")
    return resp

@app.post("/admin/logout")
async def admin_logout():
    resp = RedirectResponse(url="/admin/login", status_code=302)
    resp.delete_cookie("admin_token")
    return resp

# =============================
# Admin: Data helpers
# =============================
async def compute_kpis(filters_qs) -> Dict[str, Any]:
    qs = RequestLog.all()
    qs = await apply_filters(qs, **filters_qs)  # ← was: apply_filters(qs, filters_qs)
    count = await qs.count()
    ok = await qs.filter(status_code__gte=200, status_code__lt=300).count()
    errors = await qs.filter(status_code__gte=400).count()
    rows = await qs.values("duration_ms", "tokens_prompt", "tokens_completion")
    if rows:
        total_latency = sum(r["duration_ms"] or 0 for r in rows)
        avg_latency = total_latency / len(rows)
        total_prompt = sum(r["tokens_prompt"] or 0 for r in rows)
        total_completion = sum(r["tokens_completion"] or 0 for r in rows)
    else:
        avg_latency = 0
        total_prompt = 0
        total_completion = 0
    return {
        "total_requests": count,
        "success": ok,
        "errors": errors,
        "avg_latency_ms": round(avg_latency, 2),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
    }

# --- apply_filters (use Q from tortoise.expressions) ---
async def apply_filters(qs, q: Optional[str]=None, route: Optional[str]=None,
                        status_min: Optional[int]=None, status_max: Optional[int]=None,
                        date_from: Optional[str]=None, date_to: Optional[str]=None,
                        min_ms: Optional[int]=None, max_ms: Optional[int]=None):
    if route:
        qs = qs.filter(route=route)
    if q:
        qs = qs.filter(
            Q(user_id__icontains=q) |
            Q(client_ip__icontains=q) |
            Q(method__icontains=q)
        )
    if status_min is not None:
        qs = qs.filter(status_code__gte=status_min)
    if status_max is not None:
        qs = qs.filter(status_code__lte=status_max)

    df = parse_date(date_from)
    dt = parse_date(date_to)
    if df:
        qs = qs.filter(ts__gte=df)
    if dt:
        qs = qs.filter(ts__lte=dt)

    if min_ms is not None:
        qs = qs.filter(duration_ms__gte=min_ms)
    if max_ms is not None:
        qs = qs.filter(duration_ms__lte=max_ms)

    return qs


def clamp_page(page: int) -> int:
    return max(1, page)

def parse_sort(sort: Optional[str]) -> str:
    # allowed: id, -id, ts, -ts, duration_ms, -duration_ms, status_code, -status_code
    allowed = {"id","-id","ts","-ts","duration_ms","-duration_ms","status_code","-status_code"}
    return sort if sort in allowed else "-id"

# =============================
# Admin JSON APIs (protected)
# =============================
@app.get("/admin/summary", dependencies=[Depends(require_admin)])
async def admin_summary(
    request: Request,
    q: Optional[str] = Query(None),
    route: Optional[str] = Query(None),
    status_min: Optional[int] = Query(None),
    status_max: Optional[int] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_ms: Optional[int] = Query(None),
    max_ms: Optional[int] = Query(None),
):
    filters = dict(
        q=q, route=route, status_min=status_min, status_max=status_max,
        date_from=date_from, date_to=date_to, min_ms=min_ms, max_ms=max_ms
    )
    kpis = await compute_kpis(filters)
    return kpis

@app.get("/admin/recent", dependencies=[Depends(require_admin)])
async def admin_recent(
    q: Optional[str] = Query(None),
    route: Optional[str] = Query(None),
    status_min: Optional[int] = Query(None),
    status_max: Optional[int] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_ms: Optional[int] = Query(None),
    max_ms: Optional[int] = Query(None),
    sort: Optional[str] = Query(None, description="e.g., -id, ts, -duration_ms"),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
):
    page = clamp_page(page)
    sort = parse_sort(sort)
    qs = RequestLog.all()
    qs = await apply_filters(qs, q, route, status_min, status_max, date_from, date_to, min_ms, max_ms)

    total = await qs.count()
    order = sort
    qs = qs.order_by(order).offset((page - 1) * page_size).limit(page_size)

    items = await qs.values(
        "id","ts","route","method","user_id","client_ip","user_agent",
        "x","y","result","duration_ms","status_code",
        "tokens_prompt","tokens_completion","error"
    )
    return {
        "items": items,
        "page": page,
        "page_size": page_size,
        "total": total,
        "sort": sort,
    }

@app.get("/admin/export.csv", dependencies=[Depends(require_admin)], response_class=PlainTextResponse)
async def admin_export_csv(
    q: Optional[str] = Query(None),
    route: Optional[str] = Query(None),
    status_min: Optional[int] = Query(None),
    status_max: Optional[int] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_ms: Optional[int] = Query(None),
    max_ms: Optional[int] = Query(None),
    sort: Optional[str] = Query(None),
    limit: int = Query(5000, ge=1, le=100000),
):
    sort = parse_sort(sort)
    qs = RequestLog.all()
    qs = await apply_filters(qs, q, route, status_min, status_max, date_from, date_to, min_ms, max_ms)
    qs = qs.order_by(sort).limit(limit)
    rows = await qs.values(
        "id","ts","route","method","user_id","client_ip","user_agent",
        "x","y","result","duration_ms","status_code",
        "tokens_prompt","tokens_completion","error"
    )
    headers = ["id","ts","route","method","user_id","client_ip","user_agent","x","y","result","duration_ms","status_code","tokens_prompt","tokens_completion","error"]
    def to_csv():
        yield ",".join(headers) + "\n"
        for r in rows:
            vals = []
            for h in headers:
                v = r.get(h, "")
                if v is None:
                    vals.append("")
                else:
                    s = str(v).replace('"','""')
                    # wrap if contains delimiter/newline
                    if any(ch in s for ch in [",", "\n", '"']):
                        s = f'"{s}"'
                    vals.append(s)
            yield ",".join(vals) + "\n"
    return StreamingResponse(to_csv(), media_type="text/csv")

# =============================
# Admin HTML (protected)
# =============================
@app.get("/admin", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def admin_page(
    request: Request,
    q: Optional[str] = None,
    route: Optional[str] = None,
    status_min: Optional[int] = None,
    status_max: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_ms: Optional[int] = None,
    max_ms: Optional[int] = None,
    sort: Optional[str] = None,
    page: int = 1,
    page_size: int = 25,
):
    # Pre-fetch summary + table (server-side render initial)
    kpis = await admin_summary(request, q, route, status_min, status_max, date_from, date_to, min_ms, max_ms)
    table = await admin_recent(q, route, status_min, status_max, date_from, date_to, min_ms, max_ms, sort, page, page_size)

    def esc(s: Any) -> str:
        if s is None:
            return ""
        s = str(s)
        return s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

    def row(r: Dict[str, Any]) -> str:
        err = esc(r.get("error") or "")
        ua = esc(r.get("user_agent") or "")
        return f"""
        <tr>
          <td>{r.get('id')}</td>
          <td class='mono'>{r.get('ts')}</td>
          <td>{esc(r.get('route'))}</td>
          <td>{esc(r.get('method'))}</td>
          <td>{esc(r.get('user_id') or '')}</td>
          <td>{esc(r.get('client_ip') or '')}</td>
          <td title="{ua}">{esc((ua[:60] + '…') if len(ua) > 60 else ua)}</td>
          <td>{r.get('x')}</td>
          <td>{r.get('y')}</td>
          <td>{r.get('result')}</td>
          <td>{r.get('duration_ms')}</td>
          <td>{r.get('status_code')}</td>
          <td>{r.get('tokens_prompt')}</td>
          <td>{r.get('tokens_completion')}</td>
          <td style='max-width:360px; overflow-wrap:anywhere;'>{err}</td>
        </tr>"""

    rows_html = "\n".join(row(it) for it in table["items"])
    total = table["total"]
    pages = max(1, (total + page_size - 1) // page_size)

    # Build current query (for links)
    import urllib.parse
    def qstr(extra: Dict[str, Any]) -> str:
        base = dict(q=q, route=route, status_min=status_min, status_max=status_max,
                    date_from=date_from, date_to=date_to, min_ms=min_ms, max_ms=max_ms,
                    sort=sort, page_size=page_size)
        base.update(extra)
        # drop None
        clean = {k: v for k, v in base.items() if v not in (None, "")}
        return urllib.parse.urlencode(clean, doseq=True)

    # Simple sidebar style inspired by admin UIs
    return f"""
    <!doctype html>
    <html>
    <head>
      <meta charset='utf-8' />
      <meta name='viewport' content='width=device-width, initial-scale=1' />
      <title>{APP_NAME} — Admin</title>
      <style>
        :root {{
          --bg:#0b1220; --panel:#0f172a; --soft:#111827; --card:#ffffff; --text:#0f172a;
          --muted:#6b7280; --ring:#e5e7eb;
        }}
        * {{ box-sizing: border-box; }}
        body {{ margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; background:#f6f7fb; color:#0f172a; }}
        .layout {{ display:flex; min-height:100vh; }}
        .sidebar {{
          width: 260px; background: linear-gradient(180deg, #0b1220, #0f172a);
          color:#c7d2fe; padding:20px; position:sticky; top:0; height:100vh;
        }}
        .brand {{ color:#fff; font-weight:800; font-size:18px; margin-bottom:16px; }}
        .nav a {{ display:block; color:#c7d2fe; text-decoration:none; padding:10px 12px; border-radius:10px; margin:4px 0; }}
        .nav a.active, .nav a:hover {{ background: rgba(255,255,255,0.08); color:#fff; }}
        .content {{ flex:1; padding:24px; }}
        .hdr {{ display:flex; flex-wrap:wrap; gap:12px; justify-content:space-between; align-items:center; margin-bottom:16px; }}
        .muted {{ color:#6b7280; font-size:12px; }}
        .cards {{ display:grid; grid-template-columns: repeat(5, minmax(160px,1fr)); gap:12px; margin-bottom:16px; }}
        .card {{ background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04); }}
        .card .k {{ font-size:12px; color:#6b7280; }}
        .card .v {{ font-size:24px; font-weight:700; }}
        .filters {{ background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:12px; margin-bottom:16px; }}
        .filters form {{ display:grid; grid-template-columns: repeat(8, minmax(120px,1fr)); gap:8px; }}
        .filters input, .filters select {{ width:100%; padding:8px 10px; border:1px solid #e5e7eb; border-radius:10px; font-size:12px; }}
        .filters button {{ border:0; background:#111827; color:#fff; padding:10px 12px; border-radius:10px; font-weight:600; cursor:pointer; }}
        table {{ width:100%; border-collapse: collapse; background:#fff; border:1px solid #e5e7eb; border-radius:14px; overflow:hidden; }}
        th, td {{ border-bottom:1px solid #eee; padding:8px 10px; text-align:left; font-size:13px; vertical-align:top; }}
        th {{ background:#fafafa; position:sticky; top:0; z-index:1; }}
        .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; }}
        .table-actions {{ display:flex; justify-content:space-between; align-items:center; margin:10px 0; }}
        .pager a {{ text-decoration:none; color:#111827; border:1px solid #e5e7eb; padding:6px 10px; border-radius:8px; margin-right:6px; }}
        .right {{ text-align:right; }}
        .danger {{ color:#b91c1c; }}
        @media (max-width: 1100px) {{
          .cards {{ grid-template-columns: repeat(2,1fr); }}
          .filters form {{ grid-template-columns: repeat(2,1fr); }}
        }}
      </style>
      <script>
        function setSort(col) {{
          const params = new URLSearchParams(window.location.search);
          const current = params.get('sort') || '-id';
          let next = col;
          if (current === col) next = '-' + col;
          else if (current === ('-' + col)) next = col;
          params.set('sort', next);
          params.set('page', '1');
          window.location.search = params.toString();
        }}
      </script>
    </head>
    <body>
      <div class="layout">
        <aside class="sidebar">
          <div class="brand">{APP_NAME}</div>
          <nav class="nav">
            <a class="active" href="/admin">Dashboard</a>
            <a href="/admin?route=/add">/add requests</a>
            <a href="/admin/export.csv?{qstr({})}" target="_blank">Export CSV</a>
            <form action="/admin/logout" method="post" style="margin-top:16px">
              <button type="submit" style="width:100%;border:0;padding:10px 12px;border-radius:10px;background:#334155;color:#fff;font-weight:600;cursor:pointer">
                Logout
              </button>
            </form>
          </nav>
        </aside>
        <main class="content">
          <div class="hdr">
            <h1 style="margin:0">Admin</h1>
            <span class="muted">UTC: {datetime.now(timezone.utc).isoformat()}</span>
          </div>

          <section class="cards">
            <div class="card"><div class="k">Total Requests</div><div class="v">{kpis['total_requests']}</div></div>
            <div class="card"><div class="k">Success</div><div class="v">{kpis['success']}</div></div>
            <div class="card"><div class="k">Errors</div><div class="v danger">{kpis['errors']}</div></div>
            <div class="card"><div class="k">Avg Latency (ms)</div><div class="v">{kpis['avg_latency_ms']}</div></div>
            <div class="card">
              <div class="k">Total Tokens</div>
              <div class="v">{kpis['total_tokens']}</div>
              <div class="muted">Prompt: {kpis['total_prompt_tokens']} · Completion: {kpis['total_completion_tokens']}</div>
            </div>
          </section>

          <section class="filters">
            <form method="get" action="/admin">
              <input type="text" name="q" value="{esc(q) if q else ''}" placeholder="Search: user_id / client_ip / method" />
              <input type="text" name="route" value="{esc(route) if route else ''}" placeholder="Route e.g. /add" />
              <input type="number" name="status_min" value="{status_min if status_min is not None else ''}" placeholder="Status ≥" />
              <input type="number" name="status_max" value="{status_max if status_max is not None else ''}" placeholder="Status ≤" />
              <input type="text" name="date_from" value="{esc(date_from) if date_from else ''}" placeholder="From (YYYY-MM-DD or ISO)" />
              <input type="text" name="date_to" value="{esc(date_to) if date_to else ''}" placeholder="To (YYYY-MM-DD or ISO)" />
              <input type="number" name="min_ms" value="{min_ms if min_ms is not None else ''}" placeholder="Min ms" />
              <input type="number" name="max_ms" value="{max_ms if max_ms is not None else ''}" placeholder="Max ms" />
              <input type="hidden" name="sort" value="{esc(sort) if sort else ''}" />
              <input type="hidden" name="page_size" value="{page_size}" />
              <button type="submit">Apply</button>
              <a href="/admin" style="text-decoration:none;border:1px solid #e5e7eb;padding:10px 12px;border-radius:10px;margin-left:6px;color:#111827;background:#fff">Reset</a>
              <a href="/admin/export.csv?{qstr({})}" target="_blank" style="text-decoration:none;border:1px solid #e5e7eb;padding:10px 12px;border-radius:10px;margin-left:6px;color:#111827;background:#fff">Export CSV</a>
            </form>
          </section>

          <div class="table-actions">
            <div class="muted">Showing page {table['page']} of {pages} • {total} total</div>
            <div class="pager">
              {"".join(f'<a href="/admin?{qstr({"page":p})}">{p}</a>' for p in range(1, min(pages,10)+1))}
              {"<span class='muted'> … </span>" if pages>10 else ""}
              {f'<a href="/admin?{qstr({"page":pages})}">{pages}</a>' if pages>10 else ""}
            </div>
          </div>

          <table>
            <thead>
              <tr>
                <th onclick="setSort('id')">Id</th>
                <th onclick="setSort('ts')">TS</th>
                <th>Route</th>
                <th>Method</th>
                <th>User</th>
                <th>IP</th>
                <th>User-Agent</th>
                <th>x</th>
                <th>y</th>
                <th>result</th>
                <th onclick="setSort('duration_ms')">ms</th>
                <th onclick="setSort('status_code')">Status</th>
                <th>Tok(P)</th>
                <th>Tok(C)</th>
                <th>Error</th>
              </tr>
            </thead>
            <tbody>
              {rows_html}
            </tbody>
          </table>

          <div class="table-actions">
            <div class="muted">Page size</div>
            <div class="right">
              <a href="/admin?{qstr({'page_size':10,'page':1})}">10</a>
              <a href="/admin?{qstr({'page_size':25,'page':1})}">25</a>
              <a href="/admin?{qstr({'page_size':50,'page':1})}">50</a>
              <a href="/admin?{qstr({'page_size':100,'page':1})}">100</a>
            </div>
          </div>

          <p class='muted'>JSON endpoints: <code>GET /admin/summary</code>, <code>GET /admin/recent</code>, <code>GET /admin/export.csv</code>. Authentication via cookie or header <code>X-Admin-Token</code>.</p>
        </main>
      </div>
    </body>
    </html>
    """

# =============================
# Health
# =============================
@app.get("/healthz")
async def healthz():
    return {"ok": True, "time": datetime.now(timezone.utc).isoformat()}
