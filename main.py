import os
import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any

from fastapi import FastAPI, Depends, HTTPException, Header, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, validator

from tortoise import Tortoise, fields
from tortoise.models import Model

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
# In real life, call your LLM provider here and capture token usage & latency.
# We keep it deterministic for demo/testing.

import json
from ollama import AsyncClient
from pydantic import BaseModel, Field

# Define the expected schema for structured output
class AddResult(BaseModel):
    result: float = Field(..., description="The sum of x and y")

async def llm_add(x: float, y: float) -> dict:
    """
    Call the local Ollama model (llama3.2:1b) to perform addition using structured output.
    """
    client = AsyncClient(host="http://172.24.112.1:11434")

    # Build the structured JSON schema (Pydantic automatically generates it)
    schema = AddResult.model_json_schema()

    # Create the user message prompt
    prompt = (
        f"Add the two numbers {x} and {y}. "
        "Return the result as JSON conforming to the schema."
    )

    # Call Ollama asynchronously
    response = await client.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        options={"temperature": 0},  # deterministic output
    )

    print("output: ",response.message.content)
    # Parse model output to Python
    raw_content = response.message.content.strip()

    try:
        # Model returns structured JSON, so parse it directly
        data = json.loads(raw_content)
        validated = AddResult(**data)
        return {
            "result": validated.result,
            "prompt_tokens": len(prompt.split()),     # fake approximate token counts
            "completion_tokens": len(raw_content) // 4,
        }
    except Exception as e:
        # Return an error payload if JSON parsing or validation fails
        raise RuntimeError(f"Ollama output parse error: {e}\nRaw output: {raw_content}")


# =============================
# App
# =============================
app = FastAPI(title=APP_NAME, version="0.1.0")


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
# Helpers
# =============================
async def require_admin(x_admin_token: str = Header(default="")):
    if x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")


def fmt_ms(ms: float) -> int:
    try:
        return int(round(ms))
    except Exception:
        return 0


# =============================
# Public API
# =============================
@app.post("/add", response_model=AddResponse)
async def add_numbers(payload: AddRequest, user_agent: Optional[str] = Header(default=None), x_forwarded_for: Optional[str] = Header(default=None)):
    t0 = time.perf_counter()
    error_msg: Optional[str] = None
    status_code = 200
    result_val: Optional[float] = None
    prompt_tokens = 0
    completion_tokens = 0

    try:
        # Call the LLM-backed function
        out = await llm_add(payload.x, payload.y)
        result_val = float(out["result"])  # ensure serializable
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
        # Persist a log row regardless of success/failure
        t1 = time.perf_counter()
        try:
            await RequestLog.create(
                route="/add",
                method="POST",
                user_id=payload.user_id,
                client_ip=(x_forwarded_for or "").split(",")[0].strip() if x_forwarded_for else None,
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
            # Avoid blowing up responses if logging fails
            pass


# =============================
# Admin API
# =============================
@app.get("/admin/summary" )#, dependencies=[Depends(require_admin)])
async def admin_summary():
    # Basic KPIs
    count = await RequestLog.all().count()
    ok = await RequestLog.filter(status_code__gte=200, status_code__lt=300).count()
    errors = await RequestLog.filter(status_code__gte=400).count()

    rows = await RequestLog.all().values(
        "duration_ms", "tokens_prompt", "tokens_completion"
    )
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


@app.get("/admin/recent")#, dependencies=[Depends(require_admin)])
async def admin_recent(limit: int = 20):
    qs = (
        await RequestLog.all()
        .order_by("-id")
        .limit(max(1, min(limit, 200)))
        .values(
            "id",
            "ts",
            "route",
            "method",
            "user_id",
            "client_ip",
            "x",
            "y",
            "result",
            "duration_ms",
            "status_code",
            "tokens_prompt",
            "tokens_completion",
            "error",
        )
    )
    return {"items": qs}


@app.get("/admin", response_class=HTMLResponse)#, dependencies=[Depends(require_admin)])
async def admin_page():
    # Lightweight HTML without a templating engine
    summary = await admin_summary()
    recent = await admin_recent(limit=25)

    def row(r: Dict[str, Any]) -> str:
        err = (r.get("error") or "").replace("<", "&lt;").replace(">", "&gt;")
        return f"""
        <tr>
          <td>{r.get('id')}</td>
          <td>{r.get('ts')}</td>
          <td>{r.get('route')}</td>
          <td>{r.get('method')}</td>
          <td>{r.get('user_id') or ''}</td>
          <td>{r.get('client_ip') or ''}</td>
          <td>{r.get('x')}</td>
          <td>{r.get('y')}</td>
          <td>{r.get('result')}</td>
          <td>{r.get('duration_ms')}</td>
          <td>{r.get('status_code')}</td>
          <td>{r.get('tokens_prompt')}</td>
          <td>{r.get('tokens_completion')}</td>
          <td style='max-width:300px; overflow-wrap:anywhere;'>{err}</td>
        </tr>"""

    rows_html = "\n".join(row(it) for it in recent["items"])

    return f"""
    <!doctype html>
    <html>
    <head>
      <meta charset='utf-8' />
      <meta name='viewport' content='width=device-width, initial-scale=1' />
      <title>{APP_NAME} — Admin</title>
      <style>
        body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }}
        .kpis {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:16px; }}
        .card {{ border:1px solid #e5e7eb; border-radius:12px; padding:16px; min-width:180px; box-shadow: 0 1px 2px rgba(0,0,0,0.05); }}
        .muted {{ color:#6b7280; font-size:12px; }}
        table {{ width:100%; border-collapse: collapse; }}
        th, td {{ border-bottom:1px solid #eee; padding:8px; text-align:left; }}
        th {{ background:#fafafa; position:sticky; top:0; }}
        .hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }}
        code {{ background:#f3f4f6; padding:2px 6px; border-radius:6px; }}
      </style>
    </head>
    <body>
      <div class='hdr'>
        <h1 style='margin:0'>{APP_NAME} — Admin</h1>
        <span class='muted'>UTC: {datetime.now(timezone.utc).isoformat()}</span>
      </div>

      <div class='kpis'>
        <div class='card'><div class='muted'>Total Requests</div><div style='font-size:24px;'>{summary['total_requests']}</div></div>
        <div class='card'><div class='muted'>Success</div><div style='font-size:24px;'>{summary['success']}</div></div>
        <div class='card'><div class='muted'>Errors</div><div style='font-size:24px;'>{summary['errors']}</div></div>
        <div class='card'><div class='muted'>Avg Latency (ms)</div><div style='font-size:24px;'>{summary['avg_latency_ms']}</div></div>
        <div class='card'><div class='muted'>Total Tokens</div><div style='font-size:24px;'>{summary['total_tokens']}</div><div class='muted'>Prompt: {summary['total_prompt_tokens']} · Completion: {summary['total_completion_tokens']}</div></div>
      </div>

      <h2>Recent Requests</h2>
      <table>
        <thead>
          <tr>
            <th>Id</th>
            <th>TS</th>
            <th>Route</th>
            <th>Method</th>
            <th>User</th>
            <th>IP</th>
            <th>x</th>
            <th>y</th>
            <th>result</th>
            <th>ms</th>
            <th>Status</th>
            <th>Tok(P)</th>
            <th>Tok(C)</th>
            <th>Error</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>

      <p class='muted'>Call <code>GET /admin/summary</code> or <code>GET /admin/recent</code> for JSON. Include header <code>X-Admin-Token</code>.</p>
    </body>
    </html>
    """


# =============================
# Health
# =============================
@app.get("/healthz")
async def healthz():
    return {"ok": True, "time": datetime.now(timezone.utc).isoformat()}


# =============================
# Local Dev Helper
# =============================
# Run with: uvicorn fastapi_llm_add_with_admin:app --reload
