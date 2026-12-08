"""
GGUF Quantizer - Web 服务入口 (FastAPI)

API 概览：
  GET  /                         前端页面
  GET  /api/quant-types          支持的量化类型
  POST /api/upload               上传 FP16 GGUF
  POST /api/quantize             发起量化作业
  GET  /api/jobs/{id}            查询作业状态 / 日志
  POST /api/jobs/{id}/cancel     取消作业
  POST /api/jobs/{id}/delete     清理作业文件、释放磁盘空间
  GET  /api/jobs/{id}/download   下载量化结果
  POST /api/uploads/{id}/delete  删除已上传但未量化的文件
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

try:                      # Linux/容器环境用它做单实例锁；Windows 没有 fcntl
    import fcntl
except ImportError:       # pragma: no cover
    fcntl = None

from quantizer import (
    DEFAULT_QUANT_TYPE,
    QUANT_GROUPS,
    QUANT_TYPES,
    Job,
    JobManager,
    QuantizeError,
    generate_output_filename,
    sanitize_output_name,
)

# ---------------------------------------------------------------------------
# 配置（均可通过环境变量覆盖）
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
QUANT_BINARY = os.environ.get("QUANT_BINARY", "llama-quantize")
# 单个上传文件上限：默认 100 GiB（102400 MB）；设为 0 表示不限制，仅受磁盘空间约束
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "102400")) * 1024 * 1024
CLEANUP_HOURS = float(os.environ.get("CLEANUP_HOURS", "12"))
# JSON 接口（非上传）单个请求体上限：量化请求本身只有几百字节，64 KiB 足够
JSON_BODY_LIMIT_BYTES = int(os.environ.get("JSON_BODY_LIMIT_KB", "64")) * 1024
# 读取请求体时允许的最长“无数据间隔”：防止 slowloris 式的半开连接永远占着 fd
READ_IDLE_TIMEOUT = float(os.environ.get("READ_IDLE_TIMEOUT_SEC", "30"))
APP_VERSION = os.environ.get("APP_VERSION", "dev")
# llama.cpp 版本：构建时把解析到的 bXXXX 发布标签写入该文件，供“关于”弹窗展示
LLAMA_RELEASE_FILE = os.environ.get("LLAMA_RELEASE_FILE", "/opt/llama/RELEASE")


def _read_llama_version() -> str:
    try:
        return Path(LLAMA_RELEASE_FILE).read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"


LLAMA_CPP_VERSION = _read_llama_version()


def _resolve_web_dist() -> Path:
    """定位前端构建产物目录（Vue/Vite 构建输出）。"""
    env = os.environ.get("WEB_DIST")
    if env:
        return Path(env)
    pkg = Path(__file__).parent.parent / "frontend" / "dist"
    if pkg.is_dir():
        return pkg
    return Path(__file__).parent / "static"


WEB_DIST = _resolve_web_dist()
WEB_DIST.mkdir(parents=True, exist_ok=True)
(WEB_DIST / "assets").mkdir(parents=True, exist_ok=True)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="GGUF Quantizer",
    description="上传 FP16 GGUF → 选择量化参数 → 下载量化结果",
    version="1.0.0",
)

# 默认保留上传的源文件（同一份可反复量化不同精度），设 DELETE_SOURCE_AFTER_JOB=1 恢复“跑完即删”
DELETE_SOURCE_AFTER_JOB = os.environ.get("DELETE_SOURCE_AFTER_JOB", "0") == "1"
manager = JobManager(
    UPLOAD_DIR, OUTPUT_DIR, binary=QUANT_BINARY,
    jobs_ttl_seconds=CLEANUP_HOURS * 3600,
    delete_source_after_job=DELETE_SOURCE_AFTER_JOB,
    auto_clean_outputs=os.environ.get("AUTO_CLEAN_OUTPUTS", "1") == "1",
)

_INSTANCE_LOCK_FD = None


def _acquire_instance_lock() -> bool:
    """尝试独占 DATA_DIR。拿到锁才允许做启动清理。

    多实例共享同一数据目录时（docker compose scale 2、多个副本挂同一个卷），
    每个实例的作业表都是空的，启动清理会把**别的实例**正在用的上传/输出
    一起删掉（实测：第二个实例启动即删掉第一个实例的 uploads+outputs）。
    """
    global _INSTANCE_LOCK_FD
    if fcntl is None:
        return True
    try:
        fd = os.open(str(DATA_DIR / ".instance.lock"), os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _INSTANCE_LOCK_FD = fd
        return True
    except OSError:
        return False


@app.on_event("startup")
def _startup_cleanup_orphans() -> None:
    """重启后清理上一轮进程遗留的上传/输出文件（作业状态不持久化）。"""
    if not _acquire_instance_lock():
        print("[startup] 检测到另一个实例正在使用同一数据目录，跳过残留清理", flush=True)
        return
    # 已拿到实例锁（独占数据目录），不存在“删掉别的实例正在写”的风险，
    # 因此不再需要按修改时间放行；否则容器反复重启会一轮轮累积残留（实测 10 次重启攒了 30 个输出）
    removed = manager.cleanup_orphans(min_age_seconds=0)
    if removed:
        print(f"[startup] 已清理 {removed} 个无归属残留文件", flush=True)


@app.on_event("shutdown")
def _shutdown_cleanup() -> None:
    """容器 stop/restart 时终止量化子进程并删除半成品，避免垃圾累积。"""
    removed = manager.shutdown_cleanup()
    if removed:
        print(f"[shutdown] 已清理 {removed} 个未完成的输出文件", flush=True)




class _BodyReadTimeoutMiddleware:
    """给“读请求体”这一层加空闲超时。

    slowloris 式攻击（发完请求头就不发 body）会卡在框架的 body 解析里，
    handler 里的超时根本没机会执行；必须在 ASGI 的 receive 层拦截：
    超时后向应用回一个 http.disconnect，让解析协程立即退出、连接被释放。
    """

    def __init__(self, app, timeout: float = 30.0):
        self.app = app
        self.timeout = timeout

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)

        async def timed_receive():
            try:
                return await asyncio.wait_for(receive(), timeout=self.timeout)
            except asyncio.TimeoutError:
                return {"type": "http.disconnect"}

        return await self.app(scope, timed_receive, send)

app.add_middleware(_BodyReadTimeoutMiddleware, timeout=READ_IDLE_TIMEOUT)

# 前端静态资源（Vue/Vite 构建产物）
app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _ensure_dirs() -> None:
    """确保上传/输出目录存在（被外部误删时自愈，不必重启容器）。"""
    for d in (UPLOAD_DIR, OUTPUT_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


def _require_quant_type(quant_type: str) -> str:
    """校验量化类型：允许大小写混写（llama-quantize 本身不区分大小写）。"""
    q = (quant_type or "").strip()
    if q in QUANT_TYPES:
        return q
    for name in QUANT_TYPES:              # 大小写不敏感匹配到规范名
        if name.lower() == q.lower():
            return name
    raise HTTPException(
        status_code=400,
        detail=f"不支持的量化类型: {quant_type!r}。可选: {', '.join(QUANT_TYPES)}",
    )


# 上传时的原始文件名，用于生成更像人话的默认输出名（存储名是 uuid.gguf）
_ORIGINAL_NAMES: dict[str, str] = {}
_ORIGINAL_NAMES_MAX = 500

# 正在下载的作业计数：下载途中被 delete 会把文件删掉，客户端拿到的是截断文件
_DL_USERS: dict[str, int] = {}
_DL_GUARD = threading.Lock()


def _dl_inc(job_id: str) -> None:
    with _DL_GUARD:
        _DL_USERS[job_id] = _DL_USERS.get(job_id, 0) + 1


def _dl_dec(job_id: str) -> None:
    with _DL_GUARD:
        n = _DL_USERS.get(job_id, 0) - 1
        if n <= 0:
            _DL_USERS.pop(job_id, None)
        else:
            _DL_USERS[job_id] = n


def _remember_name(upload_id: str, filename: str) -> None:
    if len(_ORIGINAL_NAMES) >= _ORIGINAL_NAMES_MAX:
        _ORIGINAL_NAMES.clear()
    _ORIGINAL_NAMES[upload_id] = filename[:200]


_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _require_upload_id(upload_id: str) -> str:
    """校验上传 ID 必须是 uuid4().hex（32 位小写十六进制）。

    该值会直接拼进文件路径，若不校验可构造 "/tmp/x" 之类绝对路径读写任意文件。
    """
    if not _UPLOAD_ID_RE.match(upload_id or ""):
        raise HTTPException(status_code=400, detail="upload_id 格式无效")
    return upload_id


def _upload_path(upload_id: str) -> Path:
    """由已校验的 upload_id 得到上传文件路径（再做一次目录归属检查）。"""
    src = UPLOAD_DIR / f"{upload_id}.gguf"
    try:
        resolved_parent = src.resolve().parent
    except OSError:
        raise HTTPException(status_code=400, detail="upload_id 格式无效")
    if resolved_parent != UPLOAD_DIR.resolve():
        raise HTTPException(status_code=400, detail="upload_id 格式无效")
    return src



async def _read_json_object(request: Request) -> dict:
    """读取 JSON 请求体：限制大小、拒绝深嵌套，避免 JSON bomb 撑爆内存或日志。

    - 先看 Content-Length，超限直接 413，不进入解析；
    - chunked 无 Content-Length 时边读边计数，同样 413；
    - json.loads 抛出 RecursionError（深度炸弹）时转成 400，而不是 500 + 打印整段 payload。
    """
    cl = request.headers.get("content-length")
    if cl is not None:
        if not cl.isdigit():
            raise HTTPException(status_code=400, detail="Content-Length 无效")
        if int(cl) > JSON_BODY_LIMIT_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"请求体超过 {JSON_BODY_LIMIT_BYTES // 1024} KB 上限",
            )
    buf = bytearray()
    stream = request.stream()
    try:
        while True:
            try:
                chunk = await asyncio.wait_for(stream.__anext__(), timeout=READ_IDLE_TIMEOUT)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                raise HTTPException(
                    status_code=408,
                    detail=f"请求体读取超时（{READ_IDLE_TIMEOUT:.0f} 秒内没有收到数据）",
                )
            buf.extend(chunk)
            if len(buf) > JSON_BODY_LIMIT_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"请求体超过 {JSON_BODY_LIMIT_BYTES // 1024} KB 上限",
                )
    except ClientDisconnect:
        raise HTTPException(status_code=400, detail="客户端在发送请求体时断开")
    if not buf:
        raise HTTPException(status_code=400, detail="缺少请求体")
    try:
        data = json.loads(bytes(buf))
    except RecursionError:
        raise HTTPException(status_code=400, detail="JSON 嵌套层级过深")
    except ValueError:
        raise HTTPException(status_code=400, detail="请求体不是合法 JSON")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="请求体必须是 JSON 对象")
    return data


def _validate_gguf(path: Path) -> None:
    """校验文件为合法 GGUF（魔数 GGUF）。"""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"无法读取上传文件: {exc}")
    if magic != b"GGUF":
        raise HTTPException(
            status_code=400,
            detail="文件不是 GGUF 格式（魔数错误）。请上传 llama.cpp 导出的 FP16 GGUF 文件。",
        )


def _get_job_or_404(job_id: str) -> Job:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="作业不存在")
    return job


def _cleanup_expired() -> None:
    """清理超时文件与已结束作业的内存记录（具体逻辑在 JobManager，内部有节流）。"""
    manager.prune_expired_jobs()


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    _cleanup_expired()
    _ensure_dirs()
    try:
        free = shutil.disk_usage(OUTPUT_DIR).free
    except OSError:
        free = 0        # 目录不可用时降级为 0，而不是把健康检查打成 500
    return {
        "status": "ok",
        "version": APP_VERSION,
        "llama_cpp_version": LLAMA_CPP_VERSION,
        "quant_binary": QUANT_BINARY,
        "disk_free_gib": round(free / (1 << 30), 2),
        "active_jobs": sum(
            1 for j in manager.all() if j.state in ("queued", "running")
        ),
    }


@app.get("/api/quant-types")
def list_quant_types() -> dict:
    return {
        "groups": QUANT_GROUPS,
        "types": QUANT_TYPES,
        "default": DEFAULT_QUANT_TYPE,
    }


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> JSONResponse:
    _ensure_dirs()
    if not file.filename or not file.filename.lower().endswith(".gguf"):
        raise HTTPException(status_code=400, detail="仅接受 .gguf 文件")
    if len(file.filename) > 255:          # 仅用于回显，过长无意义且会污染日志
        raise HTTPException(status_code=400, detail="文件名过长（最多 255 字符）")

    upload_id = uuid.uuid4().hex
    dest = UPLOAD_DIR / f"{upload_id}.gguf"

    written = 0
    try:
        with open(dest, "wb") as out:
            while True:
                try:
                    chunk = await asyncio.wait_for(
                        file.read(1024 * 1024), timeout=READ_IDLE_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    raise HTTPException(
                        status_code=408,
                        detail=f"上传超时：{READ_IDLE_TIMEOUT:.0f} 秒内没有收到数据",
                    )
                if not chunk:
                    break
                written += len(chunk)
                if MAX_UPLOAD_BYTES and written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过大小限制 {MAX_UPLOAD_BYTES // (1 << 20)} MB",
                    )
                out.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except ClientDisconnect:
        # 上传中途断开：清掉已经落盘的半截文件，否则会留下永不回收的垃圾
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="客户端在发送文件时断开")
    except OSError as exc:
        dest.unlink(missing_ok=True)
        if exc.errno == errno.ENOSPC:
            raise HTTPException(
                status_code=507,
                detail="磁盘空间不足，上传已中断。请清理磁盘或调低上传大小后重试。",
            )
        raise HTTPException(status_code=500, detail=f"保存上传文件失败: {exc}")

    try:
        _validate_gguf(dest)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise

    _remember_name(upload_id, file.filename)
    return JSONResponse(
        content={
            "upload_id": upload_id,
            "filename": file.filename,
            "size": written,
            "size_gib": round(written / (1 << 30), 3),
        }
    )


def _require_str(data: dict, key: str, default=None) -> str | None:
    val = data.get(key, default)
    if val is None:
        return None
    if not isinstance(val, str):
        raise HTTPException(status_code=400, detail=f"{key} 必须是字符串")
    return val


@app.post("/api/quantize")
async def quantize(request: Request) -> JSONResponse:
    data = await _read_json_object(request)
    _ensure_dirs()
    upload_id = _require_str(data, "upload_id") or ""
    quant_type = _require_str(data, "quant_type", DEFAULT_QUANT_TYPE) or DEFAULT_QUANT_TYPE
    output_name_req = _require_str(data, "output_name")
    source_name = _require_str(data, "source_name")

    quant_type = _require_quant_type(quant_type)
    upload_id = _require_upload_id(upload_id)
    src = _upload_path(upload_id)
    try:
        exists = src.exists()
    except OSError:
        raise HTTPException(status_code=400, detail="upload_id 格式无效")
    if not exists:
        raise HTTPException(
            status_code=404, detail="上传文件不存在或已过期，请重新上传"
        )

    orig = _ORIGINAL_NAMES.get(upload_id)
    stem = Path(orig).stem if orig else src.stem.replace("upload-", "")
    stem = stem[:120] or src.stem
    output_name = sanitize_output_name(
        output_name_req or generate_output_filename(stem, quant_type),
        generate_output_filename(stem, quant_type),
    )

    job = Job(
        job_id=uuid.uuid4().hex,
        upload_path=src,
        source_name=source_name or src.name,
        source_size=src.stat().st_size,
        quant_type=quant_type,
        output_filename=output_name,
        output_path=OUTPUT_DIR / f"{uuid.uuid4().hex}.gguf",
    )
    manager.start(job)
    return JSONResponse(content={"job_id": job.id, "status": job.state})


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, offset: int = 0) -> JSONResponse:
    # 查询作业时顺带做一次过期回收（内部有节流），前端轮询即可驱动清理
    manager.prune_expired_jobs()
    job = _get_job_or_404(job_id)
    new_log, total = job.snapshot_log(offset)
    return JSONResponse(
        content={
            "id": job.id,
            "state": job.state,
            "progress": job.progress,
            "error": job.error,
            "output_name": job.output_filename,
            "source_name": job.source_name,
            "quant_type": job.quant_type,
            "log": new_log,
            "log_total": total,
            "finished_at": job.finished_at,
        }
    )


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> JSONResponse:
    job = _get_job_or_404(job_id)
    if job.state in ("queued", "running"):
        job.request_cancel()
        # 立即把状态置为 cancelled，避免收尾路径把它误记为 error
        job.set_state("cancelled")
        job.append_log("收到取消请求，正在终止量化进程。")
        return JSONResponse(content={"id": job.id, "status": "cancelling"})
    return JSONResponse(content={"id": job.id, "status": job.state})


@app.post("/api/jobs/{job_id}/delete")
def delete_job_files(job_id: str) -> JSONResponse:
    job = _get_job_or_404(job_id)
    if job.state in ("queued", "running"):
        raise HTTPException(status_code=409, detail="作业进行中，请先取消再清理")
    if _DL_USERS.get(job_id):
        raise HTTPException(status_code=409, detail="该作业正在被下载，请稍后重试清理")

    # 删除量化结果；源上传文件要先归还引用，确认没有其它作业共用后才删
    freed = 0
    try:
        if job.output_path.exists():
            freed += job.output_path.stat().st_size
            job.output_path.unlink()
    except OSError:
        pass
    # 只释放引用，不删源文件：同一份上传可能还要跑别的量化类型，
    # 删掉一个作业不该让剩余上传作废（实测会导致后续提交全部 404）。
    # 源文件由 /api/uploads/{id}/delete 或 TTL 回收。
    manager.release_source_for_job(job, delete_if_unused=False)

    manager.remove(job_id)
    return JSONResponse(
        content={"deleted": True, "freed_gib": round(freed / (1 << 30), 3)}
    )


@app.get("/api/jobs/{job_id}/download")
def download_job(job_id: str) -> FileResponse:
    job = _get_job_or_404(job_id)
    if job.state != "done" or not job.output_path.exists():
        raise HTTPException(status_code=404, detail="量化结果不可用（作业未完成或文件已清理）")
    _dl_inc(job.id)
    return FileResponse(
        job.output_path,
        filename=job.output_filename,
        media_type="application/octet-stream",
        background=BackgroundTask(_dl_dec, job.id),
    )


@app.post("/api/uploads/{upload_id}/delete")
def delete_upload(upload_id: str) -> JSONResponse:
    upload_id = _require_upload_id(upload_id)
    src = _upload_path(upload_id)
    if manager.is_source_in_use(src):
        raise HTTPException(status_code=409, detail="该文件正被作业使用，无法删除")
    if src.exists():
        src.unlink(missing_ok=True)
    _ORIGINAL_NAMES.pop(upload_id, None)
    return JSONResponse(content={"deleted": True})


# 前端单页
@app.get("/")
@app.get("/index.html")
def index() -> FileResponse:
    return FileResponse(str(WEB_DIST / "index.html"))
