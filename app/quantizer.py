"""
GGUF Quantizer - 后台量化作业管理器

职责：
  - 在独立线程中调用 llama-quantize，将 FP16 GGUF 量化为目标类型
  - 维护作业状态机 (queued -> running -> done | error | cancelled)
  - 实时累积日志，供前端轮询展示
  - 负责磁盘空间预检、结果清理

本模块仅依赖 Python 标准库，方便在无 Web 框架环境下单独测试。
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
import uuid
from pathlib import Path

logger = logging.getLogger("quantizer")

# ---------------------------------------------------------------------------
# 量化类型定义
# ---------------------------------------------------------------------------
# name: (说明, 分组, 是否推荐)
# 分组: classic / k-quant / iq / ternary / other
# 注意：仅收录 llama-quantize 实际支持的类型（区分大小写不敏感）。
# Q8_K 是 llama.cpp 内部中间类型，llama-quantize 不接受，故不提供。
QUANT_TYPES: dict[str, tuple[str, str, bool]] = {
    # ---- 经典量化 ----
    "q1_0": ("1-bit 经典量化（1.125 bpw），体积最小，质量损失明显", "classic", False),
    "q2_0": ("2-bit 经典量化（2.25 bpw，group 64）", "classic", False),
    "q4_0": ("4-bit 经典量化，体积较小，质量较低", "classic", False),
    "q4_1": ("4-bit 经典量化，比 q4_0 略大、略准", "classic", False),
    "q5_0": ("5-bit 经典量化，质量/体积较均衡", "classic", False),
    "q5_1": ("5-bit 经典量化，比 q5_0 略大、略准", "classic", False),
    "q8_0": ("8-bit 经典量化，质量高，体积约为一半", "classic", False),
    # ---- K-quant ----
    "q2_K": ("2-bit K-quant，体积很小，质量较低", "k-quant", False),
    "q2_K_S": ("2-bit K-quant（小型），比 q2_K 更激进", "k-quant", False),
    "q3_K_S": ("3-bit K-quant（小型）", "k-quant", False),
    "q3_K_M": ("3-bit K-quant（中等）", "k-quant", False),
    "q3_K_L": ("3-bit K-quant（大型，更准）", "k-quant", False),
    "q4_K_S": ("4-bit K-quant（小型）", "k-quant", False),
    "q4_K_M": ("4-bit K-quant（中等）★ 通用推荐", "k-quant", True),
    "q5_K_S": ("5-bit K-quant（小型）", "k-quant", False),
    "q5_K_M": ("5-bit K-quant（中等）", "k-quant", False),
    "q6_K": ("6-bit K-quant，质量较高", "k-quant", False),
    # ---- IQ 量化（体积更小；1-3 bit 档无 imatrix 时质量下降明显）----
    "iq1_s": ("1.56 bpw IQ 量化，极限压缩，建议配合 imatrix", "iq", False),
    "iq1_m": ("1.75 bpw IQ 量化，极限压缩，建议配合 imatrix", "iq", False),
    "iq2_xxs": ("2.06 bpw IQ 量化，体积优先", "iq", False),
    "iq2_xs": ("2.31 bpw IQ 量化，体积优先", "iq", False),
    "iq2_s": ("2.5 bpw IQ 量化，质量/体积均衡", "iq", False),
    "iq2_m": ("2.7 bpw IQ 量化，2-bit 档中质量最好", "iq", False),
    "iq3_xxs": ("3.06 bpw IQ 量化，体积优先", "iq", False),
    "iq3_xs": ("3.3 bpw IQ 量化", "iq", False),
    "iq3_s": ("3.44 bpw IQ 量化", "iq", False),
    "iq3_m": ("3.66 bpw IQ 混合量化，3-bit 档中质量最好", "iq", False),
    "iq4_xs": ("4.25 bpw IQ 量化，比 q4_K_S 更小", "iq", False),
    "iq4_nl": ("4.5 bpw IQ 非线性量化", "iq", False),
    # ---- 三值量化（仅适用于 BitNet 等原生三值模型）----
    "tq1_0": ("1.69 bpw 三值量化，仅适用于 BitNet 类模型", "ternary", False),
    "tq2_0": ("2.06 bpw 三值量化，仅适用于 BitNet 类模型", "ternary", False),
    # ---- 其它 ----
    "bf16": ("保持 BF16 半精度，体积同 FP16，适合 BF16 原生模型", "other", False),
    "f16": ("保持 FP16（用于再转换/测试）", "other", False),
    "f32": ("转为 FP32，体积最大", "other", False),
    "mxfp4_moe": ("MXFP4 MoE 量化，仅适用于 MoE 模型（如 GPT-OSS）", "other", False),
}

# 该组别的排序标签（前端也按此分组展示）
QUANT_GROUPS: dict[str, str] = {
    "classic": "经典量化 (1/2/4/5/8-bit)",
    "k-quant": "K-quant (K 系，推荐)",
    "iq": "IQ 量化（体积优先）",
    "ternary": "三值量化（仅 BitNet 类模型）",
    "other": "其它",
}

DEFAULT_QUANT_TYPE = "q4_K_M"


class JobState:
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


class QuantizeError(Exception):
    """业务层可预期错误，message 可直接展示给用户。"""


# 磁盘空间余量校验：目标文件体积约占源文件的估算比例
_SPACE_FACTOR = {
    "q1_0": 0.12, "q2_0": 0.18,
    "q4_0": 0.30, "q4_1": 0.32, "q5_0": 0.37, "q5_1": 0.39, "q8_0": 0.55,
    "q2_K": 0.25, "q2_K_S": 0.24, "q3_K_S": 0.29, "q3_K_M": 0.31, "q3_K_L": 0.33,
    "q4_K_S": 0.33, "q4_K_M": 0.36, "q5_K_S": 0.41, "q5_K_M": 0.44, "q6_K": 0.49,
    "iq1_s": 0.14, "iq1_m": 0.15,
    "iq2_xxs": 0.17, "iq2_xs": 0.18, "iq2_s": 0.20, "iq2_m": 0.21,
    "iq3_xxs": 0.24, "iq3_xs": 0.25, "iq3_s": 0.26, "iq3_m": 0.27,
    "iq4_xs": 0.32, "iq4_nl": 0.32,
    "tq1_0": 0.15, "tq2_0": 0.17,
    "bf16": 1.0, "f16": 1.0, "f32": 2.0, "mxfp4_moe": 0.32,
}


def _space_factor(quant_type: str) -> float:
    return _SPACE_FACTOR.get(quant_type, 0.5)


def free_bytes(path: Path) -> int:
    """返回 path 所在文件系统的可用字节数。"""
    return shutil.disk_usage(path).free


class Job:
    """单个量化作业（内存态）。"""

    __slots__ = (
        "id", "upload_path", "source_name", "source_size", "quant_type",
        "output_filename", "output_path", "state", "progress", "log",
        "error", "created_at", "finished_at", "_proc", "_lock",
        "_cancel_requested", "_src_released",
    )

    def __init__(self, job_id: str, upload_path: Path, source_name: str,
                 source_size: int, quant_type: str, output_filename: str,
                 output_path: Path):
        self.id = job_id
        self.upload_path = upload_path
        self.source_name = source_name
        self.source_size = source_size
        self.quant_type = quant_type
        self.output_filename = output_filename
        self.output_path = output_path
        self.state = JobState.QUEUED
        self.progress = 0          # 0-100，尽力估算；无百分比时用于显示“处理中”
        self.log: list[str] = []
        self.error: str | None = None
        self.created_at = time.time()
        self.finished_at: float | None = None
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._cancel_requested = False
        self._src_released = False

    # -- 线程安全的日志访问 --
    def append_log(self, line: str) -> None:
        with self._lock:
            self.log.append(line)
            if len(self.log) > 2000:      # 限制日志上限，防止内存无限增长
                del self.log[:-2000]

    def snapshot_log(self, offset: int = 0) -> tuple[list[str], int]:
        with self._lock:
            tail = list(self.log[offset:])
            return tail, len(self.log)

    def set_state(self, state: str, progress: int | None = None,
                  error: str | None = None) -> None:
        with self._lock:
            # 终态保护：cancelled 之后不允许再被 running 覆盖。
            # 取消与 worker 启动存在窗口，实测 1000 轮里有 5 次取消后又被置为
            # running，导致随后的 delete 被判成"作业进行中"返回 409。
            if self.state == JobState.CANCELLED and state in (
                JobState.QUEUED, JobState.RUNNING
            ):
                return
            self.state = state
            if progress is not None:
                self.progress = progress
            if error is not None:
                self.error = error
            if state in (JobState.DONE, JobState.ERROR, JobState.CANCELLED):
                self.finished_at = time.time()
                self.progress = 100 if state == JobState.DONE else self.progress

    def request_cancel(self) -> None:
        """请求取消：先落取消标记，再终止进程，避免与正常完成互相覆盖状态。"""
        proc = None
        with self._lock:
            self._cancel_requested = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested


class JobManager:
    """作业注册表 + 并发上限控制。"""

    def __init__(self, upload_dir: Path, output_dir: Path,
                 binary: str = "llama-quantize", max_concurrent: int = 1,
                 jobs_ttl_seconds: float = 12 * 3600,
                 delete_source_after_job: bool = False,
                 auto_clean_outputs: bool = True):
        self.delete_source_after_job = delete_source_after_job
        self.auto_clean_outputs = auto_clean_outputs
        self.upload_dir = upload_dir
        self.output_dir = output_dir
        self.binary = binary
        self.max_concurrent = max_concurrent
        self.jobs_ttl_seconds = jobs_ttl_seconds
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        # 固定 worker 池 + 待执行队列。旧实现每次 start() 都新建线程并阻塞在
        # Semaphore 上，1000 次提交后线程数涨到 555（取消的作业线程仍占着）。
        # 现在线程数恒等于并发上限，作业只在队列里排队。
        self._queue: deque[str] = deque()
        self._cv = threading.Condition(self._lock)
        self._stopping = False
        self._workers: list[threading.Thread] = []
        for i in range(max(1, max_concurrent)):
            t = threading.Thread(target=self._worker, daemon=True, name=f"quant-worker-{i}")
            t.start()
            self._workers.append(t)
        # 源上传文件引用计数：同一 upload 可被多个作业共用，
        # 只有最后一个使用它的作业结束后才删除，避免排队作业找不到源文件。
        self._src_refs: dict[Path, int] = {}
        self._last_prune = 0.0

    def register(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job
            self._src_refs[job.upload_path] = self._src_refs.get(job.upload_path, 0) + 1

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def remove(self, job_id: str) -> None:
        """从注册表移除作业（文件已由调用方删除）。"""
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is not None:
            self.release_source_for_job(job)

    def is_source_in_use(self, path: Path) -> bool:
        """该上传文件是否仍被未结束的作业引用（用于阻止误删运行中的源文件）。"""
        with self._lock:
            return self._src_refs.get(path, 0) > 0

    def prune_expired_jobs(self) -> int:
        """回收已结束作业的内存记录（避免长时间运行后作业表无限增长）。"""
        now = time.time()
        ttl = self.jobs_ttl_seconds
        # 节流避免高频轮询反复遍历；TTL 设得很短（测试/临时部署）时按 TTL 缩放
        throttle = min(60.0, max(5.0, ttl / 4))
        if now - self._last_prune < throttle:
            return 0
        self._last_prune = now
        ttl = self.jobs_ttl_seconds
        stale_jobs: list[Job] = []
        with self._lock:
            for job in self._jobs.values():
                if job.finished_at and now - job.finished_at > ttl:
                    stale_jobs.append(job)
            for job in stale_jobs:
                self._jobs.pop(job.id, None)
        # 锁外归还未释放的源文件引用，避免上传文件被永久占用
        for job in stale_jobs:
            self.release_source_for_job(job, delete_if_unused=False)
        self._gc_uploads()
        self._gc_outputs()
        return len(stale_jobs)

    def cleanup_orphans(self, min_age_seconds: float = 60.0) -> int:
        """启动时清理无归属的残留文件。

        作业表只存在内存里，进程重启后所有历史 job 记录都没了，
        uploads/outputs 里遗留的 .gguf 永远不会再被引用。这里按修改时间
        过滤（跳过刚写入的文件，避免误删并行实例正在用的），把旧文件清掉。
        """
        now = time.time()
        with self._lock:
            referenced = set(self._src_refs.keys())
        removed = 0
        for d in (self.upload_dir, self.output_dir):
            try:
                entries = list(d.glob("*.gguf"))
            except OSError:
                continue
            for path in entries:
                if path in referenced:
                    continue
                try:
                    if now - path.stat().st_mtime < min_age_seconds:
                        continue      # 刚创建的文件可能属于另一个实例，留到下次
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed

    def shutdown_cleanup(self) -> int:
        """进程退出前终止运行中的量化进程，并删掉写了一半的输出文件。

        SIGTERM 时 uvicorn 只等待 HTTP 请求处理完，后台量化线程是被直接
        杀掉的。必须先把子进程真正收掉，再删输出：否则进程在退出前还会
        创建/写完那个文件，清理等于白做（实测会留下 20 MB 半成品）。
        """
        active = [j for j in self.all() if j.state in ("queued", "running")]
        procs = []
        for job in active:
            try:
                job.request_cancel()          # terminate
            except Exception:
                pass
            proc = getattr(job, "_proc", None)
            if proc is not None and proc.poll() is None:
                procs.append((job, proc))

        deadline = time.time() + 5
        for _job, proc in procs:              # 先给 SIGTERM 一点时间
            try:
                proc.wait(timeout=max(0.1, deadline - time.time()))
            except Exception:
                pass

        for job, proc in procs:               # 还活着就强杀
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)
            except Exception:
                pass

        removed = 0
        for job in active:
            try:
                if job.output_path.exists():
                    job.output_path.unlink()
                    removed += 1
            except OSError:
                pass
            job.set_state("cancelled")
        return removed

    def release_source_for_job(self, job: Job, delete_if_unused: bool | None = None) -> bool:
        """幂等地释放某个作业持有的源文件引用，返回是否已无作业使用。

        delete_if_unused 为 None 时按实例配置决定是否连同源文件一起删除。
        默认不删（保留源文件，允许用户用同一份上传再跑别的量化类型）。
        """
        if delete_if_unused is None:
            delete_if_unused = self.delete_source_after_job
        with self._lock:
            if job._src_released:
                return self._src_refs.get(job.upload_path, 0) == 0
            job._src_released = True
        return self._release_source(job.upload_path, delete_if_unused)

    def _release_source(self, path: Path, delete_if_unused: bool = True) -> bool:
        """归还源文件引用，返回是否已无作业使用（True 表示可安全删除）。"""
        with self._lock:
            n = self._src_refs.get(path, 0)
            if n <= 0:
                return True
            if n == 1:
                self._src_refs.pop(path, None)
                return True
            self._src_refs[path] = n - 1
            return False

    def start(self, job: Job) -> None:
        """启动作业：入队，由固定 worker 池取走执行。"""
        self.register(job)
        with self._cv:
            self._queue.append(job.id)
            self._cv.notify()

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stopping:
                    self._cv.wait()
                if self._stopping and not self._queue:
                    return
                job = self._jobs.get(self._queue.popleft())
            # 队列里的作业可能已被取消/清理，跳过即可
            if job is None or job.state != JobState.QUEUED:
                continue
            self._run_wrapper(job)

    def _run_wrapper(self, job: Job) -> None:
        try:
            if job.cancel_requested or job.state == JobState.CANCELLED:
                job.set_state(JobState.CANCELLED)
                return
            self._check_space(job)
            job.set_state(JobState.RUNNING, progress=0)
            self._run_quantize(job)
        except (QuantizeError, OSError) as exc:
            if job.cancel_requested:
                # 取消导致的进程非零退出不算错误，按取消收尾
                job.append_log("作业已被取消。")
                job.set_state(JobState.CANCELLED)
            else:
                job.set_state(JobState.ERROR, error=str(exc))
                job.append_log(f"[error] {exc}")
                # 维度不对齐、类型不支持这类属于预期内的业务失败，只记一行；
                # 打完整堆栈会让日志在批量失败时迅速膨胀（35 类型遍历 = 24 个 traceback）
                logger.warning("job %s failed: %s", job.id, exc)
        except Exception as exc:  # noqa: BLE001 - 兜底，避免线程静默死亡
            job.set_state(JobState.ERROR, error=f"内部错误: {exc}")
            job.append_log(f"[error] 内部错误: {exc}")
            logger.exception("unexpected failure for job %s", job.id)
        finally:
            self._cleanup_after_job(job)

    def _check_space(self, job: Job) -> None:
        # 估算 + 余量：小模型/大词表模型的实际比例会明显高于经验值，
        # 因此额外留出 max(512 MiB, 8%) 的缓冲，避免量化到最后磁盘写满。
        estimate = int(job.source_size * _space_factor(job.quant_type))
        need = estimate + max(512 << 20, int(estimate * 0.08))
        free = free_bytes(self.output_dir)
        if free < need:
            raise QuantizeError(
                f"磁盘空间不足：量化后预计需要约 {need / (1 << 30):.2f} GiB，"
                f"当前可用 {free / (1 << 30):.2f} GiB。请清理磁盘或调低量化位宽。"
            )

    def _run_quantize(self, job: Job) -> None:
        job.append_log(f"$ llama-quantize --allow-requantize "
                       f"'{job.upload_path.name}' '{job.output_filename}' {job.quant_type}")
        job.append_log(f"源文件: {job.source_name} ({job.source_size / (1 << 30):.2f} GiB)")

        cmd = [
            self.binary,
            "--allow-requantize",
            str(job.upload_path),
            str(job.output_path),
            job.quant_type,
        ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        job._proc = proc

        tensor_re = re.compile(r"quantizing\s+(\S+)\s+to\s+(\S+)", re.IGNORECASE)
        # llama-quantize 输出里可能带有进度百分比（不同版本格式不一），兼容匹配
        pct_re = re.compile(r"(\d{1,3})\s*%")
        tail: list[str] = []          # 保留最近若干行，用于把失败原因解释给用户

        for line in proc.stdout:
            line = line.rstrip("\n")
            job.append_log(line)
            tail.append(line)
            if len(tail) > 40:
                del tail[:-40]

            m = tensor_re.search(line)
            if m:
                job.append_log(f"   → {m.group(1)} → {m.group(2)}")

            m2 = pct_re.search(line)
            if m2:
                try:
                    job.progress = max(0, min(100, int(m2.group(1))))
                except ValueError:
                    pass

        ret = proc.wait()
        job._proc = None

        if job.cancel_requested or job.state == JobState.CANCELLED:
            job.append_log("作业已被取消。")
            self._discard_output(job)     # 清理半成品，避免占用磁盘
            job.set_state(JobState.CANCELLED)
            return

        if ret != 0:
            # 已量化的文件若残缺则删除，避免下载到坏文件
            self._discard_output(job)
            raise QuantizeError(self._explain_failure(ret, tail))

        if not job.output_path.exists():
            raise QuantizeError("量化完成但未找到输出文件。")

        job.set_state(JobState.DONE, progress=100)
        size = job.output_path.stat().st_size
        job.append_log(f"完成：{job.output_filename} ({size / (1 << 30):.2f} GiB)")

    @staticmethod
    def _explain_failure(ret: int, tail: list[str]) -> str:
        """把 llama-quantize 的典型失败原因翻译成用户能直接处理的提示。"""
        low = "\n".join(tail).lower()
        for line in tail:
            if "not divisible by" in line.lower():
                return (
                    f"该模型的张量维度不满足所选类型的对齐要求：{' '.join(line.split())[:120]}。"
                    "低位宽类型要求 ncols 为 128/256 的倍数；"
                    "请改用 q4_0 / q4_1 / q8_0 等经典量化类型，或换用维度更大的模型。"
                )
        if "invalid ftype" in low:
            return "llama-quantize 无法识别该量化类型（与 build 版本不匹配），请升级镜像。"
        if "failed to allocate" in low or "out of memory" in low:
            return "内存不足：量化过程中分配失败。请换用位宽更大的类型或增加容器内存限制。"
        if "only supported for" in low or "not supported for type" in low:
            return "该量化类型不适用于此模型（例如三值/MoE 类型需要对应的模型结构）。"
        return f"量化进程退出码 {ret}，请查看上方日志获取 llama-quantize 的原始报错。"

    @staticmethod
    def _discard_output(job: Job) -> None:
        try:
            if job.output_path.exists():
                job.output_path.unlink()
        except OSError:
            logger.warning("failed to remove output %s", job.output_path)

    def _cleanup_after_job(self, job: Job) -> None:
        """作业结束后释放源文件引用。

        默认保留源文件：用户常用同一份上传对比 q4/q5/q8，跑完一个就删掉会让
        第二次量化直接 404（实测 474/476 次都被拒）。保留的源文件由 TTL
        清理或用户手动删除回收；需要旧行为时设 DELETE_SOURCE_AFTER_JOB=1。
        """
        unused = self.release_source_for_job(job)
        if not unused:
            job.append_log("源文件仍被其它作业使用，暂不删除。")
            return
        if not self.delete_source_after_job:
            job.append_log("源文件已保留，可继续用于其它量化类型，或手动删除回收空间。")
            return
        try:
            if job.upload_path.exists():
                job.upload_path.unlink()
        except OSError:
            logger.warning("failed to remove upload %s", job.upload_path)

    def _gc_outputs(self) -> int:
        """清理超时且已无作业归属的输出文件（作业记录回收后结果已不可访问）。"""
        if not self.auto_clean_outputs:
            return 0
        now = time.time()
        with self._lock:
            owned = {j.output_path for j in self._jobs.values()}
        removed = 0
        try:
            entries = list(self.output_dir.glob("*.gguf"))
        except OSError:
            return 0
        for path in entries:
            if path in owned:
                continue
            try:
                if now - path.stat().st_mtime > self.jobs_ttl_seconds:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        return removed

    def _gc_uploads(self) -> int:
        """清理超过 TTL 且无作业引用的上传文件（保留策略下的兜底回收）。"""
        now = time.time()
        removed = 0
        with self._lock:
            referenced = set(self._src_refs.keys())
        try:
            entries = list(self.upload_dir.glob("*.gguf"))
        except OSError:
            return 0
        for path in entries:
            if path in referenced:
                continue
            try:
                if now - path.stat().st_mtime > self.jobs_ttl_seconds:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        return removed


def sanitize_output_name(name: str, default_stem: str, max_len: int = 120) -> str:
    """清洗用户提供的输出文件名：仅保留安全字符，强制 .gguf 后缀，并限制长度。

    Linux 单文件名上限 255 字节；这里按 120 字符截断（含 UTF-8 多字节也安全），
    避免超长名字在写盘时抛 ENAMETOOLONG。
    """
    name = name.strip()
    # 去掉路径分隔符与危险字符
    safe = re.sub(r"[^\w.\-]", "_", name)
    safe = safe.strip("._")
    if not safe:
        safe = default_stem
    if not safe.lower().endswith(".gguf"):
        safe += ".gguf"
    suffix = ".gguf"
    stem = safe[:-len(suffix)]
    if len(stem) > max_len:
        stem = stem[:max_len].rstrip("._")
    if not stem:
        stem = default_stem[:-len(suffix)] if default_stem.lower().endswith(suffix) else default_stem
        stem = stem[:max_len].rstrip("._") or "model"
    return stem + suffix



def generate_output_filename(stem: str, quant_type: str) -> str:
    """按源文件名与量化类型生成默认输出名，例如 model-q4_K_M.gguf。"""
    return f"{stem}-{quant_type}.gguf"
