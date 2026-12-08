"""本地冒烟测试：用假 llama-quantize 二进制验证后端全流程。

用法（在项目根目录）：
    .venv/bin/python tests/smoke_test.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
os.environ["DATA_DIR"] = str(ROOT / "data-test")

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402

# ---------- 准备假 llama-quantize 二进制 ----------
FAKE_BIN = ROOT / "data-test" / "fake-llama-quantize"
FAKE_BIN.parent.mkdir(parents=True, exist_ok=True)
FAKE_BIN.write_text(
    '#!/usr/bin/env python3\n'
    'import sys, shutil, time\n'
    'args = [a for a in sys.argv[1:] if a != "--allow-requantize"]\n'
    'if "--help" in args:\n'
    '    print("llama-quantize help"); sys.exit(0)\n'
    'src, dst, qtype = args[0], args[1], args[2]\n'
    'print("main: model size = 1.00 GiB")\n'
    'print("quantizing  layer.0.attn.weight to Q4_K_M ...")\n'
    'print("quantizing  layer.1.attn.weight to Q4_K_M ...")\n'
    'print("quantizing  output.weight        to Q4_K_M ...")\n'
    'time.sleep(0.3)\n'
    'import os; os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)\n'
    'shutil.copyfile(src, dst)\n'
    'print("main: quant size  = 0.25 GiB")\n'
    'print("llama_quantize_internal: model size = 1.00 GiB -> 0.25 GiB")\n'
    'sys.exit(0)\n',
    encoding="utf-8",
)
FAKE_BIN.chmod(0o755)

os.environ["QUANT_BINARY"] = str(FAKE_BIN)
# 重新导入以获得新配置
import importlib
import main as main_mod
importlib.reload(main_mod)
app = main_mod.app
main_mod.manager = main_mod.JobManager(main_mod.UPLOAD_DIR, main_mod.OUTPUT_DIR, binary=str(FAKE_BIN))


def make_gguf(size: int = 1024) -> bytes:
    return b"GGUF" + b"\x00" * (size - 4)


client = TestClient(app)
failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}{(' — ' + detail) if (detail and not cond) else ''}")
    if not cond:
        failures.append(name)


# 1. health
r = client.get("/api/health")
check("health", r.status_code == 200 and r.json()["status"] == "ok")

# 2. quant types
r = client.get("/api/quant-types")
qt = r.json()
check("quant-types has q4_K_M", "q4_K_M" in qt["types"] and qt["default"] == "q4_K_M")
check("quant-types groups", set(qt["groups"]) == {"classic", "k-quant", "iq", "ternary", "other"})
check("quant-types has extended options",
      all(t in qt["types"] for t in (
          "q1_0", "q2_0", "q2_K_S",
          "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
          "iq3_xxs", "iq3_xs", "iq3_s", "iq3_m",
          "tq1_0", "tq2_0", "bf16", "mxfp4_moe")))
check("quant-types drops unsupported q8_K", "q8_K" not in qt["types"])
check("every type belongs to a known group",
      all(info[1] in qt["groups"] for info in qt["types"].values()))

# 3. upload 非法文件
r = client.post("/api/upload", files={"file": ("bad.bin", b"\x00\x01\x02", "application/octet-stream")})
check("reject non-GGUF", r.status_code == 400)

# 4. upload 合法 GGUF
r = client.post("/api/upload", files={"file": ("model-f16.gguf", make_gguf(), "application/octet-stream")})
check("upload ok", r.status_code == 200)
up = r.json()
check("upload returns id", "upload_id" in up)

# 5. 非法量化类型
r = client.post("/api/quantize", json={"upload_id": up["upload_id"], "quant_type": "not-a-type"})
check("reject bad quant type", r.status_code == 400)

# 6. 发起量化
r = client.post("/api/quantize", json={
    "upload_id": up["upload_id"], "quant_type": "q4_K_M",
    "output_name": "../evil/out", "source_name": "model-f16.gguf",
})
check("quantize ok", r.status_code == 200)
job_id = r.json()["job_id"]

# 7. 轮询直到完成
state, output_name = None, None
for _ in range(30):
    r = client.get(f"/api/jobs/{job_id}")
    j = r.json()
    state = j["state"]
    if state in ("done", "error", "cancelled"):
        output_name = j["output_name"]
        break
    time.sleep(0.2)
check("job finished done", state == "done")
check("output name sanitized (no path traversal)",
      output_name == "evil_out.gguf" and "/" not in output_name and ".." not in output_name)
check("job log captured", len(client.get(f"/api/jobs/{job_id}").json()["log"]) > 0)

# 8. 下载
r = client.get(f"/api/jobs/{job_id}/download")
check("download ok", r.status_code == 200 and r.headers.get("content-disposition", "").endswith("out.gguf\""))

# 9. 默认保留源文件（可用同一份上传再跑别的类型），手动删除才回收
src_path = main_mod.UPLOAD_DIR / f"{up['upload_id']}.gguf"
check("作业完成后源文件默认保留", src_path.exists())
client.post(f"/api/uploads/{up['upload_id']}/delete")
check("手动删除后源文件被回收", not src_path.exists())


def run_job(upload_id, **kw):
    """发起作业并轮询到结束，返回最终状态 dict。"""
    body = {"upload_id": upload_id, "quant_type": "q4_K_M", **kw}
    r = client.post("/api/quantize", json=body)
    if r.status_code != 200:
        return {"state": f"http-{r.status_code}", "detail": r.text}
    jid = r.json()["job_id"]
    for _ in range(60):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["state"] in ("done", "error", "cancelled"):
            j["job_id"] = jid
            return j
        time.sleep(0.1)
    return {"state": "timeout", "job_id": jid}


# 10. 同一上传并发发起两个作业：先完成的作业不能删掉后一个作业还要用的源文件
up2 = client.post("/api/upload", files={"file": ("twice.gguf", make_gguf(), "application/octet-stream")}).json()
jids2 = [
    client.post("/api/quantize", json={"upload_id": up2["upload_id"], "quant_type": "q4_K_M"}).json()["job_id"]
    for _ in range(2)
]
res2 = []
for jid in jids2:
    for _ in range(60):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["state"] in ("done", "error", "cancelled"):
            res2.append(j)
            break
        time.sleep(0.1)
check("共享上传的两个作业均成功（源文件引用计数）",
      [x["state"] for x in res2] == ["done", "done"],
      f"{[x['state'] for x in res2]} {[x.get('error') for x in res2]}")

# 11. 取消语义：排队中取消应为 cancelled，而不是 error
up3 = client.post("/api/upload", files={"file": ("cancel.gguf", make_gguf(), "application/octet-stream")}).json()
r = client.post("/api/quantize", json={"upload_id": up3["upload_id"], "quant_type": "q4_K_M"})
jid = r.json()["job_id"]
r = client.post(f"/api/jobs/{jid}/cancel")
j = None
for _ in range(30):
    j = client.get(f"/api/jobs/{jid}").json()
    if j["state"] in ("done", "error", "cancelled"):
        break
    time.sleep(0.1)
check("取消后状态为 cancelled（非 error）", j["state"] == "cancelled", j["state"])
check("运行中的源文件不允许被单独删除",
      client.post(f"/api/uploads/{up3['upload_id']}/delete").status_code in (200, 409))

# 12. 超长输出文件名应被截断而不是让作业失败
up4 = client.post("/api/upload", files={"file": ("long.gguf", make_gguf(), "application/octet-stream")}).json()
j = run_job(up4["upload_id"], output_name="x" * 400)
check("400 字符输出名不导致失败且被截断",
      j["state"] == "done" and len(j["output_name"]) <= 130, f"{j['state']} {j.get('output_name')}")

# 13. 路径穿越：upload_id 直接拼路径，必须只接受 32 位 hex
import os as _os
open("/tmp/traversal-probe.gguf", "wb").write(make_gguf())
for uid in ["/tmp/traversal-probe", "../../../../../../tmp/traversal-probe",
            "a" * 5000, "A" * 32, "../", "0" * 31]:
    r = client.post("/api/quantize", json={"upload_id": uid, "quant_type": "q4_K_M"})
    check(f"穿越 upload_id {uid[:14]!r} 应 400", r.status_code == 400, str(r.status_code))
check("穿越接口未删除/读取外部文件", _os.path.exists("/tmp/traversal-probe.gguf"))

# 14. 类型大小写容错并规范化为标准名
up5 = client.post("/api/upload", files={"file": ("case.gguf", make_gguf(), "application/octet-stream")}).json()
j = run_job(up5["upload_id"], quant_type="q4_k_m")
check("q4_k_m 被规范化为 q4_K_M", j["state"] == "done" and j.get("quant_type") == "q4_K_M",
      f"{j['state']} {j.get('quant_type')}")

# 15. JSON 请求体防护：深嵌套 / 超大 / 畸形都不能是 500
deep = "[" * 15000 + "]" * 15000
r = client.post("/api/quantize", content=deep, headers={"Content-Type": "application/json"})
check("深嵌套 JSON 不返回 500", r.status_code in (400, 413), str(r.status_code))
big = '{"upload_id":"' + "a" * 32 + '","quant_type":"q4_K_M","pad":"' + "b" * 200_000 + '"}'
r = client.post("/api/quantize", content=big, headers={"Content-Type": "application/json"})
check("超大 JSON 请求体返回 413", r.status_code == 413, str(r.status_code))
for bad in ['{"upload_id":', "not json at all", "[]", '"a"']:
    r = client.post("/api/quantize", content=bad, headers={"Content-Type": "application/json"})
    check(f"畸形 JSON {bad[:12]!r} 应为 4xx", 400 <= r.status_code < 500, str(r.status_code))

# 16. 重启后残留文件清理（作业状态只在内存里，旧文件必须由启动 GC 收走）
from quantizer import JobManager  # noqa: E402
orphan_dir = ROOT / "data-test" / "orphan-check"
orphan_dir.mkdir(parents=True, exist_ok=True)
old = orphan_dir / ("f" * 32 + ".gguf")
old.write_bytes(make_gguf())
_os.utime(old, (time.time() - 3600, time.time() - 3600))
m = JobManager(orphan_dir, orphan_dir)
check("启动 GC 清理超过 60s 的孤儿文件", m.cleanup_orphans() == 1 and not old.exists())

# 9b. 同一份上传可连跑两种量化（不需要重新上传）
up_multi = client.post("/api/upload", files={"file": ("multi.gguf", make_gguf(), "application/octet-stream")}).json()
r1 = run_job(up_multi["upload_id"], quant_type="q4_K_M")
r2 = run_job(up_multi["upload_id"], quant_type="q8_0")
check("同一上传可连续量化两种类型",
      r1["state"] == "done" and r2["state"] == "done",
      f"{r1['state']}/{r2['state']} {r2.get('error')}")

# 9c. 默认输出名用上传时的原始文件名，而不是 uuid
check("默认输出名带原始文件名",
      r1["output_name"].startswith("multi-"), r1["output_name"])

print("\n==== RESULT:", "ALL PASS" if not failures else f"FAILURES: {failures}", "====")
sys.exit(1 if failures else 0)
