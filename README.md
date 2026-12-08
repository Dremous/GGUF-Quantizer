<div align="center">

# GGUF Quantizer

**上传 FP16 GGUF → 选择量化参数 → 下载量化结果**

基于 [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-quantize` 的 WebUI Docker 应用，
界面美观、组件化易维护。

[![Build & Push](https://github.com/Dremous/GGUF-Quantizer/actions/workflows/build-image.yml/badge.svg)](https://github.com/Dremous/GGUF-Quantizer/actions/workflows/build-image.yml)
[![Docker Image](https://img.shields.io/badge/image-ghcr.io%2Fdremous%2Fgguf--quantizer%3Alatest-10b981?style=flat-square&logo=docker&logoColor=white)](https://github.com/Dremous/GGUF-Quantizer/pkgs/container/gguf-quantizer)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-latest-059669?style=flat-square)](https://github.com/ggml-org/llama.cpp)
[![Platform](https://img.shields.io/badge/platform-amd64%20%7C%20arm64-64748b?style=flat-square)](#-github-action-自动发布)
[![License](https://img.shields.io/badge/license-MIT-10b981?style=flat-square)](LICENSE)

[![Vue 3](https://img.shields.io/badge/Vue_3-42b883?style=flat-square&logo=vue.js&logoColor=white)](https://vuejs.org)
[![Vite](https://img.shields.io/badge/Vite-646cff?style=flat-square&logo=vite&logoColor=white)](https://vitejs.dev)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-38bdf8?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-2496ed?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com)

</div>

---

## ✨ 功能特性

- 📤 **上传**：拖拽或点击上传 FP16（float16）GGUF 模型文件，自动校验文件格式
- ⚙️ **量化参数**：分组选择量化类型（经典 / K-quant / IQ 系），自定义输出文件名
- 📊 **实时进度**：终端式日志实时滚动，进度条 + 状态徽章
- ⬇️ **下载**：量化完成一键下载结果
- 🧹 **手动清理**：下载后一键清理量化文件、立即释放磁盘空间（带二次确认），无需等待定时清理
- ℹ️ **关于信息**：「关于」弹窗查看当前 llama.cpp 版本（bXXXX）、应用版本与运行环境
- 🐳 **自动发布**：GitHub Action 自动下载官方预编译并发布多架构镜像到 GHCR

---

## 🚀 快速开始

前置要求：已安装 Docker（及 Docker Compose v2）。

### 方式一：使用已发布镜像（推荐，免编译）

```yaml
# docker-compose.pull.yml
services:
  gguf-quantizer:
    image: ghcr.io/dremous/gguf-quantizer:latest
    container_name: gguf-quantizer
    ports:
      - "8000:8000"
    volumes:
      - gguf-data:/data
    restart: unless-stopped
volumes:
  gguf-data:
```

```bash
docker compose -f docker-compose.pull.yml up -d
```

### 方式二：本地构建

```bash
git clone https://github.com/Dremous/GGUF-Quantizer.git
cd GGUF-Quantizer
docker compose up -d --build     # 构建前端，并联网下载官方预编译 llama-quantize，速度快
```

构建完成后打开 **http://localhost:8000** 即可使用。

---

## 📖 使用步骤

1. **上传** FP16 GGUF 文件（`.gguf` 后缀，默认上限 100 GiB，可用环境变量调整；设为 0 即不限制）
2. **选择量化类型**（见下表），可选填输出文件名
3. 点击 **开始量化**，等待进度与日志
4. 完成后点击 **下载量化结果**

---

## 🧮 量化类型说明

| 类型 | 说明 | 推荐 |
|------|------|:----:|
| q1_0 / q2_0 | 1/2-bit 经典量化（1.125 / 2.25 bpw），极限压缩 | |
| q4_0 / q4_1 | 4-bit 经典量化 | |
| q5_0 / q5_1 | 5-bit 经典量化，质量/体积均衡 | |
| q8_0 | 8-bit 经典量化，质量高 | |
| q2_K / q2_K_S | 2-bit K-quant，体积很小 | |
| q3_K_S / q3_K_M / q3_K_L | 3-bit K-quant（小/中/大） | |
| q4_K_S | 4-bit K-quant（小型） | |
| **q4_K_M** | **4-bit K-quant（中等）** | ★ |
| q5_K_S / q5_K_M | 5-bit K-quant（小/中） | |
| q6_K | 6-bit K-quant，质量较高 | |
| iq1_s / iq1_m | 1.56 / 1.75 bpw IQ 量化，极限压缩 | |
| iq2_xxs / iq2_xs / iq2_s / iq2_m | 2.06–2.7 bpw IQ 量化，体积优先 | |
| iq3_xxs / iq3_xs / iq3_s / iq3_m | 3.06–3.66 bpw IQ 量化 | |
| iq4_xs / iq4_nl | 4.25 / 4.5 bpw IQ 量化，比同级 K-quant 更小 | |
| tq1_0 / tq2_0 | 三值量化，仅适用于 BitNet 类原生三值模型 | |
| bf16 / f16 / f32 | 保持 BF16 / FP16 / 转 FP32 | |
| mxfp4_moe | MXFP4 MoE 量化，仅适用于 MoE 模型（如 GPT-OSS） | |

> 💡 经验值：一般场景推荐 **q4_K_M**（体积约 1/4，质量与速度均衡）；
> 追求质量用 q6_K / q8_0；追求最小体积用 q2_K / iq2_xxs / iq1_s。
>
> ⚠️ 注意：1–3 bit 的 IQ 量化在没有重要性矩阵（imatrix）时质量下降明显，建议先用带 imatrix 的流程生成；
> tq1_0 / tq2_0 只对 BitNet 类三值模型有效；mxfp4_moe 只对 MoE 模型有效，普通稠密模型会量化失败。
> 另外 llama-quantize 不支持 q8_K（它是内部中间类型），高质量 8-bit 请选 q8_0。

**维度整除要求**（llama.cpp 的硬性约束，与位宽无关）：低位宽类型按固定 block 打包，
`q1_0` 要求张量 `ncols` 是 **128** 的倍数，`q2_0` / `q2_K` / `IQ1_*` / `IQ2_*` / `IQ3_*` 要求 **256** 的倍数。
主流 7B/8B/13B 模型（hidden 4096）都满足；微型模型（如 hidden 288）会在这一步直接报错，
这种失败属于模型本身不兼容，不是镜像问题。

---

## 🧠 运行时行为（作业生命周期）

- **源文件保留**：量化结束后默认保留上传的源 GGUF，可用同一份上传连续尝试 q4/q5/q8 等不同精度；点“清理”或超过 `CLEANUP_HOURS` 后由 GC 回收。需要“跑完即删”的旧行为可设 `DELETE_SOURCE_AFTER_JOB=1`。
- **取消**：`POST /api/jobs/{id}/cancel` 会终止进程并把状态置为 `cancelled`（不会记为 error），同时清理半成品输出，不占用磁盘。
- **磁盘预检**：作业启动前按类型估算输出体积（并额外预留 max(512 MiB, 8%)），空间不足会直接给出可读错误而不是写到一半失败。
- **作业记录**：作业状态存于内存，结束 `CLEANUP_HOURS` 小时后自动回收（文件清理不受影响）；服务重启后旧作业无法查询，属预期行为。
- **并发**：默认串行执行量化（`max_concurrent=1`），可同时排队任意数量作业，避免多进程抢 CPU/内存。
- **停机与重启**：`docker stop`/重启时先终止量化子进程并删除半成品输出；下次启动会清理超过 60 秒且无作业归属的残留 `.gguf`（作业状态不持久化，遗留文件不会长期占用磁盘）。
- **请求体防护**：非上传接口的 JSON 请求体上限 64 KiB（`JSON_BODY_LIMIT_KB`），超限 413；深嵌套/畸形 JSON 返回 400 而不是 500，避免单请求撑爆内存或日志。
- **删除作业不动源文件**：清理某个作业只删该作业的结果并归还引用，不会连带删掉共享的上传文件（否则同一上传的后续量化会全部 404）；源文件由删除上传接口或 GC 回收。
- **删除与下载互斥**：正在被下载的结果文件不允许清理，接口返回 409，避免客户端拿到被截断的文件。
- **单实例数据目录**：同一 `DATA_DIR` 上第二个实例启动时会检测到锁（`.instance.lock`）并跳过启动清理，不会误删另一个实例正在用的文件。
- **固定 worker 池**：线程数恒等于并发上限，连续提交上千个作业也只占 1 个量化线程，不会因排队累积线程数。
- **目录自愈**：`uploads`/`outputs` 被外部删除后，下一次 health/upload/quantize 会自动重建，不会持续 500。

---

## ⚙️ 配置（环境变量）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MAX_UPLOAD_MB` | `102400` | 单个上传文件大小上限（MB），默认 100 GiB；`0` = 不限制 |
| `CLEANUP_HOURS` | `12` | 上传/输出文件自动清理时间（小时） |
| `JSON_BODY_LIMIT_KB` | `64` | 非上传接口 JSON 请求体上限（KB） |
| `DELETE_SOURCE_AFTER_JOB` | `0` | 设为 `1` 时量化结束立即删除源文件（默认保留以便复用量化） |
| `READ_IDLE_TIMEOUT_SEC` | `30` | 读请求体时允许的最长无数据间隔，超时断开连接（防慢连接占满 fd） |
| `AUTO_CLEAN_OUTPUTS` | `1` | 是否自动清理量化结果文件 |
| `DATA_DIR` | `/data` | 数据目录（挂载卷） |
| `WEB_DIST` | `/app/web` | 前端构建产物目录 |
| `APP_VERSION` | `dev` | 镜像版本（注入 `/api/health`） |
| `LLAMA_RELEASE_FILE` | `/opt/llama/RELEASE` | 构建时写入的 llama.cpp 版本（bXXXX）文件，供“关于”弹窗读取 |

---

## 🤖 GitHub Action 自动发布

`.github/workflows/build-image.yml` 会在以下情况自动下载官方预编译并发布**多架构（amd64/arm64）**镜像到 **GHCR**：

- 推送 `main` 分支或 `v*` 标签
- 手动触发（Actions → Run workflow）
- 每周日自动重建

**不再从源码编译，直接使用 llama.cpp 官方预编译包**：工作流通过带 `GITHUB_TOKEN` 认证的 `gh api` 取最新**已发布**的 `bXXXX` 标签（不占未认证限流额度，且能避开“标签已推送但资产未发布”的版本），把它作为 `LLAMA_CPP_RELEASE` 注入构建，再按 `TARGETARCH` 下载对应的官方 CPU 包（amd64 用 `llama-bXXXX-bin-ubuntu-x64.tar.gz`，arm64 用 `llama-bXXXX-bin-ubuntu-arm64.tar.gz`）。标签每次变化会令 Docker 层缓存失效，从而真正重新下载最新 `llama-quantize`，不会被缓存复用旧版。

预编译包为动态链接（`RUNPATH=$ORIGIN`），整包放在 `/opt/llama` 即可自动定位配套 `.so`；运行时仍需 `libgomp1`（OpenMP）。

发布标签：`latest`、`<日期>`、`<日期>-<commit 短哈希>`，其余层（apt/npm/系统依赖）仍使用 gha 缓存加速，只有 llama 下载层随 `bXXXX` 标签变化而刷新。

> 本地手动构建默认同样自动跟最新：`docker compose up -d --build` 时 `LLAMA_CPP_RELEASE` 留空，Docker 会在构建内自行解析最新 `bXXXX`；如需固定版本，可 `--build-arg LLAMA_CPP_RELEASE=b12171`。

> 可选：配置仓库 secret `WEBHOOK_URL`（飞书 / 企微 / 钉钉机器人地址），构建失败时自动推送告警。

---

## 🛠 二次开发 / 本地调试

### 后端

```bash
# 需要本机有 llama-quantize 可执行文件
python3 -m venv .venv && . .venv/bin/activate
pip install -r app/requirements.txt
DATA_DIR=./data python3 -m uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000
```

### 前端（Vite 热更新）

```bash
cd frontend
npm install
npm run dev     # 访问 http://localhost:5173，/api 已代理到后端 8000
```

### 测试

```bash
# 端到端冒烟测试（用假 llama-quantize 二进制验证后端全流程）
.venv/bin/python tests/smoke_test.py
```

---

## 📂 目录结构

```
GGUF-Quantizer/
├── .github/workflows/build-image.yml   # CI：下载官方预编译并发布 GHCR 镜像
├── Dockerfile                          # 三阶段构建（前端 + 下载预编译 + 运行时）
├── docker-compose.yml                  # 本地构建编排
├── frontend/                           # Vue3 + Vite + Tailwind 前端
│   ├── src/
│   │   ├── App.vue
│   │   ├── api.js
│   │   └── components/                 # HealthBadge / UploadZone / QuantForm / JobPanel / AboutModal
│   └── package.json
├── app/                                # FastAPI 后端
│   ├── main.py
│   ├── quantizer.py                    # 后台量化作业管理
│   ├── docker-entrypoint.sh            # 入口：校正卷属主后降权运行
│   └── requirements.txt
├── docs/screenshot.png                 # 界面预览
├── tests/smoke_test.py                 # 端到端冒烟测试
└── README.md
```

---

## 🔒 安全说明

- **upload_id 校验**：`upload_id` 必须是 32 位小写十六进制（`uuid4().hex`），否则 400。
  该值会拼进文件路径，不校验可被构造为 `/tmp/x` 等绝对路径读写任意文件（已修复并有回归测试）。
- **输出文件名**：`output_name` 仅保留 `\w`/`.`/`-`，去除路径分隔符，超长截断到 120 字符。
- **量化类型**：走白名单（`QUANT_TYPES`），不接受任意参数，避免命令行注入。
- **磁盘不足**：上传写入遇到 `ENOSPC` 返回 507 并删除半成品；量化前预检不足直接拒绝。


- 入口脚本以 root 校正挂载卷 `/data` 属主后立即用 `gosu` 降权，**uvicorn 实际以非 root 用户 `quantizer` 运行**（兼容 root 所有的旧卷）
- 上传文件校验 GGUF 魔数，拒绝非 GGUF 文件
- 量化类型白名单校验，输出文件名做安全清洗，命令参数化调用（无 shell 注入）
- 量化结果为纯 CPU 计算，无需 GPU

---

## 📄 许可

本项目基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT License）开发，许可协议为 **MIT**，详见 [LICENSE](LICENSE)。
