# Maya 加载本地 GGUF 模型的代码位置（调研报告）

> 目的：为"让 Maya 支持从远程 HuggingFace 直接加载模型，而不是本地目录"做前期调研。
> 本文只标记**当前代码里模型加载相关的逻辑与文件位置**，不做改动。
> 以下行号基于当前工作区（2026-12-21）。

---

## 0. 总体链路（当前：全部依赖本地文件）

```
maya.py (安装器/启动器)
  │  1. 从 HuggingFace 下载 GGUF 分片到本地模型目录 (curl + sha256 校验)
  │  2. 把本地路径写进 config JSON (args: --model <本地gguf>, --mmproj, ...)
  ▼
serve/server.py (Python 服务)
  │  3. 读取 config，组装引擎参数 engine_args()
  │  4. subprocess.Popen 启动 C++ 引擎进程
  ▼
build/maya-nemochonk 等引擎可执行文件 (C++/CUDA)
  │  5. 解析 --model 参数
  │  6. gguf_model_file::open() 解析分片规则
  │  7. mapped_file: ::open() + mmap() ← 真正"连接本地 GGUF 文件"的底层位置
  │  8. model::load() 按 tensor 名索引 mmap 中的权重 → 拷贝到 GPU
  ▼
推理（权重指针直接指向 mmap 区域 / 已上传显存）
```

**关键结论：引擎底层是 `open() + mmap()`，只接受普通文件路径。**
任何"远程加载"方案（HTTP Range 流式读 / 先下载到本地缓存 / FUSE 挂载）都必须在这条链路上做文章。

---

## 1. Python 侧（maya.py + serve/）

### 1.1 下载：HuggingFace → 本地目录
| 位置 | 作用 |
|---|---|
| `maya.py:132` | `HF = "https://huggingface.co/{repo}/resolve/{revision}/{path}"` — HF 下载 URL 模板 |
| `maya.py:5303` | `hf_token()` — 读取 `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`（gated 仓库用） |
| `maya.py:5335` | `fetch_files()` — 用 curl 并发下载分片到本地目录（断点续传、卡死检测） |
| `maya.py:5565` | `hf_head()` — HEAD 请求读 LFS size/sha256 |
| `maya.py:5624` | `offer_download()` — 下载编排 + sha256 校验（`maya.py:5456 _download_check_and_confirm` 交互确认） |
| `serve/model_pull.py` | Models 页 / `/api/pull` 的下载功能 — 本质是调 `maya.py --setup --download-model` 子进程，**仍然落到本地目录** |

### 1.2 安装器：选本地 GGUF 路径、写 config（以当前在用的 nemochonk 家族为例）
| 位置 | 作用 |
|---|---|
| `maya.py:16450-16502` | nemochonk 安装流程：`--model-dir` 找用户自己的 GGUF（`nemochonk_find_gguf_and_mmproj`，`maya.py:16154`）；否则下载到 `models_root/NemoChonk`；最终 `gguf = shard_dir / m["gguf"]`（**本地路径**） |
| `maya.py:16210-16237` | `nemochonk_platform_args()` — 拼装引擎参数：**`args = ["--serve", "--backend", ..., "--model", str(gguf), ...]`，外加 `--mmproj`**（vision 投影 GGUF，也是本地路径） |
| `maya.py:16257-16307` | `write_config_nemochonk()` — 把 exe、args（含 `--model 本地路径`）、tokenizer/chat_template 本地目录写进 config JSON（如 `maya-nemochonk-maya-l.json`）并生成 `run-*.sh` |
| `maya-nemochonk-maya-l.json` | 本仓库现役 config 实例：`args` 里 `--model /root/private_data/maya/Maya-data/models/.../NemoChonk-...-00001-of-00002.gguf`（split 分片第 1 片） |

其它家族（GLM/qwen4moe/ds4/hy4/ik2…）在 maya.py 中各有平行的安装函数，结构相同，最终都把本地 GGUF/pack 路径写进 `cfg["args"]`（如 `maya.py:14935`、`maya.py:16222`）。

### 1.3 服务端：读 config → 启动引擎进程
| 位置 | 作用 |
|---|---|
| `serve/server.py:9446` | `svc.config_path = a.config` — 从命令行拿 config JSON（`run-*.sh` 传 `--config`） |
| `serve/server.py:2819` | `engine_args(cfg)` — 透传 `cfg["args"]`（含 `--model`），追加 `--gpus`/`--layer-split` 等 |
| `serve/server.py:9288-9295` | `StrataEngine(cfg["exe"], engine_args(cfg), cwd=..., log=..., env=...)` — 启动引擎 |
| `serve/server.py:1338` | **`self.proc = subprocess.Popen([exe, "--serve", *args], ...)` — 引擎进程真正被拉起的地方**，`--model <本地gguf>` 由此传给 C++ |
| `serve/server.py:1327-1328` | `StrataEngine` 记录 `model_path`（取 `--native`/`--pack` 的值；nemochonk 走 args 里的 `--model`） |

---

## 2. C++ 引擎侧（真正"连接本地 GGUF 文件"的地方）

以当前使用的 `maya-nemochonk` 为例（其它引擎 maya-qwen4moe / maya-ds4 / maya-hy4 等结构平行）：

### 2.1 命令行解析
| 位置 | 作用 |
|---|---|
| `src/nemochonk/nc_main.cpp:56-63` | usage：`--model/--gguf/-m <file.gguf>`、`--mtp`、`--mmproj`；分片其余部分"靠第 1 片名字在同一目录找到" |
| `src/nemochonk/nc_main.cpp:213-218` | **解析 `--model` / `--mtp` / `--mmproj` 参数存入 `a.model` / `a.mtp` / `a.mmproj_path`（均为文件路径）** |
| `src/nemochonk/nc_main.cpp:638` | `a.model` 为空即报错 —— 模型必须是一个本地文件 |

### 2.2 GGUF 打开与 mmap（★ 核心）
| 位置 | 作用 |
|---|---|
| `src/nemochonk/nc_main.cpp:671-679` | `nc::gguf_model_file::open(a.model)` 预检 `general.architecture == "nemochonk"` |
| `src/nemochonk/nc_main.cpp:684` | `nc::model::load(a.model, mopt)` — 正式加载 |
| `src/nemochonk/nc_gguf.cpp:704-706` | `gguf_model_file::open(path)` → 进入多分片版本 |
| `src/nemochonk/nc_gguf.cpp:735-900` | `gguf_model_file::open(vector<string>)` — **分片规则**：读 `split.count`/`split.no`，按第 1 片文件名前缀拼出 `-00001-of-000NN.gguf` 其余分片路径，逐片 `parse_file()`（spec 对齐 llama.cpp 的 llama_model_loader） |
| `src/nemochonk/nc_gguf.cpp:502-560` | `parse_file(path)` — 为每个分片构造 `mapped_file` 并解析 header/KV/tensor 目录 |
| `src/nemochonk/nc_gguf.cpp:347-424` | **★ `mapped_file` 构造函数 —— 全项目最底层的"连接本地 GGUF"处：** <br>• POSIX：`nc_gguf.cpp:391` `::open(path, O_RDONLY)` → `fstat` → `nc_gguf.cpp:414` `mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0)` <br>• Windows：`nc_gguf.cpp:360-384` `CreateFileW` → `CreateFileMappingW` → `MapViewOfFile` |
| `src/nemochonk/nc_model.cpp:485-491` | `model::load()`：保存 `file_`（mmap 句柄）与各分片路径 `files_`；**tensor 的 `data` 指针直接指向 mmap 区域**（零拷贝读） |

### 2.3 其它本地 GGUF 依赖点（改远程加载时同样要覆盖）
| 位置 | 作用 |
|---|---|
| `src/nemochonk/nc_model.cpp:394-414` | `open_mtp_file()` — MTP 草稿模型 GGUF（`--mtp`），同样 `gguf_model_file::open()` |
| `src/nemochonk/nc_model.cpp:798-838` | MTP 自动发现：`--mtp` 未给时**在模型文件所在目录**扫 `mtp-*.gguf`（`filesystem::directory_iterator`，纯本地目录操作） |
| `src/nemochonk/nc_mmproj.cpp:41-42` | `mmproj::load(path)` — vision 投影 GGUF（`--mmproj`），`gguf_model_file::open_file()`，同 mmap 机制 |
| `src/nemochonk/nc_gguf.cpp:672-693` | `can_open(path)` — PLE 表分片存在性检查（本地路径） |
| `src/nemochonk/nc_main.cpp:912-914` | tokenizer 直接从 GGUF 的 `tokenizer.ggml.tokens` 数组读（引擎不需要外部 tokenizer 目录）；config 里的 `tokenizer` 目录只给 Python 服务端用（`serve/server.py:9212`、`serve/frontend.py`） |

### 2.4 其它引擎家族的对应实现（平行结构）
| 家族 | 底层 GGUF 读取 |
|---|---|
| qwen4exp（maya / maya-qwen4moe 等 artifact 通道） | `include/maya/artifact/gguf_reader.hpp:333-487` `GgufFile::open()`：同样是 POSIX `open()+mmap()` / Windows `CreateFileMappingA`（源在 `src/artifact/gguf_reader.cpp`，由 `scripts/split_artifact.py` 生成头文件）；架构守卫 `check_architecture()`（hpp:497） |
| GLM/ds4（CUDA 引擎） | `src/ds4/ds4_gguf_cpu.cpp`、`src/core/weights.cpp` 等（同一 mmap 思路） |
| mm3 | `src/mm3/mm3_gguf.cu` / `mm3_gguf_host.hpp` |
| nemochonk CPU 后端 | `src/nemochonk/nc_backend_cpu.cpp`（读 mmap 权重） |

---

## 3. 对"远程 HuggingFace 加载"改造的落点提示（本次不改码）

1. **最底层瓶颈**：`mapped_file`（`src/nemochonk/nc_gguf.cpp:347`）与 `GgufFile`（`include/maya/artifact/gguf_reader.hpp:335`）只接受本地路径并 mmap。远程方案要么：
   - **A. 下载到本地缓存再加载**（改动最小：在 maya.py 安装器层把"HF 直链 → 缓存目录"接进 `--model`，可参考现成的 `fetch_files()`/`offer_download()`，断点续传/sha256 都现成）；要么
   - **B. 流式读**：把 `mapped_file` 抽象成"随机读接口"（pread/HTTP Range），工作量大，涉及 mmap 语义与 GPU 上传路径。
2. **分片发现逻辑**依赖本地文件名约定（`nc_gguf.cpp:815-851` 按第 1 片名拼其余分片；`nc_model.cpp:810` 目录扫描找 `mtp-*.gguf`）——远程方案需要用 HF 仓库文件清单替代目录扫描。
3. **config JSON 是"本地路径"的载体**：`write_config_nemochonk()`（`maya.py:16257`）与 `engine_args()`（`serve/server.py:2819`）是注入新参数（如 `--model hf://repo/file.gguf` 或 `--hf-repo ...`）的天然位置。
4. **启动链**：`serve/server.py:1338` 的 `Popen` 是引擎获得模型路径的唯一入口；Python 侧无需 C++ 改动即可完成"先下载后启动"的方案 A。

---

## 4. 本次调研涉及的关键文件清单

- `maya.py`（安装器/下载器/写 config）
- `serve/server.py`（服务端启动引擎）
- `serve/model_pull.py`（页面/API 触发的下载）
- `maya-nemochonk-maya-l.json`、`run-maya-nemochonk-maya-l.sh`（现役配置与启动脚本实例）
- `src/nemochonk/nc_main.cpp`、`src/nemochonk/nc_gguf.cpp`、`src/nemochonk/nc_model.cpp`、`src/nemochonk/nc_mmproj.cpp`
- `include/maya/artifact/gguf_reader.hpp`、`src/artifact/gguf_reader.cpp`
