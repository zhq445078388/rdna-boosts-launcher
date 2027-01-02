# RDNA-Boosts Launcher 中文文档

[English README](../README.md) · [自动化 CLI](CLI-AUTOMATION.md) · [架构说明](ARCHITECTURE.md) · [Windows 编译指南](WINDOWS-BUILD.md) · [贡献指南](../CONTRIBUTING.md)

面向自编译 **RDNA-Boosts**（`stew675/llama-cpp-rdna-boosts`，Windows ROCm/HIP `llama.cpp`）的原生 Windows 桌面启动器（`PySide6-Essentials` Qt 6 + 系统托盘，零 WebUI），底层采用纯 Python 3.11+ 标准库核心后端。

## 3 步快速上手（新手必看）

1. **双击 `start.bat`**：不需要提前安装 Python。第一次启动会自动下载内置的 Python 运行环境和界面组件，需要联网，请稍等几分钟。
2. **跟着「首次设置」向导走**：选择语言与外观 → 准备引擎（推荐「一键准备编译环境并编译」；缺少编译组件时，启动器会自动下载安装到 `<DataDir>\toolchain\`，其中 VS 2022 生成工具需要你点一次管理员确认，完成后自动开始编译）→ 选一个要下载的模型，或添加电脑里已有的模型文件夹。
3. **按首页「上手清单」完成剩下的步骤**：在「运行控制台」点 **新建预设**，跟着 4 步向导选模型、显卡和上下文长度（向导会直接告诉你显存和内存够不够用），然后在预设卡片上点 **启动**。顶部状态变成「已就绪」后，点 **在浏览器中打开聊天** 即可开始对话；也可以点 **复制 API 地址**，填到其他支持「OpenAI 兼容」接口的聊天软件里。

## 常见问题（FAQ）

- **编译引擎需要安装哪些软件？**
  无需提前手动安装。在「自编译中心」点击 **一键准备编译环境并编译**（或在首次设置向导中保持勾选），启动器会自动把 Git（MinGit）、独立 Python 3.11 环境、CMake、Ninja、AMD ROCm（TheRock）SDK（默认 `10.0.0`）和 Visual Studio 2022 生成工具（含 Windows SDK）下载安装到 `<DataDir>\toolchain\`。安装过程中只有 VS 生成工具会弹出一次 Windows 管理员确认框。其中 **ROCm 始终只使用启动器自己安装在 `<DataDir>\toolchain\python` 里的那一套，不会使用系统里已有的 Python ROCm**（Git、VS 生成工具、Windows SDK 等通用工具仍可复用系统已有版本）；开发者如需改用自己安装的 ROCm Python，可在「设置 → 高级 → 使用我自己的 ROCm（开发者选项）」里手动指定（指定后自编译中心的「ROCm 版本管理」将不可用）。留空时，你可以直接在「自编译中心」切换或回退 ROCm 版本（正式版 / 测试版），也可以在「设置 → 高级 → 自定义下载源」填写镜像/内网地址。如需手动安装，可展开「高级：手动安装」或查阅 [WINDOWS-BUILD.md](WINDOWS-BUILD.md)。
- **我已经有编译好的 `llama-server.exe` 了怎么办？**
  在首次设置向导的「准备引擎」一步，或「自编译中心」里，选择 **导入本地已有引擎目录**，指向包含 `llama-server.exe` 的文件夹即可，无需重新编译。
- **我已经有 GGUF 模型文件了怎么办？**
  在向导里勾选「添加本机已有外部模型库」，或在「模型库 → 已安装的模型」中添加外部目录。启动器只读取文件，不会移动、修改或删除原文件。
- **Q4 / Q6 / Q8 这些量化档位怎么选？**
  数字越大越接近原版质量，但占用显存越多。新建预设第 1 步会根据你的显卡标出「速度最快」「需借用内存」，直接选带「推荐」的那一档即可。
- **官方版和无审查版有什么区别？**
  官方版保留原厂的安全限制；无审查版（Heretic / Abliterated 等）是社区移除了拒答策略的版本。两者都会自动附带识图和加速组件。
- **显存不够还能跑吗？**
  MoE 架构的模型可以：放不下的部分会自动放到系统内存里运行，速度会慢一些。新建预设向导会直接告诉你「能完全放进显存」「能运行但会慢一些」还是「显存和内存都不够」。
- **怎么彻底关闭？**
  关闭主窗口默认只是最小化到系统托盘。要彻底退出，请在托盘图标右键菜单里选「退出程序」；如需强制结束残留的推理进程，可运行 `stop.bat`。

## 核心特性

- **自带嵌入式 Python 3.11.9 自动引导**：双击或运行 `start.bat` 会自动在 `<DataDir>\runtime\python\` 下创建隔离的嵌入式 Python 3.11.9 运行时并安装 `PySide6-Essentials`，无需提前安装系统 Python。
- **绿色便携 ZIP 打包**：`scripts/build_portable_release.py` 可将启动器与（可选）已引导的运行时打成便携压缩包，并自动把 `python311._pth` 归一化为相对路径 `..\..\src`。
- **原生 Windows 11 桌面体验**：Qt 6 原生界面，支持深/浅色 DWM 标题栏同步、中英文实时切换，以及完整的 `QSystemTrayIcon` 系统托盘（最小化到托盘、快速启停、显示/隐藏、退出）。
- **预设优先极简首页（`core/presets.py` + `PresetEditorDialog`）**：
  - 打开即「选择预设 → 一键启动」：每张预设卡片仅展示**模型与量化**、**使用显卡**、**并行方案**、**上下文 (KV) × 槽数**，搭配**启动/停止**与**编辑**双按钮（底部为精简实时日志抽屉）。
  - 运行中的预设自动锁定**编辑**按钮；运行中启动其他预设时会弹窗确认是否先停止当前预设再切换。
  - 所有高级 RDNA-Boosts 参数（`-cmoe`、`-lme`、热图、MTP、KV 量化、显存/内存预算条与完整 CLI 预览）均收纳在独立的**编辑预设**弹窗中；首次发现已安装模型时自动生成推荐预设。
- **内置 Windows ROCm/HIP 自编译中心（一键全自动 + 可折叠高级选项）**：
  - 首次引导向导与自编译中心均默认采用**零术语一键自编译**（大白话展示自动识别的显卡与环境状态 + 单一「一键同步源码并编译最新版」主按钮驱动「同步源码 → 应用优化补丁 → 编译引擎 → 打包并启用」4 步流程；向导第 2 步自动检测本机已有模型并避免重复下载）。
  - 全部专家参数（`gfx*` 架构多选、Shape A/B 说明、`GGML_HIP_*` CMake 开关、`wip/` 与本地 `.patch` 补丁、仅同步源码以及 7 行工具链路径表）默认收进**「▶ 高级编译选项」**折叠面板；导入本地已有引擎目录作为次选按钮保留。
  - **零显存 DXGI AMD 显卡自动识别（`hardware/gpu_detect.py`）**：在 `llama-server.exe` 编译前即可自动识别本机 AMD 显卡与 `gfx` 架构（支持 `gfx1201`/`gfx1200`/`gfx1100`/`gfx1101`/`gfx1102`/`gfx1151`/`gfx1150`）并自动预选；Windows 2–3 张混合架构卡（如 R9700 + RX 7800 XT）自动推荐 **Shape A 合并单库**（`-DAMDGPU_TARGETS="gfx1201;gfx1101"`，安全低于 4–5 架构 ~2 GiB 的 TLS 链接上限，并避开 Windows `CXX_IS_HIPCC` 跳过 `ggml-multi-ar.dll` 的限制）。
  - 工具链体检：检测受管 Python ROCm SDK（默认仅使用 `<DataDir>\toolchain\python`，或开发者在设置中指定的 ROCm Python；覆盖 `_rocm_sdk_core`、`_rocm_sdk_devel`、`_rocm_sdk_libraries*`）、CMake、Ninja、Git 以及 Windows Kits 的 `mt.exe` / `rc.exe`。
  - 源码同步与补丁：校验 `release.json` 中的 SHA-256，严格使用 `git am` 按 `00xx` -> `03xx` 顺序打补丁。
  - Shape A（单架构 / Windows 2–3 混合卡合并单库）与 Shape B（4+ 架构分架构库 / 非 Windows 多架构）构建规划、版本化快照管理，以及可选的本地已有 `bin/` 目录即插即用导入。
  - 按优先级与 SHA-256 校验 ROCm 运行时 DLL，并强制检查与打包 `rocblas/library/` 与 `hipblaslt/library/`。
- **精选模型目录与必带 MTP/DFlash2/mmproj 下载器（模型库默认主选）**：
  - 内置 **`Qwen4-35B-A3B`**、**`Qwen3.8-27B`**、**`Qwen3.8-Flash-Next`** 与 **`Muse-Glimmer-1.5-30B`**（稠密 `muse-glimmer`）精选目录，每个系列均提供**官方版（Official）**与**去审核版（Heretic / Abliterated / Uncensored）**切换与量化档位选择。
  - 只要版本（含自定义 Hugging Face 仓库）提供 `mmproj`、`mtp` 或 `dflash2`，**默认必带自动下载**（无跳过开关）。`dflash-*.gguf` 严格识别为 DFlash2（`--spec-type draft-dflash2`），绝不当作 MTP 或主模型，`-LoRA.gguf` 不列入主模型；多档草稿/视觉投影提供下拉框并实时汇总预计总下载体积。
  - 支持输入任意公开 Hugging Face `owner/repo` 在线解析单文件、多分片 `.gguf` 及同级 `mtp` / `dflash2` / `mmproj` 附件。
  - 纯标准库 HTTP `Range` 断点续传下载器（`models/downloader.py`），支持暂停/恢复/取消、`.part` 原子落盘、镜像切换（`https://hf-mirror.com` / `https://huggingface.co`）以及默认关闭的可选代理；下载结果默认落盘 `<DataDir>\models\<subdir>\` 并自动扫描入库。
- **原生支持 RDNA-Boosts 运行时参数**：
  - 动态 MoE 专家缓存（`-cmoe`、不可换出主机内存 `-lme auto|mirror|<GiB>`、`MOE_EXPERT_HEATMAP` 模式开关 + `MOE_EXPERT_HEATMAP_DIR`、`MOE_EXPERT_SEED`）及经典 `-ncmoe`（稠密模型自动隐藏/不发射）。
  - MTP 投机解码（`--spec-type draft-mtp` / `draft-mtp-adaptive` + `-md`）与显式 DFlash2 投机解码（`--spec-type draft-dflash2 -md <路径>`，可选 `--spec-draft-n-max 1..15`，不与 MTP 重复发射，不使用旧 `--draft-max`）。
  - 对角 KV 缓存量化（`-ctk` / `-ctv`）搭配 Flash Attention（`-fa on`）。
  - 多卡切分模式（`-sm layer|tensor`）与按显存加权的张量切分建议。
  - 零显存占用设备枚举（`--list-devices`）与低开销 `D3DKMTQueryStatistics` 监控（独立显存与 WDDM `Non Local Usage` 共享显存，无 PDH 锁竞争）。
- **纯标准库核心**：除 `gui/` 外，所有后端模块（`core/`、`models/`、`hardware/`、`derive/`、`builder/`）仅依赖 Python 3.11+ 标准库。

## 环境要求

- **操作系统**：Windows 11（x64）
- **显卡**：AMD RDNA 3 / RDNA 3.5 / RDNA 4（如 `gfx1100`、`gfx1151`、`gfx1201`，需与自编译目标架构匹配）
- **运行环境**：通过 `start.bat` 启动时无需系统预装 Python
- **自编译工具链（可选）**：Windows Kits（`mt.exe`、`rc.exe`）、CMake、Ninja、Git、Python ROCm SDK wheel，详见 [WINDOWS-BUILD.md](WINDOWS-BUILD.md)

## 快速开始

### 启动桌面客户端

```bat
start.bat
```

需要保留控制台输出以排查启动问题时：

```bat
start.bat --console
```

### 停止受管或残留的 `llama-server.exe`

```bat
stop.bat
```

### 自定义数据目录

嵌入式运行时、配置文件、构建工作区、快照与日志默认保存在 `.local-data/`。可通过命令行参数或环境变量覆盖：

```bat
start.bat --data-dir D:\my-rdna-data
```

```bat
set RDNA_LAUNCHER_DATA_DIR=D:\my-rdna-data
start.bat
```

### 无弹窗自动化测试 CLI（JSON）

完整参数说明、JSON Schema 与 PowerShell A/B 验收脚本示例详见 [CLI-AUTOMATION.md](CLI-AUTOMATION.md)。

```bat
set PYTHONPATH=src
python -m rdna_launcher --selftest --data-dir .local-data
python -m rdna_launcher --check-toolchain --data-dir .local-data
python -m rdna_launcher --info --data-dir .local-data
python -m rdna_launcher --stop-server
```

```powershell
$env:PYTHONPATH = "src"
# 1. 纯 CPU 配置推导（零显存分配）
python -m rdna_launcher auto-fit --model D:\Models\model.gguf --engine-dir D:\Engines\bin --devices 0,1 --ctx 32768 --slots 1 --json

# 2. 分离常驻服务管理（CLI 退出后存活，支持实载 DLL SHA-256 取证）
python -m rdna_launcher server start --data-dir .local-data --engine-dir D:\Engines\bin --model D:\Models\model.gguf --port 8080 --json
python -m rdna_launcher server status --data-dir .local-data --port 8080 --tail 40 --json
python -m rdna_launcher server stop --data-dir .local-data --port 8080 --timeout 10 --json

# 3. 一站式托管/附着冒烟测试（并发 SSE TTFT、输出哈希、0 残留优雅停服）
python -m rdna_launcher smoke --engine-dir D:\Engines\bin --model D:\Models\model.gguf --concurrency 2 --max-tokens 64 --stream --json
python -m rdna_launcher smoke --attach-port 8080 --concurrency 1 --endpoint completion --no-stream --json
```

## 外部模型目录结构说明（次选）

通过启动器下载的模型默认保存在 `<DataDir>\models\` 并自动扫描。若你本机已有 GGUF 模型，可在「模型库 → 已安装模型 & 外部目录（次选）」中零拷贝挂载外部目录（绝不修改或删除原文件）。

支持的目录结构（最多向下扫描 3 层子目录）：

```text
MyModels/
├── Qwen4-35B-A3B-Official/                  # 推荐：每模型一个子目录
│   ├── Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
│   ├── Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
│   ├── Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
│   ├── mtp-Qwen4-35B-A3B-Q8_0.gguf          # 自动配对 MTP 草稿头
│   └── mmproj-Qwen4-35B-A3B-Q8_0.gguf       # 自动配对视觉投影
├── Qwen3.8-27B-Q4_K_M.gguf                  # 也支持平铺 .gguf
└── mmproj-Qwen3.8-27B-BF16.gguf             # 按词干自动匹配
```

## 绿色便携包打包

先用 `--dry-run` 预览打包清单，再生成正式 ZIP：

```bat
python scripts/build_portable_release.py --dry-run
python scripts/build_portable_release.py --runtime-dir .local-data\runtime\python --output dist\rdna-boosts-launcher-portable.zip
```

打包脚本会自动改写 `python*._pth` 中的绝对路径为相对路径 `..\..\src`，并取消注释 `import site`。

## 目录结构

```text
rdna-boosts-launcher/
├── start.bat                    # Windows 启动入口（自动引导 + 拉起 GUI）
├── stop.bat                     # 安全停止受管/残留的 llama-server.exe
├── pyproject.toml               # 包元数据（标准库核心 + 可选 gui 依赖）
├── requirements-gui.txt         # PySide6-Essentials 依赖声明
├── LICENSE                      # MIT 许可证
├── CONTRIBUTING.md              # 贡献指南与代码边界
├── docs/
│   ├── README.zh-CN.md          # 中文文档（本文件）
│   ├── ARCHITECTURE.md          # 模块架构与数据流
│   └── WINDOWS-BUILD.md         # Windows 11 ROCm/HIP 编译指南
├── scripts/
│   ├── bootstrap_runtime.ps1    # 嵌入式 Python 3.11.9 与 PySide6 引导脚本
│   ├── build_portable_release.py# 绿色便携 ZIP 打包脚本
│   └── audit_oss_repo.py        # 纯标准库隐私、规范与导入纯度审计脚本
├── src/rdna_launcher/
│   ├── main.py                  # CLI 入口与 GUI 启动分发
│   ├── paths.py                 # 便携/自定义数据目录解析
│   ├── version.py               # 应用名称、ID 与版本常量
│   ├── core/                    # 设置、进程生命周期、日志诊断
│   ├── models/                  # GGUF v3 解析、精选 HF 目录、断点续传下载器与扫描器
│   ├── hardware/                # 零显存设备枚举、D3DKMT 遥测、PE/ROCm 校验
│   ├── derive/                  # 参数推导、显存预算、预设策略
│   ├── builder/                 # 工具链探测、git-am 补丁、Shape A/B 构建、快照
│   └── gui/                     # PySide6 Qt 6 页面、托盘、主题、中英 i18n、后台线程
└── tests/                       # 单元测试（核心、构建、打包、审计、无头 GUI）
```

## 许可证

MIT — 详见 [LICENSE](../LICENSE)。

## 致谢

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — 上游推理引擎
- [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) — RDNA-Boosts ROCm/HIP 优化与补丁系列
- **AMD ROCm / TheRock** — Windows ROCm/HIP 编译工具链与运行时库
