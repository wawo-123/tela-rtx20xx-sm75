# tela-rtx20xx-sm75 — 全系 RTX 20 系列显卡 (`sm_75`) 满速运行 MiniMax-H3（生图 + 视频 + 立体声音频）

<p align="center">
  <b>🌐 Language: <a href="README.md">English</a> | 简体中文</b>
</p>

<p align="center">
  <b>Bare-metal C++20 / CUDA Turing (<code>sm_75</code>) Port of <a href="https://github.com/sfumato-ai/tela">sfumato-ai/tela</a></b><br>
  让 <b>RTX 2060 6GB / 2060S / 2070 / 2080 / 2080 Ti / Titan RTX / Tesla T4</b> 无需 Python、无需 ComfyUI，本地满速跑 <b>MiniMax-H3</b>！
</p>

<p align="center">
  <a href="https://github.com/wawo-123/tela-rtx20xx-sm75/releases/tag/v0.5.26-rtx20xx-sm75"><b>📦 Windows 免编译绿色版下载 (v0.5.26)</b></a> ·
  <a href="docs/RTX20XX_FIELD_GUIDE_ZH.md"><b>📘 6GB 实战与踩坑指南</b></a> ·
  <a href="#支持的显卡清单-supported-gpus"><b>🖥️ 支持显卡</b></a> ·
  <a href="#实测性能数据-rtx-2060-6gb-最低门槛"><b>⚡ 实测速度</b></a> ·
  <a href="#如何把生图和生视频速度拉到最快终极提速指南"><b>🚀 终极提速指南</b></a> ·
  <a href="#参考与致谢仓库-upstream--credits"><b>🙏 参考仓库</b></a>
</p>

> **上游同步与归属声明（Upstream Attribution）**：本项目已同步至 **[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) `v0.5.26`**，完整包含我们已合入上游的 Turing `sm_75` 算子加速（[PR #343](https://github.com/sfumato-ai/tela/pull/343)）与 Windows 锁页内存 8.5× 提速修复（[Issue #351](https://github.com/sfumato-ai/tela/issues/351) / [PR #357](https://github.com/sfumato-ai/tela/pull/357)），并附带 RTX 20 系列 Windows 免编译预编译包与 6GB 实战避坑指南。完整保留上游原版协议 [LICENSE](LICENSE) 与原版文档 [README_UPSTREAM.md](README_UPSTREAM.md)。

---

## 为什么做这个项目？

原版 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) 是目前运行 MiniMax-H3 速度最快的纯 C++/CUDA 推理引擎，但官方仅面向 **RTX 30 / 40 / 50 系列（`sm_80 / sm_86 / sm_89 / sm_120`）** 编写了依赖硬件 BF16 Tensor Core 与 `cp.async` 指令的底层算子，**RTX 20 系列（Turing `sm_75`）完全无法编译和运行**。

本仓库完成了面向 **Turing `sm_75`（6GB–24GB 显存）** 的全链路移植与低显存/低内存深度加速改造：
1. **全套 `sm_75` CUDA 算子移植**：用 Turing 原生 FP16/INT8 Tensor Core (`mma.sync`) 平替 Ampere+ 专属指令，打通 FlashAttention、Spark 稀疏注意力、W4A8/INT4/INT8/BF16 GEMM、SwiGLU 与 3D 卷积；
2. **根治 20 系“全黑图”溢出 Bug**：在核心矩阵乘算子中加入 **Warp 级按需动态缩放**（仅当隐藏状态幅值超过 `16384` 时触发，常规层零开销），解决后半层 ±20 万数值转 FP16 溢出成 `Inf/NaN` 导致画面全黑的问题；
3. **32GB 内存友好：`text=int4` 零内存 `mmap` 流式读取**：逐层流式打包 32B Qwen3-VL 文本编码器为 14.9 GB `w4g32` 缓存（峰值内存 ~280 MB），推理时直接 `mmap` 流式送显存，**0 GB 额外内存占用**，读盘量砍半（25.3 GB → 14.9 GB）；
4. **跨重启持久化磁盘 Prompt 缓存**：纯文本提示词编码结果自动落盘缓存，换种子抽卡、改分辨率、重启程序均 **< 20 ms 命中**；
5. **6 步视频 LoRA 离线融合实践**：将占 **1.87 GB 显存** 的视频 `branch LoRA` 离线融合进 INT4 单文件，在 6GB 卡上常驻层翻倍（`7/50 → 16/50`），5.2 秒音画视频 DiT 直接提速 **36.2%**！

---

## 支持的显卡清单 (Supported GPUs)

只要是 **带 Tensor Core 的 Turing (`sm_75`) 架构、显存 ≥ 6GB** 均可直接运行，显存越大常驻层越多、速度越快：

| 显卡型号 | 显存 | 是否支持 | DiT 常驻层数与表现说明 |
| :--- | :---: | :---: | :--- |
| **RTX 2060**（桌面版 / 80W 笔记本） | 6 GB | ✅ **已实测通过** | 生图 `20/50` 层常驻 · 融合视频 `16/50` 层常驻 · 原生上限约 `1920×2880` |
| **NVIDIA CMP 40HX**（解锁 Tensor Core / PCIe / ReBAR） | 8 GB | ✅ **社区实测通过** | 由 `@cosmos4343` 在 [Issue #1](https://github.com/wawo-123/tela-rtx20xx-sm75/issues/1) 实测跑通（8GB 显存 + 48GB 内存） |
| **RTX 2060 Super / RTX 2070 / 2070 Super / RTX 2080 / 2080 Super** | 8 GB | ✅ **支持** | 约 `25–30/50` 层常驻，流式拷贝大幅减少 |
| **RTX 2080 Ti / RTX 2060 12GB** | 11–12 GB | ✅ **支持** | 约 `32–36/50` 层常驻，极低 PCIe 传输开销 |
| **Tesla T4 / Quadro RTX 5000 / 6000 / 8000 / Titan RTX** | 16–24 GB | ✅ **支持** | **`50/50` 全层常驻显存**，零流式搬运，性能拉满 |
| **GTX 1650 / 1660 / 1660 Super / 1660 Ti** | 4–6 GB | ❌ **不支持** | 虽同属 `sm_75`，但硬件阉割了 Tensor Core，不支持 `mma.sync` |
| **GTX 10 系列（Pascal `sm_61`）** | — | ❌ **不支持** | 缺少 Tensor Core 与 Turing 指令集 |

> 注：`scripts/rtx2060/` 下的一键脚本已默认设置 `TELA_VRAM_BUDGET=auto`，8GB / 11GB / 12GB / 16GB / 24GB 显卡会自动按实际显存分配最大常驻层数。

### 系统内存要求（基于实测 DiT 常驻 ~10.3–11.9 GB + 零内存 `text=int4` `mmap`）

| 系统内存 | 能否运行 | 实际表现与注意事项 |
| :--- | :---: | :--- |
| **8 GB** | ❌ **不可用** | INT4 DiT 模型本身就要占 **10.3 GB**，超过物理内存总量，极易 OOM 闪退或疯狂读写虚拟内存卡死。 |
| **16 GB** | ⚠️ **勉强可跑** | 系统（~4 GB）+ `tela`（~11.5 GB）几乎顶满 16 GB。必须关闭所有后台程序、开启 `--quant text=int4`（零内存 `mmap`）、在 **SSD 预留 ≥20 GB 虚拟内存**，且视频需使用**离线融合版**（禁挂 `:branch` LoRA）。能出图和短视频，但无法锁页且速度低于 32 GB。 |
| **24 GB** | ✅ **完全可用** | 可完整装下系统 + 11.5 GB DiT 并留有 ~7–8 GB 余量，配合 `text=int4` `mmap` 流式，生图与融合版视频都很稳。 |
| **32 GB** | ✅ **推荐甜点** | 实测主力配置：空闲 ≥20 GB 时生图与融合版 15 秒视频均可解锁全量锁页 DMA 传输，稳定流畅。 |
| **64 GB+** | ✅ **极致满血** | 10 GB DiT + 14.9 GB `text=int4` 可**同时常驻内存免读盘**，全新提示词编码可压至 **~5 秒内**。 |

---

## 实测性能数据（RTX 2060 6GB 最低门槛）

> 测试平台：**80W 移动端 RTX 2060 6GB** + Intel i5-10400 + 双通道 32GB DDR4 + 普通 SATA SSD（540 MB/s）。桌面版 2060 (160W) 及 2070 / 2080 / 2080 Ti / T4 速度会明显更快。

### 1. 文生图与超分（`v0.5.20` – `v0.5.26` 实测，Ostris 2D Image VAE）
| 阶段 / 模式 | 总耗时 | 拆解说明 |
| :--- | :---: | :--- |
| 未优化冷启动（USB 2.0 外置盘 + `text=int8`） | 978 s (~16.3 min) | 加载 317 s + 编码 633 s + DiT/VAE 24 s |
| **常驻服务・1K (`1024×1024`, 6 步, 缓存命中)** | **11.5 s**（**~85× 提速**） | 编码 0.0 s + DiT **8.9 s** + VAE 0.4 s |
| **常驻服务・2K (`2048×1152`, 6 步, 缓存命中)** | **22.4 s** | 编码 0.0 s + DiT **19.4 s** + VAE 3.0 s |
| **常驻服务・2K (`2048×1152`, 6 步, 新提示词)** | **52–57 s** | 编码 ~30 s (SATA SSD) + DiT 19.4 s + VAE 3.0 s |
| CLI 高清晰静图（`1024×1536`, `--steps 12`） | **~1–2 min** | 12 步锐度显著优于默认 6 步蒸馏 |
| CLI 原生 5.5MP（`1920×2880`, `--steps 12`） | **~4–5 min** | 6GB 流式下大图性价比极高 |
| `tela` 原生超分（`seedvr2:x2`，`1920×2880 → 3840×5760`） | **~2.5–3 min** | `--vram-budget 3gb`，`v0.5.26` 同步优化 RelayVSR 内存流式 |

> 💡 更多实战经验（清晰度与人脸像素规则、`refmod` 多图训练、`--steps 12`、SeedVR2 保脸超分、FL2VA 首帧锚定与音轨增益、Windows 脚本避坑）详见 **[6GB 实战与踩坑指南（docs/RTX20XX_FIELD_GUIDE_ZH.md）](docs/RTX20XX_FIELD_GUIDE_ZH.md)**。

### 实测样图展示（均由 RTX 2060 6GB 本地 `tela` 直出）

| 纪实写实（`2048×1152`） | 街拍抓拍（`2048×1152`） | 城市风光（`2048×1152`） |
| :---: | :---: | :---: |
| ![纪实写实](docs/assets/showcase/01_documentary_workers_2k.jpg) | ![摩托车街拍](docs/assets/showcase/02_street_motorcycle_2k.jpg) | ![紫金山俯瞰南京](docs/assets/showcase/03_cityscape_nanjing_2k.jpg) |

| 写实人像（12 步半身） | 同主体二次元 2D 切换 | 自然窗光特写（12 步） |
| :---: | :---: | :---: |
| ![写实人像](docs/assets/showcase/05_portrait_realistic_12step.jpg) | ![二次元动画风](docs/assets/showcase/06_portrait_anime_2d.jpg) | ![自然窗光特写](docs/assets/showcase/07_portrait_closeup_natural.jpg) |

> 📖 以上 7 组样图（含流星雨夜景）的**完整可复用 Prompt、参数配置与 AI Agent 生图自检协议**已整理在 **[实战与踩坑指南 · 第八/九节](docs/RTX20XX_FIELD_GUIDE_ZH.md#八实测样图与可直接抄作业的生图配方给用户与-ai-agent)**，方便你和你的 AI 直接抄作业出好图。

### 2. 音画同步视频（`640×384`，24 fps，124 帧 = 5.2 秒，含 32 kHz 立体声音轨）
| 模式 | DiT 6 步耗时 | VAE 解码 | 5.2s 渲染总计 | 显存常驻层 |
| :--- | :---: | :---: | :---: | :---: |
| 外挂 `branch LoRA`（`pika_h3_flex_fl2va_v1_bf16`） | 146.1 s | 18.3 s | 166.9 s（命中缓存） | `7 / 50`（LoRA 占 1.87 GB） |
| **离线融合 6 步 LoRA（`tela quantize --lora ...:fold`）** | **93.2 s (-36.2%)** | **17.9 s** | **113.9 s（缓存）/ ~142 s（新词）** | **`16 / 50`**（0 LoRA 显存） |

> 3 段 5.2 秒镜头拼接的 **15.5 秒《盗梦空间》风格音画同步短片**，在 80W 2060 6GB 上约 **7.5 分钟** 即可端到端出片。

---

## Windows 免编译快速上手 (Pre-built Release)

无需安装 MSVC / CMake / Ninja，直接下载预编译包即可开跑：

1. 前往 **[GitHub Releases](https://github.com/wawo-123/tela-rtx20xx-sm75/releases/tag/v0.5.26-rtx20xx-sm75)** 下载 `tela-v0.5.26-rtx20xx-sm75-win64-cuda12.8.zip` 并解压。
2. 确认本机环境已备齐：
   - 支持 CUDA 12.x 的 NVIDIA 驱动 + **CUDA 12.x Runtime/Toolkit**（`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` 在 `PATH` 中）；
   - **Visual C++ 2022 Redistributable (x64)**；
   - **`ffmpeg` & `ffprobe`** 在 `PATH` 中（生成视频与合成音轨必需）。
3. 从 HuggingFace 下载所需模型权重放到本地 `TELA_MODELS` 目录（本仓库不含任何模型权重文件）：
   - 生图主模型（`diffusion_models/`）：[`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) → `minimax-h3-image-int4.safetensors`（11.0 GB）
   - 视频底模 + 6 步 LoRA（推荐离线融合，见下文）：[`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) → `minimax_h3_fl2va_pruned_int8_convrot.safetensors`（19.5 GB）+ `loras/pika_h3_flex_fl2va_v1_bf16.safetensors`（1.82 GB）
   - 文本编码器（`text_encoders/`）：`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（25.3 GB，首次跑 `--quant text=int4` 会自动在缓存盘生成 14.9 GB `w4g32` 缓存，此后不再读取原文件）
   - VAE（`vae/`）：`ostris_h3_image_vae_fp16.safetensors`（生图 1.1 GB）、`minimax_h3_video_vae_int8_convrot.safetensors`（视频 2.6 GB）、`minimax_h3_audio_vae_fp32.safetensors`（音频 0.56 GB）
4. 设置环境变量并测试：
   ```bat
   set TELA_MODELS=D:\tela_models
   set TELA_CACHE=C:\tela_cache
   set TELA_OUTPUT_DIR=D:\tela_output
   set TELA_VRAM_BUDGET=auto

   bin\tela.exe doctor
   ```

---

## 如何把生图和生视频速度拉到最快（终极提速指南）

在 20 系显卡（尤其是 6GB/8GB + 32GB 内存机器）上，**卡顿大头往往不在显卡算力，而在硬盘带宽、重复加载与显存浪费**。按实际提速幅度从大到小排列：

### 1. 【提速 5–20×】把 `TELA_CACHE` 和常用 INT4 模型放进 SSD
- 开启 `--quant text=int4` 后，每次输入**全新提示词**都需顺序读取 `TELA_CACHE\text-w4a16\` 里的 **14.9 GB** 缓存：
  - USB 2.0 机械盘（~37 MB/s）→ 编码 **327 秒**
  - USB 3.1 + UASP 机械盘（~190 MB/s）→ 编码 **76 秒**
  - SATA SSD（~540 MB/s）→ 编码 **28 秒**
  - **NVMe PCIe 3.0/4.0 SSD（3,200+ MB/s）** → 编码仅 **~5–6 秒**（新提示词出图冲进 **16–18 秒**！）
- **建议**：在 SSD 上预留约 40 GB 存放 `TELA_CACHE`（15 GB）+ 常用生图/视频 INT4 模型（各 11 GB）+ VAE（4 GB）；外接硬盘务必确认工作在 **USB 3.x + UASP** 模式，切忌插到 USB 2.0 线/口上。

### 2. 【抽卡 12 秒/张】使用常驻服务 `tela serve` + 磁盘 Prompt 缓存
- 用 `scripts\rtx2060\tela_serve_image.bat` 启动常驻 OpenAI 兼容服务（`http://127.0.0.1:8080/v1/images/generations`），DiT 常驻内存 **0 秒重加载**；
- 同一个提示词换 `--seed` 抽卡或改分辨率时直接命中磁盘 Prompt 缓存（耗时 `< 0.02 s`），**1024×1024 出图仅 12 秒**。

### 3. 【读盘减半 + 0 额外内存】必开 `--quant text=int4`
- 相比默认 `text=int8`（25.3 GB），本版改造的 `text=int4` 零内存 `mmap` 流式读取仅读 14.9 GB、不占主机内存，编码快近一倍且肉眼画质基本一致。

### 4. 【视频提速 36%】离线融合 6 步视频 LoRA，彻底干掉 `branch LoRA`
- 运行时挂 `:branch` LoRA 会白白吃掉 **1.87 GB 显存**。用 INT8 剪枝底模执行一次离线融合（2060 仅需 **4.6 分钟**，融合完可删除 19.5 GB 底模）：
  ```bat
  tela quantize ^
    --in minimax_h3_fl2va_pruned_int8_convrot.safetensors ^
    --lora pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:fold ^
    --format int4 ^
    -o minimax-h3-fl2va-pika6step-int4.safetensors
  ```
- 之后使用 `--lora none --spark off --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`，直接还回 1.9 GB 显存，视频 DiT 从 146 秒降到 **93 秒**！（注：Turing `sm_75` 共享内存上限为 64 KB，不支持 `--spark on`，保持 `--spark off` 即可；传 `--checkpoint` 时需显式指定 `--sampler lcm`。）

### 5. 【消除 PCIe 降速】跑视频前留足 ≥20 GB 空闲内存 & 清理桌面显存
- 32 GB 内存机器跑视频前关掉浏览器/微信等占内存大户，保证空闲内存 ≥20 GB，可消除 `[tela:perf:warn] heap_host_pageable(x1: low_host_ram)` 警告，解锁全量锁页 DMA 传输；
- 关掉后台应用的“硬件加速”可省出 500–800 MB 显存，6GB 卡每省 200 MB 就能多常驻 1 层 DiT。
- 若内存升级到 **64 GB**，DiT + `text=int4` 可全驻内存，彻底告别编码读盘。

### 6. 【再榨 +10%–15%】驱动、电源、Defender 与 80W 2060 显存带宽优化
- **NVIDIA 控制面板 → 管理 3D 设置**：
  - `电源管理模式` → **最高性能优先**
  - `CUDA - 系统内存回退策略` → **首选无系统内存回退**
  - `CUDA - 强制 P2 状态` → **关闭**（避免 CUDA 负载下显存自动降频）
- **Windows 系统**：激活 **高性能 / 卓越性能** 电源方案，关闭 **PCIe ASPM** 与 **USB 选择性暂停**，把模型目录和 `TELA_CACHE` 加入 **Windows Defender 排除项**；
- **80W 移动端 RTX 2060**：出厂显存常被锁在 `5501 MHz`（桌面版 `7000 MHz`），可用 MSI Afterburner 或 NVAPI 安全拉升显存 **`+500 ~ +700 MHz`**（`5501 → 6101 MHz`），几乎不增功耗即可提升带宽受限的 W4A8 推理速度。

### 7. 【视频工作流技巧】先草稿后高清 + `--shots` 多镜头分镜
- 调试提示词和动作先用 `--size 512x320`（快 ~35%），锁定满意种子后切 `640×384`（大显存 20 系卡可更高）出终版，命中提示词缓存 0 秒重编码；
- 长视频（如 15 秒短片）用 `--shots @storyboard.json` 多镜头拼接（合法帧数满足 `17k + 5`，如 `39 / 56 / 73 / 90 / 124` 帧，24 fps）。

---

## 本仓库核心改动与技术原理

按上游 [LICENSE](LICENSE) 第 4(b) 条要求，相对 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) `v0.4.27` 的全部代码修改清单如下：

- **Turing `sm_75` 构建与内核移植**：`native/CMakeLists.txt`、`native/src/gpu/profile.cpp`、`native/src/kernels/attn/common/ptx.cuh`、`native/src/kernels/attn/spark/{exact.cu,layout.cuh,reblock.cu}`、`native/src/kernels/common/l2.cuh`、`native/src/kernels/conv/convolve.cu`、`native/src/kernels/linear/{blas.h,blas.cpp,blas_sm75.cu,int4_common.cuh,int4_gemm.cu,int4_swiglu.cu,int8.cu,w4a8_swiglu.cu}`、`native/src/nn/mlp.cpp`
- **Warp 级动态防溢出缩放（修复 20 系全黑图）**：`ptx.cuh`、`int4_common.cuh`、`blas_sm75.cu`
- **`text=int4` 逐层流式打包与零内存 `mmap` 流式读取**：`native/src/models/qwen3vl/{qwen3vl.h,qwen3vl.cpp,qwen3vl_weights.cpp}`
- **磁盘持久化 Prompt Embedding 缓存**：`native/src/engine/codecs.cpp`
- **Windows 通用一键启动脚本**：`scripts/rtx2060/`

### 从源码自行编译（Windows + CUDA 12.x + MSVC + Ninja）
```bat
cmake -S native -B build_sm75 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_sm75 --parallel
cmake --install build_sm75 --prefix dist
```

---

## 已知限制 (Known Limitations)

- **硬件不支持 FP8 / NVFP4**：Turing（`sm_75`）架构没有 RTX 40 系的 FP8 和 RTX 50 系的 NVFP4 硬件指令，因此 DiT 推理固定使用 `dit=w4a8`（INT4 权重 + INT8 激活）。
- **必须具备硬件 Tensor Core**：GTX 1650 / 1660 / 1660S / 1660 Ti 及 GTX 10 系列因无 Tensor Core，无法运行本仓库的 `sm_75` `mma.sync` 内核。
- **32 GB 内存下全新提示词受限于硬盘读速**：为避免与 10 GB DiT 抢内存，`text=int4` 通过 `mmap` 流式读取 14.9 GB，因此首次新提示词编码受限于存储顺序读速（SATA SSD 约 28 s，NVMe SSD 约 5–6 s；若升级至 64 GB 内存可常驻内存免读盘）。
- **免编译包运行库依赖**：Windows 预编译包基于 CUDA 12.8 + MSVC 构建，运行需本机 `PATH` 中包含 CUDA 12.x 运行库 DLL、Visual C++ 2022 运行库及 `ffmpeg`/`ffprobe`。
- **多人远景小人脸细节**：受限于 16× 空间下采样，在 `1024×1024` 远景多人合照中单张人脸占像素过少可能发糊，建议使用中近景构图或 `1280×960` / `1344×896` 分辨率。

---

## 参考与致谢仓库 (Upstream & Credits)

本项目所有底层框架、模型与量化生态均归功于以下上游开源社区与团队：

- **移植与性能优化工具声明**：本仓库对 `tela` 的 Turing (`sm_75`) 架构移植、全黑图动态缩放修复、`text=int4` 零内存流式读取、磁盘 Prompt 缓存及全链路性能优化，均使用 **Antigravity 平台的 Neon** 完成。
- **上游推理引擎（Core Upstream Engine）**：[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)（已同步至 `v0.5.26`）—— 原始纯 C++20/CUDA MiniMax-H3 引擎与文档（完整原版说明见 [README_UPSTREAM.md](README_UPSTREAM.md)）
- **基础大模型（Base Model）**：[`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- **INT4 量化模型权重**：[`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)
- **INT8 底模、Ostris 2D Image VAE、Pika Flex 6 步加速 LoRA 与 Qwen3-VL 编码器**：[`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) · [`Comfy-Org/MiniMax-H3-Image`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)

### 许可协议 (License)
本仓库代码遵循上游 **[Sfumato Source-Available Community License v1.0](LICENSE)**（个人、爱好者、学术研究及符合营收/融资门槛的机构可免费使用、修改与分发；超门槛商业使用需联系上游获取商业授权）。所有第三方预训练权重均适用其各自原始协议。
