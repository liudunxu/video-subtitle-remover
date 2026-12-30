# AGENTS.md

本文件是本仓库开发约束和自动化运维约定的唯一权威入口，适用于整个仓库。`CLAUDE.md` 仅指向本文件，不再复制规则。

用户文档分工：

- `README.md` / `README_en.md`：安装和快速上手。
- `docs/architecture.md`：系统架构、处理分支和源码索引。
- `docs/api.md`：当前 HTTP API 契约。
- `docs/glyph_pipeline.md`：当前 Glyph 算法顺序、限制和审计。
- `docs/vast_ai_gpu_service_runbook_zh.md`：本项目 Vast.ai 操作手册。

修改对应行为时同步更新文档。文档描述当前状态，不堆积按日期排列的变更记录；历史由 Git 保存。

## 1. 开发原则

1. **先确认，再实现**：明确假设和成功标准。存在会改变交付物的歧义时先问，不静默选择。
2. **最小完整修改**：不增加未要求的功能、抽象、配置或兼容层；能改共享根因就不在各调用方复制修复。
3. **保持局部性**：不顺手重构、改名或格式化无关代码。只清理本次改动产生的无用导入、变量和引用。
4. **遵循现有风格**：先读调用方、测试和依赖清单，不假设库可用，不引入不必要依赖。
5. **保护现有契约**：注意输入校验、错误处理、任务状态、文件清理和数据兼容性，不能用“简化”删除安全边界。
6. **验证交付物**：运行覆盖修改的标准测试；接口或视频场景还要做真实端到端检查。未验证的内容明确说明，不把短片结果宣传为普遍质量保证。
7. **清理本次产物**：测试后检查 `git status`，删除本次生成且不需要的日志、缓存和输出；保留用户已有文件。

## 2. 常用命令

```bash
# 标准回归测试，不执行真实模型推理
python -m pytest tests/ -q

# 查看真实 CLI/API 参数
python api.py --help
python backend/main.py --help

# Vast.ai 状态与管理
python scripts/vast_ai_manager.py status
python scripts/vast_ai_manager.py start
python scripts/vast_ai_manager.py stop
python scripts/vast_ai_manager.py logs "${INSTANCE_ID:?请先设置实例 ID}"
```

测试应放在 `tests/test_*.py` 并由 Git 跟踪。不要为忽略规则维护逐文件白名单；不要删除仍覆盖有效行为的测试来“清理”失败。

## 3. 代码地图

| 路径 | 职责 |
|---|---|
| `api.py` | HTTP 契约、参数规范化、同步处理、区域检测、后处理和封装 |
| `async_jobs.py` | 单进程持久异步队列、幂等、容量、恢复和状态文件 |
| `backend/main.py` | CLI 与传统 STTN/LaMa/ProPainter/OpenCV 处理链 |
| `backend/config.py` | 无 GUI 依赖的纯 Python 配置单例 |
| `backend/tools/subtitle_detect.py` | PaddleOCR 参数映射、采样和检测框过滤 |
| `backend/tools/inpaint_tools.py` | 传统矩形掩膜、STTN 输入尺寸和裁剪带工具 |
| `backend/inpaint/sttn_det_inpaint.py` | 掩膜驱动 STTN_DET 裁剪、推理和局部混合 |
| `backend/inpaint/glyph_pipeline.py` | Glyph 总编排、窗口、推理、合成和审计 |
| `backend/inpaint/glyph_*.py` / `backend/tools/glyph_masks.py` | Glyph 各补检、保护和字形提取阶段 |
| `scripts/vast_ai_manager.py` | Vast.ai 实例搜索、创建、验证、记录和销毁 |

## 4. API 与配置不变量

### HTTP 契约

- 所有 JSON 响应通过统一逻辑注入 `ok`。schema 为 `vsr-removal-v1`，在健康、能力、状态、提交和检测响应中提供；不要声称所有错误/进度响应都有。
- 接受并回显 `X-Request-ID`。500 响应不回传 traceback，详细异常只留服务端日志。
- 规范端点以 `docs/api.md` 为准。旧路由保留时必须有 `Deprecation` 和 `Link` 头，并记录使用量。
- 自定义 job ID 与下载路由共用 `[A-Za-z0-9_-]{1,64}`，不允许路径分隔符和点号。
- 同步请求排队在处理锁上，保持现有调用语义；异步接口提供持久状态和幂等，不要把两者混成一种生命周期。

### 参数和选区

- API 默认：`mode=sttn`、矩形 X/Y 外扩 12/16、`sttn_band_margin=80`、关闭修边/残字/复检模糊、空 STTN OCR 返回 422。CLI 默认不同，不要同步成一套默认值。
- `backend.config.config` 是配置单例。`_apply_config_options` 必须对单例调用 `cfg.set(..., save=False)`；但 `sttn_det_inpaint` 的动态 STTN 尺寸/margin 属性从 `backend.config` 模块读取，修改时检查两条路径。
- OCR preset 的 `det_db_thresh` / `det_db_box_thresh` / `det_limit_side_len` 要映射到实际 PaddleOCR 构造参数。构造器不支持时使用模型默认值加预测分数过滤。
- 显式 `sub_area` 默认 margin 0，但仍裁到帧内；完全在帧外返回 400。自动区域检测的 padding 不应用于手动选区。
- 检测驱动 STTN 中 area 是 OCR 接受窗口，矩形外扩才是 mask；`sttn_skip_detection` 和空检测整区兜底中 area 本身就是 mask。
- 自动区域检测失败/为空回退全帧 OCR，与擦除阶段空 OCR 返回 422 是两个阶段。响应 `fallback_triggered` 只标记实际整区重绘兜底。
- Glyph 自动区域扩到全帧宽、保留上下边界；手动区域不自动扩宽。Glyph 默认 `bbox_min_inside_ratio=0.995`，其他路径和独立检测默认 1.0。

### 异步任务与文件

- 接收、排队和运行共同计入 `VSR_ASYNC_MAX_PENDING`。同一 ID 的指纹必须绑定所有请求字段和上传字节；不确定状态不能自动重跑。
- 重启只自动恢复 `queued`；`receiving` 标记中断失败，`running` 变为 `unknown`。状态文件损坏同样进入保守的未知结果。
- 状态写入使用临时文件、原子替换和必要的目录同步；工作目录以 owner lock 防止两个服务误恢复彼此任务。
- 清理必须保护上传、排队、运行、同步处理和已打开的下载。TTL 到期后整个 job 目录被删除，原 ID 不再有幂等记录。
- 下载与状态查询校验 `X-Job-Store-Id`，避免地址复用误认工作目录。
- 日志不得打印用户 URL、token 或敏感请求内容；磁盘低水位事件为 `vsr_disk_low`。

### 输出

- 保持分辨率、源时长、完整音轨和 A/V 起始偏移。AAC 流拷贝，其他音频转 AAC 320k，不使用 `-shortest` 截断。
- 每个实际执行的后处理只编码一次，零改动直接沿用上游文件；音频回灌复制视频流。
- FFmpeg 失败必须使任务失败，不能静默返回无声或缺帧结果。
- Glyph 最终直接以 H.264 CRF 18 / fast 编码，不引入高码率中间文件再编码；输出为 CFR。
- BGR 帧交给 FFmpeg 时保留 `-sws_flags bicubic+accurate_rnd`；默认舍入会让整帧 Y、U、V 平均低约 0.5。

## 5. Glyph 与模型不变量

完整阶段和审计字段见 `docs/glyph_pipeline.md`。修改时必须遵守：

- `mask_strategy=glyph` 是显式选择，profile 仍为 `glyph_v5`；只支持 STTN/ProPainter，默认 rectangle 不变。
- Glyph 固定 432×240、80 帧窗口、20 帧重叠、FP32 ProPainter、内部膨胀 0；不兼容的旧参数返回 400，不能静默忽略。
- 新掩膜只能来自当前帧检测/像素证据及规定的有限邻帧依据。禁止直接复制邻帧框或掩膜、写入样本坐标、跨镜头传播、把整行填成矩形。
- 补检只向最终掩膜 OR 受限像素，除非标题保护明确要求删除误擦；新增结果不得成为其他阶段的 OCR 锚点或继续传播。
- 当前顺序中的关键边界：短字先于窄行；描边行先于双语；淡出后接水平转场；双行背景标题保护在补全后；静止片头保护最后执行，再构建窗口。
- 无候选不增加顺序解码；有候选只读取所需区间。不得缓存整片原分辨率帧，临时磁盘映射必须清理。
- STTN 额外清晰参考帧仅在已有同镜头、同窗口局部 OCR 路径中选择；ProPainter 不使用该参考帧机制。
- ProPainter 非学习像素传播使用 `alpha1=0.01, alpha2=0.1`，学习式特征传播仍为 `0.01/0.5`。拒绝位置留给后续网络，不缩小掩膜，不全局跳过像素传播。
- 没有可编辑字形时复制源文件并报告 `no_editable_glyphs`，不能为了“有输出”而整区重绘。
- 修改 Glyph 编排时同步维护相关 `tests/test_glyph_*.py`、`tests/test_propainter_propagation.py` 和文档。短片 A/B 只能作为该素材的验证结果。

## 6. Vast.ai 实例操作

优先使用 `scripts/vast_ai_manager.py`，不要另写一次性 API 脚本。涉及付费实例时严格遵守标签、数量和价格边界。

### 固定约定

- 标签前缀：`video-subtitle-remover-api-`
- 默认标签：`video-subtitle-remover-api-mvp`
- 服务端口：容器内 `6006`
- 镜像：`liudunxu/video-subtitle-remover:vast-gpu`
- 创建前优先解析当前 linux/amd64 digest，并传 `liudunxu/video-subtitle-remover@sha256:<digest>`。
- Runtime type：`args`；默认磁盘：70GB。
- 最低显存：12000MB；只租单 GPU、至少一个直接端口、磁盘足够的 verified on-demand offer。

必要环境：

```text
-p 6006:6006=1
HOST=0.0.0.0
PORT=6006
VSR_REQUIRE_GPU=1
VSR_API_WORK_DIR=/workspace/video_subtitle_remover_api
XDG_CACHE_HOME=/workspace/.cache
MPLCONFIGDIR=/workspace/.cache/matplotlib
PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
```

### 用户要求“开启 Vast.ai 实例”时

1. 先查询实例；已有匹配前缀且 `actual_status=running` 的实例就复用并报告公网 URL，不重复创建。
2. 否则按 **RTX 3090 Ti → RTX 3090 → RTX 4090** 顺序搜索。当前型号在价格上限内无 offer 才尝试下一个。
3. 默认总价上限 `$0.35/hr`（`--max-price`），`0` 才表示禁用。没有符合上限的 offer 必须失败并报告，不能静默加价。
4. 区域优先级：东南亚 → 东亚 → 其他亚洲 → 美洲。**CN 永不选择**。避免近期 Docker Hub 拉取失败的机器。
5. CPU 优先支持 AVX2/FMA 的现代 x86-64：AMD EPYC/Ryzen、Intel Xeon E5 v4、Xeon W/Gold/Silver/Platinum、较新的 Core i5/i7/i9/Ultra。避免 E5 v2/v3、AMD FX、工程样片、未知裸型号和 `Common KVM processor`。
6. 排名依次为：known-good machine → 区域 → CPU tier → 最低价格 → 更高可靠性 → 更少 CPU 核。价格必须位于可靠性之前。
7. 只创建一个实例，默认使用 `video-subtitle-remover-api-mvp`。轮询到 `actual_status=running` 且 `6006/tcp` 已分配。
8. 验证公网 `GET /health`，并读取日志确认 `GPU runtime check passed`。两项都通过才报告成功。

### 用户要求“关闭 Vast.ai 实例”时

1. 使用 `VAST_API_KEY` 查询当前实例。
2. 删除所有 running/loading/stopped 等状态中标签以 `video-subtitle-remover-api-` 开头的实例，包括已停止实例。
3. 删除前再次核对 ID 和标签；绝不动其他标签的实例。
4. 报告已删除实例 ID，并重新查询确认没有匹配实例残留。

### Known-good 记录

文件：`scripts/vast_known_good.json`。只有 `start` 完成 running、公网 URL、HTTP 200 `/health` 和 GPU 日志检查后才追加；`--no-save-known-good` 可关闭持久化。

每条记录包含 `instance_id`、`machine_id`、`gpu_name`、`cpu_name`、`country_code`、`region`、`image`、`started_at`、`notes`。后续按稳定的 `machine_id` 优先匹配，不使用可能变化的 offer ID 作为长期键。

### 镜像与运行时代码

容器启动时使用 blobless + sparse 浅同步代码到 `/workspace/video-subtitle-remover`，排除 `backend/models`、`backend/ffmpeg`、`design` 和 `test`，模型与 FFmpeg 从镜像 `/app` 软链。同步失败回退镜像内代码。

可选环境：`APP_GIT_REF`（默认 `main`）、`APP_GIT_URL`、`APP_CODE_DIR`、`APP_GIT_TOKEN`（私有仓库）。代码变更通常只需 push + 重启实例；依赖、系统环境和模型权重变更必须重建镜像。用 `/health` 或 `/api/status` 的 `runtime_commit_id`、`runtime_source`、`image_commit_id` 核对实际版本。
