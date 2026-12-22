# Isotome (衡层)

[English](README.md) | [简体中文](README.zh-CN.md)

**无头（Headless）、确定性的 Python 医学影像计算、PACS 与本地 AI 共享内核**

`Apache-2.0` · `Python 3.11–3.14` · `uv workspace` · 零 Qt / FastAPI / UI 依赖

Isotome 是面向医学影像应用单一真值源（Single Source of Truth）的核心计算库，同时支撑原生 Qt 6 桌面工作站 **[VoxPlane](https://github.com/junforge-dev/voxplane)** 与跨平台 C/S 工作站 **[DicomVision](https://github.com/junforge-dev/DicomVisionClient)**（[Server](https://github.com/junforge-dev/DicomVisionServer) · [iOS](https://github.com/junforge-dev/DicomVisionIOS)）。

## 设计原则

- **完全无头与界面无关**：不依赖任何 Qt、FastAPI、Electron 或浏览器运行时；全部影像几何、编解码、PACS 协议与本地 AI 监管逻辑均可直接在 CLI、桌面引擎与 Web 服务中运行。
- **规范的患者空间（LPS）几何**：在 2D、MPR、CPR、VOI 与混合体数据传输中强制执行显式 4x4 LPS 仿射矩阵与 KJI `(slice, row, col)` / IJK `(col, row, slice)` 网格契约。
- **跨语言黄金校验基线**：通过 [`contracts/`](contracts/README.md) 提供版本化 JSON Schema 与精确数值真值基线，保证 Python 后端与 WebGL2 / Metal 客户端渲染口径一致。
- **有界且安全的执行模型**：在重计算前校验压缩包路径安全、条目上限、NRRD 预分配上限（`ExchangeLimits`）、HU/掩膜合法性及受控的本地 AI 子进程生命周期。

## 架构总览

```mermaid
flowchart TB
    A1["VoxPlane (Qt 6 / OpenGL Workstation)"] --> P1["isotome-ai"]
    A1 --> P2["isotome-pacs"]
    A1 --> P3["isotome-core"]
    A2["DicomVisionServer (FastAPI / VTK Backend)"] --> P1
    A2 --> P2
    A2 --> P3
    A3["Custom Python / Research Pipelines"] --> P3
    P1 --> P3
    P2 --> P3
    P3 -. "Verified against" .-> C["contracts/ (slice-v1, volume-v1, geometry_and_quant_v1)"]
```

## 包结构与模块索引

| 子包 | 版本 | 依赖与可选特性 | 核心职责与主要模块 |
| --- | --- | --- | --- |
| [`isotome-core`](packages/isotome-core) | `0.2.1` | 核心：`pydicom`, `highdicom`, `numpy`, `pyjpegls`, `pylibjpeg`, `pylibjpeg-openjpeg`, `python-gdcm`, `py7zr`, `unrar2-cffi`<br>可选：`qa` (`scipy>=1.14`), `vtk` (`vtk>=9.5`) | • **导入与编解码**：`pixel_codecs`, `codec_check`, `dicom_loader`, `dicom_scanner`, `dicom_tag_reader`, `local_import`, `series_import`, `rar_archive`, `enhanced_frames`, `mr_frames`<br>• **几何、重采样与体数据**：`geometry_2d`, `patient_orientation`, `sampling`, `mpr_reslicer`, `mpr_rotation`, `mpr_voi`, `cpr_geometry`, `cpr_reslicer`, `cpr_session`, `volume_manager`, `volume_sampling`, `volume_edit`, `volume_render_data`, `volume_view`<br>• **定量与显示映射**：`ct`, `ct_display`, `mr`, `pet`, `pet_quantification`, `pet_fusion`, `pet_reconstruction`, `pet_timing`, `scalar_display`, `display_mapping`, `color_image`, `color_maps`, `pseudocolor`, `presets/*`<br>• **物理 QA**：`bead_mtf`, `mtf_quality`, `ramp_fwhm`, `water_qa`<br>• **分割、测量与交换导出**：`segmentation_masks`, `segmentation_refine`, `segmentation_import`, `segmentation_display`, `connected_components`, `nrrd_exchange`, `freehand_roi`, `curve_geometry`, `measurement_geometry`, `measurement_format`, `measurement_hit_test`, `sr`, `gsps`, `deidentify`, `dicom_anonymizer`, `confidentiality_profile`, `dicom_results`, `errors`, `messages`, `render_cancellation` |
| [`isotome-pacs`](packages/isotome-pacs) | `0.2.1` | `isotome-core`, `pynetdicom` | • **DICOMweb 与 DIMSE**：`dicomweb`, `dimse_client`, `dimse_receiver`（`C-ECHO`, `C-FIND`, `C-GET`, `C-MOVE`）, `client`, `config`, `importer`, `transport` |
| [`isotome-ai`](packages/isotome-ai) | `0.2.1` | `isotome-core` | • **本地 AI 监管与预处理**：`managed_ai`, `model_download`, `process_supervisor`, `posix_inference_supervisor`, `windows_inference_job`, `windows_slot`, `local_inference_process`, `ai_tasks`, `ct_pixels`, `ct_inference`, `ct_analysis_state`<br>• **任务桥接与组学**：`local_segmentation`, `local_segmentation_environment`, `existing_totalseg`, `totalsegmentator_bridge`, `renal_cysts`, `nodule_detection`, `nodule_detection_bridge`, `ct_radiomics`, `radiomics_bridge` |

## 跨语言契约（`contracts/`）

机器可读的 Schema 与跨端数值校验夹具集中维护于 [`contracts/`](contracts/README.md)：

| 文件 | 用途 |
| --- | --- |
| [`contracts/slice_v1.schema.json`](contracts/slice_v1.schema.json) | 版本化 `slice-v1` 与 `Remote` 切片头契约，覆盖 `planar`（4x4 LPS 仿射）、`curved`（CPR 展开图）与 `unreferenced`（源图像绑定 Stack）三种几何形态，以及 `frameId`、`dataVersion`、`generation` 与 `maskPlane` 绑定。 |
| [`contracts/volume_v1.schema.json`](contracts/volume_v1.schema.json) | 版本化 `volume-v1` 体传输头契约，覆盖 KJI 维度（`shapeKji`、`fullShapeKji`、`lodStrideKji`）、4x4 LPS 仿射（`kjiToPatient`、`patientToKji`）、定标极性（`unit`、`rescaleSlope`、`rescaleIntercept`、`monochrome1`）与 `quantitativeFullResRequired`。 |
| [`contracts/geometry_and_quant_v1.json`](contracts/geometry_and_quant_v1.json) | 黄金数值基线：绝对 LPS 像素中心映射校验（`(col=3, row=2) -> (11.2, 21.8, 30.0) mm`）、KJI/IJK 仿射换算、41 点高斯斜坡线 FWHM 真值基线（`2.83611 mm`）、重复 `SOPInstanceUID` 冲突夹具与 NRRD `ExchangeLimits` 边界定义。 |

## HTJ2K 解码

共享读取器通过现有的 pylibjpeg-openjpeg 插件解码完整 DICOM 帧，支持无损 HTJ2K（`.201`）、无损 RPCL（`.202`）和允许有损压缩的 HTJ2K（`.203`）。参见 [DICOM PS3.5 第 10.18 节](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_10.18.html)。保留源文件与压缩历史，不提供转码或渐进预览，测量使用完整解码帧。

首次 WADO 请求将原有常规格式列在首位，同时接受无损 `.201` 和 `.202`，便于 PACS 直接发送已存储的无损 HTJ2K。仅在 HTTP 406 时限定为这两种无损语法重试一次。两次均核对实例身份，重试还会校验实际传输语法。客户端不会主动请求有损转码。[离线自检](packages/isotome-core/src/isotome_core/codec_check.py)使用 OpenJPH 生成的合成码流。[样本生成器](scripts/generate_htj2k_vectors.py)及其编码依赖无需随查看器安装。

DIMSE C-GET 为经典 CT、MR 分别保留常规传输语法和三种独立的 HTJ2K 协商选项，允许同一序列包含不同压缩方式。经典 PET 在常规选项外增加一组 HTJ2K，每次连接由对端选定其中一种。接收时先写入临时目录，待传输完成再交付。检查、序列或实例身份不符，实例重复、写入失败或传输不完整时，导入失败。

## 从 PACS 查询结果导入

将用户从 `client.studies(...)` 选中的那条检查作为 `selected_study` 传给 [import_series](packages/isotome-pacs/src/isotome_pacs/importer.py)。即使下载另建连接，导入前也会用这条记录核对返回的影像。省略该参数时，只能核对所选序列、实例查询结果和收到的文件。

每项检查分别核对患者编号、本地签发机构及可用的[机构限定信息](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.15.html)。任一侧缺少患者编号时，姓名明确冲突也会中止导入。缺失字段无法证明身份。请在内存中保留选中记录，避免将患者信息写入日志。

## 匿名 DICOM 副本

[`Anonymizer.apply`](packages/isotome-core/src/isotome_core/dicom_anonymizer.py) 会在更改标签前核对未压缩像素布局、RLE 各段、帧索引和 JPEG 系列的附加信息。遇到 `export.pixelLength`、`export.compressedMetadata`、`export.unusedBits` 或 `export.colorProfile` 时，调用方应停止导出并丢弃本批暂存副本。

[ICC 色彩配置 (0028,2000)](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.15.html) 的描述等字段可能包含身份信息，直接移除又可能改变颜色。要保留的内容中只要有非空配置，程序就会停止匿名 DICOM 导出。检查覆盖保留的序列项。随图标一同丢弃的配置不影响导出。

`DicomLoader()` 默认返回源色彩空间的 8 位 RGB(A)，不执行 ICC 转换。需要色彩管理时，传入 `color_renderer=render`。回调接收解码数组和 DICOM 头，返回 8 位 RGB(A)。转换前可用 `color_pixels(pixels, header, output_bits=16)` 保留较高精度。灰度影像不经过此回调。

复制 JPEG 系列影像时，逐帧核对压缩数据和影像头声明的尺寸、分量数和精度。JPEG 2000 与 HTJ2K 还核对各分量的符号。读取单通道压缩影像时，若样本超出声明范围，会在灰度换算前返回 `codec.sampleRange`。

复制未压缩或 RLE 整数影像时，同一实例的未使用位须全为零，有符号影像也可统一使用符号扩展。[DICOM PS3.5 §8.1.1](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/chapter_8.html) 未规定这些位的内容，部分可正常显示的影像也可能被拒绝匿名导出。通过检查后会保留原像素字节。分享前仍需人工核对画面中的文字和人物特征。[测试](tests/test_anonymous_pixel_bounds.py)

## 安装与集成

0.2.1 工作区包括 HTJ2K 解码、全体有效像素参与的 MR 自动调窗和 Stack 灰阶查找表契约。下方安装示例使用已有的 v0.1.0 标签。发布前验证 0.2.1 时，把三个包的 `tag` 同时换成 `rev` 并填写同一份经过验证的 Git 提交。使用 pip 时也将 URL 中的 `v0.1.0` 替换为该提交。

### 通过 `uv` 引用（`pyproject.toml`）

```toml
[project]
dependencies = [
    "isotome-core[qa]",
    "isotome-pacs",
    "isotome-ai",
]

[tool.uv.sources]
isotome-core = { git = "https://github.com/junforge-dev/isotome.git", subdirectory = "packages/isotome-core", tag = "v0.1.0" }
isotome-pacs = { git = "https://github.com/junforge-dev/isotome.git", subdirectory = "packages/isotome-pacs", tag = "v0.1.0" }
isotome-ai = { git = "https://github.com/junforge-dev/isotome.git", subdirectory = "packages/isotome-ai", tag = "v0.1.0" }
```

### 通过 `pip` 安装

```bash
pip install "isotome-core[qa] @ git+https://github.com/junforge-dev/isotome.git@v0.1.0#subdirectory=packages/isotome-core"
```

## 开发与验证

```bash
uv sync
uv run pytest
```

## 适用范围与声明

Isotome 提供面向医学影像软件、定量 QA 工具与科研流水线的底层计算能力，本身并非获批医疗器械或独立临床诊断产品；上层应用须自行承担临床验证、合规审批与人工复核责任。

## 开源许可

基于 Apache License 2.0 协议开源，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
