/*
 * 模型坞 ModelDock — 模型社区可见性策略（黑名单）
 *
 * 当前社区目录中除 MiniCPM5-1B、MiniCPM5-2B、MiniCPM-V-4.7-1B 外全部隐藏；
 * 后续上架的新模型（不在本名单中）默认显示。因此使用“黑名单 + 默认可见”，而不是白名单。
 *
 * 规则：
 *   - 按 id 与 enName 双键精确匹配；命中任一即隐藏；
 *   - 黑名单仅作用于“模型社区”目录，不影响已安装模型与本地发现的模型；
 *   - 更新检查只针对当前可见模型；
 *   - 名单变更需同步更新 scripts/fixtures/community-20261217.json 与对应单测快照。
 *
 * 数据来源：POST https://matrix.openharmony.cn/api/model_base/model/list （2026-12-17 拉取）
 * 快照校验：scripts/test-model-policy.mjs（H0-01/02）
 */

import type { MarketModelItem, ModelFileItem } from './Types';

export interface BlacklistItem {
  id: string;
  enName: string;
  name: string;
}

export interface SortableFile {
  file: ModelFileItem;
  idx: number;
  info: PackageInfo;
}

export interface PackageInfo {
  valid: boolean;
  /** 版本变体（如 dspark / ar），小写；无则为空串 */
  variant: string;
  /** 变体展示名（DSpark / AR 等） */
  variantLabel: string;
  /** 机器代号（K0100 / K0200），来自文件名中的 K 段；不是版本号/构建号 */
  machineCode: string;
  /** YYYYMMDD */
  date: string;
  dateText: string;
  /** 展示用版本标签，如 DSpark · K0200 · 2026-12-16；无效时回退文件名去扩展名 */
  display: string;
}

/**
 * 种子黑名单：2026-12-17 社区目录 57 个模型 − MiniCPM5-1B / MiniCPM5-2B / MiniCPM-V-4.7-1B = 54 个。
 * 顺序与社区目录一致。
 */
export const BLACKLISTED_MODELS: BlacklistItem[] = [
  { id: '68d20e78d09b3d3a02b222c8', enName: "DeepSeek-R1-Distill-Qwen-7B", name: "DeepSeek-R1-Distill-Qwen-7B" },
  { id: '68d1fdfd4499b9672bd1677b', enName: "Qwen3-8B", name: "Qwen3-8B" },
  { id: '68c78272d09b3d3a02b222c3', enName: "Qwen25-7B-Instruct", name: "Qwen25-7B-Instruct" },
  { id: '6858addab02eb91adac50e94', enName: "DeepSeek-R1-Distill-Llama-8B", name: "DeepSeek-R1-Distill-Llama-8B" },
  { id: '69fc01ccb960e4437b291e9d', enName: "openPangu-Ultra-MoE-718B-V1.1-Int8", name: "开源盘古Ultra-MoE-718B-V1.1-Int8" },
  { id: '69fc2ee7b960e4437b291eac', enName: "openPangu-Ultra-MoE-718B", name: "openPangu-Ultra-MoE-718B" },
  { id: '6ab2470d4c68e63de5493eeb', enName: "Qwen3.5-9B", name: "Qwen3.5-9B" },
  { id: '68c7e1c1d09b3d3a02b222c6', enName: "bge-m3", name: "bge-m3" },
  { id: '68ecc9b3d00aa72153ef7e6f', enName: "DeepSeek-R1-Distill-Qwen-1.5B", name: "DeepSeek-R1-Distill-Qwen-1.5B" },
  { id: '68d1ed564499b9672bd16779', enName: "Qwen3-4B", name: "Qwen3-4B" },
  { id: '68d21fbb4499b9672bd1677e', enName: "Qwen3-1.7B", name: "Qwen3-1.7B" },
  { id: '68f6f2925a34806f0db29f80', enName: "Qwen2.5-Coder-7B-Instruct", name: "Qwen2.5-Coder-7B-Instruct" },
  { id: '69fc035024fc3a7913352617', enName: "openPangu-VL-7B", name: "openPangu-VL-7B" },
  { id: '69fc0ca624fc3a791335261d', enName: "openPangu-Ultra-MoE-718B-V1.1", name: "开源盘古 Ultra-MoE-718B-V1.1" },
  { id: '69fefe60b960e4437b291ec4', enName: "Qwen3.6-35B-A3B", name: "Qwen3.6-35B-A3B" },
  { id: '68c28a45d09b3d3a02b222bb', enName: "t5_small", name: "t5_small" },
  { id: '69fc315fb960e4437b291eb2', enName: "openPangu-R-72B-2512", name: "openPangu-R-72B-2512" },
  { id: '69fef9e2b960e4437b291ec1', enName: "Qwen3.6-27B", name: "Qwen3.6-27B" },
  { id: '68c2b47d4499b9672bd16776', enName: "dots.ocr", name: "dots.ocr" },
  { id: '69fc0d2724fc3a7913352620', enName: "openpangu-embedded-7b-model", name: "开源盘古 Embedded-7B" },
  { id: '69fc2c3424fc3a7913352623', enName: "openPangu-R-72B-2512-Int8", name: "openPangu-R-72B-2512-Int8" },
  { id: '69fc0441b960e4437b291ea0', enName: "openpangu-ultra-moe-718b-model", name: "openpangu-ultra-moe-718b-model" },
  { id: '6a0130d924fc3a7913352638', enName: "QwQ-32B", name: "QwQ-32B" },
  { id: '6a013b0724fc3a7913352641', enName: "QwQ-32B-Preview", name: "QwQ-32B-Preview" },
  { id: '68c26a754499b9672bd16772', enName: "Wan2.2-T2V-A14B", name: "通义万相2.2-文生视频-A14B" },
  { id: '69fc2da4b960e4437b291ea9', enName: "openPangu-Embedded-1B-V1.1", name: "开源盘古 Embedded-1B-V1.1" },
  { id: '68c012c191ffd96fa11c32fc', enName: "nlp_seqgpt-560m", name: "SeqGPT文本理解-中英文-开放域-560m" },
  { id: '69fc0848b960e4437b291ea3', enName: "openPangu-R-7B-Diffusion", name: "开源盘古-R-7B-Diffusion" },
  { id: '69fc05c224fc3a791335261a', enName: "openPangu-Embedded-7B-DeepDiver", name: "openPangu-Embedded-7B-DeepDiver" },
  { id: '69fc3200b960e4437b291eb5', enName: "openPangu-7B-Diffusion-Base", name: "开源盘古-7B-Diffusion-Base" },
  { id: '69ff02fbb960e4437b291eca', enName: "Qwen3.6-27B-Heretic-Uncensored-FINETUNE-NEO-CODE-Di-IMatrix-MAX-GGUF", name: "Qwen3.6-27B-Heretic-Uncensored-FINETUNE-NEO-CODE-Di-IMatrix-MAX-GGUF" },
  { id: '6a015843b960e4437b291ed9', enName: "Qwen-Image-Edit-2511-Multiple-Angles-LoRA", name: "Qwen-Image-Edit-2511-Multiple-Angles-LoRA" },
  { id: '69fc0de7b960e4437b291ea6', enName: "openpangu-embedded-1b-model", name: "开源盘古 Embedded-1B" },
  { id: '69fc2f5224fc3a7913352626', enName: "openPangu-R-7B-2512", name: "openPangu-R-7B-2512" },
  { id: '6a013bbab960e4437b291ed3', enName: "Qwen2.5-Omni-7B", name: "Qwen2.5-Omni-7B" },
  { id: '69feff9fb960e4437b291ec7', enName: "Qwen3.6-27B-GGUF", name: "Qwen3.6-27B-GGUF" },
  { id: '6a013d42b960e4437b291ed6', enName: "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive", name: "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive" },
  { id: '6a012f3824fc3a7913352635', enName: "Qwen-Fixed-Chat-Templates", name: "Qwen-Fixed-Chat-Templates" },
  { id: '69fc30e924fc3a7913352629', enName: "openPangu-7B-Diffusion-DeepDiver", name: "开源盘古openPangu-7B-Diffusion-DeepDiver" },
  { id: '68bff24025d06e033ec34e1d', enName: "ChatGLM3-6B", name: "ChatGLM3-6B" },
  { id: '68c23ffed09b3d3a02b222b2', enName: "Qwen-Image", name: "Qwen-Image" },
  { id: '69fc3007b960e4437b291eaf', enName: "openPangu-Embedded-7B-V1.1", name: "开源盘古 Embedded-7B-V1.1" },
  { id: '69ff03f4b960e4437b291ecd', enName: "Qwopus3.6-35B-A3B-v1-GGUF", name: "Qwopus3.6-35B-A3B-v1-GGUF" },
  { id: '68c0072725d06e033ec34e21', enName: "Speech_Paraformer_ASR_6K", name: "Paraformer语音识别-中文-通用-16k-离线-large-长音频版" },
  { id: '6a01426224fc3a7913352647', enName: "Qwen3-TTS-12Hz-1.7B-CustomVoice", name: "Qwen3-TTS-12Hz-1.7B-CustomVoice" },
  { id: '69b22d8540e5da55ff374cb0', enName: "1234", name: "1234" },
  { id: '68c28435d09b3d3a02b222b5', enName: "ocr_small", name: "验证码识别小模型" },
  { id: '69aa2dd740e5da55ff374cae', enName: "test", name: "test2" },
  { id: '68b69d27e23f307d7de104e6', enName: "test0902", name: "test0902" },
  { id: '68b69c28e23f307d7de104e5', enName: "test1", name: "test1" },
  { id: '6ab23cd04c68e63de5493eea', enName: "Qwen3.5-4B", name: "Qwen3.5-4B" },
  { id: '6afdbc4f4c68e63de5493ef5', enName: "gemma-4-E2B-it-w4a8-KirinX90", name: "gemma-4-E2B-it 端侧量化模型（KirinX90 / W4A8）" },
  { id: '6af1ab1345abef7b957047fb', enName: "MMS_Model_Repository", name: "模型管理服务模型云端代码仓" },
  { id: '6b1f6d5a4c68e63de5493ef9', enName: "ux-models", name: "ux检测端侧模型库" }
];

/** 是否命中黑名单（id 或 enName 任一精确命中） */
function blocked(id: string, enName: string): boolean {
  for (const item of BLACKLISTED_MODELS) {
    if (item.id === id || item.enName === enName) {
      return true;
    }
  }
  return false;
}

/** 社区模型是否允许展示（黑名单之外一律允许，包含未来新上架模型） */
export function isModelAllowed(item: MarketModelItem): boolean {
  return !blocked(item.id, item.enName);
}

/** 按 id/enName 显式判定是否在黑名单（供测试与策略说明使用） */
export function isModelBlacklisted(id: string, enName: string): boolean {
  return blocked(id, enName);
}

/** 无模型时选择 Hero 待运行模型所需的最小信息（source 使用 ModelSource 的字符串值） */
export interface ReadyCandidate {
  id: string;
  source: string;
}

/**
 * 无运行中模型时挑选 Hero 推荐的模型：
 *   1. 优先最近一次成功加载的模型（停止模型后仍保留，避免推荐一个没验证过的新模型）；
 *   2. 其次本地发现的模型；
 *   3. 再按调用方传入顺序（当前按新安装优先）；
 *   4. 最近加载失败或 failedIds 中的模型全部降低优先级，但若它们（或唯一候选）仍无可选时仍会选中，
 *      避免 Hero 无故空白。
 * activeId 为当前运行中模型，若恰好有值则先排除；没有候选时返回空串。
 */
export function pickReadyModelId(entries: ReadyCandidate[], activeId: string, preferredId: string,
  failedId: string, failedIds: string[] = []): string {
  const failed: string[] = failedIds.slice();
  if (failedId.length > 0 && failed.indexOf(failedId) < 0) {
    failed.push(failedId);
  }
  const others: ReadyCandidate[] = entries.filter((entry: ReadyCandidate) => entry.id !== activeId);
  if (others.length === 0) {
    return '';
  }
  const viable: ReadyCandidate[] = failed.length > 0
    ? others.filter((entry: ReadyCandidate) => failed.indexOf(entry.id) < 0) : others;
  const pool: ReadyCandidate[] = viable.length > 0 ? viable : others;
  if (preferredId.length > 0) {
    for (const entry of pool) {
      if (entry.id === preferredId) {
        return entry.id;
      }
    }
  }
  for (const entry of pool) {
    if (entry.source === 'local') {
      return entry.id;
    }
  }
  return pool[0].id;
}

/**
 * 多模型：在已加载模型 id 列表中选出默认模型。
 *   - preferredId 仍在已加载列表中 → 保留（用户明确指定的默认模型稳定不变）；
 *   - 否则取已加载列表的第一个（调用方通常按装载顺序传入）；
 *   - 没有已加载模型 → 空串。
 */
export function pickDefaultModelId(loadedIds: string[], preferredId: string): string {
  if (loadedIds.length === 0) {
    return '';
  }
  if (preferredId.length > 0 && loadedIds.indexOf(preferredId) >= 0) {
    return preferredId;
  }
  return loadedIds[0];
}

/**
 * 多模型：把已加载模型 id 排成「默认模型在前，其余保持原顺序」，
 * 用于 /v1/models、WorkBuddy 条目、接入页与默认模型回退保持稳定展示。
 */
export function orderLoadedIds(loadedIds: string[], defaultId: string): string[] {
  const out: string[] = [];
  if (defaultId.length > 0 && loadedIds.indexOf(defaultId) >= 0) {
    out.push(defaultId);
  }
  for (const id of loadedIds) {
    if (id !== defaultId) {
      out.push(id);
    }
  }
  return out;
}

/** 仅可安装的 zip（有下载地址且大小已知）才展示/可下载 */
export function isInstallableFile(file: ModelFileItem): boolean {
  if (file.name.toLowerCase().endsWith('.zip') === false) {
    return false;
  }
  if (file.downloadUrl === undefined || file.downloadUrl.length === 0) {
    return false;
  }
  return file.size > 0;
}

/** 过滤出可安装文件（保持原顺序） */
export function installableFiles(files: ModelFileItem[]): ModelFileItem[] {
  const out: ModelFileItem[] = [];
  for (const file of files) {
    if (isInstallableFile(file)) {
      out.push(file);
    }
  }
  return out;
}

/** 去 .zip 后缀（不区分大小写） */
export function stripZipSuffix(name: string): string {
  if (name.toLowerCase().endsWith('.zip')) {
    return name.substring(0, name.length - 4);
  }
  return name;
}

function variantText(rawVariant: string): string {
  const lower: string = rawVariant.toLowerCase();
  if (lower === 'dspark') {
    return 'DSpark';
  }
  if (lower === 'ar') {
    return 'AR';
  }
  if (lower === 'omc') {
    return 'OMC';
  }
  if (lower === '') {
    return '';
  }
  return lower.substring(0, 1).toUpperCase() + lower.substring(1);
}

/**
 * 解析社区包文件名：<base>[-<variant>]-K<machine>-<YYYYMMDD>.zip
 * 例：MiniCPM5-1B-dspark-K0200-20261216.zip -> variant=dspark, machineCode=K0200, date=20261216
 * K 段表示机器类别（K0100/K0200），不是构建号；跨机器版本不能互相比较新旧。
 */
export function parsePackageInfo(fileName: string): PackageInfo {
  const base: string = stripZipSuffix(fileName);
  const match: RegExpMatchArray | null = base.match(/^(.*?)(?:-([A-Za-z][A-Za-z0-9_]*))?-[Kk](\d{3,4})-(\d{8})$/);
  if (match === null) {
    return {
      valid: false,
      variant: '',
      variantLabel: '',
      machineCode: '',
      date: '',
      dateText: '',
      display: base
    };
  }
  const variant: string = (match[2] !== undefined ? match[2] : '').toLowerCase();
  const machineCode: string = `K${match[3]}`;
  const date: string = match[4];
  const dateText: string = `${date.substring(0, 4)}-${date.substring(4, 6)}-${date.substring(6, 8)}`;
  const variantLabel: string = variantText(variant);
  const parts: string[] = [];
  if (variantLabel.length > 0) {
    parts.push(variantLabel);
  }
  parts.push(machineCode);
  parts.push(dateText);
  return {
    valid: true,
    variant: variant,
    variantLabel: variantLabel,
    machineCode: machineCode,
    date: date,
    dateText: dateText,
    display: parts.join(' · ')
  };
}

/**
 * 只保留当前机器的可安装包。
 * machineCode 为空（设备代号读取失败）时保留全部可安装包，维持原有兼容行为。
 */
export function filesForMachine(files: ModelFileItem[], machineCode: string): ModelFileItem[] {
  const wanted: string = machineCode.trim().toUpperCase();
  if (wanted.length === 0) {
    return installableFiles(files);
  }
  const out: ModelFileItem[] = [];
  for (const file of installableFiles(files)) {
    const info: PackageInfo = parsePackageInfo(file.name);
    if (info.valid && info.machineCode === wanted) {
      out.push(file);
    }
  }
  return out;
}

/** 两个版本文件名是否属于同一个 K 机器代号（用于阻止跨机器更新提示） */
export function isSameMachineVersion(versionA: string, versionB: string): boolean {
  const machineA: string = parsePackageInfo(versionA).machineCode;
  return machineA.length > 0 && machineA === parsePackageInfo(versionB).machineCode;
}

/**
 * 过滤并按“最新优先”排序：
 *   合法版本（日期降序）在前；非法命名保留原顺序排在最后。
 * K 机器代号不是版本排序因子；选最新前应先按 filesForMachine 过滤。
 */
export function sortedInstallableFiles(files: ModelFileItem[]): ModelFileItem[] {
  const valid: ModelFileItem[] = [];
  const invalid: ModelFileItem[] = [];
  for (const file of installableFiles(files)) {
    if (parsePackageInfo(file.name).valid) {
      valid.push(file);
    } else {
      invalid.push(file);
    }
  }
  const indexed: SortableFile[] = [];
  for (let i = 0; i < valid.length; i++) {
    indexed.push({ file: valid[i], idx: i, info: parsePackageInfo(valid[i].name) });
  }
  indexed.sort((a, b) => {
    if (a.info.date !== b.info.date) {
      return a.info.date < b.info.date ? 1 : -1;
    }
    return a.idx - b.idx;
  });
  const out: ModelFileItem[] = [];
  for (const item of indexed) {
    out.push(item.file);
  }
  for (const file of invalid) {
    out.push(file);
  }
  return out;
}

/** 最新可安装版本；没有则返回 null */
export function pickLatestFile(files: ModelFileItem[]): ModelFileItem | null {
  const sorted: ModelFileItem[] = sortedInstallableFiles(files);
  return sorted.length > 0 ? sorted[0] : null;
}

/** 版本展示标签（文件名 → 可读标签） */
export function versionLabel(fileName: string): string {
  return parsePackageInfo(fileName).display;
}
