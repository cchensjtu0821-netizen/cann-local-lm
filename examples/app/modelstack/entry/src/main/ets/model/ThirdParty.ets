/*
 * 模型坞 ModelDock — 三方应用接入（首期：WorkBuddy）
 *
 * WorkBuddy（bundleName com.tencent.workbuddy，deep link workbuddy://）把自定义模型
 * 保存在用户级配置文件 models.json 中，并监听文件变更实时合并。
 *
 * 文件结构（以 WorkBuddy 5.12.x 为例；两种顶层形态都接受，UI 保存后写回顶层数组）：
 *   [ { id, name, vendor, url, apiKey, model, endpoint, useCustomProtocol, ... } ]
 *   或 { "models": [ ... ], availableModels?: string[] }
 *   - `url` 是 WorkBuddy 的「接口地址」（Base URL），发请求时由 WorkBuddy 自己补
 *     `/chat/completions`（除非 useCustomProtocol=true）；缺 url 时 UI 的接口地址为空、
 *     请求也无法解析地址。
 *   - `endpoint` 是完整 chat/completions 地址，仅作兼容字段保留。
 *   - 其余顶层键与其它模型条目原样保留；WorkBuddy 内部给 id 加 `custom-local:` 前缀。
 *
 * 为兼容已有配置，继续使用条目 id `local-model-hub`，品牌字段使用当前应用名；
 * WorkBuddy 中已选中的本地模型保持可用，不会出现重复条目。
 */

/** WorkBuddy 应用标识 */
export const WORKBUDDY_BUNDLE: string = 'com.tencent.workbuddy';
export const WORKBUDDY_ABILITY: string = 'EntryAbility';
export const WORKBUDDY_SCHEME: string = 'workbuddy://';
export const WORKBUDDY_LABEL: string = 'WorkBuddy';

/** 本应用写入 WorkBuddy 的条目 id（保持与既有配置兼容） */
export const WORKBUDDY_ENTRY_ID: string = 'local-model-hub';
export const WORKBUDDY_ENTRY_NAME: string = '本地AI模型管理(尝鲜版)';
/** 写入 WorkBuddy 的 vendor 字段（展示为本应用，而不是 WorkBuddy 自己） */
export const WORKBUDDY_ENTRY_VENDOR: string = '本地AI模型管理(尝鲜版)';

/** WorkBuddy 配置文件所在目录（按优先级探测；不同版本/平台分别是 .workbuddy 与 .workbuddy-ai） */
export const WORKBUDDY_CONFIG_DIRS: string[] = ['.workbuddy', '.workbuddy-ai'];
export const WORKBUDDY_CONFIG_FILE: string = 'models.json';

/** 无法从模型 meta 推导上下文总预算时，WorkBuddy 条目的输入 token 兜底值 */
export const WORKBUDDY_MAX_INPUT_TOKENS: number = 8192;
export const WORKBUDDY_MIN_OUTPUT_TOKENS: number = 512;

/** WorkBuddy 接入状态 */
export enum WbState {
  /** 尚未探测（页面刚创建） */
  UNKNOWN,
  /** WorkBuddy 配置文件里没有本应用条目（且无上次写入记录） */
  NOT_INTEGRATED,
  /** 已接入，且地址/Key/模型与当前一致（或基于上次写入记录乐观确认） */
  INTEGRATED,
  /** 已接入，但已加载模型集合/默认模型、Key 或地址变了，需要重新写入 */
  STALE,
  /** 读写失败（配置文件损坏/写入校验失败等） */
  ERROR
}

/** 过期原因码 */
export const WB_REASON_NONE: string = 'none';
export const WB_REASON_MODEL: string = 'model';
export const WB_REASON_KEY: string = 'key';
export const WB_REASON_URL: string = 'url';
export const WB_REASON_NAME: string = 'name';
/** 条目里的上下文能力字段与当前模型不一致（meta 上下文预算变化） */
export const WB_REASON_LIMITS: string = 'limits';

export interface WbStatus {
  state: WbState;
  /** 解析出的配置文件路径（探测不到时给首选路径） */
  path: string;
  /** WorkBuddy 是否安装（canOpenLink 探测） */
  installed: boolean;
  /** 本会话是否有可用的文件访问授权（或已可读实际文件） */
  authorized: boolean;
  /** 已写入条目里的模型名（未接入为空） */
  modelName: string;
  /** 已写入条目里的完整 chat/completions 地址（未接入为空） */
  endpoint: string;
  /** 需更新原因：none / model / key / url / name */
  reasonCode: string;
  /** 状态说明（失败原因 / 生效提示），直接展示 */
  detail: string;
  /** 仅在上次写入记录（本会话未回读实际文件）时为 true，用于避免把“待验证”显示成已核实 */
  fromRecord?: boolean;
}

/** 接入结果 */
export interface WbResult {
  ok: boolean;
  /** 机器可读原因：OK / CANCELLED / NO_MODEL / SERVICE_DOWN / NO_PERMISSION / PARSE_FAILED / READ_FAILED / WRITE_FAILED / VERIFY_FAILED / BUSY */
  code: string;
  /** 给用户看的一句话结论 */
  message: string;
  /** 实际写入的路径 */
  path: string;
  /** 写入被系统拒绝时，调用方可降级为「复制配置 + 拉起应用」 */
  fallback: boolean;
}

/** WorkBuddy models.json 中的一个自定义模型条目（字段名以 WorkBuddy 实际配置为准） */
export interface WbModelEntry {
  id: string;
  name: string;
  vendor: string;
  /** WorkBuddy「接口地址」（Base URL）；WorkBuddy 请求时自行补 /chat/completions */
  url: string;
  /** 完整 chat/completions 地址（兼容字段；WorkBuddy 实际用 url 解析请求地址） */
  endpoint: string;
  apiKey: string;
  model: string;
  /** false = 由 WorkBuddy 按 OpenAI 兼容路径补 /chat/completions */
  useCustomProtocol: boolean;
  supportsToolCall: boolean;
  supportsImages: boolean;
  supportsReasoning: boolean;
  maxInputTokens: number;
  maxOutputTokens: number;
}

/** 上次成功写入 WorkBuddy 的快照（应用重启后授权失效时用于乐观状态） */
export interface WbLastWrite {
  entryId: string;
  modelName: string;
  url: string;
  endpoint: string;
  apiKey: string;
  /** 写入时的显示名与 vendor；旧版本记录缺少这两个字段，按需更新处理 */
  entryName?: string;
  vendor?: string;
  /** 多模型接入时写入的全部条目快照（含默认模型）；旧记录缺省时按单条兼容 */
  entries?: WbModelEntry[];
  writtenAt: number;
}

/** 一键接入时供 UI 预览的配置快照 */
export interface WbPreview {
  /** WorkBuddy「接口地址」字段（Base URL，不含 /chat/completions） */
  baseUrl: string;
  /** 完整 chat/completions 地址（本地服务对外端点） */
  endpoint: string;
  /** 默认模型名（空串=未加载） */
  modelName: string;
  /** 全部已加载模型名（默认模型在前；多模型接入时每个模型写一个条目） */
  modelNames: string[];
  apiKeyMasked: string;
  ready: boolean;
  /** 未就绪原因（如未加载模型） */
  reason: string;
}
