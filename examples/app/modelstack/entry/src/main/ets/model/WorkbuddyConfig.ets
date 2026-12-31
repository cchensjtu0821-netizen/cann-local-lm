/*
 * ModelDock — WorkBuddy models.json 的纯逻辑（不依赖文件系统 / UI / ArkTS Kit）
 *
 * 单独成文件是为了让 host 侧测试（scripts/test-workbuddy-config.sh）直接加载验证，
 * 不需要真机、系统授权或构建 HAP。
 *
 * 兼容两种顶层形态（WorkBuddy 5.12.x 实测）：
 *   - 顶层数组：WorkBuddy UI 保存后写回的形态；
 *   - { "models": [ ... ], ... }：保留顶层其它键（如 availableModels）。
 * 合并时同 id 条目替换、其余条目原样保留；解析失败返回错误，由调用方决定不覆盖文件。
 */

/** 合并结果（text 为失败时的空串，或成功时待写入的完整文本） */
export interface WbMergeResult {
  ok: boolean;
  code: string;
  message: string;
  text: string;
}

/** 取配置里的 models 列表；models 存在但不是数组返回 null（调用方据此拒绝写入） */
function modelList(root: Object): Object[] | null {
  if (Array.isArray(root)) {
    return root as Object[];
  }
  const record: Record<string, Object> = root as Record<string, Object>;
  const existing: Object | undefined = record['models'];
  if (existing === undefined || existing === null) {
    return [];
  }
  if (!Array.isArray(existing)) {
    return null;
  }
  return existing as Object[];
}

/** 解析配置文本：空文本视为空对象；解析失败或顶层不是对象/数组时返回 null */
function parseRoot(text: string): Object | null {
  if (text.trim().length === 0) {
    const empty: Record<string, Object> = {};
    return empty;
  }
  let parsed: Object;
  try {
    parsed = JSON.parse(text) as Object;
  } catch (err) {
    return null;
  }
  if (parsed === null || typeof parsed !== 'object') {
    return null;
  }
  return parsed;
}

/**
 * 将 entry 合并进 models.json 文本，返回要写入的完整文本。
 * 保持原文件形态（顶层数组或对象）；替换同 id 条目，保留其它条目与顶层未知键。
 */
export function mergeModelEntry(text: string, entryId: string, entry: Object): WbMergeResult {
  const root: Object | null = parseRoot(text);
  if (root === null) {
    return {
      ok: false, code: 'PARSE_FAILED',
      message: 'WorkBuddy 现有配置无法解析，未写入（不会覆盖原文件）',
      text: ''
    };
  }
  const models: Object[] | null = modelList(root);
  if (models === null) {
    return {
      ok: false, code: 'PARSE_FAILED',
      message: 'WorkBuddy 配置里的 models 不是数组，未写入',
      text: ''
    };
  }
  const merged: Object[] = [];
  for (const item of models) {
    const record: Record<string, Object> = item as Record<string, Object>;
    if (record['id'] !== entryId) {
      merged.push(item);
    }
  }
  merged.push(entry);
  let output: Object;
  if (Array.isArray(root)) {
    output = merged as Object;
  } else {
    const record: Record<string, Object> = root as Record<string, Object>;
    record['models'] = merged as Object;
    output = record as Object;
  }
  return { ok: true, code: 'OK', message: '', text: JSON.stringify(output, null, 2) };
}

/** 读取指定 id 的条目；解析失败或找不到返回 null */
export function findModelEntry(text: string, entryId: string): Record<string, Object> | null {
  if (text.trim().length === 0) {
    return null;
  }
  const root: Object | null = parseRoot(text);
  if (root === null) {
    return null;
  }
  const models: Object[] | null = modelList(root);
  if (models === null) {
    return null;
  }
  for (const item of models) {
    const record: Record<string, Object> = item as Record<string, Object>;
    if (record['id'] === entryId) {
      return record;
    }
  }
  return null;
}

/** 返回需要更新的首因：none / model / url / key / name；字符串与 WB_REASON_* 保持一致。 */
export function staleReasonCode(entry: Object, modelName: string, endpoint: string,
  baseUrl: string, apiKey: string = '', expectedName: string = '', expectedVendor: string = ''): string {
  const record: Record<string, Object> = entry as Record<string, Object>;
  if (modelName.length > 0 && record['model'] !== modelName) {
    return 'model';
  }
  if (record['url'] !== baseUrl || record['endpoint'] !== endpoint) {
    return 'url';
  }
  if (apiKey.length > 0 && record['apiKey'] !== apiKey) {
    return 'key';
  }
  if (expectedName.length > 0 && record['name'] !== expectedName) {
    return 'name';
  }
  if (expectedVendor.length > 0 && record['vendor'] !== expectedVendor) {
    return 'name';
  }
  return 'none';
}

/** 已写入条目是否与当前服务配置不一致（旧版本缺 url 的条目也会命中；apiKey、显示名或 vendor 变化同样需更新） */
export function isModelEntryStale(entry: Object, modelName: string, endpoint: string,
  baseUrl: string, apiKey: string = '', expectedName: string = '',
  expectedVendor: string = ''): boolean {
  return staleReasonCode(entry, modelName, endpoint, baseUrl, apiKey, expectedName, expectedVendor) !== 'none';
}

/* ── 多模型支持：默认条目 + 多个前缀条目（id 为 managedId 或 managedId + '-' 开头） ── */

/** 取条目的字符串 id；条目不是对象或 id 缺失/非字符串时返回 null */
function entryIdOf(item: Object): string | null {
  if (item === null || typeof item !== 'object') {
    return null;
  }
  const record: Record<string, Object> = item as Record<string, Object>;
  const id: Object | undefined = record['id'];
  if (typeof id !== 'string') {
    return null;
  }
  return id;
}

/** 条目 id 是否归本应用管理：等于 managedId，或以 managedId + '-' 为前缀 */
export function isManagedModelEntryId(id: string, managedId: string): boolean {
  return id === managedId || (managedId.length > 0 && id.indexOf(managedId + '-') === 0);
}

/** 读取所有托管条目（含旧单条与多模型前缀条目），保持原顺序；空文本/解析失败/models 非数组返回 [] */
export function findManagedModelEntries(text: string, managedId: string): Record<string, Object>[] {
  const found: Record<string, Object>[] = [];
  if (text.trim().length === 0) {
    return found;
  }
  const root: Object | null = parseRoot(text);
  if (root === null) {
    return found;
  }
  const models: Object[] | null = modelList(root);
  if (models === null) {
    return found;
  }
  for (const item of models) {
    const id: string | null = entryIdOf(item);
    if (id !== null && isManagedModelEntryId(id, managedId)) {
      found.push(item as Record<string, Object>);
    }
  }
  return found;
}

/**
 * 将多个条目合并进 models.json 文本：先移除原有全部托管条目（旧的单条与前缀条目），
 * 再按传入顺序追加 entries；其它条目、顶层未知键与顶层形态（数组/对象）保持不变。
 */
export function mergeModelEntries(text: string, entries: Object[], managedId: string): WbMergeResult {
  const root: Object | null = parseRoot(text);
  if (root === null) {
    return {
      ok: false, code: 'PARSE_FAILED',
      message: 'WorkBuddy 现有配置无法解析，未写入（不会覆盖原文件）',
      text: ''
    };
  }
  const models: Object[] | null = modelList(root);
  if (models === null) {
    return {
      ok: false, code: 'PARSE_FAILED',
      message: 'WorkBuddy 配置里的 models 不是数组，未写入',
      text: ''
    };
  }
  const merged: Object[] = [];
  for (const item of models) {
    const id: string | null = entryIdOf(item);
    if (id === null || !isManagedModelEntryId(id, managedId)) {
      merged.push(item);
    }
  }
  for (const entry of entries) {
    merged.push(entry);
  }
  let output: Object;
  if (Array.isArray(root)) {
    output = merged as Object;
  } else {
    const record: Record<string, Object> = root as Record<string, Object>;
    record['models'] = merged as Object;
    output = record as Object;
  }
  return { ok: true, code: 'OK', message: '', text: JSON.stringify(output, null, 2) };
}

/**
 * 比较实际托管条目与期望托管条目，按 id 一一对应（不依赖顺序），返回首个不一致原因：
 * model（条目数 / id 集合 / model 字段）> url（url + endpoint）> key（apiKey 非空时）> name（name + vendor）> limits（上下文能力字段）> none。
 */
export function compareManagedEntries(actual: Object[], expected: Object[], apiKey: string = ''): string {
  if (actual.length !== expected.length) {
    return 'model';
  }
  const used: boolean[] = [];
  for (let i = 0; i < actual.length; i++) {
    used.push(false);
  }
  const pairs: number[] = [];
  for (let i = 0; i < expected.length; i++) {
    const expectedId: string | null = entryIdOf(expected[i]);
    let match: number = -1;
    if (expectedId !== null) {
      for (let j = 0; j < actual.length; j++) {
        if (used[j]) {
          continue;
        }
        const actualId: string | null = entryIdOf(actual[j]);
        if (actualId !== null && actualId === expectedId) {
          match = j;
          break;
        }
      }
    }
    if (match < 0) {
      return 'model';
    }
    used[match] = true;
    pairs.push(match);
  }
  for (let i = 0; i < expected.length; i++) {
    const expectedRecord: Record<string, Object> = expected[i] as Record<string, Object>;
    const actualRecord: Record<string, Object> = actual[pairs[i]] as Record<string, Object>;
    const actualModel: Object | undefined = actualRecord['model'];
    if (typeof actualModel !== 'string' || actualModel !== expectedRecord['model']) {
      return 'model';
    }
  }
  for (let i = 0; i < expected.length; i++) {
    const expectedRecord: Record<string, Object> = expected[i] as Record<string, Object>;
    const actualRecord: Record<string, Object> = actual[pairs[i]] as Record<string, Object>;
    if (actualRecord['url'] !== expectedRecord['url'] ||
      actualRecord['endpoint'] !== expectedRecord['endpoint']) {
      return 'url';
    }
  }
  if (apiKey.length > 0) {
    for (let i = 0; i < expected.length; i++) {
      const actualRecord: Record<string, Object> = actual[pairs[i]] as Record<string, Object>;
      if (actualRecord['apiKey'] !== apiKey) {
        return 'key';
      }
    }
  }
  for (let i = 0; i < expected.length; i++) {
    const expectedRecord: Record<string, Object> = expected[i] as Record<string, Object>;
    const actualRecord: Record<string, Object> = actual[pairs[i]] as Record<string, Object>;
    if (actualRecord['name'] !== expectedRecord['name'] ||
      actualRecord['vendor'] !== expectedRecord['vendor']) {
      return 'name';
    }
  }
  for (let i = 0; i < expected.length; i++) {
    const expectedRecord: Record<string, Object> = expected[i] as Record<string, Object>;
    const actualRecord: Record<string, Object> = actual[pairs[i]] as Record<string, Object>;
    if (actualRecord['maxInputTokens'] !== expectedRecord['maxInputTokens'] ||
      actualRecord['maxOutputTokens'] !== expectedRecord['maxOutputTokens']) {
      return 'limits';
    }
  }
  return 'none';
}

/* ── 多模型接入：WorkBuddy 条目 id 约定（默认模型沿用兼容 id，其它模型使用前缀 + 清洗后的模型 id） ── */

/** 条目 id 清洗：只保留 [A-Za-z0-9._-]，其余替换为 '_'；空串用 'model' 兜底 */
function sanitizeEntryKey(value: string): string {
  let out: string = '';
  for (let i = 0; i < value.length; i++) {
    const c: string = value.charAt(i);
    const ok: boolean = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
      (c >= '0' && c <= '9') || c === '.' || c === '_' || c === '-';
    out += ok ? c : '_';
  }
  return out.length > 0 ? out : 'model';
}

/**
 * 多模型接入：每个已加载模型写入一个 WorkBuddy 条目。
 * 默认模型继续使用兼容 id `managedId`（旧接入选择继续有效），
 * 其它模型使用 `<managedId>-<清洗后的模型 id>`；HTTP API 同步接受这两种条目 id 作为模型别名。
 */
export function workbuddyEntryIdFor(modelId: string, isDefault: boolean, managedId: string): string {
  if (isDefault) {
    return managedId;
  }
  return `${managedId}-${sanitizeEntryKey(modelId)}`;
}

/** 条目 id 是否属于本应用托管范围（兼容 id 或非默认条目前缀） */
export function isWorkbuddyManagedEntryId(entryId: string, managedId: string): boolean {
  if (managedId.length === 0) {
    return false;
  }
  return entryId === managedId || entryId.indexOf(managedId + '-') === 0;
}
