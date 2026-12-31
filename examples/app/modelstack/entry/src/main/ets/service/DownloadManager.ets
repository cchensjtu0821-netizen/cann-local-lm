/*
 * 模型坞 ModelDock — 模型下载与安全安装
 *
 * 流程：
 *   下载（可暂停/续传/取消）→ 校验 zip 字节数 → 解压到 models/.installing-<id>/
 *   → ModelStore.buildEntry 校验产物 → hooks.beforeCommit（如更新运行中的模型，此时才停止）
 *   → 旧目录备份为 models/.backup-<safeName>/ → staging 原子替换为正式目录
 *   → 重建索引（保留 installedAt/id/latestVersion）→ 删除备份与 zip → 完成
 *
 * 关键约束：
 *   - 旧模型在下载、暂停、解压期间保持原样，可继续对话/服务；
 *   - 任一步失败都不丢旧模型；崩溃后的残留由 ModelStore.cleanupInterruptedInstalls() 恢复/清理；
 *   - 取消/暂停的回调竞态保护：取消优先于暂停；旧请求回调不得重造任务；
 *   - 同一模型同一时间只允许一个任务，不同模型可并行下载；空间预检会扣除其它进行中任务的预留；
 *   - 下载完成后必须校验实际文件大小等于社区声明大小，防止网络截断被当作成功。
 */

import { http } from '@kit.NetworkKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { zlib } from '@kit.BasicServicesKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { cryptoFramework } from '@kit.CryptoArchitectureKit';
import { freeBytes, requiredBytes } from './StorageSpace';
import { formatBytes } from '../model/Format';
import { DownloadTask, MarketModelItem, ModelEntry, ModelFileItem, ModelSource, ModelState } from '../model/Types';
import { stripZipSuffix } from '../model/ModelPolicy';
import { modelStore } from './ModelStore';
import { LogService } from './LogService';

const TAG: string = 'Download';
/** 续传不可用（服务端忽略 Range 等）：runTask 据此清空半成品从头下载 */
const ERR_RANGE_UNSUPPORTED: string = 'range_unsupported';

export type DownloadListener = (task: DownloadTask) => void;

/** 任务是否仍占用下载/安装流程（进行中、暂停、校验、安装） */
export function isActiveDownloadState(state: string): boolean {
  return state === 'running' || state === 'paused' ||
    state === 'extracting' || state === 'installing';
}

/** 安装钩子：在旧模型被停止/目录被替换前调用（AppService 用它卸载正在运行的旧模型） */
export interface InstallHooks {
  beforeCommit?: () => Promise<void>;
}

/** 一次安装的上下文：暂停/继续期间保留，直到完成 / 失败 / 取消 */
interface InstallContext {
  item: MarketModelItem;
  file: ModelFileItem;
  existing: ModelEntry | null;
  zipPath: string;
  targetDir: string;
  stagingDir: string;
  backupDir: string;
  hooks: InstallHooks | null;
  resolve: (entry: ModelEntry) => void;
  reject: (reason: Error) => void;
}

function joinPath(a: string, b: string): string {
  return a.endsWith('/') ? a + b : a + '/' + b;
}

function sanitize(name: string): string {
  return name.replace(/[^a-zA-Z0-9._-]/g, '_');
}

function errorMessage(err: BusinessError | Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

function baseName(path: string): string {
  const index: number = path.lastIndexOf('/');
  return index >= 0 ? path.substring(index + 1) : path;
}

/** 校验文件 SHA-256（社区 sha 为 64 位十六进制；缺失/格式不符时跳过校验） */
async function verifyZipSha256(path: string, expected: string): Promise<boolean> {
  const want: string = expected.trim().toLowerCase();
  if (want.length !== 64) {
    return true;
  }
  for (let i = 0; i < want.length; i++) {
    const c: string = want.charAt(i);
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
      return true;
    }
  }
  const md = cryptoFramework.createMd('SHA256');
  const file = fs.openSync(path, fs.OpenMode.READ_ONLY);
  try {
    const CHUNK: number = 4 * 1024 * 1024;
    const buffer = new ArrayBuffer(CHUNK);
    let offset: number = 0;
    while (true) {
      const readLen: number = fs.readSync(file.fd, buffer, { offset: offset });
      if (readLen <= 0) {
        break;
      }
      await md.update({ data: new Uint8Array(buffer, 0, readLen) });
      offset += readLen;
      if (readLen < CHUNK) {
        break;
      }
    }
    const digest = await md.digest();
    let hex: string = '';
    for (let i = 0; i < digest.data.length; i++) {
      const value: number = digest.data[i];
      hex += (value < 16 ? '0' : '') + value.toString(16);
    }
    return hex === want;
  } finally {
    fs.closeSync(file.fd);
  }
}

export class DownloadManager {
  private tasks: Map<string, DownloadTask> = new Map<string, DownloadTask>();
  private listeners: DownloadListener[] = [];
  private requests: Map<string, http.HttpRequest> = new Map<string, http.HttpRequest>();
  private contexts: Map<string, InstallContext> = new Map<string, InstallContext>();
  /** 请求暂停的任务：destroy 之后由 runTask 统一置为 paused */
  private pausing: Set<string> = new Set<string>();
  /** 请求取消的任务：runTask 识别后直接退出，不再覆盖状态/二次报错 */
  private canceling: Set<string> = new Set<string>();

  subscribe(listener: DownloadListener): void {
    this.listeners.push(listener);
  }

  unsubscribe(listener: DownloadListener): void {
    const index = this.listeners.indexOf(listener);
    if (index >= 0) {
      this.listeners.splice(index, 1);
    }
  }

  list(): DownloadTask[] {
    const out: DownloadTask[] = [];
    this.tasks.forEach((task: DownloadTask) => out.push(task));
    return out;
  }

  find(id: string): DownloadTask | undefined {
    return this.tasks.get(id);
  }

  isDownloading(id: string): boolean {
    const task = this.tasks.get(id);
    return task !== undefined &&
      (task.state === 'running' || task.state === 'paused' ||
        task.state === 'extracting' || task.state === 'installing');
  }

  /** 重置测速采样（继续下载/从零重下时调用） */
  private resetSpeed(task: DownloadTask): void {
    task.speedBytesPerSec = 0;
    task.speedSampleAt = 0;
    task.speedSampleBytes = task.downloadedBytes;
  }

  /** 约 500ms 采样一次速度，做简单指数平滑，避免每个 chunk 抖动。仅用于 UI 展示。 */
  private sampleSpeed(task: DownloadTask, downloaded: number): void {
    const now: number = Date.now();
    if (task.speedSampleAt === 0) {
      task.speedSampleAt = now;
      task.speedSampleBytes = downloaded;
      return;
    }
    const elapsed: number = now - task.speedSampleAt;
    if (elapsed < 500) {
      return;
    }
    const delta: number = downloaded - task.speedSampleBytes;
    if (elapsed > 0 && delta >= 0) {
      const instant: number = delta * 1000 / elapsed;
      task.speedBytesPerSec = task.speedBytesPerSec > 0
        ? task.speedBytesPerSec * 0.6 + instant * 0.4 : instant;
    }
    task.speedSampleAt = now;
    task.speedSampleBytes = downloaded;
  }

  private emit(task: DownloadTask): void {
    this.tasks.set(task.id, task);
    this.notify(task);
  }

  /** 只通知监听者、不改任务表（终态/取消场景） */
  private notify(task: DownloadTask): void {
    for (const listener of this.listeners) {
      listener(task);
    }
  }

  /** 清除已结束的失败任务记录（运行中/暂停中/安装中不可清除） */
  dismiss(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined) {
      return false;
    }
    if (task.state === 'running' || task.state === 'paused' ||
      task.state === 'extracting' || task.state === 'installing') {
      return false;
    }
    this.tasks.delete(id);
    return true;
  }

  /** 暂停下载（仅运行中可暂停；半成品保留，可继续） */
  pause(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined || task.state !== 'running') {
      return false;
    }
    if (this.pausing.has(id)) {
      return true;
    }
    this.pausing.add(id);
    const request = this.requests.get(id);
    if (request !== undefined) {
      this.requests.delete(id);
      request.destroy();
      LogService.info(TAG, `暂停下载：${task.modelName}`);
    } else {
      this.pausing.delete(id);
      task.state = 'paused';
      this.emit(task);
    }
    return true;
  }

  /** 继续已暂停的下载（从已下载字节处 Range 续传） */
  resume(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined || task.state !== 'paused') {
      return false;
    }
    task.state = 'running';
    task.error = '';
    this.resetSpeed(task);
    this.emit(task);
    LogService.info(TAG, `继续下载：${task.modelName}（已下载 ${formatBytes(task.downloadedBytes)}）`);
    void this.runTask(id);
    return true;
  }

  /** 取消下载：停止请求、删除半成品；仅运行中/已暂停可取消 */
  cancel(id: string): boolean {
    const task = this.tasks.get(id);
    if (task === undefined) {
      return false;
    }
    if (task.state !== 'running' && task.state !== 'paused') {
      return false;
    }
    if (task.state === 'running') {
      this.canceling.add(id);
    }
    this.pausing.delete(id);
    const request = this.requests.get(id);
    if (request !== undefined) {
      this.requests.delete(id);
      request.destroy();
    }
    task.state = 'canceled';
    task.error = '';
    // 终态：先从任务表移除再通知；已完成/已取消的任务不再堆在列表里（失败任务保留原因，可清除/重试）
    this.tasks.delete(id);
    this.notify(task);
    this.finishCanceled(id);
    LogService.info(TAG, `已取消下载：${task.modelName}`);
    return true;
  }

  /** 取消后的收尾：删除半成品并让 install() 的 Promise 结束 */
  private finishCanceled(id: string): void {
    const ctx: InstallContext | undefined = this.contexts.get(id);
    if (ctx === undefined) {
      return;
    }
    this.contexts.delete(id);
    this.removeFile(ctx.zipPath);
    this.removeDir(ctx.stagingDir);
    ctx.reject(new Error('已取消'));
  }

  /** 其它进行中任务已预留、但尚未占用的磁盘空间（下载剩余字节 + 解压峰值） */
  private reservedBytesForOtherTasks(excludeId: string): number {
    let reserved: number = 0;
    this.tasks.forEach((task: DownloadTask) => {
      if (task.id === excludeId || !isActiveDownloadState(task.state)) {
        return;
      }
      const remaining: number = requiredBytes(task.totalBytes) - task.downloadedBytes;
      if (remaining > 0) {
        reserved += remaining;
      }
    });
    return reserved;
  }

  /**
   * 下载并安装一个社区版本文件。
   * @param hooks 可选：提交前钩子（停止旧模型）。钩子抛错时本次更新失败、旧模型保留。
   */
  install(item: MarketModelItem, file: ModelFileItem, existing: ModelEntry | null,
    hooks: InstallHooks | null = null): Promise<ModelEntry> {
    const taskId: string = item.id;
    const fileName: string = sanitize(file.name);
    const safeName: string = sanitize(item.enName);
    const targetDir: string = joinPath(modelStore.modelRoot(), safeName);
    const stagingDir: string = joinPath(modelStore.modelRoot(), `.installing-${sanitize(taskId)}`);
    const backupDir: string = joinPath(modelStore.modelRoot(), `.backup-${safeName}`);
    // 任务 id 前缀避免不同模型恰好同名安装包互相覆盖
    const zipPath: string = joinPath(modelStore.downloadRoot(), `${sanitize(taskId)}-${fileName}`);

    if (!file.name.toLowerCase().endsWith('.zip') || file.downloadUrl.length === 0 || file.size <= 0) {
      return Promise.reject(new Error('安装包无效：仅支持社区提供的 zip 版本文件'));
    }
    // 多任务策略：同一模型只允许一个下载/安装任务；不同模型可并行下载
    for (const activeTask of this.tasks.values()) {
      if (isActiveDownloadState(activeTask.state) &&
        (activeTask.id === taskId || activeTask.enName === item.enName)) {
        return Promise.reject(new Error('该模型正在下载，请先等待完成或取消后再试'));
      }
    }

    // 空间预检：避免数 GB 下完才发现空间不足；同时扣除其它进行中任务的预留空间
    const need: number = requiredBytes(file.size);
    const free: number = freeBytes(modelStore.downloadRoot());
    const reserved: number = this.reservedBytesForOtherTasks(taskId);
    if (free >= 0 && free - reserved < need) {
      const available: number = Math.max(0, free - reserved);
      const message = reserved > 0
        ? `存储空间不足：安装该模型需约 ${formatBytes(need)}（含解压峰值），扣除进行中任务预留后可用 ${formatBytes(available)}`
        : `存储空间不足：安装该模型需约 ${formatBytes(need)}（含解压峰值），当前可用 ${formatBytes(free)}`;
      LogService.error(TAG, message);
      return Promise.reject(new Error(message));
    }

    const task: DownloadTask = {
      id: taskId,
      modelName: item.name,
      enName: item.enName,
      fileName: fileName,
      url: file.downloadUrl,
      totalBytes: file.size,
      downloadedBytes: 0,
      state: 'running',
      error: '',
      speedBytesPerSec: 0,
      speedSampleAt: 0,
      speedSampleBytes: 0
    };
    this.emit(task);
    LogService.info(TAG, `开始下载：${item.name}（${file.name}，${formatBytes(file.size)}）`);

    return new Promise<ModelEntry>((resolve, reject) => {
      this.contexts.set(taskId, {
        item: item,
        file: file,
        existing: existing,
        zipPath: zipPath,
        targetDir: targetDir,
        stagingDir: stagingDir,
        backupDir: backupDir,
        hooks: hooks,
        resolve: resolve,
        reject: reject
      });
      void this.runTask(taskId);
    });
  }

  /** 把任务置为失败并清理上下文（保留任务表中的失败记录供 UI 显示原因与重试/清除） */
  private failTask(task: DownloadTask, ctx: InstallContext, message: string, cleanupZip: boolean,
    cleanupStaging: boolean): void {
    task.state = 'failed';
    task.error = message;
    this.emit(task);
    this.contexts.delete(task.id);
    if (cleanupZip) {
      this.removeFile(ctx.zipPath);
    }
    if (cleanupStaging) {
      this.removeDir(ctx.stagingDir);
    }
    LogService.error(TAG, `下载/安装失败：${task.modelName}：${message}`);
    ctx.reject(new Error(message));
  }

  /** 单个任务的完整生命周期：下载（可暂停/续传）→ 校验字节 → 解压 staging → 校验 → 提交 → 索引 */
  private async runTask(taskId: string): Promise<void> {
    const ctx: InstallContext | undefined = this.contexts.get(taskId);
    const task: DownloadTask | undefined = this.tasks.get(taskId);
    if (ctx === undefined || task === undefined) {
      return;
    }
    if (task.state === 'paused') {
      return;
    }

    // 1) 下载（task.downloadedBytes > 0 表示从半成品续传）
    let resumeFrom: number = task.downloadedBytes;
    if (resumeFrom > 0) {
      let size: number = -1;
      try {
        size = fs.statSync(ctx.zipPath).size;
      } catch (err) {
        size = -1;
      }
      if (size < resumeFrom) {
        resumeFrom = 0;
        task.downloadedBytes = 0;
        this.emit(task);
      }
    }
    let downloadError: string = '';
    try {
      await this.downloadToFile(task, ctx.zipPath, resumeFrom);
    } catch (err) {
      const message: string = `${err}`;
      if (message === ERR_RANGE_UNSUPPORTED) {
        this.removeFile(ctx.zipPath);
        task.downloadedBytes = 0;
        this.resetSpeed(task);
        this.emit(task);
        LogService.warn(TAG, `无法断点续传，重新下载：${task.modelName}`);
        try {
          await this.downloadToFile(task, ctx.zipPath, 0);
        } catch (err2) {
          downloadError = errorMessage(err2 as Error);
        }
      } else {
        downloadError = errorMessage(err as Error);
      }
    }
    if (downloadError.length > 0) {
      // 取消优先于暂停：先处理 canceling，避免“暂停后立刻取消”被旧回调覆盖成 paused
      if (this.canceling.has(taskId)) {
        this.canceling.delete(taskId);
        this.pausing.delete(taskId);
        return;
      }
      if (this.pausing.has(taskId)) {
        this.pausing.delete(taskId);
        task.state = 'paused';
        this.emit(task);
        LogService.info(TAG, `已暂停：${task.modelName}（已下载 ${formatBytes(task.downloadedBytes)}）`);
        return;
      }
      this.canceling.delete(taskId);
      this.failTask(task, ctx, `下载失败：${downloadError}`, false, false);
      return;
    }
    this.canceling.delete(taskId);
    this.pausing.delete(taskId);
    if (task.state !== 'running' || this.tasks.get(taskId) !== task) {
      return;
    }

    // 1.5) 完整性校验：下载回来的实际字节数必须等于社区声明大小
    let actualSize: number = -1;
    try {
      actualSize = fs.statSync(ctx.zipPath).size;
    } catch (err) {
      actualSize = -1;
    }
    if (ctx.file.size > 0 && actualSize !== ctx.file.size) {
      const got: string = actualSize > 0 ? formatBytes(actualSize) : formatBytes(task.downloadedBytes);
      this.failTask(task, ctx, `下载文件不完整（已下载 ${got} / 共 ${formatBytes(ctx.file.size)}）`, true, false);
      return;
    }

    // 2) 校验 SHA-256，并解压到 staging（不触碰旧模型目录）
    task.state = 'extracting';
    this.emit(task);
    if (ctx.file.sha.length === 64) {
      let shaOk: boolean = false;
      try {
        shaOk = await verifyZipSha256(ctx.zipPath, ctx.file.sha);
      } catch (err) {
        LogService.error(TAG, `SHA-256 计算失败：${errorMessage(err as Error)}`);
        shaOk = false;
      }
      if (!shaOk) {
        this.failTask(task, ctx, '安装包校验失败（SHA-256 不匹配），文件可能已损坏，请重试', true, true);
        return;
      }
    }
    this.removeDir(ctx.stagingDir);
    try {
      fs.mkdirSync(ctx.stagingDir, true);
    } catch (err) {
      this.failTask(task, ctx, `创建安装目录失败：${errorMessage(err as Error)}`, true, true);
      return;
    }
    try {
      await zlib.decompressFile(ctx.zipPath, ctx.stagingDir);
    } catch (err) {
      const error: BusinessError = err as BusinessError;
      this.failTask(task, ctx, `解压失败：${error.message}`, true, true);
      return;
    }

    // 3) 产物校验（staging 目录）
    const staged: ModelEntry = modelStore.buildEntry({
      id: ctx.existing !== null ? ctx.existing.id : ctx.item.id,
      name: ctx.item.name,
      enName: ctx.item.enName,
      source: ModelSource.COMMUNITY,
      license: ctx.item.license,
      organization: ctx.item.organization,
      description: ctx.item.description,
      dir: ctx.stagingDir,
      version: stripZipSuffix(ctx.file.name)
    });
    const missing: string[] = [];
    if (staged.prefillOmc.length === 0) {
      missing.push('prefill 图');
    }
    if (staged.decodeOmc.length === 0) {
      missing.push('decode 图');
    }
    if (staged.metaJson.length === 0) {
      missing.push('模型配置');
    }
    if (staged.state === ModelState.ERROR || missing.length > 0) {
      const reason: string = staged.lastError.length > 0
        ? staged.lastError : `缺少 ${missing.join('、')}`;
      this.failTask(task, ctx, `安装包内容不完整或格式暂不支持（${reason}）`, true, true);
      return;
    }

    // 4) 提交前钩子：更新正在运行的模型时，此时才停止旧模型
    task.state = 'installing';
    this.emit(task);
    if (ctx.hooks !== null && ctx.hooks.beforeCommit !== undefined) {
      try {
        await ctx.hooks.beforeCommit();
      } catch (err) {
        const message: string = errorMessage(err as Error);
        this.failTask(task, ctx, `更新中止：${message}`, true, true);
        return;
      }
    }

    // 5) 备份旧目录 → staging 替换为正式目录
    let hadOld: boolean = false;
    try {
      hadOld = fs.accessSync(ctx.targetDir);
    } catch (err) {
      hadOld = false;
    }
    if (hadOld) {
      try {
        // 在正式备份当前版本前，清理任何失去对应版本的旧备份
        if (fs.accessSync(ctx.backupDir)) {
          this.removeDir(ctx.backupDir);
        }
        fs.renameSync(ctx.targetDir, ctx.backupDir);
      } catch (err) {
        this.failTask(task, ctx, `替换旧模型失败：${errorMessage(err as Error)}`, true, true);
        return;
      }
    }
    try {
      fs.renameSync(ctx.stagingDir, ctx.targetDir);
    } catch (err) {
      if (hadOld) {
        try {
          fs.renameSync(ctx.backupDir, ctx.targetDir);
        } catch (restoreErr) {
          LogService.error(TAG, `恢复旧模型目录失败：${baseName(ctx.targetDir)}`);
        }
      }
      this.failTask(task, ctx, `替换模型目录失败：${errorMessage(err as Error)}`, true, true);
      return;
    }

    // 6) 从正式目录重建条目并写索引（失败则回滚到旧目录）
    let entry: ModelEntry | null = null;
    try {
      entry = modelStore.buildEntry({
        id: ctx.existing !== null ? ctx.existing.id : ctx.item.id,
        name: ctx.item.name,
        enName: ctx.item.enName,
        source: ModelSource.COMMUNITY,
        license: ctx.item.license,
        organization: ctx.item.organization,
        description: ctx.item.description,
        dir: ctx.targetDir,
        version: stripZipSuffix(ctx.file.name)
      });
      if (entry.prefillOmc.length === 0 || entry.decodeOmc.length === 0 || entry.metaJson.length === 0) {
        throw new Error('安装后产物校验失败');
      }
      if (ctx.existing !== null) {
        entry.id = ctx.existing.id;
        entry.installedAt = ctx.existing.installedAt;
        entry.latestVersion = ctx.existing.latestVersion.length > 0 ? ctx.existing.latestVersion : '';
      }
      modelStore.upsert(entry);
    } catch (err) {
      LogService.error(TAG, `安装索引写入失败：${errorMessage(err as Error)}`);
      // 回滚：删除新目录，恢复旧目录；旧索引未更新
      this.removeDir(ctx.targetDir);
      if (hadOld) {
        try {
          fs.renameSync(ctx.backupDir, ctx.targetDir);
        } catch (restoreErr) {
          LogService.error(TAG, `安装失败后恢复旧模型目录失败：${baseName(ctx.targetDir)}`);
        }
      }
      this.failTask(task, ctx, `安装校验失败：${errorMessage(err as Error)}`, true, true);
      return;
    }

    // 7) 成功收尾：zip 删除、任务移出；旧版本备份保留给 AppService：
    //    - 未加载的更新：立即 discardBackup；
    //    - 已加载的更新：新版本重新加载成功后才 discardBackup；加载失败则 rollbackUpdate。
    this.removeFile(ctx.zipPath);
    task.state = 'done';
    task.downloadedBytes = task.totalBytes;
    this.tasks.delete(taskId);
    this.notify(task);
    this.contexts.delete(taskId);
    ctx.resolve(entry);
    LogService.info(TAG, `安装完成：${ctx.item.name}，prefill=${entry.prefillOmc}`);
  }

  /**
   * 流式下载到 zipPath。
   * @param resumeFrom 已下载字节数（>0 时带 Range 续传，服务端返回 206 视为成功）
   */
  private redirectLocation(header: Object): string {
    try {
      // headersReceive 的参数是 Object；location 在重定向响应里是字符串，在其它响应里可能不存在
      const record: Record<string, Object> = JSON.parse(JSON.stringify(header)) as Record<string, Object>;
      const value: Object = record['location'];
      if (value !== undefined && typeof value === 'string') {
        return value as string;
      }
    } catch (err) {
      // 无法解析响应头时按“没有重定向”处理
    }
    return '';
  }

  private downloadToFile(task: DownloadTask, zipPath: string, resumeFrom: number): Promise<void> {
    return new Promise<void>((resolve: () => void, reject: (message: string) => void) => {
      let file: fs.File | null = null;
      try {
        const mode: number = resumeFrom > 0
          ? (fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE)
          : (fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
        file = fs.openSync(zipPath, mode);
      } catch (err) {
        reject(`打开下载文件失败：${JSON.stringify(err)}`);
        return;
      }
      const opened: fs.File = file;
      let closed: boolean = false;
      let written: number = resumeFrom;
      // 续传时若链路 12 秒没有收到任何数据，视为当前 Range 链路不可用（实测设备网络栈在部分
      // 206 响应上会停住且不回调结束）。销毁请求并交给 runTask 清空半成品、从 0 重新下载。
      let lastDataAt: number = Date.now();
      let stallTimer: number = -1;
      const clearStallTimer = (): void => {
        if (stallTimer >= 0) {
          clearInterval(stallTimer);
          stallTimer = -1;
        }
      };
      const closeFile = (): void => {
        clearStallTimer();
        if (!closed) {
          closed = true;
          try {
            fs.closeSync(opened.fd);
          } catch (err) {
            LogService.warn(TAG, '关闭下载文件句柄失败');
          }
        }
      };

      // 每次重定向会递增 attemptSeq；旧请求的回调即使迟到也被丢弃，避免重复写盘/提前关闭文件
      let attemptSeq: number = 0;
      let redirects: number = 0;
      if (resumeFrom > 0) {
        stallTimer = setInterval(() => {
          if (Date.now() - lastDataAt <= 12000) {
            return;
          }
          clearStallTimer();
          attemptSeq++;
          const stalled: http.HttpRequest | undefined = this.requests.get(task.id);
          if (stalled !== undefined) {
            this.requests.delete(task.id);
            try {
              stalled.destroy();
            } catch (err) {
              // ignore
            }
          }
          LogService.warn(TAG, `续传 12 秒无数据，放弃续传：${task.modelName}`);
          closeFile();
          reject(ERR_RANGE_UNSUPPORTED);
        }, 2000);
      }

      /** allowRedirect=true 时手动跟随一次续传的 302；最终 CDN 地址不再挂重定向监听，避免干扰 206 流 */
      const startAttempt = (targetUrl: string, withRange: boolean, allowRedirect: boolean): void => {
        const attempt: number = ++attemptSeq;
        lastDataAt = Date.now();
        const request = http.createHttp();
        this.requests.set(task.id, request);
        const options: http.HttpRequestOptions = {
          method: http.RequestMethod.GET,
          connectTimeout: 30000,
          readTimeout: 0,
          usingCache: false
        };
        if (withRange) {
          // 实测默认协议协商下，带 Range 的 206 响应可能只收到首个数据块；固定 HTTP/1.1 以稳定续传
          options.usingProtocol = http.HttpProtocol.HTTP1_1;
        }
        let rangeHeader: string = '';
        if (withRange) {
          const header: Record<string, string> = {};
          rangeHeader = `bytes=${resumeFrom}-`;
          header['Range'] = rangeHeader;
          options.header = header;
        }

        request.on('dataReceive', (chunk: ArrayBuffer) => {
          // 取消/任务被替换/旧重定向请求的回调：不能再写盘，也不能把已移出的任务再 emit 回去
          if (attempt !== attemptSeq || task.state !== 'running' || this.tasks.get(task.id) !== task ||
            this.requests.get(task.id) !== request) {
            return;
          }
          lastDataAt = Date.now();
          try {
            fs.writeSync(opened.fd, chunk, { offset: written });
          } catch (err) {
            LogService.error(TAG, `写入下载数据失败：${JSON.stringify(err)}`);
            return;
          }
          written += chunk.byteLength;
          task.downloadedBytes = written;
          this.sampleSpeed(task, written);
          this.emit(task);
        });

        // 部分 CDN/对象存储会对带 Range 的请求先返回 302（Location 指向签名 CDN 地址）。
        // 对带 Range 的请求，requestInStream 在 302 后不会自动按续传继续（实测会停在半路、文件不再增长），
        // 这里手动跟随重定向并保留 Range；目标 CDN 支持 Range 时会返回 206，实现真正的断点续传。
        if (withRange && allowRedirect) {
          request.on('headersReceive', (header: Object) => {
            if (attempt !== attemptSeq) {
              return;
            }
            const location: string = this.redirectLocation(header);
            if (location.length === 0) {
              return;
            }
            if (redirects < 3) {
              redirects++;
              LogService.info(TAG, `续传跟随重定向 ${redirects}：${task.modelName}`);
              attemptSeq++;
              if (this.requests.get(task.id) === request) {
                this.requests.delete(task.id);
              }
              try {
                request.destroy();
              } catch (err) {
                // ignore
              }
              startAttempt(location, true, false);
              return;
            }
            // 重定向过多：按“不支持续传”处理，runTask 会清空半成品并从头重新下载
            attemptSeq++;
            if (this.requests.get(task.id) === request) {
              this.requests.delete(task.id);
            }
            try {
              request.destroy();
            } catch (err) {
              // ignore
            }
            closeFile();
            reject(ERR_RANGE_UNSUPPORTED);
          });
        }

        request.on('dataReceiveProgress', (progress: http.DataReceiveProgressInfo) => {
          if (attempt !== attemptSeq || task.state !== 'running' || this.tasks.get(task.id) !== task ||
            this.requests.get(task.id) !== request) {
            return;
          }
          // 注意：4GB 以上的文件在部分 ROM 上 progress.totalSize 会发生 32 位截断（实测 MiniCPM5-2B 4.25GB 被报成约 256MB），
          // 因此只在已知总大小缺失时使用它兜底；正常以社区文件信息里的 size 为准，避免进度显示超过 100%。
          if (task.totalBytes <= 0 && progress.totalSize > 0) {
            task.totalBytes = progress.totalSize;
          }
          this.emit(task);
        });

        if (withRange) {
          LogService.info(TAG, `发起续传：${task.modelName}（Range ${rangeHeader}）`);
        }

        request.requestInStream(targetUrl, options, (err: BusinessError, code: number) => {
          if (attempt !== attemptSeq) {
            return;
          }
          closeFile();
          if (this.requests.get(task.id) === request) {
            this.requests.delete(task.id);
          }
          if (err !== undefined && err !== null && err.code !== 0) {
            reject(err.message);
            return;
          }
          request.destroy();
          LogService.info(TAG, `下载请求结束：${task.modelName}（HTTP ${code}${rangeHeader.length > 0 ? '，Range ' + rangeHeader : ''}）`);
          if (withRange) {
            if (code === 206) {
              resolve();
              return;
            }
            reject(ERR_RANGE_UNSUPPORTED);
            return;
          }
          if (code !== 200 && code !== 206) {
            reject(`HTTP ${code}`);
            return;
          }
          resolve();
        });
      };

      startAttempt(task.url, resumeFrom > 0, resumeFrom > 0);
    });
  }

  /** 新版本已确认可用（或旧版本未被使用）：删除更新前的旧版本备份 */
  discardBackup(enName: string): void {
    const backupDir: string = joinPath(modelStore.modelRoot(), `.backup-${sanitize(enName)}`);
    this.removeDir(backupDir);
  }

  /**
   * 回滚一次失败的已加载更新：
   *   - 删除新版本目录，把 .backup 恢复为正式目录；
   *   - 从恢复后的目录重建旧版本条目并写回索引（保留 id/installedAt/latestVersion/version 等）。
   * @returns 恢复后的旧条目；无法恢复时返回 null（备份保留供人工/下次启动恢复）
   */
  rollbackUpdate(enName: string, existing: ModelEntry): ModelEntry | null {
    const safeName: string = sanitize(enName);
    const targetDir: string = joinPath(modelStore.modelRoot(), safeName);
    const backupDir: string = joinPath(modelStore.modelRoot(), `.backup-${safeName}`);
    let hasBackup: boolean = false;
    try {
      hasBackup = fs.accessSync(backupDir);
    } catch (err) {
      hasBackup = false;
    }
    if (!hasBackup) {
      return null;
    }
    this.removeDir(targetDir);
    try {
      fs.renameSync(backupDir, targetDir);
    } catch (err) {
      LogService.error(TAG, `回滚旧版本目录失败：${errorMessage(err as Error)}`);
      return null;
    }
    try {
      const oldEntry: ModelEntry = modelStore.buildEntry({
        id: existing.id,
        name: existing.name,
        enName: existing.enName,
        source: existing.source,
        license: existing.license,
        organization: existing.organization,
        description: existing.description,
        dir: targetDir,
        version: existing.version
      });
      oldEntry.id = existing.id;
      oldEntry.installedAt = existing.installedAt;
      oldEntry.latestVersion = existing.latestVersion;
      modelStore.upsert(oldEntry);
      LogService.info(TAG, `已回滚到旧版本：${existing.name}（${existing.version}）`);
      return oldEntry;
    } catch (err) {
      LogService.error(TAG, `回滚后重建索引失败：${errorMessage(err as Error)}`);
      return null;
    }
  }

  private removeDir(path: string): void {
    try {
      if (fs.accessSync(path)) {
        fs.rmdirSync(path);
      }
    } catch (err) {
      LogService.warn(TAG, `清理目录失败：${path}`);
    }
  }

  private removeFile(path: string): void {
    try {
      if (fs.accessSync(path)) {
        fs.unlinkSync(path);
      }
    } catch (err) {
      LogService.warn(TAG, `清理文件失败：${path}`);
    }
  }
}

export const downloadManager: DownloadManager = new DownloadManager();
