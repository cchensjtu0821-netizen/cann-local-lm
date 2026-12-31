/*
 * 模型坞 ModelDock — 模型页
 * 结构：Hero（运行中/加载中/待运行/空态）→ 我的模型 / 模型社区 → 版本选择 / 卸载确认弹层。
 * 设计约束：主操作唯一；下载/更新按钮只对目标模型的任务禁用，其它模型可并行下载；可同时加载多个模型，
 * 每个模型的加载/停止/更新/卸载按目标模型状态保护（仅全局同一时刻一个装载/卸载操作）。
 */
import { appService } from '../service/AppService';
import { engineService } from '../service/EngineService';
import { communityClient } from '../service/CommunityClient';
import { downloadManager, isActiveDownloadState } from '../service/DownloadManager';
import {
  SCENE_COMMUNITY, SCENE_DOWNLOAD, SCENE_LOAD, explainError, ErrorExplanation
} from '../service/ErrorCatalog';
import { requiredBytes } from '../service/StorageSpace';
import { currentDeviceCode } from '../service/Platform';
import {
  DownloadTask, MarketModelItem, ModelEntry, ModelFileItem, ModelSource, ModelState
} from '../model/Types';
import {
  filesForMachine, isModelAllowed, isSameMachineVersion, parsePackageInfo, pickReadyModelId,
  sortedInstallableFiles, stripZipSuffix, versionLabel
} from '../model/ModelPolicy';
import {
  formatBytes, formatBytesPrecise, formatDuration, formatPercent, formatProgressDetail
} from '../model/Format';
import { Elevation, Layout, Radius, Space, Type, Weight } from './ui/Theme';
import { AppButton, AppButtonSize, AppButtonVariant, PillBadge, EmptyState, InlineNotice, PageHeader } from './ui/UiKit';
import { AppButtonKind, ModalFooter, ModalFrame } from './ui/Modal';
import { AppIcon, IconView } from './ui/Icons';
import { Tone } from './ui/Tone';
import { toast } from './ui/Dialogs';

interface CommunityRow {
  item: MarketModelItem;
  files: ModelFileItem[];
  fileError: string;
}

function errorText(err: Error): string {
  return err.message !== undefined && err.message.length > 0 ? err.message : `${err}`;
}

@Component
export struct ModelsPage {
  @StorageLink('modelsTab') tab: number = 1;
  @State models: ModelEntry[] = [];
  @State tasks: DownloadTask[] = [];
  @State loadedIds: string[] = [];
  @State defaultId: string = '';
  @State loadedName: string = '';
  @State loadedMeta: string = '';
  @State loadedCount: number = 0;
  @State loadedNames: string = '';
  @State busyIds: string[] = [];
  @State transitioning: boolean = false;
  @State transitionKind: string = '';
  @State transitionModelId: string = '';
  @State transitionModel: string = '';
  @State transitionText: string = '';
  @State busy: boolean = false;
  @State readyId: string = '';
  @State readyName: string = '';
  @State readyMeta: string = '';
  @State readyHasUpdate: boolean = false;
  @State failedId: string = '';
  @State failedName: string = '';
  @State failedRaw: string = '';
  @State noticeTitle: string = '';
  @State noticeMessage: string = '';
  @State noticeDetail: string = '';
  @State communityRows: CommunityRow[] = [];
  @State communityState: string = 'loading';
  @State communityError: string = '';
  @State startingIds: string[] = [];
  @State contentW: number = 1000;

  // 版本选择弹层
  @State versionOpen: boolean = false;
  @State vItemName: string = '';
  @State vFiles: ModelFileItem[] = [];
  @State vIndex: number = 0;
  @State vSubmitting: boolean = false;
  @State vUpdating: boolean = false;
  @State vCurrentText: string = '';
  @State vReloadNote: boolean = false;
  // 卸载确认弹层
  @State uninstallOpen: boolean = false;
  @State uName: string = '';
  @State uSizeText: string = '';
  @State uLoaded: boolean = false;
  @State uProcessing: boolean = false;
  @State uError: string = '';

  onOpenChat: () => void = () => {
  };

  private vItem: MarketModelItem | null = null;
  private vExisting: ModelEntry | null = null;
  private uEntry: ModelEntry | null = null;
  private latestByModel: Map<string, string> = new Map<string, string>();
  private communityRunId: number = 0;
  private alive: boolean = true;
  private timerId: number = -1;

  aboutToAppear(): void {
    this.alive = true;
    if (appService.models().length === 0) {
      this.tab = 1;
    }
    this.refreshRuntime();
    this.loadCommunity();
    this.timerId = setInterval(() => {
      this.refreshRuntime();
    }, 500);
  }

  aboutToDisappear(): void {
    this.alive = false;
    if (this.timerId >= 0) {
      clearInterval(this.timerId);
      this.timerId = -1;
    }
  }

  // ── 状态刷新 ───────────────────────────────────────────────────────────

  private refreshRuntime(): void {
    const loadedList: ModelEntry[] = appService.loadedModels();
    const defaultModel: ModelEntry | null = loadedList.length > 0 ? loadedList[0] : null;
    this.loadedIds = appService.loadedModelIds();
    this.defaultId = appService.defaultModelId();
    this.loadedCount = loadedList.length;
    const names: string[] = [];
    const busyIds: string[] = [];
    for (const item of loadedList) {
      names.push(item.name);
      if (engineService.isModelBusy(item.id)) {
        busyIds.push(item.id);
      }
    }
    this.loadedNames = names.join('、');
    this.busyIds = busyIds;

    const list: ModelEntry[] = appService.models().slice();
    // 默认模型在前，其余已加载模型按装载顺序，未加载模型按安装时间倒序
    list.sort((a: ModelEntry, b: ModelEntry) => {
      const ai: number = this.loadedIds.indexOf(a.id);
      const bi: number = this.loadedIds.indexOf(b.id);
      if (ai >= 0 && bi >= 0) {
        return ai - bi;
      }
      if (ai >= 0) {
        return -1;
      }
      if (bi >= 0) {
        return 1;
      }
      return b.installedAt - a.installedAt;
    });
    this.models = list;
    this.tasks = downloadManager.list().slice();

    this.busy = busyIds.length > 0;
    this.transitioning = engineService.isTransitioning();
    if (this.transitioning) {
      const info = engineService.transitionInfo();
      this.transitionKind = info.kind;
      this.transitionModelId = info.modelId;
      this.transitionModel = info.modelName;
      this.transitionText = info.text;
    } else {
      this.transitionKind = '';
      this.transitionModelId = '';
      this.transitionModel = '';
      this.transitionText = '';
    }

    if (defaultModel !== null) {
      this.loadedName = defaultModel.name;
      const loadMs: number = engineService.loadDurationMs(defaultModel.id);
      const timePart: string = loadMs > 0 ? ` · 加载耗时 ${formatDuration(loadMs)}` : '';
      this.loadedMeta = `${formatBytes(defaultModel.size)} · ${this.sourceLabel(defaultModel)}${timePart}`;
    } else {
      this.loadedName = '';
      this.loadedMeta = '';
    }

    // 待运行 Hero：仅在没有任何已加载模型时展示。上次成功加载优先（停止后仍保留），
    // 其次本地模型，再按新安装顺序；最近加载失败的模型排在最后，避免把用户刚失败的对象再次推荐。
    const failedKey: string = appService.lastFailedModelId();
    if (loadedList.length === 0) {
      const readyId: string = pickReadyModelId(list, '', appService.lastLoadedModelId(), failedKey,
        appService.failedModelIds());
      const ready: ModelEntry | null = readyId.length > 0 ? this.findModel(readyId) : null;
      if (ready !== null) {
        this.readyId = ready.id;
        this.readyName = ready.name;
        this.readyMeta = this.myModelMeta(ready);
        this.readyHasUpdate = this.updateAvailable(ready);
      } else {
        this.readyId = '';
        this.readyName = '';
        this.readyMeta = '';
        this.readyHasUpdate = false;
      }
    } else {
      this.readyId = '';
      this.readyName = '';
      this.readyMeta = '';
      this.readyHasUpdate = false;
    }

    if (failedKey.length > 0) {
      const failed: ModelEntry | null = this.findModel(failedKey);
      if (failed !== null) {
        this.failedId = failed.id;
        this.failedName = failed.name;
        this.failedRaw = failed.lastError;
      } else {
        this.failedId = '';
      }
    } else {
      this.failedId = '';
      this.failedName = '';
      this.failedRaw = '';
    }

    // 任务一旦真正出现，就不再需要“正在启动”的占位锁
    if (this.startingIds.length > 0) {
      this.startingIds = this.startingIds.filter((id: string) => this.activeTaskFor(id) === null);
    }
  }

  private findModel(id: string): ModelEntry | null {
    for (const entry of this.models) {
      if (entry.id === id) {
        return entry;
      }
    }
    return null;
  }

  private taskFor(id: string): DownloadTask | null {
    for (const task of this.tasks) {
      if (task.id === id) {
        return task;
      }
    }
    return null;
  }

  private activeTaskFor(id: string): DownloadTask | null {
    const task: DownloadTask | null = this.taskFor(id);
    return task !== null && isActiveDownloadState(task.state) ? task : null;
  }

  /** 该模型自身是否有进行中的下载/安装任务（不影响其它模型并行下载） */
  private downloadLockedFor(id: string): boolean {
    return this.activeTaskFor(id) !== null || this.startingIds.indexOf(id) >= 0;
  }

  private clearStarting(id: string): void {
    this.startingIds = this.startingIds.filter((value: string) => value !== id);
  }

  private sourceLabel(entry: ModelEntry): string {
    return entry.source === ModelSource.LOCAL ? '本地模型' : 'Matrix社区';
  }

  private versionText(entry: ModelEntry): string {
    if (entry.source === ModelSource.LOCAL) {
      return '本地导入';
    }
    return versionLabel(entry.version);
  }

  private updateAvailable(entry: ModelEntry): boolean {
    return entry.source === ModelSource.COMMUNITY && entry.latestVersion.length > 0 &&
      entry.latestVersion !== entry.version && isSameMachineVersion(entry.version, entry.latestVersion);
  }

  private descOf(entry: ModelEntry): string {
    if (entry.source === ModelSource.LOCAL) {
      return '安装在本机的模型，不参与社区更新';
    }
    if (entry.description.length > 0 && entry.description !== entry.name) {
      return entry.description;
    }
    return '来自Matrix社区的模型';
  }

  private descOfItem(item: MarketModelItem): string {
    if (item.description.length > 0 && item.description !== item.name) {
      return item.description;
    }
    if (item.categories.length > 0) {
      return item.categories.join(' / ');
    }
    return '来自Matrix社区';
  }

  private myModelMeta(entry: ModelEntry): string {
    let base: string;
    if (entry.source === ModelSource.LOCAL) {
      // “本地模型 · 本地导入”重复，安装本机的模型只需表明来源
      base = `${formatBytes(entry.size)} · 本地模型`;
    } else {
      base = `${formatBytes(entry.size)} · Matrix社区 · ${versionLabel(entry.version)}`;
    }
    if (this.isLoadedId(entry.id)) {
      const loadMs: number = engineService.loadDurationMs(entry.id);
      if (loadMs > 0) {
        return `${base} · 加载耗时 ${formatDuration(loadMs)}`;
      }
    }
    return base;
  }

  private communityMeta(item: MarketModelItem, files: ModelFileItem[]): string {
    if (files.length === 0) {
      return '暂无可下载版本';
    }
    const latest: ModelFileItem = files[0];
    const datePart: string = item.updateTime.length >= 10 ? ` · 更新于 ${item.updateTime.substring(0, 10)}` : '';
    return `最新 ${formatBytesPrecise(latest.size)} · ${files.length} 个版本${datePart}`;
  }

  private isLoadedId(id: string): boolean {
    return this.loadedIds.indexOf(id) >= 0;
  }

  private isDefaultId(id: string): boolean {
    return this.defaultId.length > 0 && this.defaultId === id;
  }

  private modelBusy(id: string): boolean {
    return this.busyIds.indexOf(id) >= 0;
  }

  private transitionFor(id: string): boolean {
    return this.transitioning && this.transitionModelId === id;
  }

  /** 过渡期间是否仍有其他模型在提供服务：装载时已加载模型都保留；停止时需多于 1 个已加载模型 */
  private otherModelsRunning(): boolean {
    if (!this.transitioning) {
      return false;
    }
    if (this.transitionKind === 'unloading') {
      return this.loadedCount > 1;
    }
    return this.loadedCount > 0;
  }

  /** 全局同一时刻仅一个装载/卸载操作：加载按钮在任意过渡期间禁用 */
  private canLoadEntry(entry: ModelEntry): boolean {
    if (this.transitioning) {
      return false;
    }
    return entry.state !== ModelState.LOADING && entry.state !== ModelState.UNLOADING;
  }

  /** 停止只受目标模型自身的在飞请求与全局过渡影响，其他模型在推理不影响停止本模型 */
  private canStopEntry(entry: ModelEntry): boolean {
    return !this.transitioning && !this.modelBusy(entry.id);
  }

  /** 更新：任意装载/卸载过渡、目标模型自身忙/下载中时禁用；其他模型忙不影响更新目标模型 */
  private canUpdateEntry(entry: ModelEntry): boolean {
    if (this.transitioning || this.downloadLockedFor(entry.id) || this.modelBusy(entry.id)) {
      return false;
    }
    return true;
  }

  /** 卸载：目标模型自身忙/过渡时禁用；已加载目标在任意过渡期间禁用（需先停止） */
  private canUninstallEntry(entry: ModelEntry): boolean {
    if (this.transitionFor(entry.id) || this.modelBusy(entry.id)) {
      return false;
    }
    if (this.isLoadedId(entry.id)) {
      return !this.transitioning;
    }
    return true;
  }

  private canOpenDownload(existing: ModelEntry | null): boolean {
    if (existing === null) {
      return true;
    }
    return this.canUpdateEntry(existing);
  }

  private runtimeKey(): string {
    return `${this.loadedIds.join(',')}|${this.defaultId}|${this.busyIds.join(',')}|` +
      `${this.transitioning}|${this.transitionModelId}`;
  }

  private myRowKey(entry: ModelEntry): string {
    const task: DownloadTask | null = this.taskFor(entry.id);
    const pct: number = task !== null && task.totalBytes > 0
      ? Math.floor(task.downloadedBytes * 100 / task.totalBytes) : 0;
    return `${entry.id}|${entry.state}|${entry.version}|${entry.latestVersion}|${this.runtimeKey()}|` +
      `${this.failedId === entry.id}|${this.canLoadEntry(entry)}|${this.canStopEntry(entry)}|` +
      `${this.canUpdateEntry(entry)}|${this.canUninstallEntry(entry)}|` +
      `${this.downloadLockedFor(entry.id)}|${task !== null ? task.state : ''}|${task !== null ? task.error : ''}|${pct}`;
  }

  private communityKey(row: CommunityRow): string {
    const installed: ModelEntry | null = this.findModel(row.item.id);
    const task: DownloadTask | null = this.taskFor(row.item.id);
    const pct: number = task !== null && task.totalBytes > 0
      ? Math.floor(task.downloadedBytes * 100 / task.totalBytes) : 0;
    const updateEnabled: boolean = installed !== null ? this.canUpdateEntry(installed) : true;
    return `${row.item.id}|${installed !== null ? installed.version : ''}|${installed !== null ? installed.latestVersion : ''}|` +
      `${row.fileError.length > 0 ? 'err' : 'ok'}|${this.runtimeKey()}|${updateEnabled}|${this.downloadLockedFor(row.item.id)}|` +
      `${task !== null ? task.state : ''}|${task !== null ? task.error : ''}|${pct}`;
  }

  // ── 社区加载 ───────────────────────────────────────────────────────────

  private async loadCommunity(): Promise<void> {
    const runId: number = ++this.communityRunId;
    this.communityState = 'loading';
    this.communityError = '';
    const res = await communityClient.listAllModels();
    if (runId !== this.communityRunId || !this.alive) {
      return;
    }
    if (!res.ok) {
      const exp: ErrorExplanation = explainError(res.message, SCENE_COMMUNITY);
      if (this.communityRows.length > 0) {
        // 已有列表时刷新失败不清空内容，仅提示
        this.communityState = 'ready';
        toast(exp.title);
      } else {
        this.communityState = 'error';
        this.communityError = res.message;
      }
      return;
    }
    const visible: MarketModelItem[] = [];
    for (const item of res.items) {
      if (isModelAllowed(item)) {
        visible.push(item);
      }
    }
    const rows: CommunityRow[] = [];
    const latestMap: Map<string, string> = new Map<string, string>();
    const deviceCode: string = currentDeviceCode();
    if (deviceCode.length === 0) {
      console.warn('DockModels model device code unavailable; showing all versions');
    }
    for (const item of visible) {
      const filesRes = await communityClient.listFiles(item.enName);
      if (runId !== this.communityRunId || !this.alive) {
        return;
      }
      if (filesRes.ok) {
        const sorted: ModelFileItem[] = sortedInstallableFiles(filesForMachine(filesRes.files, deviceCode));
        rows.push({ item: item, files: sorted, fileError: '' });
        latestMap.set(item.id, sorted.length > 0 ? stripZipSuffix(sorted[0].name) : '');
      } else {
        rows.push({ item: item, files: [], fileError: filesRes.message });
      }
    }
    if (runId !== this.communityRunId || !this.alive) {
      return;
    }
    this.communityRows = rows;
    this.latestByModel = latestMap;
    appService.syncLatestVersions(visible, latestMap);
    this.communityState = 'ready';
    this.refreshRuntime();
  }

  // ── 加载 / 停止 / 重试 ─────────────────────────────────────────────────

  private loadEntry(entry: ModelEntry): void {
    if (this.transitioning) {
      toast('引擎正在加载或停止模型，请稍候');
      return;
    }
    appService.loadModel(entry).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (!ok) {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '模型加载失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.refreshRuntime();
    });
  }

  private stopEntry(entry: ModelEntry): void {
    if (this.transitioning) {
      toast('引擎正在加载或停止模型，请稍候');
      return;
    }
    if (this.modelBusy(entry.id)) {
      toast('模型正在处理请求，请稍候再停止');
      return;
    }
    appService.unloadModel(entry).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (!ok) {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '停止模型失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (this.alive) {
        toast(errorText(err));
        this.refreshRuntime();
      }
    });
  }

  private stopAllLoaded(): void {
    if (this.transitioning) {
      toast('引擎正在加载或停止模型，请稍候');
      return;
    }
    appService.unloadAllModels().then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (!ok) {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '停止模型失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (this.alive) {
        toast(errorText(err));
        this.refreshRuntime();
      }
    });
  }

  private setDefault(entry: ModelEntry): void {
    appService.setDefaultModel(entry.id).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      if (ok) {
        toast(`已将 ${entry.name} 设为默认模型`);
      } else {
        toast(appService.lastActionError().length > 0 ? appService.lastActionError() : '设置默认模型失败');
      }
      this.refreshRuntime();
    }).catch((err: Error) => {
      if (this.alive) {
        toast(errorText(err));
        this.refreshRuntime();
      }
    });
  }

  private retryLoad(): void {
    const entry: ModelEntry | null = this.findModel(this.failedId);
    if (entry !== null) {
      this.loadEntry(entry);
    }
  }

  // ── 版本选择弹层 ───────────────────────────────────────────────────────

  private openDownload(row: CommunityRow): void {
    if (row.fileError.length > 0) {
      toast('版本信息获取失败，请刷新后重试');
      return;
    }
    if (row.files.length === 0) {
      toast('该模型暂无可下载版本');
      return;
    }
    const existing: ModelEntry | null = this.findModel(row.item.id);
    if (existing !== null && !this.updateAvailable(existing)) {
      toast('该模型已是最新版本');
      return;
    }
    if (this.downloadLockedFor(row.item.id)) {
      toast('该模型正在下载，请先等待完成或取消后再试');
      return;
    }
    if (existing !== null && !this.canOpenDownload(existing)) {
      if (this.modelBusy(existing.id)) {
        toast('模型正在处理请求，请稍后再更新');
      } else {
        toast('引擎正在加载或停止模型，请稍候');
      }
      return;
    }
    this.vItem = row.item;
    this.vExisting = existing;
    this.vItemName = row.item.name;
    this.vFiles = sortedInstallableFiles(row.files);
    this.vIndex = 0;
    this.vUpdating = existing !== null;
    this.vCurrentText = existing !== null ? versionLabel(existing.version) : '';
    this.vReloadNote = existing !== null && this.isLoadedId(existing.id);
    this.vSubmitting = false;
    this.versionOpen = true;
  }

  private closeVersion(): void {
    if (this.vSubmitting) {
      return;
    }
    this.versionOpen = false;
  }

  private confirmVersion(): void {
    if (this.vSubmitting) {
      return;
    }
    if (this.vItem === null || this.vFiles.length === 0 || this.vIndex < 0 || this.vIndex >= this.vFiles.length) {
      return;
    }
    const item: MarketModelItem = this.vItem;
    const file: ModelFileItem = this.vFiles[this.vIndex];
    const existing: ModelEntry | null = this.vExisting;
    this.vSubmitting = true;
    this.versionOpen = false;
    if (this.startingIds.indexOf(item.id) < 0) {
      this.startingIds = this.startingIds.concat([item.id]);
    }
    this.refreshRuntime();
    void this.runInstall(item, file, existing);
  }

  private async runInstall(item: MarketModelItem, file: ModelFileItem, existing: ModelEntry | null): Promise<void> {
    try {
      const entry: ModelEntry = await appService.installModel(item, file, existing);
      if (!this.alive) {
        return;
      }
      this.clearStarting(item.id);
      const latest: string | undefined = this.latestByModel.get(item.id);
      if (latest !== undefined) {
        appService.setLatestVersion(entry.id, latest);
      }
      this.vSubmitting = false;
      this.clearNotice();
      if (existing === null) {
        this.tab = 0;
        toast('模型已安装，可加载运行');
      } else {
        toast('模型已更新');
      }
      this.refreshRuntime();
    } catch (err) {
      if (!this.alive) {
        return;
      }
      this.clearStarting(item.id);
      this.vSubmitting = false;
      const raw: string = errorText(err as Error);
      const exp: ErrorExplanation = explainError(raw, SCENE_DOWNLOAD);
      this.noticeTitle = exp.title;
      this.noticeMessage = exp.advice;
      this.noticeDetail = exp.technical;
      toast(exp.title);
      this.refreshRuntime();
    }
  }

  private failureMessage(error: string): string {
    if (error.length === 0) {
      return '请重试';
    }
    const exp: ErrorExplanation = explainError(error, SCENE_DOWNLOAD);
    return exp.advice.length > 0 ? exp.advice : '请重试';
  }

  private retryFailureTask(task: DownloadTask): void {
    for (const row of this.communityRows) {
      if (row.item.id === task.id) {
        this.openDownload(row);
        return;
      }
    }
    toast('该模型当前不在可用列表中，无法重试');
  }

  private dismissTask(task: DownloadTask): void {
    downloadManager.dismiss(task.id);
    this.refreshRuntime();
  }

  private pauseTask(task: DownloadTask): void {
    downloadManager.pause(task.id);
    this.refreshRuntime();
  }

  private resumeTask(task: DownloadTask): void {
    downloadManager.resume(task.id);
    this.refreshRuntime();
  }

  private cancelTask(task: DownloadTask): void {
    downloadManager.cancel(task.id);
    this.refreshRuntime();
  }

  // ── 卸载确认弹层 ───────────────────────────────────────────────────────

  private openUninstall(entry: ModelEntry): void {
    if (!this.canUninstallEntry(entry)) {
      if (this.modelBusy(entry.id)) {
        toast('模型正在处理请求，请稍后再卸载');
      } else {
        toast('引擎正在加载或停止模型，请稍候');
      }
      return;
    }
    if (this.taskFor(entry.id) !== null) {
      toast('该模型有下载任务进行中，请先处理任务');
      return;
    }
    this.uEntry = entry;
    this.uName = entry.name;
    this.uSizeText = formatBytes(entry.size);
    this.uLoaded = this.isLoadedId(entry.id);
    this.uProcessing = false;
    this.uError = '';
    this.uninstallOpen = true;
  }

  private closeUninstall(): void {
    if (this.uProcessing) {
      return;
    }
    this.uninstallOpen = false;
  }

  private confirmUninstall(): void {
    if (this.uProcessing || this.uEntry === null) {
      return;
    }
    const entry: ModelEntry = this.uEntry;
    this.uProcessing = true;
    this.uError = '';
    appService.removeModel(entry).then((ok: boolean) => {
      if (!this.alive) {
        return;
      }
      this.uProcessing = false;
      if (ok) {
        this.uninstallOpen = false;
        toast(`已卸载 ${entry.name}`);
        this.clearNotice();
        this.refreshRuntime();
        if (this.models.length === 0) {
          this.tab = 1;
        }
      } else {
        const exp: ErrorExplanation = explainError(appService.lastActionError(), 'general');
        this.uError = `${exp.title}：${exp.advice}`;
        this.refreshRuntime();
      }
    }).catch((err: Error) => {
      if (!this.alive) {
        return;
      }
      this.uProcessing = false;
      const exp: ErrorExplanation = explainError(errorText(err), 'general');
      this.uError = `${exp.title}：${exp.advice}`;
      this.refreshRuntime();
    });
  }

  private clearNotice(): void {
    this.noticeTitle = '';
    this.noticeMessage = '';
    this.noticeDetail = '';
  }

  // ── UI：Hero ──────────────────────────────────────────────────────────

  @Builder
  hero() {
    if (this.transitioning) {
      this.heroTransition();
    } else if (this.loadedCount > 0) {
      this.heroRunning();
    } else if (this.readyId.length > 0) {
      this.heroReady();
    } else {
      this.heroEmpty();
    }
  }

  @Builder
  heroTransition() {
    Row() {
      Column() {
        Row() {
          LoadingProgress()
            .width(18)
            .height(18)
            .color($r('app.color.hero_text'))
            .margin({ right: Space.xs })
          Text(this.transitionKind === 'unloading' ? '正在停止模型' : '正在加载模型')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.hero_text'))
            .fontWeight(Weight.emphasis)
        }
        .alignItems(VerticalAlign.Center)

        Text(this.transitionModel.length > 0 ? this.transitionModel : '模型')
          .fontSize(Type.heroTitleSize)
          .lineHeight(Type.heroTitleLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.hero_text'))
          .margin({ top: Space.xs })
          .maxLines(2)

        Text(this.transitionText.length > 0 ? this.transitionText : '正在准备…')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.hero_text_soft'))
          .margin({ top: Space.sm })

        Text(this.transitionKind === 'unloading'
          ? '正在释放模型占用的资源，请稍候。'
          : '正在准备模型，通常需要几秒；期间请勿关闭应用。')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.hero_text_soft'))
          .margin({ top: Space.xs })
        if (this.otherModelsRunning()) {
          Text('其他已加载模型继续提供服务。')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.hero_text_soft'))
            .margin({ top: Space.xxs })
        }
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)
    }
    .width('100%')
    .padding(Space.xl)
    .linearGradient({
      angle: 115,
      colors: [[$r('app.color.hero_start'), 0.0], [$r('app.color.hero_end'), 1.0]]
    })
    .borderRadius(Radius.xxl)
    .shadow(Elevation.hero)
  }

  @Builder
  heroRunning() {
    Row() {
      Column() {
        Text(this.loadedCount > 1 ? `默认模型 · 同时运行 ${this.loadedCount} 个模型` : '当前运行')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.hero_text_soft'))
          .fontWeight(Weight.emphasis)
        Text(this.loadedName)
          .fontSize(Type.heroTitleSize)
          .lineHeight(Type.heroTitleLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.hero_text'))
          .margin({ top: Space.xxs })
          .maxLines(2)
        Text(this.loadedMeta)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.hero_text_soft'))
          .margin({ top: Space.xs })
          .maxLines(2)
        if (this.loadedCount > 1) {
          Text(`同时运行：${this.loadedNames}`)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.hero_text_soft'))
            .margin({ top: Space.xxs })
            .maxLines(2)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
        }

        Row() {
          AppButton({
            label: '开始对话',
            variant: AppButtonVariant.HERO_PRIMARY,
            buttonSize: AppButtonSize.MD,
            icon: AppIcon.CHAT,
            onTap: () => {
              this.onOpenChat();
            }
          })
            .margin({ right: Space.xs })
          AppButton({
            label: this.loadedCount > 1 ? '全部停止' : '停止运行',
            variant: AppButtonVariant.HERO_SECONDARY,
            buttonSize: AppButtonSize.MD,
            icon: AppIcon.STOP,
            enabledState: this.loadedCount > 1
              ? (!this.busy && !this.transitioning)
              : (this.defaultId.length > 0 && !this.modelBusy(this.defaultId) && !this.transitioning),
            onTap: () => {
              if (this.loadedCount > 1) {
                this.stopAllLoaded();
              } else {
                const entry: ModelEntry | null = this.findModel(this.defaultId);
                if (entry !== null) {
                  this.stopEntry(entry);
                }
              }
            }
          })
        }
        .margin({ top: Space.lg })

        if (this.busy) {
          Text('有模型正在处理请求，完成前不能停止或更新该模型；其他模型可继续对话。')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.hero_text_soft'))
            .margin({ top: Space.sm })
        } else if (this.loadedCount > 1) {
          Text('可在下方「我的模型」中逐个停止或设为默认模型。')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.hero_text_soft'))
            .margin({ top: Space.sm })
        }
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)

      if (this.contentW >= 860) {
        Image($r('app.media.brand_mark'))
          .width(132)
          .height(132)
          .opacity(0.22)
          .rotate({ angle: -8 })
          .margin({ left: Space.lg })
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding(Space.xl)
    .linearGradient({
      angle: 115,
      colors: [[$r('app.color.hero_start'), 0.0], [$r('app.color.hero_end'), 1.0]]
    })
    .borderRadius(Radius.xxl)
    .shadow(Elevation.hero)
  }

  @Builder
  heroReady() {
    Row() {
      Column() {
        IconView({ icon: AppIcon.MODELS, iconSize: 24, color: $r('app.color.brand') })
      }
      .width(52)
      .height(52)
      .borderRadius(16)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.md })

      Column() {
        Row() {
          Text('准备运行')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .fontWeight(Weight.emphasis)
          if (this.readyHasUpdate) {
            PillBadge({ label: '有更新', tone: Tone.WARNING })
              .margin({ left: Space.xs })
          }
        }
        .alignItems(VerticalAlign.Center)
        Text(this.readyName)
          .fontSize(Type.headingSize)
          .lineHeight(Type.headingLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.text_primary'))
          .margin({ top: Space.xxs })
          .maxLines(2)
        Text(this.readyMeta)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .maxLines(2)
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      AppButton({
        label: '加载运行',
        variant: AppButtonVariant.PRIMARY,
        buttonSize: AppButtonSize.MD,
        icon: AppIcon.PLAY,
        enabledState: !this.transitioning,
        onTap: () => {
          const entry: ModelEntry | null = this.findModel(this.readyId);
          if (entry !== null) {
            this.loadEntry(entry);
          }
        }
      })
        .margin({ left: Space.md })
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding(Space.xl)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
  }

  @Builder
  heroEmpty() {
    Row() {
      Column() {
        IconView({ icon: AppIcon.SPARK, iconSize: 24, color: $r('app.color.brand') })
      }
      .width(52)
      .height(52)
      .borderRadius(16)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.md })

      Column() {
        Text('先下载一个模型')
          .fontSize(Type.headingSize)
          .lineHeight(Type.headingLine)
          .fontWeight(Weight.emphasis)
          .fontColor($r('app.color.text_primary'))
        Text('从下方模型社区选择并下载，然后加载运行、对话，或接入 WorkBuddy 等应用。可以同时加载多个模型，并在「我的模型」中分别停止或设为默认；模型能否运行取决于当前设备与系统版本的兼容性。')
          .fontSize(Type.bodySize)
          .lineHeight(Type.bodyLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding(Space.xl)
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xxl)
  }

  @Builder
  notices() {
    if (this.noticeTitle.length > 0) {
      InlineNotice({
        tone: Tone.DANGER,
        title: this.noticeTitle,
        message: this.noticeMessage,
        detail: this.noticeDetail,
        actionLabel: '知道了',
        onAction: () => {
          this.clearNotice();
        }
      })
        .margin({ top: Space.md })
    } else if (this.failedId.length > 0) {
      InlineNotice({
        tone: Tone.DANGER,
        title: `${this.failedName} 无法运行`,
        message: `${explainError(this.failedRaw, SCENE_LOAD).title}。${explainError(this.failedRaw, SCENE_LOAD).advice}`,
        detail: this.failedRaw,
        actionLabel: '重试',
        onAction: () => {
          this.retryLoad();
        }
      })
        .margin({ top: Space.md })
    }
  }

  // ── UI：分段与列表 ─────────────────────────────────────────────────────

  @Builder
  segmentMy() {
    Row() {
      Text('我的模型')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor(this.tab === 0 ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
      Text(`${this.models.length}`)
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor(this.tab === 0 ? $r('app.color.brand') : $r('app.color.text_tertiary'))
        .margin({ left: Space.xxs })
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.tab === 0 ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.tab === 0 ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.BUTTON)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.tab === 0)
    .accessibilityText(`我的模型，共 ${this.models.length} 个`)
    .onClick(() => {
      this.tab = 0;
    })
  }

  @Builder
  segmentCommunity() {
    Row() {
      Text('模型社区')
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontWeight(Weight.emphasis)
        .fontColor(this.tab === 1 ? $r('app.color.text_primary') : $r('app.color.text_secondary'))
      if (this.communityState === 'ready') {
        Text(`${this.communityRows.length}`)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor(this.tab === 1 ? $r('app.color.brand') : $r('app.color.text_tertiary'))
          .margin({ left: Space.xxs })
      }
    }
    .constraintSize({ minHeight: Layout.buttonSm })
    .padding({ left: Space.sm, right: Space.sm })
    .borderRadius(Radius.sm)
    .backgroundColor(this.tab === 1 ? $r('app.color.bg_surface') : Color.Transparent)
    .border({ width: this.tab === 1 ? 1 : 0, color: $r('app.color.border') })
    .alignItems(VerticalAlign.Center)
    .accessibilityRole(AccessibilityRoleType.BUTTON)
    .accessibilityGroup(true)
    .accessibilityLevel('yes')
    .accessibilitySelected(this.tab === 1)
    .accessibilityText('模型社区')
    .onClick(() => {
      this.tab = 1;
    })
  }

  @Builder
  tabsRow() {
    Row() {
      Row() {
        this.segmentMy()
        this.segmentCommunity()
      }
      .padding(4)
      .backgroundColor($r('app.color.bg_surface_alt'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.lg)

      Blank()

      if (this.tab === 1) {
        AppButton({
          label: '刷新',
          variant: AppButtonVariant.GHOST,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.REFRESH,
          loading: this.communityState === 'loading',
          enabledState: this.communityState !== 'loading',
          onTap: () => {
            this.loadCommunity();
          }
        })
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .margin({ top: Space.xl, bottom: Space.md })
  }

  @Builder
  myModelRow(entry: ModelEntry) {
    Row() {
      Column() {
        IconView({ icon: AppIcon.MODELS, iconSize: 22, color: $r('app.color.brand') })
      }
      .width(Layout.modelTile)
      .height(Layout.modelTile)
      .borderRadius(14)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.md })

      Column() {
        Row() {
          Text(entry.name)
            .fontSize(Type.titleSize)
            .lineHeight(Type.titleLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
            .maxLines(2)
            .layoutWeight(1)
          Row() {
            if (this.isLoadedId(entry.id) && entry.state !== ModelState.UNLOADING) {
              PillBadge({ label: '运行中', tone: Tone.SUCCESS })
            }
            if (this.isDefaultId(entry.id)) {
              PillBadge({ label: '默认', tone: Tone.BRAND })
                .margin({ left: Space.xxs })
            }
            if (entry.state === ModelState.LOADING) {
              PillBadge({ label: '加载中', tone: Tone.BRAND })
                .margin({ left: Space.xxs })
            }
            if (entry.state === ModelState.UNLOADING) {
              PillBadge({ label: '停止中', tone: Tone.WARNING })
                .margin({ left: Space.xxs })
            }
            if (this.updateAvailable(entry)) {
              PillBadge({ label: '有更新', tone: Tone.WARNING })
                .margin({ left: Space.xxs })
            }
            if (entry.state === ModelState.ERROR) {
              PillBadge({ label: '加载失败', tone: Tone.DANGER })
                .margin({ left: Space.xxs })
            }
          }
          .margin({ left: Space.xs })
          .alignItems(VerticalAlign.Center)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)

        Text(this.descOf(entry))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .width('100%')
        Text(this.myModelMeta(entry))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .width('100%')
        if (this.modelBusy(entry.id) && this.isLoadedId(entry.id)) {
          Text('正在处理请求，暂不能停止、更新或卸载')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.warning'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
        }
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      if (entry.state === ModelState.LOADING || entry.state === ModelState.UNLOADING) {
        Row() {
          LoadingProgress()
            .width(16)
            .height(16)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text(entry.state === ModelState.LOADING ? '正在加载…' : '正在停止…')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      } else if (this.isLoadedId(entry.id)) {
        Row() {
          if (!this.isDefaultId(entry.id)) {
            AppButton({
              label: '设为默认',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.CHECK,
              onTap: () => {
                this.setDefault(entry);
              }
            })
              .margin({ right: Space.xs })
          }
          if (this.updateAvailable(entry)) {
            AppButton({
              label: '更新',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.DOWNLOAD,
              enabledState: this.canUpdateEntry(entry),
              onTap: () => {
                const row: CommunityRow | null = this.communityRowFor(entry.id);
                if (row !== null) {
                  this.openDownload(row);
                }
              }
            })
              .margin({ right: Space.xs })
          }
          AppButton({
            label: '停止',
            variant: AppButtonVariant.SECONDARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.STOP,
            enabledState: this.canStopEntry(entry),
            onTap: () => {
              this.stopEntry(entry);
            }
          })
            .margin({ right: Space.xs })
          AppButton({
            label: '卸载',
            variant: AppButtonVariant.GHOST_DANGER,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: this.canUninstallEntry(entry),
            onTap: () => {
              this.openUninstall(entry);
            }
          })
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      } else if (entry.state === ModelState.ERROR) {
        Row() {
          AppButton({
            label: '重试',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.REFRESH,
            enabledState: this.canLoadEntry(entry),
            onTap: () => {
              this.loadEntry(entry);
            }
          })
            .margin({ right: Space.xs })
          if (this.updateAvailable(entry)) {
            AppButton({
              label: '更新',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.DOWNLOAD,
              enabledState: this.canUpdateEntry(entry),
              onTap: () => {
                const row: CommunityRow | null = this.communityRowFor(entry.id);
                if (row !== null) {
                  this.openDownload(row);
                }
              }
            })
              .margin({ right: Space.xs })
          }
          AppButton({
            label: '卸载',
            variant: AppButtonVariant.GHOST_DANGER,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: this.canUninstallEntry(entry),
            onTap: () => {
              this.openUninstall(entry);
            }
          })
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      } else {
        Row() {
          AppButton({
            label: '加载运行',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.PLAY,
            enabledState: this.canLoadEntry(entry),
            onTap: () => {
              this.loadEntry(entry);
            }
          })
            .margin({ right: Space.xs })
          if (this.updateAvailable(entry)) {
            AppButton({
              label: '更新',
              variant: AppButtonVariant.SECONDARY,
              buttonSize: AppButtonSize.SM,
              icon: AppIcon.DOWNLOAD,
              enabledState: this.canUpdateEntry(entry),
              onTap: () => {
                const row: CommunityRow | null = this.communityRowFor(entry.id);
                if (row !== null) {
                  this.openDownload(row);
                }
              }
            })
              .margin({ right: Space.xs })
          }
          AppButton({
            label: '卸载',
            variant: AppButtonVariant.GHOST_DANGER,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.TRASH,
            enabledState: this.canUninstallEntry(entry),
            onTap: () => {
              this.openUninstall(entry);
            }
          })
        }
        .margin({ left: Space.sm })
        .alignItems(VerticalAlign.Center)
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  private communityRowFor(id: string): CommunityRow | null {
    for (const row of this.communityRows) {
      if (row.item.id === id) {
        return row;
      }
    }
    return null;
  }

  @Builder
  taskRow(title: string, desc: string, meta: string, task: DownloadTask) {
    Column() {
      Row() {
        Column() {
          IconView({ icon: AppIcon.MODELS, iconSize: 22, color: $r('app.color.brand') })
        }
        .width(Layout.modelTile)
        .height(Layout.modelTile)
        .borderRadius(14)
        .backgroundColor($r('app.color.brand_soft'))
        .justifyContent(FlexAlign.Center)
        .alignItems(HorizontalAlign.Center)
        .margin({ right: Space.md })

        Column() {
          Row() {
            Text(title)
              .fontSize(Type.titleSize)
              .lineHeight(Type.titleLine)
              .fontWeight(Weight.emphasis)
              .fontColor($r('app.color.text_primary'))
              .maxLines(2)
              .layoutWeight(1)
            if (task.state === 'running') {
              PillBadge({ label: `${formatPercent(task.downloadedBytes, task.totalBytes)}`, tone: Tone.BRAND })
            } else if (task.state === 'paused') {
              PillBadge({ label: '已暂停', tone: Tone.WARNING })
            } else if (task.state === 'failed') {
              PillBadge({ label: '下载失败', tone: Tone.DANGER })
            } else {
              PillBadge({ label: '正在安装', tone: Tone.BRAND })
            }
          }
          .width('100%')
          .alignItems(VerticalAlign.Center)

          Text(desc)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
          Text(meta)
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_tertiary'))
            .margin({ top: Space.xxs })
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
        }
        .layoutWeight(1)
        .alignItems(HorizontalAlign.Start)
      }
      .width('100%')
      .alignItems(VerticalAlign.Center)

      if (task.state === 'failed') {
        Text(this.failureMessage(task.error))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.danger'))
          .margin({ top: Space.sm })
          .width('100%')
          .maxLines(3)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
        Row() {
          Blank()
          AppButton({
            label: '重试',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.REFRESH,
            onTap: () => {
              this.retryFailureTask(task);
            }
          })
            .margin({ right: Space.xs })
          AppButton({
            label: '清除',
            variant: AppButtonVariant.GHOST,
            buttonSize: AppButtonSize.SM,
            onTap: () => {
              this.dismissTask(task);
            }
          })
        }
        .width('100%')
        .margin({ top: Space.xs })
      } else if (task.state === 'extracting' || task.state === 'installing') {
        Row() {
          LoadingProgress()
            .width(16)
            .height(16)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text('正在校验并安装，请稍候…')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.sm })
      } else {
        Progress({
          value: task.downloadedBytes,
          total: task.totalBytes > 0 ? task.totalBytes : 1,
          type: ProgressType.Linear
        })
          .width('100%')
          .height(6)
          .color($r('app.color.brand'))
          .backgroundColor($r('app.color.track'))
          .margin({ top: Space.sm })
        Row() {
          Text(formatProgressDetail(task.downloadedBytes, task.totalBytes, task.speedBytesPerSec,
            task.state === 'running'))
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
            .layoutWeight(1)
            .maxLines(2)
          AppButton({
            label: task.state === 'paused' ? '继续' : '暂停',
            variant: task.state === 'paused' ? AppButtonVariant.PRIMARY : AppButtonVariant.SECONDARY,
            buttonSize: AppButtonSize.SM,
            icon: task.state === 'paused' ? AppIcon.PLAY : AppIcon.PAUSE,
            onTap: () => {
              if (task.state === 'paused') {
                this.resumeTask(task);
              } else {
                this.pauseTask(task);
              }
            }
          })
            .margin({ left: Space.xs })
          AppButton({
            label: '取消',
            variant: AppButtonVariant.GHOST,
            buttonSize: AppButtonSize.SM,
            onTap: () => {
              this.cancelTask(task);
            }
          })
            .margin({ left: Space.xxs })
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .margin({ top: Space.xs })
      }
    }
    .width('100%')
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  @Builder
  communityRowView(row: CommunityRow) {
    Row() {
      Column() {
        IconView({ icon: AppIcon.MODELS, iconSize: 22, color: $r('app.color.brand') })
      }
      .width(Layout.modelTile)
      .height(Layout.modelTile)
      .borderRadius(14)
      .backgroundColor($r('app.color.brand_soft'))
      .justifyContent(FlexAlign.Center)
      .alignItems(HorizontalAlign.Center)
      .margin({ right: Space.md })

      Column() {
        Row() {
          Text(row.item.name)
            .fontSize(Type.titleSize)
            .lineHeight(Type.titleLine)
            .fontWeight(Weight.emphasis)
            .fontColor($r('app.color.text_primary'))
            .maxLines(2)
            .layoutWeight(1)
          Row() {
            if (this.findModel(row.item.id) !== null && this.updateAvailable(this.findModel(row.item.id) as ModelEntry)) {
              PillBadge({ label: '有更新', tone: Tone.WARNING })
            }
          }
          .margin({ left: Space.xs })
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)

        Text(this.descOfItem(row.item))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .width('100%')
        Text(row.fileError.length > 0 ? '版本信息获取失败' : this.communityMeta(row.item, row.files))
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor(row.fileError.length > 0 ? $r('app.color.danger') : $r('app.color.text_tertiary'))
          .margin({ top: Space.xxs })
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .width('100%')
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      if (row.fileError.length > 0) {
        AppButton({
          label: '重试',
          variant: AppButtonVariant.SECONDARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.REFRESH,
          enabledState: this.communityState !== 'loading',
          onTap: () => {
            this.loadCommunity();
          }
        })
          .margin({ left: Space.sm })
      } else if (row.files.length === 0) {
        Text('暂无可下载版本')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_tertiary'))
          .margin({ left: Space.sm })
      } else if (this.findModel(row.item.id) !== null) {
        if (this.updateAvailable(this.findModel(row.item.id) as ModelEntry)) {
          AppButton({
            label: '更新',
            variant: AppButtonVariant.PRIMARY,
            buttonSize: AppButtonSize.SM,
            icon: AppIcon.DOWNLOAD,
            enabledState: this.canUpdateEntry(this.findModel(row.item.id) as ModelEntry),
            onTap: () => {
              this.openDownload(row);
            }
          })
            .margin({ left: Space.sm })
        } else {
          Row() {
            IconView({ icon: AppIcon.CHECK, iconSize: 14, color: $r('app.color.success') })
              .margin({ right: Space.xxs })
            Text('已安装')
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.success'))
              .fontWeight(Weight.emphasis)
          }
          .alignItems(VerticalAlign.Center)
          .margin({ left: Space.sm })
        }
      } else {
        AppButton({
          label: '下载',
          variant: AppButtonVariant.PRIMARY,
          buttonSize: AppButtonSize.SM,
          icon: AppIcon.DOWNLOAD,
          enabledState: !this.downloadLockedFor(row.item.id),
          onTap: () => {
            this.openDownload(row);
          }
        })
          .margin({ left: Space.sm })
      }
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  @Builder
  myModelsList() {
    if (this.models.length === 0) {
      Column() {
        EmptyState({
          icon: AppIcon.MODELS,
          title: '还没有安装模型',
          message: '从模型社区下载一个模型，下载完成后会自动出现在这里。',
          actionLabel: '浏览模型社区',
          onAction: () => {
            this.tab = 1;
          }
        })
      }
      .width('100%')
      .backgroundColor($r('app.color.bg_surface'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.xl)
    } else {
      ForEach(this.models, (entry: ModelEntry) => {
        if (this.taskFor(entry.id) !== null) {
          this.taskRow(entry.name, this.descOf(entry), this.myModelMeta(entry), this.taskFor(entry.id) as DownloadTask)
        } else {
          this.myModelRow(entry)
        }
      }, (entry: ModelEntry) => this.myRowKey(entry))
    }
  }

  @Builder
  communityList() {
    if (this.communityState === 'loading') {
      Column() {
        Row() {
          LoadingProgress()
            .width(16)
            .height(16)
            .color($r('app.color.brand'))
            .margin({ right: Space.xs })
          Text('正在获取社区模型…')
            .fontSize(Type.captionSize)
            .lineHeight(Type.captionLine)
            .fontColor($r('app.color.text_secondary'))
        }
        .margin({ bottom: Space.sm })
        this.skeletonRow()
        this.skeletonRow()
      }
      .width('100%')
      .alignItems(HorizontalAlign.Start)
    } else if (this.communityState === 'error') {
      Column() {
        InlineNotice({
          tone: Tone.DANGER,
          title: '无法连接模型社区',
          message: explainError(this.communityError, SCENE_COMMUNITY).advice,
          actionLabel: '重试',
          onAction: () => {
            this.loadCommunity();
          }
        })
      }
      .width('100%')
    } else if (this.communityRows.length === 0) {
      Column() {
        EmptyState({
          icon: AppIcon.SPARK,
          title: '社区暂时没有可用模型',
          message: '稍后再刷新看看。',
          actionLabel: '刷新',
          onAction: () => {
            this.loadCommunity();
          }
        })
      }
      .width('100%')
      .backgroundColor($r('app.color.bg_surface'))
      .border({ width: 1, color: $r('app.color.border') })
      .borderRadius(Radius.xl)
    } else {
      ForEach(this.communityRows, (row: CommunityRow) => {
        if (this.taskFor(row.item.id) !== null) {
          this.taskRow(row.item.name, this.descOfItem(row.item), this.communityMeta(row.item, row.files),
            this.taskFor(row.item.id) as DownloadTask)
        } else {
          this.communityRowView(row)
        }
      }, (row: CommunityRow) => this.communityKey(row))
    }
  }

  @Builder
  skeletonRow() {
    Row() {
      Column()
        .width(Layout.modelTile)
        .height(Layout.modelTile)
        .borderRadius(14)
        .backgroundColor($r('app.color.track'))
        .margin({ right: Space.md })
      Column() {
        Row()
          .width('42%')
          .height(16)
          .borderRadius(6)
          .backgroundColor($r('app.color.track'))
        Row()
          .width('70%')
          .height(12)
          .borderRadius(6)
          .backgroundColor($r('app.color.track'))
          .margin({ top: Space.sm })
        Row()
          .width('56%')
          .height(12)
          .borderRadius(6)
          .backgroundColor($r('app.color.track'))
          .margin({ top: Space.xs })
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: Space.lg, right: Space.lg, top: Space.md, bottom: Space.md })
    .backgroundColor($r('app.color.bg_surface'))
    .border({ width: 1, color: $r('app.color.border') })
    .borderRadius(Radius.xl)
    .margin({ bottom: Space.sm })
  }

  // ── UI：弹层内容 ──────────────────────────────────────────────────────

  @Builder
  versionContent() {
    Column() {
      ForEach(this.vFiles, (file: ModelFileItem, index: number) => {
        Row() {
          Row() {
            if (index === this.vIndex) {
              Row()
                .width(8)
                .height(8)
                .borderRadius(4)
                .backgroundColor($r('app.color.brand'))
            }
          }
          .width(18)
          .height(18)
          .borderRadius(9)
          .border({ width: index === this.vIndex ? 2 : 1, color: index === this.vIndex ? $r('app.color.brand') : $r('app.color.border_strong') })
          .justifyContent(FlexAlign.Center)
          .alignItems(VerticalAlign.Center)
          .margin({ right: Space.sm })

          Column() {
            Row() {
              if (index === 0) {
                PillBadge({ label: '最新版', tone: Tone.BRAND })
                  .margin({ right: Space.xs })
              }
              Text(parsePackageInfo(file.name).display)
                .fontSize(Type.bodySize)
                .lineHeight(Type.bodyLine)
                .fontWeight(Weight.emphasis)
                .fontColor($r('app.color.text_primary'))
                .maxLines(1)
                .textOverflow({ overflow: TextOverflow.Ellipsis })
                .layoutWeight(1)
              Text(formatBytesPrecise(file.size))
                .fontSize(Type.bodySize)
                .lineHeight(Type.bodyLine)
                .fontColor($r('app.color.text_primary'))
                .margin({ left: Space.sm })
            }
            .width('100%')
            .alignItems(VerticalAlign.Center)

            Text(file.name)
              .fontSize(Type.captionSize)
              .lineHeight(Type.captionLine)
              .fontColor($r('app.color.text_tertiary'))
              .margin({ top: Space.xxs })
              .maxLines(1)
              .textOverflow({ overflow: TextOverflow.Ellipsis })
              .width('100%')
          }
          .layoutWeight(1)
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .alignItems(VerticalAlign.Center)
        .padding(Space.sm)
        .backgroundColor(index === this.vIndex ? $r('app.color.brand_soft') : $r('app.color.bg_surface'))
        .border({
          width: 1,
          color: index === this.vIndex ? $r('app.color.brand_border') : $r('app.color.border')
        })
        .borderRadius(Radius.lg)
        .margin({ bottom: Space.xs })
        .accessibilityRole(AccessibilityRoleType.RADIO)
        .accessibilityGroup(true)
        .accessibilityLevel('yes')
        .accessibilitySelected(index === this.vIndex)
        .accessibilityText(`${parsePackageInfo(file.name).display}，${formatBytesPrecise(file.size)}${index === 0 ? '，最新版' : ''}`)
        .onClick(() => {
          if (!this.vSubmitting) {
            this.vIndex = index;
          }
        })
      }, (file: ModelFileItem, index: number) => `${file.name}|${index}|${this.vIndex}`)

      if (this.vIndex >= 0 && this.vIndex < this.vFiles.length) {
        Text(`将下载约 ${formatBytesPrecise(this.vFiles[this.vIndex].size)}，安装需约 ${formatBytesPrecise(requiredBytes(this.vFiles[this.vIndex].size))} 可用空间（含解压）。`)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xs })
          .width('100%')
      }
      if (this.vUpdating && this.vCurrentText.length > 0) {
        Text(`当前版本：${this.vCurrentText}`)
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .width('100%')
      }
      if (this.vReloadNote) {
        Text('更新在安装前只会停止该模型（其它已运行模型不受影响）；下载和校验期间仍可继续使用，安装完成后自动重新加载。')
          .fontSize(Type.captionSize)
          .lineHeight(Type.captionLine)
          .fontColor($r('app.color.text_secondary'))
          .margin({ top: Space.xxs })
          .width('100%')
      }
      Text('下载完成后需要加载验证；模型能否在本机运行取决于当前设备与系统版本的兼容性。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_secondary'))
        .margin({ top: Space.sm })
        .width('100%')
      Text('模型由Matrix社区提供，下载和使用请遵循模型自身的许可协议。')
        .fontSize(Type.captionSize)
        .lineHeight(Type.captionLine)
        .fontColor($r('app.color.text_tertiary'))
        .margin({ top: Space.xxs })
        .width('100%')
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  versionFooter() {
    ModalFooter({
      cancelLabel: '取消',
      confirmLabel: this.vUpdating ? '开始更新' : '开始下载',
      confirmVariant: AppButtonKind.PRIMARY,
      busy: this.vSubmitting,
      onCancel: () => {
        this.closeVersion();
      },
      onConfirm: () => {
        this.confirmVersion();
      }
    })
  }

  @Builder
  uninstallContent() {
    Column() {
      Text(`将删除本机上的模型文件（${this.uSizeText}）${this.uLoaded ? '，模型正在运行，卸载前会自动停止（其它已加载模型不受影响）。' : '。'}此操作不可恢复。`)
        .fontSize(Type.bodySize)
        .lineHeight(Type.bodyLine)
        .fontColor($r('app.color.text_primary'))
        .width('100%')
      if (this.uError.length > 0) {
        InlineNotice({
          tone: Tone.DANGER,
          title: '卸载失败',
          message: this.uError
        })
          .margin({ top: Space.sm })
      }
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  uninstallFooter() {
    ModalFooter({
      cancelLabel: '取消',
      confirmLabel: '卸载',
      confirmVariant: AppButtonKind.DANGER,
      busy: this.uProcessing,
      onCancel: () => {
        this.closeUninstall();
      },
      onConfirm: () => {
        this.confirmUninstall();
      }
    })
  }

  build() {
    Stack() {
      Scroll() {
        Row() {
          Column() {
            PageHeader({
              title: '模型',
              subtitle: '选择、下载和运行本地模型，可同时运行多个模型分别对话或供其他应用调用'
            })
            this.hero()
            this.notices()
            this.tabsRow()
            if (this.tab === 0) {
              this.myModelsList()
            } else {
              this.communityList()
            }
          }
          .width('100%')
          .constraintSize({ maxWidth: Layout.contentMax })
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .justifyContent(FlexAlign.Center)
        .padding({
          left: Layout.pagePadX,
          right: Layout.pagePadX,
          top: Layout.pagePadY,
          bottom: Layout.pagePadY
        })
      }
      .width('100%')
      .height('100%')
      .scrollBar(BarState.Auto)
      .edgeEffect(EdgeEffect.None)
      .align(Alignment.Top)

      if (this.versionOpen) {
        ModalFrame({
          title: this.vUpdating ? `更新 ${this.vItemName}` : `下载 ${this.vItemName}`,
          subtitle: '选择一个版本，默认推荐最新版',
          maxWidth: Layout.modalMax,
          dismissOnScrim: !this.vSubmitting,
          showClose: !this.vSubmitting,
          onClose: () => {
            this.closeVersion();
          }
        }) {
          this.versionContent()
          this.versionFooter()
        }
      }
      if (this.uninstallOpen) {
        ModalFrame({
          title: `卸载 ${this.uName}？`,
          maxWidth: Layout.modalConfirm,
          dismissOnScrim: false,
          showClose: !this.uProcessing,
          onClose: () => {
            this.closeUninstall();
          }
        }) {
          this.uninstallContent()
          this.uninstallFooter()
        }
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.bg_page'))
    .clip(true)
    .onAreaChange((oldValue: Area, newValue: Area) => {
      const w: number = parseFloat(`${newValue.width}`);
      if (!isNaN(w) && w > 0 && Math.abs(w - this.contentW) >= 1) {
        this.contentW = w;
      }
    })
  }
}
