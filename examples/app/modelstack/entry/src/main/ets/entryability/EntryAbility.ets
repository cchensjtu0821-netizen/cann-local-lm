/*
 * 模型坞 ModelDock — 主 Ability
 *
 * 关键行为：
 *   - 首帧前只做轻量初始化（设置、模型库、API Key、HTTP 服务），模型自动加载推迟到首帧后；
 *   - 默认窗口 1280×800vp，最小窗口 960×640vp（按密度换算 px，避免排版被压缩坏）；
 *   - 关闭窗口默认最小化并保持后台服务（模型服务继续供 WorkBuddy 等调用）；
 *     用户选择「退出应用」时停止服务并放行终止。
 */
import { AbilityConstant, ConfigurationConstant, UIAbility, Want } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { display, window } from '@kit.ArkUI';
import { BusinessError } from '@kit.BasicServicesKit';
import { appService } from '../service/AppService';
import { DEBUG } from 'BuildProfile';
import { DockTest } from '../service/DockTest';
import { LogService } from '../service/LogService';
import { CloseAction } from '../model/Types';
import { Layout } from '../view/ui/Theme';

const DOMAIN: number = 0x0C1A;
const TAG: string = 'EntryAbility';

export default class EntryAbility extends UIAbility {
  private windowStageRef: window.WindowStage | null = null;
  private terminating: boolean = false;
  /** aa start --ps dockTest <suite> 触发的无头测试模式：不初始化 UI/HTTP，直接走服务层 */
  private testMode: boolean = false;
  private testRunning: boolean = false;

  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    if (DEBUG && DockTest.requested(want)) {
      this.testMode = true;
      this.startDockTest(want);
      return;
    }
    try {
      this.context.getApplicationContext().setColorMode(ConfigurationConstant.ColorMode.COLOR_MODE_NOT_SET);
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'setColorMode failed: %{public}s', JSON.stringify(err));
    }
    appService.init(this.context).then(() => {
      LogService.info(TAG, '应用初始化完成');
    }).catch((err: BusinessError) => {
      LogService.error(TAG, `应用初始化失败：${err.message}`);
    });
  }

  onNewWant(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    if (DEBUG && DockTest.requested(want)) {
      this.testMode = true;
      this.startDockTest(want);
      return;
    }
    LogService.debug(TAG, '应用收到新的启动参数（非无头测试，不切换页面）');
  }

  /** 无头测试：在 Ability 上下文运行正式 ModelStore/EngineService 测试，结束后退出以恢复普通启动 */
  private startDockTest(want: Want): void {
    if (this.testRunning) {
      hilog.warn(DOMAIN, TAG, '无头测试已在进行，忽略重复的 aa start 请求');
      return;
    }
    this.testRunning = true;
    LogService.info(TAG, '进入无头测试模式：跳过 UI 与 AppService 初始化');
    DockTest.run(this.context, want).then(() => {
      LogService.info(TAG, '无头测试执行结束');
      this.finishDockTest();
    }).catch((err: BusinessError) => {
      LogService.error(TAG, `无头测试执行异常：${err.message}`);
      this.finishDockTest();
    });
  }

  private finishDockTest(): void {
    this.testRunning = false;
    setTimeout(() => {
      try {
        this.context.terminateSelf().catch((err: BusinessError) => {
          hilog.warn(DOMAIN, TAG, 'terminateSelf failed: %{public}s', JSON.stringify(err));
        });
      } catch (err) {
        hilog.warn(DOMAIN, TAG, 'terminateSelf failed: %{public}s', JSON.stringify(err));
      }
    }, 200);
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    if (this.testMode) {
      LogService.info(TAG, '无头测试模式：不加载 pages/Index');
      return;
    }
    this.windowStageRef = windowStage;
    appService.init(this.context).then(() => {
      windowStage.loadContent('pages/Index', (err: BusinessError) => {
        if (err !== undefined && err.code !== 0) {
          LogService.error(TAG, `加载首页失败：${err.message}`);
          return;
        }
        LogService.info(TAG, '首页加载完成');
        this.applyWindowGeometry(windowStage);
      });
    }).catch((err: BusinessError) => {
      LogService.error(TAG, `初始化失败：${err.message}`);
      windowStage.loadContent('pages/Index');
    });
  }

  /** 默认窗口与最小窗口：window 接口按 px 生效，需先按屏幕密度把 vp 换算成 px */
  private applyWindowGeometry(windowStage: window.WindowStage): void {
    try {
      const density: number = display.getDefaultDisplaySync().densityPixels;
      const safeDensity: number = density > 0 ? density : 1;
      const mainWindow: window.Window = windowStage.getMainWindowSync();
      mainWindow.resize(Math.round(Layout.defaultW * safeDensity), Math.round(Layout.defaultH * safeDensity));
      mainWindow.setWindowLimits({
        minWidth: Math.round(Layout.minW * safeDensity),
        minHeight: Math.round(Layout.minH * safeDensity)
      }).catch((err: BusinessError) => {
        hilog.warn(DOMAIN, TAG, 'setWindowLimits failed: %{public}s', JSON.stringify(err));
      });
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'resize failed: %{public}s', JSON.stringify(err));
    }
  }

  onWindowStageDestroy(): void {
    this.windowStageRef = null;
  }

  onForeground(): void {
    LogService.debug(TAG, '应用回到前台');
  }

  onBackground(): void {
    LogService.debug(TAG, '应用进入后台');
    if (this.testMode) {
      return;
    }
    if (appService.getSettings().closeAction === CloseAction.MINIMIZE) {
      appService.enterBackground();
    }
  }

  /**
   * 2in1 关闭窗口拦截：
   *   true  = 取消终止（最小化，服务在后台保持）
   *   false = 允许终止（退出应用）
   */
  onPrepareToTerminateAsync(): Promise<boolean> {
    if (this.testMode) {
      return Promise.resolve(false);
    }
    if (this.terminating) {
      return Promise.resolve(true);
    }
    const settings = appService.getSettings();
    if (settings.closeAction !== CloseAction.MINIMIZE) {
      return this.shutdown();
    }
    this.terminating = true;
    return appService.enterBackground().then((ok: boolean) => {
      const stage = this.windowStageRef;
      if (stage !== null) {
        try {
          stage.getMainWindowSync().minimize();
        } catch (err) {
          hilog.warn(DOMAIN, TAG, 'minimize failed: %{public}s', JSON.stringify(err));
        }
      }
      LogService.info(TAG, ok ? '窗口已最小化，服务后台常驻' : '后台常驻未生效，服务仍在运行');
      setTimeout(() => {
        this.terminating = false;
      }, 1000);
      return true;
    });
  }

  private async shutdown(): Promise<boolean> {
    try {
      await appService.stopService();
      await appService.leaveBackground();
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'shutdown error: %{public}s', JSON.stringify(err));
    }
    return false;
  }

  onDestroy(): void {
    LogService.info(TAG, '应用退出');
  }
}
