# 智晤圆桌

学业规划访谈仿真 App。产品需求见 [PRD.md](PRD.md)，技术设计见 [TechStack.md](TechStack.md)。

## 前端开发

使用 Node.js 22.12 或更高版本和 npm。通过以下命令安装锁定的依赖并启动本地预览。

```sh
npm ci
npm run dev
```

首页选择「打开离线演示」，可播放「科研入门还是工程实践」四轮案例。每轮可查看当时的进度、调度理由和状态变化。播放完成后可以比较两位教师的建议、查看内置资料并跳回原发言。案例随 App 打包，回放无需连接业务服务。

```sh
npm run typecheck
npm run build
```

## Android 工程

原生工程位于 `android/`。在 Android Studio 中配置 Android SDK Platform 36，并为 Gradle 选择 JDK 21。每次前端更新后，先构建并同步，再打开原生工程。

```sh
npm run android:sync
npm run android:open
```

`android:sync` 将 `dist/` 中的构建产物复制到原生工程。启动 Android Studio 后，选择连接的真机或模拟器运行 App。
