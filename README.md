# 智晤圆桌

学业规划访谈仿真 App。产品需求见 [PRD.md](PRD.md)，技术设计见 [TechStack.md](TechStack.md)。

## 前端开发

使用 Node.js 22.12 或更高版本和 npm。通过以下命令安装锁定的依赖并启动本地预览。

```sh
npm ci
npm run dev
```

首页的「预览圆桌页面」可进入圆桌，再打开结果页。当前提供三个页面的导航预览。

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
