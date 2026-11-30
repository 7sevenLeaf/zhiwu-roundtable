# 智晤圆桌

学业规划访谈仿真 App。产品需求见 [PRD.md](PRD.md)，技术设计见 [TechStack.md](TechStack.md)。

## 前端开发

使用 Node.js 22.12 或更高版本和 npm。通过以下命令安装锁定的依赖并启动本地预览。

```sh
npm ci
npm run dev
```

首页选择「打开离线演示」，可播放「科研入门还是工程实践」四轮案例。每轮可查看当时的进度、调度理由和状态变化。播放完成后可比较两位教师的建议、查看内置资料、跳回原发言并导出 JSON。案例随 App 打包，回放无需连接业务服务。

```sh
npm run typecheck
npm run build
```

## 实时联调

在项目根目录的 `.env.local` 内设置 `VITE_API_BASE_URL`，值为团队服务的固定 HTTPS 地址，路径以 `/api/v1` 结尾。重新构建并同步原生平台后生效。留空时可以完整使用离线演示。浏览器预览需服务端允许本地预览源跨域访问，凭据和待确认请求仅留在内存。原生 App 可在重启后恢复本机保存的最近一次提交或场次。

接口及结果结构见 [TechStack.md](TechStack.md)。其中 `GET /catalog` 的响应封装待与服务端统一。当前前端采用以下结构。

- `presets` 是预设数组，每项包含 `id`、`title`、`config` 和按学生、教师一、教师二排列的 `roleIds`。
- `roles` 是角色候选数组，字段按 `RoleSnapshot` 传输。
- `fields` 按配置字段名组织。`major`、`goal`、`grade`、`weeklyHours`、`maxTurns` 各有 `required`，可携带 `min`、`max`、`minLength`、`maxLength`。补充字段可选。

## Android 工程

原生工程位于 `android/`。在 Android Studio 中配置 Android SDK Platform 36，并为 Gradle 选择 JDK 21。每次前端更新后，先构建并同步，再打开原生工程。

```sh
npm run android:sync
npm run android:open
```

`android:sync` 将 `dist/` 中的构建产物复制到原生工程。启动 Android Studio 后，选择连接的真机或模拟器运行 App。

Windows 上可将仓库检出到纯英文路径，再运行以下命令，生成位于 `android/app/build/outputs/apk/debug/app-debug.apk` 的调试签名安装包。正式分发由项目组使用自己的签名密钥构建。

```powershell
cd android
.\gradlew.bat :app:assembleDebug
```

## iOS 工程

在 macOS 上配置 Xcode 和团队签名后使用 `npm run ios:sync` 同步资源，通过 `npm run ios:open` 打开工程。手机端导出使用系统分享面板，浏览器预览使用文件下载。
