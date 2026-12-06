# 智晤圆桌

学业规划访谈仿真 App。产品需求见 [PRD.md](PRD.md)，技术设计见 [TechStack.md](TechStack.md)。

## 本地启动与真实联调

需要 Node.js 22.12+、npm 和 Python 3.10+。在项目根目录安装前后端依赖：

```powershell
npm ci
python -m venv .venv
.venv/Scripts/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e "./backend[dev]"
```

运行 `npm run dev` 会同时启动真实 FastAPI 后端（`127.0.0.1:8000`）与 Vite 前端，并自动注入本地 `VITE_API_BASE_URL`。命令行的 `--host`、`--port` 等参数会继续转发给 Vite。

```sh
npm run dev
```

首次生成会准备 Qwen2.5-0.5B-Instruct，一键启动默认通过 `https://hf-mirror.com` 下载；可设置 `HF_ENDPOINT=https://huggingface.co` 改用官方源。E5 检索模型可用时自动启用，不可用时使用本地字符向量退化。模型下载期间可正常打开页面，访谈会在后台逐轮生成。完全离线且已有模型缓存时，可设置 `ROUNDTABLE_LOCAL_FILES_ONLY=true`。

首页选择「打开离线演示」，可播放固定四轮案例。新建圆桌则进入真实后端流程：一位学生与 1–5 位教师可个性配置，主智能体逐轮调度，Supervisor 校验教师发言，前端轮询版本化快照，完成后可筛选建议、查看证据并导出 JSON。服务进程重启后，已确认话轮保留在 `backend/artifacts/frontend/sessions.json`，失败场次可继续。

服务运行期间可另开终端执行 `python scripts/smoke_real.py`，不使用模型替身，自动验收创建、真实逐轮生成、结果、证据与导出。

只做前端离线开发时运行 `npm run dev:frontend`，此时不注入实时地址，本地模拟与内置回放仍可使用。

```sh
npm run typecheck
npm run build
```

## 实时联调

生产或原生 App 联调时，在项目根目录的 `.env.local` 内设置 `VITE_API_BASE_URL`，值为团队服务的固定 HTTPS 地址，路径以 `/api/v1` 结尾。重新构建并同步原生平台后生效。开发模式的一键启动脚本会自动使用 `http://127.0.0.1:8000/api/v1`；生产构建仍只接受 HTTPS。浏览器预览需服务端允许本地预览源跨域访问，凭据和待确认请求仅留在内存。原生 App 可在重启后恢复本机保存的最近一次提交或场次。

接口及结果结构见 [TechStack.md](TechStack.md)。`backend/src/collab_mas/frontend_api.py` 已实现同一契约，并保留后端原有 `/quiz`、`/chat/stream` 与独立圆桌演示接口。当前目录结构如下：

- `presets` 是预设数组，每项包含 `id`、`title`、`config` 和按学生、教师顺序排列的 `roleIds`。
- `roles` 是角色候选数组，字段按 `RoleSnapshot` 传输；一场支持一位学生和 1–5 位不同教师。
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
