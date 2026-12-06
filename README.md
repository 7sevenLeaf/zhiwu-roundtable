# Roundtable · Frontend Prototype

Roundtable 学术圆桌是面向 Android 和 iOS 浏览器的比赛演示与交互原型，用于体验多 Agent 学业规划会谈。它在团队仓库的 `prototype/frontend` 分支独立运行，供正式版本的设计与交互实现参考。正式前端、后端和移动端代码由团队主线维护。 [团队仓库](https://github.com/7sevenLeaf/zhiwu-roundtable)

## 运行

技术栈为 HTML、CSS 和原生 JavaScript ES Modules。浏览器直接运行仓库里的静态文件，依赖安装和构建步骤均可省略。使用 Git 获取源码，并用 Python 3 启动本地静态服务器。

```sh
git clone --single-branch --branch prototype/frontend https://github.com/7sevenLeaf/zhiwu-roundtable.git roundtable-prototype
cd roundtable-prototype
python -m http.server 4173 --bind 127.0.0.1
```

使用现代浏览器打开 [本地演示](http://127.0.0.1:4173/)。如果系统上的命令为 `python3`，可用它替换 `python`。如果你已经拥有该分支的源码，可以在源码目录直接启动服务器。

手机和电脑连接同一 Wi-Fi 后，在电脑上将启动命令的绑定地址改成 `0.0.0.0`，再在手机浏览器输入电脑的局域网 IPv4 地址和端口 `4173`。Windows 可以用 `ipconfig` 查看该地址。

## 体验路线

1. 从侧栏进入「科研还是工程？」示例，浏览预载的 30 轮发言。横向浏览全局轮次，纵向浏览参与者。点击「筛选」多选泳道并应用，点发言卡片定位，或点卡片的省略号预览全文。
2. 在顶部暂停自动推进，再在 Scheduler 中单步执行或选人并确认。点参与者头像可以接管、发言和归还。拖动分隔条调整两区比例，或者切到纯聊天。
3. 从首页新建会谈，设置主题、轮数上限并排列参与者。离开运行中的会谈时可以让它继续或在当前轮结束后暂停。再次进入时，书签可定位离开后的第一条新消息。
4. 达到轮数上限或主动结束后，打开报告并点击引用查看原文。也可从首页的「会谈报告」查看预设案例。「如何开始一轮论文阅读？」刻意演示一次报告失败及重试。
5. 在设置切换浅色、深色或跟随系统，更换首页背景、编辑标语或切换中英文界面。侧栏支持搜索、重命名、置顶和删除会谈。

## 界面

<img src="docs/screenshots/home.webp" width="230" alt="浅色主题下采用雾山背景的 Roundtable 首页">
<img src="docs/screenshots/session.webp" width="230" alt="科研还是工程示例会谈中的发言泳道、Scheduler 与会谈记录">
<img src="docs/screenshots/report.webp" width="230" alt="深色主题下的会谈报告与轮次引用">

## 真实交互与模拟数据

筛选、定位、接管发言、会谈切换、报告引用及界面设置可直接操作。角色资料和预设会谈来自本地数据，AI 发言、Scheduler、逐字输出和 Report Agent 由脚本及浏览器定时器模拟。运行时所需文件随源码提供，无需账号、API Key、LLM 或后端服务。用户输入、会谈、报告和外观设置保存在当前浏览器的 `localStorage`。

- [设计决策](DESIGN_DECISIONS.md)
- [已知问题与演示边界](KNOWN_ISSUES.md)

## 素材来源

- 雾山使用 Mary Brennan 的 [Alpine Mist](https://unsplash.com/photos/a-mountain-covered-in-trees-and-fog-uCcCAf6hGQU)。
- 沙丘使用 ruedi häberli 的 [Soft sand dunes with gentle curves under soft light](https://unsplash.com/photos/soft-sand-dunes-with-gentle-curves-under-soft-light-mAFOFX6iEus)。

两张原照按 [Unsplash License](https://unsplash.com/license) 使用。每张照片的浅色和深色版分别裁切、调色后保存为本地 WebP。人物头像是为演示生成的虚构角色。上方截图取自浏览器中运行的原型，使用预设会谈数据。
