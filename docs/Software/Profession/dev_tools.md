---
title: "Dev-Tools"
---

### 网络Network

- **筛选器 Filter** 对网络结果进行筛选
- **保留日志 Preserve Log** 当网页跳转或刷新时，保留历史网络资源

### 监控 `javascript:void(0)` 点击事件

- F12 → 元素(Element) → 右上角事件监听器 → click
- 点击元素中 `href=javascript:void(0)` 部分
- 点击打开监听事件弹出的 .js 文件
- 搜索监听事件左侧的元素名（如a.forgetpwd则在.js文件中搜索 forgetpwd 关键字）

### 禁止调试（忽略 debugger 断点）

问题现象：打开网页弹窗或按 F12 调出 DevTools 时，页面会自动暂停，通常是因为页面里存在 `debugger` 语句或命中了断点。

方案一：禁用所有断点（最快，适合临时调试）

1. 打开 DevTools（若页面一打开就卡住，可先在新标签页打开 DevTools，再输入目标网址）；
2. 切换到 **Sources（源代码）** 面板；
3. 点击右上角的 **Deactivate breakpoints（停用断点⦸）** 图标，或使用快捷键 `Ctrl+F8`（Mac：`Cmd+F8`）；
4. 刷新页面，此时 `debugger` 语句和所有断点都会被忽略，页面不再卡住。
