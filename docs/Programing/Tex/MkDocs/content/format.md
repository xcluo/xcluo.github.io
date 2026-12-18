### 文本样式

1. 基础文本样式

    - **粗体**：`**粗体**`
    - *斜体*：`*粗体*`
    - ***斜体***：`***粗斜体***`
    - ==高亮==：`==高亮==`

2. 拓展文本样式（可在代码内部渲染使用）

    - {++绿色高亮 & 下划线++}：大括号+双加号
    - {--红色高亮 & 中划线--}：大括号+双减号
    - {~~红色 & 原内容~>绿色高亮 & 新内容~~}：大括号+双波浪线+中间用`->`分隔 原内容和新内容
    - {==高亮==}：大括号+双等号
    - {>>C语言多行注释<<}：大括号+双右/左定向符号
    - ++enter++：键盘符号，双加号+中间内容为键盘按键名小写

### 上/下标、划线

- ^上标^：`^上标^`
- ~下标~：`~下标~`
- ^^下划线^^：`^^下划线^^`
- ~~中划线（删除线）~~：`~~中划线~~`

### 链接与图片

- [链接文本](链接地址 "可选悬浮提示")：`[链接文本](链接地址 "可选悬浮提示")`
- ![MkDocs 图标](链接地址 "MkDocs 图标")：`![MkDocs 图标](链接地址 "MkDocs 图标")`


这是一段带有注释的文本[^1]。

[^1]: 这是注释的具体内容，会显示在文档底部。

# 1. 基础徽章
:octocat: （内置图标徽章）
:badge[最新版本] （普通文本徽章）
:badge[v1.0.0]{color=blue} （指定颜色徽章）

# 2. 链接徽章（带跳转）
:badge[MkDocs]{href=https://www.mkdocs.org/}


```python {linenos=table,hl_lines=2,4}
def hello():
    name = "MkDocs"  # 该行会高亮
    print("Hello")
    print(f"Hello {name}!")  # 该行会高亮
```

这是一段文本，带有脚注[1]。

[1]: 这是脚注内容，显示在文档底部。

# 使用 Markdown 扩展语法

这是一个功能 :material-check-circle:{ .mdx-badge } 已启用

<!-- PyPI 版本 -->
[![PyPI version](https://badge.fury.io/py/mkdocs-material.svg)](https://pypi.org/project/mkdocs-material/)

<!-- 构建状态 -->
[![Build Status](https://github.com/squidfunk/mkdocs-material/workflows/build/badge.svg)](https://github.com/squidfunk/mkdocs-material/actions)

<!-- Material for MkDocs 专用徽章 -->
[![Built with Material for MkDocs](https://img.shields.io/badge/Material_for_MkDocs-526CFE?style=for-the-badge&logo=MaterialForMkDocs&logoColor=white)](https://squidfunk.github.io/mkdocs-material/)

[version-badge]: https://img.shields.io/badge/版本-1.0.0-blue
[version-link]: https://你的项目地址

# 我的项目文档

## 项目信息

这是一个普通徽章：|"License":MIT|
这是一个GitHub安装徽章：|@github:six-two/mkdocs-badges|

# 徽章

通用语法：`[type]|title|value|属性1|属性2|...|`

- type：`L`、`R`、`I`、`C`、`T`、`S`
- title：左侧灰色块文字
- value：右侧彩色块文字；`L` 类型的值直接作为链接，`S` 类型的值需留空
- 属性：可选，仅普通徽章和 `S` 徽章支持，`L/R/I/C/T` 不允许附加属性

属性列表：

- `class:xxx`（简写 `.xxx`）：添加 CSS 类
- `link:https://...`（简写 `l:`）：点击跳转链接

    > `link:` 与 `reflink:` 互斥，不能同时使用

- `copy:复制文本`（简写 `c:`）：点击复制指定文本
- `reflink:引用标签`（简写 `r:`）：使用 Markdown 引用式链接

## 常用徽章

=== "无类型徽章"

    |示例徽章|works|
    |Python版本|3.10|

    ```
    |示例徽章|works|
    |Python版本|3.10|
    ```

=== "Link徽章"

    L|GitHub|https://github.com/six-two/mkdocs-badges|
    L|文档|https://mkdocs-badges.six-two.dev/|

    ```
    L|GitHub|https://github.com/six-two/mkdocs-badges|
    L|文档|https://mkdocs-badges.six-two.dev/|
    ```

=== "Copy徽章"

    C|密码|monkey123|
    C|安装命令|pip install mkdocs-badges|
    C|查看IP|ip a s eth0|

    ```
    C|密码|monkey123|
    C|安装命令|pip install mkdocs-badges|
    C|查看IP|ip a s eth0|
    ```

=== "Install徽章"

    I|github|six-two/mkdocs-badges|
    I|pypi|mkdocs|
    I|npm|lodash|

    ```
    I|github|six-two/mkdocs-badges|
    I|pypi|mkdocs|
    I|npm|lodash|
    ```

=== "Tag徽章"

    T|编程语言|Python|
    T|难度|中级|

    ```
    T|编程语言|Python|
    T|难度|中级|
    ```

=== "Reflink徽章"

    R|GitHub|mkdocs-badges|

    ```
    R|GitHub|mkdocs-badges|

    [mkdocs-badges]: https://github.com/six-two/mkdocs-badges
    ```

    [mkdocs-badges]: https://github.com/six-two/mkdocs-badges

=== "Single徽章"

    S|仅显示内容||
    S|可点击内容||link:https://www.baidu.com|

    ```
    S|仅显示内容||
    S|可点击内容||link:https://www.baidu.com|
    ```

## 常用类别

> `class:` 添加的是自定义 CSS 类，插件本身不提供内置颜色/语义类，样式需要在 CSS 中定义。

### 插件自动生成的类

| 类名 | 对应类型 |
|------|----------|
| `badge` | 所有徽章外层都有 |
| `badge-normal` | 无类型徽章 |
| `badge-link` | `L` 链接徽章 |
| `badge-copy` | `C` 复制徽章（带 `copy:` 属性的也会有） |
| `badge-tag` | `T` 标签徽章 |
| `badge-install` | `I` 安装徽章 |
| `badge-reflink` | `R` 引用链接徽章 |
| `badge-single` | `S` 单值徽章 |

### 当前项目已定义的类

`docs/packages/stylesheets/css/extra_badge.css` 中实际生效的类（右侧为渲染效果）：

- `version-badge`：版本徽章，`.title` 为蓝色背景并加 🏷️，`.value` 为绿色背景并加 ⚗️ [|版本|9.7.0|class:version-badge|]

常用颜色/语义类：

- `badge-primary`：主色 [|主要|示例|class:badge-primary|]
- `badge-secondary`：次要色 [|次要|示例|class:badge-secondary|]
- `badge-info`：信息（蓝/青） [|信息|示例|class:badge-info|]
- `badge-success`：成功（绿） [|成功|示例|class:badge-success|]
- `badge-warning`：警告（黄） [|警告|示例|class:badge-warning|]
- `badge-danger`：危险（红） [|危险|示例|class:badge-danger|]
- `badge-light`：浅色 [|浅色|示例|class:badge-light|]
- `badge-dark`：深色 [|深色|示例|class:badge-dark|]

### 常见命名约定

- `badge-primary` / `badge-secondary`：主色 / 次要色
- `badge-info`：信息（蓝/青）
- `badge-success`：成功（绿）
- `badge-warning`：警告（黄）
- `badge-danger`：危险（红）
- `badge-light` / `badge-dark`：浅色 / 深色
- `version-badge`：项目已有的版本徽章样式

### 使用限制

- `class:xxx` 可简写为 `.xxx`
- 单个类名中不能包含空格，多个类需写多个 `class:`：

```markdown
|x|9.7.0|class:version-badge|class:my-badge|
```

- CSS 选择器针对外层 `.badge` 或内部 `.title`、`.value`：

```css
.badge.my-badge .title { background-color: #eee; color: #333; }
.badge.my-badge .value { background-color: #d1ecf1; color: #0c5460; }
```

- 相邻徽章间距
- 徽章右对齐