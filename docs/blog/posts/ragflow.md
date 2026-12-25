---
date: 2026-12-18
slug: ragflow
title: "RAGFlow"
comments: true
categories:
  - AI 应用
tags:
  - AI
  - 平台
  - RAGFlow
---

RAGFlow 部署后的登录、语言切换、私有化部署 Embedding 模型接入以及创建知识库笔记。

<!-- more -->

## 部署后的访问地址

默认 `docker compose -f docker-compose.yml up -d` 启动后（在 `docker/` 目录下执行）：

| 用途 | 地址 | 说明 |
| --- | --- | --- |
| 业务 Web 页面 | `http://localhost` | `SVR_WEB_HTTP_PORT=80` 映射到容器 80，改过端口则加 `:<端口>` |
| API | `http://localhost:9380` | Dify 调用走这里，不是网页地址 |
| 管理控制台 | `http://localhost:9381` 或 `http://localhost/admin` | 超级管理员使用，由 nginx 转发 `/api/v1/admin` 到 9381 |

## 管理员 / 普通用户登录

RAGFlow 区分超级管理员和普通用户，登录入口不同：

- **超级管理员**：账号 `admin@ragflow.io`，密码为 `docker/.env` 中的 `ADMIN_DEFAULT_PASSWORD`（默认 `admin`，仅首次初始化生效）。
  - 只能从管理控制台登录：`http://localhost/admin`。
  - 用于查看服务状态、管理用户等。
- **普通用户**：从业务页面 `http://localhost` 登录。
  - 超级管理员账号直接登录业务页面会返回 403：`super admin should not login to this page.`，这是故意限制（`internal/handler/user.go` 中判断 `user.IsSuperuser`）。

正确流程：

1. 用超管登录 `http://localhost/admin`；
2. 在用户管理（`/admin/users`）中创建一个普通用户账号，或让用户自行在登录页注册（若未关闭注册）；
3. 用该普通用户登录 `http://localhost`；
4. 在普通用户账号下配置模型供应商、创建知识库、上传解析文档，并生成 API Key 给 Dify 使用（API Key 属于该用户，必须是拥有该知识库的账号）。

## 中英文切换

语言设置在页面内切换，保存在浏览器 localStorage（key 为 `lng`）：

- **登录页**：页面上的语言下拉框选择「中文」；
- **登录后**：设置（Settings）→ 偏好设置（Preferences）→ 显示语言（Display language）→ 中文；
- 管理控制台 `/admin` 与主页面同源，共用该设置，主页面切成中文后 `/admin` 也会是中文；
- 该设置只对当前浏览器生效，换浏览器或清缓存后恢复默认英文；如需默认中文可在构建前端时设置 `VITE_DEFAULT_LANGUAGE_CODE=zh`。

## 配置私有化部署的 Embedding 模型

### 1. 准备 Embedding 服务

私有化模型通常以 OpenAI 兼容接口提供 `POST /v1/embeddings`（如 vLLM、Xinference、LocalAI、OneAPI 等）。需要确认：

- 服务地址，例如 `http://192.168.1.10:8000/v1`；
- 模型名称（服务端实际暴露的 `model`，如 `bge-m3`）；
- API Key（服务不鉴权时也建议填一个占位值）。

注意：地址必须从 ragflow 容器内可访问，**不能写 `localhost`**（容器里的 localhost 是容器自己）：

| 部署方式 | Base URL |
| --- | --- |
| 模型服务在宿主机 | `http://host.docker.internal:<端口>/v1` |
| 模型服务在其他机器 | `http://<内网IP>:<端口>/v1` |
| 与 RAGFlow 在同一 compose 网络 | `http://<服务名>:<端口>/v1` |

在容器里验证连通性：

```bash
docker compose exec ragflow-cpu curl -i -X POST http://host.docker.internal:8000/v1/embeddings \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer xxx' \
  -d '{"model":"bge-m3","input":["你好"]}'
```

### 2. 在页面中添加供应商

用普通用户登录 `http://localhost` → **集成（Integrations）→ 模型（Model）**：

1. 选择 **OpenAI-API-Compatible** 卡片；
2. Base URL 填 `http://host.docker.internal:8000/v1`（注意要带 `/v1`，`conf/models/openai-api-compatible.json` 的 embedding 后缀是 `embeddings`，会拼成 `/v1/embeddings`）；
3. 填 API Key（无鉴权填占位符）；
4. 添加模型，类型选 **Embedding**，模型名与服务端暴露的名称完全一致；
5. 点击校验 / Verify，确认成功后保存。

如果使用 Ollama 原生卡片，Base URL 不带 `/v1`，填 `http://host.docker.internal:11434`，embedding 路径为 `api/embed`。

> OpenAI-API-Compatible、vLLM、Ollama、Xinference、LocalAI 等本地类供应商使用宽松校验客户端，允许内网/回环地址，一般无需开启 `ALLOW_ANY_HOST`。

### 3. 使用模型

- 可在“集成 → 模型 → 【顶部】设置默认模型（Set default models）”中把 Embedding 设为默认，新建知识库自动使用；
- 创建知识库时在知识库设置里选择该 Embedding 模型；
- 知识库已有 chunk 后不要随意更换 Embedding 模型，入库解析和检索（包括 Dify 调用 `/api/v1/dify/retrieval`）必须使用同一个模型。

## 创建知识库

新版 Go 界面把知识库放在左侧主导航的 **上下文（Context）** 分组里，而不是「文件库」（文件库用于全局管理文件/文件夹并关联到知识库）。

### 1. 创建

1. 用普通用户登录 `http://localhost`；
2. 点击左侧主导航 **上下文**（直接访问 `http://localhost/datasets`）；
3. 顶部标签切到 **知识库**（另一个标签是「记忆」）；
4. 点击右上角 **`+`** 打开「创建知识库」窗口：
   - **名称**：必填；
   - **Embedding 模型**：默认带出「设置默认模型」里的 Embedding，选刚才配置的私有化模型（如 `bge-m3`）；
   - **解析方式 / 分块方法**：一般保持默认 `内置模板 → 通用（General）`，支持 PDF、Word、PPT、Excel、Markdown、TXT、图片等；有自定义 Ingestion Pipeline 时也可以切换；
5. 点击 **保存**，页面会自动进入该知识库的「文件」页面。

> 注意：知识库一旦产生了文本块（Chunk），再换 Embedding 模型会触发兼容性校验（随机抽取若干 Chunk 用新模型重新编码，新旧向量平均余弦相似度需 ≥ 0.9 才允许切换），否则必须先删除知识库内所有文本块。创建时就要选对模型。

### 2. 上传并解析文档

1. 在知识库的「文件」页面点右上角 **`+` → 上传文件**（也可以新建空文件）；
2. 选择本地文件，在弹窗中勾选 **上传后自动解析**（或上传后选中文件点击 **解析**）；
3. 等待状态变为解析完成。解析失败可在文件日志中排查；扫描版 PDF/图片较多的文档会用到内置 DeepDoc 能力，首次运行可能需要下载视觉/OCR 模型，留意 `ragflow-cpu` 日志。

### 3. 配置与检索测试（可选）

- 左侧 **配置**：可调整 Embedding 模型、分块方法、推荐分块大小、Rerank 模型、权限（仅自己 / 团队），以及自动问题、自动关键词、RAPTOR、知识图谱等增强功能。纯检索场景这些增强功能一般不用开（会消耗 LLM），也不强制需要 Chat 模型；
- 左侧 **检索**：直接输入问题测试召回效果，验证私有化 Embedding 模型是否生效；
- 知识库详情页的左侧二级侧边栏依次为 **文件、检索、概览、配置、Artifacts**，点击顶部的返回按钮可回到知识库列表。

### 4. 生成 API Key 供 Dify 使用

1. 点击左下角头像 → **API**（API 密钥页面）；
2. 点击 **创建新密钥（Create new key）**，复制生成的 Token；
3. Dify 配置外部知识库：
   - API Endpoint：`http://<宿主机IP>:9380/api/v1/dify`
   - API Key：上一步的 Token（属于当前用户，必须是拥有该知识库的账号）
   - Knowledge ID：知识库 ID（可从知识库 URL `/dataset/files/<id>` 中看到）

Dify 检索时使用知识库创建时选定的 Embedding 模型编码查询，所以 RAGFlow 容器必须能持续访问该模型服务。
