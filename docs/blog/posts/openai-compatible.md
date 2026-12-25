---
date: 2026-12-22
slug: openai-compatible
title: "OpenAI 兼容接口笔记：对话与语音"
comments: true
categories:
  - AI 应用
tags:
  - OpenAI
  - API
  - 语音
  - STT
  - TTS
---

整理 OpenAI 兼容接口中最常用的四个端点：对话、语音转文本（STT）、文本转语音（TTS）和语音翻译，包括请求方式、参数、返回结果以及接入时容易踩的坑。

<!-- more -->

## 什么是 OpenAI 兼容接口

很多模型服务（vLLM、Ollama、LocalAI、OneAPI、Xinference，以及各家大模型平台的兼容模式）会按照 OpenAI 的 REST API 协议暴露接口。只要服务端实现了相同的路径、鉴权方式、请求字段和响应结构，就可以直接复用 OpenAI 官方 SDK 或现成的客户端，通常只需要改三个地方：

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-xxx",                       # 服务端要求的 Key，无鉴权时填占位符
    base_url="http://localhost:8000/v1",   # 注意带上 /v1，后面不要再拼 /chat/completions
)
```

> `base_url` 是 API 根地址，SDK 会自动追加具体端点路径；直接用 `curl` 请求时则需要写完整路径。

## 四个常用端点速查

| 能力 | 方法与路径 | 请求体格式 | 典型返回 |
| --- | --- | --- | --- |
| 对话 | `POST /v1/chat/completions` | `application/json` | JSON（或 SSE 流） |
| 语音转文本（STT） | `POST /v1/audio/transcriptions` | `multipart/form-data` | 文本 / JSON |
| 文本转语音（TTS） | `POST /v1/audio/speech` | `application/json` | 二进制音频 |
| 语音翻译 | `POST /v1/audio/translations` | `multipart/form-data` | 英文文本 / JSON |

约定请求头：

```bash
-H "Authorization: Bearer $OPENAI_API_KEY"
```

如果服务端不校验 Key，也建议随便填一个非空值，避免部分 SDK 在初始化时直接报错。

## 对话：`POST /v1/chat/completions`

最核心的文本/多模态生成接口，输入 `messages` 消息数组，返回模型生成的 `choices`。

### curl 请求

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "qwen2.5-7b-instruct",
    "messages": [
      {"role": "system", "content": "你是一个简洁的中文助手。"},
      {"role": "user", "content": "用一句话解释什么是 OpenAI 兼容接口。"}
    ],
    "temperature": 0.7,
    "stream": false
  }'
```

返回结构的关键字段：

```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1766390400,
  "model": "qwen2.5-7b-instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "OpenAI 兼容接口是指……"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 28,
    "completion_tokens": 32,
    "total_tokens": 60
  }
}
```

### Python SDK

```python
resp = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[
        {"role": "system", "content": "你是一个简洁的中文助手。"},
        {"role": "user", "content": "用一句话解释什么是 OpenAI 兼容接口。"},
    ],
    temperature=0.7,
)
print(resp.choices[0].message.content)
```

### 流式输出

把 `stream` 设为 `true` 后，服务端返回 `text/event-stream`，每个事件是一段 `data: {...}`，以 `data: [DONE]` 结束：

```python
stream = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "写一首关于秋天的五言绝句。"}],
    stream=True,
)

for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

注意事项：

- `messages` 的常见角色有 `system`、`user`、`assistant` 和 `tool`；不同服务对 `system` 消息的位置和数量要求不同。
- 工具调用使用 `tools` / `tool_choice`，模型的工具调用出现在 `message.tool_calls`，调用结果再以 `role: "tool"` 的消息回传。
- 图片输入使用多模态内容数组（`{"type": "image_url", "image_url": {"url": "..."}}`），但兼容服务不一定支持视觉模型。
- `max_tokens`、`temperature`、`top_p`、`response_format`、`stream_options` 等字段属于可选项，各家支持程度不同，遇到 400/422 时优先检查这些扩展参数。
- 流式输出经过 Nginx 等反向代理时可能被缓冲，表现为“结束后一次性返回”；需要关闭代理缓冲并适当调大读超时。

## 语音转文本（STT）：`POST /v1/audio/transcriptions`

把音频文件转写成文字，请求体必须是 `multipart/form-data`。

### curl 请求

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -F file=@meeting.mp3 \
  -F model=whisper-1 \
  -F language=zh \
  -F response_format=json
```

`-F file=@meeting.mp3` 中的 `@` 表示读取本地文件内容；不要自己手动设置 `Content-Type: multipart/form-data`，否则会缺少 boundary，服务端无法解析文件。

### 常用参数

| 参数 | 说明 |
| --- | --- |
| `file` | 必填，音频文件，支持格式取决于服务端（常见 mp3、mp4、mpeg、mpga、m4a、wav、webm） |
| `model` | 必填，语音识别模型，例如 `whisper-1`，以服务端实际模型名为准 |
| `language` | 可选，输入语言的 ISO-639-1 代码（如 `zh`、`en`），指定后可减少语种误判和混合语种识别错误 |
| `prompt` | 可选，提示词，用于带入专有名词、术语或上下文 |
| `response_format` | 可选，`json`、`text`、`srt`、`verbose_json`、`vtt`，部分模型只支持其中一部分 |
| `temperature` | 可选，采样温度，范围 0–1 |
| `timestamp_granularities[]` | 可选，`word` / `segment` 级别时间戳，通常要求 `response_format=verbose_json` |

### Python SDK

```python
with open("meeting.mp3", "rb") as f:
    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=f,                 # 传文件对象，不是路径字符串
        language="zh",
        response_format="json",
    )

print(result.text)
```

`json` / `text` 格式主要返回 `text`；`verbose_json` 还会包含 `language`、`duration`、`segments`（以及可选的 `words`）等时间戳信息，适合做字幕或按时间段对齐。

注意事项：

- 音频是文件上传，单次请求通常有大小限制（例如 OpenAI `whisper-1` 为 25 MB），超长音频需要先切片再合并结果。
- 中文场景建议明确传 `language="zh"`，避免短音频、方言或中英混杂时被识别成其他语言。
- `response_format="text"` 返回的是纯文本而不是 JSON，客户端不要直接按 JSON 解析。
- 如果服务端返回 404，先确认该兼容实现是否真的支持 `/v1/audio/transcriptions`，并不是所有“OpenAI 兼容”网关都实现了语音端点。

## 文本转语音（TTS）：`POST /v1/audio/speech`

输入文本，返回音频二进制流，请求体为 JSON。

### curl 请求

```bash
curl -f http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4o-mini-tts",
    "input": "你好，这是一段语音合成测试。",
    "voice": "alloy",
    "response_format": "mp3",
    "speed": 1.0,
    "instructions": "用自然、平静的语气朗读。"
  }' \
  -o output.mp3
```

建议加上 `-f`（`--fail`），否则遇到 401/400 时返回的错误 JSON 也会被写进 `output.mp3`，看起来像“音频生成了但播不出来”。

### 常用参数

| 参数 | 说明 |
| --- | --- |
| `model` | 必填，TTS 模型，如 `tts-1`、`tts-1-hd`、`gpt-4o-mini-tts`，以服务端支持为准 |
| `input` | 必填，要朗读的文本，注意单次字符数上限（OpenAI 的 `tts-1` 约为 4096 字符） |
| `voice` | 必填，音色，如 `alloy`、`echo`、`fable`、`onyx`、`nova`、`shimmer` 等，具体可选值取决于模型 |
| `response_format` | 可选，`mp3`、`opus`、`aac`、`flac`、`wav`、`pcm`，不同服务支持范围不同 |
| `speed` | 可选，语速倍率，通常范围 0.25–4.0 |
| `instructions` | 可选，只对支持该能力的模型生效（如 `gpt-4o-mini-tts`），用于描述语气、情感和朗读风格 |

### Python SDK

```python
speech_file_path = "output.mp3"

with client.audio.speech.with_streaming_response.create(
    model="gpt-4o-mini-tts",
    voice="alloy",
    input="你好，这是一段语音合成测试。",
    response_format="mp3",
    instructions="用自然、平静的语气朗读。",
) as response:
    response.stream_to_file(speech_file_path)
```

注意事项：

- 返回的是 `audio/mpeg` 等音频二进制，不是 JSON；不要对响应调用 `.json()`。
- 不同音色对中文的支持差异很大，有的音色只适合英文，上线前需要实际试听；部分兼容服务使用自定义音色 ID。
- 长文本不要一次全部塞进去：按句子或段落切分，逐段合成后再拼接，既避开字符上限，也便于失败重试。
- 如果使用 `pcm` 格式，得到的是没有文件头的裸采样数据，播放或封装成 WAV 时需要自行补采样率、声道数和位深等参数。

## 语音翻译：`POST /v1/audio/translations`

把任意受支持语言的音频翻译成**英文文本**。和转写接口一样使用 `multipart/form-data`，但它的语义是“转写 + 翻译成英文”，而不是指定目标语言。

### curl 请求

```bash
curl http://localhost:8000/v1/audio/translations \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -F file=@chinese_audio.mp3 \
  -F model=whisper-1 \
  -F response_format=json
```

### 常用参数

| 参数 | 说明 |
| --- | --- |
| `file` | 必填，待翻译的音频文件 |
| `model` | 必填，如 `whisper-1` |
| `prompt` | 可选，英文提示词，用于指定术语或风格 |
| `response_format` | 可选，`json`、`text`、`srt`、`verbose_json`、`vtt` |
| `temperature` | 可选，采样温度，范围 0–1 |

### Python SDK

```python
with open("chinese_audio.mp3", "rb") as f:
    result = client.audio.translations.create(
        model="whisper-1",
        file=f,
        response_format="json",
    )

print(result.text)   # 英文字幕/译文
```

注意事项：

- 翻译接口没有 `language` 参数，输出固定为英文；它不会按你传入的语言代码翻译成中文、日文等其他目标语言。
- 如果需要“中文音频 → 日文文本”或“英文音频 → 中文文本”，可以拆成两步：先用 `/v1/audio/transcriptions` 转写原文，再用 `/v1/chat/completions` 让模型翻译成目标语言。
- 两步方案不如端到端翻译直接，专有名词、语气和时间轴对齐需要在提示词或后处理中额外约束。
- 语音翻译是兼容实现中最容易被省略的端点之一，接入前先确认服务端是否支持；404 通常代表未实现，而不是参数错误。

## 接入与排查清单

1. **地址不要重复或漏掉 `/v1`**：SDK 的 `base_url` 写到 `/v1`；`curl` 写完整路径到 `/v1/chat/completions` 等。写成 `/v1/v1/...` 或漏掉 `/v1` 都会 404。
2. **区分请求体类型**：对话和 TTS 用 JSON；STT 和语音翻译用 `multipart/form-data`；TTS 返回二进制音频；流式对话返回 SSE。
3. **模型名以服务端为准**：OpenAI 的 `gpt-4o`、`whisper-1` 等名字不一定在每个兼容服务上存在，可以查看服务端 `/v1/models` 或部署文档。
4. **能力支持是分级的**：实现了 `/v1/chat/completions` 不代表同时实现了音频三个端点，也不代表支持工具调用、流式、时间戳、`instructions` 等扩展参数。
5. **错误处理要区分阶段**：先看 HTTP 状态码，再按 `Content-Type` 解析响应；音频接口出错时返回的是 JSON，不要直接当音频保存。
6. **线上部署注意代理与安全**：流式对话需要关闭反向代理缓冲；音频上传需要放宽请求体大小限制；API Key 只放在服务端，避免暴露在前端代码或公开仓库中。

## 参考

- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [OpenAI Audio API 指南](https://platform.openai.com/docs/guides/audio)
