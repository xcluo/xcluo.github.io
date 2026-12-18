---
title: "async operation"
---

### async def + await

## asyncio

### 同步函数转异步

在 `async def` 或事件循环回调中，把同步函数桥接到异步执行，避免阻塞事件循环

```python
# 需要自定义 executor / 进程池时使用
loop = asyncio.get_running_loop()
ret = await loop.run_in_executor(None, sync_func, *args)

# 推荐：Python 3.9+，直接支持 args/kwargs，自动复制 contextvars
ret = await asyncio.to_thread(sync_func, *args, **kwargs)

## asyncio.to_thread 内部实现（简化） ##
async def to_thread(func, /, *args, **kwargs):
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    func_call = functools.partial(ctx.run, func, *args, **kwargs)
    return await loop.run_in_executor(None, func_call)
```

#### `get_running_loop` 与 `get_event_loop`

在协程或事件循环回调中，优先使用 `asyncio.get_running_loop()`（即`asyncio.to_thread`）。`asyncio.get_event_loop()` 是旧式接口，行为依赖 Python 版本，容易拿到尚未运行的 loop，不推荐。

| 场景 | `get_running_loop()` | `get_event_loop()` |
|------|------------------------------|----------------------------|
| 有运行中的事件循环（如协程内） | 返回当前正在运行的 loop | 返回同一个 loop |
| 没有运行中的事件循环 | 立即抛出 `RuntimeError: no running event loop` | 旧版本可能返回/创建未运行的 loop；新版本可能报错 |
| 推荐场景 | 协程、回调内部推荐使用 | 仅用于兼容旧代码，不推荐 |

!!! warning
    - `get_running_loop()` 必须在正在运行的事件循环中调用，通俗来说就是在 `async def` 函数或事件循环回调中调用。
    - 不要使用 `get_event_loop()` 获取尚未启动的 loop，事件循环未运行时任务不会被推进。

### 并发任务

三者都用于在事件循环中并发调度多个协程，区别在于返回结果的方式和顺序：

| API | 返回 | 结果顺序 | 适用场景 |
|------|------|----------|----------|
| `create_task` | `Task` 对象 | 由手动 `await` 决定处理顺序 | 单独创建并管理并发/后台任务 |
| `gather` | 结果列表 | 与传入顺序一致 | 等待一批任务全部完成并按顺序取结果 |
| `as_completed` | 已完成任务的迭代器 | 按完成顺序，不保序 | 谁先完成先处理谁 |

#### `create_task`

生成异步并发任务（返回 `Task` 对象并立即调度执行），搭配 `await` 几乎等价于 `gather`。

```python
async def fetch(name, delay):
    await asyncio.sleep(delay)
    return name

async def main():
    t1 = asyncio.create_task(fetch("A", 1))
    t2 = asyncio.create_task(fetch("B", 2))

    # 创建后两个任务已并发执行；依次 await 即可拿到各自结果
    print(await t1)  # A
    print(await t2)  # B
```

!!! info
    - 创建任务后要保存引用（或 `await` / 交给 `gather`），否则任务可能被垃圾回收。
    - `await task` 时若任务抛出异常会在此处抛出；不等待时异常可能只打印 `Task exception was never retrieved` 警告。
    - `task.cancel()` 可取消任务。

#### `gather`

仅能在异步函数或事件循环回调中并发批量执行异步任务，结果顺序与传入任务的顺序一致，比逐个 `await` 更快。

```python
async def main():
    results = await asyncio.gather(
        fetch("A", 3),
        fetch("B", 1),
        fetch("C", 2),
        return_exceptions=False         # 异常是否作为结果返回，为True时不中断其他任务
    )
    print(results)  # ['A', 'B', 'C']：与传入顺序一致，而非完成顺序
```

!!! info
    - 默认 `return_exceptions=False`：某个任务抛异常时立即向外抛出，其余任务不会被取消，仍继续执行，但实际上是结果被丢弃的白跑。
    - `gather` 传入协程时会自动包装成 `Task` 调度，所以传入协程和任务均可。
    - `gather` 本身被取消时，所有未完成的子任务也会被取消。

#### `as_completed`

批量并发执行异步任务，按任务**完成顺序**产出结果，结果不保序。

```python
async def main():
    tasks = [
        asyncio.create_task(fetch("A", 3)),
        asyncio.create_task(fetch("B", 1)),
        asyncio.create_task(fetch("C", 2)),
    ]
    for coro in asyncio.as_completed(tasks):
        result = await coro
        print(result)  # B → C → A
```

关联任务与源信息：构建任务时使用 `dict` 记录 `{task: meta}`，遍历 `as_completed` 时通过 `dict.get` 取回元信息。Python 3.13+ 支持 `async for`，会直接产出原始 `Task` 对象：

```python
async def main():
    tasks = {
        asyncio.create_task(fetch("A", 3)): "A",
        asyncio.create_task(fetch("B", 1)): "B",
    }
    async for task in asyncio.as_completed(tasks.keys()):
        meta = tasks.get(task)
        result = await task
        print(meta, result)
```

!!! info
    - 与`gather`类似，传普通列表时，`as_completed` 会在内部把协程包装成 `Task` 并发执行。
    - Python 3.12 及更早版本的 `for ... in asyncio.as_completed(tasks)` 产出的是包装协程而非原 `Task`，不能直接用 `tasks.get()` 映射回原任务； [|Python|3.13|] 及以后版本可以实现映射。

### 其他常用 API

- `if asyncio.iscoroutine(init_response): ret = await init_response` 如果是协程，则返回协程结果
- `asyncio.run` 任意（同/异步函数）场景启动异步（函数）事件循环
- `asyncio.ensure_future`
- `asyncio.wait_for`
- `asyncio.Semaphore` 异步信号量，用于并发控制

## aiohttp

- `Session → session.post`
- `aiohttp.ClientSession` 创建aiohttp会话
- `async_session.post` 发起异步POST请求

```python
async def main():
    async with aiohttp.ClientSession() as session:
        async with session.post(
            url,
            json=payload,
            headers=headers
        ) as res:
            ...  # 具体任务逻辑，常通过yield分段返回
```

## aiofiles

异步读取文件

```python
async def upload_file(file: UploadFile = File(...)):
    # 异步打开文件 async + aiofiles
    async with aiofiles.open(f"uploads/{file.filename}", "wb") as f:
        # 异步读取传入的流信息
        content = await file.read()
        # 异步写入文件
        await f.write(content)
    
    return {"filename": file.filename, "status": "uploaded"}
```