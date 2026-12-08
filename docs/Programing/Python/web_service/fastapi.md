---
title: "FastAPI"
---

```bash
pip install fastapi[standard]
pip install uvicorn  
```

```python
from fastapi import Path, Query
from fastapi import WebSocket, WebSocketDisconnect
```

### 查看网页服务

- 使用 Pydantic 数据验证库，通过python类型提示，更方便开发效率更高
- 基于 Starlette 异步Web框架
- ASGI (Asynchronous Server Gateway Interface) Uvicorn支持高并发请求
- 内置Swagger UI(docs)和ReDoc(redoc)，自动是生成交互式API文档

## Router

FastAPI 是应用的主体，而 APIRouter 是应用的模块化组件

### FastAPI

```python
FastAPI(
    title="FastAPI",                # 的标题，会显示在自动生成的交互式文档（如 Swagger UI）中。
    description="",                 # 详细描述，支持 Markdown，渲染在文档标题下方
    version="0.1.0",                # API 文档版本号，不会改变任何 API 的访问路径。
    lifespan=None,                  # 管理应用的生命周期，详见 lifespan
    openapi_url="/openapi.json",    # Union[str, None]，OpenAPI schema（JSON）的访问路径，文档渲染的数据源
    docs_url="/docs",               # Union[str, None]，Swagger UI 的访问路径（交互式调试）
    redoc_url="/redoc",             # Union[str, None]，ReDoc 的访问路径（只读阅读）
)
```

#### `lifespan`

lifespan 是 FastAPI 管理应用生命周期启动和关闭事件的推荐方式，负责在应用开始接收请求前执行初始化工作，并在应用结束前进行清理。

```python
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---------- 应用启动后执行的逻辑 ----------
    logger.info("🚀 应用启动，执行初始化...")
    app.state.db = await init_db()              # 执行数据库初始化操作（若无创建，若有不做处理）
    yield                                       # 使用yield分隔启动和关闭逻辑
    # ---------- 应用关闭后执行的逻辑 ----------
    logger.info("🛑 应用关闭，执行清理...")
    await app.state.db.close()                  # 执行断开数据库连接操作

app = FastAPI(lifespan=lifespan)                # 应用lifespan
```

#### 接口文档

通过 `openapi_url`、`docs_url`、`redoc_url` 三个参数控制自动生成的接口文档，生产环境可按需关闭或自定义。

```python
app = FastAPI(
    openapi_url="/openapi.json",   # OpenAPI schema 的访问路径
    docs_url="/docs",              # Swagger UI 的访问路径
    redoc_url="/redoc",            # ReDoc 的访问路径
)
```

三者关系：`OpenAPI schema` 提供规范的 JSON 数据 ⟶ 前端渲染出 `Swagger UI` 与 `ReDoc`。

- `openapi_url`: 返回 OpenAPI 规范的 JSON 数据，是文档的**数据源**；也是所有自动化工具（客户端代码生成等）的接入点
- `docs_url`: Swagger UI，支持 “Try it out” 交互式调试接口
- `redoc_url`: ReDoc，纯只读文档，排版更适合阅读/分享，但不便于调试

生产环境常需**关闭文档**，避免接口信息暴露

```python
app = FastAPI(redoc_url=None)                    # 仅关闭 ReDoc，保留 /docs
app = FastAPI(docs_url=None, redoc_url=None)     # 仅保留 /openapi.json
app = FastAPI(openapi_url=None)                  # 关闭 OpenAPI 后，docs/redoc 因缺少数据源不再生成
```

#### Middleware

中间件运行在 `client ⟷ middleware ⟷ server` 之间，请求与响应都会依次穿过它，因此常用于实现**全局的横切逻辑**（如日志、耗时统计、鉴权、CORS、限流等），而无需在每条路由里重复编写。

- **全局生效**：对注册当前中间件的 `app` 下所有路由统一生效
- **洋葱模型**（本质为递归传递）：请求由外向内逐层进入，响应由内向外逐层返回

=== "装饰器写法"

    基于 `BaseHTTPMiddleware` 的函数式写法，最简洁。

    ```python
    @app.middleware("http")
    async def my_middleware(request, call_next):
        # ---- 请求阶段：call_next 之前 ----
        response = await call_next(request)      # 传递到内层中间件 / 路由
        # ---- 响应阶段：call_next 之后 ----
        response.headers["X-Custom"] = "xcluo"
        return response
    ```

    - `call_next(request)`：把请求交给内层中间件或路由，并**等待**其返回 `Response`
    - `call_next` **之前**是"请求前"逻辑，**之后**是"响应后"逻辑，执行上类似递归
    - 必须 `return response`，否则客户端拿不到响应

=== "类式写法"

    定义中间件类并注册，便于复用与传参。

    ```python
    from starlette.middleware.base import BaseHTTPMiddleware

    class MyMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            response = await call_next(request)
            response.headers["X-Custom"] = "xcluo"
            return response

    app.add_middleware(MyMiddleware)
    ```

    也可直接传入 `dispatch` 函数，等价于上面的装饰器写法：

    ```python
    app.add_middleware(BaseHTTPMiddleware, dispatch=my_dispatch_function)
    ```

=== "复用与解耦"

    把中间件逻辑封装成函数，通过传入 `app` 完成注册（原地修改，装饰器在函数定义时即生效）：

    ```python
    def request_middleware(app, prefix="[LOG]"):
        @app.middleware("http")
        async def middleware(request, call_next):
            print(f"{prefix} 请求前:")
            response = await call_next(request)
            print(f"{prefix} 请求后:")
            return response
        return app

    app = request_middleware(app, prefix="[LOG]")
    ```

    - 返回值按约定为 `app`，便于链式注册；因是原地注册，赋值与否都能生效，但建议赋值以保持"返回值即应用实例"的语义一致

=== "内置中间件"

    FastAPI 内置了常用中间件，通过 `app.add_middleware` 传入即可，如 CORS、GZip。

    ```python
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    ```

**执行顺序**

- `@app.middleware(...)` 与 `app.add_middleware(...)`：**后注册的在外层**，即请求阶段**先**执行、响应阶段**后**执行（与注册顺序相反）

    ```python
    app.add_middleware(A)   # 先注册 → 内层
    app.add_middleware(B)   # 后注册 → 外层
    # 请求: B → A → 路由；响应: 路由 → A → B
    ```

- `FastAPI(middleware=[...])`：**列表顺序即由外到内**

    ```python
    from starlette.middleware import Middleware

    app = FastAPI(middleware=[Middleware(A), Middleware(B)])
    # 请求: A → B → 路由
    ```

**注意事项**

- 函数式 / `BaseHTTPMiddleware` 对流式响应、请求体的读取有局限（会缓冲内容）；对性能或 SSE / 下载等流式场景敏感时，可改用纯 ASGI 中间件
- 中间件对**所有**路由生效；若只想作用于某个模块，应改用 `APIRouter(dependencies=[...])` 或路由级依赖

#### 启动服务

- `uvicorn file_name:app_name --reload`
- `fastapi dev file_name.py` 调试fastapi代码
- `python file_name.py`
    ```python
    uvicrrn.run(
        app,
        *,
        host="127.0.0.1",
        port=8000,
        reload=False,           # 是否自动更新改动
        log_level=None,
    )
    ```

### APIRouter

`APIRouter` 是应用的模块化组件：把一组相关路由（如某个业务模块）打包到独立文件，再通过 `app.include_router()` 挂载到主应用，使项目结构更清晰、便于维护。

```python
from fastapi import APIRouter

router = APIRouter(
    prefix="/items",            # 该 router 下所有路由的 URL 前缀（必须以 / 开头、不能以 / 结尾）
    tags=["items"],             # 文档中的分组标签，作用于该 router 下所有路由
    dependencies=[],            # 作用于该 router 下所有路由的依赖（路由级以来）
    responses={},               # 该 router 下所有路由默认的响应模型/说明
    deprecated=False,           # 是否将该 router 下的接口标记为弃用
    include_in_schema=True,     # 是否将其包含进 OpenAPI 文档
)
```

#### `prefix`

为 router 下的所有路由统一添加 URL 前缀，避免在每个装饰器里重复书写。

- 拼接规则：`最终路径 = router.prefix + 路由装饰器中的路径`
- 格式要求（否则启动即报错）：**必须以 `/` 开头**，且**结尾不能带 `/`**

    ```python
    APIRouter(prefix="/items")     # ✅
    APIRouter(prefix="items")      # ❌ 必须以 / 开头
    APIRouter(prefix="/items/")    # ❌ 结尾不能带 /
    ```

    ```python
    router = APIRouter(prefix="/items")

    @router.get("/{item_id}")      # → /items/{item_id}
    @router.get("/")               # → /items/
    ```

- 与 `include_router` 的 prefix 叠加：挂载时给定的 prefix 会加在 router 自身 prefix 之前

    ```python
    app.include_router(router, prefix="/api")   # 最终 → /api/items/{item_id}
    ```

#### `tags`

为 router 下的所有路由统一打标签，用于 **Swagger UI / ReDoc 中的接口分组**，让同一模块的接口折叠在同一个分组下。

- 类型为 `list[str]`（也可用 `Enum`），可同时打多个标签，接口会出现在多个分组中

    ```python
    router = APIRouter(prefix="/items", tags=["items"])
    ```

- 建议配合全局 `openapi_tags` 为每个标签补充描述（显示在文档分组标题下方）：

    ```python
    app = FastAPI(
        openapi_tags=[
            {"name": "items", "description": "商品相关接口"},
            {"name": "users", "description": "用户相关接口"},
        ]
    )
    ```

- 也可在单个路由装饰器上单独指定 `tags`，其会与 router 的 `tags` **合并**而非覆盖：

    ```python
    @router.get("/special", tags=["special"])   # 同时归入 items 与 special 两个分组
    def read_special():
        ...
    ```

- 挂载时还可在 `app.include_router(router, tags=[...])` 中临时追加标签

## 请求

### http请求

常见的请求如下

| 装饰器             | HTTP 方法 | 语义   | 典型用途           |
| --------------- | ------- | ---- | -------------- |
| `@app.get()`    | GET     | 获取资源 | 查询数据、搜索、获取列表   |
| `@app.post()`   | POST    | 创建资源 | 新增数据、提交表单、上传文件 |
| `@app.put()`    | PUT     | 全量更新 | 替换/更新完整资源      |
| `@app.delete()` | DELETE  | 删除资源 | 删除数据           |
| `@app.patch()`  | PATCH   | 局部更新、补丁 | 部分字段更新         |

### websocket请求

WebSocket 提供全双工通信能力，允许服务器与客户端建立持久连接，实现实时双向数据传输，常用于即时通讯、实时推送、在线协作等场景。

```python
from fastapi import FastAPI, WebSocket

app = FastAPI()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"收到: {data}")
    # 客户端主动断开
    except WebSocketDisconnect:
        print("连接关闭")
        await websocket.close()
    except Exception as e:
        print(f"发生错误: {e}")
        await websocket.close(code=1011)
```

#### 常用方法

=== "建立连接"
    接受并建立websocket连接
    ```python
    await wb.accept()
    #实际上触发 wb.send({"type": "websocket.accept"}) 以建立连接
    ```
=== "接收消息"
    接收消息，常规接收使用`while True`死循环接收，迭代接收使用`async for`异步循环接收
    ```python
    # 接收信息
    await wb.receive()

    # 接收文本消息， `receive_text | text_type`
    await receive_text()
    iter_text()         # async_iterator

    # 接收bytes消息，`receive_text | bytes_type`
    await receive_bytes()
    iter_bytes()        # async_iterator

    # 接收json消息，`receive_text | text_type or binary_type | json.loads`
    await receive_json(mode="text")
    iter_json()         # async_iterator
    ```
    
=== "发送消息"
    ```python
    # 发送消息
    await send(message: dict)

    # 发送文本消息，`text: data`
    await send_text(data: str)
    
    # 发送bytes消息，`bytes: data`
    await send_bytes()
    
    # 发送json消息，`json.dumps | text or bytes`
    await send_json(data, mode="text")
    ```

=== "关闭连接"
    关闭websocket连接
    ```python
    await wb.close(
        code:int = 1000,
        reason:str = None
    )
    # 实际上触发 wb.send({"type": "websocket.close"}) 以断开连接
    ```

#### 事件回调

- websocket.WebSocketApp
- 常用来作中继节点，将数据流转移至其它ws服务，如`客户端 → 被访问服务器（FastAPI） → 真实服务器`

### 参数相关

#### 路径参数

路径参数常渲染作url的一部分，即`url=prefix_url/{path_param}/suffix_url`，因此常通过渲染至url中进行参数传递

=== "常规写法"
    ```python
    @app.get/post/put/delete/patch("/xcluo/{item_id}")
    def read/create/update/delete_item(
        item_id: int,                       # 路径参数，path parameter
    ):
        return {"item_id": item_id}
    ```

=== "标准写法"
    ```python
    from fastapi import Path
    
    '''# 相关形参 #
    - 初始值: `default=...`
    - 数值相关形参: 
        - 数值大小: `gt, ge, lt, le`
    - 字符串相关形参: 
        - 字符串长度: `min_length, max_length`
        - 正则匹配: `pattern, regex`, 建议使用前者
    - `description: str` 路径参数的描述信息
    - `deprecated` 该路径参数是否已被弃用
    '''

    @app.get/post/put/delete/patch("/xcluo/{item_id}")
    def read/create/update/delete_item(
        item_id: int = Path(..., description="对象id")
    ):
        return {"item_id": item_id}
    ```


 好的，以下是参照你的路径参数格式生成的查询参数笔记：

---

#### 查询参数

查询参数常渲染作url的查询字符串，即`url=base_url?p1=v1&p2=v2`，有两种常用传入方式:

1. 手动拼接：即在url后 + `?p1=v1&p2=v2`
2. 自动渲染，如指定`requests`中的`params`参数

=== "常规写法"
    ```python
    @app.get/post/put/delete/patch("/xcluo/")
    def read_item(
        item_id: int,                       # 查询参数，query parameter
    ):
        return {"item_id": item_id}
    ```

=== "标准写法"
    ```python
    from fastapi import Query

    # 相关形参 #
    - 初始值: `default=...` 或具体值
    - 数值相关形参: 
        - 数值大小: `gt, ge, lt, le`
    - 字符串相关形参: 
        - 字符串长度: `min_length, max_length`
        - 正则匹配: `pattern, regex`, 建议使用前者
    - `description: str` 查询参数的描述信息
    - `deprecated` 该查询参数是否已被弃用
    '''

    @app.get/post/put/delete/patch("/xcluo")
    def read_item(
        item_id: int = Query(None, description="对象id")
    ):
        return {"item_id": item_id}
    ```

#### 请求体

- 请求体只能通过json字段传入
- 除手动拼接url外，查询参数只能通过params字段传入

`from fastapi import Body`

```python
requests.post(
    url,            # 通过指定目标url调用相应的请求体函数
    json=None,      # 传入的json格式数据
)
```

- `from enum import Enum`
- 传递方式:直接访问页面;通过本地代码访问

- 自定义验证规则:`typing + pydantic`
- `from pydantic import Field` 搭配BaseModel进行参数验证
- 表单数据类型:`from fastapi import Form` `user_name: str = Form(...)`, 引发`-H application/x-www-form-urlencoded` 而不是`application/json`, 查询参数此时不会出现在url处而是在数据 `-d` 处

#### 响应体

```python

class LXC(BaseModel):
    name: str
    age: int
    goods: list[str] = []

@app.get("/", response_model=LXC)
def lxc():
    # return LXC(name="xcluo", age=18)
    return {"name": "xcluo", "age": 18, "goods": []}
# - reponse_model限定返回的数据类型, 返回为json时会自动转型为BaseModel格式(要求json数据字段集大于等于BaseModel字段集合),因此两种方式均可
# - response_model_exclude_unset, 不返回未设值的字段(即不返回未设值的字段), 本质上与dict兼容
# - response_model_exclude_defaults
# - response_model_exclude_none
```

#### DI依赖注入

#### BackgroundTasks后台任务

### 请求处理扩展

#### 异常处理器

@app.exception_handler(ValueError)

#### 文件上传

- `pip install python-multipart`,`from fastapi import File, UploadFile` 上传文件
- `file: bytes=File(...)`,上传表单数据,docs中会自动出现选择文件button, 文件数据内容会存在`-F`中
- `file: UploadFile` 大文件上传(默认异步), 可通过`file.filename`获取上传文件名,常需搭配`async def ... await` 使用
- `import aiofiles` 异步打开文件 `async witha iofiles.open()`, 时间戳 (14, 18:00)
- `import asyncio`

- 上传多个文件`files: List[UploadFile] = File(...)`

#### requests

- 前部参数：通过路径渲染传递
- 中部参数：通过请求体传递
- 后部参数：可通过Depends依赖注入确定
- `from fastapi import HTTPException` 返回
- 服务器响应码,`{1: 信息响应,已接收,正在处理; 2: 成功响应; 3: 重定向; 4: client问题; 5: server问题}`
- `from fastapi import Request` 获取用户的request请求对象, 用于操控请求信息
- post接口需要定义request请求体


```python
# FastAPI和APIRouter均能进行include_router # 
app.include_router(
    router,
    prefix="",      # 为router设置的url前缀, 即 ip:port/suffix/path, 一般在各APIRouter中设置较为方便
    tags=[],        # 路由标签注释
)
```

```python
class Result(           
    BaseModel,          # 继承 Pydantic 基类
    Generic[T]          # 声明为泛型类，T 是类型参数
    success: bool
    err_code: Optional[str] = None
    err_msg: Optional[str] = None
    data: Optional[T] = None

    @classmethod
    def succ(cls, data: T):
        return Result(success=True, err_code=None, err_msg=None, data=data)
)
Result[list]        # 指定 list 为类型参数
Result.succ("lxc")  # 不指定类型参数直接声明,等价于Result[str].succ("lxc")
```

### 响应类型response

#### 文件

- 客户端`requests.post(stream=True)` 表示流式读取

```bash
# StreamingResponse除了用于流媒体输出，也可用于AR型LLM的时许输出
from fastapi import Response, FileResponse, StreamingResponse

app = FastAPI()
@app.get("/custom-file"):
async def get_custion_file():
    info = b"file content"
    return Response(
        content=info,
        media_type="text/plain",    # {text/pain: 文本内容, application/pdf: pdf文件, }
        headers={"Content-Disposition": "attachment;filename='file.txt'"}
                                    # attachment表示立即下载
    )
    return Response(
        path=file_path,
        media_type="application/pdf",    # {text/pain: 文本内容, application/pdf: pdf文件, vedio/mp4: mp4文件}
        headers={"Content-Disposition": "attachment;filename='file.pdf'"}
                                    # attachment表示立即下载, filename表示默认文件名
    )
```

- `from fastapi.responses import HTMLResponse` 响应格式控制,将返回的结果按照什么格式渲染解析

- `from fastapi.staticfiles import StaticFiles`
- `app.mount`: 为网页地址挂载html前端



### APIRouter 业务划分

- `from fastapi import APIRouter`

### 依赖注入

- Dependence Injection (DI)
- 依赖注入`from fastapi import Depends` 在参数传递至目标函数前，先进行前置注入函数的处理

#### 路径级

- `@app.get(dependencies=[Depends(path_di_func)])` 函数注入
- 对于含传入参数的函数，可对传入各参数分别进行Depends注入
#### 路由级
影响当前apirouter下的所有路由
- `APIRouter(dependencies=[Depends(router_di_func)])`
- 注入函数的传入参数为`token: str = Header(...)`

#### 全局级

- `FastAPI(dependencies=[Depends(global_di_func)])`
- 注入函数的传入参数为`request: Request`

```python
class FastAPI:
    def __init__(self,
    lifespan: Optional[Lifespan[AppType]] = None,       # 管理应用生命周期，支持同步和异步两种写法（替代了on_startup/on_shutdown 钩子，具体通过yeild关键字分隔）
    middleware: Optional[Sequence[Middleware]] = None,
)

- 同步lifespan直接定义函数,异步需要借助修饰器@asynccontextmanager
```

- 同步lifespan直接定义函数,异步需要借助修饰器@asynccontextmanager
- fastapi BackgroundTasks
- @app.websocket
