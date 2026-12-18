---
title: "pytest"
---

# pytest

```bash
pip install pytest
```

pytest 是 Python 最常用的测试框架，对标 Java 中的 JUnit，但语法更简洁：直接使用 `assert` 断言，无需继承测试类，也无需记忆 `assertEquals` 之类的断言方法。基本语法：`pytest [OPTIONS] [file_or_dir ...]`，`file_or_dir` 省略时从当前目录按发现规则收集

Option：

**测试选择**

- `-k EXPRESSION` 按名字子串（即包含）不区分大小写筛选，表达式逻辑运算符包括 `and, or, not`，如 `add or not sub`
- `-m MARKEXPR` 对自定义的标签精确筛选，表达式逻辑运算符包括 `and, or, not`，如`slow and not smoke`

**配置与其他**

- `-c FILE` 指定配置文件（如 `pytest.ini`）
- `-o NAME=VALUE` 覆盖 ini 配置项，如 `-o addopts=""`

## 测试发现规则

pytest 默认按下面的约定收集测试用例，符合约定才会被执行：

| 对象 | 约定 |
|------|------|
| 文件 | `test_*.py` 或 `*_test.py` |
| 函数/方法 | 以 `test_` 开头 |
| 类 | 以 `Test` 开头，且**不能**有 `__init__` 方法 |

### 发现规则配置（pytest.ini）

上述约定都可以在配置文件中自定义。pytest 按以下优先级查找配置（从当前目录向上查找，通常放在项目根目录）：

1. `pytest.ini`（`[pytest]`）
2. `pyproject.toml`（需包含 `[tool.pytest.ini_options]`）
3. `tox.ini`（`[pytest]`）
4. `setup.cfg`（`[tool:pytest]`）

`pytest.ini` 文件语法：

- 固定以 `[pytest]` 作为 section 头，配置项按 `key = value` 书写
- 以 `#` 开头的行是注释，空行会被忽略
- 值为列表时（如 `python_files`）用空格分隔多个值，也可换行缩进续写
- 相对路径以 rootdir 为基准解析（通常就是配置文件所在目录）
- 命令行参数优先级高于配置文件，可用 `-c FILE` 指定配置文件、`-o key=value` 临时覆盖配置项

```ini
# pytest.ini
[pytest]
# 未在命令行指定 file_or_dir 时，只在这些目录中查找测试（命令行传路径时该配置失效）
testpaths = tests
# 测试文件命名模式，可配置多个
python_files = test_*.py *_test.py
# 测试类名前缀或 glob 模式
python_classes = Test*
# 测试函数/方法名前缀或 glob 模式
python_functions = test_*
# 收集时跳过的目录，默认已包含 *.egg .* build dist node_modules venv 等
norecursedirs = .* build dist venv
# 始终附加到命令行上的参数
addopts = -v -ra --strict-markers
```

| 配置项 | 默认值 | 作用 |
|--------|--------|------|
| `testpaths` | 无（当前目录） | 未指定路径参数时默认搜索的测试目录 |
| `python_files` | `test_*.py *_test.py` | 识别为测试模块的文件匹配模式 |
| `python_classes` | `Test` | 识别为测试类的名称前缀或 glob 模式 |
| `python_functions` | `test` | 识别为测试函数/方法的名称前缀或 glob 模式 |
| `norecursedirs` | `*.egg .* _darcs build CVS dist node_modules venv {arch}` | 递归收集时跳过的目录模式 |

```python
# test_demo.py
def test_add():
    assert 1 + 1 == 2


class TestMath:
    def test_sub(self):
        assert 3 - 1 == 2
```

## 断言

pytest 会重写 `assert` 语句，失败时自动打印表达式中的中间值，无需额外写断言消息。

```python
def test_assert():
    a, b = 1, 2
    assert a == b          # E       assert 1 == 2
```

### 断言异常与警告

```python
import pytest


def test_raises():
    with pytest.raises(ZeroDivisionError):
        1 / 0

    # 同时校验异常信息
    with pytest.raises(ValueError, match="invalid literal"):
        int("abc")

    # 获取异常对象
    with pytest.raises(KeyError) as exc_info:
        {}["missing"]
    assert exc_info.value.args[0] == "missing"


def test_warns():
    import warnings

    with pytest.warns(UserWarning, match="deprecated"):
        warnings.warn("deprecated", UserWarning)
```

> `pytest.raises` 未抛出异常时会判定用例失败；`match` 使用 `re.search` 匹配异常字符串。

### 浮点数与近似比较

```python
import pytest

assert 0.1 + 0.2 == pytest.approx(0.3)
assert 0.1 + 0.2 == pytest.approx(0.3, abs=1e-9)      # 绝对误差
assert 1000 == pytest.approx(1001, rel=1e-2)          # 相对误差
```

## pytest.mark 标记

- `@pytest.mark.mark_name` 测试方法标记
- `pytest.mark.parametrize` 参数化
- `pytest.mark.skip` 无条件跳过
- `pytest.mark.skipif` 满足条件时跳过
- `pytest.mark.xfail` 预期失败
- `pytest.mark.usefixtures` 为用例/类声明 fixture

### 自定义标记

自定义标记需要在配置文件中注册，否则会提示 `PytestUnknownMarkWarning`。

```ini
# pytest.ini
[pytest]
markers =
    slow: 标记耗时较长的测试
    smoke: 冒烟测试
```

```python
import pytest


@pytest.mark.slow
def test_big_data():
    ...


@pytest.mark.smoke
class TestSmoke:
    def test_api(self):
        ...
```

```bash
pytest -m slow                 # 只运行 slow
pytest -m "smoke and not slow" # 组合筛选，条件用 "" 包裹
```

### parametrize 参数化

```python
import pytest


@pytest.mark.parametrize("a, b, expected", [
    (1, 1, 2),
    (2, 3, 5),
    (0, 0, 0),
])
def test_add(a, b, expected):
    assert a + b == expected
```

```python
# 自定义用例 id，便于阅读报告
@pytest.mark.parametrize("value", [1, 2], ids=["one", "two"])
def test_ids(value):
    ...


# 堆叠多个 parametrize，结果取笛卡尔积
@pytest.mark.parametrize("x", [0, 1])
@pytest.mark.parametrize("y", [2, 3])
def test_cartesian(x, y):
    ...
```

> `parametrize` 也能作用于 fixture（`indirect=True`），或用于覆盖 fixture 的值。

### skip / skipif / xfail

```python
import sys
import pytest


@pytest.mark.skip(reason="功能尚未实现")
def test_unfinished():
    ...


@pytest.mark.skipif(sys.version_info < (3, 10), reason="需要 Python 3.10+")
def test_new_syntax():
    ...


@pytest.mark.xfail(reason="已知 bug，暂不修复")
def test_known_bug():
    assert 1 == 2


@pytest.mark.xfail(strict=True)   # 意外通过时判定为失败
def test_must_fail():
    assert 1 == 2
```

| 标记 | 结果 |
|------|------|
| `skip` | 直接跳过，报告中记为 skipped |
| `skipif` | 条件为真时跳过 |
| `xfail` | 运行但预期失败，记为 xfailed；意外通过记为 xpassed |
| `xfail(strict=True)` | 意外通过时记为 failed |

## pytest.fixture 夹具

fixture 用于准备测试所需的数据/环境，通过参数注入到用例中，执行完可自动清理。

```python
import pytest


@pytest.fixture
def db():
    conn = connect_db()      # setup
    yield conn
    conn.close()             # teardown（yield 之后的代码一定会执行）


def test_query(db):          # 参数名即 fixture 名
    assert db.query("select 1") == 1
```

### scope 作用域

| scope | 说明 |
|-------|------|
| `function` | 默认，每个用例执行一次 |
| `class` | 每个测试类执行一次 |
| `module` | 每个模块执行一次 |
| `package` | 每个包执行一次 |
| `session` | 整个测试会话执行一次 |

```python
@pytest.fixture(scope="session")
def config():
    return load_config()
```

### autouse 自动生效

```python
@pytest.fixture(autouse=True)
def clean_tmp_files():
    yield
    remove_tmp_files()
```

### usefixtures 声明式调用

用例不需要 fixture 的返回值、只想触发其副作用时，可用标记代替参数注入（也可用在类上）。

```python
@pytest.mark.usefixtures("clean_tmp_files")
def test_something():
    ...
```

### conftest.py

`conftest.py` 中的 fixture 无需导入，对其所在目录及子目录下的用例自动生效，常用于共享 fixture 和 hook。

```python
# conftest.py
import pytest


@pytest.fixture
def sample_data():
    return {"name": "test", "age": 18}
```

### 参数化 fixture

```python
@pytest.fixture(params=[1, 2, 3])
def number(request):
    return request.param


def test_number(number):     # 自动执行 3 次
    assert number > 0
```

### 使用 request 访问上下文

```python
@pytest.fixture
def user(request):
    print(f"当前用例：{request.node.name}")
    return request.param if hasattr(request, "param") else None
```

### 常用内置 fixture

| fixture | 说明 |
|---------|------|
| `tmp_path` | 每个用例独立的临时目录（pathlib.Path） |
| `tmp_path_factory` | session 级临时目录工厂 |
| `capsys` | 捕获 stdout/stderr |
| `capfd` | 捕获文件描述符级别的输出 |
| `monkeypatch` | 临时修改属性、环境变量、`sys.path`、工作目录 |
| `caplog` | 捕获日志记录 |
| `request` | 当前用例/夹具的上下文信息 |

```python
def test_output(capsys):
    print("hello")
    captured = capsys.readouterr()
    assert captured.out == "hello\n"


def test_env(monkeypatch):
    monkeypatch.setenv("DEBUG", "1")
    monkeypatch.setattr("os.getcwd", lambda: "/tmp")
```

## 常用命令

- `pytest` 运行所有测试
- `pytest test_file.py` 运行特定文件测试
- `pytest test_file.py::test_case` 运行特定文件中的特定测试用例
- `pytest test_file.py::TestClass::test_case` 运行特定测试类中的用例
- `pytest -v/-q` 显示详情/简略
- `pytest -x` 首次失败时停止
- `pytest --maxfail=n` 失败 n 次后停止
- `pytest -s` 显示打印输出（不捕获 stdout）
- `pytest --lf` 只运行上次失败的用例
- `pytest --ff` 先运行上次失败的用例
- `pytest -n auto` 多进程并行（需 `pytest-xdist`）
- `pytest --junitxml=report.xml` 生成 JUnit 格式报告
- `pytest --html=report.html --self-contained-html` 生成 HTML 报告（需 `pytest-html`）
- `pytest --cov=package` 统计覆盖率（需 `pytest-cov`）
- `pytest -m mark_name` 运行特定标记的测试用例，多个 `mark_name` 可通过 `and, or, not` 连接，用 `""` 包裹
- `pytest -k substring` 测试用例名带有 `substring` 字串的用例

## 配置文件

配置文件可以是 `pytest.ini`、`pyproject.toml` 或 `tox.ini`，推荐放在项目根目录。

```ini
# pytest.ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v -ra --strict-markers
markers =
    slow: 标记耗时较长的测试
    smoke: 冒烟测试
```

```toml
# pyproject.toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v -ra --strict-markers"
markers = [
    "slow: 标记耗时较长的测试",
    "smoke: 冒烟测试",
]
```

## 常用插件

| 插件 | 作用 |
|------|------|
| `pytest-cov` | 覆盖率统计 |
| `pytest-xdist` | 多进程/分布式并行执行 |
| `pytest-mock` | 提供 `mocker` fixture，封装 `unittest.mock` |
| `pytest-html` | 生成 HTML 测试报告 |
| `pytest-rerunfailures` | 失败用例自动重跑 |
| `pytest-randomly` | 随机化用例执行顺序，暴露用例间依赖 |

```bash
pip install pytest pytest-cov pytest-xdist pytest-mock pytest-html
```

## 常见问题

### mock 外部依赖

```python
# 使用 pytest-mock
def test_request(mocker):
    mock_get = mocker.patch("requests.get")
    mock_get.return_value.status_code = 200
    assert fetch()["status"] == 200
    mock_get.assert_called_once()
```

### 用例之间相互依赖

pytest 默认按文件与定义顺序执行，但用例应保持独立。不要依赖上一个用例的副作用，公共逻辑抽成 fixture。

### 打印被吞掉

默认捕获输出，仅在用例失败时展示。调试时加 `-s`，或使用 `pytest --capture=no`。
