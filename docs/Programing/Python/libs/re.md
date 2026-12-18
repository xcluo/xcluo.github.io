---
title: "re"
---

# re

## 常用方法

### `search`

`re.search(pattern, text, flags=0)` 返回 `text` 中对应 `pattern` 的**第一个匹配**字符串，未找到时返回 `None`。

返回结果具有 `group()` 相关属性：

| 方法 | 说明 |
|------|------|
| `group(num=0)` | 返回匹配的整个字符串（`0` 表示整个匹配）；`group(n)` 返回整个匹配中第 n 个 `()` 分组匹配到的字符串 |
| `groups()` | 返回整个匹配中所有 `()` 分组匹配到的字符串组成的元组 |

```python
import re

text = "hello world luomou, do you like me?"
result = re.search(r"l(\w+)(.*?)m", text)
print(result.group())    # llo world luom
print(result.group(1))   # lo
print(result.groups())   # ('lo', ' world luo')
```

### `findall`

`re.findall(pattern, text, flags=0)` 返回**所有匹配**字符串组成的列表，匹配能力比 `re.search()` 更强。

分两种情况：

- 返回 pattern 中 `()` 内匹配的部分：

```python
import re

text = "hello world luomou, do you like me?"
result = re.findall(r"l(\w+)m", text)
print(result)  # ['uo']
# 无括号时匹配整个pattern
result = re.findall(r"l\w+m", text)
print(result)  # ['luom']
```

!!! info
    pattern 中包含多个分组或使用`|`分隔时，`findall` 返回的每个元素是各分组结果组成的元组。

## 贪婪与非贪婪匹配

量词 `*`、`+`、`?`、`{m,n}` 默认是**贪婪匹配**，会在满足匹配的前提下尽可能多地匹配字符；在量词后加 `?` 变为**非贪婪匹配**（`*?`、`+?`、`??`、`{m,n}?`），尽可能少地匹配。

```python
import re

text = "<a>1</a><b>2</b>"

re.findall(r"<.*>", text)    # ['<a>1</a><b>2</b>']  贪婪：一直匹配到最后一个 >
re.findall(r"<.*?>", text)   # ['<a>', '</a>', '<b>', '</b>']  非贪婪：遇到第一个 > 就结束
```

!!! info
    `.` 默认不匹配换行符，如需匹配换行可加 `re.S`（`re.DOTALL`）标志。

## 分组与断言

### 非捕获分组 (?:...)

`(?:...)` 只做分组（可配合量词或 `|` 使用），但**不捕获**内容，不会出现在 `group(n)` / `groups()` 或 `findall` 的分组结果中。

```python
import re

m = re.search(r"(?:ab)+(\d+)", "abab123")
m.group()    # 'abab123'
m.group(1)   # '123'
m.groups()   # ('123',)
```

### 命名分组

命名分组 `(?P<name>...)` 相当于把匹配的内容命名为相应的键，之后可以通过名称而不是数字下标访问；它仍然是一个捕获分组，也会占用分组编号。

| 语法/方法 | 说明 |
|-----------|------|
| `(?P<name>pattern)` | 定义名为 `name` 的命名分组 |
| `group("name")` | 返回指定命名分组匹配到的字符串 |
| `groupdict()` | 返回所有命名分组组成的字典 `{name: value}` |
| `(?P=name)` | 反向引用：匹配前面 `name` 分组实际匹配到的**相同字符串**（引用的是文本，不是重新匹配一次 pattern） |

```python
s = "1102231990xxxxxxxx"
res = re.search(r"(?P<province>\d{3})(?P<city>\d{3})(?P<born_year>\d{4})", s)
print(res.groupdict())
# {'province': '110', 'city': '223', 'born_year': '1990'}

print(res.group("province"))  # '110'
print(res.group(1))           # '110'，命名分组同样有编号


# (?P=name)：要求后面出现与前面命名分组完全相同的**文本**
re.search(r"(?P<word>\w+)\s+(?P=word)", "hello hello")  # 匹配 'hello hello'
re.search(r"(?P<word>\w+)\s+(?P=word)", "hello world")  # None


line = "2026-12-17 14:00 INFO login user=alice"
pattern = r"(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}) (?P<level>\w+) (?P<message>.*)"
res = re.search(pattern, line)
print(res.groupdict())
# {'date': '2026-12-17', 'time': '14:00', 'level': 'INFO', 'message': 'login user=alice'}
```

### 前瞻/后顾断言

断言（lookaround）是零宽匹配：只检查条件是否成立，不消耗字符，也不会出现在匹配结果中。

| 语法 | 名称 | 含义 |
|------|------|------|
| `(?=EXP)` | 正向前瞻 | 当前位置右侧必须能匹配 `EXP` |
| `(?!EXP)` | 负向前瞻 | 当前位置右侧不能匹配 `EXP` |
| `(?<=EXP)` | 正向后顾 | 当前位置左侧必须能匹配 `EXP` |
| `(?<!EXP)` | 负向后顾 | 当前位置左侧不能匹配 `EXP` |

```python
import re

text = "price: 100 USD, 200 CNY, 300 EUR"

re.findall(r"\d+(?= CNY)", text)            # ['200']      正向前瞻：只取后面紧跟 CNY 的数字
re.findall(r"cat(?!s)", "cat cats")         # ['cat']      负向前瞻：排除后面紧跟 s 的 cat

re.findall(r"(?<=\$)\d+", "$100 200")       # ['100']  正向后顾：只取 $ 后面的数字
re.findall(r"(?<!\$)\b\d+\b", "$100 200")   # ['200']  负向后顾：排除 $ 后面的数字
re.findall(r"(?<!\d)\d{3}(?!\d)", "123 4567 890")  # ['123', '890']  前后都不是数字的三位数
```

!!! info
    - 后顾断言 `(?<=...)` / `(?<!...)` 只支持**定长**模式（如 `(?<=\$)`、`(?<=\d{2})`），不能使用 `+`、`*`、`?` 等不定长量词，否则会抛出 `re.error: look-behind requires fixed-width pattern`。
    - 断言是零宽的，不消耗字符
