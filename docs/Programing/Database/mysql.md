---
title: MySQL
---
MySQL 是开源的关系型数据库管理系统（RDBMS），通常用 Docker 部署，配合 `mysql` 客户端与 `mysqldump` 完成连接、日常操作和数据迁移。

### 启动容器

```bash
# --name 容器名；-p 端口映射；-v 数据卷持久化；-d 后台运行
docker run --name ai_grader_mysql \
  -e MYSQL_ROOT_PASSWORD=password \
  -e MYSQL_DATABASE=database_name \
  -p 3306:3306 \
  -v mysql_data:/var/lib/mysql \
  -d mysql:8.0.36
```

- `MYSQL_ROOT_PASSWORD` root密码，ORM操作时由于按@拼接，故不建议使用@作为密码内容

> **Public Key Retrieval is not allowed**：DBeaver中连接mysql时若出现该报错，应在数据库驱动的连接属性中，将 `allowPublicKeyRetrieval` 改为 `true`。

### 服务器操作

#### 进入容器

- `docker exec -it <CONTAINER> env LANG=C.UTF-8 bash` 以 UTF-8 语言环境进入容器，可正常输入中文
- `export LANG=C.UTF-8` 已进入容器后，手动将语言环境设置为 UTF-8

#### 连接服务器

基本语法 `mysql -u{user_name} -p{password}`。

注意空格的差异：`-u` 与用户名之间**可有可无**空格（`-u root` 等价于 `-uroot`），而 `-p` 与密码之间**不能有空格**。

```bash
mysql -u root -p
```

- `-u`：指定用户名，`-u root` / `-uroot` 均可
- `-p`：指定密码。只写 `-p` 时交互式提示输入（推荐，避免密码写入 shell 历史）；若要直接跟密码则必须紧贴，如 `-p123456`，写成 `-p 123456` 会把 `123456` 当成数据库名
- 执行后提示 `Enter password:`，输入正确密码即进入 `mysql>` 交互界面

### 数据库与表操作

#### 数据库操作

```sql
-- 显示服务器中所有可用的数据库
SHOW DATABASES;

-- 选择数据库，之后的所有操作都在该数据库下进行
USE database_name;

-- 创建数据库
CREATE DATABASE database_name;
-- 删除
DROP DATABASE database_name;
```

#### 数据表操作

```sql
-- 显示当前数据库中所有的数据表
SHOW TABLES;
```

```sql
-- 查看指定数据表的结构（列名、数据类型、约束等）
DESC table_name;
DESCRIBE table_name;
```

#### 新增列

```sql
ALTER TABLE table_name ADD COLUMN column_name 数据类型 [约束];
```

- 示例：在 `students` 表中新增 `email` 列

```sql
ALTER TABLE students ADD COLUMN email VARCHAR(100);
```

- 指定新增位置：`AFTER` 表示在某一列之后新增，`FIRST` 表示在第一列新增

```sql
-- 在指定列之后新增
ALTER TABLE 表名 ADD COLUMN 新列名 数据类型 AFTER 已有列名;

-- 在第一列新增
ALTER TABLE 表名 ADD COLUMN 新列名 数据类型 FIRST;
```

#### 增删改查

元组操作

=== "Insert (into)"
    `INSERT` 和 `INSERT INTO` 在功能上是完全一样的。
    ```sql
    INSERT INTO <table_name> (<column1>[, <column.> ...]) VALUES (<value1>[, <value.> ...]);
    ```

=== "Update"
    ```sql
    UPDATE <table_name> SET <column1> = <value1>[, <column.> = <value.> ...] WHERE <condition>;
    ```

=== "Delete"
    ```sql
    DELETE FROM <table_name> WHERE <condition>;
    ```

=== "Select"
    ```sql
    SELECT <column1>[, <column.> ...] FROM <table_name> WHERE <condition>;
    ```

### 数据迁移

#### 数据导出

- `mysqldump` 输出为sql脚本文件，将其输入可直接执行

```bash
docker exec -i CONTAINER mysqldump -uroot -p{password} --all-databases > backup.sql
```

- `CONTAINER`：容器名或容器 ID
- `-i`：保持标准输入打开，配合 `>` 重定向保存导出结果
- `mysqldump -u{user_name} -p{password}`：导出数据库，账号名、密码与 `-u`、`-p` 之间均无空格
- `--all-databases`：导出所有数据库
- `> backup.sql`：将导出结果保存为宿主机中的文件

#### 数据导入

```bash
docker exec -i CONTAINER mysql -uroot -p{password} < backup.sql
```

- `-i`：保持标准输入打开，配合 `<` 将宿主机文件灌入容器
- `mysql -u{user_name} -p{password}`：导入数据库，账号名、密码与 `-u`、`-p` 之间均无空格
- `< backup.sql`：将宿主机文件作为输入信息

-- `--no-data`

mysql < backup.sql如果出现失败，可能是存在历史数据表，且未执行到drop就被引用，最终导致错误，应删除数据库后，再重建数据库，最后重新导入
