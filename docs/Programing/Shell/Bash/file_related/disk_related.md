---
title: "磁盘、分区与文件系统命令"
---

#### lsblk - 查看块设备与分区

**l**i**s**t **bl**oc**k** devices，列出所有块设备（磁盘、分区、LVM、RAID、回环设备等）及其挂载点，只读操作。

```bash
lsblk [OPTIONS] [设备名]
```

Options

| 选项 | 说明 |
|------|------|
| `-f` | 同时显示文件系统类型、UUID、挂载点 |
| `-a` | 显示所有设备，包括空设备 |
| `-b` | 以字节为单位显示大小 |
| `-o <列>` | 自定义输出列，如 `NAME,SIZE,FSTYPE,MOUNTPOINT` |
| `-p` | 显示设备完整路径（如 `/dev/sda1`） |
| `-d` | 只显示磁盘本身，不显示分区 |
| `-J` | 以 JSON 格式输出 |

常用命令

```bash
lsblk                        # 树形查看所有块设备
lsblk -f                     # 查看文件系统类型、UUID、挂载点
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT  # 自定义输出列
lsblk -d                     # 只查看磁盘列表
lsblk /dev/sdb               # 只查看指定磁盘
```

#### blkid - 查看块设备属性

**bl**oc**k** device **ID**，查看块设备的 UUID、文件系统类型、卷标等信息，只读操作。

```bash
blkid [OPTIONS] [设备名]
```

Options

| 选项 | 说明 |
|------|------|
| `-s <标签>` | 只显示指定标签（如 `UUID`、`TYPE`、`LABEL`） |
| `-o <格式>` | 输出格式：`full`、`value`、`list`、`export` |
| `-L <标签>` | 根据卷标查找设备 |
| `-U <UUID>` | 根据 UUID 查找设备 |
| `-p` | 直接探测块设备，跳过缓存文件 |
| `-c <文件>` | 指定缓存文件，`/dev/null` 表示不使用缓存 |

常用命令

```bash
blkid                                    # 列出所有块设备的 UUID、类型
blkid /dev/sdb1                          # 查看指定分区属性
blkid -s UUID -o value /dev/sdb1         # 只输出 UUID 值（常用于写 fstab）
blkid -s TYPE -o value /dev/sdb1         # 只输出文件系统类型
blkid -L "DATA"                          # 根据卷标查找设备
sudo blkid -p /dev/sdb1                  # 直接探测设备，忽略缓存
```

> 新建分区、格式化后如果 `blkid` 结果没有更新，可执行 `sudo blkid -p <设备>` 或 `sudo partprobe` 刷新。

#### fdisk - 磁盘分区管理

查看磁盘分区表并对磁盘进行分区操作，**修改分区表有数据丢失风险，操作前请备份**。

```bash
fdisk [OPTIONS] <磁盘>
```

Options

| 选项 | 说明 |
|------|------|
| `-l` | 列出所有磁盘及其分区表（只读） |
| `-l <磁盘>` | 列出指定磁盘的分区表 |
| `-p` | 列出分区表，可配合 `-l` |
| `-t <类型>` | 指定分区表类型（`dos`、`gpt` 等） |
| `-u` | 以扇区为单位显示 |
| `-s <分区>` | 以块为单位显示指定分区大小（旧参数） |

常用命令

```bash
sudo fdisk -l                            # 列出所有磁盘和分区
sudo fdisk -l /dev/sdb                   # 查看指定磁盘分区表
sudo fdisk /dev/sdb                      # 进入交互模式对磁盘分区
```

交互模式常用按键

| 按键 | 说明 |
|------|------|
| `m` | 显示帮助 |
| `p` | 打印分区表 |
| `n` | 新建分区 |
| `d` | 删除分区 |
| `t` | 修改分区类型 |
| `w` | 保存并退出 |
| `q` | 不保存退出 |

#### mkfs - 创建文件系统（格式化）

**mk**e **f**ile**s**ystem，即格式化分区、创建文件系统，**会清空分区原有数据，操作前请确认设备名并备份**。

```bash
mkfs [OPTIONS] <设备>
mkfs.<类型> [OPTIONS] <设备>     # 指定文件系统类型，最常用
```

常用文件系统类型

| 命令 | 文件系统 | 说明 |
|------|----------|------|
| `mkfs.ext4` | ext4 | Linux 默认常见文件系统，兼容性好 |
| `mkfs.xfs` | XFS | RHEL/CentOS 默认，大文件性能好，不支持缩小 |
| `mkfs.btrfs` | Btrfs | 支持快照、子卷、压缩 |
| `mkfs.vfat` / `mkfs.fat` | FAT32/exFAT | 用于 U 盘、EFI 分区等跨平台场景 |
| `mkfs.ntfs` | NTFS | Windows 文件系统（需安装 `ntfs-3g`） |
| `mkswap` | Swap | 创建交换分区/文件 |

Options（不同文件系统支持程度不同）

| 选项 | 说明 |
|------|------|
| `-t <类型>` | 指定文件系统类型，如 `mkfs -t ext4 /dev/sdb1` |
| `-L <卷标>` | 设置卷标（ext 系列、xfs、vfat 常用） |
| `-F` / `-f` | 强制格式化（xfs 用 `-f`，ext 系列用 `-F`） |
| `-m <百分比>` | ext 系列保留给 root 的空间百分比，默认 5 |
| `-c` | 格式化前检查坏块（ext 系列） |
| `-q` | 安静模式，不输出详细信息 |

常用命令

```bash
# 格式化前确认设备及挂载状态（必须确认设备名正确）
lsblk -f
mount | grep sdb1

# 卸载已挂载的分区
sudo umount /dev/sdb1

# 创建 ext4 文件系统并设置卷标
sudo mkfs.ext4 -L data /dev/sdb1

# mkfs -t 等价写法
sudo mkfs -t ext4 /dev/sdb1

# 创建 XFS 文件系统（强制覆盖已有文件系统）
sudo mkfs.xfs -f -L data /dev/sdb1

# 创建 FAT32 文件系统（U 盘常用）
sudo mkfs.vfat -F 32 -n DATA /dev/sdb1

# 格式化后查看 UUID 与类型（用于 fstab）
sudo blkid /dev/sdb1

# 创建 swap 分区/文件
sudo mkswap /dev/sdb2
sudo mkswap /swapfile

# 挂载新文件系统
sudo mkdir -p /mnt/data
sudo mount /dev/sdb1 /mnt/data
```

> 注意：`mkfs` 直接作用于设备，不包含分区操作；先使用 `fdisk` 分区，再用 `mkfs` 格式化，最后 `mount` 挂载。

```bash
# 查看磁盘及分区（常用排查组合）
lsblk -f
sudo fdisk -l
sudo blkid
df -h
```
