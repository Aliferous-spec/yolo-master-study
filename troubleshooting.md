# 🔧 Troubleshooting：YOLO-Master 踩坑实录

> 记录在 Windows 11 + Python 3.9.7 环境下，搭 Streamlit YOLO 目标检测应用时遇到的所有报错和解决方案。每个问题都是真实遇到的，附排查思路。

---

## 问题 1：pip 安装报 WinError 10013（网络权限问题）

### 现象

```text
pip install streamlit
# WARNING: Retrying... after connection broken by
# NewConnectionError: [WinError 10013]
# 以一种访问权限不允许的方式做了一个访问套接字的尝试。
```

反复重试都失败，pip 官方源完全连不上。

### 排查过程

1. 先以为是梯子没开，ping pypi.org 能通但 pip 就是走不通 — 说明不是 DNS 问题
2. `pip config list` 发现没有任何代理配置，说明是直连被墙或者运营商 QoS
3. WinError 10013 本质是 Windows 防火墙/杀软拦截了 Python 进程的 socket 连接

### 解决

换阿里云镜像，一次过：

```bash
pip install streamlit -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

> ⚠️ 试过清华源 `pypi.tuna.tsinghua.edu.cn`，但它在 Python 3.9 上找不到 streamlit 的 wheel，不知道是镜像同步滞后还是只保留了新版本的包。

---

## 问题 2：清华镜像找不到 Streamlit（Python 3.9 版本墙）

### 现象

```text
pip install streamlit -i https://pypi.tuna.tsinghua.edu.cn/simple/
# ERROR: Could not find a version that satisfies the requirement streamlit
```

### 排查

切到阿里云镜像就好了，说明是清华源没同步老版本的包。这也算是一个教训：**多备几个镜像源，别死磕一个**。

常用国内镜像：

| 镜像 | URL | 备注 |
|---|---|---|
| 阿里云 | `https://mirrors.aliyun.com/pypi/simple/` | ✅ 推荐，Python 3.9 兼容好 |
| 清华 | `https://pypi.tuna.tsinghua.edu.cn/simple/` | ❌ 本文环境翻车 |
| 中科大 | `https://pypi.mirrors.ustc.edu.cn/simple/` | 备选 |
| 豆瓣 | `https://pypi.douban.com/simple/` | 备选 |

---

## 问题 3：Streamlit 1.12 + Altair 6.0 版本冲突

### 现象

```text
$ streamlit run app.py
# ModuleNotFoundError: No module named 'altair.vegalite.v4'
```

Streamlit 启动了，但刚进主页就崩。

### 排查

```text
$ pip list | grep altair
altair  6.0.0

$ pip list | grep streamlit
streamlit  1.12.0
```

Altair 6.0 是最新版，但 Streamlit 1.12 内部调的是 `altair.vegalite.v4.api.Chart`——这个模块在 Altair 5.0 之后被移除了。pip 装依赖时没有做版本冲突检测，直接把最新的 Altair 装上去了。

### 解决

降级 Altair 到 4.x：

```bash
pip install "altair>=4.0,<5.0" -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

装完验证：

```python
>>> from altair.vegalite.v4.api import Chart  # 不报错，搞定
```

> 📝 **根本原因**：Python 3.9 只能装 Streamlit ≤ 1.12，而这个版本的 `requirements` 没有锁死 Altair 上限。更彻底的方案是升级 Python 到 3.10+，就可以用 Streamlit 1.40+，没有这个问题。

---

## 问题 4：Streamlit 首次启动卡在 Email 提示

### 现象

```text
$ streamlit run app.py

  Welcome to Streamlit!

  If you're one of our development partners or you're interested in getting
  personal technical support or Streamlit updates, please enter your
  email address below. Otherwise, you may leave the field blank.

  Email:
```

程序卡在这不动了，`--server.headless true` 也没用。

### 解决

手动创建 credentials 文件跳过：

```bash
mkdir -p ~/.streamlit
echo '[general]' > ~/.streamlit/credentials.toml
echo 'email = ""' >> ~/.streamlit/credentials.toml
```

之后启动就不会再问了。

---

## 问题 5：`ModuleNotFoundError: No module named 'torch'`

### 现象

```text
>>> from ultralytics import YOLO
# ModuleNotFoundError: No module named 'torch'
```

### 原因

之前以为 `pip install ultralytics` 会自动把 torch 装上，但实际上 ultralytics 的 `requirements.txt` 写的是 `torch>=1.8.0`——pip 在 Python 3.9 上没有匹配到合适的 torch wheel 就跳过了，也没有报错（因为 ultralytics 判定已有 torch 的可选替代）。

### 解决

手动装：

```bash
pip install torch torchvision -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

下载 241MB，吃了个饭回来就好了。注意检查 `torch.cuda.is_available()`，如果没有 NVIDIA 显卡走 CPU 推理也可以，YOLO11n 单张图不到 100ms，够用。

---

## 问题 6：`urllib.error.HTTPError: HTTP Error 308: Permanent Redirect`

### 现象

```python
import urllib.request
url = "https://ultralytics.com/images/bus.jpg"
urllib.request.urlretrieve(url, "test.jpg")
# HTTPError: HTTP Error 308: Permanent Redirect
```

### 原因

`urllib.request.urlretrieve` 不会自动跟随 308 重定向（它只处理 301/302）。ultralytics 官网把 HTTP 请求 308 到了 HTTPS。

### 解决

用 `requests` 库代替：

```python
import requests
resp = requests.get(url, allow_redirects=True, timeout=30)
with open("test.jpg", "wb") as f:
    f.write(resp.content)
```

或者直接用 `wget` / `curl` 命令行下载。

---

## 问题 7：`AttributeError: module 'streamlit' has no attribute 'divider'`

### 现象

```text
$ streamlit run app.py
# File "app.py", line 20, in <module>
#     st.divider()
# AttributeError: module 'streamlit' has no attribute 'divider'
```

### 原因

`st.divider()` 是 Streamlit 1.30 才加的新 API。1.12 里没有这个函数。

### 解决

兼容替换：

```python
# st.divider()               # ❌ Streamlit < 1.30
st.markdown("---")           # ✅ 效果一样，全版本通用
```

同理，以下 API 也需要降级：

| 新版 API（≥1.30） | 旧版兼容写法 |
|---|---|
| `st.divider()` | `st.markdown("---")` |
| `@st.cache_resource` | `@st.experimental_singleton` |
| `st.image(img, use_container_width=True)` | `st.image(img, use_column_width=True)` |
| `@st.cache_data` | `@st.experimental_memo` |

---

## 问题 8：`use_container_width` vs `use_column_width`

### 现象

```text
TypeError: image() got an unexpected keyword argument 'use_container_width'
```

### 原因

Streamlit 1.31 把 `use_column_width` 改名叫 `use_container_width` 了。1.12 只认旧的参数名。

### 解决

全局替换：`use_container_width` → `use_column_width`。

---

## 问题 9：YOLO 模型权重下载极慢（几十 KB/s）

### 现象

```text
Downloading yolo11n.pt to 'yolo11n.pt':
0%|          | 8.0KB/5.4MB 8.3KB/s
```

5MB 的权重文件预测要下几分钟，中间还会断连。

### 原因

ultralytics 默认从 GitHub Releases 下载权重（`https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt`），国内 GitHub 没加速的话就这速度。

### 解决

两个办法：

**方法 1：开代理后运行**

```bash
set HTTPS_PROXY=http://127.0.0.1:7890
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

**方法 2：手动下载 + 本地加载**

浏览器打开 [ultralytics assets](https://github.com/ultralytics/assets/releases/)，下载 `yolo11n.pt` 放到项目根目录。代码不变，`YOLO('yolo11n.pt')` 会优先检测本地文件。

---

## 问题 10：PyTorch 警告 `torch.classes.__path__._path`

### 现象

```text
Examining the path of torch.classes raised:
Tried to instantiate class '__path__._path', but it does not exist!
```

### 影响

**无实际影响**，检测正常运行。这是一个已知的 PyTorch 2.x 内部路径检查警告，社区讨论很多但官方还没修。暂时忽略就好。

---

## 问题 11：Streamlit 说"有新版本可用"，但 pip 说已是最新

### 现象

```text
$ streamlit run app.py
  A new version of Streamlit is available.
  $ pip install streamlit --upgrade

$ pip install --upgrade streamlit
Requirement already satisfied: streamlit (1.12.0)
```

### 原因

Python 3.9 最高只支持 Streamlit 1.12.0。1.13+ 要求 Python ≥ 3.10。pip 做了正确的版本解析，Streamlit 自身的更新检测只看最新版号、不看平台兼容性，所以提示不一致。

### 总结：Python 3.9 在这个项目里的天花板

| 库 | 最高版本 | 备注 |
|---|---|---|
| Streamlit | 1.12.0 | 1.13+ 需要 Python 3.10 |
| Altair（配合 Streamlit） | 4.2.2 | 5.0+ 与 Streamlit 1.12 不兼容 |
| PyTorch | 2.8.0 | 正常 |
| ultralytics | 8.4.81 | 正常 |

如果要做更复杂的前端交互，建议升级 Python 到 3.10+。

---

## 环境快照

写下这篇文章时的实际环境：

```
OS:       Windows 11 Home China 24H2
Python:   3.9.7
pip:      21.2.3
streamlit:    1.12.0
altair:       4.2.2
ultralytics:  8.4.81
torch:        2.8.0 (CPU)
opencv-python: 4.13.0.92
pillow:       11.3.0
```

---

## 踩坑感悟

1. **Python 版本是隐藏的天花板** — 3.9 已经 5 年了，很多新库已经 drop 支持。做新项目尽量 3.10 起步。
2. **国内镜像源要备 2 个以上** — 阿里云救我很多次，但清华源在 3.9 上翻车是我没想到的。
3. **看报错要看完整 traceback** — 比如 Altair 那个问题，报错信息直接告诉你了 "no module altair.vegalite.v4"，不要跳过。
4. **pip 的依赖解析并不完美** — 它不会主动降级冲突的包（如 Altair 6.0 破坏 Streamlit 1.12），出问题时 `pip list` 逐项排查。
5. **Windows 下的网络问题是常态** — 代理、镜像、手动下载三板斧要熟练。

---

> 📅 2026-07-13 · 刘欣然 · 犀牛鸟 YOLO-Master 学习记录
