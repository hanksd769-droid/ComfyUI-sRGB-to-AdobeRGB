# ComfyUI-sRGB-to-AdobeRGB

ComfyUI 自定义节点包，用于 **sRGB ↔ Adobe RGB (1998)** 色彩空间转换，支持从 URL 下载图片并自动检测 ICC 配置文件。

## 功能

- **自动检测 ICC**：下载图片后自动识别是 sRGB 还是 Adobe RGB
- **自动转换**：检测到 Adobe RGB 时自动转换为 sRGB，sRGB 或无 ICC 时原样输出
- **手动转换**：独立的 sRGB→Adobe RGB 和 Adobe RGB→sRGB 节点
- **ICC 嵌入保存**：保存图片时嵌入 Adobe RGB ICC 配置文件
- **API 兼容**：支持作为 RunHub / API 输入节点

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hanksd769-droid/ComfyUI-sRGB-to-AdobeRGB.git
cd ComfyUI-sRGB-to-AdobeRGB
```

### 放置 ICC 配置文件

在 `ComfyUI-sRGB-to-AdobeRGB/icc_profiles/` 目录中放入：

| 文件 | 说明 |
|------|------|
| `sRGB.icc` 或 `sRGB Color Space Profile.icm` | sRGB 配置文件 |
| `AdobeRGB1998.icc` | Adobe RGB (1998) 配置文件 |

> Windows 用户可从 `C:\Windows\System32\spool\drivers\color\` 复制 `sRGB Color Space Profile.icm`

### 重启 ComfyUI

```bash
# 重启后搜索 "ICC" 即可找到所有节点
```

## 节点列表

### 1. Load and Convert Image (URL) ⭐ 推荐

**一体化节点**：输入 URL → 下载 → 检测 ICC → 自动转换 → 输出图片

| 参数 | 类型 | 说明 |
|------|------|------|
| `url` | STRING | 图片 URL（http:// 或 https://） |
| `force_color_space` | 选项 | `auto` / `sRGB` / `Adobe RGB`，强制指定色彩空间 |

| 输出 | 类型 | 说明 |
|------|------|------|
| `image` | IMAGE | 处理后的图片（确定有效） |
| `detected_space` | STRING | 检测到的色彩空间 |
| `was_converted` | BOOLEAN | 是否执行了转换 |

**逻辑**：
- 检测到 **Adobe RGB** → 自动转换为 **sRGB**
- 检测到 **sRGB** → 原样输出
- **无 ICC** → 原样输出（不做任何色彩管理）
- `force_color_space = "Adobe RGB"` → 强制转换

**工作流**：
```
[Load and Convert Image (URL)] → [Save Image]
        url: https://xxx.jpg
```

### 2. Load Image from URL with ICC

下载图片并检测 ICC，输出详细的 `profile_json`（兼容 Read Image Color Profile 插件格式）。

| 输出 | 说明 |
|------|------|
| `image` | 图片 tensor |
| `mask` | 遮罩 |
| `image_path` | 本地保存路径 |
| `profile_json` | ICC 信息 JSON |
| `color_space` | 色彩空间名称 |
| `has_icc` | 是否有 ICC |
| `icc_size` | ICC 字节大小 |

### 3. sRGB to Adobe RGB

手动将 sRGB 图片转换为 Adobe RGB。

### 4. Adobe RGB to sRGB

手动将 Adobe RGB 图片转换为 sRGB。

### 5. Save Adobe RGB Image

保存图片并嵌入 Adobe RGB ICC 配置文件。

## ICC 检测逻辑

三层检测机制：

1. **Pillow 解析**：`ImageCms.getOpenProfile()` 读取 `profile_description`
2. **字节模式匹配**：`latin-1` 解码后搜索 `"adobe rgb"` / `"srgb"` 关键字
3. **大小推断**：ICC 数据 > 500 字节 → 推断为 **Adobe RGB**，否则 **sRGB**

## 工作流示例

### 方案 A：URL 图片自动处理（最简）

```
[Load and Convert Image (URL)]
    url: https://example.com/model.jpg
    force_color_space: auto
            ↓
    [Save Image]
```

### 方案 B：配合 Read Image Color Profile 插件

```
[Load Image from URL with ICC]
    url: https://example.com/model.jpg
            ↓
    ├── image ────────→ [Read Image Color Profile] → profile_json
    └── image_path ───→ [ICC Profile Converter] image_path (备用)
                            ↑
                    profile_json ─────┘
                            ↓
                    [Save Image]
```

### 方案 C：手动转换

```
[Load Image] → [sRGB to Adobe RGB] → [Save Adobe RGB Image]
```

## API 发布

`Load and Convert Image (URL)` 的 `url` 参数可作为 **RunHub API 输入节点**：

```
模特url
  [LoadAndConvertImage] url
```

> 确保 `OUTPUT_NODE = False` 才能添加为 API 输入。

## 常见问题

### Q: 检测不到 ICC，但图片确实是 Adobe RGB

A: 设置 `force_color_space = "Adobe RGB"` 强制转换。

### Q: 转换后颜色看起来没有变化？

A: 在 sRGB 显示器上，Adobe RGB → sRGB 的转换可能看起来变化不大。转换的目的是让图片在标准设备上正确显示，并保留准确的色彩信息。

### Q: 节点报错 `tobytes` 或 `INTENT_PERCEPTUAL` 不存在？

A: 本节点包已兼容 Pillow 8.x ~ 11.x，使用 `_get_profile_bytes()` 和 `_get_intent()` 等兼容层处理版本差异。

## 文件结构

```
ComfyUI-sRGB-to-AdobeRGB/
├── __init__.py
├── nodes.py              # 所有节点代码
├── requirements.txt      # 依赖
├── README.md             # 本文件
└── icc_profiles/
    ├── sRGB.icc          # sRGB ICC 配置文件
    └── AdobeRGB1998.icc  # Adobe RGB ICC 配置文件
```

## 依赖

- Pillow >= 8.0.0
- numpy
- torch

## License

MIT
