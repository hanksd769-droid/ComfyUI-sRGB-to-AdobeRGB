import os
import io
import numpy as np
import torch
from PIL import Image, ImageCms
import folder_paths


class sRGBToAdobeRGB:
    """
    将 ComfyUI 输出的 sRGB 图片转换为 Adobe RGB (1998) 色彩空间。
    使用 ICC 配置文件进行精确的色彩空间转换。
    """
    
    def __init__(self):
        # 获取 ICC 配置文件路径
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.icc_dir = os.path.join(self.node_dir, "icc_profiles")
        
        self.srgb_icc_path = os.path.join(self.icc_dir, "sRGB.icc")
        self.adobe_rgb_icc_path = os.path.join(self.icc_dir, "AdobeRGB1998.icc")
        
        # 检查 ICC 文件是否存在
        self._check_icc_files()
        
        # 预加载 ICC 配置文件
        self.srgb_profile = ImageCms.getOpenProfile(self.srgb_icc_path)
        self.adobe_rgb_profile = ImageCms.getOpenProfile(self.adobe_rgb_icc_path)
        
        # 预构建转换变换（提高性能）
        self.transform = ImageCms.buildTransform(
            self.srgb_profile,
            self.adobe_rgb_profile,
            "RGB",
            "RGB",
            renderingIntent=ImageCms.INTENT_RELATIVE_COLORIMETRIC,
            flags=ImageCms.Flags.BLACKPOINTCOMPENSATION
        )
    
    def _check_icc_files(self):
        """检查 ICC 配置文件是否存在，不存在则报错提示"""
        missing = []
        if not os.path.exists(self.srgb_icc_path):
            missing.append("sRGB.icc")
        if not os.path.exists(self.adobe_rgb_icc_path):
            missing.append("AdobeRGB1998.icc")
        
        if missing:
            raise FileNotFoundError(
                f"缺少 ICC 配置文件: {', '.join(missing)}\n"
                f"请将 ICC 文件放到: {self.icc_dir}\n"
                f"sRGB.icc 下载: https://www.color.org/srgbprofiles.xalter\n"
                f"AdobeRGB1998.icc 下载: http://download.adobe.com/pub/adobe/iccprofiles/win/AdobeICCProfilesCS4Win_end-user.zip"
            )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "rendering_intent": (["perceptual", "relative_colorimetric", "saturation", "absolute_colorimetric"], {
                    "default": "relative_colorimetric"
                }),
                "black_point_compensation": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "convert_to_adobe_rgb"
    CATEGORY = "image/color"
    OUTPUT_NODE = False

    def convert_to_adobe_rgb(self, image, rendering_intent, black_point_compensation):
        """
        将输入的 sRGB 图片转换为 Adobe RGB。
        
        Args:
            image: ComfyUI IMAGE 张量 (B, H, W, C) float32 [0,1]
            rendering_intent: 渲染意图
            black_point_compensation: 是否启用黑场补偿
        
        Returns:
            转换后的 IMAGE 张量
        """
        # 渲染意图映射
        intent_map = {
            "perceptual": ImageCms.INTENT_PERCEPTUAL,
            "relative_colorimetric": ImageCms.INTENT_RELATIVE_COLORIMETRIC,
            "saturation": ImageCms.INTENT_SATURATION,
            "absolute_colorimetric": ImageCms.INTENT_ABSOLUTE_COLORIMETRIC
        }
        
        # 如果渲染意图或黑场补偿设置与预构建的不同，重新构建变换
        intent = intent_map[rendering_intent]
        flags = ImageCms.Flags.BLACKPOINTCOMPENSATION if black_point_compensation else 0
        
        if intent != ImageCms.INTENT_RELATIVE_COLORIMETRIC or not black_point_compensation:
            transform = ImageCms.buildTransform(
                self.srgb_profile,
                self.adobe_rgb_profile,
                "RGB",
                "RGB",
                renderingIntent=intent,
                flags=flags
            )
        else:
            transform = self.transform
        
        # 处理 batch 维度
        batch_size = image.shape[0]
        converted_images = []
        
        for i in range(batch_size):
            # 1. ComfyUI tensor -> numpy (H, W, C) float32 [0,1]
            img_tensor = image[i]  # (H, W, C)
            img_np = img_tensor.cpu().numpy()
            
            # 2. numpy -> PIL Image (0-255 uint8)
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np, mode='RGB')
            
            # 3. 嵌入 sRGB ICC 配置文件（确保源色彩空间正确）
            # 如果图片已经有 ICC 配置，保留它；否则嵌入 sRGB
            if 'icc_profile' not in pil_img.info:
                pil_img = ImageCms.profileToProfile(
                    pil_img,
                    self.srgb_profile,
                    self.srgb_profile,
                    outputMode='RGB'
                )
            
            # 4. 执行色彩空间转换: sRGB -> Adobe RGB
            converted_pil = ImageCms.applyTransform(pil_img, transform)
            
            # 5. 嵌入 Adobe RGB ICC 配置文件
            converted_pil.info['icc_profile'] = self.adobe_rgb_profile.tobytes()
            
            # 6. PIL -> numpy -> tensor
            converted_np = np.array(converted_pil).astype(np.float32) / 255.0
            
            # 7. 转回 torch tensor
            converted_tensor = torch.from_numpy(converted_np).float()
            converted_images.append(converted_tensor)
        
        # 8. 合并 batch 维度
        output = torch.stack(converted_images, dim=0)
        
        return (output,)


class SaveImageAdobeRGB:
    """
    保存图片并嵌入 Adobe RGB ICC 配置文件。
    可直接在 ComfyUI 的 Save Image 节点后使用，或独立使用。
    """
    
    def __init__(self):
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.icc_dir = os.path.join(self.node_dir, "icc_profiles")
        self.adobe_rgb_icc_path = os.path.join(self.icc_dir, "AdobeRGB1998.icc")
        
        if not os.path.exists(self.adobe_rgb_icc_path):
            raise FileNotFoundError(f"缺少 AdobeRGB1998.icc，请放到 {self.icc_dir}")
        
        self.adobe_rgb_profile = ImageCms.getOpenProfile(self.adobe_rgb_icc_path)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "AdobeRGB"}),
                "format": (["PNG", "TIFF", "JPEG"], {"default": "PNG"}),
                "quality": ("INT", {"default": 95, "min": 1, "max": 100, "step": 1}),
            },
            "optional": {
                "icc_profile": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save_adobe_rgb"
    OUTPUT_NODE = True
    CATEGORY = "image/color"

    def save_adobe_rgb(self, images, filename_prefix, format, quality, icc_profile=True):
        """保存图片并嵌入 Adobe RGB ICC 配置文件"""
        
        # 获取输出目录
        output_dir = folder_paths.get_output_directory()
        
        # 处理 batch
        for i, img_tensor in enumerate(images):
            # tensor -> numpy -> PIL
            img_np = img_tensor.cpu().numpy()
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np, mode='RGB')
            
            # 准备保存参数
            save_kwargs = {}
            if icc_profile:
                save_kwargs['icc_profile'] = self.adobe_rgb_profile.tobytes()
            
            if format == "JPEG":
                save_kwargs['quality'] = quality
                save_kwargs['optimize'] = True
            
            # 生成文件名
            filename = f"{filename_prefix}_{i:05d}.{format.lower()}"
            filepath = os.path.join(output_dir, filename)
            
            # 保存
            pil_img.save(filepath, format=format, **save_kwargs)
            print(f"[SaveImageAdobeRGB] 已保存: {filepath} (Adobe RGB)")
        
        return {}


# 节点注册
NODE_CLASS_MAPPINGS = {
    "sRGBToAdobeRGB": sRGBToAdobeRGB,
    "SaveImageAdobeRGB": SaveImageAdobeRGB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "sRGBToAdobeRGB": "sRGB → Adobe RGB 转换",
    "SaveImageAdobeRGB": "保存 Adobe RGB 图片",
}