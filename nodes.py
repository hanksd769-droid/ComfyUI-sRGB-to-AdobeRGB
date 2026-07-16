import os
import io
import json
import hashlib
import urllib.request
import urllib.parse
import numpy as np
import torch
from PIL import Image, ImageCms
import folder_paths


# ============================================================
# Pillow Compatibility Helpers
# ============================================================

def get_intent(name):
    """Safe intent getter for Pillow 8.x ~ 11.x"""
    if hasattr(ImageCms, 'Intent'):
        m = {
            'perceptual': ImageCms.Intent.PERCEPTUAL,
            'relative_colorimetric': ImageCms.Intent.RELATIVE_COLORIMETRIC,
            'saturation': ImageCms.Intent.SATURATION,
            'absolute_colorimetric': ImageCms.Intent.ABSOLUTE_COLORIMETRIC,
        }
        return m.get(name, ImageCms.Intent.RELATIVE_COLORIMETRIC)
    m = {'perceptual': 0, 'relative_colorimetric': 1, 'saturation': 2, 'absolute_colorimetric': 3}
    return m.get(name, 1)


def get_flags(bpc=True):
    """Get flags value, compatible with Pillow 8.x ~ 11.x"""
    flags = 0
    if bpc:
        if hasattr(ImageCms, 'Flags'):
            flags |= ImageCms.Flags.BLACKPOINTCOMPENSATION
        else:
            flags |= 0x0200
    return flags


def get_profile_bytes(profile):
    """Get ICC profile bytes. Handles ImageCmsProfile and core.CmsProfile."""
    if hasattr(profile, 'tobytes'):
        return profile.tobytes()
    wrapped = ImageCms.ImageCmsProfile(profile)
    return wrapped.tobytes()


def unwrap(profile):
    """Get underlying CmsProfile for buildTransform compatibility."""
    if hasattr(profile, 'profile'):
        return profile.profile
    return profile


def tensor_to_pil(img_tensor):
    """ComfyUI IMAGE tensor -> PIL Image"""
    img_np = img_tensor.cpu().numpy()
    img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(img_np, mode='RGB')


def pil_to_tensor(pil_img):
    """PIL Image -> ComfyUI IMAGE tensor"""
    img_np = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).float()


def find_icc(icc_dir, name):
    """Find ICC file with flexible naming."""
    if not os.path.exists(icc_dir):
        return None
    exts = ['.icc', '.icm']
    name_lower = name.lower()
    files = os.listdir(icc_dir)
    for ext in exts:
        for prefix in [name, name.capitalize()]:
            path = os.path.join(icc_dir, prefix + ext)
            if os.path.exists(path):
                return path
    for f in files:
        f_lower = f.lower()
        if name_lower in f_lower and any(f_lower.endswith(ext) for ext in exts):
            return os.path.join(icc_dir, f)
    return None


# ============================================================
# Load Image from URL with ICC (Reference Implementation)
# ============================================================
class LoadImageFromURLWithICC:
    """
    Download image from URL, detect ICC, output profile_json.
    Detection logic: Pillow parse -> Byte pattern -> Size guess (>500 = Adobe RGB)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": ""}),
            },
            "optional": {
                "force_color_space": (["auto", "sRGB", "Adobe RGB"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING", "STRING", "BOOLEAN", "INT")
    RETURN_NAMES = ("image", "mask", "image_path", "profile_json", "color_space", "has_icc", "icc_size")
    FUNCTION = "load"
    CATEGORY = "ICC"
    OUTPUT_NODE = False

    def load(self, url, force_color_space="auto"):
        if not url.startswith("http://") and not url.startswith("https://"):
            raise ValueError("URL must start with http:// or https://")

        input_dir = folder_paths.get_input_directory()
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        parsed = urllib.parse.urlparse(url)
        ext = os.path.splitext(parsed.path)[1] or ".png"
        filename = f"url_{url_hash}{ext}"
        filepath = os.path.join(input_dir, filename)

        if not os.path.exists(filepath):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                with open(filepath, "wb") as f:
                    f.write(resp.read())

        img = Image.open(filepath)
        img = img.convert("RGB")
        img_np = np.array(img).astype(np.float32) / 255.0
        image = torch.from_numpy(img_np).unsqueeze(0)

        if img.mode == "RGBA":
            mask = np.array(img.split()[-1]).astype(np.float32) / 255.0
            mask = torch.from_numpy(mask).unsqueeze(0)
        else:
            mask = torch.zeros((1, img_np.shape[0], img_np.shape[1]), dtype=torch.float32)

        # Detect ICC using same logic as reference implementation
        color_space, has_icc, icc_size = self._detect_color_space(filepath)

        if force_color_space != "auto":
            color_space = force_color_space
            has_icc = True

        profile_json = json.dumps({
            "container": img.format or "Unknown",
            "pillow_mode": img.mode,
            "icc_present": has_icc,
            "icc_profile_name": color_space if has_icc else None,
            "icc_summary": {
                "profile_description": color_space,
                "profile_size": icc_size,
            },
            "profile_class": "mntr",
            "pcs": "RGB ",
        }, ensure_ascii=False, indent=2)

        return (image, mask, filepath, profile_json, color_space, has_icc, icc_size)

    def _detect_color_space(self, image_path):
        """Detect ICC: Pillow parse -> Byte pattern -> Size guess (>500 = Adobe RGB)"""
        try:
            with Image.open(image_path) as img:
                if 'icc_profile' not in img.info or not img.info['icc_profile']:
                    return "Unknown (No ICC)", False, 0

                icc_data = img.info['icc_profile']
                icc_size = len(icc_data)
                icc_name = None

                # Method 1: Pillow getOpenProfile
                try:
                    icc_profile = ImageCms.getOpenProfile(io.BytesIO(icc_data))
                    desc = ""
                    if hasattr(icc_profile, 'profile_description') and icc_profile.profile_description:
                        desc = icc_profile.profile_description
                    elif hasattr(icc_profile, 'product_name') and icc_profile.product_name:
                        desc = icc_profile.product_name

                    if desc:
                        d = desc.lower()
                        if 'adobe' in d and 'rgb' in d:
                            return "Adobe RGB", True, icc_size
                        if 'srgb' in d or 's rgb' in d:
                            return "sRGB", True, icc_size
                        icc_name = desc.strip()
                except Exception:
                    pass

                # Method 2: Byte pattern detection
                if not icc_name:
                    try:
                        s = icc_data.decode('latin-1', errors='ignore').lower()
                        adobe_patterns = ['adobe rgb (1998)', 'adobergb', 'adobe 1998']
                        for pattern in adobe_patterns:
                            if pattern in s:
                                return "Adobe RGB", True, icc_size
                        srgb_patterns = ['srgb', 'iec61966', 'hp srgb']
                        for pattern in srgb_patterns:
                            if pattern in s:
                                return "sRGB", True, icc_size
                        if 'prophoto' in s:
                            return "ProPhoto RGB", True, icc_size
                        if 'display p3' in s:
                            return "Display P3", True, icc_size
                    except Exception:
                        pass

                # Method 3: Size-based guess (>500 bytes = Adobe RGB)
                if icc_size > 500:
                    return "Adobe RGB (guess by size)", True, icc_size
                else:
                    return "sRGB (guess by size)", True, icc_size

        except Exception as e:
            return "Error: " + str(e), False, 0


# ============================================================
# Load and Convert Image (URL) - ALL-IN-ONE
# Uses same detection logic as LoadImageFromURLWithICC
# ============================================================
class LoadAndConvertImage:
    """
    All-in-one node:
    1. Download image from URL
    2. Detect ICC (same logic as LoadImageFromURLWithICC)
    3. If Adobe RGB detected -> convert to sRGB
    4. If sRGB detected -> output as-is
    5. force_color_space can override detection
    """

    def __init__(self):
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.icc_dir = os.path.join(self.node_dir, "icc_profiles")

        # Load sRGB profile
        srgb_path = find_icc(self.icc_dir, "srgb")
        if srgb_path:
            self.srgb_profile = ImageCms.getOpenProfile(srgb_path)
            print(f"[LoadAndConvertImage] Loaded sRGB ICC: {os.path.basename(srgb_path)}")
        else:
            self.srgb_profile = ImageCms.createProfile('sRGB')
            print("[LoadAndConvertImage] sRGB ICC not found, using Pillow built-in")

        # Load Adobe RGB profile
        adobe_path = find_icc(self.icc_dir, "adobergb1998")
        if not adobe_path:
            adobe_path = find_icc(self.icc_dir, "adobe")
        if not adobe_path:
            raise FileNotFoundError(f"AdobeRGB1998.icc not found in {self.icc_dir}")
        self.adobe_profile = ImageCms.getOpenProfile(adobe_path)
        print(f"[LoadAndConvertImage] Loaded Adobe RGB ICC: {os.path.basename(adobe_path)}")

        # Pre-build Adobe -> sRGB transform (perceptual for smooth conversion)
        self._transform = ImageCms.buildTransform(
            unwrap(self.adobe_profile),
            unwrap(self.srgb_profile),
            "RGB", "RGB",
            renderingIntent=get_intent('perceptual'),
            flags=get_flags(True)
        )

        # Cache ICC bytes
        self.srgb_icc_bytes = get_profile_bytes(self.srgb_profile)
        self.adobe_icc_bytes = get_profile_bytes(self.adobe_profile)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": ""}),
            },
            "optional": {
                "force_color_space": (["auto", "sRGB", "Adobe RGB"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "detected_space", "was_converted")
    FUNCTION = "convert"
    CATEGORY = "ICC"
    OUTPUT_NODE = False

    def convert(self, url, force_color_space="auto"):
        if not url.startswith("http://") and not url.startswith("https://"):
            raise ValueError("URL must start with http:// or https://")

        # 1. Download
        input_dir = folder_paths.get_input_directory()
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        parsed = urllib.parse.urlparse(url)
        ext = os.path.splitext(parsed.path)[1] or ".png"
        filename = f"url_{url_hash}{ext}"
        filepath = os.path.join(input_dir, filename)

        if not os.path.exists(filepath):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                with open(filepath, "wb") as f:
                    f.write(resp.read())

        # 2. Load image
        img = Image.open(filepath)
        img = img.convert("RGB")
        img_np = np.array(img).astype(np.float32) / 255.0
        image = torch.from_numpy(img_np).unsqueeze(0)

        # 3. Detect ICC using same logic as LoadImageFromURLWithICC
        color_space, has_icc, icc_size = self._detect_color_space(filepath)
        print(f"[LoadAndConvertImage] Detected: {color_space} | ICC size: {icc_size}")

        # Override if forced
        if force_color_space != "auto":
            color_space = force_color_space
            has_icc = True
            print(f"[LoadAndConvertImage] Forced to: {color_space}")

        # 4. No ICC detected -> output original image as-is (no color management)
        if not has_icc or "Unknown" in color_space:
            print(f"[LoadAndConvertImage] No ICC detected, output original image unchanged")
            return (image, color_space, False)

        # 5. sRGB detected -> output original image as-is
        if "sRGB" in color_space:
            print(f"[LoadAndConvertImage] sRGB detected, output original image unchanged")
            return (image, color_space, False)

        # 6. Adobe RGB detected -> convert to sRGB
        if "Adobe RGB" in color_space:
            converted = self._convert_adobe_to_srgb(image)
            print(f"[LoadAndConvertImage] Converted Adobe RGB -> sRGB")
            return (converted, color_space, True)

        # Fallback: unknown color space, output original
        print(f"[LoadAndConvertImage] Unknown color space ({color_space}), output original")
        return (image, color_space, False)

    def _detect_color_space(self, image_path):
        """Same detection logic as LoadImageFromURLWithICC"""
        try:
            with Image.open(image_path) as img:
                if 'icc_profile' not in img.info or not img.info['icc_profile']:
                    return "Unknown (No ICC)", False, 0

                icc_data = img.info['icc_profile']
                icc_size = len(icc_data)
                icc_name = None

                # Method 1: Pillow getOpenProfile
                try:
                    icc_profile = ImageCms.getOpenProfile(io.BytesIO(icc_data))
                    desc = ""
                    if hasattr(icc_profile, 'profile_description') and icc_profile.profile_description:
                        desc = icc_profile.profile_description
                    elif hasattr(icc_profile, 'product_name') and icc_profile.product_name:
                        desc = icc_profile.product_name

                    if desc:
                        d = desc.lower()
                        if 'adobe' in d and 'rgb' in d:
                            return "Adobe RGB", True, icc_size
                        if 'srgb' in d or 's rgb' in d:
                            return "sRGB", True, icc_size
                        icc_name = desc.strip()
                except Exception:
                    pass

                # Method 2: Byte pattern
                if not icc_name:
                    try:
                        s = icc_data.decode('latin-1', errors='ignore').lower()
                        adobe_patterns = ['adobe rgb (1998)', 'adobergb', 'adobe 1998']
                        for pattern in adobe_patterns:
                            if pattern in s:
                                return "Adobe RGB", True, icc_size
                        srgb_patterns = ['srgb', 'iec61966', 'hp srgb']
                        for pattern in srgb_patterns:
                            if pattern in s:
                                return "sRGB", True, icc_size
                    except Exception:
                        pass

                # Method 3: Size guess (>500 = Adobe RGB)
                if icc_size > 500:
                    return "Adobe RGB (guess by size)", True, icc_size
                else:
                    return "sRGB (guess by size)", True, icc_size

        except Exception as e:
            return "Error: " + str(e), False, 0

    def _convert_adobe_to_srgb(self, image):
        """Convert Adobe RGB to sRGB"""
        batch_size = image.shape[0]
        converted_images = []
        for i in range(batch_size):
            pil_img = tensor_to_pil(image[i])
            if 'icc_profile' not in pil_img.info:
                try:
                    pil_img.info['icc_profile'] = self.adobe_icc_bytes
                except Exception as e:
                    print(f"[LoadAndConvertImage] Warning: cannot embed Adobe ICC: {e}")
            converted_pil = ImageCms.applyTransform(pil_img, self._transform)
            try:
                converted_pil.info['icc_profile'] = self.srgb_icc_bytes
            except Exception as e:
                print(f"[LoadAndConvertImage] Warning: cannot embed sRGB ICC: {e}")
            converted_tensor = pil_to_tensor(converted_pil)
            converted_images.append(converted_tensor)
        return torch.stack(converted_images, dim=0)


# ============================================================
# sRGB to Adobe RGB (manual)
# ============================================================
class sRGBToAdobeRGB:
    def __init__(self):
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.icc_dir = os.path.join(self.node_dir, "icc_profiles")

        srgb_path = find_icc(self.icc_dir, "srgb")
        if srgb_path:
            self.srgb_profile = ImageCms.getOpenProfile(srgb_path)
        else:
            self.srgb_profile = ImageCms.createProfile('sRGB')

        adobe_path = find_icc(self.icc_dir, "adobergb1998")
        if not adobe_path:
            adobe_path = find_icc(self.icc_dir, "adobe")
        if not adobe_path:
            raise FileNotFoundError(f"AdobeRGB1998.icc not found in {self.icc_dir}")
        self.adobe_profile = ImageCms.getOpenProfile(adobe_path)

        self.srgb_icc_bytes = get_profile_bytes(self.srgb_profile)
        self.adobe_icc_bytes = get_profile_bytes(self.adobe_profile)

        self._default_transform = ImageCms.buildTransform(
            unwrap(self.srgb_profile), unwrap(self.adobe_profile),
            "RGB", "RGB",
            renderingIntent=get_intent('relative_colorimetric'),
            flags=get_flags(True)
        )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "rendering_intent": (["perceptual", "relative_colorimetric", "saturation", "absolute_colorimetric"], {"default": "relative_colorimetric"}),
                "black_point_compensation": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "convert"
    CATEGORY = "ICC"
    OUTPUT_NODE = False

    def convert(self, image, rendering_intent, black_point_compensation):
        intent = get_intent(rendering_intent)
        flags = get_flags(black_point_compensation)

        if intent != get_intent('relative_colorimetric') or not black_point_compensation:
            transform = ImageCms.buildTransform(
                unwrap(self.srgb_profile), unwrap(self.adobe_profile),
                "RGB", "RGB", renderingIntent=intent, flags=flags
            )
        else:
            transform = self._default_transform

        batch_size = image.shape[0]
        results = []
        for i in range(batch_size):
            pil_img = tensor_to_pil(image[i])
            if 'icc_profile' not in pil_img.info:
                try:
                    pil_img.info['icc_profile'] = self.srgb_icc_bytes
                except Exception:
                    pass
            converted = ImageCms.applyTransform(pil_img, transform)
            try:
                converted.info['icc_profile'] = self.adobe_icc_bytes
            except Exception:
                pass
            results.append(pil_to_tensor(converted))
        return (torch.stack(results, dim=0),)


# ============================================================
# Adobe RGB to sRGB (manual)
# ============================================================
class AdobeRGBTosRGB:
    def __init__(self):
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.icc_dir = os.path.join(self.node_dir, "icc_profiles")

        srgb_path = find_icc(self.icc_dir, "srgb")
        if srgb_path:
            self.srgb_profile = ImageCms.getOpenProfile(srgb_path)
        else:
            self.srgb_profile = ImageCms.createProfile('sRGB')

        adobe_path = find_icc(self.icc_dir, "adobergb1998")
        if not adobe_path:
            adobe_path = find_icc(self.icc_dir, "adobe")
        if not adobe_path:
            raise FileNotFoundError(f"AdobeRGB1998.icc not found in {self.icc_dir}")
        self.adobe_profile = ImageCms.getOpenProfile(adobe_path)

        self.srgb_icc_bytes = get_profile_bytes(self.srgb_profile)
        self.adobe_icc_bytes = get_profile_bytes(self.adobe_profile)

        self._default_transform = ImageCms.buildTransform(
            unwrap(self.adobe_profile), unwrap(self.srgb_profile),
            "RGB", "RGB",
            renderingIntent=get_intent('perceptual'),
            flags=get_flags(True)
        )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "rendering_intent": (["perceptual", "relative_colorimetric", "saturation", "absolute_colorimetric"], {"default": "perceptual"}),
                "black_point_compensation": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "convert"
    CATEGORY = "ICC"
    OUTPUT_NODE = False

    def convert(self, image, rendering_intent, black_point_compensation):
        intent = get_intent(rendering_intent)
        flags = get_flags(black_point_compensation)

        if intent != get_intent('perceptual') or not black_point_compensation:
            transform = ImageCms.buildTransform(
                unwrap(self.adobe_profile), unwrap(self.srgb_profile),
                "RGB", "RGB", renderingIntent=intent, flags=flags
            )
        else:
            transform = self._default_transform

        batch_size = image.shape[0]
        results = []
        for i in range(batch_size):
            pil_img = tensor_to_pil(image[i])
            if 'icc_profile' not in pil_img.info:
                try:
                    pil_img.info['icc_profile'] = self.adobe_icc_bytes
                except Exception:
                    pass
            converted = ImageCms.applyTransform(pil_img, transform)
            try:
                converted.info['icc_profile'] = self.srgb_icc_bytes
            except Exception:
                pass
            results.append(pil_to_tensor(converted))
        return (torch.stack(results, dim=0),)


# ============================================================
# Save Adobe RGB Image
# ============================================================
class SaveImageAdobeRGB:
    def __init__(self):
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.icc_dir = os.path.join(self.node_dir, "icc_profiles")

        adobe_path = find_icc(self.icc_dir, "adobergb1998")
        if not adobe_path:
            adobe_path = find_icc(self.icc_dir, "adobe")
        if not adobe_path:
            raise FileNotFoundError(f"AdobeRGB1998.icc not found in {self.icc_dir}")
        self.adobe_profile = ImageCms.getOpenProfile(adobe_path)
        self.adobe_icc_bytes = get_profile_bytes(self.adobe_profile)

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
                "embed_icc": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "ICC"

    def save(self, images, filename_prefix, format, quality, embed_icc=True):
        output_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, output_dir, images[0].shape[1], images[0].shape[0]
        )

        results = []
        for i, img_tensor in enumerate(images):
            pil_img = tensor_to_pil(img_tensor)
            save_kwargs = {}
            if embed_icc and self.adobe_icc_bytes:
                save_kwargs['icc_profile'] = self.adobe_icc_bytes
            if format == "JPEG":
                save_kwargs['quality'] = quality
                save_kwargs['optimize'] = True
            file = f"{filename_prefix}_{counter:05d}_.{format.lower()}"
            filepath = os.path.join(full_output_folder, file)
            pil_img.save(filepath, format=format, **save_kwargs)
            results.append({"filename": file, "subfolder": subfolder, "type": "output"})
            counter += 1

        return {"ui": {"images": results}}


# ============================================================
# Node Registration
# ============================================================
NODE_CLASS_MAPPINGS = {
    "LoadImageFromURLWithICC": LoadImageFromURLWithICC,
    "LoadAndConvertImage": LoadAndConvertImage,
    "sRGBToAdobeRGB": sRGBToAdobeRGB,
    "AdobeRGBTosRGB": AdobeRGBTosRGB,
    "SaveImageAdobeRGB": SaveImageAdobeRGB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageFromURLWithICC": "Load Image from URL with ICC",
    "LoadAndConvertImage": "Load and Convert Image (URL)",
    "sRGBToAdobeRGB": "sRGB to Adobe RGB",
    "AdobeRGBTosRGB": "Adobe RGB to sRGB",
    "SaveImageAdobeRGB": "Save Adobe RGB Image",
}
