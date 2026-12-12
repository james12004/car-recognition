#!/usr/bin/env python3
"""產生範例車牌照片（合成圖，學習用）：乾淨正面、斜角度、暗+雜訊。"""
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

random.seed(7)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def make_plate(text, w=440, h=140):
    plate = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle([4, 4, w - 5, h - 5], radius=14, outline=(30, 30, 30), width=5)
    font = ImageFont.truetype(FONT, 92)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((w - tw) / 2 - bbox[0], (h - th) / 2 - bbox[1]), text,
           fill=(15, 15, 15), font=font)
    return plate

def scene(plate, angle=0, dark=1.0, noise=0, bg=(70, 80, 95)):
    img = Image.new("RGB", (900, 600), bg)
    d = ImageDraw.Draw(img)
    # 簡單車身
    d.rounded_rectangle([90, 150, 810, 520], radius=40, fill=(40, 90, 160))
    d.rounded_rectangle([200, 90, 700, 260], radius=30, fill=(35, 75, 135))
    d.rectangle([230, 120, 670, 240], fill=(170, 205, 230))
    d.ellipse([150, 440, 300, 590], fill=(25, 25, 25))
    d.ellipse([600, 440, 750, 590], fill=(25, 25, 25))
    p = plate.rotate(angle, expand=True, resample=Image.BICUBIC,
                     fillcolor=(40, 90, 160))
    img.paste(p, ((900 - p.width) // 2, 330))
    if dark != 1.0:
        img = Image.fromarray((np.asarray(img) * dark).astype("uint8"))
    if noise:
        arr = np.asarray(img).astype(int)
        arr += np.random.randint(-noise, noise, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
        img = img.filter(ImageFilter.GaussianBlur(1.2))
    return img

scene(make_plate("ABC-1234")).save("sample1_clean.jpg", quality=92)
scene(make_plate("XYZ-5678"), angle=8).save("sample2_angle.jpg", quality=92)
scene(make_plate("KINGYO-88"), angle=-5, dark=0.55, noise=18).save(
    "sample3_dark.jpg", quality=88)
print("samples done")
