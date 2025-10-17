#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于Gradio的犬种识别在线应用
支持拖拽demo图片和手动上传图片进行实时识别
"""

import os
import cv2
import numpy as np
import gradio as gr
import mindspore as ms
from mindspore import Tensor
import glob
from PIL import Image, ImageDraw, ImageFont
import io
import base64

# 导入MindYOLO模块
from mindyolo.models import create_model
from mindyolo.utils.config import load_config, Config

class DogBreedRecognizer:
    def __init__(self):
        """初始化犬种识别器"""
        self.network = None
        self.class_names = []
        self.img_size = 640
        self.conf_threshold = 0.25
        self.setup_model()
        
    def setup_model(self):
        """设置模型和配置"""
        # 设置MindSpore上下文
        ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")
        
        # 配置文件路径
        config_path = "./yolov10n.yaml"
        weight_path = "./yolov10n-110_513.ckpt"
        
        # 检查文件是否存在
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"权重文件不存在: {weight_path}")
        
        # 加载配置
        cfg, _, _ = load_config(config_path)
        cfg = Config(cfg)
        
        # 获取类别名称
        self.class_names = [
            'Chihuahua', 'Japanese_spaniel', 'Maltese_dog', 'Pekinese', 'Shih-Tzu', 'Blenheim_spaniel',
            'papillon', 'toy_terrier', 'Rhodesian_ridgeback', 'Afghan_hound', 'basset', 'beagle',
            'bloodhound', 'bluetick', 'black-and-tan_coonhound', 'Walker_hound', 'English_foxhound', 'redbone',
            'borzoi', 'Irish_wolfhound', 'Italian_greyhound', 'whippet', 'Ibizan_hound', 'Norwegian_elkhound',
            'otterhound', 'Saluki', 'Scottish_deerhound', 'Weimaraner', 'Staffordshire_bullterrier', 'American_Staffordshire_terrier',
            'Bedlington_terrier', 'Border_terrier', 'Kerry_blue_terrier', 'Irish_terrier', 'Norfolk_terrier', 'Norwich_terrier',
            'Yorkshire_terrier', 'wire-haired_fox_terrier', 'Lakeland_terrier', 'Sealyham_terrier', 'Airedale', 'cairn',
            'Australian_terrier', 'Dandie_Dinmont', 'Boston_bull', 'miniature_schnauzer', 'giant_schnauzer', 'standard_schnauzer',
            'Scotch_terrier', 'Tibetan_terrier', 'silky_terrier', 'soft-coated_wheaten_terrier', 'West_Highland_white_terrier', 'Lhasa',
            'flat-coated_retriever', 'curly-coated_retriever', 'golden_retriever', 'Labrador_retriever', 'Chesapeake_Bay_retriever', 'German_short-haired_pointer',
            'vizsla', 'English_setter', 'Irish_setter', 'Gordon_setter', 'Brittany_spaniel', 'clumber',
            'English_springer', 'Welsh_springer_spaniel', 'cocker_spaniel', 'Sussex_spaniel', 'Irish_water_spaniel', 'kuvasz',
            'schipperke', 'groenendael', 'malinois', 'briard', 'kelpie', 'komondor',
            'Old_English_sheepdog', 'Shetland_sheepdog', 'collie', 'Border_collie', 'Bouvier_des_Flandres', 'Rottweiler',
            'German_shepherd', 'Doberman', 'miniature_pinscher', 'Greater_Swiss_Mountain_dog', 'Bernese_mountain_dog', 'Appenzeller',
            'EntleBucher', 'boxer', 'bull_mastiff', 'Tibetan_mastiff', 'French_bulldog', 'Great_Dane',
            'Saint_Bernard', 'Eskimo_dog', 'malamute', 'Siberian_husky', 'affenpinscher', 'basenji',
            'pug', 'Leonberg', 'Newfoundland', 'Great_Pyrenees', 'Samoyed', 'Pomeranian',
            'chow', 'keeshond', 'Brabancon_griffon', 'Pembroke', 'Cardigan', 'toy_poodle',
            'miniature_poodle', 'standard_poodle', 'Mexican_hairless', 'dingo', 'dhole', 'African_hunting_dog'
        ]
        
        self.img_size = cfg.img_size
        
        # 创建模型
        print("正在加载模型...")
        self.network = create_model(
            model_name=cfg.network.model_name,
            model_cfg=cfg.network,
            num_classes=cfg.network.nc,
            sync_bn=False,
            checkpoint_path=weight_path,
        )
        self.network.set_train(False)
        print("模型加载完成！")
    
    def preprocess_image(self, image):
        """预处理图像"""
        if isinstance(image, str):
            # 如果是文件路径，读取图像
            img = cv2.imread(image)
        elif isinstance(image, Image.Image):
            # 如果是PIL图像，转换为OpenCV格式
            img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            img = image.copy()
        else:
            raise ValueError(f"不支持的图像类型: {type(image)}")
        
        if img is None:
            raise ValueError("无法读取图像")
        
        orig_h, orig_w = img.shape[:2]
        print(f"原始图像尺寸: {orig_w} x {orig_h}")
        
        # 计算缩放比例
        r = self.img_size / max(orig_h, orig_w)
        print(f"缩放比例: {r}")
        
        # 调整尺寸保持宽高比
        if r != 1:
            interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
            new_w, new_h = int(orig_w * r), int(orig_h * r)
            img = cv2.resize(img, (new_w, new_h), interpolation=interp)
            print(f"缩放后尺寸: {new_w} x {new_h}")
        else:
            new_w, new_h = orig_w, orig_h
        
        # 计算填充
        dw = (self.img_size - new_w) / 2
        dh = (self.img_size - new_h) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        
        print(f"填充参数: top={top}, bottom={bottom}, left={left}, right={right}")
        
        # 填充到正方形
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        print(f"填充后尺寸: {img.shape}")
        
        # 转换为模型输入格式
        img_tensor = img[:, :, ::-1].transpose(2, 0, 1) / 255.0  # BGR->RGB, HWC->CHW, 归一化
        img_tensor = Tensor(img_tensor[None], ms.float32)  # 添加batch维度
        
        return img_tensor, (orig_w, orig_h), (r, top, left)
    
    def postprocess_detections(self, output, orig_size, transform_params):
        """后处理检测结果"""
        # 获取主要输出
        if isinstance(output, (list, tuple)):
            detections = output[0]
        else:
            detections = output
        
        if not hasattr(detections, 'asnumpy'):
            return []
        
        detections_np = detections.asnumpy()[0]  # 移除batch维度
        orig_w, orig_h = orig_size
        r, top, left = transform_params
        
        print(f"检测输出形状: {detections.shape}")
        print(f"原图尺寸: {orig_w} x {orig_h}")
        print(f"变换参数: r={r}, top={top}, left={left}")
        
        results = []
        valid_detections = 0
        
        for i, detection in enumerate(detections_np):
            if len(detection) < 6:
                continue
                
            x1_raw, y1_raw, x2_raw, y2_raw, conf, class_id = detection[:6]
            
            # 过滤低置信度检测
            if conf < self.conf_threshold:
                continue
            
            valid_detections += 1
            print(f"检测 {valid_detections}: 原始输出=[{x1_raw:.1f}, {y1_raw:.1f}, {x2_raw:.1f}, {y2_raw:.1f}], conf={conf:.3f}, class={class_id}")
            
            # YOLOv10输出格式确认为 [x1, y1, x2, y2, conf, class_id]
            # 这些是相对于640x640输入图像的绝对像素坐标
            x1_scaled, y1_scaled, x2_scaled, y2_scaled = x1_raw, y1_raw, x2_raw, y2_raw
            print(f"  输入图像中的边界框: [{x1_scaled:.1f}, {y1_scaled:.1f}, {x2_scaled:.1f}, {y2_scaled:.1f}]")
            
            # 坐标转换：从640x640输入图像坐标转换到原图坐标
            
            # 第一步：转换到缩放但未填充的图像坐标系（去除填充）
            # 只有y坐标需要减去top填充，x坐标减去left填充
            x1_unpadded = x1_scaled - left  # 减去左填充
            y1_unpadded = y1_scaled - top   # 减去上填充  
            x2_unpadded = x2_scaled - left  # 减去左填充
            y2_unpadded = y2_scaled - top   # 减去上填充
            
            print(f"  去填充后: [{x1_unpadded:.1f}, {y1_unpadded:.1f}, {x2_unpadded:.1f}, {y2_unpadded:.1f}]")
            
            # 第二步：根据缩放比例转换回原图坐标
            x1_orig = x1_unpadded / r
            y1_orig = y1_unpadded / r  
            x2_orig = x2_unpadded / r
            y2_orig = y2_unpadded / r
            
            print(f"  缩放回原图: [{x1_orig:.1f}, {y1_orig:.1f}, {x2_orig:.1f}, {y2_orig:.1f}]")
            
            # 验证坐标范围
            print(f"  原图尺寸限制: 0-{orig_w} x 0-{orig_h}")
            
            # 第四步：限制在原图范围内
            x1_final = max(0, min(orig_w, x1_orig))
            y1_final = max(0, min(orig_h, y1_orig))
            x2_final = max(0, min(orig_w, x2_orig))
            y2_final = max(0, min(orig_h, y2_orig))
            
            # 检查边界框是否有效
            if x2_final <= x1_final or y2_final <= y1_final:
                print(f"  无效边界框，跳过")
                continue
            
            class_id = int(class_id)
            if 0 <= class_id < len(self.class_names):
                class_name = self.class_names[class_id]
            else:
                class_name = f"Unknown_{class_id}"
            
            result = {
                'bbox': [x1_final, y1_final, x2_final, y2_final],
                'confidence': float(conf),
                'class_id': class_id,
                'class_name': class_name
            }
            
            results.append(result)
            print(f"  最终结果: {result}")
            
            # 只处理前几个高置信度的检测
            if len(results) >= 10:
                break
        
        print(f"总共找到 {len(results)} 个有效检测")
        
        # 按置信度排序
        results.sort(key=lambda x: x['confidence'], reverse=True)
        return results
    
    def draw_results(self, image, results):
        """在图像上绘制检测结果"""
        try:
            if isinstance(image, str):
                img = Image.open(image).convert('RGB')
            elif isinstance(image, np.ndarray):
                if len(image.shape) == 3:
                    if image.shape[2] == 3:  # BGR
                        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    else:  # RGB
                        img = Image.fromarray(image)
                else:
                    raise ValueError("不支持的图像格式")
            elif isinstance(image, Image.Image):
                img = image.convert('RGB')
            else:
                raise ValueError(f"不支持的图像类型: {type(image)}")
        except Exception as e:
            print(f"转换图像格式时出错: {e}")
            # 创建一个空白图像作为后备
            img = Image.new('RGB', (640, 640), color='white')
        
        draw = ImageDraw.Draw(img)
        
        # 尝试加载字体
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
            except:
                font = ImageFont.load_default()
        
        print(f"绘制 {len(results)} 个检测结果")
        
        def generate_color_for_class(class_id):
            """根据类别ID生成稳定的随机颜色"""
            import random
            # 使用类别ID作为随机数种子，确保同一类别总是相同颜色
            random.seed(class_id * 7 + 42)  # 使用素数和常数确保分布均匀
            
            # 生成鲜艳的颜色
            hue = random.randint(0, 360)
            saturation = random.randint(70, 100)  # 高饱和度
            lightness = random.randint(45, 65)   # 适中亮度，确保文字可读
            
            # HSL转RGB
            def hsl_to_rgb(h, s, l):
                h = h / 360.0
                s = s / 100.0
                l = l / 100.0
                
                if s == 0:
                    r = g = b = l
                else:
                    def hue_to_rgb(p, q, t):
                        if t < 0: t += 1
                        if t > 1: t -= 1
                        if t < 1/6: return p + (q - p) * 6 * t
                        if t < 1/2: return q
                        if t < 2/3: return p + (q - p) * (2/3 - t) * 6
                        return p
                    
                    q = l * (1 + s) if l < 0.5 else l + s - l * s
                    p = 2 * l - q
                    r = hue_to_rgb(p, q, h + 1/3)
                    g = hue_to_rgb(p, q, h)
                    b = hue_to_rgb(p, q, h - 1/3)
                
                return int(r * 255), int(g * 255), int(b * 255)
            
            r, g, b = hsl_to_rgb(hue, saturation, lightness)
            return f'#{r:02x}{g:02x}{b:02x}'
        
        for i, result in enumerate(results):
            x1, y1, x2, y2 = result['bbox']
            confidence = result['confidence']
            class_name = result['class_name']
            class_id = result['class_id']
            
            print(f"绘制边界框 {i+1}: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] - {class_name} ({confidence:.3f})")
            
            # 根据类别ID生成随机颜色
            color = generate_color_for_class(class_id)
            print(f"  类别ID {class_id} ({class_name}) 使用颜色: {color}")
            
            # 确保坐标为整数
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # 绘制边界框
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # 准备标签文本
            label = f"{class_name} {confidence:.2f}"
            
            # 获取文本大小
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
            except:
                # 如果textbbox不可用，使用文本大小估算
                text_width = len(label) * 8
                text_height = 16
            
            # 确保标签在图像范围内
            label_y = max(text_height + 5, y1)
            
            # 绘制标签背景
            draw.rectangle([x1, label_y-text_height-5, x1+text_width+10, label_y], fill=color)
            
            # 绘制标签文本
            draw.text((x1+5, label_y-text_height), label, fill='white', font=font)
        
        return img
    
    def predict(self, image):
        """预测函数"""
        try:
            if image is None:
                return None, "请上传一张图片"
            
            print(f"开始处理图像，类型: {type(image)}")
            
            # 预处理
            img_tensor, orig_size, transform_params = self.preprocess_image(image)
            print(f"预处理完成，输入张量形状: {img_tensor.shape}")
            
            # 推理
            output = self.network(img_tensor)
            print(f"推理完成，输出类型: {type(output)}")
            
            # 后处理
            results = self.postprocess_detections(output, orig_size, transform_params)
            print(f"后处理完成，找到 {len(results)} 个检测结果")
            
            # 绘制结果
            result_image = self.draw_results(image, results)
            print("结果绘制完成")
            
            # 生成检测信息文本
            if results:
                info_text = f"✅ 检测到 {len(results)} 个犬种:\n\n"
                for i, result in enumerate(results[:5], 1):  # 显示前5个结果
                    info_text += f"{i}. **{result['class_name']}**\n"
                    info_text += f"   🎯 置信度: {result['confidence']:.3f}\n"
                    x1, y1, x2, y2 = result['bbox']
                    info_text += f"   📍 位置: ({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})\n"
                    bbox_w = x2 - x1
                    bbox_h = y2 - y1
                    info_text += f"   📐 大小: {bbox_w:.0f} × {bbox_h:.0f} 像素\n\n"
                
                if len(results) > 5:
                    info_text += f"... 还有 {len(results) - 5} 个其他检测结果\n"
                    
                info_text += f"\n🔧 当前置信度阈值: {self.conf_threshold:.2f}"
            else:
                info_text = "❌ 未检测到任何犬种\n\n💡 建议：\n"
                info_text += "• 确保图片中有清晰可见的狗狗\n"
                info_text += "• 尝试上传更清晰的图片\n"
                info_text += "• 检查图片光线是否充足\n"
                info_text += "• 尝试降低置信度阈值\n"
                info_text += f"\n🔧 当前置信度阈值: {self.conf_threshold:.2f}"
            
            return result_image, info_text
            
        except Exception as e:
            import traceback
            error_msg = f"❌ 处理图像时出错:\n{str(e)}\n\n详细错误信息:\n{traceback.format_exc()}"
            print(error_msg)
            
            # 尝试返回原图像
            try:
                if isinstance(image, str):
                    fallback_image = Image.open(image)
                elif isinstance(image, Image.Image):
                    fallback_image = image
                else:
                    fallback_image = None
            except:
                fallback_image = None
                
            return fallback_image, error_msg

# 初始化识别器
print("正在初始化犬种识别器...")
recognizer = DogBreedRecognizer()
print("初始化完成！")

# 获取示例图片
demo_images = glob.glob("./demo_images/*.jpg")

def predict_wrapper(image):
    """Gradio包装函数"""
    return recognizer.predict(image)

# 创建Gradio界面
with gr.Blocks(title="🐕 AI犬种识别系统", theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # 🐕 AI犬种识别系统
    
    **基于YOLOv10的智能犬种识别应用**
    
    - 🎯 支持120种犬种识别
    - 🖼️ 可拖拽示例图片或上传自己的图片  
    - ⚡ 实时检测，自动标注边界框和置信度
    - 🎨 美观的可视化结果展示
    
    ---
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 图片输入")
            
            # 图片输入组件
            image_input = gr.Image(
                label="上传狗狗图片",
                type="pil",
                height=400
            )
            
            # 示例图片
            if demo_images:
                gr.Examples(
                    examples=demo_images,
                    inputs=image_input,
                    label="📷 点击使用示例图片"
                )
            
            # 识别按钮
            predict_btn = gr.Button(
                "🔍 开始识别", 
                variant="primary", 
                size="lg"
            )
            
            # 参数调整
            gr.Markdown("### ⚙️ 参数设置")
            conf_slider = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.25,
                step=0.05,
                label="置信度阈值",
                info="调整检测的敏感度"
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 识别结果")
            
            # 结果图片
            result_image = gr.Image(
                label="检测结果",
                type="pil",
                height=400
            )
            
            # 检测信息
            result_info = gr.Textbox(
                label="详细信息",
                lines=10,
                max_lines=15,
                placeholder="识别结果将在这里显示..."
            )
    
    # 更新置信度阈值
    def update_confidence(conf_val):
        recognizer.conf_threshold = conf_val
        return f"置信度阈值已更新为: {conf_val:.2f}"
    
    conf_slider.change(
        fn=update_confidence,
        inputs=[conf_slider],
        outputs=[]
    )
    
    # 绑定事件
    predict_btn.click(
        fn=predict_wrapper,
        inputs=[image_input],
        outputs=[result_image, result_info]
    )
    
    # 自动识别（当图片上传时）
    image_input.change(
        fn=predict_wrapper,
        inputs=[image_input],
        outputs=[result_image, result_info]
    )
    
    gr.Markdown("""
    ---
    ### 📋 支持的犬种类别 (120种)
    
    **小型犬**: Chihuahua, Japanese_spaniel, Maltese_dog, Pekinese, Shih-Tzu, papillon, toy_terrier...
    
    **中型犬**: beagle, basset, cocker_spaniel, Border_collie, Golden_retriever, Labrador_retriever...
    
    **大型犬**: German_shepherd, Rottweiler, Great_Dane, Saint_Bernard, Siberian_husky, malamute...
    
    **猎犬**: Afghan_hound, bloodhound, Rhodesian_ridgeback, Saluki, Scottish_deerhound...
    
    *更多详细类别请参考模型文档*
    
    ### 💡 使用提示
    - 📸 **最佳效果**: 上传清晰、光线良好的狗狗图片
    - 🎯 **检测精度**: 置信度越高表示识别越准确
    - 🔄 **多目标**: 支持同时检测图片中的多只狗狗
    - ⚡ **实时处理**: 图片上传后自动开始识别
    """)

# 启动应用
if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",  # 允许外部访问
        server_port=7860,       # 默认端口
        share=False,            # 设置为True可获得公共链接
        debug=False
    )