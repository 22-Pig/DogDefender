#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的模型维度检测脚本
"""

import os
import cv2
import numpy as np
import mindspore as ms
from mindspore import Tensor
import glob

print("开始模型维度检测...")

try:
    # 设置MindSpore上下文
    print("1. 设置MindSpore上下文...")
    ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")
    print("   ✓ MindSpore上下文设置完成")
    
    # 导入MindYOLO模块
    print("2. 导入MindYOLO模块...")
    from mindyolo.models import create_model
    from mindyolo.utils.config import load_config, Config
    print("   ✓ MindYOLO模块导入成功")
    
    # 检查文件
    print("3. 检查必要文件...")
    config_path = "./yolov10n_training.yaml"
    weight_path = "./yolov10n-40_513.ckpt"
    
    if os.path.exists(config_path):
        print(f"   ✓ 配置文件存在: {config_path}")
    else:
        print(f"   ✗ 配置文件不存在: {config_path}")
        exit(1)
    
    if os.path.exists(weight_path):
        print(f"   ✓ 权重文件存在: {weight_path}")
        file_size = os.path.getsize(weight_path) / (1024*1024)
        print(f"     权重文件大小: {file_size:.1f} MB")
    else:
        print(f"   ✗ 权重文件不存在: {weight_path}")
        exit(1)
    
    # 加载配置
    print("4. 加载配置文件...")
    cfg, _, _ = load_config(config_path)
    cfg = Config(cfg)
    print(f"   ✓ 配置加载成功")
    print(f"   - 模型名称: {cfg.network.model_name}")
    print(f"   - 类别数量: {cfg.network.nc}")
    print(f"   - 输入图像大小: {cfg.img_size}")
    
    # 创建模型
    print("5. 创建模型...")
    network = create_model(
        model_name=cfg.network.model_name,
        model_cfg=cfg.network,
        num_classes=cfg.network.nc,
        sync_bn=False,
        checkpoint_path=weight_path,
    )
    print("   ✓ 模型创建成功")
    
    # 统计模型参数
    print("6. 分析模型参数...")
    total_params = sum([p.size for p in network.get_parameters()])
    print(f"   - 总参数数量: {total_params:,}")
    print(f"   - 估计模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")
    
    # 创建测试输入
    print("7. 测试模型输入输出...")
    img_size = cfg.img_size
    test_input = Tensor(np.random.randn(1, 3, img_size, img_size), ms.float32)
    print(f"   - 输入形状: {test_input.shape}")
    print(f"   - 输入数据类型: {test_input.dtype}")
    
    # 推理测试
    network.set_train(False)
    output = network(test_input)
    
    # 分析输出
    def analyze_output(out, level=0):
        indent = "   " + "  " * level
        if isinstance(out, (list, tuple)):
            print(f"{indent}- 输出类型: {type(out).__name__} (包含 {len(out)} 个元素)")
            for i, sub_out in enumerate(out):
                print(f"{indent}- 元素 {i}:")
                analyze_output(sub_out, level + 1)
        elif hasattr(out, 'shape'):  # 张量
            print(f"{indent}- 张量形状: {out.shape}")
            print(f"{indent}- 数据类型: {out.dtype}")
            
            # 分析YOLO输出
            if len(out.shape) == 3:
                batch, detections, features = out.shape
                print(f"{indent}- YOLO输出解析:")
                print(f"{indent}  * Batch大小: {batch}")
                print(f"{indent}  * 检测框数量: {detections}")
                print(f"{indent}  * 特征维度: {features}")
                print(f"{indent}  * 预期: [x,y,w,h,conf] + {cfg.network.nc} 类别 = {5 + cfg.network.nc}")
                if features == 5 + cfg.network.nc:
                    print(f"{indent}  ✓ 输出维度正确")
                elif features == 6:  # YOLOv10可能输出[x,y,w,h,conf,class_id]
                    print(f"{indent}  ✓ YOLOv10简化输出格式 (6维)")
                else:
                    print(f"{indent}  ⚠ 输出维度: 实际 {features}, 期望 {5 + cfg.network.nc}")
        else:
            print(f"{indent}- 其他类型: {type(out)}, 值: {out}")
    
    analyze_output(output)
    
    # 测试demo图片
    print("8. 测试demo图片...")
    demo_dir = "./demo_images"
    if os.path.exists(demo_dir):
        image_files = glob.glob(os.path.join(demo_dir, "*.jpg"))
        print(f"   - 找到 {len(image_files)} 张测试图片")
        
        for img_path in image_files[:2]:  # 只测试前2张
            print(f"   - 测试图片: {os.path.basename(img_path)}")
            
            # 读取并预处理图片
            img = cv2.imread(img_path)
            if img is not None:
                orig_h, orig_w = img.shape[:2]
                print(f"     * 原始尺寸: {orig_w} x {orig_h}")
                
                # 简单缩放到模型输入尺寸
                img_resized = cv2.resize(img, (img_size, img_size))
                img_tensor = Tensor(img_resized[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0, ms.float32)
                
                # 推理
                output = network(img_tensor)
                
                # 获取主要输出张量
                main_output = output
                if isinstance(output, (list, tuple)):
                    main_output = output[0]  # 通常第一个是主要检测结果
                
                if hasattr(main_output, 'asnumpy'):
                    output_np = main_output.asnumpy()
                    print(f"     * 输出形状: {main_output.shape}")
                    print(f"     * 数值范围: [{output_np.min():.4f}, {output_np.max():.4f}]")
                    
                    # 分析检测结果
                    if len(main_output.shape) == 3 and main_output.shape[-1] >= 5:
                        confidences = output_np[0, :, 4]
                        max_conf_idx = np.argmax(confidences)
                        max_conf = confidences[max_conf_idx]
                        print(f"     * 最高置信度: {max_conf:.4f}")
                        
                        if main_output.shape[-1] == 6:  # YOLOv10格式 [x,y,w,h,conf,class_id]
                            predicted_class = int(output_np[0, max_conf_idx, 5])
                            print(f"     * 预测类别ID: {predicted_class}")
                        elif main_output.shape[-1] > 6:
                            class_probs = output_np[0, max_conf_idx, 5:]
                            predicted_class = np.argmax(class_probs)
                            print(f"     * 预测类别ID: {predicted_class}")
                else:
                    print(f"     * 输出类型: {type(main_output)}")
    else:
        print(f"   - demo目录不存在: {demo_dir}")
    
    print("\n" + "="*50)
    print("✓ 模型维度检测完成！")
    print("="*50)
    
except Exception as e:
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()
