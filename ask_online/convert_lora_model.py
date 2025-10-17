#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA模型格式转换工具
将safetensors格式转换为ckpt格式，解决mindnlp.peft加载问题
"""

import torch
import os
import sys
from pathlib import Path

def install_safetensors():
    """安装safetensors库"""
    try:
        import subprocess
        print("📦 正在安装safetensors...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "safetensors"])
        print("✅ safetensors安装成功")
        return True
    except Exception as e:
        print(f"❌ safetensors安装失败: {e}")
        return False

def convert_safetensors_to_ckpt(input_path, output_path):
    """安全地转换safetensors到ckpt格式"""
    try:
        print(f"🔄 开始转换: {input_path}")
        
        # 检查输入文件是否存在
        if not os.path.exists(input_path):
            print(f"❌ 输入文件不存在: {input_path}")
            return False
        
        # 获取文件大小
        file_size = os.path.getsize(input_path)
        print(f"📁 输入文件大小: {file_size/1024/1024:.2f} MB")
        
        # 尝试加载文件
        state_dict = None
        
        # 方法1: 使用safetensors
        try:
            from safetensors.torch import load_file
            print("📂 使用safetensors加载文件...")
            state_dict = load_file(input_path)
            print("✅ safetensors加载成功")
        except ImportError:
            print("⚠️ safetensors未安装，尝试安装...")
            if install_safetensors():
                from safetensors.torch import load_file
                state_dict = load_file(input_path)
            else:
                raise ImportError("无法安装safetensors")
        except Exception as e:
            print(f"⚠️ safetensors加载失败: {e}")
            
        # 方法2: 如果safetensors失败，尝试torch
        if state_dict is None:
            try:
                print("📂 尝试使用torch直接加载...")
                state_dict = torch.load(input_path, map_location='cpu')
                print("✅ torch加载成功")
            except Exception as e:
                print(f"❌ torch加载也失败: {e}")
                return False
            
        print(f"✅ 成功加载，包含 {len(state_dict)} 个参数")
        
        # 显示参数信息
        print("\n📊 参数统计:")
        total_params = 0
        for key, tensor in state_dict.items():
            params = tensor.numel()
            total_params += params
            print(f"  {key}: {tensor.shape} ({params:,} 参数)")
        
        print(f"\n📈 总参数数量: {total_params:,}")
        
        # 创建输出目录
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存为ckpt格式
        print(f"\n💾 保存为ckpt格式: {output_path}")
        torch.save(state_dict, output_path)
        
        # 验证保存的文件
        print("🔍 验证保存的文件...")
        try:
            loaded_state_dict = torch.load(output_path, map_location='cpu')
            
            if len(loaded_state_dict) == len(state_dict):
                print("✅ 文件验证成功！")
                
                # 显示输出文件大小
                output_size = os.path.getsize(output_path)
                print(f"📁 输出文件大小: {output_size/1024/1024:.2f} MB")
                
                return True
            else:
                print("❌ 文件验证失败：参数数量不匹配")
                return False
        except Exception as e:
            print(f"❌ 文件验证失败: {e}")
            return False
            
    except Exception as e:
        print(f"❌ 转换失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🚀 LoRA模型格式转换工具")
    print("=" * 60)
    
    # 设置路径
    checkpoint_dir = "/home/ask2/output_1.5bf/dog_expert_lora2/checkpoint-21"
    safetensors_path = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    ckpt_path = os.path.join(checkpoint_dir, "adapter_model.ckpt")
    
    print(f"📂 输入文件: {safetensors_path}")
    print(f"📁 输出文件: {ckpt_path}")
    print()
    
    # 检查输入文件
    if not os.path.exists(safetensors_path):
        print(f"❌ 输入文件不存在: {safetensors_path}")
        print("\n请检查以下可能的问题：")
        print("1. 路径是否正确")
        print("2. 文件是否存在")
        print("3. 是否有读取权限")
        return False
    
    # 如果输出文件已存在，询问是否覆盖
    if os.path.exists(ckpt_path):
        print(f"⚠️ 输出文件已存在: {ckpt_path}")
        print("将覆盖现有文件...")
    
    # 执行转换
    success = convert_safetensors_to_ckpt(safetensors_path, ckpt_path)
    
    if success:
        print("\n🎉 转换完成！")
        print("\n📋 使用说明：")
        print("1. 转换后的文件位于:")
        print(f"   {ckpt_path}")
        print("2. 现在可以在mindnlp.peft中使用这个文件")
        print("3. 如果仍有问题，请检查mindnlp版本兼容性")
        return True
    else:
        print("\n❌ 转换失败")
        print("\n🔧 故障排除建议：")
        print("1. 确保PyTorch已正确安装")
        print("2. 确保有足够的磁盘空间")
        print("3. 检查文件权限")
        print("4. 尝试重新训练模型")
        return False

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⏹️ 用户中断操作")
    except Exception as e:
        print(f"\n💥 程序异常: {e}")
        import traceback
        traceback.print_exc()