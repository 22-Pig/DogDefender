#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
犬类疾病专家服务
提供命令行交互模式和MQTT服务模式
"""
import json
import os
import time
import mindspore
from mindnlp import core
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datetime import datetime
import hashlib

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("⚠️  MQTT库未安装，仅支持命令行交互模式")


# ============ MQTT 配置 ============
MQTT_BROKER = ""
MQTT_PORT = 1883

# 🔥 修改：适配云端代码的主题配置
INPUT_TOPIC = "dog/expert/input"    # 接收云端查询的主题
OUTPUT_TOPIC = "dog/expert/output"  # 发送建议到云端的主题


# ============ 犬类专家模型 ============
class DogExpertModel:
    def __init__(self, model_path, lora_path):
        """
        初始化犬类专家模型
        
        Args:
            model_path: 基础模型路径
            lora_path: LoRA权重路径
        """
        self.model_path = model_path
        self.lora_path = lora_path
        self.tokenizer = None
        self.model = None
        
        # 根据环境选择设备
        try:
            # 尝试使用NPU
            mindspore.context.set_context(device_target="Ascend")
            self.device = 'npu'
        except Exception:
            try:
                # 尝试使用GPU
                mindspore.context.set_context(device_target="GPU")
                self.device = 'cuda'
            except Exception:
                # 默认使用CPU
                mindspore.context.set_context(device_target="CPU")
                self.device = 'cpu'
        
        print(f"使用设备: {self.device}")
        
    def load_model(self):
        """加载模型和tokenizer"""
        try:
            print("正在加载tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, 
                trust_remote_code=True
            )
            
            print("正在加载基础模型...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, 
                ms_dtype=mindspore.bfloat16, 
                trust_remote_code=True
            ).eval()
            
            print("正在加载LoRA权重...")
            self.model = PeftModel.from_pretrained(self.model, model_id=self.lora_path)
            
            # 移动到设备
            if self.device == 'npu':
                self.model = self.model.npu()
            elif self.device == 'cuda':
                self.model = self.model.cuda()
            # CPU无需特殊处理
                
            print("✅ 模型加载完成！")
            return True
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return False
    
    def generate_response(self, dog_breed, user_query):
        """
        生成专家建议
        
        Args:
            dog_breed: 检测到的狗狗品种
            user_query: 用户查询内容
            
        Returns:
            str: 生成的专家建议
        """
        if not self.model or not self.tokenizer:
            return "模型未正确加载，请检查配置。"
        
        try:
            # 构造prompt，包含狗狗品种信息
            if dog_breed and dog_breed.strip() and dog_breed != "未检测到":
                prompt = f"关于{dog_breed}品种的狗狗：{user_query}"
            else:
                prompt = user_query
            
            # 使用聊天模板
            inputs = self.tokenizer.apply_chat_template(
                [
                    {
                        "role": "system", 
                        "content": "现在你要扮演一名专业的犬类疾病与寄生虫防治专家，提供准确专业的兽医建议"
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="ms",
                return_dict=True
            )
            
            # 移动输入到对应设备
            if self.device == 'npu':
                inputs = inputs.to('cuda')  # MindSpore中NPU使用cuda标识
            elif self.device == 'cuda':
                inputs = inputs.to('cuda')
            
            # 生成参数
            gen_kwargs = {
                "max_length": 1024,  # 适当减少长度以适应平台限制
                "do_sample": True, 
                "top_k": 1,
                "temperature": 0.7,
                "repetition_penalty": 1.1
            }
            
            # 生成回答
            with core.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
                outputs = outputs[:, inputs['input_ids'].shape[1]:]
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            return response.strip()
            
        except Exception as e:
            print(f"❌ 生成回答时出错: {e}")
            return f"抱歉，处理您的查询时遇到了问题：{str(e)}"


# ============ MQTT 服务处理器 ============
class DogExpertService:
    def __init__(self, expert_model):
        """
        初始化犬类专家服务
        
        Args:
            expert_model: DogExpertModel实例
        """
        self.expert_model = expert_model
        
        if MQTT_AVAILABLE:
            # 使用新版API避免DeprecationWarning
            try:
                self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            except AttributeError:
                # 兼容旧版本
                self.client = mqtt.Client()
            self.client.on_connect = self.on_connect
            self.client.on_message = self.on_message
        else:
            self.client = None
        
    def on_connect(self, client, userdata, flags, rc, *args):
        """MQTT连接回调"""
        if rc == 0:
            print("✅ 成功连接到MQTT代理")
            self.client.subscribe(INPUT_TOPIC)
            print(f"已订阅主题: {INPUT_TOPIC}")
        else:
            print(f"❌ 连接失败，错误代码: {rc}")
    
    def on_message(self, client, userdata, msg):
        """处理接收到的消息 - 🔥 适配云端代码格式"""
        if msg.topic == INPUT_TOPIC:
            try:
                # 解析JSON消息
                raw_payload = msg.payload.decode('utf-8')
                print(f"🔍 收到云端原始消息: {raw_payload}")
                
                message_data = json.loads(raw_payload)
                
                # 🔥 关键：提取云端发送的数据
                user_query = message_data.get('query', '')
                dog_breed = message_data.get('dog_breed', '')
                timestamp = message_data.get('timestamp', datetime.now().isoformat())
                query_hash = message_data.get('query_hash', '')  # 🔥 获取云端的查询哈希
                
                print(f"\n[{timestamp}] 收到云端查询:")
                print(f"查询哈希: {query_hash[:8] if query_hash else '未提供'}...")
                print(f"狗狗品种: {dog_breed if dog_breed else '未识别'}")
                print(f"用户问题: {user_query}")
                
                if not user_query:
                    print("❌ 查询内容为空")
                    return
                
                # 🔥 如果云端没有提供哈希，自己生成一个（兼容性处理）
                if not query_hash:
                    query_context = f"{user_query}|{dog_breed or ''}"
                    query_hash = hashlib.md5(query_context.encode('utf-8')).hexdigest()
                    print(f"⚠️ 云端未提供哈希，自动生成: {query_hash[:8]}...")
                
                print("🤔 专家正在分析...")
                
                # 生成专家建议
                response = self.expert_model.generate_response(dog_breed, user_query)
                
                # 🔥 构造适配云端的返回消息格式（简化版）
                result_data = {
                    'timestamp': datetime.now().isoformat(),
                    'query_hash': query_hash,  # 🔥 确保返回查询哈希
                    'input': {
                        'query': user_query,
                        'dog_breed': dog_breed or ""
                    },
                    'expert_advice': response
                }
                
                # 发布结果到云端
                result_json = json.dumps(result_data, ensure_ascii=False, indent=2)
                
                print(f"📤 准备发送结果到云端...")
                print(f"🔍 返回的哈希: {query_hash[:8]}...")
                
                publish_result = self.client.publish(OUTPUT_TOPIC, result_json, qos=1)
                
                if publish_result.rc == 0:
                    print(f"✅ 结果已发布到: {OUTPUT_TOPIC}")
                    print(f"专家建议: {response[:100]}{'...' if len(response) > 100 else ''}")
                else:
                    print(f"❌ 发布失败，错误代码: {publish_result.rc}")
                
            except json.JSONDecodeError as e:
                print(f"❌ 消息格式错误，应为JSON格式: {e}")
                print(f"原始消息: {msg.payload.decode('utf-8')}")
            except Exception as e:
                print(f"❌ 处理消息时出错: {e}")
                import traceback
                print(f"错误详情: {traceback.format_exc()}")
    
    def start_mqtt_service(self):
        """启动MQTT服务"""
        if not MQTT_AVAILABLE:
            print("❌ MQTT不可用，请安装 paho-mqtt 库")
            return False
            
        if not MQTT_BROKER:
            print("❌ 请在代码中设置MQTT_BROKER地址")
            return False
        
        print(f"🔗 正在连接到MQTT代理 {MQTT_BROKER}:{MQTT_PORT}")
        print("⏳ 请稍等...")
        
        try:
            # 测试网络连接
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(10)  # 10秒超时
            result = sock.connect_ex((MQTT_BROKER, MQTT_PORT))
            sock.close()
            
            if result != 0:
                print(f"❌ 网络连接失败: 无法连接到 {MQTT_BROKER}:{MQTT_PORT}")
                print("💡 请检查:")
                print("   1. 网络连接是否正常")
                print("   2. MQTT代理是否运行")
                print("   3. 防火墙设置")
                print("   4. MQTT_BROKER地址是否正确")
                return False
            
            print("✅ 网络连接正常，正在建立MQTT连接...")
            
            # 设置连接参数
            self.client.connect(MQTT_BROKER, MQTT_PORT, 60)
            print("🚀 犬类专家服务启动中...")
            print("📡 等待云端MQTT消息... (按Ctrl+C停止)")
            print(f"📥 监听主题: {INPUT_TOPIC}")
            print(f"📤 响应主题: {OUTPUT_TOPIC}")
            
            self.client.loop_forever()
            
        except KeyboardInterrupt:
            print("\n🛑 服务被用户停止")
            return True
        except socket.timeout:
            print("❌ 连接超时: MQTT代理可能未响应")
            print("💡 建议:")
            print("   1. 检查MQTT代理是否正在运行")
            print("   2. 尝试使用其他MQTT客户端工具测试")
            print("   3. 检查网络延迟")
            return False
        except Exception as e:
            print(f"❌ 启动服务失败: {e}")
            print("💡 错误类型:", type(e).__name__)
            return False
    
    def interactive_mode(self):
        """交互式模式"""
        print("\n🐕 犬类疾病专家交互模式")
        print("输入 'quit' 退出程序")
        print("-" * 50)
        
        while True:
            try:
                print("\n请输入您的查询:")
                dog_breed = input("狗狗品种 (可选): ").strip()
                query = input("您的问题: ").strip()
                
                if query.lower() == 'quit':
                    break
                
                if not query:
                    print("问题不能为空，请重新输入")
                    continue
                
                print("\n🤔 专家正在思考...")
                response = self.expert_model.generate_response(dog_breed, query)
                
                print("\n" + "="*60)
                print("🩺 专家建议:")
                print("="*60)
                print(response)
                print("="*60)
                
            except KeyboardInterrupt:
                print("\n\n程序被用户中断")
                break
            except Exception as e:
                print(f"❌ 发生错误: {e}")
        
        print("再见！")


# ============ 主函数 ============
def main():
    print("🐕 犬类疾病专家服务 - 微调平台版本（适配云端MQTT）")
    print("=" * 60)
    
    # 模型路径配置
    model_path = '../DeepSeek-R1-Distill-Qwen-1.5B'
    lora_path = '../output_1.5bf/dog_expert_lora/checkpoint-21'
    
    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"❌ 找不到基础模型: {model_path}")
        return
    
    if not os.path.exists(lora_path):
        print(f"❌ 找不到LoRA权重: {lora_path}")
        return
    
    # 创建并加载专家模型
    print("📚 正在加载专家模型...")
    expert = DogExpertModel(model_path, lora_path)
    
    if not expert.load_model():
        print("❌ 模型加载失败")
        return
    
    # 创建服务
    service = DogExpertService(expert)
    
    # 选择运行模式
    print("\n请选择运行模式:")
    print("1. 💻 命令行交互模式")
    if MQTT_AVAILABLE:
        print("2. 🌐 MQTT服务模式")
    print("3. ❌ 退出")
    
    while True:
        try:
            choice = input("\n请选择 (1-3): ").strip()
            
            if choice == '1':
                print("\n启动命令行交互模式...")
                service.interactive_mode()
                break
            elif choice == '2' and MQTT_AVAILABLE:
                print("\n启动MQTT服务模式...")
                service.start_mqtt_service()
                break
            elif choice == '3':
                print("👋 退出程序")
                break
            else:
                print("❌ 无效选择")
        except KeyboardInterrupt:
            print("\n\n程序被中断")
            break


if __name__ == "__main__":
    main()
