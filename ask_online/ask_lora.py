#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
犬类疾病专家服务 - MQTT版本
基于MindNLP的犬类疾病专家MQTT服务
"""
import json
import os
import socket
import mindspore
from mindnlp.transformers import AutoModelForCausalLM, AutoTokenizer
from datetime import datetime
import logging
import gc
import re
from threading import Thread
import queue

# 设置日志记录
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置环境变量
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("⚠️  MQTT库未安装，仅支持命令行交互模式")

# ============ MQTT 配置 ============
MQTT_BROKER = ""
MQTT_PORT = 1883

INPUT_TOPIC = "dog/expert/input"    # 接收查询的主题
OUTPUT_TOPIC = "dog/expert/output"  # 发送建议的主题

# ============ 犬类专家模型 ============
class DogExpertModel:
    def __init__(self, model_path):
        """
        初始化犬类专家模型
        
        Args:
            model_path: 模型路径
        """
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        
        # 系统提示词，明确要求直接回答
        self.system_prompt = "现在你要扮演一名专业的犬类疾病与寄生虫防治专家，提供准确专业的兽医建议。请用中文直接回答问题，不要展示思考过程，只提供最终的专业建议。"
        
    def load_model(self):
        """加载模型和tokenizer"""
        try:
            print("正在加载tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, 
                ms_dtype=mindspore.float16
            )
            
            # 设置 pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            print("正在加载模型...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, 
                ms_dtype=mindspore.float16,
                low_cpu_mem_usage=True
            )
            
            print("✅ 模型加载完成！")
            return True
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return False
    
    def clean_response(self, text):
        """清理响应文本，移除思考过程标记"""
        # 移除常见的思考过程标记
        patterns = [
            r'<think>.*?</think>',
            r'<thinking>.*?</thinking>',
            r'让我想想.*?(?=\n|$)',
            r'思考：.*?(?=\n|$)',
            r'分析：.*?(?=\n|$)',
            r'我需要.*?(?=\n|$)',
            r'首先.*?其次.*?最后',
        ]
        
        cleaned_text = text
        for pattern in patterns:
            cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.DOTALL | re.IGNORECASE)
        
        # 清理多余的空行
        cleaned_text = re.sub(r'\n\s*\n', '\n\n', cleaned_text)
        cleaned_text = cleaned_text.strip()
        
        return cleaned_text
    
    def build_input_from_query(self, dog_breed, user_query):
        """构建输入消息"""
        # 如果有品种信息，整合到查询中
        if dog_breed and dog_breed.strip() and dog_breed != "未检测到":
            query = f"关于{dog_breed}品种的狗狗：{user_query}"
        else:
            query = user_query
            
        messages = [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': query}
        ]
        return messages
    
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
            # 添加内存清理
            gc.collect()
            
            # 构建输入消息
            messages = self.build_input_from_query(dog_breed, user_query)
            
            # 先获取文本格式的输入
            input_text = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False  # 先不分词，获取文本
            )
            
            # 然后分词并创建张量，同时获取 attention_mask
            inputs = self.tokenizer(
                input_text,
                return_tensors="ms",
                padding=True,
                truncation=True,
                max_length=1024
            )
            
            input_ids = inputs['input_ids']
            attention_mask = inputs['attention_mask']
            
            # 生成参数
            generate_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=128,  # 减少生成长度
                do_sample=True,
                top_p=0.8,
                temperature=0.05,  # 降低温度，减少创造性
                num_beams=1,
                repetition_penalty=1.1,
                use_cache=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            # 生成回答（MindSpore推理时默认不计算梯度）
            outputs = self.model.generate(**generate_kwargs)
            # 只取新生成的部分
            new_tokens = outputs[:, input_ids.shape[1]:]
            response = self.tokenizer.decode(new_tokens[0], skip_special_tokens=True)
            
            # 清理响应
            cleaned_response = self.clean_response(response)
            
            print("✅ 回答生成成功！")
            return cleaned_response.strip()
            
        except Exception as e:
            logger.error(f"生成回答时出错: {e}")
            return f"抱歉，处理您的查询时遇到了问题。错误信息：{str(e)[:200]}..."
        finally:
            # 添加内存清理
            gc.collect()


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
        """处理接收到的消息"""
        if msg.topic == INPUT_TOPIC:
            try:
                # 解析JSON消息
                message_data = json.loads(msg.payload.decode('utf-8'))
                
                # 🔥 提取数据，包括 query_hash
                user_query = message_data.get('query', '')
                dog_breed = message_data.get('dog_breed', '')
                query_hash = message_data.get('query_hash', '')  # 🔥 获取客户端发送的哈希
                timestamp = message_data.get('timestamp', datetime.now().isoformat())
                
                print(f"\n[{timestamp}] 收到查询:")
                print(f"🔍 查询哈希: {query_hash[:8] if query_hash else '未提供'}...")  # 🔥 显示哈希（截取前8位）
                print(f"🐕 狗狗品种: {dog_breed if dog_breed else '未指定'}")
                print(f"❓ 用户问题: {user_query}")
                
                # 生成专家建议
                print("🤔 正在生成专家建议...")
                response = self.expert_model.generate_response(dog_breed, user_query)
                
                # 🔥 构造返回消息，包含 query_hash
                result_data = {
                    'timestamp': datetime.now().isoformat(),
                    'query_hash': query_hash,  # 🔥 添加查询哈希，原样返回给客户端
                    'input': {
                        'query': user_query,
                        'dog_breed': dog_breed
                    },
                    'expert_advice': response
                }
                
                # 发布结果 - 添加更多调试信息
                result_json = json.dumps(result_data, ensure_ascii=False, indent=2)
                print(f"\n📤 准备发布消息到主题: {OUTPUT_TOPIC}")
                print(f"🔍 返回哈希: {query_hash[:8] if query_hash else '无'}...")  # 🔥 显示返回的哈希
                print(f"📝 消息长度: {len(result_json)} 字符")
                print(f"📄 消息预览: {result_json[:200]}...")
                
                # 发布消息并获取消息ID
                msg_info = self.client.publish(OUTPUT_TOPIC, result_json, qos=1)  # 使用QoS 1确保送达
                print(f"📨 消息ID: {msg_info.mid}, 发布状态: {'成功' if msg_info.rc == 0 else '失败'}")
                
                print(f"\n🩺 专家建议: {response}")
                print(f"✅ 结果已发布到: {OUTPUT_TOPIC}")
                print("-" * 80)  # 分隔线，便于区分不同的查询
                
            except json.JSONDecodeError as e:
                print(f"❌ 消息格式错误: {e}")
                print(f"📄 原始消息: {msg.payload.decode('utf-8')}")
            except Exception as e:
                print(f"❌ 处理消息时出错: {e}")
                import traceback
                traceback.print_exc()
    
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
            # 直接连接到MQTT代理
            self.client.connect(MQTT_BROKER, MQTT_PORT, 60)
            print("🚀 犬类专家服务启动中...")
            print("📡 等待MQTT消息... (按Ctrl+C停止)")
            print("🔍 支持 query_hash 匹配，确保消息正确缓存")  # 🔥 提示支持哈希匹配
            print("-" * 80)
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
    print("🐕 犬类疾病专家服务 - MQTT版本 (支持query_hash)")  # 🔥 更新标题
    print("=" * 50)
    
    # 模型路径配置
    model_path = "../ask/DeepSeek-R1-Distill-Qwen-1.5B"
    
    # 检查模型文件
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型: {model_path}")
        return
    
    # 创建并加载专家模型
    print("📚 正在加载专家模型...")
    expert = DogExpertModel(model_path)
    
    if not expert.load_model():
        print("❌ 模型加载失败")
        return
    
    # 创建服务
    service = DogExpertService(expert)
    
    # 选择运行模式
    print("\n请选择运行模式:")
    print("1. 💻 命令行交互模式")
    if MQTT_AVAILABLE:
        print("2. 🌐 MQTT服务模式 (支持query_hash缓存)")  # 🔥 更新描述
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