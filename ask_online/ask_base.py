import gradio as gr
import mindspore
from mindnlp.transformers import AutoModelForCausalLM, AutoTokenizer
from mindnlp.transformers import TextIteratorStreamer
from threading import Thread
import queue
import logging
import gc

# 设置日志记录
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load the tokenizer and model from MindNLP.
tokenizer = AutoTokenizer.from_pretrained("../ask/DeepSeek-R1-Distill-Qwen-1.5B", ms_dtype=mindspore.float16)

# 设置 pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    "../ask/DeepSeek-R1-Distill-Qwen-1.5B", 
    ms_dtype=mindspore.float16,
    low_cpu_mem_usage=True
)

# 修改系统提示词为犬类疾病专家
system_prompt = "现在你要扮演一名专业的犬类疾病与寄生虫防治专家，提供准确专业的兽医建议。请用中文回答问题，并提供详细、专业且实用的建议。"

def build_input_from_chat_history(chat_history, msg: str):
    messages = [{'role': 'system', 'content': system_prompt}]
    for user_msg, ai_msg in chat_history:
        messages.append({'role': 'user', 'content': user_msg})
        messages.append({'role': 'assistant', 'content': ai_msg})
    messages.append({'role': 'user', 'content': msg})
    return messages

# Function to generate model predictions.
def predict(message, history):
    # 添加内存清理
    gc.collect()
    
    history_transformer_format = history + [[message, ""]]

    # Formatting the input for the model.
    messages = build_input_from_chat_history(history, message)
    
    # 先获取文本格式的输入
    input_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False  # 先不分词，获取文本
    )
    
    # 然后分词并创建张量，同时获取 attention_mask
    inputs = tokenizer(
        input_text,
        return_tensors="ms",
        padding=True,
        truncation=True,
        max_length=1024
    )
    
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']  # 获取 attention_mask
    
    # 创建 TextIteratorStreamer 并设置更长的超时时间
    streamer = TextIteratorStreamer(
        tokenizer, 
        timeout=600,
        skip_prompt=True, 
        skip_special_tokens=True
    )
    
    generate_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,  # 添加 attention_mask
        streamer=streamer,
        max_new_tokens=256,
        do_sample=True,
        top_p=0.9,
        temperature=0.1,
        num_beams=1,
        repetition_penalty=1.2,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    
    # 启动生成线程
    t = Thread(target=model.generate, kwargs=generate_kwargs)
    t.start()
    
    partial_message = ""
    try:
        # 使用异常处理来捕获超时错误
        for new_token in streamer:
            partial_message += new_token
            if '</s>' in partial_message or '<|im_end|>' in partial_message:
                break
            yield partial_message
    except queue.Empty:
        # 处理超时异常
        logger.warning("TextIteratorStreamer timeout occurred")
        if partial_message:
            yield partial_message + "\n\n[注意：生成可能因超时而不完整]"
        else:
            yield "抱歉，生成超时。请尝试缩短问题或重新提问。"
    except Exception as e:
        logger.error(f"Generation error: {e}")
        yield f"生成过程中出现错误：{str(e)}"
    finally:
        # 确保线程正常结束
        if t.is_alive():
            t.join(timeout=5)
        # 添加内存清理
        gc.collect()

# Setting up the Gradio chat interface with queue enabled
interface = gr.ChatInterface(
    predict,
    title="犬类疾病专家助手",
    description="专业的犬类疾病与寄生虫防治专家，为您的爱犬健康提供专业建议",
    examples=[
        '我的狗狗最近食欲不振，可能是什么原因？',
        '如何预防狗狗的寄生虫感染？',
        '狗狗疫苗接种的时间安排是怎样的？',
        '狗狗拉肚子应该怎么处理？',
        '如何判断狗狗是否感染了跳蚤？'
    ]
)

# 启用队列并启动界面
interface.queue(max_size=10)
interface.launch(
    share=False,
    server_name="127.0.0.1", 
    server_port=7860
)
