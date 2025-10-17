from ultralytics import YOLO
import cv2
 
# 加载预训练的YOLO模型
model = YOLO("./models/yolov10n.pt")  
 
# 打开摄像头（0表示默认摄像头，如果有多个摄像头可以尝试1, 2等）
cap = cv2.VideoCapture(0)
 
# 设置摄像头分辨率（可选）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
 
while True:
    # 读取摄像头帧
    success, frame = cap.read()
    
    if not success:
        print("无法获取摄像头画面")
        break
    
    # 对当前帧进行推理
    results = model(frame)
    
    # 在帧上绘制检测结果
    annotated_frame = results[0].plot()  # 绘制边界框和标签
    
    # 显示结果
    cv2.imshow("YOLO Real-Time Detection", annotated_frame)
    
    # 按'q'键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
 
# 释放资源
cap.release()
cv2.destroyAllWindows()