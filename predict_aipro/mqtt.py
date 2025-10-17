#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import json
import base64
import numpy as np
from io import BytesIO
from PIL import Image
import paho.mqtt.client as mqtt
import datetime

from utils import draw_box, letterbox
from acllite_resource import AclLiteResource
from acllite_model import AclLiteModel
from acllite_imageproc import AclLiteImageProc
from acllite_logger import log_error, log_info


# ================== YOLOv10 ������ ==================
class SampleYOLOV10(object):
    def __init__(self, model_path, model_width, model_height):
        self.model_path = model_path
        self.model_width = model_width
        self.model_height = model_height
        self.resource, self.dvpp, self.model = None, None, None

    def init_resource(self):
        try:
            self.resource = AclLiteResource()
            self.resource.init()
            self.dvpp = AclLiteImageProc(self.resource)
            self.model = AclLiteModel(self.model_path)
        except Exception as e:
            log_error(f"Failed to initialize resources: {e}")

    def preprocess(self, image):
        image, self.ratio, self.dw, self.dh = letterbox(image, new_shape=(self.model_width, self.model_height))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = np.transpose(image, (2, 0, 1))
        image = image.astype(np.float32) / 255.0
        self.input_tensor = np.expand_dims(image, axis=0)
        return self.input_tensor

    def infer(self):
        self.output = self.model.execute([self.input_tensor])
        self.output = np.squeeze(self.output[0])
        return self.output

    def postprocess(self):
        result = []
        for i in range(self.output.shape[0]):
            confidence = self.output[i][4]
            if confidence > 0.5:  # ��ֵ
                label = int(self.output[i][5])
                xmin = int((self.output[i][0] - self.dw) / self.ratio[0])
                ymin = int((self.output[i][1] - self.dh) / self.ratio[1])
                xmax = int((self.output[i][2] - self.dw) / self.ratio[0])
                ymax = int((self.output[i][3] - self.dh) / self.ratio[1])
                result.append([xmin, ymin, xmax, ymax, float(confidence), label])
        return result

    def release_resource(self):
        if self.resource: del self.resource
        if self.dvpp: del self.dvpp
        if self.model: del self.model


# ================== MQTT ����� ==================
MQTT_BROKER = ""
MQTT_PORT = 1883
IMAGE_TOPIC = "dog/input"
RESULT_TOPIC = "dog/output"


class MQTTYOLOServer:
    def __init__(self, model):
        self.model = model
        self.client = mqtt.Client()
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("�����ӵ�MQTT������")
            self.client.subscribe(IMAGE_TOPIC)
            print(f"�Ѷ�������: {IMAGE_TOPIC}")
        else:
            print(f"����ʧ��, �������: {rc}")

    def on_message(self, client, userdata, msg):
        if msg.topic == IMAGE_TOPIC:
            try:
                # 1. ����ͼƬ
                image_data = base64.b64decode(msg.payload)
                image = Image.open(BytesIO(image_data)).convert("RGB")
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

                # 2. ����
                self.model.preprocess(frame)
                self.model.infer()
                results = self.model.postprocess()

                # 3. �����������
                result_dict = {
                    "detections": [
                        {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                         "confidence": conf, "label": label}
                        for xmin, ymin, xmax, ymax, conf, label in results
                    ],
                    "timestamp": datetime.datetime.now().isoformat()
                }
                self.client.publish(RESULT_TOPIC, json.dumps(result_dict, ensure_ascii=False).encode("utf-8"))
                print(f"��������ѷ����� {RESULT_TOPIC}")

            except Exception as e:
                print(f"ͼƬ����ʧ��: {e}")

    def run(self):
        self.client.connect(MQTT_BROKER, MQTT_PORT, 60)
        self.client.loop_forever()


# ================== ��������� ==================
if __name__ == "__main__":
    model = SampleYOLOV10("./dog.om", 640, 640)
    model.init_resource()
    server = MQTTYOLOServer(model)
    server.run()
