#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import datetime
import os
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
from tqdm import tqdm
import paho.mqtt.client as mqtt

from utils import draw_box, letterbox
from acllite_resource import AclLiteResource
from acllite_model import AclLiteModel
from acllite_imageproc import AclLiteImageProc
from acllite_image import AclLiteImage
from acllite_logger import log_error, log_info


# ============ MQTT CONFIG ============
MQTT_BROKER = ""
MQTT_PORT = 1883
IMAGE_TOPIC = "dog/input"
RESULT_TOPIC = "dog/output"


# ============ CLASS NAMES ============
CLASS_NAMES = [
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


# ============ YOLOv10 MODEL ============
class SampleYOLOV10(object):
    def __init__(self, model_path, model_width, model_height):
        self.model_path = model_path
        self.model_width = model_width
        self.model_height = model_height
        self.resource = None
        self.dvpp = None
        self.model = None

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
        results = []
        for i in range(self.output.shape[0]):
            confidence = self.output[i][4]
            if confidence > 0.5:
                label = int(self.output[i][5])
                class_name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Unknown({label})"
                results.append({"class": class_name, "confidence": float(confidence)})
        return results

    def release_resource(self):
        if self.resource: del self.resource
        if self.dvpp: del self.dvpp
        if self.model: del self.model


# ============ MQTT PROCESSOR ============
class MQTTImageProcessor:
    def __init__(self, model):
        self.client = mqtt.Client()
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.model = model

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("Connected to MQTT broker successfully.")
            self.client.subscribe(IMAGE_TOPIC)
            print(f"Subscribed to topic: {IMAGE_TOPIC}")
        else:
            print(f"Failed to connect. Error code: {rc}")

    def on_message(self, client, userdata, msg):
        if msg.topic == IMAGE_TOPIC:
            try:
                # 1. Decode Base64 image
                image_data = base64.b64decode(msg.payload)
                img = Image.open(BytesIO(image_data)).convert("RGB")
                frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

                # 2. Run inference
                self.model.preprocess(frame)
                self.model.infer()
                results = self.model.postprocess()

                # 3. Format result
                if not results:
                    result_str = "No objects detected."
                else:
                    result_str = "; ".join([r['class'] for r in results])


                print(f"Inference result: {result_str}")
                self.client.publish(RESULT_TOPIC, result_str)

            except Exception as e:
                print(f"Error while processing image: {e}")

    def start(self):
        self.client.connect(MQTT_BROKER, MQTT_PORT, 60)
        self.client.loop_forever()


# ============ MAIN ============
def main():
    model = SampleYOLOV10('./models/dog.om', 640, 640)
    model.init_resource()

    mqtt_processor = MQTTImageProcessor(model)
    mqtt_processor.start()


if __name__ == "__main__":
    main()
