#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import datetime
import os
import numpy as np
import cv2
from utils import draw_box, letterbox
from tqdm import tqdm

from acllite_resource import AclLiteResource
from acllite_model import AclLiteModel
from acllite_imageproc import AclLiteImageProc
from acllite_image import AclLiteImage
from acllite_logger import log_error, log_info


# Custom dataset class names (Stanford Dogs 120 classes)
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


class SampleYOLOV10(object):
    """Load the model, and do preprocess, inference, and postprocess."""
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
        return self.input_tensor, self.ratio, self.dw, self.dh

    def infer(self):
        self.output = self.model.execute([self.input_tensor])
        self.output = np.squeeze(self.output[0])
        return self.output
    
    def postprocess(self):
        result = []
        for i in range(self.output.shape[0]):
            confidence = self.output[i][4]
            if confidence > 0.5:
                label = int(self.output[i][5])
                xmin = int((self.output[i][0] - int(round(self.dw - 0.1))) / self.ratio[0])
                ymin = int((self.output[i][1] - int(round(self.dh - 0.1))) / self.ratio[1])
                xmax = int((self.output[i][2] - int(round(self.dw + 0.1))) / self.ratio[0])
                ymax = int((self.output[i][3] - int(round(self.dh + 0.1))) / self.ratio[1])
                result.append([xmin, ymin, xmax, ymax, confidence, label])
        return result

    def release_resource(self):
        if self.resource:
            del self.resource
        if self.dvpp:
            del self.dvpp
        if self.model:
            del self.model


def draw_labeled_box(frame, box, confidence, label_id):
    """Draw bounding box with class name and confidence on the frame."""
    xmin, ymin, xmax, ymax = box
    # just call original draw_box (which already shows label)
    draw_box(frame, [xmin, ymin, xmax, ymax], confidence, label_id)



def image_infer(img_path, model, output_folder):
    frame = cv2.imread(img_path)
    model.preprocess(frame)
    model.infer()
    result = model.postprocess()
    
    print("\n=== Inference Results (Image) ===")
    if not result:
        print("No objects detected.")
    else:
        for xmin, ymin, xmax, ymax, confidence, label in result:
            class_name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Unknown({label})"
            print(f"Class: {class_name}, Confidence: {confidence:.2f}, "
                  f"Coords: ({xmin},{ymin},{xmax},{ymax})")
            draw_labeled_box(frame, [xmin, ymin, xmax, ymax], confidence, label)

    timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    output_path = os.path.join(output_folder, f'{os.path.splitext(os.path.basename(img_path))[0]}-{timestamp}.jpg')
    cv2.imwrite(output_path, frame)
    print(f"Result saved to: {output_path}")


def video_infer(video_path, model, output_folder):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("Error opening video file")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    output_path = os.path.join(output_folder, f'output-{timestamp}.mp4')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("\n=== Inference Results (Video) ===")
    with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            model.preprocess(frame)
            model.infer()
            result = model.postprocess()

            for xmin, ymin, xmax, ymax, confidence, label in result:
                class_name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Unknown({label})"
                print(f"Class: {class_name}, Confidence: {confidence:.2f}, "
                      f"Coords: ({xmin},{ymin},{xmax},{ymax})")
                draw_labeled_box(frame, [xmin, ymin, xmax, ymax], confidence, label)

            out.write(frame)
            pbar.update(1)

    cap.release()
    out.release()
    print(f"Video result saved to: {output_path}")


def camera_infer(model, output_folder):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        log_error("Error: Could not open webcam.")
        return
    
    print("\n=== Inference Results (Camera) ===")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                log_error("Failed to capture image from camera")
                break
            model.preprocess(frame)
            model.infer()
            result = model.postprocess()
            
            for xmin, ymin, xmax, ymax, confidence, label in result:
                class_name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Unknown({label})"
                print(f"Class: {class_name}, Confidence: {confidence:.2f}, "
                      f"Coords: ({xmin},{ymin},{xmax},{ymax})")
                draw_labeled_box(frame, [xmin, ymin, xmax, ymax], confidence, label)

            cv2.imshow("YOLOv10 Real-Time Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except Exception as e:
        log_error(f"Error during camera inference: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    input_folder = 'data'
    output_folder = 'outputs'
    os.makedirs(output_folder, exist_ok=True)

    model = SampleYOLOV10('./models/dog.om', 640, 640)
    model.init_resource()

    mode = "image"  # "image" / "video" / "camera"
    if mode == "image":
        image_path = os.path.join(input_folder, 'dog.jpg')
        image_infer(image_path, model, output_folder)
    elif mode == "video":
        video_path = os.path.join(input_folder, 'test.mp4')
        video_infer(video_path, model, output_folder)
    elif mode == "camera":
        camera_infer(model, output_folder)
    else:
        print('Input mode is incorrect.')

    model.release_resource()


if __name__ == '__main__':
    main()
