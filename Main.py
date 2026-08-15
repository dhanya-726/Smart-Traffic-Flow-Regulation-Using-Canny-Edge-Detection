import streamlit as st
import numpy as np
import cv2
from PIL import Image
import torch
import time
from torchvision import transforms

from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights
)

from CannyEdgeDetector import *

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import easyocr
import difflib

# ---------------- EAST Model Loading Code ----------------
east_net = cv2.dnn.readNet(
"models/frozen_east_text_detection.pb"
)

# ---------------- Initialize Streamlit Session State ----------------
if 'uploaded_file_raw' not in st.session_state:
    st.session_state['uploaded_file_raw'] = None
    st.session_state['uploaded_image'] = None
    st.session_state['ambulance_detected'] = None
    st.session_state['canny_output'] = None
    st.session_state['traffic_density'] = None


# ---------------- Streamlit Setup ----------------

st.set_page_config(
    page_title="Smart Traffic Control",
    layout="centered"
)

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = \
r'C:\Program Files\Tesseract-OCR\tesseract.exe'


# EasyOCR
easyocr_reader = easyocr.Reader(['en'], gpu=False)


# ---------------- Model Loader ----------------

@st.cache_resource
def load_model():

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT

    model = ssdlite320_mobilenet_v3_large(
        weights=weights
    )

    model.eval()

    return model


model = load_model()


# ---------------- Ambulance Text Check ----------------

def is_ambulance_text(text):

    text = text.upper()

    words = text.split()

    for word in words:

        word_clean = ''.join(
            filter(str.isalpha, word)
        )

        if 5 <= len(word_clean) <= 10:

            if difflib.get_close_matches(
                word_clean,
                ["AMBULANCE"],
                cutoff=0.7
            ):
                return True

            if difflib.get_close_matches(
                word_clean[::-1],
                ["AMBULANCE"],
                cutoff=0.7
            ):
                return True

    return False


# ---------------- OCR ----------------

def ocr_pytesseract(image):

    return pytesseract.image_to_string(
        image,
        config=r'--oem 3 --psm 6'
    )


def ocr_easyocr(image, conf_threshold=0.3):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    results = easyocr_reader.readtext(rgb)

    filtered_texts = [
        res[1]
        for res in results
        if res[2] > conf_threshold
    ]

    return " ".join(filtered_texts)


def detect_text_regions_east(image):

    orig = image.copy()

    (H, W) = image.shape[:2]

    newW, newH = (320, 320)

    rW = W / float(newW)
    rH = H / float(newH)

    image = cv2.resize(image, (newW, newH))

    blob = cv2.dnn.blobFromImage(
        image,
        1.0,
        (newW, newH),
        (123.68, 116.78, 103.94),
        swapRB=True,
        crop=False
    )

    east_net.setInput(blob)

    layerNames = [
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3",
    ]

    scores, geometry = east_net.forward(layerNames)

    boxes = []

    for y in range(scores.shape[2]):

        for x in range(scores.shape[3]):

            if scores[0, 0, y, x] < 0.5:
                continue

            offsetX = x * 4.0
            offsetY = y * 4.0

            angle = geometry[0, 4, y, x]
            cos = np.cos(angle)
            sin = np.sin(angle)

            h = geometry[0, 0, y, x] + geometry[0, 2, y, x]
            w = geometry[0, 1, y, x] + geometry[0, 3, y, x]

            endX = int(offsetX + (cos * w) + (sin * h))
            endY = int(offsetY - (sin * w) + (cos * h))

            startX = int(endX - w)
            startY = int(endY - h)

            boxes.append((startX, startY, endX, endY))

    return boxes


# ---------------- EAST OCR ----------------

def detect_text_with_east_and_ocr(crop):

    detected_texts = []

    text_boxes = detect_text_regions_east(crop)

    for (startX, startY, endX, endY) in text_boxes:

        startX = max(0, startX)
        startY = max(0, startY)

        endX = min(crop.shape[1], endX)
        endY = min(crop.shape[0], endY)

        roi = crop[
            startY:endY,
            startX:endX
        ]

        text_pt = ocr_pytesseract(roi)

        text_eo = ocr_easyocr(roi)

        combined = text_pt + " " + text_eo

        if is_ambulance_text(combined):

            return combined

        detected_texts.append(combined)

    return " ".join(detected_texts)


# ---------------- Canny ----------------

def apply_canny(image):

    gray_img = np.dot(
        np.array(image)[..., :3],
        [0.2989, 0.5870, 0.1140]  # Greyscale conversion
    )

    edge = CannyEdgeDetector(
        [gray_img],
        sigma=1.4,
        kernel_size=5,
        lowthreshold=0.09,
        highthreshold=0.20,
        weak_pixel=100
    )

    processed = edge.detect()[0]

    return (
        processed /
        processed.max() * 255
    ).astype(np.uint8)


def count_white_pixels(img):

    return np.sum(img == 255)  #Count no. of white pixels


# ---------------- Streamlit UI ----------------

st.title(
"Density-Based Smart Traffic Control System"
)

st.sidebar.title("Console Logs")


uploaded_file = st.file_uploader(
"Upload a Traffic Image",
type=["jpg", "jpeg", "png"]
)


# Session state safety

if 'uploaded_image' not in st.session_state:

    st.session_state['uploaded_image'] = None
    st.session_state['ambulance_detected'] = None
    st.session_state['canny_output'] = None
    st.session_state['traffic_density'] = None


if uploaded_file:
    # ADDED .convert("RGB") to fix the RuntimeError (4-channel vs 3-channel)
    st.session_state['uploaded_image'] = \
        Image.open(uploaded_file).convert("RGB")

# ---------------- Main Workflow ----------------

if st.session_state['uploaded_image']:

    image = st.session_state['uploaded_image']

    st.image(
        image,
        caption="Uploaded Image",
        use_column_width=True
    )

    if st.button("Detect Ambulance"):
        with st.spinner("Analyzing image for emergency vehicles..."):
            # 1. Prepare the image for the SSD Model
            # Convert PIL to Tensor and add batch dimension
            transform = transforms.Compose([transforms.ToTensor()])
            img_tensor = transform(image).unsqueeze(0)

            # 2. Run the SSD Model
            with torch.no_grad():
                predictions = model(img_tensor)

            # 3. Define classes we care about (COCO: 3 is car, 8 is truck/van)
            # You might need to adjust these IDs based on your specific model weights
            ambulance_found = False
            
            # 4. Check detections and run OCR on likely candidates
            # For a simpler test, we can also run OCR on a flipped version of the whole image:
            img_array = np.array(image)
            flipped_img = cv2.flip(img_array, 1) # Flip horizontally
            
            # Run OCR on both normal and flipped versions
            text_normal = ocr_easyocr(img_array)
            text_flipped = ocr_easyocr(flipped_img)
            
            combined_ocr_results = text_normal + " " + text_flipped

            if is_ambulance_text(combined_ocr_results):
                ambulance_found = True

            # 5. Update UI based on results
            st.session_state['ambulance_detected'] = ambulance_found

            if ambulance_found:
                st.success("🚨 AMBULANCE DETECTED! Prioritizing Green Light.")
                
            else:
                st.warning("No ambulance identified in the current frame.")

    if st.button("Run Canny Edge Detection"):

        progress_bar = st.progress(0)

        for percent_complete in range(100):

            time.sleep(0.01)

            progress_bar.progress(
                percent_complete + 1
            )

        canny_img = apply_canny(image)

        st.image(
            canny_img,
            caption="Canny Edge Output",
            use_column_width=True
        )

        st.session_state[
            'canny_output'
        ] = canny_img


    if st.button(
        "Analyze Traffic & Allocate Green Time"
    ):

        if st.session_state[
            'canny_output'
        ] is None:

            st.warning(
                "Please run Canny first."
            )

        else:

            img = st.session_state[
                'canny_output'
            ]

            white_pixels = count_white_pixels(img)

            img_area = img.shape[0] * img.shape[1]

            density = white_pixels / img_area

            st.session_state[
                'traffic_density'
            ] = density


            if density >= 0.18:

                level = "Very High"
                time_sec = 60

            elif density >= 0.14:

                level = "High"
                time_sec = 50

            elif density >= 0.10:

                level = "Moderate"
                time_sec = 40

            elif density >= 0.06:

                level = "Low"
                time_sec = 30

            else:

                level = "Very Low"
                time_sec = 20


            st.metric(
                label="Traffic Density",
                value=f"{density:.4f}",
                delta=level
            )

            st.metric(
                label="Green Light Time",
                value=f"{time_sec} seconds"
            )


# ---------------- Reset ----------------

if st.button("Reset All"):

    st.session_state.clear()

    st.rerun()