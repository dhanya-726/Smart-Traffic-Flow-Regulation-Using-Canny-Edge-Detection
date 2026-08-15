# Smart Traffic Flow Regulation Using Canny Edge Detection

A Streamlit application that estimates real-time traffic density from a single
traffic-camera image using a custom Canny edge detection pipeline, and
dynamically allocates green-signal time based on that density. The system
also detects ambulances / emergency vehicles in the frame (via SSDLite
object detection + EAST text detection + OCR) and prioritizes them with a
green-light override.

## How it works

1. **Upload** a traffic image through the Streamlit UI.
2. **Ambulance detection** — the image (and a horizontally flipped copy) is
   scanned for vehicles/text using EAST text detection plus Tesseract and
   EasyOCR; a fuzzy string match (`difflib`) checks for the word "AMBULANCE"
   even if it's mirrored or slightly misread.
3. **Canny edge detection** — a from-scratch implementation
   (`CannyEdgeDetector.py`) is used instead of `cv2.Canny`: Gaussian
   smoothing → Sobel gradients → non-maximum suppression → double
   thresholding → edge-tracking by hysteresis.
4. **Traffic density estimation** — the fraction of white (edge) pixels in
   the Canny output is used as a proxy for vehicle density.
5. **Green time allocation** — density is bucketed into 5 levels (Very Low →
   Very High), each mapped to a green-light duration (20s–60s).
   
