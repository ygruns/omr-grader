import streamlit as st
import cv2
import numpy as np
import pandas as pd
import base64
import os
import io
import traceback # Added for debugging

# --- 1. SETUP ---
st.set_page_config(page_title="Yeshiva OMR Debugger", layout="wide")
LOGO_PATH = "BY-logo.png"

# --- 2. SESSION STATE ---
if 'answer_key' not in st.session_state:
    st.session_state.answer_key = {i: 'A' for i in range(1, 21)}
if 'pdf_col_count' not in st.session_state:
    st.session_state.pdf_col_count = 2

# --- 3. UTILS ---
def get_image_base64(path):
    if not os.path.exists(path): return ""
    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def grab_contours(cnts_tuple, location_name="Unknown"):
    """Safely extracts contours from the OpenCV return tuple."""
    st.write(f"🔍 Debug ({location_name}): cv2.findContours returned {len(cnts_tuple)} values.")
    
    if len(cnts_tuple) == 2:
        return cnts_tuple[0]
    elif len(cnts_tuple) == 3:
        return cnts_tuple[1]
    else:
        st.error(f"❌ Critical OpenCV Error at {location_name}: findContours returned {len(cnts_tuple)} items!")
        return []

def smart_orientation_correction(img):
    st.write("🔹 Checking Orientation...")
    h, w = img.shape[:2]
    small = cv2.resize(img, (800, int(800 * h / w)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    
    # Horiz
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 3))
    h_detect = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel, iterations=1)
    
    # DEBUG POINT 1
    raw_h = cv2.findContours(h_detect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_cnts = grab_contours(raw_h, "Orientation-Horiz")
    
    max_h_len = 0
    h_y = -1
    for c in h_cnts:
        (x, y, cw, ch) = cv2.boundingRect(c)
        if cw > max_h_len:
            max_h_len = cw
            h_y = y + (ch // 2)

    # Vert
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 100))
    v_detect = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel, iterations=1)
    
    # DEBUG POINT 2
    raw_v = cv2.findContours(v_detect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    v_cnts = grab_contours(raw_v, "Orientation-Vert")
    
    max_v_len = 0
    v_x = -1
    for c in v_cnts:
        (x, y, cw, ch) = cv2.boundingRect(c)
        if ch > max_v_len:
            max_v_len = ch
            v_x = x + (cw // 2)

    sh, sw = small.shape
    if max_h_len > max_v_len:
        if h_y > sh * 0.7: 
            st.write("🔄 Detected Upside Down. Rotating.")
            return cv2.rotate(img, cv2.ROTATE_180)
    elif max_v_len > max_h_len:
        if v_x < sw * 0.3:
            st.write("🔄 Detected Left-Sideways. Rotating CW.")
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif v_x > sw * 0.7:
            st.write("🔄 Detected Right-Sideways. Rotating CCW.")
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
    if w > h:
        st.write("🔄 Detected Landscape dimensions. Rotating Standard.")
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        
    st.write("✅ Orientation looks okay.")
    return img

def mask_header_region(thresh_img):
    st.write("🔹 Masking Header...")
    h, w = thresh_img.shape
    scan_h = int(h * 0.35)
    roi = thresh_img[0:scan_h, :]
    
    anchor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (150, 4))
    detected_lines = cv2.morphologyEx(roi, cv2.MORPH_OPEN, anchor_kernel, iterations=1)
    
    # DEBUG POINT 3
    raw_lines = cv2.findContours(detected_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = grab_contours(raw_lines, "Header-Mask")
    
    anchor_y = 0
    found_anchor = False
    current_lowest = 0
    
    for c in cnts:
        (x, y, cw, ch) = cv2.boundingRect(c)
        if cw > w * 0.75: 
            if (y + ch) > current_lowest:
                current_lowest = y + ch
                found_anchor = True

    if found_anchor:
        st.write(f"✅ Found Anchor Line at Y={current_lowest}")
        anchor_y = current_lowest + 8
    else:
        st.write("⚠️ No Anchor Line found. Using fallback.")
        anchor_y = int(h * 0.25) 
        
    masked_img = thresh_img.copy()
    masked_img[0:anchor_y, :] = 0
    return masked_img, anchor_y

# --- MAIN LOGIC (Reduced for Debug) ---
def debug_grade_process(image_file, q_count):
    try:
        st.write("🔹 Loading Image...")
        file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        
        # 1. Orientation
        img = smart_orientation_correction(img)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

        # 2. Masking
        masked_thresh, header_y = mask_header_region(thresh)

        # 3. Main Contours
        st.write("🔹 Finding Main Contours...")
        raw_cnts = cv2.findContours(masked_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = grab_contours(raw_cnts, "Main-Grid-Search")
        
        candidates = []
        for c in cnts:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)
            if len(approx) == 4:
                (x, y, w, h) = cv2.boundingRect(approx)
                ar = w / float(h)
                if w > 40 and h > 10 and 2.0 <= ar <= 8.0:
                    candidates.append(approx)
        
        st.write(f"✅ Found {len(candidates)} potential box candidates.")
        
        if not candidates:
            st.error("❌ No boxes found! Check image quality.")
            st.image(masked_thresh, caption="What the computer saw", channels="GRAY")
            return
            
        st.success("✅ Success! The pipeline didn't crash.")
        st.balloons()

    except Exception as e:
        st.error("💥 CRASH DETECTED")
        st.exception(e) # This prints the full stack trace

# --- UI ---
st.title("🐞 Debug Mode")
st.write("Upload an image. If it crashes, send me the traceback below.")

f = st.file_uploader("Upload Image", type=['jpg','png','jpeg'])
if f:
    debug_grade_process(f, 20)
