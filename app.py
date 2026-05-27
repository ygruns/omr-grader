import streamlit as st
import cv2
import numpy as np
import pandas as pd
import base64
import os
import io
import math

# Optional: Import ReportLab for PDF generation
try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# --- 1. CONFIGURATION & INITIALIZATION ---
st.set_page_config(page_title="Yeshiva OMR Grader", layout="wide")
LOGO_PATH = "BY-logo.png"
NOISE_FLOOR = 50  # min filled pixels to count a bubble as marked

if 'answer_key' not in st.session_state:
    st.session_state.answer_key = {i: 'A' for i in range(1, 48)}
if 'pdf_col_count' not in st.session_state:
    st.session_state.pdf_col_count = 2
if 'graded_data' not in st.session_state:
    st.session_state.graded_data = pd.DataFrame()

# --- 2. HELPER: PDF GENERATOR (V18 Layout) ---
def generate_pdf_sheet(total_questions, num_columns=2, class_name="", subject_name=""):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    
    margin_x = 15*mm
    top_y = height - margin_x
    
    # Aggressive spacing
    anchor_y = top_y - 50*mm
    grid_top_p1 = top_y - 75*mm
    grid_top_standard = top_y
    
    printable_width = width - (2 * margin_x)
    col_slot_width = printable_width / num_columns
    
    number_zone_w = col_slot_width * 0.18
    box_zone_w = col_slot_width * 0.82
    padding = 5 
    box_w = box_zone_w - (padding * 2)
    if box_w > 250: box_w = 250
    
    box_h = 35      
    row_gap = 10    
    row_height = box_h + row_gap
    
    y_start_p1 = grid_top_p1 - box_h
    y_start_standard = grid_top_standard - box_h
    
    def draw_header():
        if os.path.exists(LOGO_PATH):
            try:
                c.drawImage(LOGO_PATH, margin_x, top_y - 20*mm,
                           width=35*mm, height=20*mm,
                           preserveAspectRatio=True, mask='auto')
            except Exception:
                pass

        c.setFont("Times-Bold", 18)
        c.drawRightString(width - margin_x, top_y - 15*mm, "ANSWER SHEET")
        
        c.setFont("Times-Roman", 12)
        row1_y = top_y - 32*mm
        c.setLineWidth(1)
        c.drawString(margin_x, row1_y, "NAME:")
        c.line(margin_x + 15*mm, row1_y - 2, margin_x + 100*mm, row1_y - 2)
        c.drawString(margin_x + 110*mm, row1_y, "DATE:")
        c.line(margin_x + 125*mm, row1_y - 2, width - margin_x, row1_y - 2)
        
        row2_y = top_y - 42*mm
        c.drawString(margin_x, row2_y, "CLASS:")
        if class_name:
            c.setFont("Times-Bold", 12)
            c.drawString(margin_x + 18*mm, row2_y, class_name)
            c.setFont("Times-Roman", 12)
        c.line(margin_x + 15*mm, row2_y - 2, margin_x + 100*mm, row2_y - 2)
        
        c.drawString(margin_x + 110*mm, row2_y, "SUBJECT:")
        if subject_name:
            c.setFont("Times-Bold", 12)
            c.drawString(margin_x + 135*mm, row2_y, subject_name)
            c.setFont("Times-Roman", 12)
        c.line(margin_x + 130*mm, row2_y - 2, width - margin_x, row2_y - 2)
        
        c.setLineWidth(6)
        c.setStrokeColor(colors.black)
        c.line(margin_x, anchor_y, width - margin_x, anchor_y)

    def draw_question(q_num, col_x_start, y, num_zone_w, box_draw_w):
        number_x_pos = col_x_start + num_zone_w - 4
        c.setFont("Times-Bold", 11)
        c.drawRightString(number_x_pos, y + 12, f"{q_num}")
        box_x_pos = col_x_start + num_zone_w
        c.setLineWidth(1.5)
        c.setStrokeColor(colors.black)
        c.rect(box_x_pos, y, box_draw_w, box_h)
        options = ['A', 'B', 'C', 'D']
        step = box_draw_w / 4
        c.setLineWidth(0.8)
        c.setStrokeColor(colors.grey)
        c.setFont("Times-Roman", 10)
        for i, opt in enumerate(options):
            center_x = box_x_pos + (i * step) + (step / 2)
            c.circle(center_x, y + box_h/2, 10, stroke=1, fill=0)
            c.drawCentredString(center_x, y + box_h/2 - 3, opt)

    draw_header()
    current_page = 1
    current_col = 0
    current_y = y_start_p1
    
    for q in range(1, total_questions + 1):
        current_col_x = margin_x + (current_col * col_slot_width)
        draw_question(q, current_col_x, current_y, number_zone_w, box_w)
        current_y -= row_height
        
        if current_y < margin_bottom:
            current_col += 1
            if current_col >= num_columns:
                c.showPage()
                current_page += 1
                current_col = 0
                current_y = y_start_standard
            else:
                if current_page == 1: current_y = y_start_p1
                else: current_y = y_start_standard

    c.save()
    buffer.seek(0)
    return buffer

# --- 3. HELPER: IMAGE & UTILS ---
def get_image_base64(path):
    if not os.path.exists(path): return ""
    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def grab_contours(cnts):
    if len(cnts) == 2: return cnts[0]
    elif len(cnts) == 3: return cnts[1]
    else: raise ValueError("OpenCV Version Error")

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

# --- V28.2: HOUGH + BLACK BORDER (NumPy Fix) ---
def hough_deskew_and_crop(img):
    # 1. HOUGH DESKEW
    h_orig, w_orig = img.shape[:2]
    # Limit processing size for speed, but keep aspect ratio
    scale = 1500 / max(h_orig, w_orig)
    small = cv2.resize(img, None, fx=scale, fy=scale)
    
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=20)
    
    angle = 0.0
    if lines is not None:
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1: continue # Ignore vertical lines (infinite slope)
            theta_deg = math.degrees(math.atan2(y2 - y1, x2 - x1))
            
            # Normalize angle to be within -45 to 45 degrees
            while theta_deg < -45: theta_deg += 90
            while theta_deg > 45: theta_deg -= 90
            angles.append(theta_deg)
        
        if angles:
            angle = np.median(angles)
    
    # Rotate the image to align it
    center = (w_orig // 2, h_orig // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w_orig, h_orig), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    # 2. ADD BLACK BORDER (Prevents cropping out corners during rotation)
    bordersize = 50
    padded = cv2.copyMakeBorder(
        rotated, 
        top=bordersize, 
        bottom=bordersize, 
        left=bordersize, 
        right=bordersize, 
        borderType=cv2.BORDER_CONSTANT, 
        value=[0, 0, 0]
    )
    
    # 3. CONTENT CROP
    pad_gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    pad_blur = cv2.GaussianBlur(pad_gray, (11, 11), 0)
    
    # Thresholding
    thresh = cv2.adaptiveThreshold(pad_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    # Dilate to merge text blocks into one solid blob
    kernel = np.ones((30, 30), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    
    # Find contours
    cnts = grab_contours(cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
    
    final_view = padded.copy()
    
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        
        # Filter: Only process if the contour is reasonably large (15% of image)
        if cv2.contourArea(c) > (img.shape[0] * img.shape[1] * 0.15):
            rect = cv2.minAreaRect(c)
            
            # 3a. Get Float points for High-Res Warping
            box_float = cv2.boxPoints(rect) 
            
            # 3b. Get Int points for Visualization (Draw the red box)
            box_int = np.int32(box_float)
            cv2.drawContours(final_view, [box_int], -1, (0, 0, 255), 4)

            # Perform the perspective warp using floats for precision
            warped = four_point_transform(padded, box_float)
            
            # Resize logic (Maintain Aspect Ratio)
            r_h, r_w = warped.shape[:2]
            target_w = 1600
            target_h = int(r_h * (target_w / r_w))
            final_crop = cv2.resize(warped, (target_w, target_h))
            
            return final_crop, dilated, f"Rotated {round(angle, 1)}°", final_view

    # Fallback if crop fails
    h_p, w_p = rotated.shape[:2]
    stripped = rotated[bordersize:h_p-bordersize, bordersize:w_p-bordersize]
    return stripped, dilated, "Crop Failed", final_view

# --- V20 HYBRID ORIENTATION ---
def score_orientation_v20(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (800, int(800 * h / w)))
    h_s, w_s = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    
    # 1. ANCHOR LINE
    scan_h = int(h_s * 0.35)
    roi_anchor = thresh[0:scan_h, :]
    kernel_len = int(w_s * 0.5)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 4))
    h_detect = cv2.morphologyEx(roi_anchor, cv2.MORPH_OPEN, h_kernel, iterations=1)
    cnts_anchor = grab_contours(cv2.findContours(h_detect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
    
    anchor_score = 0
    line_count = 0
    for c in cnts_anchor:
        (_, _, cw, _) = cv2.boundingRect(c)
        if cw > w_s * 0.4:
            line_count += 1
            if cw > anchor_score: anchor_score = cw
            
    if line_count > 2: anchor_score = 0

    # 2. LOGO
    logo_roi_h = int(h_s * 0.15)
    logo_roi_w = int(w_s * 0.20)
    logo_roi = thresh[0:logo_roi_h, 0:logo_roi_w]
    total_pixels = logo_roi_h * logo_roi_w
    white_pixels = cv2.countNonZero(logo_roi)
    density = white_pixels / total_pixels if total_pixels > 0 else 0
    logo_score = 0
    if density > 0.05: logo_score = 500
        
    return (anchor_score + logo_score), anchor_score, logo_score

def auto_rotate_v20(img):
    rotations = [
        (img, "Original"),
        (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "90 CW"),
        (cv2.rotate(img, cv2.ROTATE_180), "180"),
        (cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), "90 CCW")
    ]
    best_img = img
    best_score = -1
    best_name = "Original"
    debug_scores = {}
    
    for (rotated_img, name) in rotations:
        total, anchor, logo = score_orientation_v20(rotated_img)
        debug_scores[name] = f"Total:{int(total)} (Ln:{int(anchor)} Lg:{int(logo)})"
        
        if total > best_score:
            best_score = total
            best_img = rotated_img
            best_name = name
            
    return best_img, best_name, debug_scores

def get_name_region(img, first_box_contour):
    (x, y, w, h) = cv2.boundingRect(first_box_contour)
    crop_y_start = max(0, y - int(h * 6.0)) 
    crop_y_end = max(0, y - int(h * 2.0))
    crop_x_start = max(0, x - 50) 
    crop_x_end = img.shape[1]     
    return img[crop_y_start:crop_y_end, crop_x_start:crop_x_end]

def mask_header_region(thresh_img):
    h, w = thresh_img.shape
    scan_h = int(h * 0.35)
    roi = thresh_img[0:scan_h, :]
    anchor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (150, 4))
    detected_lines = cv2.morphologyEx(roi, cv2.MORPH_OPEN, anchor_kernel, iterations=1)
    cnts = grab_contours(cv2.findContours(detected_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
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
        anchor_y = current_lowest + 8
    else:
        anchor_y = int(h * 0.25) 
    masked_img = thresh_img.copy()
    masked_img[0:anchor_y, :] = 0
    return masked_img, anchor_y

# --- 5. GRID INFERENCE ---
def infer_missing_boxes(detected_boxes, total_expected_in_col, img_height):
    if not detected_boxes: return []
    detected_boxes.sort(key=lambda b: cv2.boundingRect(b)[1])
    heights = [cv2.boundingRect(b)[3] for b in detected_boxes]
    y_positions = [cv2.boundingRect(b)[1] for b in detected_boxes]
    median_h = np.median(heights) if heights else 50
    if len(y_positions) > 1:
        steps = np.diff(y_positions)
        valid_steps = [s for s in steps if s < median_h * 2.0]
        median_step = np.median(valid_steps) if valid_steps else median_h * 1.2
    else:
        median_step = median_h * 1.2
    first_box = detected_boxes[0]
    (fx, fy, fw, fh) = cv2.boundingRect(first_box)
    inferred_contours = []
    current_y = fy
    for _ in range(total_expected_in_col):
        if current_y + median_h > img_height: break
        pt1 = [fx, int(current_y)]
        pt2 = [fx, int(current_y + median_h)]
        pt3 = [fx + fw, int(current_y + median_h)]
        pt4 = [fx + fw, int(current_y)]
        cnt = np.array([pt1, pt2, pt3, pt4], dtype=np.int32).reshape((-1, 1, 2))
        inferred_contours.append(cnt)
        current_y += median_step
    return inferred_contours

def sort_into_columns(candidates, num_columns, img_width):
    sorted_by_x = sorted(candidates, key=lambda c: cv2.boundingRect(c)[0])
    col_width = img_width / num_columns
    columns = [[] for _ in range(num_columns)]
    for c in sorted_by_x:
        x, _, _, _ = cv2.boundingRect(c)
        col_idx = int(x // col_width)
        if col_idx >= num_columns: col_idx = num_columns - 1
        columns[col_idx].append(c)
    return columns

# --- 6. MAIN GRADER (V26.1) ---
def grade_with_inference(image_file, correct_answers, num_questions, pdf_cols):
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    # 1. HOUGH DESKEW + MASSIVE DILATION CROP
    warped_img, debug_edges, angle_info, blue_box_debug = hough_deskew_and_crop(img)
    
    # 2. ORIENTATION
    img, rot_name, scores = auto_rotate_v20(warped_img)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    masked_thresh, header_cutoff_y = mask_header_region(thresh)
    cnts = grab_contours(cv2.findContours(masked_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
    
    candidates = []
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4:
            (x, y, w, h) = cv2.boundingRect(approx)
            ar = w / float(h)
            if w > 40 and h > 10 and 2.0 <= ar <= 8.0:
                candidates.append(approx)
                
    if not candidates: 
        return 0, [], img, img, "Failed", scores, warped_img, debug_edges, blue_box_debug

    candidates.sort(key=lambda b: cv2.boundingRect(b)[1])
    top_box = candidates[0]
    name_crop = get_name_region(img, top_box)

    cols_of_boxes = sort_into_columns(candidates, pdf_cols, img.shape[1])
    
    final_grid = []
    q_per_col = (num_questions + pdf_cols - 1) // pdf_cols 
    
    for raw_col in cols_of_boxes:
        if raw_col:
            inferred = infer_missing_boxes(raw_col, q_per_col, img.shape[0])
            final_grid.extend(inferred)
    
    score = 0
    results = []
    debug_img = img.copy()
    cv2.line(debug_img, (0, header_cutoff_y), (img.shape[1], header_cutoff_y), (0, 0, 255), 3)
    
    options = ['A', 'B', 'C', 'D']
    limit = min(len(final_grid), num_questions)
    
    for q_idx in range(limit):
        cnt = final_grid[q_idx]
        warped = four_point_transform(thresh, cnt.reshape(4, 2))
        h_w, w_w = warped.shape
        step = w_w // 4
        pixel_counts = []
        margin_x = int(step * 0.15) 
        margin_y = int(h_w * 0.15)
        
        for i in range(4):
            start_x = (i * step) + margin_x
            end_x = ((i + 1) * step) - margin_x
            start_y = margin_y
            end_y = h_w - margin_y
            roi = warped[start_y:end_y, start_x:end_x]
            pixel_counts.append(cv2.countNonZero(roi))
            
        max_val = max(pixel_counts)
        best_idx = np.argmax(pixel_counts)

        marked_let = ""
        is_correct = False
        color = (0, 0, 255)
        correct_answer = correct_answers.get(q_idx + 1, "N/A")

        if max_val < NOISE_FLOOR:
            marked_let = "BLANK"
        else:
            marked_let = options[best_idx]
            if marked_let == correct_answer:
                score += 1
                is_correct = True
                color = (0, 255, 0)
        
        cv2.drawContours(debug_img, [cnt], -1, color, 3)
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.putText(debug_img, marked_let, (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 4)
            cv2.putText(debug_img, marked_let, (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
        results.append({
            "Q": q_idx + 1,
            "Marked": marked_let,
            "Correct": correct_answer,
            "Points": 1 if is_correct else 0
        })
        
    return score, results, debug_img, name_crop, rot_name, scores, warped_img, debug_edges, blue_box_debug

# --- 7. APP UI ---
st.title("Barkai Yeshiva OMR Grader")
st.caption("Generate answer sheets, enter a key, and grade scanned tests automatically.")

t1, t2, t3 = st.tabs(["1. Get Sheet", "2. Answer Key", "3. Grade"])

with t1:
    st.subheader("1. Configure Sheet")
    c1, c2 = st.columns(2)
    with c1:
        q_count = st.number_input("Total Questions", 10, 200, 48, 10)
    with c2:
        class_val = st.text_input("Class Name", placeholder="e.g. 9th Grade Math")
        
    c3, c4 = st.columns(2)
    with c3:
        subject_val = st.text_input("Subject", placeholder="e.g. Geometry Final")
    with c4:
        st.write("Columns per Page:")
        c_minus, c_val, c_plus = st.columns([1, 1, 1])
        with c_minus:
            if st.button("➖", key="dec_col", use_container_width=True):
                if st.session_state.pdf_col_count > 1:
                    st.session_state.pdf_col_count -= 1
                    st.rerun()
        with c_val:
            st.markdown(f"<div style='text-align: center; font-weight: bold; font-size: 20px;'>{st.session_state.pdf_col_count}</div>", unsafe_allow_html=True)
        with c_plus:
            if st.button("➕", key="inc_col", use_container_width=True):
                if st.session_state.pdf_col_count < 4:
                    st.session_state.pdf_col_count += 1
                    st.rerun()

    if len(st.session_state.answer_key) != q_count:
        new_key = {i: st.session_state.answer_key.get(i, 'A') for i in range(1, q_count + 1)}
        st.session_state.answer_key = new_key
    
    st.divider()
    if st.button("📄 Generate PDF Sheet", type="primary"):
        if REPORTLAB_AVAILABLE:
            try:
                pdf_data = generate_pdf_sheet(q_count, st.session_state.pdf_col_count, class_val, subject_val)
                filename = f"omr_sheet_{q_count}q_{st.session_state.pdf_col_count}col.pdf"
                st.download_button("📥 Download PDF", pdf_data, filename, "application/pdf")
            except Exception as e:
                st.error(f"PDF Error: {e}")
        else:
            st.error("ReportLab not installed. Run: pip install reportlab")

with t2:
    st.markdown("<h2 style='text-align: center;'>Answer Key</h2>", unsafe_allow_html=True)
    if st.button("Reset Key to All A's"):
        st.session_state.answer_key = {i: 'A' for i in range(1, q_count + 1)}
    
    with st.form("key"):
        cols = st.columns(5)
        for i in range(1, q_count + 1):
            c = cols[(i-1)%5]
            val = st.session_state.answer_key.get(i, 'A')
            st.session_state.answer_key[i] = c.selectbox(f"{i}", ['A','B','C','D'], key=f"k{i}", index=['A','B','C','D'].index(val))
        st.form_submit_button("Save Key")

with t3:
    f = st.file_uploader("Upload Test Image", type=['jpg','png','jpeg'])
    if f:
        try:
            raw, data, debug, name_img, rot_name, scores, warped, edges, blue_box = grade_with_inference(
                f, st.session_state.answer_key, q_count, st.session_state.pdf_col_count
            )

            st.success(f"Orientation detected: **{rot_name}** | Columns: **{st.session_state.pdf_col_count}**")

            with st.expander("Processing debug"):
                c_dbg1, c_dbg2 = st.columns(2)
                with c_dbg1:
                    st.image(blue_box, caption="Crop detection", channels="BGR")
                with c_dbg2:
                    st.image(edges, caption="Dilation mask", channels="GRAY")
                st.write(scores)

            if data:
                st.subheader("Results")
                c1, c2 = st.columns([1, 1])
                with c1:
                    st.image(name_img, caption="Name region", channels="BGR")
                    st.text_input("Student Name")
                with c2:
                    st.metric("Grade", f"{int(raw/q_count*100)}%", f"{raw}/{q_count}")

                st.divider()
                c3, c4 = st.columns([1, 2])
                with c3:
                    st.dataframe(pd.DataFrame(data), height=400)
                with c4:
                    st.image(debug, caption="Grading overlay", channels="BGR")
            else:
                st.warning("No answer boxes found. Check image quality and lighting.")
        except Exception as e:
            st.error(f"Error: {e}")
