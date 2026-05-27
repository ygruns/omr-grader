import streamlit as st
import cv2
import numpy as np
import pandas as pd
import base64
import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
import io

def generate_pdf_sheet(total_questions):
    """Generates a PDF OMR sheet using ReportLab for precise printing."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    
    # --- CONFIG ---
    margin_top = height - 30*mm
    margin_left = 20*mm
    col_gap = 20*mm
    
    # Box Dimensions (Must match the Grader's expectations)
    # We used approx 240px x 50px in HTML. 
    # In PDF (points), let's use: W=200pt, H=35pt
    box_w = 200
    box_h = 35
    row_spacing = 45 # vertical distance between rows
    
    # --- HEADER ---
    # Logo (if exists)
    if os.path.exists(LOGO_PATH):
        try:
            # Draw logo at top left (approx 40mm wide)
            c.drawImage(LOGO_PATH, margin_left, height - 25*mm, width=40*mm, preserveAspectRatio=True, mask='auto')
        except Exception:
            pass # Skip if image fails

    # Title & Info
    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin_left + 45*mm, height - 20*mm, "ANSWER SHEET")
    
    c.setFont("Helvetica", 12)
    # Name Box
    c.rect(margin_left + 45*mm, height - 35*mm, 100*mm, 10*mm)
    c.drawString(margin_left + 47*mm, height - 32*mm, "NAME:")
    
    # --- GRID CALCULATION ---
    # We split questions into two columns
    half_q = (total_questions + 1) // 2
    
    # Column 1 X-pos and Column 2 X-pos
    col1_x = margin_left
    col2_x = width - margin_left - box_w
    
    # Starting Y position (below header)
    start_y = height - 50*mm
    
    def draw_question_row(q_num, x, y):
        # 1. Question Number
        c.setFont("Helvetica-Bold", 12)
        c.drawRightString(x - 5, y + 12, f"{q_num}")
        
        # 2. The Big Box (Thick Black Border for Detection)
        c.setLineWidth(3)
        c.setStrokeColor(colors.black)
        c.rect(x, y, box_w, box_h)
        
        # 3. The Options (A, B, C, D)
        options = ['A', 'B', 'C', 'D']
        # Divide box width by 4
        step = box_w / 4
        bubble_y = y + (box_h / 2) - 4 # vertically centered approx
        
        c.setLineWidth(1)
        c.setStrokeColor(colors.grey)
        c.setFont("Helvetica", 10)
        
        for i, opt in enumerate(options):
            # Center of the slice
            center_x = x + (i * step) + (step / 2)
            
            # Draw Bubble (Circle)
            # Radius 10pt
            c.circle(center_x, y + box_h/2, 11, stroke=1, fill=0)
            
            # Draw Text centered
            c.drawCentredString(center_x, y + box_h/2 - 3, opt)

    # --- DRAW LOOP ---
    current_y = start_y
    
    # Left Column
    for i in range(1, half_q + 1):
        if current_y < 30: # New Page if needed (unlikely for <50 q)
            c.showPage()
            current_y = height - 30*mm
        draw_question_row(i, col1_x, current_y)
        current_y -= row_spacing
        
    # Right Column
    current_y = start_y # Reset Y
    for i in range(half_q + 1, total_questions + 1):
        draw_question_row(i, col2_x, current_y)
        current_y -= row_spacing
        
    c.save()
    buffer.seek(0)
    return buffer

# --- CONFIGURATION ---
st.set_page_config(page_title="Yeshiva OMR Grader", layout="wide")
LOGO_PATH = "BY-logo.png"

# --- HELPER: HTML GENERATOR (With Circles to isolate ink) ---
def get_html_download_link(total_q):
    logo_b64 = get_image_base64(LOGO_PATH)
    img_tag = f'<img src="data:image/png;base64,{logo_b64}" class="logo">' if logo_b64 else ""

    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: sans-serif; padding: 20px; }}
        .header {{ display: flex; gap: 20px; border-bottom: 2px solid #333; padding-bottom: 20px; margin-bottom: 20px; }}
        .logo {{ max-width: 120px; }}
        .info {{ flex-grow: 1; }}
        .input-line {{ border-bottom: 1px solid black; width: 100%; height: 25px; margin-bottom: 5px; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 40px; }}
        
        .question-row {{ display: flex; align-items: center; margin-bottom: 15px; }}
        .q-num {{ width: 30px; font-weight: bold; text-align: right; margin-right: 10px; font-size: 18px; }}
        
        /* THE DETECTABLE BOX */
        .options-box {{ 
            border: 3px solid black; 
            display: flex; 
            width: 240px; 
            height: 50px;
            border-radius: 4px;
            padding: 5px;
            box-sizing: border-box;
        }}
        
        .option {{ 
            flex: 1; 
            display: flex; 
            justify-content: center; 
            align-items: center; 
            border-right: 1px dashed #ccc;
        }}
        .option:last-child {{ border-right: none; }}
        
        /* CIRCLE BUBBLES inside the box */
        .bubble {{
            width: 30px; height: 30px;
            border-radius: 50%;
            border: 1px solid #999;
            display: flex; align-items: center; justify-content: center;
            font-size: 14px; color: #777;
        }}
    </style>
</head>
<body>
    <div class="header">
        {img_tag}
        <div class="info">
            <h2>MASTER ANSWER SHEET</h2>
            <div style="display:flex; gap:20px;">
                <div style="flex:1">Name: <div class="input-line"></div></div>
                <div style="flex:1">Date: <div class="input-line"></div></div>
            </div>
        </div>
    </div>

    <div class="grid">
        <div>
            {''.join([f'''
            <div class="question-row">
                <div class="q-num">{i+1}</div>
                <div class="options-box">
                    <div class="option"><div class="bubble">A</div></div>
                    <div class="option"><div class="bubble">B</div></div>
                    <div class="option"><div class="bubble">C</div></div>
                    <div class="option"><div class="bubble">D</div></div>
                </div>
            </div>''' for i in range(total_q // 2)])}
        </div>
        <div>
            {''.join([f'''
            <div class="question-row">
                <div class="q-num">{i+1 + (total_q // 2)}</div>
                <div class="options-box">
                    <div class="option"><div class="bubble">A</div></div>
                    <div class="option"><div class="bubble">B</div></div>
                    <div class="option"><div class="bubble">C</div></div>
                    <div class="option"><div class="bubble">D</div></div>
                </div>
            </div>''' for i in range(total_q // 2)])}
        </div>
    </div>
</body>
</html>
    """
    b64 = base64.b64encode(html_content.encode()).decode()
    return f'<a href="data:file/html;base64,{b64}" download="answer_sheet.html" class="stBtn">Download Sheet</a>'

# --- UTILS ---
def get_image_base64(path):
    if not os.path.exists(path): return ""
    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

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

# --- GRID INFERENCE ENGINE ---
# --- CORRECTED HELPER FUNCTION ---
def infer_missing_boxes(detected_boxes, total_expected_in_col, img_height):
    """
    Uses detected boxes to infer missing ones.
    Args:
        detected_boxes: List of contours found
        total_expected_in_col: How many questions we expect in this column
        img_height: Height of the image (to prevent guessing off the page)
    """
    if not detected_boxes: return []
    
    # 1. Sort detected boxes Top-to-Bottom
    detected_boxes.sort(key=lambda b: cv2.boundingRect(b)[1])
    
    # 2. Get metrics from the boxes we found
    heights = []
    y_positions = []
    
    for box in detected_boxes:
        (_, y, _, h) = cv2.boundingRect(box)
        heights.append(h)
        y_positions.append(y)
        
    median_h = np.median(heights) if heights else 50
    
    # 3. Calculate the "Step" (Vertical distance between questions)
    if len(y_positions) > 1:
        steps = np.diff(y_positions)
        # Filter out "jumps" (missing boxes) to find the true step
        valid_steps = [s for s in steps if s < median_h * 2.0]
        median_step = np.median(valid_steps) if valid_steps else median_h * 1.2
    else:
        median_step = median_h * 1.2 # Fallback if only 1 box found

    # 4. Reconstruct the Grid
    # Anchor to the first detected box
    first_box = detected_boxes[0]
    (fx, fy, fw, fh) = cv2.boundingRect(first_box)
    
    inferred_contours = []
    current_y = fy
    
    for _ in range(total_expected_in_col):
        # Stop if we are about to guess a box off the bottom of the image
        if current_y + median_h > img_height:
            break
            
        # Create a rectangle contour
        pt1 = [fx, int(current_y)]
        pt2 = [fx, int(current_y + median_h)]
        pt3 = [fx + fw, int(current_y + median_h)]
        pt4 = [fx + fw, int(current_y)]
        
        cnt = np.array([pt1, pt2, pt3, pt4], dtype=np.int32).reshape((-1, 1, 2))
        inferred_contours.append(cnt)
        
        current_y += median_step
        
    return inferred_contours
# --- MAIN GRADING FUNCTION ---
# --- UPDATED GRADING LOGIC (Solves "Too Multi" issue) ---
def grade_with_inference(image_file, correct_answers, num_questions):
    # 1. Image Preprocessing
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    # 2. Find Candidates
    cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4:
            (x, y, w, h) = cv2.boundingRect(approx)
            ar = w / float(h)
            if w > 40 and h > 10 and 2.0 <= ar <= 8.0:
                candidates.append(approx)
                
    if not candidates: raise ValueError("Could not find any answer boxes.")

    # 3. Grid Inference (Recover missing boxes)
    boxes_data = [cv2.boundingRect(c) for c in candidates]
    avg_x = np.mean([b[0] for b in boxes_data])
    
    col1_raw = [c for (c, b) in zip(candidates, boxes_data) if b[0] < avg_x]
    col2_raw = [c for (c, b) in zip(candidates, boxes_data) if b[0] >= avg_x]
    
    q_per_col = num_questions // 2
    # Ensure we have the helper function 'infer_missing_boxes' from previous step
    col1_final = infer_missing_boxes(col1_raw, q_per_col, img.shape[0])
    col2_final = infer_missing_boxes(col2_raw, q_per_col, img.shape[0])
    
    final_grid = col1_final + col2_final
    
    # 4. Grading Loop
    score = 0
    results = []
    debug_img = img.copy()
    options = ['A', 'B', 'C', 'D']
    
    limit = min(len(final_grid), num_questions)
    
    for q_idx in range(limit):
        cnt = final_grid[q_idx]
        
        # Warp Perspective
        warped = four_point_transform(thresh, cnt.reshape(4, 2))
        h_w, w_w = warped.shape
        step = w_w // 4
        
        pixel_counts = []
        
        # --- CRITICAL FIX: INNER MARGINS ---
        # We ignore the outer 15% of every slice to avoid the black box borders
        # interfering with the grade.
        margin_x = int(step * 0.15) 
        margin_y = int(h_w * 0.15)
        
        for i in range(4):
            # Crop to the CENTER of the slice
            start_x = (i * step) + margin_x
            end_x = ((i + 1) * step) - margin_x
            start_y = margin_y
            end_y = h_w - margin_y
            
            roi = warped[start_y:end_y, start_x:end_x]
            pixel_counts.append(cv2.countNonZero(roi))
            
        # --- WINNER TAKES ALL STRATEGY ---
        # Find the max pixels
        max_val = max(pixel_counts)
        best_idx = np.argmax(pixel_counts)
        
        # Define a Noise Floor
        # If the darkerst spot has fewer than ~50 white pixels, it's probably empty.
        # (Adjust this number based on resolution, 50 is conservative for phone pics)
        NOISE_FLOOR = 50 
        
        marked_let = ""
        is_correct = False
        color = (0, 0, 255)
        
        correct_answer = correct_answers.get(q_idx + 1, "N/A")

        if max_val < NOISE_FLOOR:
            # It is truly blank
            marked_let = "BLANK"
            # If you want blanks to auto-guess 'B', uncomment next line:
            # marked_let = "B" 
        else:
            # We have a winner. Even if they marked two, we pick the darkest one.
            marked_let = options[best_idx]
            if marked_let == correct_answer:
                score += 1
                is_correct = True
                color = (0, 255, 0)
        
        # Visualization
        cv2.drawContours(debug_img, [cnt], -1, color, 3)
        
        # Label
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            # Draw a black background behind text for readability
            cv2.putText(debug_img, marked_let, (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 4)
            cv2.putText(debug_img, marked_let, (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
        results.append({
            "Q": q_idx + 1,
            "Marked": marked_let,
            "Correct": correct_answer,
            "Points": 1 if is_correct else 0
        })
        
    return score, results, debug_img

# --- UI ---
st.title("📦 Yeshiva OMR: Grid Inference V3")
st.caption("Auto-reconstructs missing boxes. Multi-marks and Blanks are graded as 0.")

t1, t2, t3 = st.tabs(["1. Get Sheet", "2. Answer Key", "3. Grade"])

with t1:
    q_count = st.number_input("Total Questions", 10, 100, 20, 10)
    
    # Sync Logic
    if len(st.session_state.answer_key) != q_count:
        new_key = {i: st.session_state.answer_key.get(i, 'A') for i in range(1, q_count + 1)}
        st.session_state.answer_key = new_key
    
    # PDF GENERATION
    if st.button("Generate PDF Sheet"):
        try:
            pdf_data = generate_pdf_sheet(q_count)
            st.download_button(
                label="📥 Download PDF",
                data=pdf_data,
                file_name="omr_sheet.pdf",
                mime="application/pdf"
            )
        except Exception as e:
            st.error(f"Could not generate PDF. Is 'reportlab' installed? Error: {e}")
with t2:
    if st.button("Reset Key"): st.session_state.answer_key = {i: 'A' for i in range(1, q_count + 1)}
    if st.session_state.answer_key:
        with st.form("key"):
            cols = st.columns(5)
            for i in range(1, q_count + 1):
                c = cols[(i-1)%5]
                val = st.session_state.answer_key.get(i, 'A')
                st.session_state.answer_key[i] = c.selectbox(f"{i}", ['A','B','C','D'], key=f"k{i}", index=['A','B','C','D'].index(val))
            st.form_submit_button("Save Key")

with t3:
    f = st.file_uploader("Upload Test Image", type=['jpg','png','jpeg'])
    if f and st.session_state.answer_key:
        try:
            raw, data, debug = grade_with_inference(f, st.session_state.answer_key, q_count)
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Final Score", f"{raw}/{q_count}", f"{int(raw/q_count*100)}%")
                st.dataframe(pd.DataFrame(data), height=500)
            with c2:
                st.image(debug, caption="Blue text = Detected Grade. Orange Box = Multi-Mark.", channels="BGR")
        except Exception as e:
            st.error(f"Processing Error: {e}")
