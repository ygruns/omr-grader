import streamlit as st
import cv2
import numpy as np
import pandas as pd
import base64
import os

# --- CONFIGURATION & SETUP ---
st.set_page_config(page_title="Yeshiva OMR Grader", layout="wide")

# DEFINE THE PATH TO YOUR LOGO HERE
# (This points to the exact file you have in your folder)
LOGO_PATH = "BY-logo.png" 

if 'answer_key' not in st.session_state:
    st.session_state.answer_key = {}
if 'graded_data' not in st.session_state:
    st.session_state.graded_data = pd.DataFrame()

# --- HELPER: CONVERT IMAGE TO BASE64 SAFELY ---
def get_image_base64(path):
    """Reads an image from disk and converts it to a base64 string for HTML embedding."""
    if not os.path.exists(path):
        return "" # If file is missing, return empty string so app doesn't crash
    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

# --- HELPER: HTML GENERATOR ---
def get_html_download_link(cols, rows, total):
    # Get the logo data dynamically
    logo_b64 = get_image_base64(LOGO_PATH)
    img_tag = f'<img src="data:image/png;base64,{logo_b64}" alt="Logo" class="logo">' if logo_b64 else ""

    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Barkai Yeshiva Answer Sheet</title>
    <style>
        :root {{ --col-count: {cols}; --row-count: {rows}; }}
        body {{ font-family: 'Segoe UI', sans-serif; background-color: #f0f0f0; display: flex; justify-content: center; padding: 20px; }}
        .sheet-container {{ background-color: white; width: 210mm; min-height: 297mm; padding: 30px 40px; box-shadow: 0 0 10px rgba(0,0,0,0.1); box-sizing: border-box; }}
        .header-wrapper {{ display: flex; align-items: flex-start; gap: 25px; margin-bottom: 25px; border-bottom: 2px solid #e0e0e0; padding-bottom: 20px; }}
        .logo {{ max-width: 150px; height: auto; }}
        .header-details {{ flex-grow: 1; }}
        h1 {{ margin: 0 0 20px 0; text-transform: uppercase; font-size: 20px; color: #333; }}
        .input-row {{ display: flex; gap: 20px; width: 100%; }}
        .input-group {{ display: flex; flex-direction: column; flex: 1; }}
        .input-group input {{ border: none; border-bottom: 1px solid #333; }}
        .grid-wrapper {{ display: grid; grid-template-columns: repeat(var(--col-count), 1fr); grid-template-rows: repeat(var(--row-count), auto); grid-auto-flow: column; gap: 10px 20px; margin-top: 20px; }}
        .question-row {{ display: flex; align-items: center; gap: 5px; }}
        .q-number {{ font-weight: bold; width: 25px; text-align: right; margin-right: 5px; }}
        .options {{ display: flex; gap: 6px; }}
        .bubble {{ width: 22px; height: 22px; border: 1px solid #333; border-radius: 50%; display: flex; justify-content: center; align-items: center; font-size: 10px; font-weight: bold; }}
        @media print {{ body {{ background-color: white; padding: 0; }} .sheet-container {{ box-shadow: none; width: 100%; margin: 0; }} }}
    </style>
</head>
<body>
<div class="sheet-container">
    <div class="header-wrapper">
        {img_tag}
        <div class="header-details">
            <h1>Answer Sheet</h1>
            <div class="input-row">
                <div class="input-group"><label>First Name</label><input type="text"></div>
                <div class="input-group"><label>Last Name</label><input type="text"></div>
                <div class="input-group"><label>Teacher</label><input type="text"></div>
            </div>
        </div>
    </div>
    <div class="grid-wrapper">
        {''.join([f'<div class="question-row"><div class="q-number">{i+1}.</div><div class="options"><div class="bubble">A</div><div class="bubble">B</div><div class="bubble">C</div><div class="bubble">D</div></div></div>' for i in range(total)])}
    </div>
</div>
</body>
</html>
    """
    b64 = base64.b64encode(html_content.encode()).decode()
    return f'<a href="data:file/html;base64,{b64}" download="answer-sheet-{total}.html" class="stBtn">Download Printable HTML Sheet</a>'

# --- HELPER: GRADING ALGORITHM ---
# --- UPDATED GRADING ALGORITHM (Contour Based) ---
# --- REPLACEMENT GRADING FUNCTION (Smart Contours) ---
def grade_image(image_file, correct_answers, num_questions):
    # 1. Load Image
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    # 2. Preprocess (Gray -> Blur -> Threshold)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

    # 3. Find Contours (Look for the bubbles)
    cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    questionCnts = []

    # Filter: Keep only things that look like bubbles (Round + correct size)
    for c in cnts:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        # Rule: Width/Height must be ~20px+, and Aspect Ratio close to 1 (Square/Circle)
        if w >= 20 and h >= 20 and ar >= 0.75 and ar <= 1.25:
            questionCnts.append(c)

    # Safety Check
    expected_bubbles = num_questions * 4
    if len(questionCnts) == 0:
        raise ValueError("No bubbles found! Try getting closer or improving lighting.")
    
    # 4. Sorting Algorithm (The "Magic" Part)
    # We need to handle multiple columns (e.g., 1-10 on left, 11-20 on right)
    
    # Step A: Sort ALL bubbles by their X-position (Left to Right)
    boundingBoxes = [cv2.boundingRect(c) for c in questionCnts]
    (cnts, boundingBoxes) = zip(*sorted(zip(questionCnts, boundingBoxes), key=lambda b: b[1][0]))

    # Step B: Identify Columns by looking for big jumps in X coordinates
    # We group bubbles that are vertically aligned into "columns"
    clusters = []
    current_cluster = [cnts[0]]
    last_x = boundingBoxes[0][0]
    
    for i in range(1, len(cnts)):
        x, y, w, h = boundingBoxes[i]
        # If the X gap is huge (e.g., > 50px), it's a new column of questions
        if x - last_x > 50: 
            clusters.append(current_cluster)
            current_cluster = []
        current_cluster.append(cnts[i])
        last_x = x
    clusters.append(current_cluster) # Add the last cluster

    # Step C: Process each column
    # Inside each column, we sort bubbles Top-to-Bottom (Y-axis)
    final_sorted_bubbles = []
    for cluster in clusters:
        # Sort this column by Y (Top to Bottom)
        cluster_boxes = [cv2.boundingRect(c) for c in cluster]
        (sorted_cluster, _) = zip(*sorted(zip(cluster, cluster_boxes), key=lambda b: b[1][1]))
        final_sorted_bubbles.extend(sorted_cluster)

    # Now we have a clean list: Q1(A), Q1(B), Q1(C), Q1(D), Q2(A)...
    
    # 5. Grading Loop
    score = 0
    results = []
    debug_img = img.copy()
    options = ['A', 'B', 'C', 'D']
    
    # Process in chunks of 4 (A, B, C, D)
    for q_idx in range(num_questions):
        # Safety: Stop if we run out of bubbles (e.g., imperfect detection)
        if (q_idx * 4) + 4 > len(final_sorted_bubbles):
            break
            
        # Get the 4 bubbles for this question
        row_cnts = final_sorted_bubbles[q_idx*4 : (q_idx*4)+4]
        
        # Sort these 4 bubbles Left-to-Right to ensure A-B-C-D order
        row_cnts = sorted(row_cnts, key=lambda c: cv2.boundingRect(c)[0])

        pixel_counts = []
        for c in row_cnts:
            # Create a mask for this specific bubble
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [c], -1, 255, -1)
            
            # Count white pixels (ink) inside the mask
            mask = cv2.bitwise_and(thresh, thresh, mask=mask)
            total = cv2.countNonZero(mask)
            pixel_counts.append(total)
            
            # Draw Outline (Blue)
            (x, y, w, h) = cv2.boundingRect(c)
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Determine winner
        marked_idx = np.argmax(pixel_counts)
        marked_letter = options[marked_idx]
        correct_letter = correct_answers.get(q_idx + 1, "N/A")
        
        is_correct = (marked_letter == correct_letter)
        if is_correct: score += 1
        
        # Visual Feedback (Green for Correct, Red for Wrong)
        color = (0, 255, 0) if is_correct else (0, 0, 255)
        (mx, my, mw, mh) = cv2.boundingRect(row_cnts[marked_idx])
        # Draw a filled circle over the bubble the student marked
        cv2.circle(debug_img, (int(mx+mw/2), int(my+mh/2)), 10, color, -1)

        results.append({
            "Question": q_idx + 1,
            "Marked": marked_letter,
            "Correct Answer": correct_letter,
            "Result": "Correct" if is_correct else "Incorrect"
        })
        
    return score, results, debug_img
# --- MAIN APP UI ---
st.title("📝 Auto-Grader Web App")

tab1, tab2, tab3 = st.tabs(["1. Generate Sheet", "2. Answer Key", "3. Grade & Export"])

with tab1:
    st.header("Printable Sheet Generator")
    col1, col2 = st.columns(2)
    with col1:
        total_q = st.number_input("Total Questions", min_value=10, max_value=100, value=40, step=10)
    with col2:
        num_cols = st.slider("Number of Columns", 2, 5, 4)
    rows_calc = (total_q + num_cols - 1) // num_cols
    st.info(f"Layout: {num_cols} Columns x {rows_calc} Rows")
    st.markdown(get_html_download_link(num_cols, rows_calc, total_q), unsafe_allow_html=True)

with tab2:
    st.header("Input Answer Key")
    if st.button("Initialize Key Grid"):
        st.session_state.answer_key = {i: 'A' for i in range(1, total_q + 1)}
    if st.session_state.answer_key:
        with st.form("key_form"):
            cols = st.columns(4)
            for i in range(1, total_q + 1):
                col = cols[(i-1) % 4]
                st.session_state.answer_key[i] = col.selectbox(f"Q{i}", ['A', 'B', 'C', 'D'], index=0, key=f"q_{i}")
            if st.form_submit_button("Save Answer Key"):
                st.success("Answer Key Saved!")

with tab3:
    st.header("Grading Station")
    uploaded_file = st.file_uploader("Upload Image", type=['jpg', 'png', 'jpeg'])
    if uploaded_file and st.session_state.answer_key:
        try:
            raw_score, details, debug_img = grade_image(uploaded_file, st.session_state.answer_key, total_q)
            percentage = (raw_score / total_q) * 100
            st.metric("Final Score", f"{percentage:.1f}%", f"{raw_score}/{total_q} Correct")
            new_entry = pd.DataFrame(details)
            st.session_state.graded_data = new_entry
            st.dataframe(new_entry, use_container_width=True)
            with st.expander("Debug View"):
                st.image(debug_img, caption="Processed Image", channels="GRAY")
        except Exception as e:
            st.error(f"Error: {e}")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if not st.session_state.graded_data.empty:
            csv = st.session_state.graded_data.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Export CSV", csv, "grades.csv", "text/csv")
    with c2:
        if "confirm_clear" not in st.session_state: st.session_state.confirm_clear = False
        if st.button("🗑️ Clear Data"): st.session_state.confirm_clear = True
        if st.session_state.confirm_clear:
            st.warning("Are you sure?")
            if st.button("Yes, Clear"):
                st.session_state.graded_data = pd.DataFrame()
                st.session_state.confirm_clear = False
                st.rerun()
