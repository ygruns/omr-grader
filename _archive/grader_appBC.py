import streamlit as st
import cv2
import numpy as np
import pandas as pd
import base64
import os
import io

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

if 'answer_key' not in st.session_state:
    st.session_state.answer_key = {i: 'A' for i in range(1, 21)}
if 'pdf_col_count' not in st.session_state:
    st.session_state.pdf_col_count = 2
if 'graded_data' not in st.session_state:
    st.session_state.graded_data = pd.DataFrame()

# --- 2. HELPER: PDF GENERATOR (Fixed Coordinates) ---
def generate_pdf_sheet(total_questions, num_columns=2, class_name="", subject_name=""):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    
    # --- PAGE CONFIG ---
    margin_x = 15*mm
    margin_bottom = 15*mm
    
    # --- GEOMETRY CALCS ---
    # Top of the printable area
    top_y = height - margin_x 
    
    # 1. Anchor Line Position (Fixed Distance from Top)
    # We place the line 55mm down from the top margin
    anchor_y = top_y - 55*mm
    
    # 2. Grid Start Position (Page 1)
    # We want the TOP of the first box to be 10mm BELOW the anchor line.
    grid_top_p1 = anchor_y - 10*mm
    
    # 3. Grid Start Position (Page 2+)
    # We want the TOP of the first box to be at the top margin
    grid_top_standard = top_y
    
    # --- BOX DIMENSIONS ---
    printable_width = width - (2 * margin_x)
    col_slot_width = printable_width / num_columns
    
    number_zone_w = col_slot_width * 0.18
    box_zone_w = col_slot_width * 0.82
    padding = 5 
    box_w = box_zone_w - (padding * 2)
    if box_w > 250: box_w = 250
    
    # Note: ReportLab Rect draws UP from (x,y).
    # So 'current_y' must represent the BOTTOM of the box.
    box_h = 35      
    row_gap = 10    
    row_height = box_h + row_gap
    
    # Calculate initial Y for loop (The BOTTOM of the first row)
    y_start_p1 = grid_top_p1 - box_h
    y_start_standard = grid_top_standard - box_h
    
    # --- DRAWING FUNCTIONS ---
    def draw_header():
        # Logo area
        if os.path.exists(LOGO_PATH):
            try:
                c.drawImage(LOGO_PATH, margin_x, top_y - 20*mm, 
                           width=35*mm, height=20*mm, 
                           preserveAspectRatio=True, mask='auto')
            except: pass

        c.setFont("Times-Bold", 18)
        c.drawRightString(width - margin_x, top_y - 15*mm, "ANSWER SHEET")
        
        # Fields
        c.setFont("Times-Roman", 12)
        
        # Row 1 (Name/Date) at -32mm
        row1_y = top_y - 32*mm
        c.setLineWidth(1)
        c.drawString(margin_x, row1_y, "NAME:")
        c.line(margin_x + 15*mm, row1_y - 2, margin_x + 100*mm, row1_y - 2)
        c.drawString(margin_x + 110*mm, row1_y, "DATE:")
        c.line(margin_x + 125*mm, row1_y - 2, width - margin_x, row1_y - 2)
        
        # Row 2 (Class/Subject) at -42mm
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
        
        # ANCHOR LINE (at -55mm)
        c.setLineWidth(4)
        c.setStrokeColor(colors.black)
        c.line(margin_x, anchor_y, width - margin_x, anchor_y)

    def draw_question(q_num, col_x_start, y, num_zone_w, box_draw_w):
        # Number
        number_x_pos = col_x_start + num_zone_w - 4
        c.setFont("Times-Bold", 11)
        c.drawRightString(number_x_pos, y + 12, f"{q_num}")
        # Box
        box_x_pos = col_x_start + num_zone_w
        c.setLineWidth(1.5)
        c.setStrokeColor(colors.black)
        c.rect(box_x_pos, y, box_draw_w, box_h)
        # Bubbles
        options = ['A', 'B', 'C', 'D']
        step = box_draw_w / 4
        c.setLineWidth(0.8)
        c.setStrokeColor(colors.grey)
        c.setFont("Times-Roman", 10)
        for i, opt in enumerate(options):
            center_x = box_x_pos + (i * step) + (step / 2)
            c.circle(center_x, y + box_h/2, 10, stroke=1, fill=0)
            c.drawCentredString(center_x, y + box_h/2 - 3, opt)

    # --- MAIN LOOP ---
    draw_header()
    current_page = 1
    current_col = 0
    current_y = y_start_p1
    
    for q in range(1, total_questions + 1):
        current_col_x = margin_x + (current_col * col_slot_width)
        draw_question(q, current_col_x, current_y, number_zone_w, box_w)
        current_y -= row_
