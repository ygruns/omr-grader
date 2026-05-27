"""
Complete Yeshiva OMR Grader - Fully Integrated Version
With robust concentric circle corner marker detection
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import base64
import io
import math
import os
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path

try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Centralized configuration constants"""
    LOGO_PATH = "BY-logo.png"
    
    # Alignment markers (drawn on PDF)
    USE_ALIGNMENT_MARKERS = True
    MARKER_OUTER_RADIUS = 7 * mm   # Outer circle radius
    MARKER_INNER_RADIUS = 4 * mm   # Inner circle radius
    MARKER_OFFSET = 10 * mm        # Distance from page edge
    
    # Printer compatibility
    DUMB_PRINTER_MODE = False
    
    # Image processing thresholds
    ANCHOR_LINE_SCAN_HEIGHT = 0.25  # Look in top 25% for anchor line
    LOGO_SCAN_HEIGHT = 0.15
    LOGO_SCAN_WIDTH = 0.20
    LOGO_DENSITY_THRESHOLD = 0.05
    
    # Box detection
    MIN_BOX_WIDTH = 40
    MIN_BOX_HEIGHT = 10
    MIN_ASPECT_RATIO = 2.0
    MAX_ASPECT_RATIO = 8.0
    
    # Grading
    NOISE_FLOOR = 50
    BUBBLE_MARGIN_X = 0.15
    BUBBLE_MARGIN_Y = 0.15
    
    # PDF Layout
    PDF_MARGIN = 15 * mm
    PDF_BOX_HEIGHT = 35
    PDF_ROW_GAP = 10


# ============================================================================
# DATA MODELS
# ============================================================================

@dataclass
class GradingResult:
    """Result of grading a single question"""
    question_number: int
    marked_answer: str
    correct_answer: str
    is_correct: bool
    
    @property
    def points(self) -> int:
        return 1 if self.is_correct else 0


@dataclass
class ProcessingResult:
    """Complete result of processing an OMR sheet"""
    score: int
    total_questions: int
    results: List[GradingResult]
    debug_image: np.ndarray
    name_region: np.ndarray
    rotation_applied: str
    orientation_scores: Dict[str, str]
    warped_image: np.ndarray
    edge_detection: np.ndarray
    crop_preview: np.ndarray
    success: bool
    error_message: str = ""
    
    @property
    def percentage(self) -> float:
        if self.total_questions == 0:
            return 0.0
        return (self.score / self.total_questions) * 100


# ============================================================================
# IMAGE PROCESSING UTILITIES
# ============================================================================

class ImageProcessor:
    """Handles low-level image processing operations"""
    
    @staticmethod
    def grab_contours(cnts):
        """Extract contours from OpenCV findContours output"""
        if len(cnts) == 2:
            return cnts[0]
        elif len(cnts) == 3:
            return cnts[1]
        else:
            raise ValueError("Unexpected contour format from OpenCV")
    
    @staticmethod
    def order_points(pts: np.ndarray) -> np.ndarray:
        """Order points in clockwise order: top-left, top-right, bottom-right, bottom-left"""
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # Top-left has smallest sum
        rect[2] = pts[np.argmax(s)]  # Bottom-right has largest sum
        
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # Top-right has smallest difference
        rect[3] = pts[np.argmax(diff)]  # Bottom-left has largest difference
        return rect
    
    @staticmethod
    def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Apply perspective transform to get bird's eye view"""
        rect = ImageProcessor.order_points(pts)
        (tl, tr, br, bl) = rect
        
        # Calculate width
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))
        
        # Calculate height
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))
        
        # Destination points
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype="float32")
        
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


# ============================================================================
# CORNER MARKER DETECTION
# ============================================================================

@dataclass
class Circle:
    """Represents a detected circle"""
    x: int
    y: int
    radius: int
    source: str  # 'inner' or 'outer'
    
    def to_point(self) -> Tuple[int, int]:
        return (self.x, self.y)


class ConcentricMarkerDetector:
    """
    Detect concentric circle markers using elegant image addition trick.
    
    Strategy:
    - Inverted image: Detects INNER circles (white becomes black)
    - Original + Inverted: FILLS the donut → detects OUTER circles
    - Match pairs by center location
    """
    
    def find_corner_markers(self, img: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """
        Find 4 corner markers by detecting concentric circles.
        Returns: [(x, y), ...] for TL, TR, BR, BL corners, or None
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect inner circles on inverted image
        inner_circles = self._detect_inner_circles(gray)
        
        # Detect outer circles on combined image
        outer_circles = self._detect_outer_circles(gray)
        
        if inner_circles is None or outer_circles is None:
            return None
        
        # Find concentric pairs
        concentric_centers = self._match_concentric_pairs(inner_circles, outer_circles)
        
        if len(concentric_centers) < 4:
            return None
        
        # Select the 4 in corner positions
        h, w = img.shape[:2]
        markers = self._select_four_corners(concentric_centers, (h, w))
        
        return markers
    
    def _detect_inner_circles(self, gray: np.ndarray) -> Optional[List[Circle]]:
        """Detect inner circles by inverting the image"""
        inverted = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(inverted, (9, 9), 2)
        
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
            param1=50, param2=30, minRadius=5, maxRadius=60
        )
        
        if circles is None:
            return None
        
        return [Circle(int(x), int(y), int(r), 'inner') for (x, y, r) in circles[0]]
    
    def _detect_outer_circles(self, gray: np.ndarray) -> Optional[List[Circle]]:
        """Detect outer circles by adding original and inverted (fills donut)"""
        inverted = cv2.bitwise_not(gray)
        combined = cv2.addWeighted(gray, 0.5, inverted, 0.5, 0)
        combined = cv2.bitwise_not(combined)
        blur = cv2.GaussianBlur(combined, (9, 9), 2)
        
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
            param1=50, param2=30, minRadius=10, maxRadius=100
        )
        
        if circles is None:
            return None
        
        return [Circle(int(x), int(y), int(r), 'outer') for (x, y, r) in circles[0]]
    
    def _match_concentric_pairs(
        self, inner_circles: List[Circle], outer_circles: List[Circle]
    ) -> List[Tuple[int, int]]:
        """Match inner and outer circles with the same center"""
        concentric_centers = []
        used_outer = set()
        
        for inner in inner_circles:
            best_match = None
            best_distance = float('inf')
            
            for i, outer in enumerate(outer_circles):
                if i in used_outer:
                    continue
                
                distance = np.sqrt((inner.x - outer.x)**2 + (inner.y - outer.y)**2)
                
                if distance < 10 and outer.radius > inner.radius:
                    ratio = outer.radius / (inner.radius + 1)
                    if 1.3 < ratio < 3.0 and distance < best_distance:
                        best_distance = distance
                        best_match = (i, outer)
            
            if best_match:
                idx, outer = best_match
                used_outer.add(idx)
                center_x = int((inner.x + outer.x) / 2)
                center_y = int((inner.y + outer.y) / 2)
                concentric_centers.append((center_x, center_y))
        
        return concentric_centers
    
    def _select_four_corners(
        self, points: List[Tuple[int, int]], img_shape: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """Select the 4 points that best represent corners"""
        if len(points) < 4:
            return None
        
        pts = np.array(points)
        sums = pts[:, 0] + pts[:, 1]
        diffs = pts[:, 0] - pts[:, 1]
        
        tl_idx = np.argmin(sums)
        br_idx = np.argmax(sums)
        tr_idx = np.argmin(diffs)
        bl_idx = np.argmax(diffs)
        
        indices = {tl_idx, br_idx, tr_idx, bl_idx}
        if len(indices) < 4:
            return None
        
        return [tuple(pts[i]) for i in [tl_idx, tr_idx, br_idx, bl_idx]]


class PositionBasedMarkerDetector:
    """Fallback: detect any circles in corner regions"""
    
    def __init__(self, corner_margin: float = 0.12):
        self.corner_margin = corner_margin
    
    def find_corner_markers(self, img: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """Find markers purely by position in corners"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        circles_normal = self._detect_circles(gray, inverted=False)
        circles_inverted = self._detect_circles(gray, inverted=True)
        
        all_circles = []
        if circles_normal:
            all_circles.extend(circles_normal)
        if circles_inverted:
            all_circles.extend(circles_inverted)
        
        if not all_circles:
            return None
        
        corner_circles = self._assign_to_corners(all_circles, (h, w))
        
        for corner_name, candidates in corner_circles.items():
            if not candidates:
                return None
        
        markers = self._select_one_per_corner(corner_circles, (h, w))
        return markers
    
    def _detect_circles(self, gray: np.ndarray, inverted: bool) -> Optional[List[Tuple[int, int]]]:
        """Detect circles on normal or inverted image"""
        if inverted:
            gray = cv2.bitwise_not(gray)
        
        blur = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
            param1=50, param2=30, minRadius=5, maxRadius=100
        )
        
        if circles is None:
            return None
        
        return [(int(x), int(y)) for (x, y, r) in circles[0]]
    
    def _assign_to_corners(
        self, circles: List[Tuple[int, int]], img_shape: Tuple[int, int]
    ) -> Dict[str, List[Tuple[int, int]]]:
        """Assign each circle to a corner region"""
        h, w = img_shape
        margin_x = int(w * self.corner_margin)
        margin_y = int(h * self.corner_margin)
        
        corners = {
            'top_left': [], 'top_right': [],
            'bottom_left': [], 'bottom_right': []
        }
        
        for (x, y) in circles:
            if x < margin_x and y < margin_y:
                corners['top_left'].append((x, y))
            elif x > (w - margin_x) and y < margin_y:
                corners['top_right'].append((x, y))
            elif x < margin_x and y > (h - margin_y):
                corners['bottom_left'].append((x, y))
            elif x > (w - margin_x) and y > (h - margin_y):
                corners['bottom_right'].append((x, y))
        
        return corners
    
    def _select_one_per_corner(
        self, corner_circles: Dict[str, List[Tuple[int, int]]], img_shape: Tuple[int, int]
    ) -> List[Tuple[int, int]]:
        """Select the circle closest to each corner"""
        h, w = img_shape
        corner_targets = {
            'top_left': (0, 0), 'top_right': (w, 0),
            'bottom_left': (0, h), 'bottom_right': (w, h)
        }
        
        selected = []
        for corner_name in ['top_left', 'top_right', 'bottom_right', 'bottom_left']:
            candidates = corner_circles[corner_name]
            target = corner_targets[corner_name]
            closest = min(candidates, key=lambda c:
                np.sqrt((c[0] - target[0])**2 + (c[1] - target[1])**2)
            )
            selected.append(closest)
        
        return selected


# ============================================================================
# DOCUMENT PREPROCESSING
# ============================================================================

class DocumentPreprocessor:
    """Handles document deskewing, rotation, and cropping"""
    
    def __init__(self):
        self.processor = ImageProcessor()
        self.marker_detector = ConcentricMarkerDetector()
        self.position_detector = PositionBasedMarkerDetector()
    
    def deskew_and_crop(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str, np.ndarray]:
        """
        Complete preprocessing pipeline:
        1. Dewarp using corner markers (if available)
        2. Otherwise use smart cropping
        
        Returns: (processed_image, edge_detection, rotation_info, debug_preview)
        """
        debug_preview = img.copy()
        
        # Try corner marker detection
        if Config.USE_ALIGNMENT_MARKERS:
            result = self._dewarp_by_markers(img)
            if result is not None:
                dewarped, info = result
                edges = cv2.Canny(cv2.cvtColor(dewarped, cv2.COLOR_BGR2GRAY), 50, 150)
                return dewarped, edges, info, debug_preview
        
        # Fallback: smart crop only
        cropped = self._smart_crop(img)
        edges = cv2.Canny(cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY), 50, 150)
        return cropped, edges, "Smart crop only (no markers detected)", debug_preview
    
    def _dewarp_by_markers(self, img: np.ndarray) -> Optional[Tuple[np.ndarray, str]]:
        """Dewarp using corner markers"""
        
        # Try concentric marker detection
        corners = self.marker_detector.find_corner_markers(img)
        
        # Fallback to position-based
        if corners is None:
            corners = self.position_detector.find_corner_markers(img)
        
        if corners is None:
            return None
        
        # Apply perspective transform
        corners_array = np.array(corners, dtype="float32")
        warped = self.processor.four_point_transform(img, corners_array)
        
        # Crop to content
        cropped = self._smart_crop(warped)
        
        return cropped, "Dewarped using corner markers"
    
    def _smart_crop(self, img: np.ndarray) -> np.ndarray:
        """Crop to content by finding the paper boundary"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        
        cnts = self.processor.grab_contours(
            cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        )
        
        if not cnts:
            return img
        
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(img.shape[1] - x, w + 2*margin)
        h = min(img.shape[0] - y, h + 2*margin)
        
        cropped = img[y:y+h, x:x+w]
        
        # Resize to standard size
        target_w = 1600
        target_h = int(cropped.shape[0] * (target_w / cropped.shape[1]))
        resized = cv2.resize(cropped, (target_w, target_h))
        
        return resized


# ============================================================================
# ORIENTATION DETECTION
# ============================================================================

class OrientationDetector:
    """Detects and corrects document orientation"""
    
    def __init__(self):
        self.processor = ImageProcessor()
    
    def auto_rotate(self, img: np.ndarray) -> Tuple[np.ndarray, str, Dict[str, str]]:
        """Test all 4 orientations and return the best one"""
        rotations = [
            (img, "0° (Original)"),
            (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "90° CW"),
            (cv2.rotate(img, cv2.ROTATE_180), "180°"),
            (cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), "270° CW")
        ]
        
        best_img = img
        best_score = -1
        best_name = "0° (Original)"
        debug_scores = {}
        
        for rotated_img, name in rotations:
            total, anchor, logo = self._score_orientation(rotated_img)
            debug_scores[name] = f"Total:{int(total)} (Line:{int(anchor)} Logo:{int(logo)})"
            
            if total > best_score:
                best_score = total
                best_img = rotated_img
                best_name = name
        
        return best_img, best_name, debug_scores
    
    def _score_orientation(self, img: np.ndarray) -> Tuple[float, float, float]:
        """Score an orientation based on anchor line and logo detection"""
        h, w = img.shape[:2]
        small = cv2.resize(img, (800, int(800 * h / w)))
        h_s, w_s = small.shape[:2]
        
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        
        anchor_score = self._score_anchor_line(thresh, h_s, w_s)
        logo_score = self._score_logo(thresh, h_s, w_s)
        
        return anchor_score + logo_score, anchor_score, logo_score
    
    def _score_anchor_line(self, thresh: np.ndarray, h: int, w: int) -> float:
        """Score based on horizontal anchor line detection at TOP"""
        scan_h = int(h * Config.ANCHOR_LINE_SCAN_HEIGHT)
        roi = thresh[0:scan_h, :]
        
        kernel_len = int(w * 0.3)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 4))
        h_detect = cv2.morphologyEx(roi, cv2.MORPH_OPEN, h_kernel, iterations=1)
        
        cnts = self.processor.grab_contours(
            cv2.findContours(h_detect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        )
        
        max_score = 0
        for c in cnts:
            (_, _, cw, _) = cv2.boundingRect(c)
            if cw > w * 0.3:
                max_score = max(max_score, cw * 10)  # Boost score for top anchor
        
        return max_score
    
    def _score_logo(self, thresh: np.ndarray, h: int, w: int) -> float:
        """Score based on logo detection in top-left corner"""
        logo_h = int(h * Config.LOGO_SCAN_HEIGHT)
        logo_w = int(w * Config.LOGO_SCAN_WIDTH)
        roi = thresh[0:logo_h, 0:logo_w]
        
        total_pixels = logo_h * logo_w
        if total_pixels == 0:
            return 0
        
        white_pixels = cv2.countNonZero(roi)
        density = white_pixels / total_pixels
        
        if density > Config.LOGO_DENSITY_THRESHOLD:
            return 500
        return 0


# ============================================================================
# ANSWER BOX DETECTION
# ============================================================================

class AnswerBoxDetector:
    """Detects and organizes answer boxes on the OMR sheet"""
    
    def __init__(self):
        self.processor = ImageProcessor()
    
    def detect_boxes(
        self,
        img: np.ndarray,
        num_questions: int,
        num_columns: int
    ) -> Tuple[List[np.ndarray], int, np.ndarray]:
        """
        Detect answer boxes and organize into grid.
        Returns: (box_contours, header_cutoff_y, name_region_image)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        
        # Mask out header region
        masked_thresh, header_y = self._mask_header(thresh)
        
        # Find box candidates
        candidates = self._find_box_candidates(masked_thresh)
        
        if not candidates:
            raise ValueError("No answer boxes detected")
        
        # Extract name region
        top_box = min(candidates, key=lambda b: cv2.boundingRect(b)[1])
        name_region = self._extract_name_region(img, top_box)
        
        # Organize into grid
        grid = self._organize_grid(candidates, num_questions, num_columns, img.shape[1], img.shape[0])
        
        return grid, header_y, name_region
    
    def _mask_header(self, thresh: np.ndarray) -> Tuple[np.ndarray, int]:
        """Mask out header region by finding the thick anchor line"""
        h, w = thresh.shape
        
        # Search in top half of image
        scan_h = int(h * 0.50)
        roi = thresh[0:scan_h, :]
        
        # Detect thick horizontal lines using morphology
        # The anchor line should be at least 40% of page width
        kernel_len = int(w * 0.4)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
        detected = cv2.morphologyEx(roi, cv2.MORPH_OPEN, h_kernel, iterations=1)
        
        # Dilate vertically to make line more visible
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
        detected = cv2.dilate(detected, v_kernel, iterations=2)
        
        cnts = self.processor.grab_contours(
            cv2.findContours(detected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        )
        
        anchor_y = 0
        
        if cnts:
            # Find the longest horizontal line
            best_line = max(cnts, key=lambda c: cv2.boundingRect(c)[2])
            (x, y, cw, ch) = cv2.boundingRect(best_line)
            
            # Verify it's actually a long line (not noise)
            if cw > w * 0.4:
                # Use the BOTTOM of this line as the cutoff
                anchor_y = y + ch + 10  # Add small margin
        
        # If we didn't find the anchor, use a conservative estimate
        if anchor_y == 0:
            anchor_y = int(h * 0.20)
        
        # Apply mask
        masked = thresh.copy()
        masked[0:anchor_y, :] = 0
        
        return masked, anchor_y
    
    def _find_box_candidates(self, thresh: np.ndarray) -> List[np.ndarray]:
        """Find rectangular contours that match answer box criteria"""
        # We need to detect the BOXES, not the filled bubbles
        # So we look for edges/contours in the original threshold
        
        # First, let's find edges which will highlight the box borders
        edges = cv2.Canny(thresh, 50, 150)
        
        # Dilate slightly to connect broken lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=1)
        
        cnts = self.processor.grab_contours(
            cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        )
        
        candidates = []
        for c in cnts:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)
            
            if len(approx) == 4:
                (x, y, w, h) = cv2.boundingRect(approx)
                ar = w / float(h)
                
                # Answer boxes should be wide rectangles (4 bubbles side by side)
                if (w > Config.MIN_BOX_WIDTH and 
                    h > Config.MIN_BOX_HEIGHT and
                    Config.MIN_ASPECT_RATIO <= ar <= Config.MAX_ASPECT_RATIO):
                    candidates.append(approx)
        
        return candidates
    
    def _extract_name_region(self, img: np.ndarray, top_box: np.ndarray) -> np.ndarray:
        """Extract the name field region above the first box"""
        (x, y, w, h) = cv2.boundingRect(top_box)
        
        crop_y_start = max(0, y - int(h * 6.0))
        crop_y_end = max(0, y - int(h * 2.0))
        crop_x_start = max(0, x - 50)
        crop_x_end = img.shape[1]
        
        return img[crop_y_start:crop_y_end, crop_x_start:crop_x_end]
    
    def _organize_grid(
        self,
        candidates: List[np.ndarray],
        num_questions: int,
        num_columns: int,
        img_width: int,
        img_height: int
    ) -> List[np.ndarray]:
        """Organize detected boxes into a grid and infer missing boxes"""
        # Sort into columns
        columns = self._sort_into_columns(candidates, num_columns, img_width)
        
        # Infer missing boxes in each column
        q_per_col = (num_questions + num_columns - 1) // num_columns
        grid = []
        
        for col in columns:
            if col:
                inferred = self._infer_missing_boxes(col, q_per_col, img_height)
                grid.extend(inferred)
        
        return grid
    
    def _sort_into_columns(
        self,
        candidates: List[np.ndarray],
        num_columns: int,
        img_width: int
    ) -> List[List[np.ndarray]]:
        """Sort boxes into columns based on x-position"""
        sorted_by_x = sorted(candidates, key=lambda c: cv2.boundingRect(c)[0])
        col_width = img_width / num_columns
        columns = [[] for _ in range(num_columns)]
        
        for c in sorted_by_x:
            x = cv2.boundingRect(c)[0]
            col_idx = min(int(x // col_width), num_columns - 1)
            columns[col_idx].append(c)
        
        return columns
    
    def _infer_missing_boxes(
        self,
        detected: List[np.ndarray],
        total_expected: int,
        img_height: int
    ) -> List[np.ndarray]:
        """Infer positions of missing boxes based on detected ones"""
        if not detected:
            return []
        
        # Sort by y-position
        detected.sort(key=lambda b: cv2.boundingRect(b)[1])
        
        # Calculate median box height and spacing
        heights = [cv2.boundingRect(b)[3] for b in detected]
        median_h = np.median(heights) if heights else 50
        
        if len(detected) > 1:
            y_positions = [cv2.boundingRect(b)[1] for b in detected]
            steps = np.diff(y_positions)
            valid_steps = [s for s in steps if s < median_h * 2.0]
            median_step = np.median(valid_steps) if valid_steps else median_h * 1.2
        else:
            median_step = median_h * 1.2
        
        # Generate grid based on first box
        first_box = detected[0]
        (fx, fy, fw, fh) = cv2.boundingRect(first_box)
        
        inferred = []
        current_y = fy
        
        for _ in range(total_expected):
            if current_y + median_h > img_height:
                break
            
            pts = np.array([
                [fx, int(current_y)],
                [fx, int(current_y + median_h)],
                [fx + fw, int(current_y + median_h)],
                [fx + fw, int(current_y)]
            ], dtype=np.int32).reshape((-1, 1, 2))
            
            inferred.append(pts)
            current_y += median_step
        
        return inferred


# ============================================================================
# ANSWER GRADING
# ============================================================================

class AnswerGrader:
    """Grades individual answer bubbles"""
    
    OPTIONS = ['A', 'B', 'C', 'D']
    
    def __init__(self):
        self.processor = ImageProcessor()
    
    def grade_answer(
        self,
        thresh_img: np.ndarray,
        box_contour: np.ndarray,
        correct_answer: str
    ) -> GradingResult:
        """
        Grade a single answer box.
        Returns: GradingResult with marked answer and correctness
        """
        # Extract and warp the box
        warped = self.processor.four_point_transform(
            thresh_img,
            box_contour.reshape(4, 2)
        )
        
        # Detect marked bubble
        marked = self._detect_marked_bubble(warped)
        
        # Grade
        is_correct = (marked == correct_answer)
        
        return GradingResult(
            question_number=0,  # Will be set by caller
            marked_answer=marked,
            correct_answer=correct_answer,
            is_correct=is_correct
        )
    
    def _detect_marked_bubble(self, warped_box: np.ndarray) -> str:
        """Detect which bubble (A/B/C/D) is marked, or BLANK if none"""
        h, w = warped_box.shape
        step = w // 4
        
        pixel_counts = []
        margin_x = int(step * Config.BUBBLE_MARGIN_X)
        margin_y = int(h * Config.BUBBLE_MARGIN_Y)
        
        for i in range(4):
            start_x = (i * step) + margin_x
            end_x = ((i + 1) * step) - margin_x
            start_y = margin_y
            end_y = h - margin_y
            
            roi = warped_box[start_y:end_y, start_x:end_x]
            pixel_counts.append(cv2.countNonZero(roi))
        
        max_val = max(pixel_counts)
        
        if max_val < Config.NOISE_FLOOR:
            return "BLANK"
        
        best_idx = np.argmax(pixel_counts)
        return self.OPTIONS[best_idx]


# ============================================================================
# MAIN OMR PROCESSOR
# ============================================================================

class OMRProcessor:
    """Main class orchestrating the entire OMR processing pipeline"""
    
    def __init__(self):
        self.preprocessor = DocumentPreprocessor()
        self.orientation_detector = OrientationDetector()
        self.box_detector = AnswerBoxDetector()
        self.grader = AnswerGrader()
    
    def process_sheet(
        self,
        image_bytes: bytes,
        answer_key: Dict[int, str],
        num_questions: int,
        num_columns: int
    ) -> ProcessingResult:
        """
        Complete OMR processing pipeline.
        Returns: ProcessingResult with all data and debug images
        """
        try:
            # Decode image
            file_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
            img = cv2.imdecode(file_array, cv2.IMREAD_COLOR)
            
            if img is None:
                return self._error_result("Failed to decode image")
            
            # Step 1: Deskew and crop
            warped, edges, angle_info, crop_preview = self.preprocessor.deskew_and_crop(img)
            
            # Step 2: Detect orientation
            oriented, rotation_name, orientation_scores = self.orientation_detector.auto_rotate(warped)
            
            # Step 3: Detect answer boxes
            try:
                boxes, header_y, name_region = self.box_detector.detect_boxes(
                    oriented, num_questions, num_columns
                )
            except ValueError as e:
                return self._error_result(str(e), warped, edges, crop_preview)
            
            # Step 4: Grade answers
            results = self._grade_all_answers(
                oriented, boxes, answer_key, num_questions
            )
            
            # Step 5: Create debug visualization
            debug_img = self._create_debug_image(
                oriented, boxes, results, header_y
            )
            
            score = sum(r.points for r in results)
            
            return ProcessingResult(
                score=score,
                total_questions=num_questions,
                results=results,
                debug_image=debug_img,
                name_region=name_region,
                rotation_applied=rotation_name,
                orientation_scores=orientation_scores,
                warped_image=warped,
                edge_detection=edges,
                crop_preview=crop_preview,
                success=True
            )
            
        except Exception as e:
            return self._error_result(f"Processing error: {str(e)}")
    
    def _grade_all_answers(
        self,
        img: np.ndarray,
        boxes: List[np.ndarray],
        answer_key: Dict[int, str],
        num_questions: int
    ) -> List[GradingResult]:
        """Grade all detected answer boxes"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        
        results = []
        limit = min(len(boxes), num_questions)
        
        for q_idx in range(limit):
            correct = answer_key.get(q_idx + 1, "N/A")
            result = self.grader.grade_answer(thresh, boxes[q_idx], correct)
            result.question_number = q_idx + 1
            results.append(result)
        
        return results
    
    def _create_debug_image(
        self,
        img: np.ndarray,
        boxes: List[np.ndarray],
        results: List[GradingResult],
        header_y: int
    ) -> np.ndarray:
        """Create annotated debug image showing grading results"""
        debug = img.copy()
        
        # Draw header cutoff line
        cv2.line(debug, (0, header_y), (img.shape[1], header_y), (0, 0, 255), 3)
        
        # Draw each graded box
        for i, (box, result) in enumerate(zip(boxes[:len(results)], results)):
            color = (0, 255, 0) if result.is_correct else (0, 0, 255)
            cv2.drawContours(debug, [box], -1, color, 3)
            
            # Add text label
            M = cv2.moments(box)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                # Draw text with outline for visibility
                text = result.marked_answer
                cv2.putText(debug, text, (cX, cY), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(debug, text, (cX, cY), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return debug
    
    def _error_result(
        self,
        message: str,
        warped: Optional[np.ndarray] = None,
        edges: Optional[np.ndarray] = None,
        crop: Optional[np.ndarray] = None
    ) -> ProcessingResult:
        """Create an error result with placeholder data"""
        placeholder = np.zeros((100, 100, 3), dtype=np.uint8)
        
        return ProcessingResult(
            score=0,
            total_questions=0,
            results=[],
            debug_image=warped if warped is not None else placeholder,
            name_region=placeholder,
            rotation_applied="Error",
            orientation_scores={},
            warped_image=warped if warped is not None else placeholder,
            edge_detection=edges if edges is not None else placeholder[:, :, 0],
            crop_preview=crop if crop is not None else placeholder,
            success=False,
            error_message=message
        )


# ============================================================================
# PDF GENERATOR
# ============================================================================

class PDFGenerator:
    """Generates blank OMR answer sheets"""
    
    def __init__(self, logo_path: str = Config.LOGO_PATH):
        self.logo_path = logo_path
    
    def generate_sheet(
        self,
        total_questions: int,
        num_columns: int = 2,
        class_name: str = "",
        subject_name: str = "",
        dumb_printer_mode: bool = False
    ) -> io.BytesIO:
        """Generate a PDF answer sheet with alignment markers"""
        if not REPORTLAB_AVAILABLE:
            raise ImportError("ReportLab is required for PDF generation")
        
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4
        
        # Choose colors based on printer mode
        if dumb_printer_mode:
            primary_color = colors.HexColor('#0000FF')  # Blue instead of black
            secondary_color = colors.HexColor('#6666FF')  # Light blue instead of grey
        else:
            primary_color = colors.black
            secondary_color = colors.grey
        
        margin = Config.PDF_MARGIN
        top_y = height - margin
        
        # Draw corner alignment markers (circles) for dewarp detection
        if Config.USE_ALIGNMENT_MARKERS:
            marker_r = Config.MARKER_SIZE / 2
            positions = [
                (margin, height - margin),  # Top-left
                (width - margin, height - margin),  # Top-right
                (margin, margin),  # Bottom-left
                (width - margin, margin)  # Bottom-right
            ]
            c.setFillColor(primary_color)
            c.setStrokeColor(primary_color)
            c.setLineWidth(2)
            for (x, y) in positions:
                c.circle(x, y, marker_r, stroke=1, fill=1)
        
        # Layout calculations - REDUCED SPACING
        anchor_y = top_y - 50*mm
        grid_top_p1 = anchor_y - 10*mm  # Start boxes 10mm below anchor (was 25mm)
        grid_top_standard = top_y
        
        printable_width = width - (2 * margin)
        col_slot_width = printable_width / num_columns
        number_zone_w = col_slot_width * 0.18
        box_zone_w = col_slot_width * 0.82
        
        padding = 5
        box_w = min(box_zone_w - (padding * 2), 250)
        box_h = Config.PDF_BOX_HEIGHT
        row_gap = Config.PDF_ROW_GAP
        row_height = box_h + row_gap
        
        # Ensure solid bottom margin - minimum 20mm from bottom
        margin_bottom = 20*mm
        
        # Draw functions
        def draw_header():
            self._draw_logo(c, margin, top_y)
            self._draw_title(c, width, margin, top_y, primary_color)
            self._draw_info_fields(c, margin, width, top_y, class_name, subject_name, primary_color)
            self._draw_anchor_line(c, margin, width, anchor_y, primary_color)
        
        def draw_question(q_num, col_x, y):
            # Question number
            number_x = col_x + number_zone_w - 4
            c.setFont("Times-Bold", 11)
            c.setFillColor(primary_color)
            c.drawRightString(number_x, y + 12, f"{q_num}")
            
            # Answer box
            box_x = col_x + number_zone_w
            c.setLineWidth(1.5)
            c.setStrokeColor(primary_color)
            c.rect(box_x, y, box_w, box_h)
            
            # Bubble options
            options = ['A', 'B', 'C', 'D']
            step = box_w / 4
            c.setLineWidth(0.8)
            c.setStrokeColor(secondary_color)
            c.setFillColor(primary_color)
            c.setFont("Times-Roman", 10)
            
            for i, opt in enumerate(options):
                center_x = box_x + (i * step) + (step / 2)
                c.circle(center_x, y + box_h/2, 10, stroke=1, fill=0)
                c.drawCentredString(center_x, y + box_h/2 - 3, opt)
        
        # Layout questions
        draw_header()
        current_page = 1
        current_col = 0
        current_y = grid_top_p1 - box_h
        
        for q in range(1, total_questions + 1):
            col_x = margin + (current_col * col_slot_width)
            draw_question(q, col_x, current_y)
            current_y -= row_height
            
            # Check if we need to move to next column or page
            if current_y < margin_bottom:
                current_col += 1
                if current_col >= num_columns:
                    # New page
                    c.showPage()
                    current_page += 1
                    current_col = 0
                    # On subsequent pages, start at the very top (no header)
                    current_y = height - margin - box_h
                else:
                    # New column on same page
                    if current_page == 1:
                        # First page - start below anchor
                        current_y = grid_top_p1 - box_h
                    else:
                        # Subsequent pages - start at top
                        current_y = height - margin - box_h
        
        c.save()
        buffer.seek(0)
        return buffer
    
    def _draw_logo(self, c, margin, top_y):
        """Draw logo if available"""
        if Path(self.logo_path).exists():
            try:
                c.drawImage(
                    self.logo_path,
                    margin, top_y - 20*mm,
                    width=35*mm, height=20*mm,
                    preserveAspectRatio=True,
                    mask='auto'
                )
            except:
                pass
    
    def _draw_title(self, c, width, margin, top_y, primary_color):
        """Draw sheet title"""
        c.setFont("Times-Bold", 18)
        c.setFillColor(primary_color)
        c.drawRightString(width - margin, top_y - 15*mm, "ANSWER SHEET")
    
    def _draw_info_fields(self, c, margin, width, top_y, class_name, subject_name, primary_color):
        """Draw name, date, class, subject fields"""
        c.setFont("Times-Roman", 12)
        c.setLineWidth(1)
        c.setStrokeColor(primary_color)
        c.setFillColor(primary_color)
        
        # Row 1: Name and Date
        row1_y = top_y - 32*mm
        c.drawString(margin, row1_y, "NAME:")
        c.line(margin + 15*mm, row1_y - 2, margin + 100*mm, row1_y - 2)
        c.drawString(margin + 110*mm, row1_y, "DATE:")
        c.line(margin + 125*mm, row1_y - 2, width - margin, row1_y - 2)
        
        # Row 2: Class and Subject
        row2_y = top_y - 42*mm
        c.drawString(margin, row2_y, "CLASS:")
        if class_name:
            c.setFont("Times-Bold", 12)
            c.drawString(margin + 18*mm, row2_y, class_name)
            c.setFont("Times-Roman", 12)
        c.line(margin + 15*mm, row2_y - 2, margin + 100*mm, row2_y - 2)
        
        c.drawString(margin + 110*mm, row2_y, "SUBJECT:")
        if subject_name:
            c.setFont("Times-Bold", 12)
            c.drawString(margin + 135*mm, row2_y, subject_name)
            c.setFont("Times-Roman", 12)
        c.line(margin + 130*mm, row2_y - 2, width - margin, row2_y - 2)
    
    def _draw_anchor_line(self, c, margin, width, anchor_y, primary_color):
        """Draw thick horizontal anchor line"""
        c.setLineWidth(6)
        c.setStrokeColor(primary_color)
        c.line(margin, anchor_y, width - margin, anchor_y)


# ============================================================================
# STREAMLIT UI
# ============================================================================

def init_session_state():
    """Initialize Streamlit session state"""
    if 'answer_key' not in st.session_state:
        st.session_state.answer_key = {i: 'A' for i in range(1, 48)}
    if 'pdf_col_count' not in st.session_state:
        st.session_state.pdf_col_count = 2
    if 'graded_data' not in st.session_state:
        st.session_state.graded_data = pd.DataFrame()


def render_pdf_generator_tab():
    """Render the PDF sheet generator tab"""
    st.subheader("1. Configure Answer Sheet")
    
    col1, col2 = st.columns(2)
    with col1:
        q_count = st.number_input("Total Questions", 10, 200, 48, 10)
    with col2:
        class_val = st.text_input("Class Name", placeholder="e.g. 9th Grade Math")
    
    col3, col4 = st.columns(2)
    with col3:
        subject_val = st.text_input("Subject", placeholder="e.g. Geometry Final")
    with col4:
        st.write("Columns per Page:")
        c_minus, c_val, c_plus = st.columns([1, 1, 1])
        
        with c_minus:
            if st.button("➖", key="dec_col", use_container_width=True):
                if st.session_state.pdf_col_count > 1:
                    st.session_state.pdf_col_count -= 1
                    st.rerun()
        
        with c_val:
            st.markdown(
                f"<div style='text-align:center;font-size:24px;font-weight:bold'>{st.session_state.pdf_col_count}</div>",
                unsafe_allow_html=True
            )
        
        with c_plus:
            if st.button("➕", key="inc_col", use_container_width=True):
                if st.session_state.pdf_col_count < 4:
                    st.session_state.pdf_col_count += 1
                    st.rerun()
    
    # Dumb printer mode toggle
    st.divider()
    dumb_printer = st.checkbox(
        "🖨️ Dumb Printer Mode (Replace black ink with blue)",
        value=False,
        help="Some cheap printers struggle with black ink. This replaces all black with blue for better printing."
    )
    
    if dumb_printer:
        st.info("💡 Blue ink will be used instead of black. This helps with printers that have poor black ink quality.")
    
    # Sync answer key with question count
    if len(st.session_state.answer_key) != q_count:
        new_key = {i: st.session_state.answer_key.get(i, 'A') for i in range(1, q_count + 1)}
        st.session_state.answer_key = new_key
    
    st.divider()
    st.info("💡 **Required:** Use the generated PDF for best results.")
    
    if st.button("📄 Generate PDF Sheet", type="primary"):
        if not REPORTLAB_AVAILABLE:
            st.error("ReportLab library is required for PDF generation. Install with: pip install reportlab")
            return
        
        try:
            generator = PDFGenerator()
            pdf_data = generator.generate_sheet(
                q_count,
                st.session_state.pdf_col_count,
                class_val,
                subject_val,
                dumb_printer
            )
            filename = f"omr_sheet_{'blue' if dumb_printer else 'black'}.pdf"
            st.download_button(
                "📥 Download PDF",
                pdf_data,
                filename,
                "application/pdf"
            )
        except Exception as e:
            st.error(f"Error generating PDF: {e}")


def render_answer_key_tab(q_count: int):
    """Render the answer key configuration tab"""
    st.markdown("<h2 style='text-align:center'>Answer Key Configuration</h2>", unsafe_allow_html=True)
    
    if st.button("Reset Key to All A's"):
        st.session_state.answer_key = {i: 'A' for i in range(1, q_count + 1)}
        st.rerun()
    
    with st.form("key_form"):
        cols = st.columns(5)
        for i in range(1, q_count + 1):
            col = cols[(i-1) % 5]
            current = st.session_state.answer_key.get(i, 'A')
            idx = ['A', 'B', 'C', 'D'].index(current)
            st.session_state.answer_key[i] = col.selectbox(
                f"Q{i}",
                ['A', 'B', 'C', 'D'],
                key=f"key_{i}",
                index=idx
            )
        
        st.form_submit_button("💾 Save Answer Key", use_container_width=True)


def render_grading_tab(q_count: int):
    """Render the grading tab"""
    st.subheader("Grade Answer Sheet")
    
    uploaded_file = st.file_uploader(
        "Upload Completed Answer Sheet",
        type=['jpg', 'png', 'jpeg']
    )
    
    if uploaded_file is None:
        st.info("👆 Upload a scanned or photographed answer sheet to begin grading")
        return
    
    try:
        # Process the sheet
        processor = OMRProcessor()
        result = processor.process_sheet(
            uploaded_file.read(),
            st.session_state.answer_key,
            q_count,
            st.session_state.pdf_col_count
        )
        
        if not result.success:
            st.error(f"❌ Processing failed: {result.error_message}")
            st.write("### Debug Images")
            col1, col2 = st.columns(2)
            with col1:
                st.image(result.crop_preview, caption="Crop Detection", channels="BGR")
            with col2:
                st.image(result.edge_detection, caption="Edge Detection", channels="GRAY")
            return
        
        # Display processing info
        st.success(f"✅ Orientation: **{result.rotation_applied}** | Layout: **{st.session_state.pdf_col_count} Columns**")
        
        with st.expander("🔍 Debug: Orientation Scores"):
            for rotation, score in result.orientation_scores.items():
                st.text(f"{rotation}: {score}")
        
        # Debug images
        st.write("### 🔍 Processing Steps")
        col1, col2 = st.columns(2)
        with col1:
            st.image(result.crop_preview, caption="1. Document Detection", channels="BGR")
        with col2:
            st.image(result.edge_detection, caption="2. Content Analysis", channels="GRAY")
        
        st.divider()
        
        # Results section
        st.write("### 📊 Grading Results")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(result.name_region, caption="Name Field", channels="BGR")
            student_name = st.text_input("Student Name", key="student_name")
        
        with col2:
            percentage = result.percentage
            st.metric(
                "Final Grade",
                f"{int(percentage)}%",
                f"{result.score}/{result.total_questions} correct"
            )
            
            # Grade color indicator
            if percentage >= 90:
                grade_color = "🟢"
            elif percentage >= 70:
                grade_color = "🟡"
            else:
                grade_color = "🔴"
            st.markdown(f"### {grade_color} Grade: {int(percentage)}%")
        
        st.divider()
        
        # Detailed results
        col3, col4 = st.columns([1, 2])
        
        with col3:
            # Results table
            df_data = []
            for r in result.results:
                df_data.append({
                    "Q": r.question_number,
                    "Marked": r.marked_answer,
                    "Correct": r.correct_answer,
                    "✓": "✓" if r.is_correct else "✗"
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, height=400, use_container_width=True)
        
        with col4:
            st.image(result.debug_image, caption="Graded Sheet", channels="BGR", use_container_width=True)
        
        # Export options
        st.divider()
        col5, col6 = st.columns(2)
        
        with col5:
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Results (CSV)",
                csv_data,
                f"grading_results_{student_name or 'unknown'}.csv",
                "text/csv"
            )
        
        with col6:
            # Save debug image
            _, buffer = cv2.imencode('.jpg', result.debug_image)
            st.download_button(
                "📥 Download Annotated Image",
                buffer.tobytes(),
                f"graded_sheet_{student_name or 'unknown'}.jpg",
                "image/jpeg"
            )
    
    except Exception as e:
        st.error(f"❌ Error processing sheet: {str(e)}")
        st.exception(e)


def main():
    """Main application entry point"""
    st.set_page_config(page_title="Yeshiva OMR Grader", layout="wide")
    
    st.title("📦 Yeshiva OMR Grader - Refactored")
    st.caption("Professional optical mark recognition system for grading multiple-choice tests")
    
    init_session_state()
    
    # Get current question count from answer key
    q_count = len(st.session_state.answer_key)
    
    # Tabs
    tab1, tab2, tab3 = st.tabs([
        "1️⃣ Generate Sheet",
        "2️⃣ Answer Key",
        "3️⃣ Grade Tests"
    ])
    
    with tab1:
        render_pdf_generator_tab()
    
    with tab2:
        render_answer_key_tab(q_count)
    
    with tab3:
        render_grading_tab(q_count)


if __name__ == "__main__":
    main()
