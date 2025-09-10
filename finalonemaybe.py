import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import re
import matplotlib.pyplot as plt

class BowlingScoreScanner:
    def __init__(self):
        # Configure Tesseract for better number recognition
        self.tesseract_config = '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789X/-'
        
    def preprocess_image(self, image_path):
        """Enhanced preprocessing for better OCR accuracy with improved grayscaling"""
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Could not load image")
        
        # Convert to grayscale FIRST for better text recognition
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Multiple thresholding approaches - we'll try several
        # 1. Otsu's thresholding
        _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 2. Adaptive threshold with different parameters
        adaptive1 = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8)
        adaptive2 = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 8)
        
        # 3. Simple binary threshold
        _, binary = cv2.threshold(enhanced, 127, 255, cv2.THRESH_BINARY)
        
        # Try inverted versions too (white text on dark background)
        otsu_inv = cv2.bitwise_not(otsu)
        adaptive1_inv = cv2.bitwise_not(adaptive1)
        
        # Store all versions for testing
        processed_versions = {
            'otsu': otsu,
            'otsu_inv': otsu_inv,
            'adaptive_gaussian': adaptive1,
            'adaptive_gaussian_inv': adaptive1_inv,
            'adaptive_mean': adaptive2,
            'binary': binary,
            'enhanced_gray': enhanced
        }
        
        return img, processed_versions
    
    def detect_frame_regions(self, image):
        """Detect individual bowling frame regions using contours"""
        # Find contours
        contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and aspect ratio
        frame_regions = []
        height, width = image.shape
        min_area = (width * height) * 0.01  # At least 1% of image
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Bowling frames are typically wider than tall
                if 0.5 < aspect_ratio < 5.0:
                    frame_regions.append((x, y, w, h))
        
        # Sort regions by x-coordinate (left to right)
        frame_regions.sort(key=lambda x: x[0])
        
        return frame_regions
    
    def segment_frames_by_grid(self, image):
        """Alternative approach: segment frames by dividing image into grid"""
        height, width = image.shape
        
        # Assume 10 frames in a standard bowling game
        frame_width = width // 9
        frames = []
        
        for i in range(9):
            x_start = i * frame_width
            x_end = (i + 1) * frame_width
            
            # Extract frame region
            frame_img = image[0:height, x_start:x_end]
            frames.append((x_start, 0, frame_width, height, frame_img))
        
        return frames
    
    def extract_text_from_region(self, processed_versions, region):
        """Extract text from a specific region using multiple preprocessing approaches"""
        x, y, w, h = region[:4]
        
        best_text = ""
        best_confidence = 0
        
        # Try each preprocessing version
        for version_name, image in processed_versions.items():
            roi = image[y:y+h, x:x+w]
            
            # Skip if ROI is too small
            if roi.size == 0:
                continue
            
            # Resize region for better OCR (make it larger)
            scale_factor = 4  # Increased scale factor
            try:
                roi_resized = cv2.resize(roi, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
                
                # Additional morphological operations for text clarity
                kernel = np.ones((2, 2), np.uint8)
                roi_resized = cv2.morphologyEx(roi_resized, cv2.MORPH_CLOSE, kernel)
                roi_resized = cv2.morphologyEx(roi_resized, cv2.MORPH_OPEN, kernel)
                
                # Convert to PIL for Tesseract
                pil_roi = Image.fromarray(roi_resized)
                
                # Multiple OCR configurations to try
                configs = [
                    '--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789X/-',  # Single word
                    '--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789X/-',  # Single text line
                    '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789X/-',  # Single uniform block
                    '--oem 3 --psm 13 -c tessedit_char_whitelist=0123456789X/-', # Raw line
                ]
                
                for config in configs:
                    try:
                        # Get text and confidence
                        text = pytesseract.image_to_string(pil_roi, config=config).strip()
                        
                        # Simple confidence scoring - prefer longer, valid results
                        confidence = 0
                        if text:
                            # Check for valid bowling characters
                            valid_chars = len([c for c in text.upper() if c in '0123456789X/-'])
                            total_chars = len(text)
                            if total_chars > 0:
                                confidence = (valid_chars / total_chars) * 100
                        
                        # Prefer results with actual content and good confidence
                        if text and len(text) > 0 and confidence > best_confidence:
                            best_text = text
                            best_confidence = confidence
                            
                    except Exception as e:
                        continue
                        
            except Exception as e:
                continue
        
        # Clean and validate the best result
        if best_text:
            best_text = re.sub(r'[^0-9X/\-]', '', best_text.upper())
        
        return best_text
    
    def parse_bowling_scores(self, extracted_texts):
        """Parse extracted text into bowling scores"""
        scores = {}
        
        for i, text in enumerate(extracted_texts, 1):
            # Clean the text
            cleaned_text = re.sub(r'[^0-9X/\-]', '', text.upper())
            
            # Parse bowling notation (frame 10 has special rules)
            is_frame_10 = (i == 10)
            frame_score = self.parse_frame_score(cleaned_text, is_frame_10)
            scores[f'Frame_{i}'] = frame_score
        
        return scores
    
    def parse_frame_score(self, text, is_frame_10=False):
        """Parse individual frame score with special handling for frame 10"""
        if not text:
            if is_frame_10:
                return {'roll1': '', 'roll2': '', 'roll3': '', 'total': ''}
            return {'roll1': '', 'roll2': '', 'total': ''}
        
        # Clean the text more aggressively
        text = re.sub(r'[^0-9X/\-]', '', text.upper())
        text = text.replace('O', '0')  # Common OCR mistake
        
        if is_frame_10:
            # Frame 10 can have up to 3 rolls
            # Handle strikes and spares specially in frame 10
            
            if len(text) >= 3:
                # Three characters - could be XXX, X12, 1/X, etc.
                return {
                    'roll1': text[0] if text[0] else '',
                    'roll2': text[1] if len(text) > 1 else '',
                    'roll3': text[2] if len(text) > 2 else '',
                    'total': ''
                }
            elif len(text) == 2:
                # Two characters
                if 'X' in text:
                    if text[0] == 'X':
                        return {'roll1': 'X', 'roll2': text[1], 'roll3': '', 'total': ''}
                    else:
                        return {'roll1': text[0], 'roll2': 'X', 'roll3': '', 'total': ''}
                elif '/' in text:
                    return {'roll1': text[0], 'roll2': '/', 'roll3': '', 'total': ''}
                else:
                    return {'roll1': text[0], 'roll2': text[1], 'roll3': '', 'total': ''}
            elif len(text) == 1:
                return {'roll1': text[0], 'roll2': '', 'roll3': '', 'total': ''}
            else:
                return {'roll1': '', 'roll2': '', 'roll3': '', 'total': ''}
        
        else:
            # Regular frames (1-9)
            # Handle strikes
            if 'X' in text:
                return {'roll1': 'X', 'roll2': '', 'total': ''}
            
            # Handle spares
            if '/' in text:
                parts = text.split('/')
                if len(parts) >= 2:
                    return {'roll1': parts[0] if parts[0] else '', 'roll2': '/', 'total': ''}
                else:
                    # Find position of /
                    slash_pos = text.index('/')
                    if slash_pos > 0:
                        return {'roll1': text[slash_pos-1], 'roll2': '/', 'total': ''}
                    else:
                        return {'roll1': '', 'roll2': '/', 'total': ''}
            
            # Handle regular scores and misses
            if len(text) >= 2:
                return {'roll1': text[0], 'roll2': text[1], 'total': ''}
            elif len(text) == 1:
                return {'roll1': text[0], 'roll2': '', 'total': ''}
            
            return {'roll1': text, 'roll2': '', 'total': ''}
    
    def scan_scorecard(self, image_path):
        """Main function to scan bowling scorecard"""
        try:
            print("Starting image preprocessing...")
            # Preprocess image with multiple versions
            original, processed_versions = self.preprocess_image(image_path)
            
            # Use the best version for frame detection (usually otsu works well)
            detection_image = processed_versions['otsu']
            
            print("Detecting frame regions...")
            # Try contour-based detection first
            frame_regions = self.detect_frame_regions(detection_image)
            
            # If contour detection fails, use grid-based approach
            if len(frame_regions) < 5:  # Less than 5 frames detected
                print("Using grid-based frame detection...")
                frame_data = self.segment_frames_by_grid(detection_image)
                frame_regions = [(x, y, w, h) for x, y, w, h, _ in frame_data]
            
            print(f"Detected {len(frame_regions)} frame regions")
            
            # Extract text from each frame using all preprocessing versions
            print("Extracting text from frames...")
            extracted_texts = []
            for i, region in enumerate(frame_regions):
                text = self.extract_text_from_region(processed_versions, region)
                extracted_texts.append(text)
                print(f"Frame {i+1}: Raw OCR = '{text}'")
            
            # Parse the scores
            print("Parsing bowling scores...")
            scores = self.parse_bowling_scores(extracted_texts)
            
            # Simple visualization without the complex subplot
            print("Creating visualization...")
            self.simple_visualization(original, frame_regions, extracted_texts)
            
            return scores
            
        except Exception as e:
            print(f"Error scanning scorecard: {str(e)}")
            import traceback
            traceback.print_exc()
            return {}
    
    def simple_visualization(self, image, regions, texts):
        """Simple visualization without complex subplots"""
        try:
            result_img = image.copy()
            
            for i, (region, text) in enumerate(zip(regions, texts)):
                x, y, w, h = region
                
                # Draw bounding box
                cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Add frame number
                cv2.putText(result_img, f'F{i+1}', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
                # Add extracted text
                cv2.putText(result_img, text, (x, y + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            
            # Display result
            plt.figure(figsize=(15, 8))
            plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
            plt.title('Bowling Scorecard Analysis')
            plt.axis('off')
            plt.show()
            
        except Exception as e:
            print(f"Visualization failed: {e}")

# Usage example
def main():
    scanner = BowlingScoreScanner()
    
    # Replace with your image path
    image_path = "scoretest4.jpg"
    
    print("Scanning bowling scorecard...")
    scores = scanner.scan_scorecard(image_path)
    
    print("\nExtracted Scores:")
    print("-" * 50)
    for frame, score in scores.items():
        print(f"{frame}: {score}")
    
    # Calculate total score if possible
    total_score = calculate_bowling_total(scores)
    if total_score:
        print(f"\nCalculated Total Score: {total_score}")

def calculate_bowling_total(scores):
    """Calculate total bowling score from parsed frames"""
    try:
        total = 0
        frame_totals = []
        
        for i in range(1, 11):  # 10 frames
            frame_key = f'Frame_{i}'
            if frame_key not in scores:
                continue
                
            frame = scores[frame_key]
            
            if i == 10:  # Special handling for frame 10
                roll1 = frame.get('roll1', '')
                roll2 = frame.get('roll2', '')
                roll3 = frame.get('roll3', '')
                
                frame_score = 0
                if roll1 == 'X':
                    frame_score += 10
                elif roll1.isdigit():
                    frame_score += int(roll1)
                
                if roll2 == 'X':
                    frame_score += 10
                elif roll2 == '/':
                    frame_score = 10  # Spare
                elif roll2.isdigit():
                    frame_score += int(roll2)
                
                if roll3 == 'X':
                    frame_score += 10
                elif roll3.isdigit():
                    frame_score += int(roll3)
                
                total += frame_score
                
            else:  # Regular frames 1-9
                roll1 = frame.get('roll1', '')
                roll2 = frame.get('roll2', '')
                
                # Strike
                if roll1 == 'X':
                    frame_score = 10
                    frame_totals.append(frame_score)
                    total += frame_score
                    
                # Spare
                elif roll2 == '/':
                    frame_score = 10
                    frame_totals.append(frame_score)
                    total += frame_score
                    
                # Regular score
                else:
                    try:
                        r1 = int(roll1) if roll1.isdigit() else 0
                        r2 = int(roll2) if roll2.isdigit() else 0
                        frame_score = r1 + r2
                        frame_totals.append(frame_score)
                        total += frame_score
                    except ValueError:
                        continue
        
        return total
        
    except Exception as e:
        print(f"Error calculating total: {e}")
        return None

if __name__ == "__main__":
    main()