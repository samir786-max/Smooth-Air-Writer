import cv2

def draw_ui(frame, mode):
    # Professional Overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (640, 60), (50, 50, 50), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    color = (0, 255, 0)
    if mode == "WRITE": color = (0, 0, 255)
    if mode == "ERASE": color = (255, 165, 0) # Orange for Erase

    cv2.putText(frame, f"SYSTEM STATUS: {mode}", (20, 40), 
                cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)
    
    # Bottom Instruction Bar
    cv2.putText(frame, "[S] Save & Recognize | [C] Clear | [Q] Quit", (140, 465), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)