import cv2
import os

def frame_by_frame_subtraction(video_path):
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found.")
        return

    cap = cv2.VideoCapture(video_path)
    ret, prev_frame = cap.read()
    if not ret:
        return
        
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    while True:
        ret, current_frame = cap.read()
        if not ret:
            break

        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate absolute difference between current and previous frame
        diff = cv2.absdiff(current_gray, prev_gray)
        
        # Threshold to get a binary mask
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        cv2.imshow(f'Frame-by-Frame - {video_path}', thresh)
        
        # Update previous frame
        prev_gray = current_gray

        if cv2.waitKey(30) & 0xFF == 27: # Press ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    videos = ['boat.mp4', 'pedestrians.mp4', 'vehicles.mp4']
    for vid in videos:
        print(f"Testing Frame-by-Frame on {vid}...")
        frame_by_frame_subtraction(vid)