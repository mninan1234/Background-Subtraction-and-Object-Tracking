import cv2
import numpy as np
import os

def last_k_frames_subtraction(video_path, k=50):
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found.")
        return

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Jump to the last K frames
    start_frame_for_bg = max(0, total_frames - k)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_for_bg)

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    if not frames:
        return

    # Compute the median frame to use as the background model
    background_model = np.median(frames, axis=0).astype(np.uint8)

    # Reset video back to the beginning
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Subtract the static background model
        diff = cv2.absdiff(background_model, gray_frame)
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        cv2.imshow(f'Last {k} Frames - {video_path}', thresh)

        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    videos = ['boat.mp4', 'pedestrians.mp4', 'vehicles.mp4']
    for vid in videos:
        print(f"Testing Last K frames on {vid}...")
        last_k_frames_subtraction(vid, k=50)