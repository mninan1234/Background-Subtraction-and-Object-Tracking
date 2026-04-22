import cv2
import numpy as np
import os

def first_k_frames_subtraction(video_path, k=50):
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found.")
        return

    cap = cv2.VideoCapture(video_path)
    frames = []

    # Read the first K frames
    for _ in range(k):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    if not frames:
        return

    # Compute the median frame to use as the background model
    background_model = np.median(frames, axis=0).astype(np.uint8)

    # Reset video to the beginning to apply the background subtraction
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Subtract the static background model
        diff = cv2.absdiff(background_model, gray_frame)
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        cv2.imshow(f'First {k} Frames - {video_path}', thresh)

        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    videos = ['boat.mp4', 'pedestrians.mp4', 'vehicles.mp4']
    for vid in videos:
        print(f"Testing First K frames on {vid}...")
        first_k_frames_subtraction(vid, k=50)