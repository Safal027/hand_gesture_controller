import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import pyautogui
import math
import numpy as np
import time
from pathlib import Path

screen_w, screen_h = pyautogui.size()

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

latest_result = None


def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

path_to_model = f"{Path(__file__).resolve().parent.parent /
                   "hand_landmarker_model" / "hand_landmarker.task"}"

options = vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=path_to_model),
    num_hands=1,
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=result_callback
)

detector = vision.HandLandmarker.create_from_options(options)

start_time = time.time()

prev_time = 0
count = 0

frame_reduction = 90

touch_threshold = 30

smoothening_val = 4

clicked_down_left = False
clicked_down_right = False
double_clicked_down_left = False
copied = False
ready_to_copy = False


prev_loc_x = 0
prev_loc_y = 0
curr_loc_x = 0
curr_loc_y = 0

while True:

    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)

    timestamp_ms = int((time.time() - start_time) * 1000)
    results = detector.detect_async(mp_image, timestamp_ms)

    h, w, _ = img.shape

    cv2.rectangle(img, (frame_reduction, frame_reduction),
                  (w-frame_reduction, h-frame_reduction), (255, 255, 255), 2)

    if latest_result and latest_result.hand_landmarks:

        for hand_landmarks in latest_result.hand_landmarks:
            for landmark in hand_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(img, (cx, cy), 5, (0, 255, 0), -1)

        thumb_tip = hand_landmarks[4]
        middle_tip = hand_landmarks[12]
        index_tip = hand_landmarks[8]
        ring_tip = hand_landmarks[16]
        pinky_mcp = hand_landmarks[17]
        middle_pip = hand_landmarks[10]
        ring_pip = hand_landmarks[14]
        pinky_tip = hand_landmarks[20]

        thumb_tip_px = (int(thumb_tip.x*w), int(thumb_tip.y*h))
        middle_tip_px = (int(middle_tip.x*w), int(middle_tip.y*h))
        index_tip_px = (int(index_tip.x*w), int(index_tip.y*h))
        ring_tip_px = (int(ring_tip.x*w), int(ring_tip.y*h))
        pinky_mcp_px = (int(pinky_mcp.x*w), int(pinky_mcp.y*h))
        middle_pip_px = (int(middle_pip.x*w), int(middle_pip.y*h))
        ring_pip_px = (int(ring_pip.x*w), int(ring_pip.y*h))
        pinky_tip_px = (int(pinky_tip.x*w), int(pinky_tip.y*h))

        distance_btwn_thumb_middle = math.dist(thumb_tip_px, middle_tip_px)
        distance_btwn_thumb_index = math.dist(thumb_tip_px, index_tip_px)
        distance_btwn_thumb_ring = math.dist(thumb_tip_px, ring_tip_px)
        distance_btwn_thumb_middle_pip = math.dist(
            thumb_tip_px, middle_pip_px)
        distance_btwn_thumb_ring_pip = math.dist(thumb_tip_px, ring_pip_px)
        distance_btwn_thumb_pinky_tip = math.dist(
            thumb_tip_px, pinky_tip_px)

        if distance_btwn_thumb_middle < touch_threshold:
            screen_x = float(
                np.interp(middle_tip_px[0], (frame_reduction, w-frame_reduction), (0, screen_w)))
            screen_y = float(
                np.interp(middle_tip_px[1], (frame_reduction, h-frame_reduction), (0, screen_h)))

            curr_loc_x = prev_loc_x+(screen_x-prev_loc_x)/smoothening_val
            curr_loc_y = prev_loc_y+(screen_y-prev_loc_y)/smoothening_val

            pyautogui.moveTo(curr_loc_x, curr_loc_y)

            prev_loc_x = curr_loc_x
            prev_loc_y = curr_loc_y

        if distance_btwn_thumb_index < touch_threshold and distance_btwn_thumb_middle > touch_threshold:
            clicked_down_left = True
        if clicked_down_left == True and distance_btwn_thumb_index > touch_threshold:
            pyautogui.click()
            clicked_down_left = False

        if distance_btwn_thumb_ring < touch_threshold and distance_btwn_thumb_middle > touch_threshold:
            clicked_down_right = True
        if clicked_down_right == True and distance_btwn_thumb_index > touch_threshold:
            pyautogui.rightClick()
            clicked_down_right = False

        if distance_btwn_thumb_middle_pip < touch_threshold and distance_btwn_thumb_middle > touch_threshold:
            pyautogui.scroll(-50)

        if distance_btwn_thumb_ring_pip < touch_threshold and distance_btwn_thumb_middle > touch_threshold and distance_btwn_thumb_ring > touch_threshold:
            pyautogui.scroll(50)

        if distance_btwn_thumb_pinky_tip < touch_threshold and distance_btwn_thumb_middle > touch_threshold:
            ready_to_copy = True
        if ready_to_copy == True and distance_btwn_thumb_pinky_tip > touch_threshold:
            if copied == False:
                pyautogui.hotkey("ctrl", "c")
                copied = True
            else:
                pyautogui.hotkey("ctrl", "v")
                copied = False
            ready_to_copy = False

    curr_time = time.time()
    fps = int(1/(curr_time-prev_time))
    prev_time = curr_time

    if count % 10 == 0:
        fps_slowed = fps
    cv2.putText(img, str(fps_slowed), (10, 30), 1, 3, (255, 0, 255), 3)
    count = count+1

    cv2.imshow("", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
