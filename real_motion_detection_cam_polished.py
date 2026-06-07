import cv2
import numpy as np

camera = cv2.VideoCapture(0)
success, previous_frame = camera.read()

while camera.isOpened():
    success, current_frame = camera.read()
    if not success:
        break

    frame_difference = cv2.absdiff(previous_frame, current_frame)
    gray_frame = cv2.cvtColor(frame_difference, cv2.COLOR_BGR2GRAY)
    blurred_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)
    _, threshold_frame = cv2.threshold(blurred_frame, 20, 255, cv2.THRESH_BINARY)

    dilation_kernel = np.ones((5, 5), np.uint8)
    dilated_frame = cv2.dilate(threshold_frame, dilation_kernel, iterations=3)
    contours, _ = cv2.findContours(dilated_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_detected = False
    for contour in contours:
        if cv2.contourArea(contour) < 5000:
            continue
        motion_detected = True
        start_x, start_y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(previous_frame, (start_x, start_y), (start_x + width, start_y + height), (0, 255, 0), 2)

    cv2.imshow('meowCam', previous_frame)
    previous_frame = current_frame

    if cv2.waitKey(1) == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
