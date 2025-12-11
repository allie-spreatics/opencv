import cv2 as cv
capture = cv.VideoCapture(0)
capture.set(cv.CAP_PROP_FRAME_WIDTH, 200)
capture.set(cv.CAP_PROP_FRAME_HEIGHT, 300)

capture.set(cv.CAP_PROP_FPS, 10) 

# (내 카메라가 그렇다.)
# ※ 일부 카메라는 지원하는 해상도,FPS만 설정되므로 원하는 값이 그대로 적용되지 않을 수도 있음 

while cv.waitKey(10) < 0: # ascii 반환 키보드 눌리면
    ret, frame = capture.read()
    cv.imshow("VideoFrame", frame)

capture.release()
cv.destroyAllWindows()