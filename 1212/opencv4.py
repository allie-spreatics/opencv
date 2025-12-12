import cv2 as cv
# 비디오로 저장해보기?

cap =cv.VideoCapture(0)
fourcc = cv.VideoWriter_fourcc(*"mp4v") # mp4저장에 안정적인 코덱..
print(fourcc) # 코덱이 정수로 변환된 값

#### VideoWriter 인자로 전달해주어야 하는 값 설정 ####
fps = cap.get(cv.CAP_PROP_FPS) # 카메라의 기본 fps 값

# 카메라의 가로세로값 가져와서 반올림
width = round(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = round(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
print(width, height)

# 최종 출력물
out = cv.VideoWriter("output/store.mp4", fourcc, fps, (width, height))


#### 카메라 값 읽어오기
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    out.write(frame) # 만들어둔 VideoWriter 객체에 프레임 하나하나 저장
    cv.imshow("camera window", frame)

    if cv.waitKey(int(1000/fps)) == ord("q"): 
        cv.imwrite("output/cv4-capture.png", frame) # 마지막 프레임 저장
        break

out.release()
cap.release()
cv.destroyAllWindows()

### (추가) 해보기! 저장된 캡쳐 사진이랑 영상정보 바로 읽어와보기.
cv4_capture_image = cv.imread("output/cv4-capture.png")
cv.imshow("capture image window", cv4_capture_image)

cv4_capture_video = cv.VideoCapture("output/store.mp4")

while cv4_capture_video.isOpened():
    ret, frame = cv4_capture_video.read()

    if not ret: # 영상 끝까지 재생하면 자동 종료
        break

    cv.imshow("capture video window", frame)

    if cv.waitKey(int(1000/fps)) > 0: # 주어진 fps 만큼 기다리라는 뜻ㅇ;ㅁ
        # key = cv.waitKey(0) # 0은 무한대기, 즉 사용자가 끄기 전엔 윈도우가 꺼지지 않음

        break

    # 끝까지 봐라 그냥
cv4_capture_video.release()
cv.destroyAllWindows()
