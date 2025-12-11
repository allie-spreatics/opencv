import cv2 as cv

# camera 로 영상정보 읽고, 
cap = cv.VideoCapture(0) # 경로가 아닌 기기정보
if cap.isOpened():
    while True:
        ret, img = cap.read()
        if ret:
            cv.imshow('camera', img)
            if cv.waitKey(10) != -1: # -1을 반환하는 key 값이 아니라면 사진 캡쳐(숫자나 문자 키보드만 캡쳐됨)
                cv.imwrite(f'output/picture.jpg', img )
                break
cap.release()
cv.destroyAllWindows()