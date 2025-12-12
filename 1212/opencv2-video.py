import cv2
###### 영상 읽기 #######

# pixabay 에서 영상하나 다운로드해서 가져오기
cap = cv2.VideoCapture("video/dog.mp4")

### cap.get(속성): 해당 영상의 속성들 가져오기
print(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # 640, 원본영상의 가로길이
print(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) # 360.0, 원본영상의 세로길이
print(cap.get(cv2.CAP_PROP_FPS)) #30.0, 원본영의 기본 fps(초당 프레임 재생 속도)
print(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # 361.0, 원본영상의 총 프레임 수
print(cap.get(cv2.CAP_PROP_POS_FRAMES)) # 0.0, 현재 프레임 번호(프레임을 읽기 전엔 0)

''' 아래까지 다 쓰고나서 두번째 돌릴 때 설정해보기'''
cap.set(cv2.CAP_PROP_POS_FRAMES, 200) # 속성들을 재설정할 수 있다. 
# (프레임 시작점을 변경해서 영상이 빨리 끝나게 됨.)
print("=== ===")
### cap.isOpened(): 정상적으로 파일이 열렸는지, (카메라 사용시 카메라가 연결됐는지) 확인
# 파일이 손상되거나 경로가 틀리면 false
                
### cap.read(): ret 과 frame 에 대한 값을 반환
# ret: 프레임을 정상적으로 읽었는지 True or False 값으로 반환한다.
# frame: 읽어온 실제 영상 데이터의 한 프레임(이미지 numpy 배열), ret이 False일 때는 None 값을 가짐
# frame은 이미지 데이터이기 때문에 imshow로 화면에 보여줄 수 있다.

### cap.release(): 영상 재생이 끝나고 메모리, 카메라 점유 등 자원을 반납하는 함수.


if cap.isOpened():
    while True:
        ret, frame = cap.read() # 변수명은 꼭 ret, frame이 아녀도 상관 없다. 받아주는 순서가 중요
        if not ret:
            print("불러올 프레임이 없습니다.")
            break # 영상 끝나면 종료

        cv2.imshow("video", frame)

        # 프레임마다 0.03초 동안 키 입력을 기다리고 입력이 q라면 창 종료
        # waitKey로 전달되는 인자가 재생속도를 제어하는 역할도 함
        '''(참고) cv2.waitKey(30)==ord('q') 도 정상동작하지만 비트연산을 하여 좀 더 안전하게 비교하는게 표준 
        (일부 운영체제에서 waitKey가 32비트 정수를 반환하기도 함)'''
        if cv2.waitKey(30) & 0xFF==ord('q'): 
            break
else:
    print("비디오파일 열기 불가")
    exit()

cap.release()
cv2.destroyAllWindows()
