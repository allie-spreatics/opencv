import cv2 as cv

# 가상환경 확인
# import sys
# print(sys.executable)
##############

###### 1. 이미지 불러서 창으로 띄우기 #######


### 1-1. cv.imread(이미지경로): 이미지를 반환 ###
# 이미지 읽어오기, 이미지의 경로명을 작성 (상대경로, 절대경로 둘 다 가능)
img = cv.imread("images/dogs.jpg") 
img2 = cv.imread("images/dogs.jpg", cv.IMREAD_GRAYSCALE)

# 참고: 상대경로 쓰기 위해서는 파일 기준이 아니고 터미널 기준임

### 1-2. cv.imshow(윈도우이름, 읽어온 이미지): 이미지 새창으로 열기 ###
# 윈도우 이름? 창이 뜨면 상단바에 나타나는 이름
# (참고: 윈도우의 크기는 원본 사진의 크기, )
cv.imshow("img - dog1",img) 
cv.imshow("img - dog2", img2)

### 1-3. cv.waitKey(시간초): ascii code 반환, ###
# (아스키코드가 없는 키보드를 눌러서 꺼지거나 자동으로 꺼지거나 클릭으로 끈다면 -1 반환)
# 윈도우가 시간초만큼 대기 후에 꺼진다. (1000이 1초)
# waitkey 가 없으면 윈도우가 대기하지 않고 바로 꺼진다.
key = cv.waitKey(0) # 0은 무한대기, 즉 사용자가 끄기 전엔 윈도우가 꺼지지 않음
print(key) # 사용자가 입력한 키의 ascii 코드 출력 (A라면 65, B라면 66, a라면 97)

# 직접 아스키코드와 문자 변환해서 확인해보기
changeToChar = chr(key)
changeToAscii = ord(changeToChar)
print(f"문자: {changeToChar}, ASCII code: {changeToAscii}")

cv.destroyAllWindows() 
'''
'''

###### 이미지 저장, shape 확인 ######
# 강아지 사진 모두 끄고나서 고양이가 뜨기 때문에
# 앞 과정이 귀찮으면 위의 코드 주석 처리 후 진행
gray_cat = cv.imread("images/cat.jpg", cv.IMREAD_GRAYSCALE) # 이미지 흑백사진으로 읽어오기
color_cat = cv.imread("images/cat2.jpg", cv.IMREAD_COLOR) # 이미지 흑백사진으로 읽어오기
print("cat image shape", gray_cat.shape)
print("cat image shape", color_cat.shape)

cv.imshow("cute cat image(gray)", gray_cat) # (446, 446)
cv.imshow("cute cat image(color)", color_cat) # (446, 446)

### shape 속성 ###
# 사진의 세로, 가로, 채널을 순서대로 튜플 형태로 반환한다.
# 단, grayscale 이미지의 경우 채널이 존재하지 않음. (색정보가 없고 밝기 정보만 저장하기 때문.)
h1, w1= gray_cat.shape
# h1, w1, c1= gray_cat.shape ## error, 채널 관련값이 존재하지 않음
print("gray height", h1)
print("gray width", w1)


h2, w2, c2 = color_cat.shape
print("color height", h2)
print("color width", w2)
print("color height", c2) # 채널수, imread 할 떄 grayscale 플래그라면 채널수에 대한 값이 없음.
#IMREAD_COLOR 의 채널 수는 R, G, B 세 개
# IMREAD_UNCHANGED의 채널 수는 네 개(alpha, 투명도 추가됨)

height2, width2 =color_cat.shape[:2] # 두 개만 얻고 싶을 때 슬라이싱
print("color width?", width2)
print("color height?", height2)

cat_key = cv.waitKey(0)
cv.destroyAllWindows()

## output 경로에 저장을 위해선 미리 폴더가 생성되어있어야 함.
cv.imwrite("output/gray_cat.png", gray_cat) # jpg-png도 가능

roi = img[338:].copy()

