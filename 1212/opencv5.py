import cv2 as cv
import numpy as np
image = cv.imread('images/cat.jpg')

### 채널 분리 후 확인 ###
b, g, r = cv.split(image)
cv.imshow("original image", image)
cv.imshow("blue channel", b)
cv.imshow("green channel", g)
cv.imshow("red channel", r)
# 채널에 대해 밝기값을 얼마나 가지고 있는지 확인할 수 있음.
# 흰 빛이 많으면 해당 채널을 많이 가지고 있다는 이미지
# 255에 가까울 수록 white 가 되기 때문.

'''
cat.jpg 에서 G, B, R 채널 중에 빨간 계열 채널의 이미지가 가장 흰 빛을 띄는데
이 의미는 고양이가 세 개의 채널 중에서 붉은 빛을 가장 많이 가지고 있다는 의미
'''
cv.waitKey(0)
cv.destroyAllWindows()
### 분리한 채널 병합 ###


merged_image = cv.merge([b,g,r])
cv.imshow("original image", image) # 원본 이미지 다시 띄워서 비교해보기
cv.imshow("merged image", merged_image) # split 된 것을 합치면 원본과 동일해짐.

cv.waitKey(0)
cv.destroyAllWindows()

### 실습 4 ###
# 이미지 흑백 반전을 해보자
puppy_img = cv.imread("images/puppy.jpg", cv.IMREAD_GRAYSCALE)

print("puppy image numpy", puppy_img) # 
print("numpy 계산 다시 생각해보기",255 - np.array([[10,10,10],[20,20,20],[30,30,30]]))
cv.imshow("puppy 원본", puppy_img)


cv.imshow("pyppy 반전이미지", 255-puppy_img) # 반전이미지, puppy_image는 numpy array(이차원 배열)

cv.waitKey(0)
cv.destroyAllWindows()
#

# 흑백 반전이란? 흰색이 까매지는거고 까맨색이 흰색이 되는거. 반전을 시키려면 어떻게 하는지 고민해보기
# roi = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
# cv.imread("roi", roi)
# roi = cv.cvtColor(roi, cv.COLOR_GRAY2BGR)

# image[228:] = roi
# cv2.imshow('cat', image)
# cv2.waitKey(0)
# # 흑백 반전
# cv2.imshow('gray cat', (255 - gray_image))
# cv2.waitKey(0)