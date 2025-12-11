import cv2
image = cv2.imread('images/cat.jpg')
gray_image = cv2.imread('images/cat.jpg', cv2.IMREAD_GRAYSCALE)

roi = image[:228].copy() # 행단위로 맨 위에서부터 228라인?까지 잘라둠.
print(roi) # 배열

cv2.imshow("win", roi)

cv2.waitKey(0)
cv2.destroyAllWindows()

roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
cv2.imread("roi", roi)
roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

# image[228:] = roi
cv2.imshow('cat', image)
cv2.waitKey(0)
# 흑백 반전
cv2.imshow('gray cat', (255 - gray_image))
cv2.waitKey(0)