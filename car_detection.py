import cv2
vidcap = cv2.VideoCapture('cars.mp4')
car_cas = cv2.CascadeClassifier('haarcascade_cars.xml')
while True:
    ret, frame = vidcap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cas.detectMultiScale(gray, 1.1, 3)
    for (x,y,w,h) in cars:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.imshow('video', frame)
        crop_img = frame[y:y+h,x:x+w]
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break
vidcap.release()
cv2.destroyAllWindows()
