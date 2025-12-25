# XÂY DỰNG ONNXRUNTIME YOLO-OBB  
![ultralytics: https://docs.ultralytics.com/vi/tasks/obb/](images/image.png)  
# MỤC TIÊU XÂY DỰNG  
![](images/yolo_onnxruntime_implement.jpg)  
Tối ưu bộ nhớ chương trình dự đoán sử dụng mô hình YOLO nhưng không sử dụng thư viện ultralytics (~2GB)  
# CÁC CHỨC NĂNG XÂY DỰNG  
Xây dựng tiền xử lý dữ liệu đầu vào cho mô hình YOLO  
Xây dựng hậu xử lý kết quả dựa đoán đầu ra mô hình YOLO  
+ Detections Filtering  
+ NMS  
+ Visualize predictions  
+ Runtime statistics  
# CHUẨN BỊ  
Cần phải export model.pt -> model.onnx: model.export(format="onnx")  
# CÀI ĐẶT THƯ VIỆN  
pip install -r requirments.txt  
# CHẠY CHƯƠNG TRÌNH  
python yolo_obb_onnxruntime.py  