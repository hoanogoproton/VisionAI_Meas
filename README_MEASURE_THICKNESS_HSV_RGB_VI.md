Đã cập nhật Vision để measure_thickness lấy vật thể nhiều màu bằng ngưỡng HSV/RGB, thay vì chỉ dùng thuật toán dây tối gần nền trắng.

## Cài đặt
1. Sao lưu dự án Vision hiện tại và đóng ứng dụng.
2. Giải nén Vision_HSV_RGB_updated.zip. Chép các file trong thư mục Vision vào dự án hiện tại.
3. Giữ nguyên config thực tế, models, ảnh sản xuất của bạn. Bản ZIP gốc không có models hoặc config vận hành; bản cập nhật chỉ thêm một JSON preset.
4. Nếu dùng EXE, build lại bằng cấu hình build sẵn của dự án. Bản này không chứa EXE và không khẳng định đã build.
5. Inspection_QCS chỉ được dùng làm tham chiếu; không cần thay đổi dự án Inspection.

## File thay đổi
- modules/segmentation.py: thêm segment_objects, ngưỡng màu trực tiếp, nhiều pattern OR, Hue wrap, xử lý morphology và lọc hình dạng chung; giữ nguyên nhánh legacy.
- seg_tuner_dialog.py: chọn Legacy/Color, tab pattern HSV/RGB, Lower/Upper slider + spinbox, histogram từng kênh, lấy mẫu bằng click ảnh Original và dung sai, preset xanh dương, preview mask/contour.
- csv_editor.py: đọc đúng ô JSON đang sửa, kiểm tra JSON, báo lỗi thay vì âm thầm reset, nhớ đường dẫn CSV để tìm JSON tương đối, chọn đường dẫn khi Save & Apply.
- csv_editor copy.py: đồng bộ với csv_editor.py để bản copy không còn chạy editor cũ thiếu tuner.
- main.py và batch_detect.py: measure_thickness và fixed_length cùng gọi segment_objects và bộ nạp JSON theo rule.
- modules/csv_loader.py: giữ nguyên cột seg_params_json; thêm metadata nội bộ _csv_path, không phải cột CSV mới.
- config/seg_params_blue_image1.json: preset thử trên ảnh 1, HSV xanh dương bật; HSV vàng và RGB bổ sung tắt.
- verification/: ảnh thử, mask, overlay, so sánh, kiểm thử và kết quả.

## Cách sử dụng trong CSV editor
1. Import ảnh gốc, chọn ROI có check_mode=measure_thickness.
2. Vẽ Detect ROI bao quanh vật thể cần tách. Áp dụng các thay đổi tọa độ/form trước khi mở tuner.
3. Bấm Tune HSV/RGB tại seg_params_json.
4. Chọn Color — chọn vật thể theo HSV / RGB.
5. Chọn Pattern 1 và HSV hoặc RGB, điều chỉnh Lower/Upper từng kênh.
   Có thể bấm điểm trên ảnh Original để lấy mẫu, rồi tune ngưỡng lại.
6. Đối với ảnh 1, dùng nút Preset xanh dương — ảnh 1, hoặc chọn JSON config/seg_params_blue_image1.json.
7. Nếu vật thể có thêm màu, bật Pattern 2/3, chọn mode và ngưỡng phù hợp. Các pattern được ghép OR trước khi lọc mask.
8. Kiểm tra Mask/Overlay; chỉnh ở tab Lọc mask / hình dạng.
9. Save & Apply để lưu JSON và gán đường dẫn vào ROI. Sau đó Export CSV để lưu cấu hình ROI.
10. Dùng CSV đó cho chương trình chính và batch.

Save & Apply không tự export CSV. Cancel không lưu JSON.
Mỗi ROI/mã hàng nên có JSON riêng. Lưu đè JSON đang dùng chung sẽ ảnh hưởng các ROI cùng tham chiếu JSON đó.
Để bộ preset đi cùng cấu hình sản xuất, nên đặt JSON trong project hoặc cùng cây thư mục với CSV.

## Ngưỡng và tương thích
- HSV mới mặc định Hue 0–255, cùng cách quy đổi với Inspection_QCS: H255=floor(H_OpenCV*255/179).
- S,V và R,G,B đều 0–255.
- RGB là thứ tự R,G,B, không phải B,G,R của ảnh OpenCV.
- Lower H > Upper H trong HSV lấy dải qua mốc 0, hữu ích cho màu đỏ.
- RGB hoặc S/V: Lower phải <= Upper.
- hue_scale=179 trong pattern được hỗ trợ để dùng Hue OpenCV gốc. Không lấy số H_OpenCV 0–179 đưa trực tiếp vào pattern hue_scale=255.
- JSON cũ thiếu segmentation_mode vẫn dùng Legacy. Các tham số h_min/h_max cũ giữ thang OpenCV và ý nghĩa loại nền xanh; không biến thành ngưỡng chọn vật thể.
- Preview dùng đúng hàm tách mask mà main và batch sử dụng.
- Bộ lọc min_area/min_len/min_ratio_x10 có thể loại vật thể ngắn hoặc gần tròn. Để thử tách màu trước, đặt min_len=0 và min_ratio_x10=0; min_area đủ nhỏ.
- Close/fill holes có thể lấp lỗ hoặc nối vùng khác nhau, làm thay đổi bề dày; chỉ tăng khi cần và kiểm tra overlay.

## Preset ảnh 1
Pattern 1 bật: HSV (Hue scale 255):
- Lower: H=127, S=35, V=75.
- Upper: H=166, S=210, V=255.
- Blur radius 1; Open radius 1; Close radius 2, 1 lần.
- Min area 100; Min length 20; min_ratio_x10=10.
Pattern 2 tắt: HSV vàng, Lower [28,110,80], Upper [53,255,255].
Pattern 3 tắt: RGB tham khảo vùng xanh nhạt, Lower [60,110,140], Upper [210,220,255].

Đây là giá trị khởi đầu thử trên ảnh gửi kèm, không phải ngưỡng đã xác nhận cho mọi camera/điều kiện sáng.
Trên toàn bộ ảnh 1, preset xanh dương chọn 24.966 pixel. Con số này không phải độ chính xác segmentation hay chiều dày thực tế.
Ảnh có chữ tím, vòng xanh và dấu đỏ che vật thể, nên mask bị gián đoạn tại vùng che; không thể phục hồi phần vật thể bị che chỉ bằng ngưỡng màu.
Nếu bật pattern vàng trên toàn ảnh, các nhãn vàng cũng có thể được chọn: cần thu hẹp Detect ROI.
Muốn đo đoạn bề dày cụ thể, dùng fix_x1/fix_y1/fix_x2/fix_y2 trong vùng ổn định của dây.
Giá trị mm yêu cầu px_per_mm dương đã hiệu chuẩn hoặc ArUco hợp lệ; preset không tự tạo tỷ lệ px/mm.

## Đường dẫn và cấu hình mặc định
- Ưu tiên seg_params_json riêng của ROI.
- JSON được chỉ định mà không tồn tại: báo ERROR/NG, không âm thầm dùng Legacy khác vật thể.
- Giữ tương thích đường dẫn tương đối CWD hiện có; bổ sung tìm cùng thư mục CSV, các thư mục cha của CSV và thư mục ứng dụng.
- Main dùng segmentation.default_params từ config/config.yaml, hoặc config/seg_params.json.
- Batch và editor cũng đọc segmentation.default_params từ cùng config/config.yaml; nếu không có, dùng config/seg_params.json.
- Không có JSON mặc định thì tiếp tục DEFAULT_PARAMS Legacy như cũ.
- Thay đổi config.yaml khi batch/editor đang mở: nên khởi động lại ứng dụng.

## Kiểm thử
Đã chạy 34 kiểm thử offline: tất cả PASS.
Bao gồm:
- RGB đúng thứ tự, HSV scale 179/255, Hue wrap, ngưỡng inclusive, ghép OR và pattern tắt.
- JSON lồng nhau, lưu/đọc, giữ metadata, JSON lỗi, đường dẫn theo CSV, JSON thiếu.
- Nhánh Legacy có mask giống mã gốc trên ảnh 1.
- Lọc thành phần/lấp lỗ và đo dải màu tổng hợp có chiều dày biết trước.
- Thực thi trực tiếp hàm xử lý main/batch trích bằng AST trên ảnh 1: cùng kết quả và distance map, cả có và không có fix ROI; thiếu tỷ lệ vẫn NG.
- Thu thập tham số tuner bằng đối tượng giả và kiểm tra cú pháp toàn bộ Python.

Giới hạn xác minh: môi trường không có PySide6. Chưa chạy GUI thực, startup toàn ứng dụng, YOLO, camera/COM hoặc build EXE.
Các kiểm thử main/batch thực thi thân hàm xử lý thật bằng AST để không cần khởi tạo GUI/model/hardware, không phải kiểm thử end-to-end toàn ứng dụng.
Cần kiểm tra giao diện, kéo thanh trượt, click lấy mẫu, Save/Export rồi chạy batch trên Windows trước khi triển khai sản xuất.

Chạy lại kiểm thử (cần pytest, NumPy, OpenCV, scikit-image):

```bash
python -m pytest verification/test_hsv_rgb.py -q
```

Chạy CSV editor:

```bash
python csv_editor.py
```
