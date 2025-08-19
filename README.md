# Ước tính Vận tốc và Gia tốc 3D bằng Bộ lọc hạt (Particle Filter)

Chương trình này sử dụng bộ lọc hạt để ước tính vận tốc và gia tốc của vật thể từ chuỗi tọa độ 3D quan sát được.

## Cài đặt

1. Cài đặt Python (khuyến nghị Python 3.8+)
2. Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

## Cách sử dụng

### 1. Sử dụng với dữ liệu từ file CSV

Tạo file CSV với định dạng:
```csv
frame,x,y,z
0,1.0,2.0,3.0
1,1.1,2.1,3.1
2,1.2,2.2,3.2
...
```

Đặt tên file là `trajectory_data.csv` trong cùng thư mục, sau đó chạy:
```bash
python example_usage.py
```

### 2. Sử dụng với dữ liệu mẫu

Chạy trực tiếp để tạo và xử lý dữ liệu mẫu:
```bash
python example_usage.py
```

### 3. Chạy demo đầy đủ

Để xem demo với dữ liệu mô phỏng và so sánh kết quả:
```bash
python particle_filter_3d.py
```

## Cấu trúc chương trình

### ParticleFilter3D
Lớp chính thực hiện bộ lọc hạt với các tham số:
- `num_particles`: Số lượng hạt (mặc định: 1000)
- `dt`: Khoảng thời gian giữa các frame (giây)
- `process_noise_std`: Độ lệch chuẩn nhiễu quá trình
- `measurement_noise_std`: Độ lệch chuẩn nhiễu đo

### State Vector
Mỗi hạt có vector trạng thái 9 chiều:
- [x, y, z]: Vị trí 3D
- [vx, vy, vz]: Vận tốc 3D  
- [ax, ay, az]: Gia tốc 3D

### Mô hình chuyển động
Sử dụng mô hình gia tốc không đổi (Constant Acceleration Model):
- x(t+1) = x(t) + vx(t)*dt + 0.5*ax(t)*dt²
- vx(t+1) = vx(t) + ax(t)*dt

## Kết quả đầu ra

Chương trình tạo ra:
1. File `estimated_motion.csv` chứa kết quả ước tính
2. **Báo cáo so sánh chi tiết** với ground truth:
   - RMSE (Root Mean Square Error)
   - MAE (Mean Absolute Error) 
   - Lỗi tối đa và độ lệch chuẩn
3. **Biểu đồ so sánh trực quan**:
   - Quỹ đạo chuyển động thực tế vs ước tính
   - Vận tốc và gia tốc theo thời gian
   - Lỗi ước tính theo từng frame
   - Độ lớn vận tốc và gia tốc

## Demo so sánh với Ground Truth

### 1. So sánh với ground truth chính xác
```bash
python comparison_demo.py
```
Demo này tạo dữ liệu với ground truth analytical và so sánh chi tiết.

### 2. So sánh với đạo hàm số
```bash
python simple_demo.py
```
Sử dụng khi không có ground truth chính xác, tính toán bằng finite difference.

### 3. So sánh với dữ liệu file
```bash
python example_usage.py
```
Tự động tính ground truth từ dữ liệu và hiển thị so sánh.

## Ví dụ sử dụng trong code

```python
from motion_utils import Motion3DEstimator, compare_with_ground_truth, calculate_numerical_derivatives
import numpy as np

# Khởi tạo bộ lọc
estimator = Motion3DEstimator(num_particles=500, dt=0.1)

# Xử lý chuỗi tọa độ
trajectory_data = [[x1,y1,z1], [x2,y2,z2], ...]
results = estimator.process_positions(trajectory_data)

# Lấy kết quả ước tính
positions = results['positions']      # [x, y, z]
velocities = results['velocities']    # [vx, vy, vz] 
accelerations = results['accelerations']  # [ax, ay, az]

# So sánh với ground truth (nếu có)
if ground_truth_available:
    comparison = compare_with_ground_truth(
        results, true_positions, true_velocities, true_accelerations
    )
    print_comparison_report(comparison)
else:
    # Tính ground truth bằng đạo hàm số
    true_vel, true_acc = calculate_numerical_derivatives(trajectory_data, dt=0.1)
    comparison = compare_with_ground_truth(results, trajectory_data, true_vel, true_acc)
    print_comparison_report(comparison)
```

## Các metrics đánh giá

**RMSE (Root Mean Square Error)**: Đo lường độ chính xác tổng thể
**MAE (Mean Absolute Error)**: Lỗi trung bình tuyệt đối  
**Max Error**: Lỗi lớn nhất trong toàn bộ chuỗi
**Standard Deviation**: Độ ổn định của lỗi

**Lỗi chấp nhận được**:
- Vị trí: RMSE < 0.1-0.2 (tùy theo độ chính xác cảm biến)
- Vận tốc: RMSE < 1.0-2.0 
- Gia tốc: RMSE < 2.0-5.0 (do tính chất đạo hàm bậc 2)

## Tùy chỉnh tham số

Để có kết quả tốt nhất, có thể điều chỉnh:

- **num_particles**: Tăng để có độ chính xác cao hơn (nhưng chậm hơn)
- **process_noise_std**: Giảm nếu chuyển động mượt, tăng nếu chuyển động biến thiên nhiều
- **measurement_noise_std**: Điều chỉnh theo độ chính xác của cảm biến đo

## Lưu ý

- Chương trình hoạt động tốt nhất với dữ liệu có tần số cao (dt nhỏ)
- Cần ít nhất 2 frame để bắt đầu ước tính
- Kết quả sẽ chính xác hơn sau vài frame đầu khi bộ lọc ổn định
