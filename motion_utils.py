"""
Công cụ tiện ích để xử lý dữ liệu tọa độ 3D
"""
import numpy as np
import pandas as pd
from particle_filter_3d import ParticleFilter3D


class Motion3DEstimator:
    """
    Lớp wrapper đơn giản để ước tính chuyển động 3D
    """
    
    def __init__(self, dt=1.0, num_particles=500, process_noise=0.1, measurement_noise=0.2):
        """
        Khởi tạo bộ ước tính
        
        Args:
            dt: Khoảng thời gian giữa các frame (giây)
            num_particles: Số lượng hạt trong bộ lọc
            process_noise: Độ lệch chuẩn nhiễu quá trình
            measurement_noise: Độ lệch chuẩn nhiễu đo
        """
        self.dt = dt
        self.pf = ParticleFilter3D(
            num_particles=num_particles,
            dt=dt,
            process_noise_std=process_noise,
            measurement_noise_std=measurement_noise
        )
        self.initialized = False
        
    def process_positions(self, positions):
        """
        Xử lý chuỗi tọa độ để ước tính vận tốc và gia tốc
        
        Args:
            positions: List hoặc array các tọa độ [[x1,y1,z1], [x2,y2,z2], ...]
            
        Returns:
            Dict chứa kết quả ước tính
        """
        positions = np.array(positions)
        
        if len(positions) < 2:
            raise ValueError("Cần ít nhất 2 điểm để ước tính chuyển động")
        
        # Khởi tạo bộ lọc với điểm đầu tiên
        self.pf.initialize_particles(positions[0])
        self.initialized = True
        
        results = {
            'positions': [],
            'velocities': [],
            'accelerations': [],
            'time': []
        }
        
        # Xử lý từng điểm
        for i, pos in enumerate(positions):
            estimate = self.pf.process_frame(pos)
            
            results['positions'].append(estimate['position'])
            results['velocities'].append(estimate['velocity'])
            results['accelerations'].append(estimate['acceleration'])
            results['time'].append(i * self.dt)
        
        # Chuyển về numpy arrays
        for key in ['positions', 'velocities', 'accelerations']:
            results[key] = np.array(results[key])
        results['time'] = np.array(results['time'])
        
        return results
    
    def process_single_frame(self, position):
        """
        Xử lý một frame đơn lẻ
        
        Args:
            position: [x, y, z]
            
        Returns:
            Dict chứa ước tính cho frame này
        """
        if not self.initialized:
            self.pf.initialize_particles(position)
            self.initialized = True
        
        return self.pf.process_frame(position)


def load_data_from_various_formats(filename):
    """
    Đọc dữ liệu từ nhiều định dạng file khác nhau
    
    Hỗ trợ:
    - CSV: frame,x,y,z hoặc x,y,z
    - TXT: x y z trên mỗi dòng
    - NPY: numpy array
    """
    if filename.endswith('.csv'):
        df = pd.read_csv(filename)
        if 'x' in df.columns and 'y' in df.columns and 'z' in df.columns:
            return df[['x', 'y', 'z']].values
        else:
            # Giả sử 3 cột đầu là x,y,z
            return df.iloc[:, -3:].values
            
    elif filename.endswith('.txt'):
        return np.loadtxt(filename)
        
    elif filename.endswith('.npy'):
        return np.load(filename)
        
    else:
        raise ValueError(f"Định dạng file không được hỗ trợ: {filename}")


def create_trajectory_from_function(func, t_start=0, t_end=10, num_points=100):
    """
    Tạo quỹ đạo từ hàm toán học
    
    Args:
        func: Hàm nhận đầu vào t và trả về [x, y, z]
        t_start, t_end: Khoảng thời gian
        num_points: Số điểm
        
    Returns:
        Array tọa độ
    """
    t = np.linspace(t_start, t_end, num_points)
    positions = []
    
    for time in t:
        pos = func(time)
        positions.append(pos)
    
    return np.array(positions)


def analyze_motion_statistics(results):
    """
    Phân tích thống kê chuyển động
    
    Args:
        results: Kết quả từ Motion3DEstimator
        
    Returns:
        Dict chứa các thống kê
    """
    velocities = results['velocities']
    accelerations = results['accelerations']
    
    vel_magnitude = np.linalg.norm(velocities, axis=1)
    acc_magnitude = np.linalg.norm(accelerations, axis=1)
    
    stats = {
        'velocity_stats': {
            'mean': np.mean(vel_magnitude),
            'max': np.max(vel_magnitude),
            'min': np.min(vel_magnitude),
            'std': np.std(vel_magnitude)
        },
        'acceleration_stats': {
            'mean': np.mean(acc_magnitude),
            'max': np.max(acc_magnitude),
            'min': np.min(acc_magnitude),
            'std': np.std(acc_magnitude)
        },
        'direction_changes': count_direction_changes(velocities),
        'total_distance': calculate_total_distance(results['positions'])
    }
    
    return stats


def compare_with_ground_truth(estimated_results, true_positions, true_velocities=None, true_accelerations=None):
    """
    So sánh kết quả ước tính với ground truth
    
    Args:
        estimated_results: Kết quả từ Motion3DEstimator
        true_positions: Vị trí thực tế
        true_velocities: Vận tốc thực tế (optional)
        true_accelerations: Gia tốc thực tế (optional)
        
    Returns:
        Dict chứa các metrics so sánh
    """
    est_pos = estimated_results['positions']
    est_vel = estimated_results['velocities']
    est_acc = estimated_results['accelerations']
    
    # Đảm bảo cùng độ dài
    min_len = min(len(est_pos), len(true_positions))
    est_pos = est_pos[:min_len]
    est_vel = est_vel[:min_len]
    est_acc = est_acc[:min_len]
    true_positions = np.array(true_positions[:min_len])
    
    # Tính lỗi vị trí
    pos_errors = np.linalg.norm(est_pos - true_positions, axis=1)
    pos_rmse = np.sqrt(np.mean(pos_errors**2))
    pos_mae = np.mean(pos_errors)
    
    comparison = {
        'position_errors': {
            'rmse': pos_rmse,
            'mae': pos_mae,
            'max_error': np.max(pos_errors),
            'error_std': np.std(pos_errors),
            'errors_per_frame': pos_errors
        }
    }
    
    # So sánh vận tốc nếu có
    if true_velocities is not None:
        true_velocities = np.array(true_velocities[:min_len])
        vel_errors = np.linalg.norm(est_vel - true_velocities, axis=1)
        vel_rmse = np.sqrt(np.mean(vel_errors**2))
        vel_mae = np.mean(vel_errors)
        
        comparison['velocity_errors'] = {
            'rmse': vel_rmse,
            'mae': vel_mae,
            'max_error': np.max(vel_errors),
            'error_std': np.std(vel_errors),
            'errors_per_frame': vel_errors
        }
    
    # So sánh gia tốc nếu có
    if true_accelerations is not None:
        true_accelerations = np.array(true_accelerations[:min_len])
        acc_errors = np.linalg.norm(est_acc - true_accelerations, axis=1)
        acc_rmse = np.sqrt(np.mean(acc_errors**2))
        acc_mae = np.mean(acc_errors)
        
        comparison['acceleration_errors'] = {
            'rmse': acc_rmse,
            'mae': acc_mae,
            'max_error': np.max(acc_errors),
            'error_std': np.std(acc_errors),
            'errors_per_frame': acc_errors
        }
    
    return comparison


def print_comparison_report(comparison):
    """
    In báo cáo so sánh dễ đọc
    """
    print("\n" + "="*60)
    print("           BÁO CÁO SO SÁNH KẾT QUẢ")
    print("="*60)
    
    # Báo cáo lỗi vị trí
    pos_err = comparison['position_errors']
    print(f"\n📍 LỖI VỊ TRÍ:")
    print(f"  RMSE:      {pos_err['rmse']:.4f}")
    print(f"  MAE:       {pos_err['mae']:.4f}")
    print(f"  Lỗi lớn nhất: {pos_err['max_error']:.4f}")
    print(f"  Độ lệch chuẩn: {pos_err['error_std']:.4f}")
    
    # Báo cáo lỗi vận tốc
    if 'velocity_errors' in comparison:
        vel_err = comparison['velocity_errors']
        print(f"\n🏃 LỖI VẬN TỐC:")
        print(f"  RMSE:      {vel_err['rmse']:.4f}")
        print(f"  MAE:       {vel_err['mae']:.4f}")
        print(f"  Lỗi lớn nhất: {vel_err['max_error']:.4f}")
        print(f"  Độ lệch chuẩn: {vel_err['error_std']:.4f}")
    
    # Báo cáo lỗi gia tốc
    if 'acceleration_errors' in comparison:
        acc_err = comparison['acceleration_errors']
        print(f"\n⚡ LỖI GIA TỐC:")
        print(f"  RMSE:      {acc_err['rmse']:.4f}")
        print(f"  MAE:       {acc_err['mae']:.4f}")
        print(f"  Lỗi lớn nhất: {acc_err['max_error']:.4f}")
        print(f"  Độ lệch chuẩn: {acc_err['error_std']:.4f}")
    
    print("\n" + "="*60)


def calculate_numerical_derivatives(positions, dt):
    """
    Tính đạo hàm số để có ground truth vận tốc và gia tốc
    
    Args:
        positions: Array vị trí [N x 3]
        dt: Khoảng thời gian
        
    Returns:
        tuple: (velocities, accelerations)
    """
    positions = np.array(positions)
    
    # Tính vận tốc bằng finite difference
    velocities = np.zeros_like(positions)
    velocities[1:-1] = (positions[2:] - positions[:-2]) / (2 * dt)  # Central difference
    velocities[0] = (positions[1] - positions[0]) / dt  # Forward difference
    velocities[-1] = (positions[-1] - positions[-2]) / dt  # Backward difference
    
    # Tính gia tốc
    accelerations = np.zeros_like(positions)
    accelerations[1:-1] = (velocities[2:] - velocities[:-2]) / (2 * dt)
    accelerations[0] = (velocities[1] - velocities[0]) / dt
    accelerations[-1] = (velocities[-1] - velocities[-2]) / dt
    
    return velocities, accelerations


def count_direction_changes(velocities, threshold=0.1):
    """
    Đếm số lần đổi hướng chuyển động
    """
    if len(velocities) < 2:
        return 0
    
    changes = 0
    for i in range(1, len(velocities)):
        # Tính góc giữa 2 vector vận tốc liên tiếp
        v1 = velocities[i-1]
        v2 = velocities[i]
        
        if np.linalg.norm(v1) > threshold and np.linalg.norm(v2) > threshold:
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
            
            if angle > np.pi/4:  # Đổi hướng > 45 độ
                changes += 1
    
    return changes


def calculate_total_distance(positions):
    """
    Tính tổng quãng đường di chuyển
    """
    if len(positions) < 2:
        return 0
    
    total = 0
    for i in range(1, len(positions)):
        dist = np.linalg.norm(positions[i] - positions[i-1])
        total += dist
    
    return total


# Ví dụ sử dụng đơn giản
if __name__ == "__main__":
    print("=== Ví dụ sử dụng Motion3DEstimator ===")
    
    # Tạo dữ liệu mẫu: chuyển động parabol
    def parabolic_motion(t):
        return [t, 0.5*t**2, -0.1*t**2 + 2*t]
    
    # Tạo quỹ đạo
    trajectory = create_trajectory_from_function(parabolic_motion, 0, 5, 50)
    
    # Thêm nhiễu
    trajectory += np.random.normal(0, 0.05, trajectory.shape)
    
    # Ước tính chuyển động
    estimator = Motion3DEstimator(dt=0.1)
    results = estimator.process_positions(trajectory)
    
    # Phân tích thống kê
    stats = analyze_motion_statistics(results)
    
    print(f"Vận tốc trung bình: {stats['velocity_stats']['mean']:.3f}")
    print(f"Vận tốc tối đa: {stats['velocity_stats']['max']:.3f}")
    print(f"Gia tốc trung bình: {stats['acceleration_stats']['mean']:.3f}")
    print(f"Số lần đổi hướng: {stats['direction_changes']}")
    print(f"Tổng quãng đường: {stats['total_distance']:.3f}")
    
    # Lưu kết quả
    df = pd.DataFrame({
        'time': results['time'],
        'x': results['positions'][:, 0],
        'y': results['positions'][:, 1], 
        'z': results['positions'][:, 2],
        'vx': results['velocities'][:, 0],
        'vy': results['velocities'][:, 1],
        'vz': results['velocities'][:, 2],
        'ax': results['accelerations'][:, 0],
        'ay': results['accelerations'][:, 1],
        'az': results['accelerations'][:, 2]
    })
    
    df.to_csv('motion_analysis.csv', index=False)
    print("Đã lưu kết quả vào motion_analysis.csv")
