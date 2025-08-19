"""
Ví dụ sử dụng bộ lọc hạt 3D với dữ liệu từ file
"""
import numpy as np
import pandas as pd
from particle_filter_3d import ParticleFilter3D
from motion_utils import (compare_with_ground_truth, print_comparison_report, 
                         calculate_numerical_derivatives)
import matplotlib.pyplot as plt


def load_positions_from_csv(filename):
    """
    Đọc dữ liệu tọa độ từ file CSV
    
    Format file CSV:
    frame,x,y,z
    0,1.0,2.0,3.0
    1,1.1,2.1,3.1
    ...
    
    Args:
        filename: Đường dẫn đến file CSV
        
    Returns:
        numpy array với shape (n_frames, 3)
    """
    try:
        df = pd.read_csv(filename)
        positions = df[['x', 'y', 'z']].values
        return positions
    except Exception as e:
        print(f"Lỗi khi đọc file: {e}")
        return None


def process_trajectory(positions, dt=1.0):
    """
    Xử lý chuỗi tọa độ để ước tính vận tốc và gia tốc
    
    Args:
        positions: Array tọa độ shape (n_frames, 3)
        dt: Khoảng thời gian giữa các frame
        
    Returns:
        Dict chứa kết quả ước tính
    """
    if positions is None or len(positions) < 2:
        print("Không đủ dữ liệu để xử lý")
        return None
    
    print(f"Đang xử lý {len(positions)} frames...")
    
    # Khởi tạo bộ lọc hạt
    pf = ParticleFilter3D(
        num_particles=500,
        dt=dt,
        process_noise_std=0.1,
        measurement_noise_std=0.2
    )
    
    # Khởi tạo với frame đầu tiên
    pf.initialize_particles(positions[0])
    
    # Lưu kết quả
    results = {
        'positions': [],
        'velocities': [],
        'accelerations': [],
        'time': []
    }
    
    # Xử lý từng frame
    for i, pos in enumerate(positions):
        estimate = pf.process_frame(pos)
        
        results['positions'].append(estimate['position'])
        results['velocities'].append(estimate['velocity'])
        results['accelerations'].append(estimate['acceleration'])
        results['time'].append(i * dt)
        
        if i % 10 == 0:
            print(f"Đã xử lý frame {i}/{len(positions)}")
    
    # Chuyển về numpy arrays
    results['positions'] = np.array(results['positions'])
    results['velocities'] = np.array(results['velocities'])
    results['accelerations'] = np.array(results['accelerations'])
    results['time'] = np.array(results['time'])
    
    return results


def save_results_to_csv(results, output_filename):
    """
    Lưu kết quả ra file CSV
    
    Args:
        results: Dict kết quả từ process_trajectory
        output_filename: Tên file đầu ra
    """
    if results is None:
        return
    
    # Tạo DataFrame
    data = {
        'time': results['time'],
        'pos_x': results['positions'][:, 0],
        'pos_y': results['positions'][:, 1],
        'pos_z': results['positions'][:, 2],
        'vel_x': results['velocities'][:, 0],
        'vel_y': results['velocities'][:, 1],
        'vel_z': results['velocities'][:, 2],
        'acc_x': results['accelerations'][:, 0],
        'acc_y': results['accelerations'][:, 1],
        'acc_z': results['accelerations'][:, 2]
    }
    
    df = pd.DataFrame(data)
    df.to_csv(output_filename, index=False)
    print(f"Đã lưu kết quả vào {output_filename}")


def plot_simple_results(results, original_positions=None, comparison=None):
    """
    Vẽ biểu đồ kết quả đơn giản với so sánh
    """
    if results is None:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # Vẽ quỹ đạo 2D (x-y)
    ax1 = axes[0, 0]
    if original_positions is not None:
        ax1.plot(original_positions[:, 0], original_positions[:, 1], 'ro-', 
                markersize=2, label='Quan sát', alpha=0.7)
    ax1.plot(results['positions'][:, 0], results['positions'][:, 1], 'b-', 
             linewidth=2, label='Ước tính PF')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_title('Quỹ đạo (X-Y)')
    ax1.legend()
    ax1.grid(True)
    
    # Vẽ vận tốc theo thời gian
    ax2 = axes[0, 1]
    ax2.plot(results['time'], results['velocities'][:, 0], 'r-', label='Vx')
    ax2.plot(results['time'], results['velocities'][:, 1], 'g-', label='Vy')
    ax2.plot(results['time'], results['velocities'][:, 2], 'b-', label='Vz')
    ax2.set_xlabel('Thời gian')
    ax2.set_ylabel('Vận tốc')
    ax2.set_title('Vận tốc theo thời gian')
    ax2.legend()
    ax2.grid(True)
    
    # Vẽ gia tốc theo thời gian
    ax3 = axes[0, 2]
    ax3.plot(results['time'], results['accelerations'][:, 0], 'r-', label='Ax')
    ax3.plot(results['time'], results['accelerations'][:, 1], 'g-', label='Ay')
    ax3.plot(results['time'], results['accelerations'][:, 2], 'b-', label='Az')
    ax3.set_xlabel('Thời gian')
    ax3.set_ylabel('Gia tốc')
    ax3.set_title('Gia tốc theo thời gian')
    ax3.legend()
    ax3.grid(True)
    
    # Vẽ độ lớn vận tốc và gia tốc
    ax4 = axes[1, 0]
    vel_magnitude = np.linalg.norm(results['velocities'], axis=1)
    acc_magnitude = np.linalg.norm(results['accelerations'], axis=1)
    ax4.plot(results['time'], vel_magnitude, 'b-', label='|Vận tốc|')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(results['time'], acc_magnitude, 'r-', label='|Gia tốc|')
    ax4.set_xlabel('Thời gian')
    ax4.set_ylabel('|Vận tốc|', color='b')
    ax4_twin.set_ylabel('|Gia tốc|', color='r')
    ax4.set_title('Độ lớn vận tốc và gia tốc')
    ax4.grid(True)
    
    # Vẽ lỗi nếu có so sánh
    if comparison is not None:
        # Lỗi vị trí
        ax5 = axes[1, 1]
        ax5.plot(results['time'], comparison['position_errors']['errors_per_frame'], 'r-', linewidth=2)
        ax5.set_xlabel('Thời gian')
        ax5.set_ylabel('Lỗi vị trí')
        ax5.set_title('Lỗi vị trí theo thời gian')
        ax5.grid(True)
        
        # Lỗi vận tốc
        ax6 = axes[1, 2]
        if 'velocity_errors' in comparison:
            ax6.plot(results['time'], comparison['velocity_errors']['errors_per_frame'], 'orange', linewidth=2)
            ax6.set_xlabel('Thời gian')
            ax6.set_ylabel('Lỗi vận tốc')
            ax6.set_title('Lỗi vận tốc theo thời gian')
            ax6.grid(True)
        else:
            ax6.text(0.5, 0.5, 'Không có\nground truth\nvận tốc', 
                    ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Lỗi vận tốc')
    else:
        # Không có so sánh, vẽ biểu đồ khác
        ax5 = axes[1, 1]
        ax5.plot(results['time'], results['positions'][:, 2], 'purple', linewidth=2)
        ax5.set_xlabel('Thời gian')
        ax5.set_ylabel('Vị trí Z')
        ax5.set_title('Vị trí Z theo thời gian')
        ax5.grid(True)
        
        ax6 = axes[1, 2]
        # Histogram độ lớn vận tốc
        ax6.hist(vel_magnitude, bins=20, alpha=0.7, color='blue')
        ax6.set_xlabel('Độ lớn vận tốc')
        ax6.set_ylabel('Tần suất')
        ax6.set_title('Phân bố vận tốc')
        ax6.grid(True)
    
    plt.tight_layout()
    plt.show()


def create_sample_data():
    """
    Tạo file dữ liệu mẫu
    """
    print("Tạo file dữ liệu mẫu...")
    
    # Tạo chuyển động tròn đơn giản
    t = np.linspace(0, 4*np.pi, 100)
    radius = 3.0
    
    x = radius * np.cos(t) + np.random.normal(0, 0.1, len(t))
    y = radius * np.sin(t) + np.random.normal(0, 0.1, len(t))
    z = 0.1 * t + np.random.normal(0, 0.05, len(t))
    
    # Lưu vào CSV
    data = {
        'frame': range(len(t)),
        'x': x,
        'y': y,
        'z': z
    }
    
    df = pd.DataFrame(data)
    df.to_csv('sample_trajectory.csv', index=False)
    print("Đã tạo file sample_trajectory.csv")
    
    return np.column_stack([x, y, z])


def main():
    """
    Hàm chính để demo với dữ liệu thực tế
    """
    print("=== Bộ lọc hạt 3D - Ước tính vận tốc và gia tốc ===\n")
    
    # Kiểm tra xem có file dữ liệu không
    try:
        positions = load_positions_from_csv('trajectory_data.csv')
        if positions is None:
            print("Không tìm thấy file trajectory_data.csv, tạo dữ liệu mẫu...")
            positions = create_sample_data()
            positions = load_positions_from_csv('sample_trajectory.csv')
    except:
        print("Tạo dữ liệu mẫu...")
        positions = create_sample_data()
        positions = load_positions_from_csv('sample_trajectory.csv')
    
    if positions is None:
        print("Không thể tải dữ liệu!")
        return
    
    print(f"Đã tải {len(positions)} điểm dữ liệu")
    
    # Xử lý dữ liệu với bộ lọc hạt
    dt = 0.1  # Khoảng thời gian giữa các frame (giây)
    results = process_trajectory(positions, dt)
    
    if results is None:
        return
    
    # Tính ground truth bằng đạo hàm số
    print("Tính ground truth bằng đạo hàm số...")
    true_velocities, true_accelerations = calculate_numerical_derivatives(positions, dt)
    
    # So sánh với ground truth
    comparison = compare_with_ground_truth(
        results,
        positions,
        true_velocities,
        true_accelerations
    )
    
    # Hiển thị một số thống kê
    print(f"\n=== Kết quả ===")
    print(f"Vận tốc trung bình: {np.mean(np.linalg.norm(results['velocities'], axis=1)):.3f}")
    print(f"Vận tốc tối đa: {np.max(np.linalg.norm(results['velocities'], axis=1)):.3f}")
    print(f"Gia tốc trung bình: {np.mean(np.linalg.norm(results['accelerations'], axis=1)):.3f}")
    print(f"Gia tốc tối đa: {np.max(np.linalg.norm(results['accelerations'], axis=1)):.3f}")
    
    # In báo cáo so sánh
    print_comparison_report(comparison)
    
    # Lưu kết quả
    save_results_to_csv(results, 'estimated_motion.csv')
    
    # Vẽ biểu đồ với so sánh
    plot_simple_results(results, positions, comparison)


if __name__ == "__main__":
    main()
