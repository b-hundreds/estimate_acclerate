"""
Script demo đơn giản để sử dụng bộ ước tính chuyển động 3D
"""
from motion_utils import (Motion3DEstimator, analyze_motion_statistics, 
                         compare_with_ground_truth, print_comparison_report,
                         calculate_numerical_derivatives)
import numpy as np
import matplotlib.pyplot as plt

def demo_with_custom_data():
    """
    Demo với dữ liệu tự định nghĩa
    """
    print("=== DEMO: Ước tính chuyển động từ tọa độ 3D ===\n")
    
    # Ví dụ: Dữ liệu tọa độ từ các frame liên tiếp
    # Thực tế bạn sẽ thay thế bằng dữ liệu thật từ camera/sensor
    trajectory_data = [
        [0.0, 0.0, 0.0],      # Frame 0
        [0.1, 0.05, 0.02],    # Frame 1  
        [0.25, 0.15, 0.08],   # Frame 2
        [0.45, 0.30, 0.18],   # Frame 3
        [0.70, 0.50, 0.32],   # Frame 4
        [1.00, 0.75, 0.50],   # Frame 5
        [1.35, 1.05, 0.72],   # Frame 6
        [1.75, 1.40, 0.98],   # Frame 7
        [2.20, 1.80, 1.28],   # Frame 8
        [2.70, 2.25, 1.62],   # Frame 9
        [3.25, 2.75, 2.00],   # Frame 10
    ]
    
    print(f"Số frame dữ liệu: {len(trajectory_data)}")
    print("Tọa độ frame đầu:", trajectory_data[0])
    print("Tọa độ frame cuối:", trajectory_data[-1])
    
    # Khởi tạo bộ ước tính
    # dt = 0.033 tương ứng với 30 FPS
    estimator = Motion3DEstimator(
        dt=0.033,              # Khoảng thời gian giữa các frame (giây)
        num_particles=200,     # Số hạt (ít hơn để nhanh hơn)
        process_noise=0.05,    # Nhiễu quá trình
        measurement_noise=0.1  # Nhiễu đo
    )
    
    print("\nĐang xử lý dữ liệu...")
    
    # Xử lý toàn bộ chuỗi tọa độ
    results = estimator.process_positions(trajectory_data)
    
    print("Hoàn thành!\n")
    
    # Tính ground truth bằng đạo hàm số
    print("Tính ground truth bằng đạo hàm số...")
    true_velocities, true_accelerations = calculate_numerical_derivatives(
        trajectory_data, estimator.dt
    )
    
    # So sánh với ground truth
    comparison = compare_with_ground_truth(
        results,
        trajectory_data,
        true_velocities,
        true_accelerations
    )
    
    # Hiển thị kết quả
    print("=== KẾT QUẢ ỚC TÍNH ===")
    
    # Hiển thị một vài frame với so sánh
    frames_to_show = [0, len(results['time'])//2, -1]
    for i in frames_to_show:
        print(f"\nFrame {i}:")
        print(f"  📍 Vị trí:")
        print(f"    Quan sát: [{trajectory_data[i][0]:.3f}, {trajectory_data[i][1]:.3f}, {trajectory_data[i][2]:.3f}]")
        print(f"    Ước tính: [{results['positions'][i][0]:.3f}, {results['positions'][i][1]:.3f}, {results['positions'][i][2]:.3f}]")
        
        print(f"  🏃 Vận tốc:")
        print(f"    Numerical: [{true_velocities[i][0]:.3f}, {true_velocities[i][1]:.3f}, {true_velocities[i][2]:.3f}]")
        print(f"    PF Estimate: [{results['velocities'][i][0]:.3f}, {results['velocities'][i][1]:.3f}, {results['velocities'][i][2]:.3f}]")
        
        print(f"  ⚡ Gia tốc:")
        print(f"    Numerical: [{true_accelerations[i][0]:.3f}, {true_accelerations[i][1]:.3f}, {true_accelerations[i][2]:.3f}]")
        print(f"    PF Estimate: [{results['accelerations'][i][0]:.3f}, {results['accelerations'][i][1]:.3f}, {results['accelerations'][i][2]:.3f}]")
    
    # Thống kê tổng quan
    stats = analyze_motion_statistics(results)
    
    print(f"\n=== THỐNG KÊ TỔNG QUAN ===")
    print(f"Vận tốc trung bình: {stats['velocity_stats']['mean']:.3f} m/s")
    print(f"Vận tốc tối đa: {stats['velocity_stats']['max']:.3f} m/s") 
    print(f"Gia tốc trung bình: {stats['acceleration_stats']['mean']:.3f} m/s²")
    print(f"Gia tốc tối đa: {stats['acceleration_stats']['max']:.3f} m/s²")
    print(f"Tổng quãng đường: {stats['total_distance']:.3f} m")
    print(f"Số lần đổi hướng: {stats['direction_changes']}")
    
    # Báo cáo so sánh
    print_comparison_report(comparison)
    
    # Vẽ biểu đồ so sánh
    plot_simple_comparison(results, trajectory_data, true_velocities, true_accelerations)
    
    return results


def plot_simple_comparison(results, true_positions, true_velocities, true_accelerations):
    """
    Vẽ biểu đồ so sánh đơn giản
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    time = results['time']
    
    # Vị trí X
    ax1 = axes[0, 0]
    ax1.plot(time, [p[0] for p in true_positions], 'b-', linewidth=2, label='Quan sát')
    ax1.plot(time, results['positions'][:, 0], 'g--', linewidth=2, label='PF Ước tính')
    ax1.set_title('Vị trí X')
    ax1.legend()
    ax1.grid(True)
    
    # Vị trí Y
    ax2 = axes[0, 1]
    ax2.plot(time, [p[1] for p in true_positions], 'b-', linewidth=2, label='Quan sát')
    ax2.plot(time, results['positions'][:, 1], 'g--', linewidth=2, label='PF Ước tính')
    ax2.set_title('Vị trí Y')
    ax2.legend()
    ax2.grid(True)
    
    # Vị trí Z
    ax3 = axes[0, 2]
    ax3.plot(time, [p[2] for p in true_positions], 'b-', linewidth=2, label='Quan sát')
    ax3.plot(time, results['positions'][:, 2], 'g--', linewidth=2, label='PF Ước tính')
    ax3.set_title('Vị trí Z')
    ax3.legend()
    ax3.grid(True)
    
    # Vận tốc X
    ax4 = axes[1, 0]
    ax4.plot(time, true_velocities[:, 0], 'b-', linewidth=2, label='Numerical')
    ax4.plot(time, results['velocities'][:, 0], 'g--', linewidth=2, label='PF Ước tính')
    ax4.set_title('Vận tốc X')
    ax4.legend()
    ax4.grid(True)
    
    # Vận tốc Y
    ax5 = axes[1, 1]
    ax5.plot(time, true_velocities[:, 1], 'b-', linewidth=2, label='Numerical')
    ax5.plot(time, results['velocities'][:, 1], 'g--', linewidth=2, label='PF Ước tính')
    ax5.set_title('Vận tốc Y')
    ax5.legend()
    ax5.grid(True)
    
    # Độ lớn vận tốc so sánh
    ax6 = axes[1, 2]
    vel_true_mag = np.linalg.norm(true_velocities, axis=1)
    vel_est_mag = np.linalg.norm(results['velocities'], axis=1)
    ax6.plot(time, vel_true_mag, 'b-', linewidth=2, label='Numerical |V|')
    ax6.plot(time, vel_est_mag, 'g--', linewidth=2, label='PF |V|')
    ax6.set_title('Độ lớn vận tốc')
    ax6.legend()
    ax6.grid(True)
    
    plt.suptitle('So sánh kết quả Particle Filter vs Numerical Derivatives', fontsize=14)
    plt.tight_layout()
    plt.show()


def demo_realtime_processing():
    """
    Demo xử lý từng frame một (thời gian thực)
    """
    print("\n\n=== DEMO: Xử lý thời gian thực ===")
    
    # Mô phỏng dữ liệu đến từng frame một
    all_positions = [
        [0, 0, 0], [0.2, 0.1, 0], [0.5, 0.3, 0.1], 
        [0.9, 0.6, 0.3], [1.4, 1.0, 0.6], [2.0, 1.5, 1.0]
    ]
    
    estimator = Motion3DEstimator(dt=0.1)
    
    print("Xử lý từng frame:")
    for i, pos in enumerate(all_positions):
        result = estimator.process_single_frame(pos)
        
        vel_mag = np.linalg.norm(result['velocity'])
        acc_mag = np.linalg.norm(result['acceleration'])
        
        print(f"Frame {i}: vận tốc = {vel_mag:.3f}, gia tốc = {acc_mag:.3f}")


if __name__ == "__main__":
    # Chạy demo
    results = demo_with_custom_data()
    demo_realtime_processing()
    
    print(f"\n=== HƯỚNG DẪN SỬ DỤNG ===")
    print("1. Thay thế trajectory_data bằng dữ liệu thực của bạn")
    print("2. Điều chỉnh dt theo tần số frame của bạn")
    print("3. Tùy chỉnh num_particles và noise parameters nếu cần")
    print("4. Sử dụng process_single_frame() cho xử lý thời gian thực")
    print("\nXem README.md để biết thêm chi tiết!")
