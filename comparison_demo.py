"""
Demo so sánh kết quả ước tính với ground truth
"""
from motion_utils import (Motion3DEstimator, compare_with_ground_truth, 
                         print_comparison_report, calculate_numerical_derivatives)
import numpy as np
import matplotlib.pyplot as plt


def create_test_trajectory_with_ground_truth(num_points=100000, dt=0.05):
    """
    Tạo quỹ đạo test với ground truth đã biết
    """
    t = np.arange(num_points) * dt
    
    # Tạo chuyển động phức tạp: spiral + oscillation
    radius = 2.0
    omega = 0.8
    
    # Vị trí thực tế (analytical)
    x_true = radius * np.cos(omega * t) * np.exp(-0.1 * t)
    y_true = radius * np.sin(omega * t) * np.exp(-0.1 * t)
    z_true = 0.5 * t + 0.2 * np.sin(2 * omega * t)
    
    positions_true = np.column_stack([x_true, y_true, z_true])
    
    # Vận tốc thực tế (analytical derivatives)
    vx_true = radius * omega * (-np.sin(omega * t) * np.exp(-0.1 * t) - 
                               0.1 * np.cos(omega * t) * np.exp(-0.1 * t))
    vy_true = radius * omega * (np.cos(omega * t) * np.exp(-0.1 * t) - 
                               0.1 * np.sin(omega * t) * np.exp(-0.1 * t))
    vz_true = 0.5 + 0.4 * omega * np.cos(2 * omega * t)
    
    velocities_true = np.column_stack([vx_true, vy_true, vz_true])
    
    # Gia tốc thực tế (second derivatives)
    ax_true = radius * omega**2 * (-np.cos(omega * t) * np.exp(-0.1 * t) + 
                                  0.2 * np.sin(omega * t) * np.exp(-0.1 * t) + 
                                  0.01 * np.cos(omega * t) * np.exp(-0.1 * t))
    ay_true = radius * omega**2 * (-np.sin(omega * t) * np.exp(-0.1 * t) - 
                                  0.2 * np.cos(omega * t) * np.exp(-0.1 * t) + 
                                  0.01 * np.sin(omega * t) * np.exp(-0.1 * t))
    az_true = -0.8 * omega**2 * np.sin(2 * omega * t)
    
    accelerations_true = np.column_stack([ax_true, ay_true, az_true])
    
    # Thêm nhiễu vào quan sát
    noise_std = 0.05
    positions_noisy = positions_true + np.random.normal(0, noise_std, positions_true.shape)
    
    return {
        'positions_true': positions_true,
        'velocities_true': velocities_true,
        'accelerations_true': accelerations_true,
        'positions_noisy': positions_noisy,
        'time': t
    }


def plot_comparison_results(data, estimated_results, comparison):
    """
    Vẽ biểu đồ so sánh chi tiết
    """
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Quỹ đạo 3D
    ax1 = fig.add_subplot(3, 4, 1, projection='3d')
    ax1.plot(data['positions_true'][:, 0], data['positions_true'][:, 1], 
             data['positions_true'][:, 2], 'b-', linewidth=2, label='Ground Truth')
    ax1.scatter(data['positions_noisy'][:, 0], data['positions_noisy'][:, 1], 
                data['positions_noisy'][:, 2], c='r', s=8, alpha=0.5, label='Noisy Obs.')
    ax1.plot(estimated_results['positions'][:, 0], estimated_results['positions'][:, 1], 
             estimated_results['positions'][:, 2], 'g--', linewidth=2, label='PF Estimate')
    ax1.set_title('Quỹ đạo 3D')
    ax1.legend()
    
    # 2. So sánh vị trí X
    ax2 = fig.add_subplot(3, 4, 2)
    ax2.plot(data['time'], data['positions_true'][:, 0], 'b-', linewidth=2, label='True X')
    ax2.plot(data['time'], estimated_results['positions'][:, 0], 'g--', linewidth=2, label='Est. X')
    ax2.scatter(data['time'], data['positions_noisy'][:, 0], c='r', s=4, alpha=0.5, label='Obs. X')
    ax2.set_title('Vị trí X')
    ax2.legend()
    ax2.grid(True)
    
    # 3. So sánh vị trí Y
    ax3 = fig.add_subplot(3, 4, 3)
    ax3.plot(data['time'], data['positions_true'][:, 1], 'b-', linewidth=2, label='True Y')
    ax3.plot(data['time'], estimated_results['positions'][:, 1], 'g--', linewidth=2, label='Est. Y')
    ax3.scatter(data['time'], data['positions_noisy'][:, 1], c='r', s=4, alpha=0.5, label='Obs. Y')
    ax3.set_title('Vị trí Y')
    ax3.legend()
    ax3.grid(True)
    
    # 4. So sánh vị trí Z
    ax4 = fig.add_subplot(3, 4, 4)
    ax4.plot(data['time'], data['positions_true'][:, 2], 'b-', linewidth=2, label='True Z')
    ax4.plot(data['time'], estimated_results['positions'][:, 2], 'g--', linewidth=2, label='Est. Z')
    ax4.scatter(data['time'], data['positions_noisy'][:, 2], c='r', s=4, alpha=0.5, label='Obs. Z')
    ax4.set_title('Vị trí Z')
    ax4.legend()
    ax4.grid(True)
    
    # 5. So sánh vận tốc X
    ax5 = fig.add_subplot(3, 4, 5)
    ax5.plot(data['time'], data['velocities_true'][:, 0], 'b-', linewidth=2, label='True Vx')
    ax5.plot(data['time'], estimated_results['velocities'][:, 0], 'g--', linewidth=2, label='Est. Vx')
    ax5.set_title('Vận tốc X')
    ax5.legend()
    ax5.grid(True)
    
    # 6. So sánh vận tốc Y
    ax6 = fig.add_subplot(3, 4, 6)
    ax6.plot(data['time'], data['velocities_true'][:, 1], 'b-', linewidth=2, label='True Vy')
    ax6.plot(data['time'], estimated_results['velocities'][:, 1], 'g--', linewidth=2, label='Est. Vy')
    ax6.set_title('Vận tốc Y')
    ax6.legend()
    ax6.grid(True)
    
    # 7. So sánh vận tốc Z
    ax7 = fig.add_subplot(3, 4, 7)
    ax7.plot(data['time'], data['velocities_true'][:, 2], 'b-', linewidth=2, label='True Vz')
    ax7.plot(data['time'], estimated_results['velocities'][:, 2], 'g--', linewidth=2, label='Est. Vz')
    ax7.set_title('Vận tốc Z')
    ax7.legend()
    ax7.grid(True)
    
    # 8. Độ lớn vận tốc
    ax8 = fig.add_subplot(3, 4, 8)
    vel_true_mag = np.linalg.norm(data['velocities_true'], axis=1)
    vel_est_mag = np.linalg.norm(estimated_results['velocities'], axis=1)
    ax8.plot(data['time'], vel_true_mag, 'b-', linewidth=2, label='True |V|')
    ax8.plot(data['time'], vel_est_mag, 'g--', linewidth=2, label='Est. |V|')
    ax8.set_title('Độ lớn vận tốc')
    ax8.legend()
    ax8.grid(True)
    
    # 9. So sánh gia tốc X
    ax9 = fig.add_subplot(3, 4, 9)
    ax9.plot(data['time'], data['accelerations_true'][:, 0], 'b-', linewidth=2, label='True Ax')
    ax9.plot(data['time'], estimated_results['accelerations'][:, 0], 'g--', linewidth=2, label='Est. Ax')
    ax9.set_title('Gia tốc X')
    ax9.legend()
    ax9.grid(True)
    
    # 10. So sánh gia tốc Y
    ax10 = fig.add_subplot(3, 4, 10)
    ax10.plot(data['time'], data['accelerations_true'][:, 1], 'b-', linewidth=2, label='True Ay')
    ax10.plot(data['time'], estimated_results['accelerations'][:, 1], 'g--', linewidth=2, label='Est. Ay')
    ax10.set_title('Gia tốc Y')
    ax10.legend()
    ax10.grid(True)
    
    # 11. Lỗi vị trí theo thời gian
    ax11 = fig.add_subplot(3, 4, 11)
    ax11.plot(data['time'], comparison['position_errors']['errors_per_frame'], 'r-', linewidth=2)
    ax11.set_title('Lỗi vị trí')
    ax11.set_ylabel('Lỗi (m)')
    ax11.grid(True)
    
    # 12. Lỗi vận tốc theo thời gian
    ax12 = fig.add_subplot(3, 4, 12)
    if 'velocity_errors' in comparison:
        ax12.plot(data['time'], comparison['velocity_errors']['errors_per_frame'], 'orange', linewidth=2)
    ax12.set_title('Lỗi vận tốc')
    ax12.set_ylabel('Lỗi (m/s)')
    ax12.grid(True)
    
    plt.tight_layout()
    plt.suptitle('So sánh kết quả Particle Filter vs Ground Truth', fontsize=16, y=1.02)
    plt.show()


def demo_comparison_with_ground_truth():
    """
    Demo so sánh với ground truth
    """
    print("=== DEMO SO SÁNH VỚI GROUND TRUTH ===\n")
    
    # Tạo dữ liệu test
    print("Tạo dữ liệu test với ground truth...")
    data = create_test_trajectory_with_ground_truth(num_points=150, dt=0.05)
    
    # Khởi tạo và chạy Particle Filter
    print("Chạy Particle Filter...")
    estimator = Motion3DEstimator(
        dt=0.05,
        num_particles=800,
        process_noise=0.08,
        measurement_noise=0.05
    )
    
    estimated_results = estimator.process_positions(data['positions_noisy'])
    
    # So sánh với ground truth
    print("So sánh kết quả...")
    comparison = compare_with_ground_truth(
        estimated_results,
        data['positions_true'],
        data['velocities_true'],
        data['accelerations_true']
    )
    
    # In báo cáo so sánh
    print_comparison_report(comparison)
    
    # Vẽ biểu đồ so sánh
    print("\nVẽ biểu đồ so sánh...")
    plot_comparison_results(data, estimated_results, comparison)
    
    return data, estimated_results, comparison


def demo_comparison_with_numerical_derivatives():
    """
    Demo so sánh với đạo hàm số (khi không có analytical ground truth)
    """
    print("\n\n=== DEMO SO SÁNH VỚI ĐẠO HÀM SỐ ===")
    print("(Sử dụng khi không có ground truth chính xác)\n")
    
    # Tạo dữ liệu từ quỹ đạo bất kỳ
    t = np.linspace(0, 5, 80)
    dt = t[1] - t[0]
    
    # Chuyển động parabol với nhiễu
    x = 2 * t
    y = -0.5 * t**2 + 3 * t
    z = 0.1 * t**2
    
    true_positions = np.column_stack([x, y, z])
    noisy_positions = true_positions + np.random.normal(0, 0.08, true_positions.shape)
    
    # Tính ground truth bằng đạo hàm số
    true_velocities, true_accelerations = calculate_numerical_derivatives(true_positions, dt)
    
    # Chạy Particle Filter
    estimator = Motion3DEstimator(dt=dt, num_particles=500)
    estimated_results = estimator.process_positions(noisy_positions)
    
    # So sánh
    comparison = compare_with_ground_truth(
        estimated_results,
        true_positions,
        true_velocities,
        true_accelerations
    )
    
    print_comparison_report(comparison)
    
    # Vẽ biểu đồ đơn giản
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Vị trí
    ax1 = axes[0, 0]
    ax1.plot(t, true_positions[:, 0], 'b-', label='True X', linewidth=2)
    ax1.plot(t, estimated_results['positions'][:, 0], 'g--', label='Est. X', linewidth=2)
    ax1.scatter(t, noisy_positions[:, 0], c='r', s=4, alpha=0.6, label='Obs. X')
    ax1.set_title('Vị trí X')
    ax1.legend()
    ax1.grid(True)
    
    # Vận tốc
    ax2 = axes[0, 1]
    ax2.plot(t, true_velocities[:, 0], 'b-', label='True Vx', linewidth=2)
    ax2.plot(t, estimated_results['velocities'][:, 0], 'g--', label='Est. Vx', linewidth=2)
    ax2.set_title('Vận tốc X')
    ax2.legend()
    ax2.grid(True)
    
    # Lỗi vị trí
    ax3 = axes[1, 0]
    ax3.plot(t, comparison['position_errors']['errors_per_frame'], 'r-', linewidth=2)
    ax3.set_title('Lỗi vị trí')
    ax3.set_ylabel('Lỗi (m)')
    ax3.grid(True)
    
    # Lỗi vận tốc
    ax4 = axes[1, 1]
    ax4.plot(t, comparison['velocity_errors']['errors_per_frame'], 'orange', linewidth=2)
    ax4.set_title('Lỗi vận tốc')
    ax4.set_ylabel('Lỗi (m/s)')
    ax4.grid(True)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Demo với ground truth chính xác
    data, results, comparison = demo_comparison_with_ground_truth()
    
    # Demo với đạo hàm số
    demo_comparison_with_numerical_derivatives()
    
    print("\n" + "="*60)
    print("✅ HOÀN THÀNH DEMO SO SÁNH")
    print("="*60)
    print("🔍 Kết quả cho thấy:")
    print("   - Particle Filter ước tính tốt vị trí và vận tốc")
    print("   - Gia tốc có thể có nhiễu hơn do là đạo hàm bậc 2")
    print("   - Hiệu suất phụ thuộc vào tham số noise và số hạt")
    print("   - So sánh giúp điều chỉnh tham số để có kết quả tốt nhất")
