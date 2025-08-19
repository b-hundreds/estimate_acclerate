import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import norm
import copy

class ParticleFilter3D:
    """
    Bộ lọc hạt để ước tính vận tốc và gia tốc từ tọa độ 3D
    """
    
    def __init__(self, num_particles=1000, dt=1.0, process_noise_std=0.1, measurement_noise_std=0.5):
        """
        Khởi tạo bộ lọc hạt
        
        Args:
            num_particles: Số lượng hạt
            dt: Khoảng thời gian giữa các frame
            process_noise_std: Độ lệch chuẩn nhiễu quá trình
            measurement_noise_std: Độ lệch chuẩn nhiễu đo
        """
        self.num_particles = num_particles
        self.dt = dt
        self.process_noise_std = process_noise_std
        self.measurement_noise_std = measurement_noise_std
        
        # Khởi tạo các hạt
        # State vector: [x, y, z, vx, vy, vz, ax, ay, az]
        self.particles = np.zeros((num_particles, 9))
        self.weights = np.ones(num_particles) / num_particles
        
        # Ma trận chuyển đổi trạng thái (constant acceleration model)
        self.F = self._create_transition_matrix()
        
        # Ma trận quan sát (chỉ quan sát vị trí)
        self.H = np.zeros((3, 9))
        self.H[0, 0] = 1  # x
        self.H[1, 1] = 1  # y
        self.H[2, 2] = 1  # z
        
    def _create_transition_matrix(self):
        """Tạo ma trận chuyển đổi trạng thái cho mô hình gia tốc không đổi"""
        F = np.eye(9)
        dt = self.dt
        dt2 = dt * dt / 2
        
        # Cập nhật vị trí từ vận tốc và gia tốc
        F[0, 3] = dt    # x += vx * dt
        F[1, 4] = dt    # y += vy * dt
        F[2, 5] = dt    # z += vz * dt
        F[0, 6] = dt2   # x += ax * dt^2/2
        F[1, 7] = dt2   # y += ay * dt^2/2
        F[2, 8] = dt2   # z += az * dt^2/2
        
        # Cập nhật vận tốc từ gia tốc
        F[3, 6] = dt    # vx += ax * dt
        F[4, 7] = dt    # vy += ay * dt
        F[5, 8] = dt    # vz += az * dt
        
        return F
    
    def initialize_particles(self, initial_position):
        """
        Khởi tạo các hạt xung quanh vị trí ban đầu
        
        Args:
            initial_position: [x, y, z] vị trí ban đầu
        """
        # Khởi tạo vị trí xung quanh vị trí ban đầu
        self.particles[:, :3] = np.random.normal(initial_position, 0.1, (self.num_particles, 3))
        
        # Khởi tạo vận tốc và gia tốc ngẫu nhiên
        self.particles[:, 3:6] = np.random.normal(0, 0.5, (self.num_particles, 3))  # vận tốc
        self.particles[:, 6:9] = np.random.normal(0, 0.1, (self.num_particles, 3))  # gia tốc
        
        # Reset weights
        self.weights = np.ones(self.num_particles) / self.num_particles
    
    def predict(self):
        """Bước dự đoán: cập nhật các hạt theo mô hình chuyển động"""
        for i in range(self.num_particles):
            # Áp dụng mô hình chuyển động
            self.particles[i] = self.F @ self.particles[i]
            
            # Thêm nhiễu quá trình
            noise = np.random.normal(0, self.process_noise_std, 9)
            self.particles[i] += noise
    
    def update(self, measurement):
        """
        Bước cập nhật: tính toán trọng số dựa trên quan sát
        
        Args:
            measurement: [x, y, z] tọa độ quan sát được
        """
        for i in range(self.num_particles):
            # Dự đoán quan sát từ trạng thái hạt
            predicted_measurement = self.H @ self.particles[i]
            
            # Tính toán likelihood
            residual = measurement - predicted_measurement
            likelihood = 1.0
            for j in range(3):
                likelihood *= norm.pdf(residual[j], 0, self.measurement_noise_std)
            
            self.weights[i] = likelihood
        
        # Chuẩn hóa trọng số
        self.weights += 1e-300  # Tránh chia cho 0
        self.weights /= np.sum(self.weights)
    
    def resample(self):
        """Lấy mẫu lại các hạt theo trọng số"""
        # Kiểm tra effective sample size
        eff_sample_size = 1.0 / np.sum(self.weights**2)
        
        if eff_sample_size < self.num_particles / 2:
            # Lấy mẫu lại
            indices = np.random.choice(self.num_particles, self.num_particles, p=self.weights)
            self.particles = self.particles[indices]
            self.weights = np.ones(self.num_particles) / self.num_particles
    
    def get_estimate(self):
        """Lấy ước tính trạng thái (weighted average)"""
        estimate = np.average(self.particles, weights=self.weights, axis=0)
        return {
            'position': estimate[:3],
            'velocity': estimate[3:6],
            'acceleration': estimate[6:9]
        }
    
    def process_frame(self, measurement):
        """
        Xử lý một frame mới
        
        Args:
            measurement: [x, y, z] tọa độ quan sát được
            
        Returns:
            Dict chứa ước tính vị trí, vận tốc và gia tốc
        """
        self.predict()
        self.update(measurement)
        self.resample()
        return self.get_estimate()


def generate_test_data(num_frames=100, dt=0.1):
    """
    Tạo dữ liệu test: chuyển động với gia tốc biến thiên
    """
    t = np.arange(num_frames) * dt
    
    # Chuyển động tròn với gia tốc thay đổi
    radius = 5.0
    omega = 0.5  # tần số góc
    
    # Vị trí thực
    x_true = radius * np.cos(omega * t)
    y_true = radius * np.sin(omega * t)
    z_true = 0.2 * t  # chuyển động thẳng đều theo z
    
    positions_true = np.column_stack([x_true, y_true, z_true])
    
    # Vận tốc thực
    vx_true = -radius * omega * np.sin(omega * t)
    vy_true = radius * omega * np.cos(omega * t)
    vz_true = np.full_like(t, 0.2)
    
    velocities_true = np.column_stack([vx_true, vy_true, vz_true])
    
    # Gia tốc thực
    ax_true = -radius * omega**2 * np.cos(omega * t)
    ay_true = -radius * omega**2 * np.sin(omega * t)
    az_true = np.zeros_like(t)
    
    accelerations_true = np.column_stack([ax_true, ay_true, az_true])
    
    # Thêm nhiễu vào quan sát
    noise_std = 0.1
    positions_noisy = positions_true + np.random.normal(0, noise_std, positions_true.shape)
    
    return {
        'positions_true': positions_true,
        'velocities_true': velocities_true,
        'accelerations_true': accelerations_true,
        'positions_noisy': positions_noisy,
        'time': t
    }


def main():
    """Hàm chính để demo chương trình"""
    print("Bắt đầu demo bộ lọc hạt 3D...")
    
    # Tạo dữ liệu test
    data = generate_test_data(num_frames=200, dt=0.05)
    
    # Khởi tạo bộ lọc hạt
    pf = ParticleFilter3D(
        num_particles=1000,
        dt=0.05,
        process_noise_std=0.05,
        measurement_noise_std=0.1
    )
    
    # Khởi tạo với frame đầu tiên
    pf.initialize_particles(data['positions_noisy'][0])
    
    # Lưu kết quả ước tính
    estimated_positions = []
    estimated_velocities = []
    estimated_accelerations = []
    
    print("Đang xử lý các frame...")
    for i, measurement in enumerate(data['positions_noisy']):
        estimate = pf.process_frame(measurement)
        
        estimated_positions.append(estimate['position'])
        estimated_velocities.append(estimate['velocity'])
        estimated_accelerations.append(estimate['acceleration'])
        
        if i % 50 == 0:
            print(f"Đã xử lý frame {i}")
    
    # Chuyển đổi thành numpy arrays
    estimated_positions = np.array(estimated_positions)
    estimated_velocities = np.array(estimated_velocities)
    estimated_accelerations = np.array(estimated_accelerations)
    
    # Tính toán lỗi
    pos_error = np.mean(np.linalg.norm(data['positions_true'] - estimated_positions, axis=1))
    vel_error = np.mean(np.linalg.norm(data['velocities_true'] - estimated_velocities, axis=1))
    acc_error = np.mean(np.linalg.norm(data['accelerations_true'] - estimated_accelerations, axis=1))
    
    print(f"\nKết quả:")
    print(f"Lỗi trung bình vị trí: {pos_error:.4f}")
    print(f"Lỗi trung bình vận tốc: {vel_error:.4f}")
    print(f"Lỗi trung bình gia tốc: {acc_error:.4f}")
    
    # Vẽ biểu đồ so sánh
    plot_results(data, estimated_positions, estimated_velocities, estimated_accelerations)


def plot_results(data, est_pos, est_vel, est_acc):
    """Vẽ biểu đồ so sánh kết quả"""
    fig = plt.figure(figsize=(15, 12))
    
    # Vẽ quỹ đạo 3D
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(data['positions_true'][:, 0], data['positions_true'][:, 1], data['positions_true'][:, 2], 
             'b-', label='Quỹ đạo thực', linewidth=2)
    ax1.scatter(data['positions_noisy'][:, 0], data['positions_noisy'][:, 1], data['positions_noisy'][:, 2], 
                c='r', s=1, alpha=0.5, label='Quan sát')
    ax1.plot(est_pos[:, 0], est_pos[:, 1], est_pos[:, 2], 
             'g--', label='Ước tính PF', linewidth=2)
    ax1.set_title('Quỹ đạo 3D')
    ax1.legend()
    
    # Vẽ vị trí theo thời gian
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(data['time'], data['positions_true'][:, 0], 'b-', label='X thực')
    ax2.plot(data['time'], est_pos[:, 0], 'g--', label='X ước tính')
    ax2.plot(data['time'], data['positions_true'][:, 1], 'r-', label='Y thực')
    ax2.plot(data['time'], est_pos[:, 1], 'm--', label='Y ước tính')
    ax2.set_title('Vị trí X, Y theo thời gian')
    ax2.legend()
    ax2.grid(True)
    
    # Vẽ vận tốc theo thời gian
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(data['time'], data['velocities_true'][:, 0], 'b-', label='Vx thực')
    ax3.plot(data['time'], est_vel[:, 0], 'g--', label='Vx ước tính')
    ax3.plot(data['time'], data['velocities_true'][:, 1], 'r-', label='Vy thực')
    ax3.plot(data['time'], est_vel[:, 1], 'm--', label='Vy ước tính')
    ax3.set_title('Vận tốc X, Y theo thời gian')
    ax3.legend()
    ax3.grid(True)
    
    # Vẽ gia tốc theo thời gian
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(data['time'], data['accelerations_true'][:, 0], 'b-', label='Ax thực')
    ax4.plot(data['time'], est_acc[:, 0], 'g--', label='Ax ước tính')
    ax4.plot(data['time'], data['accelerations_true'][:, 1], 'r-', label='Ay thực')
    ax4.plot(data['time'], est_acc[:, 1], 'm--', label='Ay ước tính')
    ax4.set_title('Gia tốc X, Y theo thời gian')
    ax4.legend()
    ax4.grid(True)
    
    # Vẽ lỗi vị trí
    ax5 = fig.add_subplot(2, 3, 5)
    pos_error = np.linalg.norm(data['positions_true'] - est_pos, axis=1)
    ax5.plot(data['time'], pos_error, 'r-')
    ax5.set_title('Lỗi vị trí theo thời gian')
    ax5.grid(True)
    
    # Vẽ lỗi vận tốc
    ax6 = fig.add_subplot(2, 3, 6)
    vel_error = np.linalg.norm(data['velocities_true'] - est_vel, axis=1)
    ax6.plot(data['time'], vel_error, 'b-')
    ax6.set_title('Lỗi vận tốc theo thời gian')
    ax6.grid(True)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
