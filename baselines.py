# baselines.py

import numpy as np

class DirectTransmission:
    """
    Chiến lược cơ sở: Luôn cố gắng truyền tin một cách ngây thơ.
    Nó không quan tâm đến trạng thái của môi trường.
    Hành động: Luôn gửi với alpha cố định 0.2 và dùng chế độ D2D.
    """
    def __init__(self, num_agents, action_dim, env_params=None):
        self.num_agents = num_agents
        self.action_dim = action_dim
        # Fixed alpha = 0.2: map to action[0] using inverse of env mapping
        # alpha = 0.5 * (action[0] + 1.0) * alpha_max => action[0] = (2*alpha/alpha_max) - 1.0
        alpha_max = 0.35  # Default from env
        if env_params and 'alpha_max' in env_params:
            alpha_max = env_params['alpha_max']
        target_alpha = 0.2
        action_0 = (2.0 * target_alpha / alpha_max) - 1.0  # ≈ 0.143
        # fixed_action: [alpha=0.2 mapped, mode_d2d (=-1.0)]
        self.fixed_action = np.array([action_0, -1.0], dtype=np.float32)

    def select_actions(self, states):
        # Trả về cùng một hành động cho tất cả các agent, bỏ qua trạng thái
        return [self.fixed_action for _ in range(self.num_agents)]

class GreedyStrategy:
    """
    Chiến lược tham lam: Tại mỗi bước, chọn hành động (chế độ D2D hoặc Relay)
    tối đa hóa SINR tức thời. Sử dụng alpha cố định 0.2 (không tối ưu alpha).
    """
    def __init__(self, num_agents, action_dim, env_params):
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.alpha1 = env_params.get('alpha1', 0.2)  # Fixed alpha for baseline
        self.jammer_power = env_params['jammer_power']
        self.noise_power = env_params['noise_power']
        self.backscatter_gain = env_params.get('backscatter_gain', 1e4)  # Include gain for fair comparison
        # Map fixed alpha to action[0] using inverse of env mapping
        alpha_max = env_params.get('alpha_max', 0.35)
        self.action_0_mapped = (2.0 * self.alpha1 / alpha_max) - 1.0  # ≈ 0.143 for alpha=0.2

    def select_actions(self, states):
        actions = []
        for i in range(self.num_agents):
            state = states[i]
            
            # Khôi phục các giá trị hệ số kênh từ trạng thái (đã được log10)
            g_su_du = 10**state[1]
            g_su_rbs = 10**state[2]
            g_rbs_du = 10**state[3]
            g_jam_su = 10**state[4]
            g_jam_du = 10**state[5]
            g_jam_rbs = 10**state[6]

            # --- Tính toán SINR Backscatter cho chế độ D2D ---
            # Apply backscatter_gain like in environment for fair comparison
            num_d2d = self.backscatter_gain * g_jam_su * g_su_du * (self.alpha1**2) * self.jammer_power
            den_d2d = g_jam_du * self.jammer_power + self.noise_power
            sinr_d2d = num_d2d / (den_d2d + 1e-9)

            # --- Tính toán SINR Backscatter cho chế độ Relay ---
            # Chặng 1: SU -> rBS (backscatter với cùng alpha) - apply gain
            num1_relay = self.backscatter_gain * g_jam_su * g_su_rbs * (self.alpha1**2) * self.jammer_power
            den1_relay = g_jam_rbs * self.jammer_power + self.noise_power
            sinr1_relay = num1_relay / (den1_relay + 1e-9)
            
            # Chặng 2: rBS -> DU (backscatter) - apply gain
            num2_relay = self.backscatter_gain * g_jam_rbs * g_rbs_du * (self.alpha1**2) * self.jammer_power
            den2_relay = g_jam_du * self.jammer_power + self.noise_power
            sinr2_relay = num2_relay / (den2_relay + 1e-9)
            
            sinr_relay = min(sinr1_relay, sinr2_relay)

            # --- So sánh và đưa ra quyết định ---
            if sinr_d2d >= sinr_relay:
                # Chọn D2D với alpha cố định 0.2
                action = np.array([self.action_0_mapped, -1.0]) 
            else:
                # Chọn Relay với alpha cố định 0.2
                action = np.array([self.action_0_mapped, 1.0])
            
            actions.append(action)
        return actions

    # Unified API used by evaluation
    def get_actions(self, states):
        return self.select_actions(states)

class FrequencyHopping:
    """
    Chiến lược kinh điển: Nhảy tần để tránh nhiễu.
    Mô hình này không dùng Jamming Modulation, nên ta cần tính toán reward một cách riêng biệt.
    """
    def __init__(self, num_agents, env_params):
        self.num_agents = num_agents
        self.env_params = env_params  # Store for get_actions
        # Giả định có 40 kênh tần số, và jammer chiếm 10 kênh trong đó
        self.num_channels = 40
        self.num_jammed_channels = 10
        self.p_collision = self.num_jammed_channels / self.num_channels

        # Các tham số cho truyền thông bình thường (khi không bị nhiễu)
        self.alpha1 = env_params.get('alpha1', 0.2)
        self.jammer_power = env_params['jammer_power']
        self.noise_power = env_params['noise_power']

    def get_rewards(self, states):
        """
        Tính toán phần thưởng kỳ vọng cho chiến lược FH.
        Không có 'hành động' cụ thể, kết quả mang tính xác suất.
        """
        rewards = []
        for i in range(self.num_agents):
            state = states[i]
            # Lấy hệ số kênh SU-DU
            g_su_du = 10**state[1]

            # success hop: jammer avoided -> no jammer power on that channel
            sinr_success = (self.alpha1 ** 2) * g_su_du * 1.0 / (self.noise_power + 1e-9)
            throughput_success = np.log2(1.0 + sinr_success)

            # collision hop: jammer present -> full jammer power
            sinr_fail = (self.alpha1 ** 2) * g_su_du * self.jammer_power / (self.noise_power + 1e-9)
            throughput_fail = np.log2(1.0 + sinr_fail)

            # Expected rate
            p_success = 1 - self.p_collision
            expected_reward = p_success * throughput_success + (1 - p_success) * throughput_fail
            rewards.append(expected_reward)
        
        return rewards

    # Provide actions for evaluation; FH mapped to always D2D with fixed alpha=0.2
    def get_actions(self, states):
        # Map fixed alpha=0.2 to action[0]
        alpha_max = 0.35  # Default
        if hasattr(self, 'env_params') and self.env_params:
            alpha_max = self.env_params.get('alpha_max', 0.35)
        action_0 = (2.0 * self.alpha1 / alpha_max) - 1.0
        return [np.array([action_0, -1.0], dtype=np.float32) for _ in range(self.num_agents)]