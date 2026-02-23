# environment.py

import numpy as np
import random
import torch

class CommEnvironment:
    def __init__(self, num_agents=5, area_size=120, jammer_power=1.0, noise_power=1e-4, path_loss_exponent=2.0, phy: str = 'backscatter', backscatter_alpha1: float = 0.2, c_switch_per_bit: float = 1e-3, c_sense_overhead: float = 1e-4, backscatter_gain: float = 1e4, alpha_max: float = 0.35, alpha_off: float = 0.02, sinr_threshold: float = 0.01):
        print("Initializing Communication Environment...")
        self.num_agents = num_agents
        self.area_size = area_size
        self.jammer_power = jammer_power  # P_J
        self.noise_power = noise_power    # sigma_R^2
        self.path_loss_exponent = path_loss_exponent # alpha

        # PHY selection kept for backward compatibility; always treated as backscatter
        self.phy = 'backscatter'
        # Backscatter parameters
        self.backscatter_alpha0 = 0.0
        self.backscatter_alpha1 = float(backscatter_alpha1)
        self.backscatter_gain = float(backscatter_gain)
        # Continuous alpha parameters
        self.alpha_max = float(alpha_max)
        self.alpha_off = float(alpha_off)
        self.sinr_threshold = float(sinr_threshold)
        # Simple energy cost model for backscatter
        self.c_switch_per_bit = float(c_switch_per_bit)
        self.c_sense_overhead = float(c_sense_overhead)

        # Các thực thể: SU, DU, Jammer, Relay Base Station (rBS)
        self.sus = None
        self.dus = None
        self.jammer = None
        self.rbs = np.array([area_size / 2, area_size / 2]) # rBS đặt ở trung tâm

        # [DEPRECATED] PGA gain retained only for legacy imports; not used in SINR
        self.pga_gain = 100

        self.state_dim = 8 # Kích thước vector trạng thái cho mỗi agent
        self.action_dim = 2 # Kích thước vector hành động cho mỗi agent
        
        # Metrics tracking
        self.total_steps = 0
        self.successful_transmissions = 0
        self.total_energy = 0
        self.total_throughput = 0  # Track cumulative throughput

        # Ablation flag: reward shaping v2 (default on)
        self.use_reward_v2 = True

        self.reset()
        print("Environment Initialized.")

    def reset(self):
        """Khởi tạo lại vị trí của các thực thể cho mỗi episode mới."""
        self.sus = np.random.rand(self.num_agents, 2) * self.area_size
        self.dus = np.random.rand(self.num_agents, 2) * self.area_size
        self.jammer = np.random.rand(1, 2) * self.area_size
        
        # Reset metrics
        self.total_steps = 0
        self.successful_transmissions = 0
        self.total_energy = 0
        self.total_throughput = 0
        
        # Trả về trạng thái ban đầu của tất cả các agent
        return self._get_states()
    
    def get_metrics(self):
        """Return current episode metrics"""
        if self.total_steps == 0:
            return {
                'success_rate': 0.0,
                'energy_efficiency': 0.0,
                'avg_energy_per_step': 0.0,
                'avg_throughput': 0.0,
                'throughput_efficiency': 0.0
            }
        return {
            'success_rate': self.successful_transmissions / (self.total_steps * self.num_agents),
            'energy_efficiency': self.successful_transmissions / max(self.total_energy, 1e-9),
            'avg_energy_per_step': self.total_energy / self.total_steps,
            'avg_throughput': self.total_throughput / (self.total_steps * self.num_agents),
            'throughput_efficiency': self.total_throughput / max(self.total_energy, 1e-9)
        }

    def _get_distance(self, pos1, pos2):
        return np.sqrt(np.sum((pos1 - pos2)**2))

    def _get_channel_gain(self, pos1, pos2):
        dist = self._get_distance(pos1, pos2)
        # Để tránh chia cho 0, thêm một epsilon nhỏ
        return (dist + 1e-6) ** -self.path_loss_exponent

    def _get_states(self):
        """Tạo vector trạng thái cho tất cả các agent."""
        states = []
        jnr = self.jammer_power / self.noise_power

        for i in range(self.num_agents):
            su_pos = self.sus[i]
            du_pos = self.dus[i]
            jammer_pos = self.jammer[0]

            # Các hệ số kênh liên quan đến agent i
            g_su_du = self._get_channel_gain(su_pos, du_pos)
            g_su_rbs = self._get_channel_gain(su_pos, self.rbs)
            g_rbs_du = self._get_channel_gain(self.rbs, du_pos)
            
            # Các hệ số kênh liên quan đến jammer
            g_jam_su = self._get_channel_gain(jammer_pos, su_pos)  # h1^2
            g_jam_du = self._get_channel_gain(jammer_pos, du_pos)  # h3^2
            g_jam_rbs = self._get_channel_gain(jammer_pos, self.rbs)
            
            # Vector trạng thái: JNR và các hệ số kênh quan trọng
            state = [
                np.log10(jnr + 1e-9),
                np.log10(g_su_du + 1e-9),
                np.log10(g_su_rbs + 1e-9),
                np.log10(g_rbs_du + 1e-9),
                np.log10(g_jam_su + 1e-9),
                np.log10(g_jam_du + 1e-9),
                np.log10(g_jam_rbs + 1e-9),
                self._get_distance(su_pos, du_pos) / self.area_size # Khoảng cách chuẩn hóa
            ]
            states.append(np.array(state, dtype=np.float32))
        return states

    def step(self, actions):
        """
        Thực thi hành động của tất cả các agent và trả về trạng thái mới, phần thưởng.
        `actions` là một list, mỗi phần tử là hành động của một agent.
        Hành động của mỗi agent là một vector 2 chiều:
        - action[0]: Lựa chọn hệ số khuếch đại (ví dụ: > 0 là gửi '1', <= 0 là gửi '0')
        - action[1]: Lựa chọn chế độ giao tiếp (> 0 là Relay, <= 0 là D2D)
        """
        rewards = []
        info = {'sinr_values': [], 'modes': [], 'alpha_choices': [], 'throughput_values': []}
        
        # Di chuyển các thực thể một cách ngẫu nhiên
        self.sus += np.random.randn(self.num_agents, 2) * 5.0 # Tốc độ di chuyển
        self.dus += np.random.randn(self.num_agents, 2) * 5.0
        # Jammer di chuyển chậm, phân bố đồng đều để ổn định kênh (±2.0)
        jx = float(self.jammer[0, 0]) + random.uniform(-2.0, 2.0)
        jy = float(self.jammer[0, 1]) + random.uniform(-2.0, 2.0)
        self.jammer[0, 0] = jx
        self.jammer[0, 1] = jy

        # Giữ các thực thể trong vùng mô phỏng
        self.sus = np.clip(self.sus, 0, self.area_size)
        self.dus = np.clip(self.dus, 0, self.area_size)
        self.jammer = np.clip(self.jammer, 0, self.area_size)
        
        self.total_steps += 1

        for i in range(self.num_agents):
            action = actions[i]
            su_pos = self.sus[i]
            du_pos = self.dus[i]
            jammer_pos = self.jammer[0]

            # Giải mã hành động: Continuous α mapping from [-1, 1] to [0, alpha_max]
            raw = float(action[0])  # ∈ [-1, 1]
            alpha = 0.5 * (raw + 1.0) * self.alpha_max  # ∈ [0, alpha_max]
            if alpha < self.alpha_off:
                alpha = 0.0
            mode_is_relay = float(action[1]) >= 0.0  # True => Relay, False => D2D
            mode_choice = 'relay' if mode_is_relay else 'd2d'
            
            # Track energy consumption: simplified model based on alpha
            energy_cost = 1e-3 + alpha**2
            self.total_energy += energy_cost
            
            # Tính toán SINR và phần thưởng dựa trên hành động
            h_jam_su_sq = self._get_channel_gain(jammer_pos, su_pos)
            h_jam_du_sq = self._get_channel_gain(jammer_pos, du_pos)
            
            sinr = 0
            if mode_choice == 'd2d':
                h_su_du_sq = self._get_channel_gain(su_pos, du_pos)
                # Backscatter D2D: apply gain boost
                numerator = self.backscatter_gain * h_jam_su_sq * h_su_du_sq * (alpha**2) * self.jammer_power
                denominator = h_jam_du_sq * self.jammer_power + self.noise_power
                sinr = numerator / (denominator + 1e-9)

            elif mode_choice == 'relay':
                # Relay: SINR là min của hai chặng
                # Chặng 1: SU -> rBS
                h_jam_rbs_sq = self._get_channel_gain(jammer_pos, self.rbs)
                h_su_rbs_sq = self._get_channel_gain(su_pos, self.rbs)
                # Backscatter hop 1 - apply gain boost
                num1 = self.backscatter_gain * h_jam_su_sq * h_su_rbs_sq * (alpha**2) * self.jammer_power
                den1 = h_jam_rbs_sq * self.jammer_power + self.noise_power
                sinr1 = num1 / (den1 + 1e-9)

                # Chặng 2: rBS -> DU
                h_rbs_du_sq = self._get_channel_gain(self.rbs, du_pos)
                # Backscatter hop 2 - apply gain boost
                num2 = self.backscatter_gain * h_jam_rbs_sq * h_rbs_du_sq * (alpha**2) * self.jammer_power
                den2 = h_jam_du_sq * self.jammer_power + self.noise_power
                sinr2 = num2 / (den2 + 1e-9)
                
                sinr = min(sinr1, sinr2)
            
            # Track success
            is_successful = sinr > self.sinr_threshold
            if is_successful:
                self.successful_transmissions += 1

            # Throughput (bits/s/Hz)
            throughput = np.log2(1.0 + max(sinr, 0.0))
            self.total_throughput += throughput

            # Reward shaping (v2 by default)
            if getattr(self, 'use_reward_v2', True):
                margin = (sinr / (self.sinr_threshold + 1e-9)) - 1.0
                if is_successful:
                    reward = 0.8 + 1.2 * throughput + 0.25 * torch.tanh(torch.tensor(margin)).item() - 0.02 * (alpha ** 2)
                else:
                    reward = -0.6 + 0.5 * margin - 0.01 * (alpha ** 2)
            else:
                # Legacy reward
                if is_successful:
                    reward = 1.0 + 0.8 * throughput + 0.10 / (1.0 + energy_cost)
                else:
                    x = max(sinr / (self.sinr_threshold + 1e-9) - 1.0, -1.0)
                    reward = -0.2 + 0.6 * x
            
            rewards.append(reward)
            
            # Track info for analysis
            info['sinr_values'].append(sinr)
            info['throughput_values'].append(throughput)
            info['modes'].append(mode_choice)
            info['alpha_choices'].append(alpha)
            
        next_states = self._get_states()
        dones = [False] * self.num_agents # Giả định episode không bao giờ kết thúc sớm

        # Tổng throughput của bước này (tổng theo agent) để evaluation công bằng
        info['throughput'] = sum(np.log2(1 + max(s, 0.0)) for s in info['sinr_values'])

        return next_states, rewards, dones, info
    
    def soften_threshold(self, factor=1.02, hard_cap=0.05):
        """Curriculum learning: gradually increase threshold to encourage better performance"""
        self.sinr_threshold = min(hard_cap, self.sinr_threshold * factor)