# maddpg.py

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

# SIMPLIFIED POWERFUL Actor Network 
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        
        # Simpler but effective architecture
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_dim)
        
        # Simple but effective normalization
        self.ln1 = nn.LayerNorm(256)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(128)
        
        # ReLU works well for this simpler network
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)  # Less dropout
        
        # Initialize weights properly
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Xavier initialization for better convergence"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
                
    def forward(self, state):
        x = self.activation(self.ln1(self.fc1(state)))
        x = self.dropout(x)
        
        x = self.activation(self.ln2(self.fc2(x)))
        x = self.dropout(x)
        
        x = self.activation(self.ln3(self.fc3(x)))
        
        # Output with tanh activation for bounded actions
        action = torch.tanh(self.fc4(x))
        return action

# SIMPLIFIED POWERFUL Critic Network
class Critic(nn.Module):
    def __init__(self, num_agents, state_dim, action_dim):
        super(Critic, self).__init__()
        
        # Critic processes all agents' states and actions
        input_dim = (state_dim + action_dim) * num_agents
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Simpler but effective architecture
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 1)
        
        # Simple normalization
        self.ln1 = nn.LayerNorm(512)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(128)
        self.ln4 = nn.LayerNorm(64)
        
        # ReLU activation
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)  # Less dropout
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Xavier initialization for better convergence"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, states, actions):
        # Concatenate all states and actions
        x = torch.cat(states + actions, dim=1)
        
        x = self.activation(self.ln1(self.fc1(x)))
        x = self.dropout(x)
        
        x = self.activation(self.ln2(self.fc2(x)))
        x = self.dropout(x)
        
        x = self.activation(self.ln3(self.fc3(x)))
        x = self.dropout(x)
        
        x = self.activation(self.ln4(self.fc4(x)))
        
        q_value = self.fc5(x)
        return q_value

class MADDPGAgent:
    def __init__(self, state_dim, action_dim, agent_id, num_agents, lr_actor=0.0015, lr_critic=0.003, gamma=0.99, tau=0.01, device=None, env_params=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent_id = agent_id
        self.num_agents = num_agents
        self.gamma = gamma
        self.tau = tau
        self.device = device if device is not None else torch.device("cpu")
        
        # Gradient clipping
        self.max_grad_norm = 5.0
        
        # Improved exploration strategy (expert-biased OU, no uniform random)
        self.epsilon_start = 0.35
        self.epsilon_end = 0.05
        self.epsilon_decay = 0.95
        self.epsilon = self.epsilon_start

        # OU noise params and scaling
        self.noise_theta = 0.15
        self.noise_sigma = 0.20
        self.noise_scale_start = 0.20
        self.noise_scale_end = 0.05
        self.noise_scale = self.noise_scale_start
        self.noise_state = np.zeros(self.action_dim, dtype=np.float32)
        
        # Expert guidance (Greedy strategy for imitation)
        self.env_params = env_params
        self.use_expert = True
        self.expert_epsilon = 0.5  # Probability to use expert in early training
        self.expert_decay = 0.99  # Slower decay for better stability
        
        # Training tracking
        self.training_step = 0

        # Tạo mạng Actor và Critic, cùng với các mạng target của chúng
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.target_actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(num_agents, state_dim, action_dim).to(self.device)
        self.target_critic = Critic(num_agents, state_dim, action_dim).to(self.device)

        # Sao chép trọng số ban đầu
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        
        # Simple but effective optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

    def set_env_params(self, env_params):
        """Update environment parameters used by expert policy (backscatter)."""
        self.env_params = env_params

    # --- Expert targets consistent with backscatter physics ---

    def _alpha_to_action0(self, alpha):
        a_max = self.env_params.get("alpha_max", 0.35)
        return float((2.0 * alpha / a_max) - 1.0)

    def _alpha_star_d2d(self, g_js, g_sd, g_jd, Pj, N0, G, target):
        # Solve G*g_js*g_sd*(alpha^2)*Pj / (g_jd*Pj + N0) >= target  => alpha >= ...
        denom = (g_jd * Pj + N0) * max(G*g_js*g_sd*Pj, 1e-12)
        a2 = target * (g_jd*Pj + N0) / max(G*g_js*g_sd*Pj, 1e-12)
        return float(np.sqrt(max(a2, 0.0)))

    def _alpha_star_relay(self, g_js, g_sr, g_rd, g_jr, g_jd, Pj, N0, G, target):
        a2_1 = target * (g_jr*Pj + N0) / max(G*g_js*g_sr*Pj, 1e-12)
        a2_2 = target * (g_jd*Pj + N0) / max(G*g_jr*g_rd*Pj, 1e-12)
        return float(np.sqrt(max(a2_1, a2_2, 0.0)))

    def get_expert_targets(self, state, margin=0.2):
        """Return [action0(alpha*), mode] with backscatter gain and threshold margin."""
        if self.env_params is None:
            return np.zeros(self.action_dim, dtype=np.float32)
        # decode log-state
        g_sd   = 10**state[1]; g_sr  = 10**state[2]; g_rd  = 10**state[3]
        g_js   = 10**state[4]; g_jd  = 10**state[5]; g_jr  = 10**state[6]
        Pj = self.env_params["jammer_power"]; N0 = self.env_params["noise_power"]
        G  = self.env_params.get("backscatter_gain", 1e4)
        thr = self.env_params.get("success_sinr_threshold", 0.01)
        target = thr*(1.0 + margin)

        # SINR compare (with G)
        sinr_d2d   = (G*g_js*g_sd * (self.env_params.get("alpha1",0.2)**2) * Pj) / (g_jd*Pj + N0 + 1e-9)
        sinr1      = (G*g_js*g_sr * (self.env_params.get("alpha1",0.2)**2) * Pj) / (g_jr*Pj + N0 + 1e-9)
        sinr2      = (G*g_jr*g_rd * (self.env_params.get("alpha1",0.2)**2) * Pj) / (g_jd*Pj + N0 + 1e-9)
        sinr_relay = min(sinr1, sinr2)

        if sinr_d2d >= sinr_relay:
            a_star = self._alpha_star_d2d(g_js, g_sd, g_jd, Pj, N0, G, target); mode = -1.0
        else:
            a_star = self._alpha_star_relay(g_js, g_sr, g_rd, g_jr, g_jd, Pj, N0, G, target); mode = 1.0

        a_off = self.env_params.get("alpha_off", 0.02)
        a_max = self.env_params.get("alpha_max", 0.35)
        a_star = float(np.clip(max(a_off, 0.06, a_star), 0.0, a_max))
        return np.array([self._alpha_to_action0(a_star), mode], dtype=np.float32)

    def get_expert_targets_batch(self, states_np, margin=0.2):
        return np.vstack([self.get_expert_targets(s, margin=margin) for s in states_np])

    def select_action(self, state, add_noise=True):
        # --- Expert-biased OU exploration; no uniform random sampling ---
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        # Expert-biased sampling early
        if add_noise and getattr(self, "use_expert", False) and getattr(self, "expert_epsilon", 0.0) > 0.0:
            if np.random.rand() < self.expert_epsilon:
                a = self.get_expert_targets(state)  # in [-1, 1]
                sigma = 0.10 * self.expert_epsilon + 0.02
                a = np.clip(a + np.random.normal(0, sigma, size=self.action_dim), -1, 1)
                return a

        # Policy action + OU noise (no uniform random)
        self.actor.eval()
        with torch.no_grad():
            a = self.actor(s).squeeze(0).cpu().numpy()
        self.actor.train()

        if add_noise:
            dx = self.noise_theta * (0 - self.noise_state) + self.noise_sigma * np.random.randn(self.action_dim)
            self.noise_state += dx
            noise_scale = float(getattr(self, "noise_scale", self.noise_scale_start))
            a = np.clip(a + noise_scale * self.noise_state, -1, 1)

        return a

    def reset_noise(self):
        self.noise_state = np.zeros(self.action_dim)
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        # decay expert usage each episode
        if self.use_expert:
            self.expert_epsilon = max(0.0, self.expert_epsilon * self.expert_decay)

    def update_targets(self):
        # Soft update cho các mạng target
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(param.data * self.tau + target_param.data * (1.0 - self.tau))
        
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(param.data * self.tau + target_param.data * (1.0 - self.tau))