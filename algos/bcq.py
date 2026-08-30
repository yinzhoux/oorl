"""
BCQ.
"""


import copy
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass

from networks import TwinCritic
from train_utils import as_log_dict, scalar
from modules.vae import ConditionalVAE
from network_utils import make_mlp


@dataclass
class AlgoConfig:
    name: str = "bcq"
    gamma: float = 0.99
    tau: float = 0.005
    critic_lr: float = 3e-4
    epsilon: float = 0.1

    activation = nn.GELU

    # target action smoothing trick. (ref: https://spinningup.openai.com/en/latest/algorithms/td3.html#:~:text=First%3A%20target,actions%20are%20thus)
    target_action_smoothing: bool = True
    # target action noise = clip(epsilon, -c, c), epsilon ~ N(0, sigma)
    # target action       = clip(mu(obs) + noise, a_low, a_high), where clipping is optional
    sigma: float = 0.1
    c: float = 0.1

    action_clamp: bool = False
    action_low: float = 0.0
    action_high: float = 0.0

    critic_hidden_dims = [256, 256]
    # clipped double Q trick. (ref: https://spinningup.openai.com/en/latest/algorithms/td3.html#:~:text=Next%3A%20clipped%20double%2DQ%20learning.)
    critic_mode: str = "min" # or mean (standard TD3 uses `min`).

    # Conditional VAE cfg
    cvae_hidden_dims = [256, 256]
    cvae_beta: float = 1.0
    cvae_lr: float = 1e-3

    purturb_hidden_dims = [256, 256]
    purturb_lr: float = 1e-5
    purturb_max: float = 0.05


class Agent:
    def __init__(
        self, 
        observation_example,
        action_example,
        cfg: AlgoConfig,
        device: str = "cpu"
    ):
        self.cfg = cfg
        self.device = device
        self.obs_dim = observation_example.shape[-1]
        self.act_dim = action_example.shape[-1]
        
        self.cvae = ConditionalVAE(
            self.obs_dim,
            self.act_dim,
            latent_dim=self.act_dim * 2,
            hidden_dims=cfg.cvae_hidden_dims,
            beta=cfg.cvae_beta
        )

        self.perturb_net = PurturbNet(
            self.obs_dim,
            self.act_dim,
            cfg.purturb_hidden_dims,
            cfg.purturb_max
        )

        self.critic = TwinCritic(
            observation_example=observation_example,
            action_example=action_example,
            activation=cfg.activation,
            hidden_dims=cfg.critic_hidden_dims,
            mode=cfg.critic_mode
        ).to(device)

        self.purturb_target = copy.deepcopy(self.perturb_net).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.purturb_optimizer = torch.optim.Adam(params=[
            {"params": self.perturb_net.parameters(), "lr": self.cfg.actor_lr},
        ])
        self.critic_optimizer = torch.optim.Adam(params=[
            {"params": self.critic.parameters(), "lr": self.cfg.critic_lr}
        ])

        self.cvae_optimizer = torch.optim.Adam(params=[
            {"params": self.cvae.parameters(), "lr": self.cfg.cvae_lr}
        ])

        self._critic_update = 0


    def compute_target(self, batch):
        next_actions = self.actor_target(batch["next_observations"])

        if self.cfg.target_action_smoothing:
            noise = torch.randn_like(next_actions) * self.cfg.sigma
            noise = torch.clamp(noise, min=-self.cfg.c, max=self.cfg.c)
            next_actions += noise

        next_values = self.critic_target(batch["next_observations"], next_actions)
        target = batch["rewards"] + self.cfg.gamma * (1 - batch["terminated"]).float() * next_values
        return target, next_values, next_actions
    

    def critic_loss(self, batch):
        with torch.no_grad():
            target, next_values, next_actions = self.compute_target(batch)
        pred_q1 = self.critic.critic1(batch["observations"], batch["actions"])
        pred_q2 = self.critic.critic2(batch["observations"], batch["actions"])
        loss = nn.functional.mse_loss(pred_q1, target) + nn.functional.mse_loss(pred_q2, target)
        info = {
            "train/critic_loss": scalar(loss),
            "train/q1": scalar(pred_q1.mean()),
            "train/q2": scalar(pred_q2.mean()),
            "train/q_target": scalar(target.mean()),
            "train/td_error": scalar((pred_q1 - target).abs().mean()),
            "train/next_q": scalar(next_values.mean()),
            "train/next_abs_action": scalar(next_actions.abs().mean()),
            "train/batch_mean_abs_action": scalar(batch["actions"].abs().mean()),
            "train/batch_mean_reward": scalar(batch["rewards"].mean()),
        }
        return loss, info


    def actor_loss(self, batch):
        action = self.actor(batch["observations"])
        q = self.critic.critic1(batch["observations"], action)
        loss = -q.mean()
        info = {
            "train/actor_loss": scalar(loss),
            "train/q": scalar(q.mean()),
            "train/policy_abs_action": scalar(action.abs().mean()),
        }
        return loss, info


    def update_cvae(self, batch):
        cvae_loss, infos = self.cvae.loss(batch["obervations"], batch["actions"])
        self.cvae_optimizer.zero_grad()
        cvae_loss.backward()
        self.cvae_optimizer.step()
        return infos


    def sample_actions(self, observation, sample_nums: int = 2):
        actions 
        self.cvae.sample(observation)


    def update(self, batch):
        infos = {}
        self._critic_update += 1

        # update cvae
        cvae_loss, info = self.cvae.loss(batch["observations"], batch["actions"])
        self.cvae_optimizer.zero_grad()
        cvae_loss.backward()
        self.cvae_optimizer.step()



        critic_loss, critic_info = self.critic_loss(batch)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        infos.update(critic_info)

        if self._critic_update % self.cfg.actor_delayed == 0:
            actor_loss, actor_info = self.actor_loss(batch)
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, param_target in zip(self.actor.parameters(), self.actor_target.parameters()):
                param_target.data.copy_((1.0 - self.cfg.tau) * param_target + self.cfg.tau * param)

            for param, param_target in zip(self.critic.parameters(), self.critic_target.parameters()):
                param_target.data.copy_((1.0 - self.cfg.tau) * param_target + param * self.cfg.tau)

            infos.update(actor_info)

        return as_log_dict(infos)


    def get_rollout_policy(self, explore=True):
        def func(observation):
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(self.device, dtype=torch.float)
            with torch.no_grad():
                if explore:
                    return self._action(observation, self.cfg.epsilon)
                else:
                    return self._action(observation)
        return func


class PurturbNet(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        hid_dims,
        phi: float = 0.05
    ):
        self.phi = phi
        self.net = make_mlp(
            [obs_dim + act_dim, *hid_dims, act_dim]
        )
        self.post_proc = nn.Tanh

    def forward(self, obs, act):
        feat = self.net(torch.cat([obs, act], dim=-1))
        return self.post_proc(feat) * self.phi