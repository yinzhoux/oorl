"""CPU tests for influence-optimal exploration. No env / GPU required."""

from __future__ import annotations

import numpy as np
import torch

from algos import iql, ooo_iql
from algos.modules.influence import InfluenceEstimator, raw_influence, spearman_rank


def _as_float(x):
    return float(x.detach().item()) if torch.is_tensor(x) else float(x)


def _tiny_iql_cfg():
    cfg = iql.AlgoConfig()
    cfg.compile_nets = False
    cfg.fused_adam = False
    cfg.actor_hidden_dims = [32, 32]
    cfg.critic_hidden_dims = [32, 32]
    cfg.value_hidden_dims = [32, 32]
    return cfg


def _tiny_ooo_cfg(explore_bonus: str):
    cfg = ooo_iql.AlgoConfig()
    cfg.compile_nets = False
    cfg.fused_adam = False
    cfg.explore_bonus = explore_bonus
    cfg.actor_hidden_dims = [32, 32]
    cfg.critic_hidden_dims = [32, 32]
    cfg.value_hidden_dims = [32, 32]
    cfg.rnd_hidden_dims = (16, 16)
    return cfg


def _make_iql(obs_dim=6, act_dim=3, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs = np.zeros(obs_dim, dtype=np.float32)
    act = np.zeros(act_dim, dtype=np.float32)
    return iql.Agent(obs, act, _tiny_iql_cfg(), device="cpu")


def _batch_from_actions(agent, observations, actions):
    n = observations.shape[0]
    next_obs = observations + 0.01
    return {
        "observations": observations,
        "actions": actions,
        "next_observations": next_obs,
        "rewards": torch.zeros(n, 1),
        "terminated": torch.zeros(n, 1),
        "truncated": torch.zeros(n, 1),
    }


def test_good_action_outranks_bad_action():
    agent = _make_iql()
    obs = torch.randn(16, 6)
    with torch.no_grad():
        mu = agent.actor(obs, deterministic=True)
    mu_leaf = mu.detach().requires_grad_(True)
    q = agent.critic_target(obs, mu_leaf)
    q_grad = torch.autograd.grad(q.sum(), mu_leaf)[0].detach()
    direction = q_grad / q_grad.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    good = (mu + 0.2 * direction).clamp(-0.9, 0.9)
    bad = (mu - 0.2 * direction).clamp(-0.9, 0.9)

    i_good, _ = raw_influence(agent, _batch_from_actions(agent, obs, good), q_coef=0.0)
    i_bad, _ = raw_influence(agent, _batch_from_actions(agent, obs, bad), q_coef=0.0)
    assert i_good.mean().item() > i_bad.mean().item()
    assert (i_good > i_bad).float().mean().item() >= 0.8


def test_on_policy_large_td_has_larger_q_term():
    agent = _make_iql(seed=1)
    obs = torch.randn(8, 6)
    with torch.no_grad():
        mu = agent.actor(obs, deterministic=True)
    near = mu.detach()
    far = (mu + 1.2).clamp(-0.99, 0.99)

    high = _batch_from_actions(agent, obs, near)
    high["rewards"] = torch.full((8, 1), 5.0)
    low = _batch_from_actions(agent, obs, far)
    low["rewards"] = torch.zeros(8, 1)

    _, info_high = raw_influence(agent, high, q_coef=1.0)
    _, info_low = raw_influence(agent, low, q_coef=1.0)
    assert _as_float(info_high["train/ioe_q_mean"]) > _as_float(info_low["train/ioe_q_mean"])


def test_actor_step_delta_f_matches_influence_sign():
    """One AWR actor step on a singleton should move Q(s, μ) with the sign of I_π."""
    matches = 0
    trials = 12
    for seed in range(trials):
        agent = _make_iql(seed=seed)
        obs = torch.randn(1, 6)
        with torch.no_grad():
            mu = agent.actor(obs, deterministic=True)
        mu_leaf = mu.detach().requires_grad_(True)
        q_grad = torch.autograd.grad(agent.critic_target(obs, mu_leaf).sum(), mu_leaf)[0]
        direction = q_grad / q_grad.norm().clamp(min=1e-6)
        # alternate good / bad pulls so both signs appear
        sign = 1.0 if seed % 2 == 0 else -1.0
        action = (mu.detach() + sign * 0.25 * direction.detach()).clamp(-0.9, 0.9)
        batch = _batch_from_actions(agent, obs, action)
        score, _ = raw_influence(agent, batch, q_coef=0.0)

        with torch.no_grad():
            f0 = agent.critic_target(obs, agent.actor(obs, deterministic=True))
        loss, _, _ = agent.actor_loss(batch, collect_info=False)
        agent.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        agent.actor_optimizer.step()
        with torch.no_grad():
            f1 = agent.critic_target(obs, agent.actor(obs, deterministic=True))
        delta = (f1 - f0).item()
        if score.item() == 0.0:
            continue
        if (delta > 0) == (score.item() > 0):
            matches += 1
    assert matches >= 8


def test_ooo_ioe_update_runs():
    cfg = _tiny_ooo_cfg("ioe")
    obs = np.zeros(4, dtype=np.float32)
    act = np.zeros(2, dtype=np.float32)
    agent = ooo_iql.Agent(obs, act, cfg, device="cpu")
    assert agent.rnd is None
    assert agent.ioe is not None
    n = 8
    batch = {
        "observations": torch.randn(n, 4),
        "actions": torch.randn(n, 2).clamp(-0.9, 0.9),
        "next_observations": torch.randn(n, 4),
        "rewards": torch.randn(n, 1),
        "terminated": torch.zeros(n, 1),
        "truncated": torch.zeros(n, 1),
    }
    info = agent.update(batch, collect_info=True)
    assert "explore/train/ioe_pi_mean" in info
    assert "exploit/train/critic_loss" in info
    assert agent.exploit_updates == 1


def test_ooo_rnd_still_default():
    cfg = _tiny_ooo_cfg("rnd")
    agent = ooo_iql.Agent(np.zeros(3, dtype=np.float32), np.zeros(2, dtype=np.float32), cfg, device="cpu")
    assert agent.rnd is not None
    assert agent.ioe is None


def _clone_iql(agent, obs_dim=6, act_dim=3):
    cloned = iql.Agent(
        np.zeros(obs_dim, dtype=np.float32),
        np.zeros(act_dim, dtype=np.float32),
        agent.cfg,
        device=agent.device,
    )
    cloned.actor.load_state_dict(agent.actor.state_dict())
    cloned.critic.load_state_dict(agent.critic.state_dict())
    cloned.critic_target.load_state_dict(agent.critic_target.state_dict())
    cloned.value.load_state_dict(agent.value.state_dict())
    return cloned


def test_top_half_update_beats_bottom_half_on_surrogate():
    """Updating exploit on high-I_π transitions should raise f more than low-I_π."""
    agent = _make_iql(seed=2)
    n = 64
    obs = torch.randn(n, 6)
    with torch.no_grad():
        mu = agent.actor(obs, deterministic=True)
    noise = torch.randn_like(mu) * 0.35
    actions = (mu + noise).clamp(-0.9, 0.9)
    batch = _batch_from_actions(agent, obs, actions)
    score, _ = raw_influence(agent, batch, q_coef=0.0)
    order = score.squeeze(-1).argsort(descending=True)
    top = {k: v[order[: n // 2]] for k, v in batch.items()}
    bot = {k: v[order[n // 2 :]] for k, v in batch.items()}

    def delta_f(data):
        cloned = _clone_iql(agent)
        loss, _, _ = cloned.actor_loss(data, collect_info=False)
        cloned.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        cloned.actor_optimizer.step()
        with torch.no_grad():
            f0 = agent.critic_target(obs, agent.actor(obs, deterministic=True)).mean()
            f1 = cloned.critic_target(obs, cloned.actor(obs, deterministic=True)).mean()
        return (f1 - f0).item()

    assert delta_f(top) > delta_f(bot)


def test_ioe_correlates_with_finite_diff_delta_f():
    """I_π should rank singleton AWR steps the same way as measured ΔQ(s, μ)."""
    agent = _make_iql(seed=4)
    n = 20
    obs = torch.randn(n, 6)
    with torch.no_grad():
        mu = agent.actor(obs, deterministic=True)
    actions = (mu + 0.3 * torch.randn_like(mu)).clamp(-0.9, 0.9)
    batch = _batch_from_actions(agent, obs, actions)
    scores, _ = raw_influence(agent, batch, q_coef=0.0)

    deltas = []
    for i in range(n):
        z = {k: v[i : i + 1] for k, v in batch.items()}
        cloned = _clone_iql(agent)
        with torch.no_grad():
            s = obs[i : i + 1]
            f0 = cloned.critic_target(s, cloned.actor(s, deterministic=True))
        loss, _, _ = cloned.actor_loss(z, collect_info=False)
        cloned.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        cloned.actor_optimizer.step()
        with torch.no_grad():
            f1 = cloned.critic_target(s, cloned.actor(s, deterministic=True))
        deltas.append((f1 - f0).reshape(()))
    delta = torch.stack(deltas)
    rho = spearman_rank(scores.squeeze(-1), delta)
    assert rho.item() > 0.6


def test_ooo_offline_ckpt_heads_roundtrip(tmp_path):
    cfg = _tiny_ooo_cfg("ioe")
    obs = np.zeros(4, dtype=np.float32)
    act = np.zeros(2, dtype=np.float32)
    src = ooo_iql.Agent(obs, act, cfg, device="cpu")
    batch = {
        "observations": torch.randn(8, 4),
        "actions": torch.randn(8, 2).clamp(-0.9, 0.9),
        "next_observations": torch.randn(8, 4),
        "rewards": torch.zeros(8, 1),
        "terminated": torch.zeros(8, 1),
        "truncated": torch.zeros(8, 1),
    }
    src.update_exploit_only(batch, collect_info=False)
    src.clone_exploit_to_explore()
    path = tmp_path / "offline.pt"
    written = src.save_offline_ckpt(path, meta={"seed": 3})
    dst = ooo_iql.Agent(obs, act, cfg, device="cpu")
    meta = dst.load_offline_ckpt(written, heads_only=True)
    assert meta["seed"] == 3
    assert dst.exploit_updates == src.exploit_updates
    q = torch.randn(3, 4)
    with torch.no_grad():
        a_src = src.exploit.actor(q, deterministic=True)
        a_dst = dst.exploit.actor(q, deterministic=True)
        e_src = src.explore.actor(q, deterministic=True)
        e_dst = dst.explore.actor(q, deterministic=True)
    assert torch.allclose(a_src, a_dst, atol=1e-5)
    assert torch.allclose(e_src, e_dst, atol=1e-5)


def test_ioe_bonus_stays_finite_if_q_is_nan():
    agent = _make_iql()
    orig = agent.critic_target

    def broken_critic(obs, act):
        return orig(obs, act) * float("nan")

    agent.critic_target = broken_critic
    est = InfluenceEstimator(device="cpu")
    batch = _batch_from_actions(
        agent, torch.randn(8, 6), torch.randn(8, 3).clamp(-0.9, 0.9)
    )
    bonus, info = est.update(agent, batch)
    assert torch.isfinite(bonus).all()
    assert torch.isfinite(torch.tensor(float(info["train/ioe_bonus_mean"])))
    assert torch.isfinite(torch.tensor(float(info["train/ioe_pi_mean"])))
    assert torch.isfinite(torch.tensor(float(info["train/ioe_adv_mean"])))


def test_ioe_huge_q_grad_is_clamped_not_zeroed():
    """Kitchen Q can be steep; Inf-style grads must stay a usable direction."""
    agent = _make_iql()

    def steep_critic(obs, act):
        return (act * 1e8).sum(dim=-1, keepdim=True)

    agent.critic_target = steep_critic
    agent.value = lambda obs: torch.zeros(obs.shape[0], 1)
    obs = torch.zeros(8, 6)
    with torch.no_grad():
        mu = agent.actor(obs, deterministic=True)
    actions = (mu + 0.35).clamp(-0.9, 0.9)
    score, info = raw_influence(agent, _batch_from_actions(agent, obs, actions))
    assert torch.isfinite(score).all()
    assert score.abs().mean().item() > 0.0
    assert torch.isfinite(torch.tensor(float(info["train/ioe_pi_mean"])))
    assert _as_float(info["train/ioe_qgrad_abs_mean"]) <= 10.0 + 1e-5


def test_iql_skips_nonfinite_loss_without_poisoning_weights():
    agent = _make_iql()
    before = [p.detach().clone() for p in agent.critic.parameters()]
    n = 8
    batch = {
        "observations": torch.randn(n, 6),
        "actions": torch.randn(n, 3).clamp(-0.9, 0.9),
        "next_observations": torch.randn(n, 6),
        "rewards": torch.full((n, 1), float("nan")),
        "terminated": torch.zeros(n, 1),
        "truncated": torch.zeros(n, 1),
    }
    agent.update(batch, collect_info=False)
    for p in agent.critic.parameters():
        assert torch.isfinite(p).all()
    for old, new in zip(before, agent.critic.parameters()):
        assert torch.allclose(old, new)


def test_rollout_policy_replaces_nan_actions():
    agent = _make_iql()
    orig = agent.actor

    def nan_actor(observation, deterministic=False):
        if deterministic:
            return torch.full((observation.shape[0], 3), float("nan"))
        return torch.full((observation.shape[0], 3), float("nan")), torch.zeros(observation.shape[0], 1)

    agent.actor = nan_actor
    out = agent.get_rollout_policy(explore=False)(np.zeros(6, dtype=np.float32))
    assert torch.isfinite(out).all()
    assert out.abs().max().item() <= 1.0
    agent.actor = orig


def test_ioe_hold_adds_positive_gate_on_kitchen_hold_pose():
    from kitchen import KITCHEN_HOLD_QPOS, OBS_ELEMENT_GOALS, OBS_ELEMENT_INDICES

    cfg = _tiny_ooo_cfg("ioe_hold")
    cfg.ioe_hold_coef = 0.25
    obs0 = np.zeros(59, dtype=np.float32)
    act0 = np.zeros(9, dtype=np.float32)
    agent = ooo_iql.Agent(obs0, act0, cfg, device="cpu")
    hold = np.zeros((4, 59), dtype=np.float32)
    hold[:, :9] = KITCHEN_HOLD_QPOS.astype(np.float32)
    hold[:, OBS_ELEMENT_INDICES["kettle"] + 9] = (
        OBS_ELEMENT_GOALS["kettle"] + np.array([0.406, 0, 0, 0, 0, 0, 0])
    ).astype(np.float32)
    closed = np.zeros((4, 9), dtype=np.float32)
    closed[:, -1] = -0.16
    opened = closed.copy()
    opened[:, -1] = 0.2
    batch_c = _batch_from_actions(agent, torch.as_tensor(hold), torch.as_tensor(closed))
    batch_o = _batch_from_actions(agent, torch.as_tensor(hold), torch.as_tensor(opened))
    r_c, info_c = agent._exploration_bonus(batch_c, collect_info=True)
    r_o, info_o = agent._exploration_bonus(batch_o, collect_info=True)
    assert torch.isfinite(r_c).all()
    assert float(info_c["explore/train/ihold_mean"]) == 1.0
    assert float(info_o["explore/train/ihold_mean"]) == 0.0
    assert r_c.mean().item() > r_o.mean().item()

    batch_st0 = dict(batch_c)
    batch_st0["hold_streak"] = torch.zeros(4, 1)
    batch_st1 = dict(batch_c)
    batch_st1["hold_streak"] = torch.ones(4, 1)
    batch_st8 = dict(batch_c)
    batch_st8["hold_streak"] = torch.full((4, 1), 8.0)
    _, info_0 = agent._exploration_bonus(batch_st0, collect_info=True)
    _, info_1 = agent._exploration_bonus(batch_st1, collect_info=True)
    _, info_8 = agent._exploration_bonus(batch_st8, collect_info=True)
    assert float(info_0["explore/train/ihold_mean"]) == 1.0
    assert abs(float(info_1["explore/train/ihold_mean"]) - 0.125) < 1e-6
    assert float(info_8["explore/train/ihold_mean"]) == 1.0
    assert float(info_8["explore/train/ihold_streak_mean"]) == 8.0

    z = torch.zeros_like(torch.as_tensor(hold))
    batch_norm = _batch_from_actions(agent, z, torch.as_tensor(closed))
    _, info_z = agent._exploration_bonus(batch_norm, collect_info=True)
    assert float(info_z["explore/train/ihold_mean"]) == 0.0
    batch_raw = dict(batch_norm)
    batch_raw["observations_raw"] = torch.as_tensor(hold)
    _, info_r = agent._exploration_bonus(batch_raw, collect_info=True)
    assert float(info_r["explore/train/ihold_mean"]) == 1.0
