import gymnasium as gym
import pytest
import torch

from amrl_fast.agent import PPOBaseAgent


def test_gamma_actuation_reaches_rollout_return_estimator():
    env = gym.make("CartPole-v1")
    try:
        agent = PPOBaseAgent(env, device=torch.device("cpu"), seed=0, rollout_steps=64)
        agent.set_hyperparameters({"learning_rate": 0.0002, "gamma": 0.91,
                                   "entropy_coefficient": 0.02})
        assert agent.model.gamma == pytest.approx(0.91)
        assert agent.model.rollout_buffer.gamma == pytest.approx(0.91)
        assert agent.model.lr_schedule(1.0) == pytest.approx(0.0002)
        assert agent.model.ent_coef == pytest.approx(0.02)
    finally:
        env.close()
