import torch
import torch.nn as nn
from typing import Iterator
import math


class MyAdamBase:
    def __init__(
        self,
        params: Iterator[nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        params_list = list(params)
        if len(params_list) == 0:
            raise ValueError("Optimizer got an empty parameter list")
        if isinstance(params_list[0], dict):
            self.param_groups = []
            for group in params_list:
                group_params = list(group["params"])
                group_weight_decay = group.get("weight_decay", weight_decay)

                self.param_groups.append({
                    "params": group_params,
                    "weight_decay": group_weight_decay,
                })
        else:
            self.param_groups = [{"params": params_list, "weight_decay": weight_decay}]
            
        self.params = []
        for param_group in self.param_groups:
            self.params.extend(param_group["params"])
        
        if len(set(self.params)) != len(self.params):
            raise ValueError("Some parameters appear in more than one parameter group")

        self.lr = lr
        self.beta_1 = betas[0]
        self.beta_2 = betas[1]
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {param: torch.zeros_like(param, requires_grad=False, device=param.device) for param in self.params}
        self.v = {param: torch.zeros_like(param, requires_grad=False, device=param.device) for param in self.params}
        self.step_counter = 0

    def zero_grad(self, set_to_none: bool = True):
        if set_to_none:
            for param in self.params:
                param.grad = None
        else:
            for param in self.params:
                if param.grad is not None:
                    param.grad.zero_()

    def set_lr(self, lr: float):
        self.lr = lr


class MyAdam(MyAdamBase):
    def __init__(
        self,
        params: Iterator[nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        super().__init__(params, lr, betas, eps, weight_decay)

    def step(self):
        self.step_counter += 1
        with torch.no_grad():
            for param_group in self.param_groups:
                weight_decay = param_group["weight_decay"]
                for param in param_group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    if weight_decay != 0:
                        grad = grad + weight_decay * param
                    m = self.m[param]
                    v = self.v[param]

                    m.mul_(self.beta_1).add_(grad, alpha=1 - self.beta_1)
                    v.mul_(self.beta_2).addcmul_(grad, grad, value=1 - self.beta_2)

                    m_t_hat = m / (1 - self.beta_1 ** self.step_counter)
                    v_t_hat = v / (1 - self.beta_2 ** self.step_counter)
                    param.add_(-self.lr * m_t_hat / (v_t_hat.sqrt() + self.eps))


class MyAdamW(MyAdamBase):
    def __init__(
        self,
        params: Iterator[nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        super().__init__(params, lr, betas, eps, weight_decay)

    def step(self):
        self.step_counter += 1
        with torch.no_grad():
            for param_group in self.param_groups:
                weight_decay = param_group["weight_decay"]
                for param in param_group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    m = self.m[param]
                    v = self.v[param]

                    m.mul_(self.beta_1).add_(grad, alpha=1 - self.beta_1)
                    v.mul_(self.beta_2).addcmul_(grad, grad, value=1 - self.beta_2)

                    m_t_hat = m / (1 - self.beta_1 ** self.step_counter)
                    v_t_hat = v / (1 - self.beta_2 ** self.step_counter)
                    param.mul_(1 - self.lr * weight_decay)
                    param.add_(-self.lr * m_t_hat / (v_t_hat.sqrt() + self.eps))


def get_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    decay_steps: int,
) -> float:
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step >= decay_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (decay_steps - warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)
