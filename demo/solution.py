# demo/solution.py
# 基于官方 solution_rl.py 修改，适配任务A（机器人徒步）

import os
import torch
import numpy as np
from typing import Any

class AlgSolution:

    ACTION_SCALE = 0.5
    
    # 不同机器人的关节配置（根据选手指南第13-14页）
    ROBOT_CONFIGS = {
        # 四足机器人 B2Piper: 20维 (12腿 + 8臂)
        "b2piper": {"leg_dim": 12, "arm_dim": 8, "total_dim": 20},
        # 四轮足机器人 B2wPiper: 24维 (16腿 + 8臂)  
        "b2wpiper": {"leg_dim": 16, "arm_dim": 8, "total_dim": 24},
        # 二轮足机器人 Tron1Piper: 16维 (8腿 + 8臂)
        "tron1piper": {"leg_dim": 8, "arm_dim": 8, "total_dim": 16},
        # 人形机器人 G1: 33维 (29身体 + 4手)
        "g1": {"leg_dim": 29, "arm_dim": 4, "total_dim": 33},
    }

    def __init__(self):
        print("[INFO] Initializing AlgSolution for Task A...")
        
        # 加载预训练模型
        policy_path = os.path.dirname(os.path.abspath(__file__)) + '/policy.pt'
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[INFO] Using device: {self.device}")

        # 尝试加载模型，如果失败则使用启发式控制
        self.policy = None
        if os.path.exists(policy_path):
            try:
                self.policy = torch.jit.load(policy_path, map_location=self.device)
                self.policy.eval()
                print(f"[INFO] Loaded policy from {policy_path}")
            except Exception as e:
                print(f"[WARNING] Failed to load policy: {e}")
                self.policy = None
        else:
            print(f"[INFO] No policy found at {policy_path}, using heuristic controller")
        
        # 机器人配置（会在predicts中动态检测）
        self.robot_type = None
        self.leg_dim = None
        self.arm_dim = None
        self.action_dim = None
        self.leg_joint_indices = None
        self.arm_joint_indices = None
        
        # 动作缩放（用于启发式控制）
        self.train_to_env_action_scale = None
        
        # 固定速度命令
        self.fixed_velocity_commands = torch.tensor(
            [0.5, 0.0, 0.0],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3)
        
        # 跟踪状态
        self.step_count = 0
        self.last_score = 0.0
        
        print("[INFO] AlgSolution ready for Task A")

    def get_action_spec(self) -> dict[str, dict[str, Any]] | None:
        """使用官方默认动作配置"""
        return {}

    def _detect_robot_config(self, obs) -> None:
        """
        根据观测维度自动检测机器人类型和关节配置
        """
        proprio = obs.get("proprio")
        if proprio is None:
            return
        
        # 获取总维度
        if isinstance(proprio, dict):
            # 如果proprio是字典，从joint_pos获取
            joint_pos = proprio.get("joint_pos", [])
            if isinstance(joint_pos, torch.Tensor):
                self.action_dim = joint_pos.shape[-1] if joint_pos.dim() > 0 else len(joint_pos)
            elif isinstance(joint_pos, (list, np.ndarray)):
                self.action_dim = len(joint_pos)
        elif isinstance(proprio, torch.Tensor):
            # 如果proprio是tensor，解析维度
            # proprio格式: base_lin_vel(3) + base_ang_vel(3) + velocity_commands(3) + 
            #              projected_gravity(3) + joint_pos(n) + joint_vel(n) + actions(n)
            total_dim = proprio.shape[-1]
            self.action_dim = (total_dim - 12) // 3
        else:
            return
        
        # 根据维度匹配机器人类型
        for robot_name, config in self.ROBOT_CONFIGS.items():
            if config["total_dim"] == self.action_dim:
                self.robot_type = robot_name
                self.leg_dim = config["leg_dim"]
                self.arm_dim = config["arm_dim"]
                break
        
        if self.robot_type is None:
            # 默认假设为四足机器人
            print(f"[WARNING] Unknown action dimension: {self.action_dim}, assuming B2Piper")
            self.robot_type = "b2piper"
            self.leg_dim = 12
            self.arm_dim = 8
            self.action_dim = 20
        
        # 设置关节索引
        self.leg_joint_indices = list(range(self.leg_dim))
        self.arm_joint_indices = list(range(self.leg_dim, self.action_dim))
        
        # 设置动作缩放（腿部动作缩放因子）
        scale_tensor = torch.ones(self.leg_dim, device=self.device, dtype=torch.float32)
        # 髋关节缩放0.25，膝关节缩放0.5（根据官方代码）
        for i in range(self.leg_dim):
            if i % 3 == 0:  # 髋关节
                scale_tensor[i] = 0.25
            else:  # 膝关节等
                scale_tensor[i] = 0.5
        self.train_to_env_action_scale = scale_tensor.view(1, -1)
        
        print(f"[INFO] Detected robot: {self.robot_type}, action_dim: {self.action_dim}")

    def _extract_policy_obs(self, obs, action_dim) -> torch.Tensor:
        """
        提取策略网络需要的观测
        适配不同机器人的维度
        """
        proprio = obs["proprio"].to(self.device)
        
        # 解析proprio的各部分
        idx = 0
        base_lin_vel = proprio[:, idx:idx + 3]
        idx += 3
        
        base_ang_vel = proprio[:, idx:idx + 3]
        idx += 3
        
        velocity_commands_env = proprio[:, idx:idx + 3]
        idx += 3
        
        projected_gravity = proprio[:, idx:idx + 3]
        idx += 3
        
        joint_pos_all = proprio[:, idx:idx + action_dim]
        idx += action_dim
        
        joint_vel_all = proprio[:, idx:idx + action_dim]
        idx += action_dim
        
        actions_all = proprio[:, idx:idx + action_dim]
        
        # 提取腿部关节（如果策略需要）
        if self.leg_joint_indices is not None:
            joint_pos_leg = joint_pos_all[:, self.leg_joint_indices[:12]]  # 策略只接受12维
            joint_vel_leg = joint_vel_all[:, self.leg_joint_indices[:12]]
            actions_env_leg = actions_all[:, self.leg_joint_indices[:12]]
            
            # 计算训练时的动作
            if self.train_to_env_action_scale is not None:
                scale = self.train_to_env_action_scale[:, :12].to(dtype=proprio.dtype)
                actions_train_leg = actions_env_leg * (1.0 / scale)
            else:
                actions_train_leg = actions_env_leg * 4.0
            
            # 速度命令
            num_envs = proprio.shape[0]
            cmd = self.fixed_velocity_commands.to(dtype=proprio.dtype, device=self.device)
            if num_envs > 1:
                cmd = cmd.repeat(num_envs, 1)
            
            # 构建策略观测（12维腿部动作的策略）
            policy_obs = torch.cat(
                [
                    base_ang_vel * 0.25,
                    projected_gravity,
                    cmd,
                    joint_pos_leg,
                    joint_vel_leg * 0.05,
                    actions_train_leg,
                ],
                dim=-1,
            )
        else:
            # 备用：简化观测
            policy_obs = torch.cat([base_ang_vel, projected_gravity], dim=-1)
        
        return policy_obs

    def _heuristic_action(self, obs) -> torch.Tensor:
        """
        启发式控制器 - 当没有策略模型时使用
        实现简单的站立和前进控制
        """
        proprio = obs.get("proprio")
        if isinstance(proprio, dict):
            joint_pos = proprio.get("joint_pos")
            if isinstance(joint_pos, torch.Tensor):
                joint_pos = joint_pos.cpu().numpy()
        elif isinstance(proprio, torch.Tensor):
            # 从proprio tensor中提取关节位置
            # proprio格式: [base_lin_vel(3), base_ang_vel(3), cmd(3), gravity(3), joint_pos(n), joint_vel(n), actions(n)]
            total_dim = proprio.shape[-1]
            action_dim = (total_dim - 12) // 3
            start_idx = 12
            joint_pos = proprio[0, start_idx:start_idx + action_dim].cpu().numpy()
        else:
            joint_pos = None
        
        if joint_pos is not None and len(joint_pos) >= self.leg_dim:
            # 使用当前关节位置作为基础，添加微小摆动
            action = np.array(joint_pos[:self.leg_dim])
            # 添加摆动以实现前进
            step = self.step_count * 0.1
            for i in range(min(4, len(action))):
                action[i] += 0.05 * np.sin(step)
        else:
            action = np.zeros(self.leg_dim if self.leg_dim else 12)
        
        # 手臂动作保持默认
        arm_action = np.zeros(self.arm_dim if self.arm_dim else 8)
        full_action = np.concatenate([action, arm_action])
        
        return torch.tensor(full_action, device=self.device, dtype=torch.float32).unsqueeze(0)

    def predicts(self, obs, current_score):
        """
        预测函数 - 任务A主入口
        """
        self.step_count += 1
        self.last_score = current_score
        
        # 首次调用时检测机器人配置
        if self.action_dim is None:
            self._detect_robot_config(obs)
            
            # 打印启动信息
            print(f"[INFO] Task A started with robot: {self.robot_type}")
            print(f"[INFO] Action dimension: {self.action_dim}")
            print(f"[INFO] Leg joints: {self.leg_dim}, Arm joints: {self.arm_dim}")
        
        # 调试信息
        if self.step_count % 500 == 0:
            print(f"[INFO] Step: {self.step_count}, Score: {current_score:.2f}")
        
        # 确保proprio是tensor
        if isinstance(obs["proprio"], dict):
            # 如果proprio是字典，需要转换格式
            # 实际运行时obs["proprio"]应该是tensor
            pass
        
        # 生成动作
        if self.policy is not None and self.leg_dim is not None:
            try:
                # 使用策略网络
                action_dim = (obs["proprio"].shape[-1] - 12) // 3 if isinstance(obs["proprio"], torch.Tensor) else self.action_dim
                policy_obs = self._extract_policy_obs(obs, action_dim)
                
                with torch.inference_mode():
                    action_train = self.policy(policy_obs)
                
                if not isinstance(action_train, torch.Tensor):
                    action_train = torch.as_tensor(action_train, device=self.device, dtype=torch.float32)
                
                action_train = action_train.to(device=self.device, dtype=torch.float32)
                if action_train.ndim == 1:
                    action_train = action_train.unsqueeze(0)
                
                # 映射到完整动作
                num_envs = action_train.shape[0]
                
                # 缩放动作
                if self.train_to_env_action_scale is not None:
                    leg_action = action_train * self.train_to_env_action_scale[:, :self.leg_dim]
                else:
                    leg_action = action_train
                
                # 构建完整动作
                full_action = torch.zeros((num_envs, self.action_dim), device=self.device, dtype=torch.float32)
                full_action[:, self.leg_joint_indices] = leg_action
                # 手臂动作保持零
                if self.arm_joint_indices:
                    full_action[:, self.arm_joint_indices] = 0.0
                
                action = full_action.cpu().numpy().tolist()
                
            except Exception as e:
                print(f"[WARNING] Policy inference failed: {e}, using heuristic")
                action = self._heuristic_action(obs).cpu().numpy().tolist()
        else:
            # 使用启发式控制
            action = self._heuristic_action(obs).cpu().numpy().tolist()
        
        # 确保动作是列表格式
        if isinstance(action, np.ndarray):
            action = action.tolist()
        
        # 任务A：只有在得分达到满分26分时才可放弃，否则继续
        # 根据选手指南，成功完成LO任务（得分>=0.01）即可晋级
        # 为了尽可能获得高分，我们只在达到满分或步数超限时放弃
        giveup = False
        if current_score >= 26.0:
            print(f"[INFO] Task A completed! Final score: {current_score}")
            giveup = True
        elif self.step_count > 15000 and current_score < 5.0:
            # 长时间无进展，放弃
            print(f"[INFO] Stuck with low score ({current_score}) after {self.step_count} steps, giving up")
            giveup = True
        
        return {'action': action, 'giveup': giveup}